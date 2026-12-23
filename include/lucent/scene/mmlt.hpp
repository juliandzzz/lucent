#pragma once

#include <lucent/core/sampler.hpp>
#include <lucent/scene/scene.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace lucent::mmlt {

inline constexpr uint32_t dimensions = kMmltDims;
inline constexpr uint32_t max_depths = LU_MMLT_DEPTHS; // s + t <= 17, including the two endpoints

[[nodiscard]] inline bool has_medium_interface(const GpuInstance& i) {
    return (i.flags & LU_INSTANCE_MEDIUM_BOUNDARY) || i.interior_medium_idx != LU_INVALID_INDEX ||
           i.exterior_medium_idx != LU_INVALID_INDEX;
}

[[nodiscard]] inline bool uses_medium(const CompiledScene& scene) {
    return std::ranges::any_of(scene.instances, has_medium_interface);
}

[[nodiscard]] inline bool has_specular_material(const CompiledScene& scene) {
    return std::ranges::any_of(scene.materials, [](const GpuMaterial& m) {
        // Textures can cross the threshold anywhere on the surface.
        return lu_specular_like(m.type, m.roughness_tex_idx == LU_INVALID_INDEX ? m.roughness : 0.0f);
    });
}

[[nodiscard]] inline bool can_split(const CompiledScene& scene, uint32_t depth) {
    // A hard path needs two interior surfaces. Never truncate the BDPT domain to enable a split.
    return depth >= 3 && depth <= max_depths && has_specular_material(scene);
}

inline uint32_t first_depth(PathFilter filter) {
    if (filter == PathFilter::NestedMmlt) return 1;
    return filter == PathFilter::HardOnly ? 2u : 0u;
}
inline uint32_t pilot_count(const RenderConfig& cfg) { return std::clamp(cfg.mlt_bootstrap, 1u, 8192u); }
inline uint32_t pilot_seed(const RenderConfig& cfg) { return cfg.seed ^ 0x9e3779b9u; }
inline uint32_t bdpt_seed(const RenderConfig& cfg) { return cfg.seed ^ 0x73a4b629u; }

inline size_t wavefront_capacity(size_t pixels, bool nested) {
    return std::min<size_t>(pixels, nested ? 262144 : 1048576);
}

struct NestedPlan {
    AdaptiveStats split;
    std::vector<double> masses; // frozen per-depth soft targets, not production normalizers

    [[nodiscard]] bool active() const { return split.spp_bdpt != 0; }

    [[nodiscard]] RenderConfig eye(RenderConfig cfg) const {
        if (active()) {
            cfg.spp -= split.spp_bdpt + split.spp_mmlt;
            cfg.path_filter = PathFilter::NestedEye;
        }
        return cfg;
    }
};

// Each row is one depth, including all null attempts. Reweighting these probes
// is for allocation only: neither the CDF nor b0 can reuse their radiance.
[[nodiscard]] inline NestedPlan nested_plan(const RenderConfig& cfg, std::span<const float> scores) {
    if (cfg.spp < 8) return {};
    const auto n = pilot_count(cfg);
    const double mean = std::accumulate(scores.begin(), scores.end(), 0.0) / n;
    if (!(mean > 1e-12) || !std::isfinite(mean)) return {};
    NestedPlan plan;
    auto& split = plan.split;
    split.b_tilde = float(mean);
    while (!scores.empty()) {
        double mass = 0;
        for (const float g : scores.first(n))
            mass += double(g) * lu_nested_soft_weight(g, split.b_tilde);
        plan.masses.push_back(mass);
        scores = scores.subspan(n);
    }
    split.hard_energy = std::accumulate(plan.masses.begin(), plan.masses.end(), 0.0) / n;
    split.smooth_energy = mean - split.hard_energy;
    // Reserve three quarters for eye/AOV coverage. A depth sweep costs more
    // than one mutation. Keep both residual estimators even on a pilot miss at a depth.
    const auto aux = cfg.spp / 4;
    const double hard = 2.5 * split.hard_energy;
    split.spp_mmlt = std::clamp(uint32_t(std::lround(aux * hard / (hard + split.smooth_energy))), 1u, aux - 1);
    split.spp_bdpt = aux - split.spp_mmlt;
    return plan;
}

[[nodiscard]] inline AdaptiveStats hybrid_split(uint32_t spp, double smooth_energy, double hard_energy) {
    if (!(hard_energy > 0) || !spp) return {spp, 0, smooth_energy, 0};
    // The hard pass traces one strategy, so an SPP costs less than a full BDPT sweep.
    const double weighted = 2.5 * hard_energy;
    const double fraction = std::clamp(weighted / std::max(1e-12, smooth_energy + weighted), 0.45, 0.75);
    const uint32_t hard = spp == 1 ? 1u : std::clamp(uint32_t(std::lround(spp * fraction)), 1u, spp - 1);
    // One sample in each nonempty class is the minimum budget that represents both.
    return {spp == 1 ? 1u : spp - hard, hard, smooth_energy, hard_energy};
}

[[nodiscard]] inline uint32_t strategy_count(const CompiledScene& scene, uint32_t depth) {
    if (scene.lights.empty()) return 1;
    // Infinite endpoints cannot connect directly to a lens.
    if (!depth && std::ranges::all_of(scene.lights, [](const GpuLight& l) {
            return l.type == LIGHT_ENVIRONMENT || l.type == LIGHT_PHYSICAL_SKY || l.type == LIGHT_DIRECTIONAL;
        }))
        return 1;
    return depth + 2;
}

// Select from the same double-precision bootstrap CDF on either host. Selection
// has its own PCG sequence, independent of bootstrap replay and future mutations.
inline void seed_chains(std::span<uint32_t> indices, std::span<const double> cdf, uint32_t seed, uint32_t depth) {
    PCG32 select(seed, (1ull << 40) + depth);
    for (auto& index : indices) {
        const double x = select.next_float() * cdf.back();
        index = static_cast<uint32_t>(std::upper_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
    }
}

// A pilot miss is not evidence of zero support. Reserve one mutation per eligible depth,
// then round cumulative shares (10% uniform, 90% pilot energy) to conserve the budget.
[[nodiscard]] inline std::vector<uint64_t> allocate_mutations(std::span<const double> pilot_sums, uint64_t total) {
    const uint64_t depths = pilot_sums.size();
    std::vector<uint64_t> counts(depths);
    if (!depths || !total) return counts;
    const double energy = std::accumulate(pilot_sums.begin(), pilot_sums.end(), 0.0);
    const uint64_t remaining = std::max(total, depths) - depths;
    double prefix = 0;
    uint64_t allocated = 0;
    for (size_t d = 0; d < depths; ++d) {
        prefix += pilot_sums[d];
        const double uniform = double(d + 1) / double(depths);
        const double share = energy > 0 ? 0.1 * uniform + 0.9 * (prefix / energy) : uniform;
        const uint64_t target = d + 1 == depths ? remaining : uint64_t(std::round(share * double(remaining)));
        counts[d] = 1 + target - allocated;
        allocated = target;
    }
    return counts;
}

} // namespace lucent::mmlt

namespace lucent {

[[nodiscard]] inline bool scene_has_media(const CompiledScene& scene) {
    return scene.global_medium_idx != LU_INVALID_INDEX || mmlt::uses_medium(scene);
}

// A scene-level support certificate, before any probe or pipeline selection.
// Mixed delta/SMS, spectral, volume and non-opaque measures remain eye-owned.
[[nodiscard]] inline bool scene_eligible_for_nested_bidirectional(const CompiledScene& s, const RenderConfig& cfg) {
    if (cfg.integrator != IntegratorKind::Adaptive || !cfg.unified_bidirectional || cfg.spp < 8 || cfg.max_depth < 2 ||
        cfg.firefly_clamp > 0 || !s.camera.width || !s.camera.height ||
        (s.camera.type != CAM_PERSPECTIVE && s.camera.type != CAM_THINLENS) || s.lights.empty() ||
        s.has_spectral_features || s.has_thin_glass || s.has_refractive_casters || s.has_facet_beams ||
        s.global_medium_idx != LU_INVALID_INDEX)
        return false;
    for (const auto& light : s.lights) {
        if (light.type != LIGHT_AREA_RECT && light.type != LIGHT_AREA_SPHERE && light.type != LIGHT_AREA_MESH &&
            light.type != LIGHT_ENVIRONMENT)
            return false;
    }
    bool glossy = false;
    for (const auto& i : s.instances) {
        if (mmlt::has_medium_interface(i) || i.animated_idx != LU_INVALID_INDEX ||
            i.alpha_tex_idx != LU_INVALID_INDEX || i.shape_type == SHAPE_SDF || i.shape_type == SHAPE_HAIR_CURVES)
            return false;
        if (i.material_idx == LU_INVALID_INDEX) continue;
        const auto& m = s.materials[i.material_idx];
        if (m.alpha_tex_idx != LU_INVALID_INDEX || m.type == MAT_SUBSURFACE || m.type == MAT_WAVE_OPTICS ||
            m.type == MAT_HAIR || m.type == MAT_IRIDESCENT)
            return false;
        const float roughness = m.roughness_tex_idx == LU_INVALID_INDEX ? m.roughness : 0.0f;
        glossy |= lu_nested_gloss(m.type, roughness) > 0;
    }
    return glossy;
}

} // namespace lucent
