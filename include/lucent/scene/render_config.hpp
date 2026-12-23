#pragma once

#include <lucent/core/sampler.hpp>
#include <lucent/scene/gpu_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace lucent {

static_assert(uint32_t(SamplerKind::Independent) == SAMPLER_INDEPENDENT &&
              uint32_t(SamplerKind::Halton) == SAMPLER_HALTON &&
              uint32_t(SamplerKind::Stratified) == SAMPLER_STRATIFIED && uint32_t(SamplerKind::Sobol) == SAMPLER_SOBOL);

enum class IntegratorKind : uint32_t {
    Adaptive = INTEGRATOR_ADAPTIVE,
    BDPT = INTEGRATOR_BDPT,
    LightTracer = INTEGRATOR_LIGHT_TRACER,
    MMLT = INTEGRATOR_MMLT,
    Hybrid = INTEGRATOR_HYBRID,
    Normals = INTEGRATOR_NORMALS,
    Albedo = INTEGRATOR_ALBEDO,
    Depth = INTEGRATOR_DEPTH,
    BvhCost = INTEGRATOR_BVH_COST,
};

enum class PathFilter : uint32_t {
    All = 0,
    SmoothOnly = 1,
    HardOnly = 2,
    NestedMmlt = LU_NESTED_MMLT,
    NestedBdpt = LU_NESTED_BDPT,
    NestedEye
};

struct AdaptiveStats {
    uint32_t spp_smooth = 0, spp_hard = 0;
    double smooth_energy = 0, hard_energy = 0; // pilot estimates, not measured film energy
    double avg_spp = 0;                        // realized mean samples/pixel when per-pixel adaptive sampling is active
    uint64_t total_samples = 0;          // realized total samples traced when per-pixel adaptive sampling is active
    uint32_t spp_bdpt = 0, spp_mmlt = 0; // zero for bypass; total_samples counts eye samples only
    float b_tilde = 0;
};

struct RenderConfig {
    uint32_t spp = 64;
    uint32_t max_depth = 8;
    uint32_t rr_start_depth = 3;
    uint32_t seed = 1337u;
    uint32_t num_threads = 0; // 0 = hardware_concurrency
    IntegratorKind integrator = IntegratorKind::Adaptive;
    SamplerKind sampler = SamplerKind::Halton;
    bool sobol_blue_noise = true;
    const SobolPages* sobol_pages = nullptr; // Optional borrowed replay record for both adaptive epochs.
    bool output_aovs = true;
    float firefly_clamp = 0.0f; // 0 = disabled
    // MMLT parameters
    uint32_t mlt_chains = 64;
    uint32_t mlt_bootstrap = 10000;
    float mlt_large_step_prob = 0.3f;
    float mlt_sigma = 0.01f;
    // Programmatic BDPT and MMLT pass selection. Hybrid owns its partition.
    PathFilter path_filter = PathFilter::All;
    // Per-pixel variance-based adaptive sampling (0 = disabled, uniform spp)
    float adaptive_threshold = 0.0f;
    uint32_t adaptive_min_spp = 32;
    uint32_t adaptive_check_interval = 16;
    uint32_t adaptive_floor_spp = 8; // Precommit before the pilot. At or above capacity, every pixel fills the cap.
    bool unified_bidirectional = true;
    bool primary_splitting = true;
    float nested_b_tilde = 0; // internal pass parameter for NestedBdpt and NestedMmlt
};

// Precommit mixed scenes by root index, never by the result of a glass coin or suffix.
// Alternate roots reserve their only fork for a film behind a clear shell.
struct EyeForkPlan {
    bool glass = false, film = false;

    EyeForkPlan(const RenderConfig& cfg, std::span<const GpuMaterial> materials) {
        if (!cfg.primary_splitting || cfg.integrator != IntegratorKind::Adaptive || cfg.max_depth < 2 ||
            cfg.firefly_clamp > 0 || cfg.path_filter != PathFilter::All)
            return;
        for (const auto& m : materials) {
            glass |= lu_split_glass(ForkPolicy::FirstEligible, 0, m.type, m.sss_dispersion.w);
            film |= lu_split_film(m.type, m.k_extra.z);
        }
    }

    [[nodiscard]] size_t root_capacity(size_t slots) const { return (glass || film) ? slots / 3 : slots; }

    [[nodiscard]] ForkPolicy policy(uint32_t sample) const {
        if (film && (!glass || (sample & 1u))) return ForkPolicy::ReserveFilm;
        return glass ? ForkPolicy::FirstEligible : ForkPolicy::Disabled;
    }
};

// Counts are conditional on the completed base; both film shares are fixed before it.
struct AdaptiveEpochs {
    uint32_t base, capacity = 0, floor_spp = 0, seed = 0;
    std::optional<SobolPages> pages;
    float base_share = 1;

    explicit AdaptiveEpochs(const RenderConfig& cfg) : base(cfg.spp) {
        if (cfg.integrator == IntegratorKind::Adaptive && cfg.sampler == SamplerKind::Sobol && cfg.sobol_pages)
            pages = *cfg.sobol_pages;
        if (cfg.integrator != IntegratorKind::Adaptive || !(cfg.adaptive_threshold > 0) ||
            cfg.spp <= cfg.adaptive_min_spp)
            return;
        const uint64_t interval = std::max(1u, cfg.adaptive_check_interval);
        const uint64_t minimum = std::max(4u, cfg.adaptive_min_spp);
        const uint64_t aligned = (minimum + interval - 1) / interval * interval;
        if (aligned >= cfg.spp) return;
        base = uint32_t(aligned);
        capacity = cfg.spp - base;
        if (cfg.sampler == SamplerKind::Sobol) {
            if (!pages) pages = SobolPages::fresh();
            seed = pages->refinement().seed;
        } else {
            seed = cfg.seed + 0x517cc1b7u;
        }
        floor_spp = std::clamp(cfg.adaptive_floor_spp, 1u, capacity);
        // Equalize the two worst fixed-count iid inflations, at floor_spp and capacity.
        base_share = float(double(base) / (base + std::sqrt(double(floor_spp) * capacity)));
    }

    [[nodiscard]] static double priority(float hard_share) { return 1.0 + 3.0 * hard_share; }

    [[nodiscard]] uint32_t refinement(float mean, float m2, float threshold, float hard_share) const {
        const double target = double(threshold) * std::max(mean, 0.05f);
        const double needed = priority(hard_share) * 1.96 * 1.96 * m2 / ((base - 1) * target * target);
        if (needed <= base) return floor_spp;
        return needed < capacity ? std::max(floor_spp, uint32_t(std::ceil(needed))) : capacity;
    }

    static constexpr uint32_t tile_size = 8;
    static constexpr uint32_t tile_area = tile_size * tile_size;
    struct Pilot {
        GpuAdaptiveState state{};
        float hard_share = 0;
        bool partial_coverage = false;
    };

    // Only completed pilot data enter the allocator; the original M2 remains available for RSE.
    [[nodiscard]] std::array<uint32_t, tile_area> refinement_tile(std::span<const Pilot> tile, float threshold) const;

    // Pooled eye variance, but use the squared film weights: refinement samples do not
    // have the same exposure as base samples when adaptive sampling is enabled.
    [[nodiscard]] float luminance_rse(const GpuAdaptiveState& state, float film_mean) const {
        if (state.samples < 2 || !std::isfinite(state.m2) || !std::isfinite(film_mean)) return -1;
        if (film_mean <= 0) return 0;
        const auto fresh = state.samples - base;
        const float share = 1 - base_share;
        const float weight2 = base_share * base_share / base + (fresh ? share * share / fresh : 0);
        return std::sqrt(std::max(state.m2, 0.0f) / (state.samples - 1) * weight2) / film_mean;
    }
};

inline constexpr std::pair<std::string_view, IntegratorKind> integrator_kinds[] = {
    {"adaptive", IntegratorKind::Adaptive},
    {"bdpt", IntegratorKind::BDPT},
    {"lighttracer", IntegratorKind::LightTracer},
    {"mmlt", IntegratorKind::MMLT},
    {"hybrid", IntegratorKind::Hybrid},
    {"normals", IntegratorKind::Normals},
    {"albedo", IntegratorKind::Albedo},
    {"depth", IntegratorKind::Depth},
    {"bvh", IntegratorKind::BvhCost},
};

[[nodiscard]] constexpr std::optional<IntegratorKind> try_parse_integrator_kind(std::string_view name) noexcept {
    for (const auto& [key, kind] : integrator_kinds)
        if (key == name) return kind;
    return std::nullopt;
}

[[nodiscard]] constexpr IntegratorKind parse_integrator_kind(std::string_view name) {
    if (auto kind = try_parse_integrator_kind(name)) return *kind;
    throw std::invalid_argument("unknown integrator: " + std::string(name));
}

[[nodiscard]] constexpr std::string_view integrator_kind_name(IntegratorKind kind) {
    for (const auto& [name, value] : integrator_kinds)
        if (value == kind) return name;
    throw std::invalid_argument("unknown integrator kind");
}

[[nodiscard]] constexpr std::optional<SamplerKind> try_parse_sampler_kind(std::string_view name) noexcept {
    if (name == "independent") return SamplerKind::Independent;
    if (name == "halton") return SamplerKind::Halton;
    if (name == "stratified") return SamplerKind::Stratified;
    if (name == "sobol") return SamplerKind::Sobol;
    return std::nullopt;
}

[[nodiscard]] constexpr SamplerKind parse_sampler_kind(std::string_view name) {
    if (auto kind = try_parse_sampler_kind(name)) return *kind;
    throw std::invalid_argument("unknown sampler: " + std::string(name));
}

} // namespace lucent
