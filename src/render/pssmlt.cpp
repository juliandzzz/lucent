#include <lucent/render/integrator.hpp>

#include "bdpt_internal.hpp"

#include <lucent/core/sampler.hpp>
#include <lucent/core/thread_pool.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <span>
#include <vector>

namespace lucent {
namespace {

using detail::MmltContribution;
using detail::MmltSamples;
using Splats = std::span<std::atomic<float>>;

float perturb(float x, uint32_t dim, PCG32& rng) {
    // Split the uniform into an independent sign and log-distance, as in Metal.
    // Use a wider symmetric step on hero wavelength (slot 5) to avoid monochromatic blotches
    // on non-dispersive surfaces while still resolving narrow spectral caustics.
    const float r = rng.next_float();
    const float distance = r < 0.5f ? r * 2 : r * 2 - 1;
    const float step = dim == 5u ? std::exp2(5.0f * distance - 6.0f) : std::exp2(6.0f * distance - 12.0f);
    x += r < 0.5f ? step : -step;
    return std::min(x - std::floor(x), kOneMinusEpsilon);
}

void splat(Splats splats, const MmltContribution& c, float weight) {
    if (!(weight > 0 && c.intensity > 0)) return;
    const double scale = static_cast<double>(weight) / c.intensity;
    for (size_t k = 0; k < 3; ++k)
        atomic_add_float(splats[3 * c.pixel + k], static_cast<float>(c.value[k] * scale));
}

struct DepthSampler {
    const AccelScene& accel;
    const RenderConfig& config;
    uint32_t depth;
    PathFilter filter;
    uint32_t active_count;
    uint32_t strategies = mmlt::strategy_count(accel.scene(), depth);
    uint64_t stream_base = static_cast<uint64_t>(depth) << 33;
    float b_tilde = 0;

    MmltContribution propose(PCG32& rng, const MmltSamples& current, MmltSamples& next, bool large) const {
        // The active set must be independent of strategy and path termination.
        for (uint32_t j = 0; j < active_count; ++j) {
            const uint32_t i = lu_mmlt_index(j, depth);
            next[i] = large ? rng.next_float() : perturb(current[i], i, rng);
        }
        return detail::evaluate_mmlt_strategy(accel, depth, strategies, next, filter, b_tilde);
    }

    MmltContribution replay(uint32_t seed, uint32_t index, MmltSamples& u) const {
        PCG32 rng(seed, stream_base + index + (static_cast<uint64_t>(filter) << 38));
        return propose(rng, u, u, true);
    }

    std::vector<double> pool(uint32_t seed, uint32_t count) const {
        std::vector<double> scores(count);
        parallel_for(
            count,
            [&](uint32_t index, uint32_t) {
                MmltSamples u{};
                scores[index] = replay(seed, index, u).intensity;
            },
            config.num_threads);
        return scores;
    }

    void run_chain(uint32_t chain, uint32_t index, uint64_t steps, Splats splats) const {
        // Even chains seeded by the same bootstrap path need independent futures.
        PCG32 rng(config.seed, stream_base + (1ull << 32) + chain);
        MmltSamples samples[2]{};
        uint32_t active = 0;
        auto current = replay(config.seed, index, samples[active]);
        for (uint64_t i = 0; i < steps; ++i) {
            const bool large = rng.next_float() < config.mlt_large_step_prob;
            const auto next = propose(rng, samples[active], samples[1 - active], large);
            const float a = current.intensity > 0 ? std::min(1.0f, next.intensity / current.intensity) : 1.0f;
            splat(splats, next, a);
            splat(splats, current, 1.0f - a);
            if (rng.next_float() < a) {
                active = 1 - active;
                current = next;
            }
        }
    }

    void render(uint64_t mutations, Splats splats, Image& beauty) const {
        auto cdf = pool(config.seed, std::max(1u, config.mlt_bootstrap));
        std::partial_sum(cdf.begin(), cdf.end(), cdf.begin());
        if (!(cdf.back() > 0)) return;
        const auto chains = static_cast<uint32_t>(std::min<uint64_t>(mutations, std::max(1u, config.mlt_chains)));
        std::vector<uint32_t> seeds(chains);
        mmlt::seed_chains(seeds, cdf, config.seed, depth);
        parallel_for(
            chains,
            [&](uint32_t chain, uint32_t) {
                const uint64_t steps = mutations / chains + (chain < mutations % chains);
                run_chain(chain, seeds[chain], steps, splats);
            },
            config.num_threads);

        // Only the mass of the pool that seeded these chains cancels the CDF selection probability.
        const double b0 = cdf.back() / cdf.size();
        const float scale = static_cast<float>(beauty.pixel_count() * b0 / mutations);
        for (size_t p = 0; p < beauty.pixel_count(); ++p) {
            for (size_t k = 0; k < 3; ++k) {
                auto& s = splats[3 * p + k];
                beauty.pixels()[p][k] += s.load(std::memory_order_relaxed) * scale;
                s.store(0, std::memory_order_relaxed);
            }
        }
    }
};

struct DepthSweep {
    std::vector<DepthSampler> depths;
    std::vector<double> sums;
    double energy = 0;
    mmlt::NestedPlan nested;

    DepthSweep(const AccelScene& accel, const RenderConfig& config, PathFilter filter, uint32_t count, bool volumes) {
        const auto n = mmlt::pilot_count(config);
        std::vector<float> scores;
        for (uint32_t d = mmlt::first_depth(filter); d < count; ++d) {
            depths.push_back({accel, config, d, filter, lu_mmlt_active_size(d, volumes)});
            const auto pilot = depths.back().pool(mmlt::pilot_seed(config), n);
            if (filter == PathFilter::NestedMmlt) scores.insert(scores.end(), pilot.begin(), pilot.end());
            sums.push_back(std::accumulate(pilot.begin(), pilot.end(), 0.0));
        }
        energy = std::accumulate(sums.begin(), sums.end(), 0.0) / n;
        if (filter == PathFilter::NestedMmlt) {
            nested = mmlt::nested_plan(config, scores);
            for (auto& depth : depths)
                depth.b_tilde = nested.split.b_tilde;
        }
    }

    void add_to(Image& beauty, uint32_t spp) const {
        if (!spp || depths.empty()) return;
        const auto budget =
            mmlt::allocate_mutations(nested.active() ? nested.masses : sums, beauty.pixel_count() * spp);
        std::vector<std::atomic<float>> splats(3 * beauty.pixel_count());
        for (size_t i = 0; i < depths.size(); ++i) {
            if (budget[i]) depths[i].render(budget[i], splats, beauty);
        }
    }
};

AovBuffers initial_film(const AccelScene& accel, RenderConfig config) {
    const auto& camera = accel.scene().camera;
    if (!config.output_aovs || !config.max_depth || !config.spp)
        return {camera.width, camera.height, config.output_aovs};
    // Radiance-biased MLT visits cannot estimate uniform primary-ray AOVs.
    config.spp = config.max_depth = 1;
    config.integrator = IntegratorKind::Albedo;
    auto result = render_pathtracer_cpu(accel, config);
    result.beauty.fill({});
    return result;
}

} // namespace

AovBuffers render_mmlt_cpu(const AccelScene& accel, const RenderConfig& config) {
    auto result = initial_film(accel, config);
    if (!config.spp || !config.max_depth || result.beauty.empty()) return result;
    const auto count = std::min(config.max_depth, mmlt::max_depths);
    DepthSweep(accel, config, config.path_filter, count, scene_has_media(accel.scene()))
        .add_to(result.beauty, config.spp);
    return result;
}

AovBuffers detail::render_nested_cpu(const AccelScene& accel, const RenderConfig& config, AdaptiveStats* stats) {
    const uint32_t count = std::min(config.max_depth, mmlt::max_depths);
    const DepthSweep sweep(accel, config, PathFilter::NestedMmlt, count, false);
    const auto& plan = sweep.nested;
    if (!plan.active()) return render_pathtracer_cpu(accel, config, stats);

    AdaptiveStats eye_stats;
    auto result = render_pathtracer_cpu(accel, plan.eye(config), &eye_stats);
    if (stats) {
        *stats = plan.split;
        stats->avg_spp = eye_stats.avg_spp;
        stats->total_samples = eye_stats.total_samples;
    }
    auto aux = config;
    aux.integrator = IntegratorKind::BDPT;
    aux.seed = mmlt::bdpt_seed(config);
    aux.output_aovs = false;
    aux.max_depth = count;
    aux.spp = plan.split.spp_bdpt;
    aux.path_filter = PathFilter::NestedBdpt;
    aux.nested_b_tilde = plan.split.b_tilde;
    {
        Image residual = render_bdpt_cpu(accel, aux).beauty;
        sweep.add_to(residual, plan.split.spp_mmlt);
        for (size_t i = 0; i < result.beauty.pixel_count(); ++i) {
            const auto c = residual.pixels()[i];
            result.beauty.pixels()[i] += c;
            if (result.has_split_aovs()) result.caustic().pixels()[i] += c;
        }
    }
    return result;
}

AovBuffers render_hybrid_cpu(const AccelScene& accel, const RenderConfig& config, AdaptiveStats* stats) {
    const auto& scene = accel.scene();
    const auto count = config.max_depth;
    const bool probe = config.spp && scene.camera.width && scene.camera.height && mmlt::can_split(scene, count);
    const bool volumes = scene_has_media(scene);
    const DepthSweep hard(accel, config, PathFilter::HardOnly, probe ? count : 0, volumes);
    const double smooth_energy =
        hard.energy > 0 ? DepthSweep(accel, config, PathFilter::SmoothOnly, 3, volumes).energy : 0;
    const auto split = mmlt::hybrid_split(config.spp, smooth_energy, hard.energy);
    if (stats) *stats = split;

    auto smooth = config;
    smooth.integrator = IntegratorKind::BDPT;
    smooth.sampler = SamplerKind::Halton;
    smooth.firefly_clamp = 0;
    smooth.spp = split.spp_smooth;
    smooth.path_filter = split.spp_hard ? PathFilter::SmoothOnly : PathFilter::All;
    auto result = render_bdpt_cpu(accel, smooth);
    hard.add_to(result.beauty, split.spp_hard);
    return result;
}

} // namespace lucent
