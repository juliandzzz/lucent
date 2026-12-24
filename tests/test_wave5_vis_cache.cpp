#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/render/integrator.hpp>
#include <lucent/scene/vis_cache.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

using Catch::Approx;
using namespace lucent;

namespace {

struct Moments {
    double sum = 0, squares = 0;
    size_t n = 0;

    void add(double value) {
        sum += value;
        squares += value * value;
        ++n;
    }
    double mean() const { return sum / n; }
    double second() const { return squares / n; }
    double variance() const { return second() - mean() * mean(); }
    double se() const { return std::sqrt(variance() / (n - 1)); }
};

CompiledScene scene_from(const char* json) {
    auto input = parse_json(json);
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene_has_local_lights(*scene));
    return std::move(*scene);
}

// The first directional hits the black overhang 1 mm inside its edge.
CompiledScene shadow_box() {
    return scene_from(R"({
        "camera":{"width":32,"height":32,"eye":[0,0,0.4],"target":[0,0,0],"fov":0.08},
        "lights":[{"type":"directional","direction":[1,0,1],"radiance":[12,12,12]},
                  {"type":"directional","direction":[-1,0,1],"radiance":[1,1,1]}],
        "materials":{"floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
                     "wall":{"type":"diffuse","albedo":[0,0,0]}},
        "objects":[{"type":"rectangle","material":"floor","transform":{"scale":[1,1,1]}},
                   {"type":"rectangle","material":"wall","transform":{"translate":[0.4,0,0.5],"scale":[0.101,1,1]}}]
    })");
}

// A known 32+96 budget fixes the two film shares before the pilot. Subtract the
// identical uniform pilot to measure refinement alone, not a pooled film statistic.
double compare(const CompiledScene& scene, double target, bool check_guides = false) {
    const AccelScene accel(scene);
    RenderConfig cfg;
    cfg.sampler = SamplerKind::Independent;
    cfg.num_threads = 4;
    cfg.unified_bidirectional = false;
    cfg.output_aovs = check_guides;
    cfg.max_depth = 2;
    cfg.spp = 128;
    cfg.adaptive_min_spp = 32;
    cfg.adaptive_floor_spp = 96;
    cfg.adaptive_threshold = 0.01f;
    const AdaptiveEpochs epochs(cfg);
    REQUIRE(epochs.base_share == 0.25f);
    AdaptiveStats stats;
    const auto film = render_cpu(accel, cfg, &stats);
    REQUIRE(stats.total_samples == cfg.spp * film.beauty.pixel_count());
    if (check_guides) {
        cfg.num_threads = 1;
        const auto serial = render_cpu(accel, cfg);
        auto same = [](const Image& a, const Image& b) {
            return std::ranges::equal(a.pixels(), b.pixels(),
                                      [](Color3f x, Color3f y) { return x.r == y.r && x.g == y.g && x.b == y.b; });
        };
        CHECK(same(serial.beauty, film.beauty));
        CHECK(same(serial.rse, film.rse));
        CHECK(film.first_albedo.at(0, 0).r == Approx(0.8).margin(1e-5));
        CHECK(same(film.diffuse(), film.beauty));
    }
    cfg.adaptive_threshold = 0;
    cfg.spp = epochs.base;
    const auto pilot = render_cpu(accel, cfg);
    cfg.spp = epochs.capacity;
    cfg.seed = epochs.seed;
    const auto analytic = render_cpu(accel, cfg);
    Moments fresh, base, full;
    for (size_t i = 0; i < film.beauty.pixel_count(); ++i) {
        const double total = film.beauty.pixels()[i].r;
        full.add(total);
        fresh.add((total - epochs.base_share * pilot.beauty.pixels()[i].r) / (1 - epochs.base_share));
        base.add(analytic.beauty.pixels()[i].r);
    }
    CAPTURE(target, full.mean(), full.se(), fresh.mean(), fresh.se(), base.mean(), base.se());
    CHECK(std::abs(full.mean() - target) < 4 * full.se());
    CHECK(std::abs(fresh.mean() - target) < 4 * fresh.se());
    CHECK(std::abs(base.mean() - target) < 4 * base.se());
    return base.variance() / fresh.variance();
}

} // namespace

TEST_CASE("Frozen visibility reallocates blocked directional tickets across a global tile barrier", "[wave5-vis]") {
    const double gain = compare(shadow_box(), 0.8 / (std::numbers::pi * std::sqrt(2.0)), true);
    CHECK(gain > 2.0);
}

TEST_CASE("Guarded NEE and BSDF hits integrate the same two finite panels", "[wave5-vis]") {
    // The bright atom is hidden behind two unit-radiance rectangles. At the
    // receiver the pair subtends a square [-1,1]^2 at height 1. Its projected
    // solid angle is 2 sqrt(2) atan(1/sqrt(2)); footprint corrections are O(1e-7).
    const auto scene = scene_from(R"({
        "camera":{"width":32,"height":32,"eye":[0,0,0.4],"target":[0,0,0],"fov":0.08},
        "lights":[{"type":"directional","direction":[0.5,0,1],"radiance":[12,12,12]}],
        "materials":{"floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
                     "panel":{"type":"emissive","emission":[1,1,1]}},
        "objects":[{"type":"rectangle","material":"floor","transform":{"scale":[1,1,1]}},
                   {"type":"rectangle","material":"panel","transform":{"translate":[0.5,0,1],"rotate_deg":[0,180,0],"scale":[0.5,1,1]}},
                   {"type":"rectangle","material":"panel","transform":{"translate":[-0.5,0,1],"rotate_deg":[0,180,0],"scale":[0.5,1,1]}}]
    })");
    const double projected = 2 * std::sqrt(2.0) * std::atan(1 / std::sqrt(2.0));
    compare(scene, 0.8 * projected / std::numbers::pi);
}

TEST_CASE("A raw 0.80 white furnace is conserved with a null NEE category", "[wave5-vis][furnace]") {
    const auto scene = scene_from(R"({
        "camera":{"width":32,"height":32,"eye":[0,0,0.4],"target":[0,0,0],"fov":0.08},
        "environment":{"type":"constant","color":[1,1,1]},
        "lights":[{"type":"directional","direction":[0,0,-1],"radiance":[20,20,20]}],
        "materials":{"floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]}},
        "objects":[{"type":"rectangle","material":"floor","transform":{"scale":[1,1,1]}}]
    })");
    compare(scene, 0.8);
}

TEST_CASE("A 2 mm shadow-edge transfer preserves the integral and bounds the second moment", "[wave5-vis]") {
    const auto scene = shadow_box();
    const AccelScene accel(scene);
    const Vec3f x{}, shifted{0.002f, 0, 0}, center = scene.world_bounds.centroid();
    const auto face = vis::face({0, 0, 1});
    const auto id = vis::index(x - center, face);
    REQUIRE(id == vis::index(shifted - center, face));
    CHECK(id != vis::index(x - center, vis::face({0, 0, -1})));
    std::vector<GpuVisCell> cells(vis::cell_count);
    auto& cell = cells[id];
    float global[2], score[2];
    bool dark[2], open[2];
    for (unsigned j = 0; j < 2; ++j) {
        const auto& light = scene.lights[j];
        const Vec3f d = from_gpu_vec3(light.dir_power);
        global[j] = light.selection_prob;
        score[j] = 0.8f * kInvPi * d.z * light.radiance.x;
        dark[j] = !accel.occluded({x, d});
        open[j] = !accel.occluded({shifted, d});
    }
    REQUIRE_FALSE(dark[0]);
    REQUIRE(dark[1]);
    REQUIRE(open[0]);
    REQUIRE(open[1]);
    const float inv = 1 / (score[0] + score[1]);
    auto draw = [&](float u, const GpuVisCell* frozen) {
        vis::Replay q{};
        return vis::select(2, global, score, inv, scene.local_light_slot_map.data(), u, q, frozen);
    };
    for (unsigned i = 0; i < 512; ++i) {
        auto d = draw((i + 0.5f) / 512, nullptr);
        const auto trial = vis::visit(cell, face, d, inv);
        if (dark[d.category]) {
            const Color3f value{score[d.category] / d.probability};
            vis::observe(cells.data(), x - center, vis::encode(trial, value), Color3f::white());
        }
    }
    CHECK(cell.visits[0] + cell.visits[1] == 512);
    CHECK(cell.visits[0] > cell.visits[1]);
    CHECK(cell.energy[0] == 0);
    CHECK(cell.energy[1] > 0);
    vis::freeze(cells.data(), 2);
    CHECK(double(cell.alpha) / double(vis::tickets) == Approx(0.5 * 512 / (512 + 32)).margin(1e-5));

    // Enumerate the entire sampling measure under both laws, with no Monte Carlo tolerance.
    auto integrate = [&](const GpuVisCell* frozen, const bool* visible) {
        Moments result;
        for (unsigned i = 0; i < vis::tickets; ++i) {
            const auto d = draw(float(i) / float(vis::tickets), frozen);
            result.add(visible[d.category] ? double(score[d.category]) / d.probability : 0);
        }
        return result;
    };
    const auto a = integrate(nullptr, dark), b = integrate(&cell, dark);
    const auto c = integrate(nullptr, open), d = integrate(&cell, open);
    CHECK(a.mean() == Approx(score[1]).margin(1e-10));
    CHECK(b.mean() == Approx(a.mean()).margin(1e-10));
    CHECK(c.mean() == Approx(double(score[0]) + score[1]).margin(1e-10));
    CHECK(d.mean() == Approx(c.mean()).margin(1e-10));
    CHECK(a.variance() / b.variance() > 2);
    CHECK(d.variance() > c.variance());
    CHECK(d.second() <= 2 * c.second());
}

TEST_CASE("Sky overlap, delta sentinels and overflow obey the guarded ticket contract", "[wave5-vis]") {
    static_assert(vis::cell_count * sizeof(GpuVisCell) + (1u << 20) * sizeof(uint32_t) <= 6u << 20);
    CHECK_FALSE(vis::eligible(1, 3));
    CHECK_FALSE(vis::eligible(17, 17));
    CHECK(vis::eligible(16, 18));
    std::vector<GpuVisCell> cells(vis::cell_count);
    // A directional, sky disk/upper/lower and a point. Only sky outcomes have replay slots.
    constexpr unsigned char slot[]{255, 0, 1, 2, 255};
    constexpr float g[]{0.4f, 0.16f, 0.20f, 0.04f, 0.20f};
    auto& cell = cells[0];
    cell.visits[2] = 10000000;
    cell.energy[2] = 10000000;
    auto& failed = cells[1];
    failed.energy[0] = std::numeric_limits<uint32_t>::max();
    failed.visits[0] = 1;
    vis::accumulate(failed, failed.energy[0], 10);
    vis::freeze(cells.data(), 5);
    REQUIRE(cell.alpha == vis::tickets / 2);
    REQUIRE(failed.alpha == 0);
    REQUIRE(cells[2].alpha == 0);
    auto counts = [&](const GpuVisCell* proposal) {
        std::array<unsigned, 5> bins{};
        std::array<float, 5> pdf{};
        vis::Replay replay{};
        for (unsigned i = 0; i < vis::tickets; ++i) {
            const auto draw = vis::select(5, g, g, 1, slot, float(i) / float(vis::tickets), replay, proposal);
            ++bins[draw.category];
            pdf[draw.category] = draw.probability;
        }
        for (unsigned j = 0; j < 5; ++j) {
            CHECK(bins[j] > 0);
            CHECK(pdf[j] == float(bins[j]) / float(vis::tickets));
            if (slot[j] != 255) CHECK(replay.pdf(slot[j]) == pdf[j]);
        }
        GpuLight sky{};
        sky.dir_power = {0, 1, 0, 0.2f};
        const float overlap = eval_sky_local_pdf(sky, {0, 1, 0}, replay.pdf(0), replay.pdf(1), replay.pdf(2));
        const double omega = 2 * std::numbers::pi * (1 - std::cos(0.2));
        CHECK(overlap == Approx(pdf[1] / omega + pdf[2] * kInv2Pi).epsilon(1e-5));
        return bins;
    };
    const auto baseline = counts(nullptr), guarded = counts(&cell);
    CHECK(counts(&failed) == baseline);
    for (unsigned i = 0; i < 5; ++i)
        CHECK(2 * guarded[i] >= baseline[i]);
    CHECK(guarded[2] > baseline[2]);
}
