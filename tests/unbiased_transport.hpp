#pragma once

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <lucent/render/integrator.hpp>

namespace lucent::test {

// A black half-plane against a white sky: g is either 0 or 1. Every normalized
// accepted/rejected splat on a live chain is white, even for an occluded large proposal.
inline void check_finite_chain(const auto& render) {
    auto json = parse_json(R"({
        "camera":{"width":1,"height":1,"eye":[0,0,1],"target":[0,0,0],"fov":45},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"black":{"type":"diffuse","albedo":[0,0,0]}},
        "objects":[{"type":"rectangle","material":"black","transform":{"translate":[-1,0,0]}}]
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::MMLT;
    cfg.spp = 32;
    cfg.mlt_chains = cfg.mlt_bootstrap = cfg.max_depth = 1;
    cfg.mlt_large_step_prob = 1;
    cfg.output_aovs = false;
    // Each one-point pilot sees the opposite half from its production pool.
    cfg.seed = 0;
    const auto a = render(*scene, cfg, nullptr).beauty.at(0, 0).r;
    cfg.seed = 5;
    const auto b = render(*scene, cfg, nullptr).beauty.at(0, 0).r;
    CAPTURE(a, b);
    CHECK(a == 0);
    REQUIRE(b == Catch::Approx(1));
    CHECK((a + b) / 2 == Catch::Approx(0.5));

    // Both planning depths miss. Splitting the work evenly must reproduce the
    // same finite sequence as a half-sized one-depth run, not a longer chain
    // chosen after seeing positive production mass at depth zero.
    scene->camera.width = 4;
    cfg.spp = 8;
    const auto fixed = render(*scene, cfg, nullptr);
    cfg.spp = 16;
    cfg.max_depth = 2;
    const auto planned = render(*scene, cfg, nullptr);
    for (uint32_t x = 0; x < 4; ++x) {
        CHECK(planned.beauty.at(x, 0).r == Catch::Approx(fixed.beauty.at(x, 0).r));
    }
}

// Two near-index-matched faces transmit the sky through a depth-two s=0 walk.
// Other cuts cannot connect through the delta vertices.
inline void check_hybrid_miss(const auto& render) {
    auto json = parse_json(R"({
        "camera":{"width":4,"height":4,"eye":[0,0,2],"target":[0,0,0],"fov":8},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"glass":{"type":"dielectric","ior":1.01}},
        "objects":[
            {"type":"rectangle","material":"glass","transform":{"translate":[0,0,0.5]}},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,0,0.4],"rotate_deg":[0,180,0]}}
        ]
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Hybrid;
    cfg.max_depth = 3;
    cfg.spp = 4;
    cfg.mlt_bootstrap = 1;
    cfg.output_aovs = false;
    AdaptiveStats stats;
    cfg.seed = 13; // strategy coordinate 0.203 in planning, 0.664 in production
    const auto split = render(*scene, cfg, &stats);
    CAPTURE(stats.spp_hard, stats.hard_energy);
    REQUIRE(stats.spp_hard > 0);
    CHECK(stats.hard_energy > 0);
    for (auto v : split.beauty.pixels())
        CHECK(v.is_black());
    cfg.seed = 1; // pilot miss: all paths must stay with BDPT
    const auto full = render(*scene, cfg, &stats);
    REQUIRE(stats.spp_hard == 0);
    CHECK(stats.spp_smooth == cfg.spp);
    for (auto v : full.beauty.pixels())
        CHECK(v.r == Catch::Approx(1).margin(1e-5));
}

// Midway to the focus plane the aperture projects to a disk of radius 0.05.
// Every pixel covers the complete square lamp, exactly 1% of the disk area.
inline void check_rare_bright_spot(const auto& render) {
    auto json = parse_json(R"({
        "camera":{"type":"thinlens","width":160,"height":128,"eye":[0,0,2],"target":[0,0,0],
                  "fov":1,"aperture_radius":0.1,"focus_distance":2},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"lamp":{"type":"emissive","emission":[1001,1001,1001]}},
        "objects":[{"type":"rectangle","material":"lamp","transform":{"translate":[0,0,1],
                    "scale":[0.004431135,0.004431135,1]}}]
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.max_depth = 1;
    cfg.num_threads = 4;
    cfg.sampler = SamplerKind::Independent;
    cfg.output_aovs = false;
    AdaptiveStats stats;
    const auto uniform = render(*scene, cfg, nullptr);
    cfg.adaptive_threshold = 0.1f;
    const auto adaptive = render(*scene, cfg, &stats);
    const auto pixels = adaptive.beauty.pixel_count();
    double reference = 0, mean = 0, mse = 0;
    for (size_t i = 0; i < pixels; ++i) {
        reference += uniform.beauty.pixels()[i].r;
        const double x = adaptive.beauty.pixels()[i].r;
        mean += x;
        mse += (x - 11) * (x - 11);
    }
    reference /= pixels;
    mean /= pixels;
    mse /= pixels;
    CAPTURE(reference, mean, mse, stats.avg_spp);
    CHECK(reference == Catch::Approx(11).epsilon(0.05));
    CHECK(mean == Catch::Approx(reference).epsilon(0.08));
    CHECK(mean == Catch::Approx(11).epsilon(0.08));
    // Even at the floor the worst iid MSE is 9900 * ((2/3)^2/32 + (1/3)^2/8) = 275.
    CHECK(mse < 310);
    CHECK(stats.avg_spp == double(stats.total_samples) / pixels);
    // A hit raises raw demand from 8 to 32. Pooling preserves that total within each tag.
    CHECK(stats.avg_spp > 40);
    CHECK((stats.total_samples - 40 * pixels) % 24 == 0);
    CHECK(stats.avg_spp < 48);
}

} // namespace lucent::test
