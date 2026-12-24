#pragma once

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <lucent/render/integrator.hpp>

#include <algorithm>
#include <string_view>
#include <cmath>
#include <utility>

namespace lucent::test {

inline CompiledScene aov_scene(std::string_view text) {
    auto json = parse_json(text);
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    return std::move(*scene);
}

// The center sees the back of the red wall through two tilted glass interfaces.
// Above the pane the lamp is directly visible; below it the wall is unobstructed.
inline CompiledScene denoising_scene() {
    return aov_scene(R"({
        "camera":{"width":15,"height":15,"eye":[0,0,3],"target":[0,0,0],"fov":40},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{
            "wall":{"type":"diffuse","albedo":[0.8,0.05,0.05]},
            "glass":{"type":"dielectric","ior":1.5,"albedo":[1,1,1]},
            "lamp":{"type":"emissive","emission":[6,3,2]}
        },
        "objects":[
            {"type":"rectangle","material":"wall","transform":{"rotate_deg":[0,180,0],"scale":[2,2,1]}},
            {"type":"cube","material":"glass","transform":{
                "translate":[0,0,1.25],"rotate_deg":[0,30,0],"scale":[1.1,0.5,0.06]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0,0.36,1.5],"scale":[0.16,0.12,1]}}
        ]
    })");
}

inline void check_split_energy(const AovBuffers& film) {
    REQUIRE(film.has_split_aovs());
    for (size_t i = 0; i < film.beauty.pixel_count(); ++i) {
        CAPTURE(i);
        Color3f sum;
        for (const auto& img : film.split)
            sum += img.pixels()[i];
        const auto error = film.beauty.pixels()[i] - sum;
        REQUIRE(error.is_finite());
        REQUIRE(std::max({std::abs(error.r), std::abs(error.g), std::abs(error.b)}) < 1e-4f);
    }
}

inline void check_caustic_aov(const auto& render) {
    // The entire crop is in the opaque shadow. Only manifold NEE can reach the point source at depth two.
    const auto scene = aov_scene(R"({
        "camera":{"width":6,"height":6,"eye":[0,0.45,1.2],"target":[0,-0.5,0],"fov":2},
        "lights":[{"type":"point","position":[0,1.4,0],"power":[120,120,120]}],
        "materials":{"floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},"glass":{"type":"dielectric","ior":1.5}},
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[2,2,1]}},
            {"type":"sphere","material":"glass","center":[0,0.30,0],"radius":0.25}
        ]
    })");
    REQUIRE(scene.has_refractive_casters);
    RenderConfig cfg;
    cfg.spp = 32;
    cfg.max_depth = 2;
    cfg.firefly_clamp = 8;
    const auto film = render(scene, cfg, nullptr);
    check_split_energy(film);
    float energy = 0;
    for (size_t i = 0; i < film.beauty.pixel_count(); ++i) {
        energy += film.caustic().pixels()[i].luminance();
        REQUIRE(film.diffuse().pixels()[i].is_black());
    }
    REQUIRE(energy > 0);
}

inline void check_eye_rse(const auto& render) {
    // A unit emitter covers half a pixel. Its Bernoulli sample variance is known from the measured mean.
    const auto scene = aov_scene(R"({
        "camera":{"width":1,"height":1,"eye":[0,0,2],"target":[0,0,0],"fov":10},
        "materials":{"lamp":{"type":"emissive","emission":[1,1,1]}},
        "objects":[{"type":"rectangle","material":"lamp","transform":{"translate":[1,0,0]}}]
    })");
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.max_depth = 1;
    const auto film = render(scene, cfg, nullptr);
    check_split_energy(film);
    const float p = film.beauty.at(0, 0).r;
    REQUIRE(p > 0);
    REQUIRE(p < 1);
    CHECK(film.rse.at(0, 0).r == Catch::Approx(std::sqrt((1 - p) / ((cfg.spp - 1) * p))).margin(1e-5f));

    cfg.adaptive_threshold = 1e6f; // Minimum refinement with a different exposure.
    const AdaptiveEpochs epochs(cfg);
    const auto adaptive = render(scene, cfg, nullptr);
    check_split_energy(adaptive);
    cfg.spp = epochs.base;
    const float base = render(scene, cfg, nullptr).beauty.at(0, 0).r;
    const float mean = adaptive.beauty.at(0, 0).r;
    const float b = epochs.base_share;
    const float n = float(epochs.floor_spp), total = epochs.base + n;
    const float fresh_hits = std::round(n * (mean - b * base) / (1 - b));
    const float pooled = (base * epochs.base + fresh_hits) / total;
    const float variance = pooled * (1 - pooled) * total / (total - 1);
    const float error = std::sqrt(variance * (b * b / epochs.base + (1 - b) * (1 - b) / n)) / mean;
    CHECK(adaptive.rse.at(0, 0).r == Catch::Approx(error).margin(1e-5f));
}

inline void check_long_chain(const auto& render) {
    const auto scene = aov_scene(R"({
        "camera":{"width":1,"height":1,"eye":[0,0,3],"target":[0,0,0],"fov":2},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"wall":{"type":"diffuse","albedo":[0.8,0.05,0.05]},"glass":{"type":"dielectric","ior":1.0}},
        "objects":[
            {"type":"rectangle","material":"wall"},
            {"type":"cube","material":"glass","transform":{"translate":[0,0,2],"scale":[1,1,0.06]}},
            {"type":"cube","material":"glass","transform":{"translate":[0,0,1],"scale":[1,1,0.06]}}
        ]
    })");
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.unified_bidirectional = false;
    cfg.rr_start_depth = cfg.max_depth; // Isolate four straight interfaces, without a roulette fallback.
    const auto film = render(scene, cfg, nullptr);
    check_split_energy(film);
    CHECK(film.albedo.at(0, 0).g == Catch::Approx(0.05f));
    CHECK(film.transmission().at(0, 0).r > 0);
    CHECK(film.specular().at(0, 0).is_black());
}

inline void check_indirect_caustic(const auto& render) {
    // A mirror to the side of the crop returns sky along D-S paths; direct sky is still diffuse.
    const auto scene = aov_scene(R"({
        "camera":{"width":3,"height":3,"eye":[0,0,2],"target":[0,0,0],"fov":5},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"wall":{"type":"diffuse","albedo":[0.8,0.8,0.8]},"mirror":{"type":"conductor","albedo":[1,1,1]}},
        "objects":[
            {"type":"rectangle","material":"wall"},
            {"type":"rectangle","material":"mirror","transform":{"translate":[1,0,1],"rotate_deg":[0,-90,0],"scale":[2,2,1]}}
        ]
    })");
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.max_depth = 3;
    cfg.unified_bidirectional = false;
    const auto film = render(scene, cfg, nullptr);
    check_split_energy(film);
    CHECK(film.diffuse().at(1, 1).r > 0);
    CHECK(film.caustic().at(1, 1).r > 0);
    CHECK(film.specular().at(1, 1).is_black());
}

inline void check_volume_aov(const auto& render) {
    auto scene = aov_scene(R"({
        "camera":{"width":3,"height":3,"eye":[0,0,2],"target":[0,0,0],"fov":2},
        "materials":{"lamp":{"type":"emissive","emission":[1,1,1]}},
        "objects":[{"type":"rectangle","material":"lamp"}],
        "lights":[{"type":"point","position":[0.5,0,1],"power":[10,10,10]}],
        "media":{
            "glow":{"type":"homogeneous","emission":[0.5,0.25,1]},
            "fog":{"type":"homogeneous","sigma_s":[1,1,1],"sigma_a":[0.1,0.1,0.1]}
        },
        "global_medium":"glow"
    })");
    RenderConfig cfg;
    cfg.spp = 32;
    cfg.max_depth = 3;
    const auto glow = render(scene, cfg, nullptr);
    check_split_energy(glow);
    CHECK(glow.volume().at(1, 1).r == Catch::Approx(1.0f).margin(0.001f));
    CHECK(glow.emission().at(1, 1).r == Catch::Approx(1.0f));
    REQUIRE(scene.media.size() == 2);
    scene.global_medium_idx = 1u - scene.global_medium_idx;
    const auto fog = render(scene, cfg, nullptr);
    check_split_energy(fog);
    CHECK(fog.volume().at(1, 1).r > 0);
    CHECK(fog.diffuse().at(1, 1).is_black());
}

inline void check_glossy_surfaces(const auto& render) {
    auto scene = aov_scene(R"({
        "camera":{"width":3,"height":3,"eye":[0,0,2],"target":[0,0,0],"fov":10},
        "environment":{"type":"constant","color":[1,1,1]},
        "textures":{"metallic":{"type":"constant","value":[0.75,0.75,0.75]}},
        "materials":{
            "steel":{"type":"rough_conductor","roughness":0.31,"albedo":[0.7,0.7,0.7]},
            "alloy":{"type":"principled","metallic":0.75,"roughness":0.31},
            "mapped":{"type":"principled","metallic":"metallic","roughness":0.31},
            "glass":{"type":"rough_dielectric","roughness":0.31,"ior":1.5}
        },
        "objects":[{"type":"rectangle","material":"steel"}]
    })");
    RenderConfig cfg;
    cfg.spp = 32;
    cfg.unified_bidirectional = false;
    for (uint32_t i = 0; i < scene.materials.size(); ++i) {
        CAPTURE(i, scene.materials[i].type);
        scene.instances[0].material_idx = i;
        const auto film = render(scene, cfg, nullptr);
        check_split_energy(film);
        CHECK(film.specular().at(1, 1).r > 0);
        CHECK(film.diffuse().at(1, 1).is_black());
        CHECK(film.normal.at(1, 1).b == Catch::Approx(1.0f));
        CHECK(film.demod_weight[4] == 0.f);
    }
}

inline void check_planar_albedo_edge(const auto& render) {
    const auto scene = aov_scene(R"({
        "camera":{"width":1,"height":1,"eye":[0,0,2],"target":[0,0,0],"fov":10},
        "materials":{"dark":{"albedo":[0,0,0]},"light":{"albedo":[1,1,1]}},
        "objects":[
            {"type":"rectangle","material":"dark","transform":{"translate":[-1,0,0]}},
            {"type":"rectangle","material":"light","transform":{"translate":[1,0,0]}}
        ]
    })");
    RenderConfig cfg;
    cfg.max_depth = 1;
    cfg.adaptive_threshold = 0.1f; // Zero radiance: minimum refinement after the base.
    const auto film = render(scene, cfg, nullptr);
    CHECK(film.first_normal.at(0, 0).b == Catch::Approx(1));
    CHECK(film.first_albedo.at(0, 0).r == Catch::Approx(0.5f).margin(0.15f));
    CHECK(film.demod_weight[0] == 0.f);
}

inline void check_subsurface_aov(const auto& render) {
    const auto scene = aov_scene(R"({
        "camera":{"width":7,"height":7,"eye":[0,0,2.5],"target":[0,0,0],"fov":35},
        "lights":[{"type":"point","position":[1.5,1.5,2.0],"power":[120,120,120]}],
        "environment":{"type":"constant","color":[0.3,0.3,0.3]},
        "materials":{
            "wax":{"type":"subsurface","albedo":[0.85,0.65,0.35],"mfp":[0.25,0.12,0.06],"ior":1.45,"roughness":0.15},
            "mirror":{"type":"conductor","eta":[0.2,0.2,0.2],"k":[4,4,4]}
        },
        "objects":[{"type":"sphere","material":"wax","center":[0,0,0],"radius":0.75}]
    })");
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.max_depth = 6;
    cfg.unified_bidirectional = false;
    const auto film = render(scene, cfg, nullptr);
    check_split_energy(film);
    float sss_energy = 0, spec_energy = 0;
    for (uint32_t y = 2; y <= 4; ++y) {
        for (uint32_t x = 2; x <= 4; ++x) {
            sss_energy += film.subsurface().at(x, y).luminance();
            spec_energy += film.specular().at(x, y).luminance();
            CHECK(film.diffuse().at(x, y).is_black());
        }
    }
    CHECK(sss_energy > 0.1f);
    CHECK(spec_energy > 0.0f);

    // A mirror reflection of the subsurface sphere must stay in specular, not leak into subsurface.
    auto reflected = aov_scene(R"({
        "camera":{"width":3,"height":3,"eye":[0,0,2.5],"target":[0,0,0],"fov":10},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{
            "wax":{"type":"subsurface","albedo":[0.85,0.65,0.35],"mfp":[0.25,0.12,0.06],"ior":1.45,"roughness":0.15},
            "mirror":{"type":"conductor","eta":[0.2,0.2,0.2],"k":[4,4,4]}
        },
        "objects":[
            {"type":"rectangle","material":"mirror","transform":{"scale":[2,2,1]}},
            {"type":"sphere","material":"wax","center":[0,0,4.5],"radius":1.0}
        ]
    })");
    const auto refl_film = render(reflected, cfg, nullptr);
    check_split_energy(refl_film);
    CHECK(refl_film.specular().at(1, 1).luminance() > 0.0f);
    CHECK(refl_film.subsurface().at(1, 1).is_black());
}

inline void check_denoising_aovs(const auto& render) {
    const auto scene = denoising_scene();
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 64;
    cfg.adaptive_threshold = 0.1f;
    cfg.output_aovs = true;
    const auto film = render(scene, cfg, nullptr);
    check_split_energy(film);
    REQUIRE(film.demod_weight.size() == film.beauty.pixel_count());
    CHECK(film.demod_weight[12 * film.beauty.width() + 7] == Catch::Approx(1.0f));
    CHECK(film.demod_weight[7 * film.beauty.width() + 7] == 0.f); // Glass, even when the guide reaches the wall.
    for (const Image* im :
         {&film.beauty, &film.albedo, &film.normal, &film.first_albedo, &film.first_normal, &film.rse}) {
        REQUIRE(im->width() == scene.camera.width);
        REQUIRE(im->height() == scene.camera.height);
    }

    const auto wall = film.albedo.at(7, 7);
    CHECK(wall.r == Catch::Approx(0.8f).margin(0.1f));
    CHECK(wall.g < 0.2f);
    CHECK(wall.b < 0.2f);
    const auto normal = film.normal.at(7, 7);
    CHECK(std::abs(normal.r) < 0.1f);
    CHECK(std::abs(normal.g) < 0.1f);
    CHECK(normal.b > 0.99f);
    CHECK(film.first_albedo.at(7, 7).g == Catch::Approx(1));
    const auto glass = film.first_normal.at(7, 7);
    CHECK(glass.r == Catch::Approx(0.5f).margin(1e-4f));
    CHECK(glass.g == Catch::Approx(0.f).margin(1e-4f));
    CHECK(glass.b == Catch::Approx(std::sqrt(0.75f)).margin(1e-4f));
    CHECK(film.transmission().at(7, 7).r > 0);
    CHECK(film.diffuse().at(7, 7).is_black());
    CHECK(film.rse.at(7, 7).r > 0);
    CHECK(film.rse.at(7, 2).r == Catch::Approx(0).margin(1e-5f));

    const auto lamp = film.emission().at(7, 2);
    CHECK(lamp.r == Catch::Approx(6));
    CHECK(lamp.g == Catch::Approx(3));
    CHECK(lamp.b == Catch::Approx(2));
    CHECK(film.diffuse().at(7, 12).r > 0);
    // Do not require a Fresnel reflection in any single pixel.
    float specular = 0;
    for (uint32_t x = 4; x <= 10; ++x)
        specular += film.specular().at(x, 7).luminance();
    CHECK(specular > 0);

    // A depth limit retains glass as fallback; the primary emission shares beauty’s clamp.
    cfg.spp = 1;
    cfg.max_depth = 1;
    cfg.firefly_clamp = 0.5f;
    const auto primary = render(scene, cfg, nullptr);
    check_split_energy(primary);
    CHECK(primary.rse.at(7, 7).r < 0);
    CHECK(primary.albedo.at(7, 7).g == Catch::Approx(1));
    CHECK(primary.normal.at(7, 7).r == Catch::Approx(0.5f).margin(1e-4f));
    // CPU and Metal use slightly different Rec.709 luma coefficients.
    CHECK(primary.emission().at(7, 2).luminance() == Catch::Approx(0.5f).margin(5e-5f));
    for (size_t c = 0; c < 3; ++c)
        CHECK(primary.emission().at(7, 2)[c] == primary.beauty.at(7, 2)[c]);
    CHECK(primary.diffuse().at(7, 2).is_black());
    CHECK(primary.specular().at(7, 2).is_black());

    cfg.output_aovs = false;
    const auto plain = render(scene, cfg, nullptr);
    CHECK_FALSE(plain.has_split_aovs());
    CHECK(plain.first_albedo.empty());
    CHECK(plain.first_normal.empty());
    CHECK(plain.rse.empty());
    CHECK(plain.caustic().empty());
    CHECK(plain.transmission().empty());
    CHECK(plain.diffuse().empty());
    CHECK(plain.specular().empty());
    CHECK(plain.subsurface().empty());
    CHECK(plain.volume().empty());
    CHECK(plain.demod_weight.empty());
    CHECK(plain.emission().empty());

    check_caustic_aov(render);
    check_eye_rse(render);
    check_long_chain(render);
    check_indirect_caustic(render);
    check_glossy_surfaces(render);
    check_planar_albedo_edge(render);
    check_volume_aov(render);
    check_subsurface_aov(render);
}

} // namespace lucent::test
