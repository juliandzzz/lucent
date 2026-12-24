#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/metal/metal_backend.hpp>
#include <lucent/cuda/cuda_backend.hpp>
#include <lucent/render/camera.hpp>
#include <lucent/render/integrator.hpp>
#include <lucent/scene/m06.h>
#include <lucent/scene/mmlt.hpp>

#include "../src/render/mnee.hpp"
#include "../src/render/mlt_sampler.hpp"
#include "unbiased_transport.hpp"
#include "denoising_fixture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Catch::Approx;
using namespace lucent;
using lucent::detail::MLTSampler;

namespace {
AovBuffers render_witness(const CompiledScene& s, const RenderConfig& cfg, AdaptiveStats* stats) {
    return render_cpu(AccelScene(s), cfg, stats);
}
} // namespace

TEST_CASE("Hair guides face the camera perpendicular to the strand", "[transport][aov]") {
    CompiledScene scene;
    auto& mat = scene.materials.emplace_back();
    mat.type = MAT_HAIR;
    mat.albedo_const = {0.4f, 0.2f, 0.1f, 0};
    SurfaceHit hit;
    hit.material_idx = 0;
    hit.shading_frame = Frame::from_normal({0, 0, -1});
    hit.hair_tangent = {1, 0, 0};
    const Vec3f wo = normalize({2, 3, 4});
    const auto guide = eval_denoising_guide(scene, hit, wo);
    CHECK(length(guide.normal - Vec3f{0, 0.6f, 0.8f}) < 1e-6f);
    CHECK(dot(guide.normal, wo) > 0);
    CHECK(guide.albedo.r == Approx(0.4f));
    CHECK_FALSE(guide.continue_guide_chain);
    CHECK(eval_denoising_guide(scene, hit, hit.hair_tangent).normal == hit.shading_frame.normal);
}

TEST_CASE("Only four uninterrupted glass crossings can lead to transmission", "[transport][aov]") {
    auto path = LU_AOV_CAMERA;
    for (int i = 0; i < 4; ++i) {
        CHECK(lu_aov_scatter(path, true, false) == LU_AOV_SPECULAR);
        path = lu_aov_scatter(path, true, true);
        CHECK(lu_aov_scatter(path, false, false) == LU_AOV_TRANSMISSION);
    }
    CHECK(lu_aov_scatter(path, true, false) == LU_AOV_SPECULAR);
    path = lu_aov_scatter(path, true, true);
    CHECK(path == LU_AOV_SPECULAR);
    CHECK(lu_aov_scatter(path, false, false) == LU_AOV_SPECULAR);
}

TEST_CASE("Subsurface path classification isolates camera-visible walks from coats and reflections",
          "[transport][aov]") {
    CHECK(lu_aov_glossy(MAT_SUBSURFACE, 0.02f, false, 0.0f));
    CHECK(lu_aov_glossy(MAT_SUBSURFACE, 0.5f, false, 0.0f));
    CHECK(lu_aov_subsurface(LU_AOV_CAMERA) == LU_AOV_SUBSURFACE);
    CHECK(lu_aov_subsurface(LU_AOV_GLASS_ONE) == LU_AOV_TRANSMISSION);
    CHECK(lu_aov_subsurface(LU_AOV_GLASS_FOUR) == LU_AOV_TRANSMISSION);
    CHECK(lu_aov_subsurface(LU_AOV_SPECULAR) == LU_AOV_SPECULAR);
    CHECK(lu_aov_subsurface(LU_AOV_TRANSMISSION) == LU_AOV_TRANSMISSION);
    CHECK(lu_aov_subsurface(LU_AOV_DIFFUSE) == LU_AOV_DIFFUSE);
    CHECK(lu_aov_subsurface(LU_AOV_CAUSTIC) == LU_AOV_DIFFUSE);
    CHECK(lu_aov_subsurface(LU_AOV_SUBSURFACE) == LU_AOV_SUBSURFACE);
    CHECK(lu_aov_subsurface(LU_AOV_VOLUME) == LU_AOV_VOLUME);
    CHECK(lu_aov_scatter(LU_AOV_SUBSURFACE, false, false) == LU_AOV_SUBSURFACE);
    CHECK(lu_aov_scatter(LU_AOV_SUBSURFACE, true, false) == LU_AOV_SUBSURFACE);
    CHECK(lu_aov_scatter(LU_AOV_SUBSURFACE, true, true) == LU_AOV_SUBSURFACE);
}

TEST_CASE("Guide chains distinguish smooth transmission from rough or diffuse scattering", "[transport][aov]") {
    CompiledScene scene;
    auto& mat = scene.materials.emplace_back();
    mat.type = MAT_ROUGH_DIELECTRIC;
    mat.albedo_const = {0.6f, 0.3f, 0.15f, 1};
    mat.eta.x = 1.5f;
    SurfaceHit hit;
    hit.material_idx = 0;
    hit.shading_frame = Frame::from_normal({0, 0, 1});
    BsdfSample sample;
    auto guide = [&] { return eval_denoising_guide(scene, hit, {0, 0, 1}, sample); };
    mat.roughness = 0.1f;
    CHECK(guide().continue_guide_chain);
    CHECK(guide().branch_tint.r == Approx(1));
    sample.is_transmission = true;
    CHECK(guide().branch_tint.r == Approx(0.6f));
    mat.roughness = 0.25f;
    CHECK_FALSE(guide().continue_guide_chain);
    mat.type = MAT_WAVE_OPTICS;
    mat.k_extra.w = 0.1f;
    CHECK(guide().continue_guide_chain);
    sample.is_transmission = false;
    CHECK_FALSE(guide().continue_guide_chain);
    mat.type = MAT_ROUGH_CONDUCTOR;
    mat.roughness = 0.31f;
    CHECK_FALSE(guide().continue_guide_chain);
    mat.type = MAT_IRIDESCENT;
    mat.eta.w = 1.3f;
    mat.k_extra.w = 360;
    const auto film = eval_thin_film_fresnel(1, 1, mat.eta.w, mat.k_extra.w, Color3f(mat.eta.x), {}, false);
    for (size_t k = 0; k < 3; ++k)
        CHECK(guide().albedo[k] == Approx(film[k]));
    mat.type = MAT_EMISSIVE_ONLY;
    CHECK(guide().albedo.is_black());
}

TEST_CASE("Micrograin guides track visible substrate at the viewing angle", "[transport][aov]") {
    CompiledScene scene;
    auto& mat = scene.materials.emplace_back();
    mat.type = MAT_MICROGRAIN;
    mat.albedo_const = {1, 0, 0, 0.5f};
    mat.eta = {0, 0, 1, 0.25f};
    mat.k_extra.w = 2;
    SurfaceHit hit;
    hit.material_idx = 0;
    hit.shading_frame = Frame::from_normal({0, 0, 1});
    const auto normal = eval_denoising_guide(scene, hit, {0, 0, 1});
    CHECK(normal.albedo.r == Approx(0.5f));
    CHECK(normal.albedo.b == Approx(0.5f));
    const auto oblique = eval_denoising_guide(scene, hit, {0.6f, 0, 0.8f});
    const float substrate = std::pow(0.5f, std::sqrt(1.f + sqr(2.f * 0.6f / 0.8f)));
    CHECK(oblique.albedo.r == Approx(1 - substrate));
    CHECK(oblique.albedo.b == Approx(substrate));
    CHECK_FALSE(oblique.continue_guide_chain);
}

TEST_CASE("Diffuse demodulation respects material and guide coherence", "[transport][aov]") {
    AovBuffers film(1, 1, true, true);
    for (const auto mat : {MAT_SUBSURFACE, MAT_HAIR, MAT_DIFFUSE, MAT_FABRIC, MAT_PRINCIPLED}) {
        CAPTURE(mat);
        auto scene = lucent::test::denoising_scene();
        auto& surface = scene.materials[scene.instances[0].material_idx];
        surface.type = mat;
        if (mat == MAT_PRINCIPLED) surface.metallic = 0.5f;
        RenderConfig cfg;
        cfg.spp = 4;
        cfg.max_depth = 1;
        const auto rendered = render_cpu(AccelScene(scene), cfg);
        CHECK(rendered.demod_weight[12 * rendered.beauty.width() + 7] ==
              Approx(mat == MAT_SUBSURFACE || mat == MAT_HAIR ? 0.f : 1.f));
    }
    film.resolve_guides(0, 2, {}, {}, {}, {}, {}, 1);
    CHECK(film.demod_weight[0] == 0.f);
    film.resolve_guides(0, 2, {}, {}, {}, {0, 0, 1.57f}, {}, 0.5f);
    CHECK(film.demod_weight[0] == Approx(0.25f).margin(1e-5f));
    // Two equally weighted albedos 0.5 +/- 0.165 lie halfway through the contrast fade.
    film.resolve_guides(0, 2, {}, {}, Color3f(1), {0, 0, 2}, {1, 2 * (0.25f + sqr(0.165f))}, 1);
    CHECK(film.demod_weight[0] == Approx(0.5f).margin(1e-5f));
}

TEST_CASE("CPU finite-chain MMLT uses only its production seed mass", "[transport][mlt][unbiased]") {
    lucent::test::check_finite_chain(render_witness);
}

TEST_CASE("CPU hybrid does not reroute a production miss", "[transport][hybrid][unbiased]") {
    lucent::test::check_hybrid_miss(render_witness);
}

TEST_CASE("Only hard light passes increase the refinement target", "[transport][adaptive][aov]") {
    AovBuffers film(1, 1, true, true);
    film.beauty.at(0, 0) = Color3f(2);
    film.diffuse().at(0, 0) = film.volume().at(0, 0) = film.emission().at(0, 0) = Color3f(0.5f);
    film.specular().at(0, 0) = Color3f(0.2f);
    film.transmission().at(0, 0) = Color3f(0.2f);
    film.caustic().at(0, 0) = Color3f(0.1f);
    CHECK(film.hard_share(0) == Approx(0.25f));
}

TEST_CASE("Hard-pass priority changes only the fresh count, not the epoch shares", "[transport][adaptive][aov]") {
    const auto scene = lucent::test::aov_scene(R"({
        "camera":{"width":1,"height":1,"eye":[0,0,2],"target":[0,0,0],"fov":10},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"steel":{"type":"rough_conductor","roughness":0.45,"albedo":[0.7,0.7,0.7]}},
        "objects":[{"type":"rectangle","material":"steel"}]
    })");
    const AccelScene accel(scene);
    RenderConfig cfg;
    cfg.unified_bidirectional = false;
    cfg.spp = 32;
    const auto base = render_cpu(accel, cfg);
    REQUIRE(base.beauty.at(0, 0).luminance() > 0.05f);
    REQUIRE(base.rse.at(0, 0).r > 0);
    // The base variance asks for 20 samples: below B=32, but above C=64 with the 4x boost.
    cfg.adaptive_threshold = 1.96f * base.rse.at(0, 0).r * std::sqrt(32.f / 20.f);
    cfg.spp = 96;
    const AdaptiveEpochs epochs(cfg);
    AdaptiveStats stats;
    const auto weighted = render_cpu(accel, cfg, &stats);
    REQUIRE(stats.total_samples == 96);
    lucent::test::check_split_energy(weighted);
    cfg.output_aovs = false;
    (void)render_cpu(accel, cfg, &stats);
    CHECK(stats.total_samples == epochs.base + epochs.floor_spp);
    cfg.adaptive_threshold = 0;
    cfg.seed = epochs.seed;
    cfg.spp = epochs.capacity;
    const auto fresh = render_cpu(accel, cfg);
    const auto expected = lerp(fresh.beauty.at(0, 0), base.beauty.at(0, 0), 32.f / (32.f + std::sqrt(8.f * 64.f)));
    CHECK(weighted.beauty.at(0, 0).r == Approx(expected.r));
}

TEST_CASE("CPU adaptive epochs preserve rare bright spots", "[transport][adaptive][unbiased]") {
    lucent::test::check_rare_bright_spot(render_witness);
}

TEST_CASE("MLT rejection reverses both mutation types, including a longer proposal", "[transport][mlt]") {
    MLTSampler rng(PCG32(710));
    rng.start_iteration(true);
    auto initial = rng.next_2d();
    rng.accept();
    rng.start_iteration(false);
    auto accepted = rng.next_2d();
    rng.accept();
    REQUIRE(accepted != initial);
    for (bool large : {false, true}) {
        rng.start_iteration(large);
        REQUIRE(rng.next_2d() != accepted);
        REQUIRE(rng.next_1d() >= 0.0f);
        REQUIRE(rng.samples().size() == 3);
        for (size_t i = 0; i < 2; ++i) {
            CHECK(rng.samples()[i].value_backup == accepted[i]);
            CHECK(rng.samples()[i].last_mod_backup == 2);
        }
        rng.reject();
        REQUIRE(rng.samples().size() == 2);
        for (size_t i = 0; i < 2; ++i) {
            CHECK(rng.samples()[i].value == accepted[i]);
            CHECK(rng.samples()[i].last_mod_iter == 2);
        }
    }
    rng.start_iteration(true);
    float fresh = rng.next_1d();
    rng.accept();
    CHECK(rng.samples()[0].last_mod_iter == 3);
    CHECK(rng.samples()[1].last_mod_iter == 2);
    rng.start_iteration(false);
    auto lazy = rng.next_2d();
    REQUIRE(lazy.x != fresh);
    REQUIRE(lazy.y != accepted.y);
    REQUIRE(rng.samples()[1].last_mod_iter == 4);
    rng.reject();
    CHECK(rng.samples()[0].value == fresh);
    CHECK(rng.samples()[1].value == accepted.y);
    CHECK(rng.samples()[1].last_mod_iter == 2);
}

TEST_CASE("MLT large steps are uniform and small steps symmetric log-uniform on the torus", "[transport][mlt]") {
    MLTSampler rng(PCG32(4242));
    constexpr int count = 16384;
    double sum = 0, squares = 0, log_step = 0;
    int positive = 0, wrapped = 0;
    float min_step = 1.0f, max_step = 0.0f;
    for (int i = 0; i < count; ++i) {
        rng.start_iteration(true);
        float x = rng.next_1d();
        rng.accept();
        rng.start_iteration(false);
        float y = rng.next_1d();
        rng.accept();
        if (!(x >= 0.0f && x < 1.0f && y >= 0.0f && y < 1.0f)) FAIL("sample escaped the unit interval");
        float delta = std::remainder(y - x, 1.0f);
        wrapped += std::abs(y - x) > 0.5f;
        positive += delta > 0.0f;
        min_step = std::min(min_step, std::abs(delta));
        max_step = std::max(max_step, std::abs(delta));
        log_step += std::log2(std::abs(delta));
        sum += x;
        squares += x * x;
    }
    CHECK(sum / count == Approx(0.5).margin(0.01));
    CHECK(squares / count == Approx(1.0 / 3).margin(0.01));
    CHECK(static_cast<double>(positive) / count == Approx(0.5).margin(0.02));
    CHECK(wrapped > 0);
    CHECK(min_step == Approx(1.0 / 1024).epsilon(0.005));
    CHECK(max_step == Approx(1.0 / 64).epsilon(0.005));
    CHECK(log_step / count == Approx(-8.0).margin(0.04));
}

TEST_CASE("Only canonical integrator names round-trip and load from scenes", "[transport][adaptive]") {
    CHECK(RenderConfig{}.integrator == IntegratorKind::Adaptive);
    CHECK(CompiledScene{}.default_integrator == "adaptive");
    const auto defaults = load_scene_from_json(JsonValue::Object{}, {});
    REQUIRE(defaults);
    CHECK(defaults->default_integrator == "adaptive");

    const auto load = [](const std::string& name) {
        return load_scene_from_json(JsonValue::Object{{"render", JsonValue::Object{{"integrator", name}}}}, {});
    };
    constexpr std::pair<const char*, IntegratorKind> canonical[] = {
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
    for (const auto& [name, kind] : canonical) {
        CAPTURE(name);
        CHECK(try_parse_integrator_kind(name) == kind);
        CHECK(parse_integrator_kind(name) == kind);
        CHECK(integrator_kind_name(kind) == name);
        const auto scene = load(name);
        REQUIRE(scene);
        CHECK(scene->default_integrator == name);
    }

    const auto reject = [&](const std::string& name) {
        CAPTURE(name);
        CHECK_FALSE(try_parse_integrator_kind(name));
        CHECK_THROWS_AS(parse_integrator_kind(name), std::invalid_argument);
        CHECK_FALSE(load(name));
    };
    for (const auto* prefix : {"", "vol"})
        reject(std::string(prefix) + "pathtracer");
    for (const auto* name : {"auto", "pssmlt", "mlt", "pt", "mis", "volpt", "volume", "lt", "normal", "bvhcost",
                             "Adaptive", "unknown", ""})
        reject(name);
}

TEST_CASE("Nested gloss varies smoothly through the legacy specular cutoffs", "[transport][unified][nested]") {
    CHECK(lu_nested_gloss(MAT_DIFFUSE, 0) == 0);
    CHECK(lu_nested_gloss(MAT_DIELECTRIC, 0) == 1);
    CHECK(lu_nested_gloss(MAT_CONDUCTOR, 0) == 1);
    for (auto type : {MAT_ROUGH_CONDUCTOR, MAT_ROUGH_DIELECTRIC}) {
        CAPTURE(type);
        auto gate = [&](float r) { return lu_nested_gate(lu_nested_gloss(type, r), 2, true); };
        float previous = gate(0);
        for (float r : {0.005f, 0.05f, 0.06f, 0.08f, 0.10f, 0.15f, 0.25f}) {
            CAPTURE(r);
            constexpr float h = 1e-4f;
            const float g = gate(r);
            CHECK(g >= 0);
            CHECK(g <= previous);
            const float left = (g - gate(r - h)) / h;
            const float right = (gate(r + h) - g) / h;
            CHECK(left == Approx(right).margin(0.1f));
            CHECK(lu_nested_soft_weight(gate(r - h), 0.125f) ==
                  Approx(lu_nested_soft_weight(gate(r + h), 0.125f)).margin(0.001f));
            previous = g;
        }
        CHECK(previous == 0);
    }
    CHECK(lu_nested_gloss(MAT_ROUGH_DIELECTRIC, 0.10f) > 0);
}

TEST_CASE("Nested overlap excludes direct hits, delta lights and paths beyond depth 16",
          "[transport][unified][nested]") {
    CHECK(lu_nested_gate(1, 0, true) == 0);
    CHECK(lu_nested_gate(1, 2, false) == 0);
    CHECK(lu_nested_gate(1, 16, true) == 0);
    CHECK(lu_nested_gate(1, 17, true) == 0);
    for (float gloss : {lu_nested_gloss(MAT_ROUGH_DIELECTRIC, 0.10f), 1.0f}) {
        for (uint32_t count : {1u, 2u, 15u}) {
            CAPTURE(gloss, count);
            const float gate = lu_nested_gate(gloss, count, true);
            CHECK(gate > 0);
            CHECK(gate <= 1);
        }
    }
}

TEST_CASE("Nested eye, BDPT and MMLT partition the same path score", "[transport][unified][nested][wf-bdpt]") {
    CHECK(lu_nested_soft_weight(0, 1) == 0);
    CHECK(lu_nested_soft_weight(1, 0) == 1);
    CHECK(lu_nested_soft_weight(8, 1) == Approx(0.5f));
    for (float gloss : {0.0f, lu_nested_gloss(MAT_ROUGH_DIELECTRIC, 0.10f), 1.0f}) {
        for (uint32_t vertices : {2u, 3u, 5u, 17u, 18u}) {
            for (float y : {0.0f, 1e-6f, 1.0f, 1e6f}) {
                CAPTURE(gloss, vertices, y);
                const float a = lu_nested_gate(gloss, vertices - 2, true);
                const float b = lu_nested_share(LU_NESTED_BDPT, gloss, vertices, y, 1);
                const float m = lu_nested_share(LU_NESTED_MMLT, gloss, vertices, y, 1);
                CHECK(b >= 0);
                CHECK(m >= 0);
                CHECK(m == Approx(a * lu_nested_soft_weight(a * y * float(vertices), 1)));
                CHECK(1 - a + b + m == Approx(1));
            }
        }
    }
}

TEST_CASE("Hybrid recognizes specular materials across roughness thresholds and textures", "[transport][hybrid]") {
    CompiledScene scene;
    auto& mat = scene.materials.emplace_back();
    mat.roughness_tex_idx = LU_INVALID_INDEX;
    for (auto type : {MAT_DIFFUSE, MAT_PRINCIPLED, MAT_SUBSURFACE, MAT_HAIR, MAT_MICROGRAIN, MAT_WAVE_OPTICS}) {
        mat.type = type;
        CHECK_FALSE(mmlt::has_specular_material(scene));
    }
    for (auto type : {MAT_ROUGH_DIELECTRIC, MAT_ROUGH_CONDUCTOR, MAT_IRIDESCENT}) {
        mat.type = type;
        mat.roughness = type == MAT_ROUGH_CONDUCTOR ? 0.05f : 0.08f;
        CHECK(mmlt::has_specular_material(scene));
        mat.roughness += 0.001f;
        CHECK_FALSE(mmlt::has_specular_material(scene));
        mat.roughness_tex_idx = 0;
        CHECK(mmlt::has_specular_material(scene));
        mat.roughness_tex_idx = LU_INVALID_INDEX;
    }
    for (auto type : {MAT_DIELECTRIC, MAT_CONDUCTOR}) {
        mat.type = type;
        CHECK(mmlt::has_specular_material(scene));
    }
    CHECK(mmlt::can_split(scene, mmlt::max_depths));
    CHECK_FALSE(mmlt::can_split(scene, mmlt::max_depths + 1));
}

TEST_CASE("Hybrid budgets protect both path classes and skip empty hard passes", "[transport][hybrid]") {
    const auto one = mmlt::hybrid_split(1, 1, 1);
    CHECK(one.spp_smooth == 1);
    CHECK(one.spp_hard == 1);
    CHECK(mmlt::hybrid_split(20, 1, 99).spp_hard == 15);
    CHECK(mmlt::hybrid_split(20, 99, 1).spp_hard == 9);
    // 2.5 * 4 / (6 + 2.5 * 4) = 5/8 before integer rounding.
    CHECK(mmlt::hybrid_split(11, 6, 4).spp_hard == 7);
    CHECK(mmlt::hybrid_split(11, 6, 4).spp_smooth == 4);
    CHECK(mmlt::hybrid_split(11, 6, 0).spp_hard == 0);
}

TEST_CASE("MMLT activates each BSDF slot once and reserves all camera and light flights", "[transport][mlt][volume]") {
    for (uint32_t d = 0; d < mmlt::max_depths; ++d) {
        for (bool media : {false, true}) {
            CAPTURE(d, media);
            std::array<bool, mmlt::dimensions> used{};
            for (uint32_t i = 0; i < lu_mmlt_active_size(d, media); ++i) {
                const uint32_t slot = lu_mmlt_index(i, d);
                if (slot >= used.size() || used[slot]) FAIL("Invalid or duplicated MMLT slot " << slot);
                used[slot] = true;
            }
            // The longest camera walk is s=0; the longest light walk has t=1.
            for (uint32_t k = 0; k <= d; ++k) {
                CHECK(used[7 + 4 * k] == media);
                if (k == d) break;
                CHECK(used[77 + 4 * k] == media);
                for (uint32_t j = 1; j <= 3; ++j) {
                    if (!used[7 + 4 * k + j] || !used[77 + 4 * k + j]) FAIL("Missing BSDF sample");
                }
            }
            CHECK(std::ranges::all_of(used.begin(), used.begin() + 7, [](bool x) { return x; }));
            CHECK(std::ranges::all_of(used.begin() + 71, used.begin() + 77, [](bool x) { return x; }));
            CHECK(std::ranges::all_of(used.begin() + 140, used.end(), [](bool x) { return x; }));
        }
    }
}

TEST_CASE("MMLT scene controls preserve explicit settings", "[transport][mlt]") {
    auto input = parse_json(R"({"render":{"integrator":"mmlt", "mlt_chains":17,
        "mlt_bootstrap":257, "mlt_large_step_prob":0.125}})");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    CHECK(parse_integrator_kind(scene->default_integrator) == IntegratorKind::MMLT);
    CHECK(scene->default_mlt_chains == 17);
    CHECK(scene->default_mlt_bootstrap == 257);
    CHECK(scene->default_mlt_large_step_prob == 0.125f);
}

TEST_CASE("MMLT skips impossible strategies and reserves mutations for rare depths", "[transport][mlt]") {
    CompiledScene scene;
    CHECK(mmlt::strategy_count(scene, 5) == 1);
    for (auto type : {LIGHT_ENVIRONMENT, LIGHT_PHYSICAL_SKY, LIGHT_DIRECTIONAL})
        scene.lights.emplace_back().type = type;
    CHECK(mmlt::strategy_count(scene, 0) == 1);
    CHECK(mmlt::strategy_count(scene, 1) == 3);
    scene.lights.emplace_back().type = LIGHT_AREA_RECT;
    CHECK(mmlt::strategy_count(scene, 0) == 2);
    CHECK(mmlt::strategy_count(scene, 15) == 17);

    const std::array sums{0.0, 1.0, 0.0, 1e-12};
    constexpr uint64_t budget = (1ULL << 32) + 37;
    const auto counts = mmlt::allocate_mutations(sums, budget);
    REQUIRE(counts.size() == sums.size());
    CHECK(counts[0] > 0);
    CHECK(counts[2] > 0);
    CHECK(std::accumulate(counts.begin(), counts.end(), uint64_t{0}) == budget);
    CHECK(counts[1] > counts[3]);
    CHECK(counts[3] >= budget / 40);
    const auto tiny = mmlt::allocate_mutations(sums, 1);
    CHECK(std::ranges::all_of(tiny, [](uint64_t n) { return n == 1; }));
    const std::array misses{0.0, 0.0};
    CHECK(mmlt::allocate_mutations(misses, 10) == std::vector<uint64_t>{5, 5});
}

TEST_CASE("No emitters yield black transport even with a zero bootstrap integral", "[transport]") {
    CompiledScene scene;
    scene.camera.width = 3;
    scene.camera.height = 2;
    scene.camera.fov_y_rad = deg_to_rad(45);
    auto view = Transform::look_at({0, 0, 3}, {0, 0, 0}, {0, 1, 0});
    scene.camera.camera_to_world = to_gpu_mat4(view.matrix);
    scene.camera.world_to_camera = to_gpu_mat4(view.inv_matrix);
    AccelScene accel(scene);
    RenderConfig config;
    config.spp = 2;
    config.mlt_bootstrap = 13;
    config.num_threads = 2;
    config.output_aovs = false;
    for (const auto& result :
         {render_bdpt_cpu(accel, config), render_bdpt_cpu(accel, config, true), render_mmlt_cpu(accel, config)}) {
        CHECK(result.albedo.empty());
        CHECK(result.normal.empty());
        REQUIRE(result.beauty.pixel_count() == 6);
        for (auto c : result.beauty.pixels())
            CHECK(c.is_black());
    }
}

TEST_CASE("BDPT, light tracing and MLT agree with path tracing in a mini Cornell box", "[transport]") {
    // The light itself is outside the frustum: a tracer returning just visible
    // emission cannot satisfy the brightness check.
    auto input = parse_json(R"({
        "render": {"width": 16, "height": 16},
        "camera": {"eye": [0,1,1.3], "target": [0,1,0], "fov": 54},
        "materials": {
            "white": {"type": "diffuse", "albedo": [0.7,0.7,0.7]},
            "red": {"type": "diffuse", "albedo": [0.7,0.08,0.08]},
            "green": {"type": "diffuse", "albedo": [0.1,0.6,0.1]},
            "lamp": {"type": "emissive", "emission": [12,12,12]}
        },
        "objects": [
            {"type":"rectangle", "material":"white", "transform":{"rotate_deg":[-90,0,0]}},
            {"type":"rectangle", "material":"white", "transform":{"translate":[0,2,0], "rotate_deg":[90,0,0]}},
            {"type":"rectangle", "material":"white", "transform":{"translate":[0,1,-1]}},
            {"type":"rectangle", "material":"red", "transform":{"translate":[-1,1,0], "rotate_deg":[0,90,0]}},
            {"type":"rectangle", "material":"green", "transform":{"translate":[1,1,0], "rotate_deg":[0,-90,0]}},
            {"type":"rectangle", "material":"lamp", "transform":{"translate":[0,1.99,0],
                "rotate_deg":[90,0,0], "scale":[0.4,0.4,1]}}
        ]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->camera.width == 16);
    REQUIRE(scene->lights.size() == 1);
    AccelScene accel(*scene);
    RenderConfig config;
    config.sampler = SamplerKind::Independent;
    config.spp = 160;
    config.max_depth = 5;
    config.num_threads = 4;
    config.mlt_bootstrap = 20000;
    config.mlt_chains = 31; // mutation budget is not divisible by the number of chains
    auto mean = [&](IntegratorKind kind) {
        config.integrator = kind;
        const auto result = render_cpu(accel, config);
        REQUIRE(result.beauty.pixel_count() == 256);
        REQUIRE(result.albedo.pixel_count() == 256);
        REQUIRE(result.normal.pixel_count() == 256);
        CHECK(result.albedo.at(8, 8).luminance() == Approx(0.7).margin(0.002));
        CHECK(result.normal.at(8, 8).b == Approx(1.0).margin(0.002));
        double total = 0.0;
        for (const auto& c : result.beauty.pixels()) {
            if (!c.is_finite() || std::min({c.r, c.g, c.b}) < 0.0f) FAIL("invalid transport sample");
            total += c.luminance();
        }
        REQUIRE(total > 0.0);
        return total / result.beauty.pixel_count();
    };
    double reference = mean(IntegratorKind::Adaptive);
    for (auto kind : {IntegratorKind::BDPT, IntegratorKind::LightTracer, IntegratorKind::MMLT}) {
        CAPTURE(static_cast<uint32_t>(kind), reference);
        CHECK(mean(kind) == Approx(reference).epsilon(0.08));
    }
}

TEST_CASE("A diffuse receiver under a directional source has radiance rho times Li / pi", "[transport]") {
    auto input = parse_json(R"({
        "render": {"width": 8, "height": 8},
        "camera": {"eye": [0,0,2], "target": [0,0,0], "fov": 45},
        "lights": [{"type":"directional", "direction":[0,0,1], "radiance":[3,3,3]}],
        "materials": {"matte":{"type":"diffuse", "albedo":[0.5,0.5,0.5]}},
        "objects": [{"type":"rectangle", "material":"matte"}]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    AccelScene accel(*scene);
    RenderConfig config;
    config.sampler = SamplerKind::Independent;
    config.max_depth = 2;
    config.spp = 256;
    config.num_threads = 2;
    // The production pool alone estimates brightness. Size it for the 3% energy check;
    // increasing chain length only improves the spatial distribution.
    config.mlt_bootstrap = 32768;
    config.mlt_chains = 21;
    config.output_aovs = false;
    auto mean = [](const AovBuffers& image) {
        double total = 0.0;
        for (auto c : image.beauty.pixels())
            total += c.luminance();
        return total / image.beauty.pixel_count();
    };
    double expected = 1.5 * kInvPi;
    CHECK(mean(render_bdpt_cpu(accel, config)) == Approx(expected).epsilon(0.03));
    CHECK(mean(render_bdpt_cpu(accel, config, true)) == Approx(expected).epsilon(0.05));
    CHECK(mean(render_mmlt_cpu(accel, config)) == Approx(expected).epsilon(0.03));
}

TEST_CASE("Only the camera walk can see an environment through a specular bounce", "[transport]") {
    auto input = parse_json(R"({
        "render": {"width": 8, "height": 8},
        "camera": {"eye": [0,0,2], "target": [0,0,0], "fov": 45},
        "environment": {"type":"constant", "color":[2,1,0.5]},
        "materials": {"mirror":{"type":"conductor", "albedo":[1,1,1]}},
        "objects": [{"type":"rectangle", "material":"mirror", "transform":{"translate":[1,0,0]}}]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    AccelScene accel(*scene);
    RenderConfig config;
    config.spp = 8;
    config.max_depth = 2;
    config.output_aovs = false;
    auto combined = render_bdpt_cpu(accel, config);
    auto light_only = render_bdpt_cpu(accel, config, true);
    // One half of the raster sees the environment directly, the other in the mirror.
    for (auto c : combined.beauty.pixels())
        REQUIRE(c.r == Approx(2.0));
    const auto& direct = light_only.beauty.pixels();
    CHECK(std::ranges::count_if(direct, [](Color3f c) { return c.is_black(); }) == 32);
    CHECK(std::ranges::count_if(direct, [](Color3f c) { return c.g == 1.0f; }) == 32);
}

TEST_CASE("MLT preserves a constant environment over a non-divisible mutation budget", "[transport][mlt]") {
    auto input = parse_json(R"({
        "render": {"width": 7, "height": 5},
        "environment": {"type":"constant", "color":[1,2,4]}
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    AccelScene accel(*scene);
    RenderConfig config;
    config.spp = 3;
    config.max_depth = 1;
    config.mlt_bootstrap = 13;
    config.mlt_chains = 16;
    config.num_threads = 3;
    config.output_aovs = false;
    const auto result = render_mmlt_cpu(accel, config);
    Color3f total;
    for (auto c : result.beauty.pixels())
        total += c;
    CHECK(total.r == Approx(35.0).epsilon(1e-5));
    CHECK(total.g == Approx(70.0).epsilon(1e-5));
    CHECK(total.b == Approx(140.0).epsilon(1e-5));
}

TEST_CASE("Diffuse Hybrid uses every sample for Halton BDPT and preserves the visible sky", "[transport][hybrid]") {
    auto input = parse_json(R"({
        "render":{"width":8,"height":8},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":30},
        "environment":{"type":"constant","color":[1,2,4]},
        "materials":{"matte":{"type":"diffuse","albedo":[0.5,0.5,0.5]}},
        "objects":[{"type":"rectangle","material":"matte","transform":{"translate":[0,1,0]}}]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE_FALSE(mmlt::has_specular_material(*scene));
    const AccelScene accel(*scene);
    RenderConfig cfg;
    cfg.spp = 13;
    cfg.max_depth = 4;
    cfg.integrator = IntegratorKind::BDPT;
    const auto reference = render_cpu(accel, cfg);
    cfg.integrator = IntegratorKind::Hybrid;
    cfg.sampler = SamplerKind::Independent;
    AdaptiveStats stats;
    const auto image = render_cpu(accel, cfg, &stats);
    CHECK(stats.spp_smooth == cfg.spp);
    CHECK(stats.spp_hard == 0);
    CHECK(stats.hard_energy == 0);
    REQUIRE(image.beauty.pixel_count() == 64);
    for (size_t i = 0; i < 64; ++i) {
        const auto expected = i < 32 ? reference.beauty.pixels()[i] : Color3f{1, 2, 4};
        for (int j = 0; j < 3; ++j)
            CHECK(image.beauty.pixels()[i][j] == Approx(expected[j]).margin(1e-5));
    }
}

namespace {

// The top half looks through glass at a mirror strip and a diffuse wall. The lower
// half sees the matte wall directly. Neither path class can disappear unnoticed.
CompiledScene partition_scene() {
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":32},
        "environment":{"type":"constant","color":[1,1.3,1.5]},
        "materials":{
            "glass":{"type":"dielectric","ior":1.5},
            "matte":{"type":"diffuse","albedo":[0.8,0.6,0.5]},
            "mirror":{"type":"conductor","albedo":[1,1,1]}
        },
        "objects":[
            {"type":"rectangle","material":"matte"},
            {"type":"rectangle","material":"matte","transform":{"translate":[-1,0,0],"rotate_deg":[0,90,0]}},
            {"type":"rectangle","material":"mirror","transform":{"translate":[0,0.55,0.01],"scale":[1,0.25,1]}},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,1,0.4],"rotate_deg":[0,180,0]}},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,1,0.5]}}
        ]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    return std::move(*scene);
}

Color3f mean_rgb(const AovBuffers& image) {
    REQUIRE(image.beauty.pixel_count() == 12 * 12);
    Color3f sum;
    for (auto c : image.beauty.pixels()) {
        if (!c.is_finite()) FAIL("Non-finite path contribution");
        sum += c;
    }
    return sum / float(image.beauty.pixel_count());
}

enum class TestLens { Pinhole, Disk, Mask };

// The ceiling emitter is outside the frustum. Both the wall and the refracted view
// through the sphere must transport light, rather than just showing the lamp.
CompiledScene nested_box(TestLens lens = TestLens::Pinhole) {
    const auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,1,2.4],"target":[0,1,0],"fov":38},
        "materials":{
            "wall":{"type":"diffuse","albedo":[0.65,0.65,0.65]},
            "glass":{"type":"rough_dielectric","roughness":0.10,"ior":1.5},
            "lamp":{"type":"emissive","emission":[12,10,8]}
        },
        "objects":[
            {"type":"rectangle","material":"wall","transform":{"rotate_deg":[-90,0,0]}},
            {"type":"rectangle","material":"wall","transform":{"translate":[0,2,0],"rotate_deg":[90,0,0]}},
            {"type":"rectangle","material":"wall","transform":{"translate":[0,1,-1]}},
            {"type":"rectangle","material":"wall","transform":{"translate":[-1,1,0],"rotate_deg":[0,90,0]}},
            {"type":"rectangle","material":"wall","transform":{"translate":[1,1,0],"rotate_deg":[0,-90,0]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0,1.99,0],
                "rotate_deg":[90,0,0],"scale":[0.65,0.65,1]}},
            {"type":"sphere","material":"glass","center":[0,0.78,0.15],"radius":0.48}
        ]
    })");
    REQUIRE(input);
    auto root = input->as_object();
    if (lens != TestLens::Pinhole) {
        auto camera = root.at("camera").as_object();
        camera["type"] = std::string("thinlens");
        camera["aperture_radius"] = 0.08;
        camera["focus_distance"] = 1.65;
        if (lens == TestLens::Mask) {
            camera["bokeh_texture"] = std::string("mask");
            root["textures"] = JsonValue::Object{
                {"mask", JsonValue::Object{
                             {"type", std::string("checkerboard")}, {"scale", 4}, {"color0", 0.25}, {"color1", 1}}}};
        }
        root["camera"] = std::move(camera);
    }
    auto scene = load_scene_from_json(std::move(root), {});
    REQUIRE(scene);
    return std::move(*scene);
}

RenderConfig nested_config() {
    RenderConfig cfg;
    cfg.spp = 128;
    cfg.max_depth = 6;
    cfg.mlt_bootstrap = 16384;
    cfg.mlt_chains = 128;
    cfg.num_threads = 4;
    cfg.adaptive_threshold = 0;
    cfg.firefly_clamp = 0;
    return cfg;
}

Color3f nested_mean(const CompiledScene& scene, const auto& render) {
    const auto cfg = nested_config();
    REQUIRE(scene_eligible_for_nested_bidirectional(scene, cfg));
    AdaptiveStats stats;
    const auto rgb = mean_rgb(render(scene, cfg, &stats));
    CAPTURE(stats.spp_bdpt, stats.spp_mmlt, stats.b_tilde);
    CHECK(stats.spp_bdpt > 0);
    CHECK(stats.spp_mmlt > 0);
    CHECK(stats.total_samples + 12 * 12 * (stats.spp_bdpt + stats.spp_mmlt) == 12 * 12 * cfg.spp);
    CHECK(std::isfinite(stats.b_tilde));
    CHECK(stats.b_tilde > 0);
    REQUIRE(rgb.luminance() > 0.1f);
    return rgb;
}

RenderConfig partition_config() {
    RenderConfig cfg;
    cfg.spp = 96;
    cfg.max_depth = 6;
    cfg.mlt_bootstrap = 32768;
    cfg.mlt_chains = 256;
    cfg.num_threads = 4;
    cfg.integrator = IntegratorKind::Hybrid;
    return cfg;
}

// Run the same physical checks on each backend before comparing their RGB means.
void check_volume_parity(const CompiledScene& scene, const auto& measure) {
    const AccelScene accel(scene);
    const auto cpu = measure("CPU", [&](const RenderConfig& cfg) { return render_cpu(accel, cfg); });
#if LUCENT_WITH_METAL
    const auto gpu = measure("Metal", [&](const RenderConfig& cfg) {
        auto image = render_metal(scene, cfg);
        if (!image) FAIL(image.error());
        return std::move(*image);
    });
    for (size_t i = 0; i < cpu.size(); ++i) {
        CAPTURE(i, cpu[i].r, cpu[i].g, cpu[i].b, gpu[i].r, gpu[i].g, gpu[i].b);
        for (size_t c = 0; c < 3; ++c)
            CHECK(gpu[i][c] == Approx(cpu[i][c]).epsilon(0.10));
    }
#else
    (void)cpu;
#endif
}

RenderConfig volume_config() {
    RenderConfig cfg;
    cfg.spp = 256;
    cfg.mlt_bootstrap = 65536;
    cfg.mlt_chains = 1024;
    cfg.sampler = SamplerKind::Independent;
    cfg.rr_start_depth = 8;
    cfg.num_threads = 4;
    cfg.output_aovs = false;
    return cfg;
}

void check_class_sum(const AovBuffers& full, const AovBuffers& smooth, const AovBuffers& hard) {
    // Identical Halton samples: classification must preserve every pixel, not just mean energy.
    float max_error = 0;
    for (size_t i = 0; i < full.beauty.pixel_count(); ++i) {
        const auto diff = smooth.beauty.pixels()[i] + hard.beauty.pixels()[i] - full.beauty.pixels()[i];
        max_error = std::max({max_error, std::abs(diff.r), std::abs(diff.g), std::abs(diff.b)});
    }
    CAPTURE(max_error);
    CHECK(max_error < 2e-5f);
}

Color3f check_partition(const auto& render) {
    auto cfg = partition_config();
    cfg.integrator = IntegratorKind::BDPT;
    const auto full = render(cfg);
    cfg.path_filter = PathFilter::SmoothOnly;
    const auto smooth = render(cfg);
    cfg.path_filter = PathFilter::HardOnly;
    const auto hard = render(cfg);
    const auto reference = mean_rgb(full), smooth_mean = mean_rgb(smooth), hard_mean = mean_rgb(hard);
    REQUIRE(smooth_mean.luminance() > 0.1f);
    REQUIRE(hard_mean.luminance() > 0.1f);

    check_class_sum(full, smooth, hard);

    cfg.integrator = IntegratorKind::MMLT;
    const auto hard_mlt = mean_rgb(render(cfg));
    cfg = partition_config();
    cfg.sampler = SamplerKind::Independent;
    cfg.firefly_clamp = 0.01f; // Hybrid must not clamp either class.
    AdaptiveStats stats;
    const auto hybrid = render(cfg, &stats);
    CAPTURE(stats.spp_smooth, stats.spp_hard, stats.smooth_energy, stats.hard_energy);
    REQUIRE(stats.spp_smooth + stats.spp_hard == cfg.spp);
    CHECK(stats.spp_smooth > 0);
    CHECK(stats.spp_hard > 0);
    CHECK(stats.smooth_energy > 0);
    CHECK(stats.hard_energy > 0);
    REQUIRE(hybrid.albedo.pixel_count() == full.beauty.pixel_count());
    REQUIRE(hybrid.normal.pixel_count() == full.beauty.pixel_count());
    CHECK(hybrid.albedo.at(6, 9).r == Approx(0.8f).margin(1e-5));
    CHECK(hybrid.normal.at(6, 9).b == Approx(1.0f).margin(1e-5));
    const auto combined = mean_rgb(hybrid);
    for (int i = 0; i < 3; ++i) {
        CHECK(hard_mlt[i] == Approx(hard_mean[i]).epsilon(0.13));
        CHECK(smooth_mean[i] + hard_mlt[i] == Approx(reference[i]).epsilon(0.08));
        CHECK(combined[i] == Approx(reference[i]).epsilon(0.08));
    }
    return combined;
}

} // namespace

TEST_CASE("Thin-lens eye and t=1 splat use reciprocal aperture and raster densities", "[transport][wf-bdpt][nested]") {
    STATIC_REQUIRE(sizeof(GpuBdptLightVertex) == 128);
    STATIC_REQUIRE(alignof(GpuBdptLightVertex) == 16);
    STATIC_REQUIRE(offsetof(GpuBdptLightVertex, flight) == 120);
    for (auto lens : {TestLens::Disk, TestLens::Mask}) {
        const auto scene = nested_box(lens);
        REQUIRE((scene.camera.bokeh_width > 0) == (lens == TestLens::Mask));
        // The two samples land in alternate checker cells under either orientation of the mask.
        float min_pdf = kInfinity, max_pdf = 0;
        for (auto uv : {Vec2f{0.03f, 0.12f}, Vec2f{0.45f, 0.12f}}) {
            for (auto pixel : {Vec2f{0.5f, 1.2f}, Vec2f{6, 6}, Vec2f{10, 11}}) {
                const auto eye = generate_camera_ray(scene, pixel, uv, 0.3f);
                REQUIRE(eye.valid);
                float position, angle;
                eval_camera_pdf(scene, eye.ray, position, angle);
                min_pdf = std::min(min_pdf, position);
                max_pdf = std::max(max_pdf, position);
                CHECK(position == Approx(eye.pdf_pos).epsilon(1e-5));
                CHECK(angle == Approx(eye.pdf_dir).epsilon(1e-5));
                for (float distance : {0.5f, 3.0f}) {
                    const auto ref = eye.ray.origin + eye.ray.dir * distance;
                    const auto splat = sample_camera_wi(scene, ref, uv);
                    REQUIRE(splat.valid);
                    CHECK(splat.raster_pos.x == Approx(pixel.x).margin(1e-5));
                    CHECK(splat.raster_pos.y == Approx(pixel.y).margin(1e-5));
                    CHECK(splat.pdf == Approx(position * distance * distance / -eye.ray.dir.z).epsilon(1e-5));
                    CHECK(splat.weight.r * distance * distance == Approx(angle).epsilon(1e-5));
                }
            }
        }
        CHECK(max_pdf / min_pdf == Approx(lens == TestLens::Mask ? 4.0f : 1.0f).epsilon(1e-5));
    }
}

TEST_CASE("Nested eligibility rejects unsupported transport even with a finite emitter",
          "[transport][unified][nested]") {
    auto scene = nested_box();
    auto cfg = nested_config();
    REQUIRE(scene_eligible_for_nested_bidirectional(scene, cfg));
    SECTION("disabled") { cfg.unified_bidirectional = false; }
    SECTION("mixed area and point lights") { scene.lights.emplace_back().type = LIGHT_POINT; }
    SECTION("mixed area and directional lights") { scene.lights.emplace_back().type = LIGHT_DIRECTIONAL; }
    SECTION("physical sky") { scene.lights.emplace_back().type = LIGHT_PHYSICAL_SKY; }
    SECTION("SMS") { scene.has_refractive_casters = true; }
    SECTION("thin glass") { scene.has_thin_glass = true; }
    SECTION("facet beams") { scene.has_facet_beams = true; }
    SECTION("spectral") { scene.has_spectral_features = true; }
    SECTION("global medium") { scene.global_medium_idx = 0; }
    SECTION("medium interface") { scene.instances.front().interior_medium_idx = 0; }
    SECTION("subsurface wall") { scene.materials[scene.instances.front().material_idx].type = MAT_SUBSURFACE; }
    SECTION("realistic lens") { scene.camera.type = CAM_REALISTIC_LENS; }
    CHECK_FALSE(scene_eligible_for_nested_bidirectional(scene, cfg));
}

TEST_CASE("CPU nested bypass preserves the full eye film and budget", "[transport][unified][nested]") {
    auto scene = nested_box();
    auto cfg = nested_config();
    SECTION("one sample") { cfg.spp = 1; }
    SECTION("diffuse only") {
        scene.instances.back().material_idx = scene.instances.front().material_idx;
        cfg.spp = 16;
    }
    CHECK_FALSE(scene_eligible_for_nested_bidirectional(scene, cfg));
    const AccelScene accel(scene);
    AdaptiveStats stats;
    const auto image = render_cpu(accel, cfg, &stats);
    CHECK(stats.spp_bdpt == 0);
    CHECK(stats.spp_mmlt == 0);
    CHECK(stats.b_tilde == 0);
    CHECK(stats.total_samples == image.beauty.pixel_count() * cfg.spp);
    cfg.unified_bidirectional = false;
    const auto eye = render_cpu(accel, cfg);
    CHECK(std::ranges::equal(image.beauty.pixels(), eye.beauty.pixels(),
                             [](Color3f a, Color3f b) { return a.r == b.r && a.g == b.g && a.b == b.b; }));
}

TEST_CASE("CPU nested rough glass under an area light preserves eye energy", "[transport][unified][nested][wf-bdpt]") {
    for (auto lens : {TestLens::Pinhole, TestLens::Disk, TestLens::Mask}) {
        CAPTURE(lens);
        const auto scene = nested_box(lens);
        const auto rgb = nested_mean(scene, render_witness);
        auto cfg = nested_config();
        cfg.unified_bidirectional = false;
        const auto eye = mean_rgb(render_cpu(AccelScene(scene), cfg));
        REQUIRE(eye.luminance() > 0.1f);
        for (int c = 0; c < 3; ++c)
            CHECK(rgb[c] == Approx(eye[c]).epsilon(0.025));
    }
}

TEST_CASE("Nested pilot miss leaves the full CPU eye estimator intact", "[transport][unified][nested]") {
    auto scene = nested_box();
    scene.lights.front().radiance = {};
    auto cfg = nested_config();
    cfg.spp = 8;
    REQUIRE(scene_eligible_for_nested_bidirectional(scene, cfg));
    AdaptiveStats stats;
    const auto img = render_witness(scene, cfg, &stats);
    CHECK(stats.spp_bdpt == 0);
    CHECK(stats.spp_mmlt == 0);
    CHECK(stats.avg_spp == cfg.spp);
    CHECK(mean_rgb(img).is_black());
}

TEST_CASE("Nested splats are independent of adaptive eye counts", "[transport][unified][nested]") {
    const auto scene = nested_box();
    auto cfg = nested_config();
    cfg.adaptive_threshold = 1e6f; // fixed 32-spp base and minimum refinement
    AdaptiveStats stats;
    const auto image = render_witness(scene, cfg, &stats);
    CHECK(stats.avg_spp == 32 + cfg.adaptive_floor_spp);
    CHECK(stats.spp_bdpt + stats.spp_mmlt == 32);
    lucent::test::check_split_energy(image);
    auto eye_cfg = cfg;
    eye_cfg.spp -= stats.spp_bdpt + stats.spp_mmlt;
    eye_cfg.path_filter = PathFilter::NestedEye;
    const auto eye = render_pathtracer_cpu(AccelScene(scene), eye_cfg);
    float residual = 0;
    for (size_t i = 0; i < image.beauty.pixel_count(); ++i) {
        const auto delta = image.beauty.pixels()[i] - eye.beauty.pixels()[i];
        residual += delta.luminance();
        for (size_t k = 0; k < 3; ++k)
            REQUIRE(image.caustic().pixels()[i][k] == Approx(eye.caustic().pixels()[i][k] + delta[k]).margin(1e-5f));
    }
    REQUIRE(residual > 0);
    const auto y = mean_rgb(image).luminance();
    cfg.adaptive_threshold = 0;
    CHECK(y == Approx(mean_rgb(render_witness(scene, cfg, nullptr)).luminance()).epsilon(0.04));
}

TEST_CASE("CPU nested rough conductor conserves white-furnace energy", "[transport][unified][nested][furnace]") {
    // Near normal incidence the conductor uses the supplied 0.8 F0. The whole raster hits it.
    const auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":24},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"mirror":{"type":"rough_conductor","roughness":0.10,"albedo":[0.8,0.8,0.8]}},
        "objects":[{"type":"rectangle","material":"mirror"}]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    const auto rgb = nested_mean(*scene, render_witness);
    for (int c = 0; c < 3; ++c)
        CHECK(rgb[c] == Approx(0.8f).epsilon(0.05));
}

#if LUCENT_WITH_METAL
TEST_CASE("Metal nested rough glass under an area light matches CPU", "[metal][unified][nested][parity][wf-bdpt]") {
    for (auto lens : {TestLens::Pinhole, TestLens::Disk, TestLens::Mask}) {
        CAPTURE(lens);
        const auto scene = nested_box(lens);
        const auto cpu = nested_mean(scene, render_witness);
        const auto gpu = nested_mean(scene, [](const CompiledScene& s, const RenderConfig& cfg, AdaptiveStats* stats) {
            auto image = render_metal(s, cfg, stats);
            if (!image) FAIL(image.error());
            return std::move(*image);
        });
        auto cfg = nested_config();
        cfg.unified_bidirectional = false;
        const auto reference = render_metal(scene, cfg);
        REQUIRE(reference);
        const auto eye = mean_rgb(*reference);
        for (int c = 0; c < 3; ++c) {
            CHECK(gpu[c] == Approx(cpu[c]).epsilon(0.025));
            CHECK(gpu[c] == Approx(eye[c]).epsilon(0.025));
        }
    }
}
#endif

TEST_CASE("Adaptive renders the same emitter with and without a global medium on CPU and Metal",
          "[transport][adaptive][metal][volume][parity]") {
    const auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":2},
        "materials":{"lamp":{"type":"emissive","emission":[1,2,3]}},
        "objects":[{"type":"rectangle","material":"lamp"}],
        "media":{"glow":{"type":"homogeneous","emission":[0.5,0.25,1]}}
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->media.size() == 1);
    RenderConfig cfg;
    cfg.spp = 4;
    cfg.max_depth = 1;
    for (bool active : {false, true}) {
        CAPTURE(active);
        scene->global_medium_idx = active ? 0u : LU_INVALID_INDEX;
        REQUIRE(scene_has_media(*scene) == active);
        // Zero extinction adds emission times distance; all rays travel 2 +/- 0.001 units.
        const Color3f expected = active ? Color3f{2, 2.5f, 5} : Color3f{1, 2, 3};
        check_volume_parity(*scene, [&](const char* backend, const auto& render) {
            CAPTURE(backend);
            const auto rgb = mean_rgb(render(cfg));
            for (size_t c = 0; c < 3; ++c)
                CHECK(rgb[c] == Approx(expected[c]).margin(0.001));
            return std::array{rgb};
        });
    }
}

TEST_CASE("Filtered CPU BDPT partitions every pixel and Hybrid preserves RGB energy", "[transport][hybrid]") {
    const auto scene = partition_scene();
    const AccelScene accel(scene);
    check_partition(
        [&](const RenderConfig& cfg, AdaptiveStats* stats = nullptr) { return render_cpu(accel, cfg, stats); });
}

#if LUCENT_WITH_METAL
TEST_CASE("Metal BDPT partitions every pixel and Hybrid matches CPU", "[metal][hybrid][parity]") {
    const auto scene = partition_scene();
    const auto gpu = check_partition([&](const RenderConfig& cfg, AdaptiveStats* stats = nullptr) {
        auto image = render_metal(scene, cfg, stats);
        if (!image) FAIL(image.error());
        return std::move(*image);
    });
    const auto cpu = mean_rgb(render_cpu(AccelScene(scene), partition_config()));
    for (int i = 0; i < 3; ++i)
        CHECK(gpu[i] == Approx(cpu[i]).epsilon(0.08));
}
#endif

TEST_CASE("BDPT and Hybrid transport directional light through a heterogeneous Mie cloud",
          "[transport][metal][volume][heterogeneous][parity]") {
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,3],"target":[0,0,0],"fov":18},
        "lights":[{"type":"directional","direction":[0,1,0],"radiance":[20,20,20]}],
        "media":{"cloud":{"type":"heterogeneous_cloud","resolution":[17,17,17],
                          "sigma_a":[0.05,0.2,0.4],"sigma_s":[1.1,1,0.9],"droplet_diameter_um":10}},
        "materials":{"boundary":{"type":"medium_boundary"}},
        "objects":[{"type":"cube","material":"boundary","interior_medium":"cloud","transform":{"scale":[2,2,2]}}]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    check_volume_parity(*scene, [](const char* backend, const auto& render) {
        auto cfg = volume_config();
        cfg.max_depth = 3;
        const std::array kinds{IntegratorKind::Adaptive, IntegratorKind::BDPT, IntegratorKind::MMLT,
                               IntegratorKind::Hybrid};
        std::array<Color3f, kinds.size()> means;
        for (size_t i = 0; i < kinds.size(); ++i) {
            cfg.integrator = kinds[i];
            // Adaptive rarely samples the narrow forward lobe on its second scatter toward the sun.
            cfg.spp = i == 0 ? 8192 : 512;
            means[i] = mean_rgb(render(cfg));
            CAPTURE(backend, i, means[i].r, means[i].g, means[i].b);
            REQUIRE(means[i].luminance() > 0.01f);
            if (i != 0)
                for (size_t c = 0; c < 3; ++c)
                    CHECK(means[i][c] == Approx(means[0][c]).epsilon(0.10));
        }
        return means;
    });
}

TEST_CASE("Absorbing fire emits both directly and behind two glass interfaces",
          "[transport][metal][volume][heterogeneous][hybrid][parity]") {
    // The glass covers half the frame. Only s=0 can sample the blackbody, at depths
    // zero and two respectively. No scattering or surface light can mask lost emission.
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,-0.45,3],"target":[0,-0.45,0],"fov":10},
        "media":{"flame":{"type":"heterogeneous_fire","resolution":[21,21,21],"sigma_a":[2,2,2]}},
        "global_medium":"flame",
        "materials":{"glass":{"type":"dielectric","ior":1.4}},
        "objects":[{"type":"cube","material":"glass","transform":{"translate":[0.5,-0.45,1.6],"scale":[1,1,0.2]}}]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->lights.empty());
    check_volume_parity(*scene, [](const char* backend, const auto& render) {
        auto cfg = volume_config();
        cfg.max_depth = 3;
        cfg.integrator = IntegratorKind::Adaptive;
        const auto reference = mean_rgb(render(cfg));
        REQUIRE(reference.r > reference.g);
        REQUIRE(reference.g > 0.0f);
        cfg.integrator = IntegratorKind::BDPT;
        const auto full = render(cfg);
        cfg.path_filter = PathFilter::SmoothOnly;
        const auto smooth = render(cfg);
        cfg.path_filter = PathFilter::HardOnly;
        const auto hard = render(cfg);
        REQUIRE(mean_rgb(smooth).r > 0.1f * reference.r);
        REQUIRE(mean_rgb(hard).r > 0.1f * reference.r);
        check_class_sum(full, smooth, hard);
        cfg.path_filter = PathFilter::All;
        cfg.integrator = IntegratorKind::MMLT;
        const auto mmlt = mean_rgb(render(cfg));
        cfg.integrator = IntegratorKind::Hybrid;
        const auto hybrid = mean_rgb(render(cfg));
        const std::array means{reference, mean_rgb(full), mmlt, hybrid};
        for (size_t i = 1; i < means.size(); ++i) {
            CAPTURE(backend, i, means[i].r, means[i].g, means[i].b);
            for (size_t c = 0; c < 3; ++c)
                CHECK(means[i][c] == Approx(reference[c]).epsilon(0.08));
        }
        return means;
    });
}

TEST_CASE("Beer-Lambert transport and in-scattering through colored liquid glass",
          "[transport][metal][volume][liquid][parity]") {
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":2},
        "media":{"liquid":{"type":"homogeneous","sigma_a":[0.1,0.6,1.1],"sigma_s":[0.5,0.4,0.3],"g":0.65}},
        "materials":{
            "glass":{"type":"dielectric","ior":1.33},
            "lamp":{"type":"emissive","emission":[1,1,1]}
        },
        "objects":[
            {"type":"cube","material":"glass","interior_medium":"liquid",
             "transform":{"translate":[0,0,0.5],"scale":[4,4,1]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0,0,-0.05],"scale":[2,2,1]}}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene_has_media(*scene));
    check_volume_parity(*scene, [](const char* backend, const auto& render) {
        auto cfg = volume_config();
        const std::array kinds{IntegratorKind::Adaptive, IntegratorKind::BDPT, IntegratorKind::MMLT};
        std::array<Color3f, 6> means;
        // At depth three only E-S-S-L fits. Two normal-incidence Fresnel transmissions
        // and one unit of Beer extinction; the 2-degree field changes this by <0.1%.
        const float transmission = 1 - sqr(0.33f / 2.33f);
        const Color3f extinction{0.6f, 1.0f, 1.4f};
        for (size_t i = 0; i < kinds.size(); ++i) {
            cfg.integrator = kinds[i];
            cfg.max_depth = 3;
            const auto beam = mean_rgb(render(cfg));
            cfg.max_depth = 5;
            const auto scattered = mean_rgb(render(cfg));
            means[i] = beam;
            means[i + kinds.size()] = scattered;
            CAPTURE(backend, static_cast<uint32_t>(cfg.integrator), beam.r, beam.g, beam.b, scattered.r, scattered.g,
                    scattered.b);
            CHECK(scattered.r > 1.1f * beam.r);
            for (size_t c = 0; c < 3; ++c) {
                CHECK(beam[c] == Approx(sqr(transmission) * std::exp(-extinction[c])).epsilon(0.06));
                if (i != 0) CHECK(scattered[c] == Approx(means[kinds.size()][c]).epsilon(0.07));
            }
        }
        return means;
    });
}

TEST_CASE("Physical sky keeps its directional density for single scattering inside bounded fog",
          "[transport][metal][volume][sky][parity]") {
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,3],"target":[0,0,-1],"fov":15},
        "environment":{"type":"physical_sky","sun_direction":[0,1,0]},
        "media":{"fog":{"type":"homogeneous","sigma_a":[0.2,0.2,0.2],"sigma_s":[0.5,0.5,0.5],"g":0.3}},
        "materials":{"black":{"type":"diffuse","albedo":[0,0,0]},"boundary":{"type":"medium_boundary"}},
        "objects":[
            {"type":"sphere","material":"boundary","center":[0,0,1.1],"radius":1,"interior_medium":"fog"},
            {"type":"rectangle","material":"black"}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    check_volume_parity(*scene, [](const char* backend, const auto& render) {
        // The black backdrop leaves only L-M-E. The sky has no area normal; treating it
        // as a finite endpoint removes the dominant direct-light proposal from MIS.
        auto cfg = volume_config();
        cfg.max_depth = 2;
        cfg.integrator = IntegratorKind::Adaptive;
        const auto reference = mean_rgb(render(cfg));
        cfg.integrator = IntegratorKind::BDPT;
        const auto bdpt = mean_rgb(render(cfg));
        cfg.integrator = IntegratorKind::MMLT;
        const auto mmlt = mean_rgb(render(cfg));
        CAPTURE(backend, reference.luminance(), bdpt.luminance(), mmlt.luminance());
        REQUIRE(reference.luminance() > 0.1f);
        for (size_t c = 0; c < 3; ++c) {
            CHECK(bdpt[c] == Approx(reference[c]).epsilon(0.06));
            CHECK(mmlt[c] == Approx(reference[c]).epsilon(0.06));
        }
        return std::array{reference, bdpt, mmlt};
    });
}

TEST_CASE("A glass ball focuses a directional beam into a bounded fog box",
          "[transport][metal][volume][caustic][parity]") {
    // The entire fog box lies in the sphere's geometric shadow. At depth four only
    // L-S-S-M-E reaches the camera; neither NEE nor a camera walk can hit a directional source.
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,2.1],"target":[0,0,0],"fov":13},
        "lights":[{"type":"directional","direction":[0,1,0],"radiance":[40,40,40]}],
        "media":{"fog":{"type":"homogeneous","sigma_a":[0.12,0.12,0.12],"sigma_s":[1.5,1.5,1.5],"g":0.3}},
        "materials":{"glass":{"type":"dielectric","ior":1.5},"boundary":{"type":"medium_boundary"}},
        "objects":[
            {"type":"sphere","material":"glass","center":[0,0.75,0],"radius":0.5},
            {"type":"cube","material":"boundary","interior_medium":"fog","transform":{"scale":[0.46,0.36,0.46]}}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    check_volume_parity(*scene, [](const char* backend, const auto& render) {
        auto cfg = volume_config();
        cfg.integrator = IntegratorKind::BDPT;
        cfg.max_depth = 3;
        cfg.spp = 16;
        CHECK(mean_rgb(render(cfg)).is_black());
        cfg = volume_config();
        cfg.max_depth = 4;
        const std::array kinds{IntegratorKind::LightTracer, IntegratorKind::BDPT, IntegratorKind::MMLT,
                               IntegratorKind::Hybrid};
        std::array<Color3f, 4> means;
        for (size_t i = 0; i < kinds.size(); ++i) {
            cfg.integrator = kinds[i];
            const auto film = render(cfg);
            means[i] = mean_rgb(film);
            const float mean = means[i].luminance();
            float core = 0;
            for (uint32_t y = 0; y < 12; ++y)
                for (uint32_t x = 4; x < 8; ++x)
                    core += film.beauty.at(x, y).luminance();
            CAPTURE(backend, static_cast<uint32_t>(cfg.integrator), mean, core);
            // Independent quadrature over beam radius, azimuth and scatter height:
            // integrate Li (1-F)^2 sigma_s p_HG Tr_light Tr_eye view_pdf / distance^2
            // along the twice-refracted rays; 480x96x96 gives 2.39381, 960x144x144 gives 2.39377.
            CHECK(mean == Approx(2.394).epsilon(0.11));
            if (i != 0) CHECK(mean == Approx(means.front().luminance()).epsilon(0.11));
            CHECK(core > 0.55f * 144 * mean);
        }
        return means;
    });
}

TEST_CASE("Volume scattering preserves the smooth and hard BDPT partition pixel by pixel",
          "[transport][metal][volume][hybrid][parity]") {
    auto scene = partition_scene();
    auto& liquid = scene.media.emplace_back();
    liquid.type = MEDIUM_HOMOGENEOUS;
    liquid.grid_idx = LU_INVALID_INDEX;
    liquid.sigma_a = {0.5f, 1, 0.25f, 1};
    liquid.sigma_s = {1, 1, 1, 2};
    liquid.g = 0.4f;
    for (auto& instance : scene.instances)
        if (scene.materials[instance.material_idx].type == MAT_DIELECTRIC) instance.interior_medium_idx = 0;
    check_volume_parity(scene, [](const char* backend, const auto& render) {
        auto cfg = partition_config();
        cfg.integrator = IntegratorKind::BDPT;
        const auto full = render(cfg);
        cfg.path_filter = PathFilter::SmoothOnly;
        const auto smooth = render(cfg);
        cfg.path_filter = PathFilter::HardOnly;
        const auto hard = render(cfg);
        const std::array means{mean_rgb(full), mean_rgb(smooth), mean_rgb(hard)};
        CAPTURE(backend, means[0].r, means[1].r, means[2].r);
        REQUIRE(means[1].luminance() > 0.1f);
        REQUIRE(means[2].luminance() > 0.1f);
        check_class_sum(full, smooth, hard);
        return means;
    });
}

TEST_CASE("MMLT recovers SDS radiance across a diffuse plane behind glass at low SPP", "[transport][mlt][sds]") {
    // The off-axis lamp and its specular image miss the frustum. Both legs cross the
    // slab, leaving just the s=0 camera walk E-S-S-D-S-S-L at depth five.
    auto input = parse_json(R"({
        "render":{"width":8,"height":8},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":8},
        "materials":{
            "glass":{"type":"dielectric","ior":1.5},
            "matte":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "lamp":{"type":"emissive","emission":[100,100,100]}
        },
        "objects":[
            {"type":"rectangle","material":"matte"},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,0,0.4],"rotate_deg":[0,180,0]}},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,0,0.5]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0.5,0,1],
                "rotate_deg":[0,180,0],"scale":[0.1,0.1,1]}}
        ]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    AccelScene accel(*scene);
    RenderConfig config;
    config.sampler = SamplerKind::Independent;
    config.spp = 24;
    config.output_aovs = false;
    config.num_threads = 4;
    config.mlt_bootstrap = 131072;
    config.mlt_chains = 256;
    config.max_depth = 5;
    const auto shorter = render_bdpt_cpu(accel, config);
    REQUIRE(std::ranges::all_of(shorter.beauty.pixels(), [](Color3f c) { return c.is_black(); }));

    // Compare typical pixel energy at equal SPP, not equal work (MMLT also bootstraps).
    // Both means should converge; a rare bright hit can dominate a low-SPP BDPT mean.
    auto median = [](const AovBuffers& image) {
        REQUIRE(image.beauty.pixel_count() == 64);
        std::vector<float> radiance;
        for (auto c : image.beauty.pixels()) {
            REQUIRE(c.is_finite());
            radiance.push_back(c.luminance());
        }
        std::ranges::sort(radiance);
        size_t mid = radiance.size() / 2;
        return 0.5f * (radiance[mid - 1] + radiance[mid]);
    };
    config.max_depth = 6;
    const auto bdpt = render_bdpt_cpu(accel, config);
    const auto mlt = render_mmlt_cpu(accel, config);
    const float baseline = median(bdpt), recovered = median(mlt);
    CAPTURE(baseline, recovered);
    CHECK(recovered > 0.15f);
    CHECK(recovered > 3 * baseline);

    // Small-source estimate at the center: rho * Le * A * T^4 / (pi * (1 + 0.5^2)^2) ~ 0.55.
    // Allow for slab displacement, finite source extent and bootstrap variance.
    float mean = 0;
    for (auto c : mlt.beauty.pixels())
        mean += c.luminance();
    CHECK(mean / mlt.beauty.pixel_count() == Approx(0.55f).margin(0.25f));
}

TEST_CASE("Hybrid resolves SDS while retaining a smooth direct-light floor", "[transport][hybrid][sds]") {
    // The upper half is the slab test, the lower half bare matte. A black divider
    // splits the off-axis lamp at y=0 so no smooth path can light the SDS half.
    auto input = parse_json(R"({
        "render":{"width":8,"height":8},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":8},
        "materials":{
            "glass":{"type":"dielectric","ior":1.5},
            "matte":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "black":{"type":"diffuse","albedo":[0,0,0]},
            "lamp":{"type":"emissive","emission":[200,200,200]}
        },
        "objects":[
            {"type":"rectangle","material":"matte"},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,1,0.4],"rotate_deg":[0,180,0]}},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,1,0.5]}},
            {"type":"rectangle","material":"black","transform":{"translate":[0,0,0.5],"rotate_deg":[90,0,0]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0.5,0,1],
                "rotate_deg":[0,180,0],"scale":[0.1,0.1,1]}}
        ]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);
    RenderConfig cfg;
    cfg.spp = 192; // Give the smooth pass enough Halton samples to cover both halves of the lamp.
    cfg.max_depth = 6;
    cfg.mlt_bootstrap = 262144;
    cfg.mlt_chains = 256;
    cfg.num_threads = 4;
    cfg.output_aovs = false;
    const auto bdpt = render_bdpt_cpu(accel, cfg);
    const auto mlt = render_mmlt_cpu(accel, cfg);
    cfg.integrator = IntegratorKind::Hybrid;
    AdaptiveStats stats;
    const auto hybrid = render_cpu(accel, cfg, &stats);
    REQUIRE(stats.spp_hard > 0);
    REQUIRE(stats.spp_smooth > 0);

    auto measure = [](const AovBuffers& image) {
        REQUIRE(image.beauty.pixel_count() == 64);
        std::array<float, 32> sds;
        float total = 0, direct = 0, squares = 0;
        for (size_t i = 0; i < sds.size(); ++i) {
            sds[i] = image.beauty.pixels()[i].luminance();
            total += sds[i];
            const float floor = image.beauty.pixels()[i + sds.size()].luminance();
            direct += floor;
            squares += floor * floor;
        }
        std::ranges::sort(sds);
        struct Regions {
            float sds_median, sds_mean, floor_mean, floor_deviation;
        };
        const float mean = direct / sds.size();
        return Regions{(sds[15] + sds[16]) / 2, total / sds.size(), mean,
                       safe_sqrt(squares / sds.size() - mean * mean)};
    };
    const auto b = measure(bdpt), m = measure(mlt), a = measure(hybrid);
    CAPTURE(b.sds_median, m.sds_median, a.sds_median, m.sds_mean, a.sds_mean, a.floor_mean, a.floor_deviation,
            m.floor_deviation);
    CHECK(a.sds_median > 0.1f);
    CHECK(a.sds_median > 3 * b.sds_median);
    CHECK(a.sds_mean == Approx(m.sds_mean).epsilon(0.2));
    CHECK(a.floor_mean > 0.3f);
    CHECK(a.floor_mean == Approx(b.floor_mean).epsilon(0.12));
    CHECK(a.floor_deviation < 0.35f * a.floor_mean);
    CHECK(a.floor_deviation < m.floor_deviation);
}

TEST_CASE("BDPT (s=1,t=1) matches Adaptive on defocused bokeh lights for ThinLens and RealisticLens",
          "[transport][bdpt]") {
    auto check_camera = [](const char* camera_json, float radius, uint32_t pt_spp, uint32_t bdpt_spp, float tol) {
        auto text = std::string(R"({
            "render": {"width": 16, "height": 16, "max_depth": 2},
            "camera": )") +
                    camera_json + R"(,
            "materials": {"lamp": {"type": "emissive"}},
            "objects": [{
                "type": "sphere", "material": "lamp",
                "transform": {"translate": [0, 0, 1.4], "scale": )" +
                    std::to_string(radius) + R"(},
                "emission": [80, 40, 15]
            }]
        })";
        auto input = parse_json(text);
        REQUIRE(input);
        auto scene = load_scene_from_json(*input, {});
        REQUIRE(scene);
        AccelScene accel(*scene);
        RenderConfig cfg;
        cfg.sampler = SamplerKind::Independent;
        cfg.max_depth = 2;
        cfg.num_threads = 4;
        cfg.output_aovs = false;
        auto mean_rgb = [](const AovBuffers& img) {
            double sum = 0.0;
            for (auto c : img.beauty.pixels())
                sum += c.luminance();
            return sum / img.beauty.pixel_count();
        };
        cfg.spp = pt_spp;
        double pt = mean_rgb(render_cpu(accel, cfg));
        cfg.spp = bdpt_spp;
        double bdpt = mean_rgb(render_bdpt_cpu(accel, cfg, false));
        double lt = mean_rgb(render_bdpt_cpu(accel, cfg, true));
        CAPTURE(radius, pt, bdpt, lt);
        REQUIRE(pt > 0.01);
        CHECK(bdpt == Approx(pt).epsilon(tol));
        CHECK(lt == Approx(pt).epsilon(tol));
    };
    const char* thin =
        R"({"type":"thinlens","eye":[0,0,-0.8],"target":[0,0,0],"fov":40,"aperture_radius":0.06,"focus_distance":0.8})";
    const char* noct =
        R"({"type":"realistic","preset":"nikkor_z_58_noct","sensor_width":36,"eye":[0,0,-0.8],"target":[0,0,0],"focus_distance":0.8,"f_number":0.95,"aperture_blades":11})";
    // The tiny disk covers ~0.2% of primary rays. Resolve the sparse eye reference, not just lens splats.
    check_camera(thin, 0.04f, 8192, 256, 0.03f);
    check_camera(noct, 0.15f, 2048, 256, 0.03f);
    check_camera(noct, 0.25f, 1024, 256, 0.03f);
}

static Color3f avg_rgb(const AovBuffers& image) {
    Color3f sum{};
    for (const auto& c : image.beauty.pixels())
        sum += c;
    return sum / float(std::max<size_t>(1, image.beauty.pixel_count()));
}

TEST_CASE("Unified Adaptive recovers refractive point-light caustics matching BDPT on CPU and Metal",
          "[transport][metal][caustic][parity]") {
    // A glass ball sits directly below a point light above a diffuse floor. Every pixel sees
    // the floor directly inside the sphere's shadow, so vanilla PT would be strictly black (0).
    auto input = parse_json(R"({
        "render":{"width":24,"height":24},
        "camera":{"eye":[0,0.45,1.2],"target":[0,-0.45,0],"fov":28},
        "lights":[{"type":"point","position":[0,1.4,0],"power":[120,120,120]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "glass":{"type":"dielectric","ior":1.5}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[2,2,1]}},
            {"type":"sphere","material":"glass","center":[0,0.30,0],"radius":0.25}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->has_refractive_casters);
    const AccelScene accel(*scene);

    RenderConfig bdpt_cfg;
    bdpt_cfg.integrator = IntegratorKind::BDPT;
    bdpt_cfg.spp = 128;
    bdpt_cfg.max_depth = 6;
    bdpt_cfg.seed = 901;
    const auto bdpt_ref = avg_rgb(render_cpu(accel, bdpt_cfg));
    REQUIRE(bdpt_ref.luminance() > 0.2f);

    RenderConfig pt_cfg;
    pt_cfg.integrator = IntegratorKind::Adaptive;
    pt_cfg.spp = 64;
    pt_cfg.max_depth = 6;
    pt_cfg.seed = 902;
    const auto cpu_pt = avg_rgb(render_cpu(accel, pt_cfg));
    CAPTURE(bdpt_ref.luminance(), cpu_pt.luminance());
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_pt[c] == Approx(bdpt_ref[c]).epsilon(0.15));

    // Adaptive per-pixel sampling must compose cleanly with progressive caustic passes.
    RenderConfig adapt_cfg = pt_cfg;
    adapt_cfg.spp = 64;
    adapt_cfg.adaptive_threshold = 0.05f;
    adapt_cfg.adaptive_min_spp = 32;
    adapt_cfg.adaptive_check_interval = 16;
    AdaptiveStats cpu_stats{};
    const auto cpu_adapt = avg_rgb(render_cpu(accel, adapt_cfg, &cpu_stats));
    CHECK(cpu_stats.avg_spp > 0.0);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_adapt[c] == Approx(bdpt_ref[c]).epsilon(0.15));

#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, pt_cfg);
    REQUIRE(gpu_res);
    const auto gpu_pt = avg_rgb(*gpu_res);
    CAPTURE(gpu_pt.luminance(), cpu_pt.luminance());
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_pt[c] == Approx(bdpt_ref[c]).epsilon(0.15));
        CHECK(gpu_pt[c] == Approx(cpu_pt[c]).epsilon(0.12));
    }
    AdaptiveStats gpu_stats{};
    auto gpu_adapt_res = render_metal(*scene, adapt_cfg, &gpu_stats);
    REQUIRE(gpu_adapt_res);
    const auto gpu_adapt = avg_rgb(*gpu_adapt_res);
    CHECK(gpu_stats.avg_spp > 0.0);
    for (int c = 0; c < 3; ++c)
        CHECK(gpu_adapt[c] == Approx(bdpt_ref[c]).epsilon(0.15));
#endif
}

TEST_CASE("Unified Adaptive recovers SDS paths (camera -> glass -> diffuse -> glass -> point light) on CPU and Metal",
          "[transport][metal][caustic][sds][parity]") {
    // Camera looks through a flat glass pane S1 at a diffuse floor D lit only through a
    // refractive glass sphere S2 from a point light L: pure E-S-S-D-S-S-L (SDS) transport.
    auto input = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.3],"target":[0,-0.45,0],"fov":26},
        "lights":[{"type":"point","position":[0,1.4,0],"power":[150,150,150]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.85,0.85,0.85]},
            "glass":{"type":"dielectric","ior":1.5}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[2,2,1]}},
            {"type":"sphere","material":"glass","center":[0,0.30,0],"radius":0.25},
            {"type":"cube","material":"glass","transform":{"translate":[0,0.0,0.75],"scale":[1.6,1.2,0.04]}}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 64;
    cfg.max_depth = 8;
    cfg.seed = 777;
    const auto cpu = avg_rgb(render_cpu(accel, cfg));
    CAPTURE(cpu.r, cpu.g, cpu.b);
    REQUIRE(cpu.luminance() > 0.15f);
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, cfg);
    REQUIRE(gpu_res);
    const auto gpu = avg_rgb(*gpu_res);
    CAPTURE(gpu.r, gpu.g, gpu.b);
    REQUIRE(gpu.luminance() > 0.15f);
    for (int c = 0; c < 3; ++c)
        CHECK(gpu[c] == Approx(cpu[c]).epsilon(0.15));
#endif
}

TEST_CASE("Unified Adaptive caustic partition conserves white-furnace energy without double counting",
          "[transport][metal][caustic][furnace][parity]") {
    // A white diffuse floor (albedo 0.8) beneath a lossless glass ball in a uniform unit white
    // environment MUST average 0.8 radiance on the floor: double-counting D->S->L would exceed
    // 0.8, while dropping D->S->L would leave a dark shadow well below 0.8.
    auto input = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.35,1.1],"target":[0,-0.5,0],"fov":22},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "glass":{"type":"dielectric","ior":1.5}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[1.2,1.2,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.35}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 48;
    cfg.max_depth = 8;
    cfg.seed = 404;
    const auto cpu = avg_rgb(render_cpu(accel, cfg));
    CAPTURE(cpu.r, cpu.g, cpu.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu[c] == Approx(0.8f).epsilon(0.08));
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, cfg);
    REQUIRE(gpu_res);
    const auto gpu = avg_rgb(*gpu_res);
    CAPTURE(gpu.r, gpu.g, gpu.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu[c] == Approx(0.8f).epsilon(0.08));
        CHECK(gpu[c] == Approx(cpu[c]).epsilon(0.08));
    }
#endif
}

TEST_CASE("Unified Adaptive caustic MIS avoids float32 cancellation on sub-millimeter droplets in large worlds",
          "[transport][metal][caustic][droplet][parity]") {
    // Sub-millimeter droplets (r = 0.6 mm, r^2 = 3.6e-7) overlapping a large glass sphere
    // in an 8 m world (world_r >= 5.6 m) trigger catastrophic float32 cancellation if
    // perpendicular distance is computed as dot(v,v) - dot(v,d)^2 from the far origin.
    auto furnace_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.35,1.1],"target":[0,-0.5,0],"fov":22},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "glass":{"type":"dielectric","ior":1.5},
            "water":{"type":"dielectric","ior":1.333}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[8,8,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.35},
            {"type":"sphere","material":"water","center":[0.0,0.401,0.0],"radius":0.0006},
            {"type":"sphere","material":"water","center":[0.03,0.399,0.02],"radius":0.0006},
            {"type":"sphere","material":"water","center":[-0.03,0.399,-0.02],"radius":0.0006},
            {"type":"sphere","material":"water","center":[0.01,-0.499,0.05],"radius":0.0006},
            {"type":"sphere","material":"water","center":[-0.02,-0.499,-0.04],"radius":0.0006}
        ]
    })");
    REQUIRE(furnace_json);
    const auto furnace_scene = load_scene_from_json(*furnace_json, {});
    REQUIRE(furnace_scene);
    const AccelScene furnace_accel(*furnace_scene);

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 48;
    cfg.max_depth = 8;
    cfg.seed = 909;
    const auto cpu_furnace = avg_rgb(render_cpu(furnace_accel, cfg));
    CAPTURE(cpu_furnace.r, cpu_furnace.g, cpu_furnace.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_furnace[c] == Approx(0.8f).epsilon(0.08));
#if LUCENT_WITH_METAL
    auto gpu_furnace_res = render_metal(*furnace_scene, cfg);
    REQUIRE(gpu_furnace_res);
    const auto gpu_furnace = avg_rgb(*gpu_furnace_res);
    CAPTURE(gpu_furnace.r, gpu_furnace.g, gpu_furnace.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_furnace[c] == Approx(0.8f).epsilon(0.08));
        CHECK(gpu_furnace[c] == Approx(cpu_furnace[c]).epsilon(0.08));
    }
#endif

    // Directional light: adding 5 sub-millimeter droplets (0.002% of the glass cross-section)
    // must leave total caustic irradiance invariant on both CPU and Metal.
    auto dir_ref_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.2],"target":[0,-0.48,0],"fov":28},
        "lights":[{"type":"directional","direction":[0.15,0.95,0.25],"radiance":[3.0,3.0,3.0]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.75,0.75,0.75]},
            "glass":{"type":"dielectric","ior":1.5}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[8,8,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.32}
        ]
    })");
    REQUIRE(dir_ref_json);
    const auto dir_ref_scene = load_scene_from_json(*dir_ref_json, {});
    REQUIRE(dir_ref_scene);
    const AccelScene dir_ref_accel(*dir_ref_scene);

    auto dir_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.2],"target":[0,-0.48,0],"fov":28},
        "lights":[{"type":"directional","direction":[0.15,0.95,0.25],"radiance":[3.0,3.0,3.0]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.75,0.75,0.75]},
            "glass":{"type":"dielectric","ior":1.5},
            "water":{"type":"dielectric","ior":1.333}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[8,8,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.32},
            {"type":"sphere","material":"water","center":[0.0,0.371,0.0],"radius":0.0006},
            {"type":"sphere","material":"water","center":[0.02,0.370,0.01],"radius":0.0006},
            {"type":"sphere","material":"water","center":[-0.02,0.370,-0.01],"radius":0.0006},
            {"type":"sphere","material":"water","center":[0.01,-0.499,0.04],"radius":0.0006},
            {"type":"sphere","material":"water","center":[-0.03,-0.499,-0.03],"radius":0.0006}
        ]
    })");
    REQUIRE(dir_json);
    const auto dir_scene = load_scene_from_json(*dir_json, {});
    REQUIRE(dir_scene);
    const AccelScene dir_accel(*dir_scene);

    const auto ref_dir = avg_rgb(render_cpu(dir_ref_accel, cfg));
    const auto cpu_dir = avg_rgb(render_cpu(dir_accel, cfg));
    CAPTURE(ref_dir.r, ref_dir.g, ref_dir.b, cpu_dir.r, cpu_dir.g, cpu_dir.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_dir[c] == Approx(ref_dir[c]).epsilon(0.08));
#if LUCENT_WITH_METAL
    auto gpu_dir_res = render_metal(*dir_scene, cfg);
    REQUIRE(gpu_dir_res);
    const auto gpu_dir = avg_rgb(*gpu_dir_res);
    CAPTURE(gpu_dir.r, gpu_dir.g, gpu_dir.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_dir[c] == Approx(ref_dir[c]).epsilon(0.08));
        CHECK(gpu_dir[c] == Approx(cpu_dir[c]).epsilon(0.08));
    }
#endif

    // Distant point light (d ~ 4.5 m, h ~ 9e-9 << 1e-6) must also remain invariant.
    auto pt_ref_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.2],"target":[0,-0.48,0],"fov":28},
        "lights":[{"type":"point","position":[0.4,4.5,0.4],"power":[600,600,600]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.75,0.75,0.75]},
            "glass":{"type":"dielectric","ior":1.5}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[8,8,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.32}
        ]
    })");
    REQUIRE(pt_ref_json);
    const auto pt_ref_scene = load_scene_from_json(*pt_ref_json, {});
    REQUIRE(pt_ref_scene);
    const AccelScene pt_ref_accel(*pt_ref_scene);

    auto pt_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.2],"target":[0,-0.48,0],"fov":28},
        "lights":[{"type":"point","position":[0.4,4.5,0.4],"power":[600,600,600]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.75,0.75,0.75]},
            "glass":{"type":"dielectric","ior":1.5},
            "water":{"type":"dielectric","ior":1.333}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[8,8,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.32},
            {"type":"sphere","material":"water","center":[0.0,0.371,0.0],"radius":0.0006},
            {"type":"sphere","material":"water","center":[0.02,0.370,0.01],"radius":0.0006},
            {"type":"sphere","material":"water","center":[-0.02,0.370,-0.01],"radius":0.0006},
            {"type":"sphere","material":"water","center":[0.01,-0.499,0.04],"radius":0.0006},
            {"type":"sphere","material":"water","center":[-0.03,-0.499,-0.03],"radius":0.0006}
        ]
    })");
    REQUIRE(pt_json);
    const auto pt_scene = load_scene_from_json(*pt_json, {});
    REQUIRE(pt_scene);
    const AccelScene pt_accel(*pt_scene);

    const auto ref_pt = avg_rgb(render_cpu(pt_ref_accel, cfg));
    const auto cpu_pt = avg_rgb(render_cpu(pt_accel, cfg));
    CAPTURE(ref_pt.r, ref_pt.g, ref_pt.b, cpu_pt.r, cpu_pt.g, cpu_pt.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_pt[c] == Approx(ref_pt[c]).epsilon(0.08));
#if LUCENT_WITH_METAL
    auto gpu_pt_res = render_metal(*pt_scene, cfg);
    REQUIRE(gpu_pt_res);
    const auto gpu_pt = avg_rgb(*gpu_pt_res);
    CAPTURE(gpu_pt.r, gpu_pt.g, gpu_pt.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_pt[c] == Approx(ref_pt[c]).epsilon(0.08));
        CHECK(gpu_pt[c] == Approx(cpu_pt[c]).epsilon(0.08));
    }
#endif
}

TEST_CASE("Architectural thin-glass and wave-optics transparent shadows conserve white-furnace energy and match BDPT",
          "[transport][metal][caustic][thin_glass][parity]") {
    // 1. White-furnace conservation under a wave_optics cloche dome and flat thin-glass window:
    // diffuse floor (albedo 0.8) beneath both MUST average ~0.8 (no 6x energy drop, no double counting).
    auto furnace_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.5,1.4],"target":[0,-0.4,0],"fov":28},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "pane":{"type":"dielectric","ior":1.5},
            "cloche":{"type":"wave_optics","ior":1.52,"albedo":[1,1,1],"transmission":0.96,"haze":0.02,"film_thickness_um":0.08,"haze_roughness":0.02}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[3,3,1]}},
            {"type":"cube","material":"pane","transform":{"translate":[0,0.45,0],"scale":[2.0,0.01,2.0]}},
            {"type":"sphere","material":"cloche","center":[0,-0.1,0],"radius":0.32}
        ]
    })");
    REQUIRE(furnace_json);
    const auto furnace_scene = load_scene_from_json(*furnace_json, {});
    REQUIRE(furnace_scene);
    REQUIRE(furnace_scene->has_thin_glass);
    const AccelScene furnace_accel(*furnace_scene);

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 48;
    cfg.max_depth = 10;
    cfg.seed = 612;
    const auto cpu_furnace = avg_rgb(render_cpu(furnace_accel, cfg));
    CAPTURE(cpu_furnace.r, cpu_furnace.g, cpu_furnace.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_furnace[c] == Approx(0.8f).epsilon(0.10));
#if LUCENT_WITH_METAL
    auto gpu_furnace_res = render_metal(*furnace_scene, cfg);
    REQUIRE(gpu_furnace_res);
    const auto gpu_furnace = avg_rgb(*gpu_furnace_res);
    CAPTURE(gpu_furnace.r, gpu_furnace.g, gpu_furnace.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_furnace[c] == Approx(0.8f).epsilon(0.10));
        CHECK(gpu_furnace[c] == Approx(cpu_furnace[c]).epsilon(0.08));
    }
#endif

    // 2. Sunlight through a flat thin-glass window onto a diffuse floor matches Fresnel transmission.
    auto sun_json = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.2,1.2],"target":[0,-0.45,0],"fov":28},
        "lights":[{"type":"directional","direction":[0.0,1.0,0.0],"radiance":[3.0,3.0,3.0]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "pane":{"type":"dielectric","ior":1.5}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[3,3,1]}},
            {"type":"cube","material":"pane","transform":{"translate":[0,0.5,0],"scale":[2.5,0.01,2.5]}}
        ]
    })");
    REQUIRE(sun_json);
    const auto sun_scene = load_scene_from_json(*sun_json, {});
    REQUIRE(sun_scene);
    REQUIRE(sun_scene->has_thin_glass);
    const AccelScene sun_accel(*sun_scene);

    // Normal incidence through two glass faces (n=1.5 -> R=0.04 each): T = (1-0.04)^2 = 0.9216;
    // floor radiance = (0.8 / pi) * 3.0 * 0.9216 = 0.7040.
    const float expected_sun = (0.8f / kPi) * 3.0f * (0.96f * 0.96f);
    const auto cpu_sun = avg_rgb(render_cpu(sun_accel, cfg));
    CAPTURE(expected_sun, cpu_sun.r, cpu_sun.g, cpu_sun.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_sun[c] == Approx(expected_sun).epsilon(0.06));
#if LUCENT_WITH_METAL
    auto gpu_sun_res = render_metal(*sun_scene, cfg);
    REQUIRE(gpu_sun_res);
    const auto gpu_sun = avg_rgb(*gpu_sun_res);
    CAPTURE(gpu_sun.r, gpu_sun.g, gpu_sun.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_sun[c] == Approx(expected_sun).epsilon(0.06));
        CHECK(gpu_sun[c] == Approx(cpu_sun[c]).epsilon(0.06));
    }
#endif
}

TEST_CASE("M04 flat-faceted dispersive TIR beams match BDPT and separate wavelengths on CPU and Metal",
          "[transport][metal][caustic][facet][parity]") {
    // Tilted high-IOR dispersive crystal cube under a directional sun produces flat-faceted TT and
    // internal-reflection (TRT) rainbow beams on the diffuse floor, solved with zero Newton iterations.
    auto input = parse_json(R"({
        "render":{"width":24,"height":24},
        "camera":{"eye":[0,1.2,1.6],"target":[0,-0.48,0],"fov":34},
        "lights":[{"type":"directional","direction":[0.28,0.92,0.26],"radiance":[6.0,6.0,6.0]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.85,0.85,0.85]},
            "gem":{"type":"dielectric","ior":2.1,"abbe_vd":20.0}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[3,3,1]}},
            {"type":"cube","material":"gem","transform":{"translate":[0.08,0.08,0.06],"rotate_deg":[28,35,12],"scale":[0.36,0.36,0.36]}}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->has_facet_beams);
    REQUIRE(!scene->facet_beams.empty());
    const AccelScene accel(*scene);

    auto max_chroma = [](const AovBuffers& img) {
        float best = 0.0f;
        for (const auto& c : img.beauty.pixels())
            best = std::max(best, std::max({c.r, c.g, c.b}) - std::min({c.r, c.g, c.b}));
        return best;
    };

    RenderConfig bdpt_cfg;
    bdpt_cfg.integrator = IntegratorKind::BDPT;
    bdpt_cfg.spp = 128;
    bdpt_cfg.max_depth = 8;
    bdpt_cfg.seed = 311;
    const auto bdpt_img = render_cpu(accel, bdpt_cfg);
    const auto bdpt_avg = avg_rgb(bdpt_img);
    REQUIRE(bdpt_avg.luminance() > 0.5f);

    RenderConfig pt_cfg;
    pt_cfg.integrator = IntegratorKind::Adaptive;
    pt_cfg.spp = 64;
    pt_cfg.max_depth = 8;
    pt_cfg.seed = 312;
    const auto cpu_img = render_cpu(accel, pt_cfg);
    const auto cpu_avg = avg_rgb(cpu_img);
    const float cpu_chroma = max_chroma(cpu_img);
    CAPTURE(bdpt_avg.r, bdpt_avg.g, bdpt_avg.b, cpu_avg.r, cpu_avg.g, cpu_avg.b, cpu_chroma);
    CHECK(cpu_chroma > 0.08f);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_avg[c] == Approx(bdpt_avg[c]).epsilon(0.08));
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, pt_cfg);
    REQUIRE(gpu_res);
    const auto gpu_avg = avg_rgb(*gpu_res);
    const float gpu_chroma = max_chroma(*gpu_res);
    CAPTURE(gpu_avg.r, gpu_avg.g, gpu_avg.b, gpu_chroma);
    CHECK(gpu_chroma > 0.08f);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_avg[c] == Approx(bdpt_avg[c]).epsilon(0.08));
        CHECK(gpu_avg[c] == Approx(cpu_avg[c]).epsilon(0.06));
    }
#endif
}

TEST_CASE("M01 zero-Bernoulli paired-seed MIS is unbiased for finite area-light refractive caustics on CPU and Metal",
          "[transport][metal][caustic][m01][parity]") {
    // Finite emissive rectangle above a glass ball and diffuse floor exercises both M01 manifold NEE
    // and companion single-seed PT replay with zero double-counting and zero Bernoulli trials.
    auto input = parse_json(R"({
        "render":{"width":24,"height":24},
        "camera":{"eye":[0,0.45,1.25],"target":[0,-0.45,0],"fov":28},
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]},
            "glass":{"type":"dielectric","ior":1.5},
            "lamp":{"type":"emissive","emission":[14,14,14]}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[2.5,2.5,1]}},
            {"type":"sphere","material":"glass","center":[0,0.22,0],"radius":0.28},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0,1.25,0],"rotate_deg":[90,0,0],"scale":[0.35,0.35,1]}}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->has_refractive_casters);
    const AccelScene accel(*scene);

    RenderConfig bdpt_cfg;
    bdpt_cfg.integrator = IntegratorKind::BDPT;
    bdpt_cfg.spp = 128;
    bdpt_cfg.max_depth = 6;
    bdpt_cfg.seed = 501;
    const auto bdpt_avg = avg_rgb(render_cpu(accel, bdpt_cfg));
    REQUIRE(bdpt_avg.luminance() > 0.1f);

    RenderConfig pt_cfg;
    pt_cfg.integrator = IntegratorKind::Adaptive;
    pt_cfg.spp = 64;
    pt_cfg.max_depth = 6;
    pt_cfg.seed = 502;
    const auto cpu_avg = avg_rgb(render_cpu(accel, pt_cfg));
    CAPTURE(bdpt_avg.r, bdpt_avg.g, bdpt_avg.b, cpu_avg.r, cpu_avg.g, cpu_avg.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_avg[c] == Approx(bdpt_avg[c]).epsilon(0.10));
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, pt_cfg);
    REQUIRE(gpu_res);
    const auto gpu_avg = avg_rgb(*gpu_res);
    CAPTURE(gpu_avg.r, gpu_avg.g, gpu_avg.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_avg[c] == Approx(bdpt_avg[c]).epsilon(0.10));
        CHECK(gpu_avg[c] == Approx(cpu_avg[c]).epsilon(0.08));
    }
#endif
}

TEST_CASE("M06 directional roots and radiative Jacobians agree with symrs", "[transport][m06][roots]") {
    using namespace lucent::m06;
    const V up{0, 0, 1};
    Patch t{{-0.2, -0.25, 1}, {1, 0, 0}, {0, 1, 0}, up, {0.4, 0, -0.2}, {0, 0.3, -0.1}};
    auto check = [](const Root& r, double u, double v, double g) {
        CHECK(r.u == Approx(u).epsilon(1e-5));
        CHECK(r.v == Approx(v).epsilon(1e-5));
        CHECK(r.g == Approx(g).epsilon(1e-5));
    };
    auto transmission = solve(t, up, 0.75);
    REQUIRE(transmission.count == 1);
    check(transmission.roots[0], 0.224111934460, 0.271943561413, 1.224225511199);
    t.p.z = -1;
    auto reflection = solve(t, up, 1, true);
    REQUIRE(reflection.count == 1);
    check(reflection.roots[0], 0.109020328692, 0.153761922303, 0.328611633565);
    t.p = {0.9, -0.25, 1};
    t.nu = {};
    t.nv = {};
    auto grazing = solve(t, {9999. / 10001, 0, 200. / 10001}, 0.75);
    REQUIRE(grazing.count == 1);
    check(grazing.roots[0], 0.233375319377, 0.25, 0.030226364487);
    // The fold has three physical roots. Two coalesce in s (not u) at x=0.5.
    auto fold = [&](double slope, double x) {
        t.p = {-x, -0.25, 1};
        t.n = {-slope / 2, 0, 1};
        t.nu = {slope, 0, 0};
        auto solutions = solve(t, up, 0.75);
        CAPTURE(slope, x, solutions.count);
        REQUIRE(solutions.count == 3);
        std::sort(solutions.roots, solutions.roots + solutions.count, [](Root a, Root b) { return a.u < b.u; });
        return solutions;
    };
    auto separated = fold(4.1, 0.5001);
    check(separated.roots[0], 0.374384679265, 0.25, 20.939186840333);
    check(separated.roots[1], 0.495995852089, 0.25, 40.122325946870);
    check(separated.roots[2], 0.629835662978, 0.25, 19.021195788488);
    auto near = fold(4.0001, 0.50000001);
    check(near.roots[0], 0.496134565468, 0.25, 23674.837465469712);
    check(near.roots[1], 0.499596044662, 0.25, 41210.518063220795);
    check(near.roots[2], 0.504269411537, 0.25, 17535.513935945386);
    auto compatible = fold(4.1, 0.5);
    const double offset = std::sqrt(std::pow((1 - 1 / 4.1) / 0.75, 2) - 1);
    CHECK(compatible.roots[0].u == Approx(0.5 - offset));
    CHECK(compatible.roots[1].u == Approx(0.5));
    CHECK(compatible.roots[2].u == Approx(0.5 + offset));
}

TEST_CASE("Pinhole above water: directional SDS is missing from BDPT and MMLT", "[transport][sds][m06]") {
    const auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/test_above_water_sds.json");
    REQUIRE(scene);
    REQUIRE(!scene->m06_nodes.empty());
    REQUIRE_FALSE(scene->has_thin_glass);
    REQUIRE_FALSE(scene->has_facet_beams);
    AccelScene accel(*scene);
    RenderConfig cfg;
    cfg.spp = 16;
    cfg.sampler = SamplerKind::Independent;
    cfg.num_threads = 4;
    cfg.max_depth = 5;
    for (auto kind : {IntegratorKind::BDPT, IntegratorKind::MMLT}) {
        cfg.integrator = kind;
        const auto control = render_cpu(accel, cfg);
        CAPTURE(kind, avg_rgb(control).r);
        CHECK(std::ranges::all_of(control.beauty.pixels(), [](auto c) { return c.is_black(); }));
    }
    cfg.integrator = IntegratorKind::Adaptive;
    const auto image = render_cpu(accel, cfg);
    const auto [low, high] = std::ranges::minmax_element(image.beauty.pixels(), {}, &Color3f::r);
    CAPTURE(low->r, high->r, avg_rgb(image).r);
    CHECK(avg_rgb(image).r > 0.3f);
    CHECK(high->r > 2 * low->r);
}

namespace lucent::detail {
void compile_scene(CompiledScene&);
}

TEST_CASE("P04 remains finite at the cubic focus and selects the half-open pixel", "[transport][m06][p04]") {
    using namespace lucent::m06;
    const V up{0, 1, 0}, floor{};
    const Patch patch{{-.5, 1, -.25}, {1, 0, 0}, {0, 0, 1}, {-2, 1, 0}, {4, 0, 0}, {}};
    Film camera{{0, .5, 0}, {0, -1, 0}, {.5, 0, 0}, {0, 0, .5}};
    const auto focus = splat(patch, up, .75, .5, .25, camera, floor, up);
    CHECK(focus.g == Approx(8.)); // J_X=0, K=1, 2 J_C=1/8
    CHECK(splat(patch, up, .75, .5, .375, camera, floor, up).g == 0);
    CHECK(splat(patch, up, .75, .5, .125, camera, floor, up).g == Approx(8.));
    // An oblique camera ray on a tilted receiver: compare differential area
    // to the central-difference footprint, independent of the forward estimator.
    const V h{.6, .8, 0};
    auto intersection = [&](double i, double j) {
        const auto d = camera.f + camera.dx * i + camera.dy * j;
        return camera.eye - d * (dot(h, camera.eye) / dot(h, d));
    };
    constexpr double eps = 1e-5;
    const auto dx = intersection(.3 + eps, .1) - intersection(.3 - eps, .1);
    const auto dy = intersection(.3, .1 + eps) - intersection(.3, .1 - eps);
    CHECK(norm(pixel_area(camera, intersection(.3, .1), h)) ==
          Approx(norm(cross(dx, dy)) / (2 * eps * eps)).epsilon(1e-8));
}

namespace lucent::test {
// One physical fold, 128 statistically identical row pixels. Each pair of
// triangles spans exactly one row in z. All refracted x lie inside the column.
void check_p04_fold(AovBuffers (*render)(const CompiledScene&, const RenderConfig&, AdaptiveStats*)) {
    auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/test_above_water_sds.json");
    REQUIRE(scene);
    constexpr unsigned rows = 128;
    constexpr double slope = 4.1, half_width = 0.125, pixel = 1. / 64;
    auto& camera = scene->camera;
    camera.width = 1;
    camera.height = rows;
    camera.fov_y_rad = 2 * std::atan(float(rows * pixel));
    const auto view = Mat4f::look_at({0, .5f, 0}, {0, 0, 0}, {0, 0, 1});
    camera.camera_to_world = to_gpu_mat4(view);
    camera.world_to_camera = to_gpu_mat4(view.inverse());
    scene->lights.front().dir_power = to_gpu4(Vec3f{0, 1, 0});
    scene->materials[scene->instances.front().material_idx].eta.x = 4.f / 3;
    scene->instances.front().flags = 0;
    scene->vertices.clear();
    scene->triangles.clear();
    auto& mesh = scene->meshes.front();
    mesh = {0, 2 * (rows + 1), 0, 2 * rows, {}};
    for (unsigned i = 0; i <= rows; ++i) {
        for (double x : {-half_width, half_width}) {
            const Vec3f p{float(x), 1, float((double(i) - rows / 2) * pixel)};
            scene->vertices.push_back({to_gpu4(p), to_gpu4(normalize({float(slope * x), 1, 0}))});
            mesh.local_bounds.extend(p);
        }
        if (i) {
            unsigned j = 2 * (i - 1);
            scene->triangles.push_back({j, j + 2, j + 3, 0});
            scene->triangles.push_back({j, j + 3, j + 1, 0});
        }
    }
    detail::compile_scene(*scene);
    REQUIRE(scene->m06_nodes.size() == 4 * rows - 1);
    // The true fold is at x=0.0729008009 on the sheet, X=-0.001207783 on the floor.
    const auto xf = scene->instance_transform(0, 0);
    float peak = 0;
    for (const auto& node : scene->m06_nodes) {
        if (node.prim_idx == LU_INVALID_INDEX) continue;
        const auto leaf = mnee::m06_leaf(*scene, node, xf, {-.0012077f, 0, .5f * pixel});
        const auto roots = m06::solve(leaf.patch(), {0, 1, 0}, .75);
        for (int i = 0; i < roots.count; ++i)
            peak = std::max(peak, float(roots.roots[i].g));
    }
    CAPTURE(peak);
    REQUIRE(peak > 1000);
    // Exact integral of (1-Fr) d_y/sqrt(1+7t²/16) dt (symrs certificate).
    const double t = slope * half_width, w = t / (4 * (1 + std::sqrt(1 + 7 * t * t / 16))), q = 1 + w * w;
    const double primitive =
        4. / 49 * (-144 * w / (q * q) + 264 * w / q - 216 * std::atan(w) + 96 * std::log((1 + w) / (1 - w)));
    const double expected = 4 * .8 * kInvPi * 2 * primitive / (slope * pixel);
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.max_depth = 2;
    cfg.num_threads = 3;
    cfg.sampler = SamplerKind::Independent;
    cfg.firefly_clamp = 0;
    cfg.adaptive_threshold = 0;
    auto stats = [](const AovBuffers& image) {
        double sum = 0, sum2 = 0;
        for (auto c : image.beauty.pixels()) {
            sum += c.r;
            sum2 += double(c.r) * c.r;
        }
        return std::pair{sum / rows, (sum2 - sum * sum / rows) / (rows - 1)};
    };
    // Zero aperture reproduces the identical pinhole rays but is not a P04 chart.
    camera.type = CAM_THINLENS;
    camera.aperture_radius = 0;
    const auto [base, base_var] = stats(render(*scene, cfg, nullptr));
    camera.type = CAM_PERSPECTIVE;
    const auto dual = render(*scene, cfg, nullptr);
    check_split_energy(dual);
    for (size_t i = 0; i < dual.beauty.pixel_count(); ++i) {
        CHECK(dual.caustic().pixels()[i].r == Approx(dual.beauty.pixels()[i].r).margin(1e-5f));
        CHECK(dual.diffuse().pixels()[i].is_black());
    }
    const auto [mean, var] = stats(dual);
    CAPTURE(base, base_var, mean, var, base_var / var, expected);
    CHECK(mean == Approx(expected).epsilon(.005));
    CHECK(var > 0);
    CHECK(base_var > 100 * var);
#if LUCENT_WITH_METAL
    if (render != render_witness) {
        const auto reference = render_witness(*scene, cfg, nullptr);
        const auto [cpu, cpu_var] = stats(reference);
        double error = 0;
        for (unsigned i = 0; i < rows; ++i)
            error += std::abs(reference.beauty.pixels()[i].r - dual.beauty.pixels()[i].r);
        CAPTURE(cpu, cpu_var, error / (rows * cpu));
        CHECK(mean == Approx(cpu).epsilon(.002));
        CHECK(error / (rows * cpu) < .005);
    }
#endif
    // Move the finite floor edge through the caustic. The optical map is odd,
    // so exactly half the integral survives. Rejecting a splat when the *other*
    // camera sample missed this rectangle would lose another factor of two.
    auto& floor = scene->instances.at(1);
    REQUIRE(floor.shape_type == SHAPE_RECTANGLE);
    auto transform = from_gpu_mat4(floor.to_world);
    transform(0, 3) = transform(0, 0);
    floor.to_world = to_gpu_mat4(transform);
    floor.to_local = to_gpu_mat4(transform.inverse());
    detail::compile_scene(*scene);
    const auto [half, half_var] = stats(render(*scene, cfg, nullptr));
    CAPTURE(half, half_var);
    CHECK(half == Approx(expected / 2).epsilon(.025));
}
} // namespace lucent::test

TEST_CASE("P04 pinhole fold conserves flux and reduces per-pixel variance", "[transport][m06][p04]") {
    lucent::test::check_p04_fold(render_witness);
}

TEST_CASE("M06 dielectric reflection is achromatic and transmission carries the sheet tint", "[transport][m06]") {
    auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/test_above_water_sds.json");
    REQUIRE(scene);
    scene->instances.resize(1); // No floor occluding the reflected connection.
    scene->instances.front().flags = 0;
    auto& glass = scene->materials[scene->instances.front().material_idx];
    glass.eta.x = 1.5f;
    glass.albedo_const = {1, 0.5f, 0, 0};
    // Normal (z/4, -1, 0) makes a smooth sheet, not thin glass. This shear
    // leaves the unit Jacobian of the central, normal-incidence root unchanged.
    scene->vertices = {
        {{-1, 1, -1, 0}, {-0.25f, -1, 0, 0}}, {{1, 1, -1, 0}, {-0.25f, -1, 0, 0}}, {{0, 1, 1, 0}, {0.25f, -1, 0, 0}}};
    scene->triangles = {{0, 1, 2, 0}};
    scene->meshes.front() = {0, 3, 0, 1, {{-1, 1, -1}, {1, 1, 1}}};
    detail::compile_scene(*scene);
    REQUIRE(scene->m06_nodes.size() == 1);
    const AccelScene accel(*scene);
    SurfaceHit receiver{};
    receiver.geom_normal = {0, 1, 0};
    Sampler sampler;
    auto connect = [&](float direction) {
        LightDirectSample light;
        light.wi = {0, direction, 0};
        light.weight = Color3f::white();
        return mnee::eval_m06(accel, receiver, {}, {}, LU_INVALID_INDEX, true, false, light, sampler, false);
    };
    const auto reflected = connect(-1);
    for (int c = 0; c < 3; ++c)
        CHECK(reflected[c] == Approx(0.04f * kInvPi));
    const auto transmitted = connect(1);
    REQUIRE(transmitted.r > 0);
    CHECK(transmitted.g == Approx(0.5f * transmitted.r));
    CHECK(transmitted.b == 0);
}

TEST_CASE("M06 directional floor caustics match closed-form irradiance", "[transport][metal][sds][m06]") {
    auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/test_above_water_sds.json");
    REQUIRE(scene);
    scene->vertices.clear();
    scene->triangles = {{0, 1, 3, 0}, {0, 3, 2, 0}};
    scene->meshes.front() = {0, 4, 0, 2, {}};
    scene->instances.front().flags = 0;
    scene->camera.fov_y_rad = 0.005f;
    RenderConfig cfg;
    cfg.spp = 32;
    cfg.num_threads = 4;
    cfg.sampler = SamplerKind::Independent;
    cfg.integrator = IntegratorKind::Adaptive;
    float expected = 0;
    SECTION("pinhole above the interface") {
        // For y=1 and N=(x,1,z)/sqrt(3), the unique central root has
        // G=ior^2, cancelling the radiance factor on the camera leg.
        for (float x : {-1.f, 1.f})
            for (float z : {-1.f, 1.f}) {
                const Vec3f vertex{x, 1, z};
                scene->vertices.push_back({to_gpu4(vertex), to_gpu4(normalize(vertex))});
            }
        scene->lights.front().dir_power = to_gpu4(Vec3f{0, 1, 0});
        scene->camera.camera_to_world = to_gpu_mat4(Mat4f::look_at({0, 2, 0}, {0, 0, 0}, {0, 0, 1}));
        cfg.max_depth = 3;
        expected = 4 * 0.8f * kInvPi * sqr(1 - sqr(0.333f / 2.333f));
    }
    SECTION("straight shadow misses the caster") {
        // Direct x=4/3 clears the quad. Snell reaches x=3/4 with w=(.6,.8,0).
        // N=(0,1,z/2) up to scale gives transverse magnification 1/(1-7/32).
        for (float x : {.65f, .85f})
            for (float z : {-.1f, .1f}) {
                scene->vertices.push_back({to_gpu4(Vec3f{x, 1, z}), to_gpu4(normalize({0, 1, z / 2}))});
            }
        scene->materials[scene->instances.front().material_idx].eta.x = 4.f / 3;
        scene->lights.front().dir_power = to_gpu4(Vec3f{.8f, .6f, 0});
        scene->camera.camera_to_world = to_gpu_mat4(Mat4f::look_at({0, .5f, 0}, {0, 0, 0}, {0, 0, 1}));
        cfg.max_depth = 2;
        expected = 4 * 0.8f * kInvPi * 0.6f * (1 + (1 - 0.0392f) * 32 / 25);
    }
    for (const auto& vertex : scene->vertices)
        scene->meshes.front().local_bounds.extend(from_gpu_vec3(vertex.pos_u));
    detail::compile_scene(*scene);
    REQUIRE_FALSE(scene->has_thin_glass);
    REQUIRE(scene->m06_nodes.size() == 3);
    const auto cpu = avg_rgb(render_cpu(AccelScene(*scene), cfg));
    CAPTURE(expected, cpu.r);
    CHECK(cpu.r == Approx(expected).epsilon(0.005));
#if LUCENT_WITH_METAL
    const auto gpu = render_metal(*scene, cfg);
    REQUIRE(gpu);
    CAPTURE(avg_rgb(*gpu).r);
    CHECK(avg_rgb(*gpu).r == Approx(expected).epsilon(0.005));
#endif
}

TEST_CASE("M06 leaf bounds keep Snell roots on edges, near the sheet and at grazing", "[transport][m06][prune]") {
    using namespace lucent::m06;
    const V up{0, 0, 1};
    Patch t{{2, 0, 1}, {.01, 0, 0}, {0, .01, 0}, up, {}, {}};
    CHECK_FALSE(root_possible(t, up, .75));
    for (double eta : {.75, 1., 1.33}) {
        for (double r : {.0001, .1, 1., 1000.}) {
            for (double u : {0., .3, .5, 1.}) {
                for (double v : {0., (1 - u) / 2, 1 - u}) {
                    V w = eta == 1 ? V{.9998, 0, .02} : V{.6, 0, .8};
                    w = w * (1 / norm(w));
                    t.p = w * r - t.e * u - t.f * v;
                    V D = eta == 1 ? V{0, 0, -1} : up;
                    t.nu = {.03, -.02, .1};
                    t.nv = {-.03, .04, .2};
                    t.n = D * eta - w - t.nu * u - t.nv * v;
                    CAPTURE(eta, r, u, v);
                    REQUIRE(root_possible(t, D, eta));
                }
            }
        }
    }
}

TEST_CASE("M06 cone traversal retains planted roots on a 128-square wavy sheet", "[transport][m06][prune]") {
    auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/test_above_water_sds.json");
    REQUIRE(scene);
    scene->vertices.clear();
    scene->triangles.clear();
    auto& mesh = scene->meshes.front();
    mesh.local_bounds = {};
    for (uint32_t row = 0; row <= 128; ++row)
        for (uint32_t col = 0; col <= 128; ++col) {
            const float x = -3.2f + 0.05f * row, z = -3.2f + 0.05f * col;
            // Eight-wave pool proxy (the scene generator exports triangulated PLY via Blender).
            constexpr float waves[][3] = {{.034f, .98f, .15f},  {.028f, .87f, 1.71f}, {.018f, .65f, .91f},
                                          {.016f, .63f, 2.33f}, {.009f, .49f, 2.82f}, {.005f, .42f, 1.14f},
                                          {.012f, .69f, 3.78f}, {.022f, 1.1f, 4.65f}};
            Vec3f p{x, 2.4f, z}, n{0, 1, 0};
            for (auto [h, period, angle] : waves) {
                const float k = kTwoPi / period, dx = k * std::cos(angle), dz = -k * std::sin(angle);
                const float phase = dx * x + dz * z + 3 * angle;
                p.y += h * std::sin(phase);
                n.x -= dx * h * std::cos(phase);
                n.z -= dz * h * std::cos(phase);
            }
            n = normalize(n);
            scene->vertices.push_back({to_gpu4(p), to_gpu4(n)});
            mesh.local_bounds.extend(p);
            if (row < 128 && col < 128) {
                const uint32_t i = row * 129 + col;
                scene->triangles.push_back({i, i + 1, i + 130, 0});
                scene->triangles.push_back({i, i + 130, i + 129, 0});
            }
        }
    mesh.tri_count = uint32_t(scene->triangles.size());
    mesh.vertex_count = uint32_t(scene->vertices.size());
    detail::compile_scene(*scene);
    const Vec3f D = normalize({0.34f, 1, -0.28f});
    size_t visited = 0, probes = 0;
    for (uint32_t i = 0; i < mesh.tri_count; i += 401) {
        const auto& tri = scene->triangles[i];
        Vec3f y{}, n{};
        for (auto j : {tri.i0, tri.i1, tri.i2}) {
            y += from_gpu_vec3(scene->vertices[j].pos_u) / 3;
            n += from_gpu_vec3(scene->vertices[j].normal_v);
        }
        n = normalize(n);
        const Vec3f tangent = (D - dot(D, n) * n) / 1.333f;
        const Vec3f w = tangent + n * std::sqrt(1 - length_squared(tangent));
        const Vec3f x = y - w * (y.y / w.y);
        bool retained = false;
        mnee::visit_m06(*scene, x, D, 0, 0, [&](const auto& node, const auto&, const auto&, float) {
            ++visited;
            retained |= node.prim_idx == i;
        });
        REQUIRE(retained);
        ++probes;
    }
    CAPTURE(visited, probes, mesh.tri_count);
    CHECK(visited * 100 < probes * mesh.tri_count);
}

TEST_CASE("W04 deferred spectral wavelength preserves Cauchy dispersion in diffuse-receiver MNEE caustics",
          "[transport][metal][caustic][dispersion][parity]") {
    // Primary rays hit the diffuse floor first with deferred negative lambda_nm. MNEE must evaluate
    // Cauchy IOR at |lambda_nm| and collapse wavelength_to_rgb so the floor shows rainbow fringes.
    auto input = parse_json(R"({
        "render":{"width":28,"height":28},
        "camera":{"eye":[0,0.65,1.25],"target":[0,-0.48,0],"fov":28},
        "lights":[{"type":"directional","direction":[0.35,0.92,0.15],"radiance":[5.0,5.0,5.0]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.85,0.85,0.85]},
            "flint":{"type":"dielectric","ior":1.75,"abbe_vd":18.0}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[3,3,1]}},
            {"type":"sphere","material":"flint","center":[0.12,0.12,0.05],"radius":0.26}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->has_spectral_features);
    const AccelScene accel(*scene);

    auto max_rb_sep = [](const AovBuffers& img) {
        float best = 0.0f;
        for (const auto& c : img.beauty.pixels())
            best = std::max(best, std::abs(c.r - c.b));
        return best;
    };

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 64;
    cfg.max_depth = 6;
    cfg.seed = 612;
    const auto cpu_img = render_cpu(accel, cfg);
    const auto cpu_avg = avg_rgb(cpu_img);
    const float cpu_sep = max_rb_sep(cpu_img);
    CAPTURE(cpu_avg.r, cpu_avg.g, cpu_avg.b, cpu_sep);
    CHECK(cpu_sep > 0.10f);
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, cfg);
    REQUIRE(gpu_res);
    const auto gpu_avg = avg_rgb(*gpu_res);
    const float gpu_sep = max_rb_sep(*gpu_res);
    CAPTURE(gpu_avg.r, gpu_avg.g, gpu_avg.b, gpu_sep);
    CHECK(gpu_sep > 0.10f);
    for (int c = 0; c < 3; ++c)
        CHECK(gpu_avg[c] == Approx(cpu_avg[c]).epsilon(0.08));
#endif
}

TEST_CASE("MNEE kMaxChain=6 recovers 6-interface nested dielectric transmission on CPU and Metal",
          "[transport][metal][caustic][chain6][parity]") {
    // Three stacked refractive glass spheres (6 interfaces along the ray) above a diffuse floor:
    // kMaxChain=4 would drop the entire caustic to black, while kMaxChain=6 transmits full energy.
    auto input = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.25],"target":[0,-0.48,0],"fov":24},
        "lights":[{"type":"directional","direction":[0.0,1.0,0.0],"radiance":[4.0,4.0,4.0]}],
        "materials":{
            "floor":{"type":"diffuse","albedo":[0.85,0.85,0.85]},
            "glass":{"type":"dielectric","ior":1.35}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.5,0],"rotate_deg":[-90,0,0],"scale":[3,3,1]}},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.32},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.24},
            {"type":"sphere","material":"glass","center":[0,0.05,0],"radius":0.16}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 64;
    cfg.max_depth = 10;
    cfg.seed = 715;
    const auto cpu = avg_rgb(render_cpu(accel, cfg));
    CAPTURE(cpu.r, cpu.g, cpu.b);
    // Must transmit well beyond the dark shadow floor (6-interface refraction).
    REQUIRE(cpu.luminance() > 0.35f);
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, cfg);
    REQUIRE(gpu_res);
    const auto gpu = avg_rgb(*gpu_res);
    CAPTURE(gpu.r, gpu.g, gpu.b);
    REQUIRE(gpu.luminance() > 0.35f);
    for (int c = 0; c < 3; ++c)
        CHECK(gpu[c] == Approx(cpu[c]).epsilon(0.10));
#endif
}

TEST_CASE("Local multi-light + split-sky proposal matches BDPT reference and CPU/Metal parity without bias",
          "[transport][metal][local_lights][parity]") {
    auto input = parse_json(R"({
        "render":{"width":20,"height":20},
        "camera":{"eye":[0,0.45,1.2],"target":[0,-0.35,0],"fov":34},
        "environment":{"type":"physical_sky","sun_dir":[0.35,0.65,0.45],"sun_radiance":[12000,10500,9000],"sun_angle_deg":1.26,"turbidity":2.5,"scale":0.002},
        "lights":[
            {"type":"directional","direction":[0.35,0.65,0.45],"radiance":[1.5,1.3,1.1]},
            {"type":"point","position":[-0.25,0.12,0.15],"power":[1.8,1.2,0.6]}
        ],
        "materials":{
            "floor":{"type":"principled","albedo":[0.7,0.65,0.6],"roughness":0.22,"specular":0.5},
            "lamp1":{"type":"emissive","emission":[9,7,5]},
            "lamp2":{"type":"emissive","emission":[4,6,10]},
            "ellip":{"type":"emissive","emission":[8,5,3]}
        },
        "objects":[
            {"type":"rectangle","material":"floor","transform":{"translate":[0,-0.45,0],"rotate_deg":[-90,0,0],"scale":[2.5,2.5,1]}},
            {"type":"rectangle","material":"lamp1","transform":{"translate":[-0.55,0.35,0.0],"rotate_deg":[55,35,0],"scale":[0.28,0.22,1]}},
            {"type":"rectangle","material":"lamp2","transform":{"translate":[0.60,0.45,-0.1],"rotate_deg":[60,-30,0],"scale":[0.30,0.25,1]}},
            {"type":"sphere","material":"ellip","transform":{"translate":[0.12,0.08,0.22],"scale":[0.04,0.07,0.04]}}
        ]
    })");
    REQUIRE(input);
    const auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    REQUIRE(scene->local_light_cats == 8u);
    const AccelScene accel(*scene);

    RenderConfig bdpt_cfg;
    bdpt_cfg.integrator = IntegratorKind::BDPT;
    bdpt_cfg.spp = 96;
    bdpt_cfg.max_depth = 6;
    bdpt_cfg.seed = 911;
    const auto bdpt = avg_rgb(render_cpu(accel, bdpt_cfg));
    REQUIRE(bdpt.luminance() > 0.2f);

    RenderConfig pt_cfg;
    pt_cfg.integrator = IntegratorKind::Adaptive;
    pt_cfg.spp = 96;
    pt_cfg.max_depth = 6;
    pt_cfg.seed = 912;
    const auto cpu_pt = avg_rgb(render_cpu(accel, pt_cfg));
    CAPTURE(bdpt.r, bdpt.g, bdpt.b, cpu_pt.r, cpu_pt.g, cpu_pt.b);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu_pt[c] == Approx(bdpt[c]).epsilon(0.05));
#if LUCENT_WITH_METAL
    auto gpu_res = render_metal(*scene, pt_cfg);
    REQUIRE(gpu_res);
    const auto gpu_pt = avg_rgb(*gpu_res);
    CAPTURE(gpu_pt.r, gpu_pt.g, gpu_pt.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(gpu_pt[c] == Approx(bdpt[c]).epsilon(0.05));
        CHECK(gpu_pt[c] == Approx(cpu_pt[c]).epsilon(0.05));
    }
#endif
}

namespace {
std::pair<CompiledScene, RenderConfig> aligned_sun_cloche() {
    auto input = parse_json(R"({
        "render":{"width":16,"height":16},
        "camera":{"eye":[0,0.0,1.2],"target":[0,0.06,-1.0],"fov":10},
        "environment":{"type":"physical_sky","sun_direction":[0,0.05,-1],"sun_radiance":[2000,2000,2000],"sun_angular_radius_deg":2.5,"turbidity":2.0,"scale":1.0},
        "materials":{
            "mist":{"type":"wave_optics","ior":1.52,"albedo":[1,1,1],"transmission":0.96,"haze":0.08,"film_ior":1.38,"film_thickness_nm":100,"roughness":0.03}
        },
        "objects":[
            {"type":"rectangle","material":"mist","transform":{"translate":[0,0,0],"scale":[1.5,1.5,1]}}
        ]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    CHECK_FALSE(scene->has_thin_glass);
    REQUIRE(scene->env_light_idx < scene->lights.size());
    const auto& sky = scene->lights[scene->env_light_idx];
    REQUIRE(sky.type == LIGHT_PHYSICAL_SKY);
    CHECK(length(from_gpu_vec3(sky.dir_power) - normalize(Vec3f{0, 0.05f, -1})) < 1e-6f);
    CHECK(sky.dir_power.w == Approx(deg_to_rad(2.5f)));
    REQUIRE(scene->instances.size() == 1);
    REQUIRE(scene->instances.front().material_idx < scene->materials.size());
    const auto& mist = scene->materials[scene->instances.front().material_idx];
    REQUIRE(mist.type == MAT_WAVE_OPTICS);
    REQUIRE(lu_wave_coated(mist.eta));
    CHECK(mist.eta.x == Approx(1.52f));
    CHECK(mist.eta.y == Approx(1.38f));
    CHECK(mist.eta.z == Approx(100.f));
    CHECK(mist.albedo_const.w == Approx(0.96f));
    CHECK(mist.k_extra.z == Approx(0.08f));
    CHECK(mist.k_extra.w == Approx(0.03f));

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.spp = 64;
    cfg.max_depth = 6;
    cfg.seed = 404;
    return {std::move(*scene), cfg};
}
} // namespace

TEST_CASE("Continuous wave_optics cloche does not double-count aligned physical_sky sun disk",
          "[transport][wave_optics][parity]") {
    const auto [scene, cfg] = aligned_sun_cloche();
    const AccelScene accel(scene);
    const auto cpu = avg_rgb(render_cpu(accel, cfg));
    CAPTURE(cpu.r, cpu.g, cpu.b);
    RenderConfig bdpt_cfg = cfg;
    bdpt_cfg.integrator = IntegratorKind::BDPT;
    bdpt_cfg.seed = 405;
    const auto bdpt = avg_rgb(render_cpu(accel, bdpt_cfg));
    CAPTURE(bdpt.r, bdpt.g, bdpt.b);
    REQUIRE(bdpt.luminance() > 0.02f);
    for (int c = 0; c < 3; ++c)
        CHECK(cpu[c] == Approx(bdpt[c]).epsilon(0.08));
}

#if LUCENT_WITH_METAL
TEST_CASE("Metal wave_optics cloche matches CPU under an aligned physical_sky sun disk",
          "[transport][metal][wave_optics][parity]") {
    const auto [scene, cfg] = aligned_sun_cloche();
    const auto cpu = avg_rgb(render_cpu(AccelScene(scene), cfg));
    auto gpu_res = render_metal(scene, cfg);
    REQUIRE(gpu_res);
    const auto gpu = avg_rgb(*gpu_res);
    CAPTURE(gpu.r, gpu.g, gpu.b);
    for (int c = 0; c < 3; ++c)
        CHECK(gpu[c] == Approx(cpu[c]).epsilon(0.08));
}
#endif

TEST_CASE("CPU splits radiance and follows glass for denoising guides", "[transport][aov]") {
    lucent::test::check_denoising_aovs(render_witness);
}

#if LUCENT_WITH_CUDA
TEST_CASE("CUDA wavefront splits radiance and follows glass for denoising guides", "[cuda][wavefront][aov]") {
    if (!is_cuda_available()) SKIP("CUDA unavailable");
    auto render_cuda_witness = [](const CompiledScene& scene, const RenderConfig& cfg, AdaptiveStats* stats) {
        auto result = render_cuda(scene, cfg, stats);
        if (!result) FAIL(result.error());
        return std::move(*result);
    };
    lucent::test::check_denoising_aovs(render_cuda_witness);
}
#endif
