#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/render/integrator.hpp>

namespace {
using namespace lucent;
using Catch::Approx;

CompiledScene scene_from(std::string_view text) {
    auto json = parse_json(text);
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    return std::move(*scene);
}

TEST_CASE("Physical sky has blue daylight, a solar peak and warm twilight", "[cloud]") {
    auto scene = scene_from(R"({"environment":{"type":"physical_sky","sun_direction":[0.6,0.8,0],
        "sun_radiance":[25000,23000,21000],"sun_angular_radius_deg":0.27,"turbidity":2.5}})");
    auto& sky = scene.lights.at(scene.env_light_idx);
    REQUIRE(sky.type == LIGHT_PHYSICAL_SKY);
    Vec3f sun = from_gpu_vec3(sky.dir_power);
    auto zenith = eval_physical_sky(sky, {0, 1, 0});
    auto aureole = eval_envmap(scene, normalize(sun + Vec3f{0, 0, .02f}));
    auto disk = eval_envmap(scene, sun);
    CHECK(zenith.b > zenith.g);
    CHECK(zenith.g > zenith.r);
    CHECK(aureole.luminance() > zenith.luminance());
    CHECK(disk.luminance() > 100 * aureole.luminance());
    sky.dir_power = to_gpu4(normalize({1, .055f, 0}), sky.dir_power.w);
    auto horizon = eval_physical_sky(sky, {1, 0, 0});
    CHECK(horizon.r > horizon.g);
    CHECK(horizon.g > horizon.b);
    for (int i = -90; i <= 90; ++i) {
        float a = deg_to_rad(float(i));
        auto c = eval_envmap(scene, {std::cos(a), std::sin(a), 0});
        REQUIRE(c.is_finite());
        REQUIRE(std::min({c.r, c.g, c.b}) >= 0);
    }
}

TEST_CASE("Sky direct and emission sampling share the solar, sky and ground mixture", "[cloud]") {
    auto scene = scene_from(R"({"environment":{"type":"physical_sky","sun_direction":[1,1,0]}})");
    for (float x : {.2f, .65f, .95f}) {
        Vec2f u{x, .75f};
        auto direct = sample_light_direct(scene, {}, .5f, u);
        auto emission = sample_light_emission(scene, .5f, {.4f, .3f}, u);
        auto wi = direct.wi;
        CHECK(length(wi) == Approx(1));
        CHECK_FALSE(direct.is_delta);
        CHECK(emission.is_infinite);
        CHECK(emission.ray.dir == -wi);
        CHECK(direct.pdf == Approx(eval_light_direct_pdf(scene, direct.light_idx, {}, {}, {}, wi)));
        CHECK(emission.pdf_dir == Approx(eval_envmap_pdf(scene, wi)));
        CHECK(direct.pdf > 0);
        CHECK(direct.weight.luminance() * direct.pdf == Approx(emission.radiance.luminance()));
        if (x < .4f)
            CHECK(direct.pdf > 100);
        else if (x < .9f)
            CHECK(wi.y > 0);
        else
            CHECK(wi.y < 0);
    }
}

TEST_CASE("Cloud envelopes bound continuous density across all genera and shears", "[cloud]") {
    CompiledScene scene;
    constexpr uint32_t nx = 13, ny = 17, nz = 9;
    for (uint32_t genus = 0; genus < 4; ++genus) {
        CAPTURE(genus);
        auto& m = scene.media.emplace_back();
        m.type = MEDIUM_PROCEDURAL_CLOUDSCAPE;
        m.bounds_min = {-2, -1, 2, 1};
        m.bounds_max = {2, 1, 5, 0};
        m.cloud_params = {12, .65f, float(genus), genus % 2 ? -.65f : .45f};
        m.sigma_a = {.25f, .125f, .5f, 2};
        m.sigma_s = {.75f, .5f, .5f, 2};
        build_medium_macro_grid(scene, genus, nx, ny, nz);
        CHECK(m.macro_offset == genus * nx * ny * nz);
        REQUIRE(scene.volume_macro_majorants[m.macro_offset] == 0);
        CHECK(eval_procedural_cloudscape_density(m, {0, 0, 1}) == 0);
        CHECK(eval_procedural_cloudscape_density(m, {2, 0, 3}) == 0);
        CHECK(eval_procedural_cloudscape_density(m, {0, 1.1f, 3}) == 0);
        PCG32 rng(345);
        float peak = 0;
        uint32_t partial = 0;
        for (int i = 0; i < 8192; ++i) {
            Vec3f q{rng.next_float(), rng.next_float(), rng.next_float()};
            auto p = from_gpu_vec3(m.bounds_min) + q * Vec3f{4, 2, 3};
            uint32_t cell = (uint32_t(q.z * nz) * ny + uint32_t(q.y * ny)) * nx + uint32_t(q.x * nx);
            float bound = scene.volume_macro_majorants[m.macro_offset + cell];
            if (bound > 0 && bound < m.sigma_s.w) ++partial;
            float density = eval_procedural_cloudscape_density(m, p);
            REQUIRE(density >= 0);
            REQUIRE(density <= 1);
            auto point = eval_medium_point(scene, genus, p);
            REQUIRE(point.density == Approx(2 * density));
            REQUIRE((point.sigma_a + point.sigma_s).max_component() <= bound + 1e-6f);
            peak = std::max(peak, density);
        }
        CHECK(peak > .1f);
        CHECK(partial > 0);
    }
}

TEST_CASE("DDA ratio and delta tracking match global tracking and integrated optical depth", "[cloud]") {
    auto scene = scene_from(R"({
        "media":{"cloud":{"type":"procedural_cloudscape","cloud_genus":0,"coverage":0.7,
            "sigma_a":[0.5,1,2],"macro_resolution":[11,14,16]}},
        "global_medium":"cloud", "environment":{"type":"constant","color":[1,1,1]},
        "camera":{"width":1,"height":1,"eye":[0,0,2],"target":[0,0,0],"fov":0.001}})");
    const auto id = scene.global_medium_idx;
    REQUIRE(scene.media.at(id).macro_nx == 11);
    auto global = scene;
    global.media[id].macro_nx = 0;
    AccelScene local(scene), reference(global);
    Sampler rng;
    rng.seed_raw(9154);
    Ray empty{{0, -.96f, -2}, {0, 0, 1}, 0, 4};
    auto untouched = rng;
    CHECK(local.transmittance(empty, id, rng).r == 1);
    CHECK(rng.next_1d() == untouched.next_1d());

    constexpr int n = 16384;
    for (Vec3f origin : {Vec3f{0, 0, 2}, Vec3f{-2, 2, 2}}) {
        CAPTURE(origin.x);
        Ray ray{origin, -origin, 0, 2};
        Color3f optical_depth, local_sum, global_sum;
        for (int i = 0; i < n; ++i) {
            optical_depth += eval_medium_point(scene, id, ray.at(2 * (i + .5f) / n)).sigma_a;
            local_sum += local.transmittance(ray, id, rng);
            global_sum += reference.transmittance(ray, id, rng);
        }
        Color3f expected = exp_color(optical_depth * (-2 * length(ray.dir) / n));
        CHECK(expected.b < .95f);
        for (int i = 0; i < 3; ++i) {
            CHECK(local_sum[i] / n == Approx(global_sum[i] / n).margin(.02));
            CHECK(local_sum[i] / n == Approx(expected[i]).margin(.015));
        }
        if (origin.x == 0) {
            RenderConfig config;
            config.spp = n;
            config.sampler = SamplerKind::Independent;
            config.max_depth = 1;
            auto film = render_cpu(local, config);
            for (int i = 0; i < 3; ++i)
                CHECK(film.beauty.at(0, 0)[i] == Approx(expected[i]).margin(.025));
        }
    }
}

} // namespace
