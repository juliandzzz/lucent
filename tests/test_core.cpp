#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/core/color.hpp>
#include <lucent/core/distribution.hpp>
#include <lucent/core/image.hpp>
#include <lucent/core/json.hpp>
#include <lucent/core/math.hpp>
#include <lucent/core/sampler.hpp>
#include <lucent/core/thread_pool.hpp>
#include <lucent/core/warp.hpp>
#include <lucent/render/integrator.hpp>
#include <lucent/scene/gpu_types.h>
#include <lucent/scene/scene.hpp>

#include <atomic>
#include <filesystem>

using Catch::Approx;
using namespace lucent;

TEST_CASE("Transform look_at inverse is exact", "[core][math]") {
    Transform t = Transform::look_at({3.0f, 4.0f, -5.0f}, {0.5f, 1.0f, 2.0f}, {0.0f, 1.0f, 0.0f});
    Vec3f p{1.25f, -2.5f, 3.75f};
    Vec3f roundtrip = t.inverse_point(t.apply_point(p));
    REQUIRE(roundtrip.x == Approx(p.x).margin(1e-4f));
    REQUIRE(roundtrip.y == Approx(p.y).margin(1e-4f));
    REQUIRE(roundtrip.z == Approx(p.z).margin(1e-4f));
}

TEST_CASE("AnimatedTransform slerp and motion bounds", "[core][math]") {
    AnimatedTransform anim;
    anim.t0 = {0, 0, 0};
    anim.t1 = {2, 0, 0};
    anim.r0 = Quat{};
    anim.r1 = Quat::from_axis_angle({0, 1, 0}, kHalfPi);
    anim.s0 = {1, 1, 1};
    anim.s1 = {1, 1, 1};
    anim.is_animated = true;
    Transform mid = anim.interpolate(0.5f);
    Vec3f p = mid.apply_point({0, 0, 0});
    REQUIRE(p.x == Approx(1.0f).margin(1e-4f));
    Bounds3f mb = anim.motion_bounds(Bounds3f{{-1, -1, -1}, {1, 1, 1}});
    REQUIRE(mb.max.x >= 2.9f);
}

TEST_CASE("Owning Distribution1D & Distribution2D have no UAF or u=1 OOB", "[core][distribution]") {
    Distribution2D d2;
    {
        std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 6.0f};
        d2 = Distribution2D(weights, 3, 2);
    } // weights destroyed; d2 must still own everything
    Distribution2D moved = std::move(d2);
    float pdf = 0.0f;
    Vec2f s1 = moved.sample_continuous({1.0f, 1.0f}, &pdf);
    REQUIRE(std::isfinite(pdf));
    REQUIRE(pdf > 0.0f);
    REQUIRE(s1.x >= 0.0f);
    REQUIRE(s1.y >= 0.0f);

    // Empirical alias table check
    std::vector<float> w = {1.0f, 3.0f, 6.0f};
    Distribution1D d1(w);
    PCG32 rng(42);
    std::array<int, 3> counts{0, 0, 0};
    for (int i = 0; i < 30000; ++i)
        counts[d1.sample_alias(rng.next_float())]++;
    REQUIRE(counts[0] / 30000.0f == Approx(0.1f).margin(0.015f));
    REQUIRE(counts[1] / 30000.0f == Approx(0.3f).margin(0.015f));
    REQUIRE(counts[2] / 30000.0f == Approx(0.6f).margin(0.015f));
}

TEST_CASE("atomic_add_float and parallel_for are race-free", "[core][parallel]") {
    std::atomic<float> sum{0.0f};
    parallel_for(2000, [&](uint32_t, uint32_t) { atomic_add_float(sum, 0.5f); });
    REQUIRE(sum.load() == Approx(1000.0f).margin(1e-2f));
}

TEST_CASE("JSONC parser handles comments, trailing commas, and errors", "[core][json]") {
    auto res = parse_json(R"({ // comment
 "a": [1, 2, 3,], /* block */ "b": true, "s": "hi" })");
    REQUIRE(res.has_value());
    REQUIRE(res->find("a")->as_vec3().z == Approx(3.0f));
    REQUIRE(res->find("b")->as_bool() == true);
    REQUIRE(res->find("s")->as_string() == "hi");
    REQUIRE_FALSE(parse_json("{bad}").has_value());
}

TEST_CASE("Image EXR and PNG round-trip", "[core][image]") {
    Image img(8, 4);
    img.at(3, 2) = Color3f{0.25f, 0.5f, 1.75f};
    auto tmp_exr = std::filesystem::temp_directory_path() / "lucent_test_core.exr";
    REQUIRE(img.save_exr(tmp_exr).has_value());
    auto loaded = Image::load(tmp_exr, true);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->at(3, 2).r == Approx(0.25f).margin(1e-4f));
    REQUIRE(loaded->at(3, 2).b == Approx(1.75f).margin(1e-4f));
    std::filesystem::remove(tmp_exr);
}

TEST_CASE("GPU POD structs satisfy 16-byte alignment", "[core][gpu]") {
    STATIC_REQUIRE(alignof(GpuVertex) == 16);
    STATIC_REQUIRE(alignof(GpuInstance) == 16);
    STATIC_REQUIRE(alignof(GpuMaterial) == 16);
    STATIC_REQUIRE(alignof(GpuLight) == 16);
    STATIC_REQUIRE(alignof(GpuMedium) == 16);
    STATIC_REQUIRE(alignof(GpuCamera) == 16);
    STATIC_REQUIRE(alignof(GpuRenderParams) == 16);
}

TEST_CASE("Render settings validate per-pixel sampling bounds", "[core][adaptive]") {
    const auto defaults = load_scene_from_json(JsonValue::Object{}, {});
    REQUIRE(defaults);
    CHECK(defaults->default_adaptive_threshold == 0);
    CHECK(defaults->default_adaptive_min_spp == 32);
    CHECK(defaults->default_adaptive_check_interval == 16);

    const auto json = parse_json(R"({"render":{
        "adaptive_threshold":0.025,"adaptive_min_spp":4,"adaptive_check_interval":1
    }})");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    CHECK(scene->default_adaptive_threshold == Approx(0.025f));
    CHECK(scene->default_adaptive_min_spp == 4);
    CHECK(scene->default_adaptive_check_interval == 1);

    for (const auto& invalid :
         {JsonValue::Object{{"adaptive_threshold", -0.01}}, JsonValue::Object{{"adaptive_min_spp", 3}},
          JsonValue::Object{{"adaptive_min_spp", 4.5}}, JsonValue::Object{{"adaptive_check_interval", 0}}}) {
        CAPTURE(invalid.begin()->first);
        CHECK_FALSE(load_scene_from_json(JsonValue::Object{{"render", invalid}}, {}));
    }
}

TEST_CASE("Flat radiance receives the refinement floor after the aligned base, with or without a medium",
          "[core][adaptive]") {
    const auto json = parse_json(R"({
        "camera":{"width":65,"height":3},
        "media":{"clear":{"type":"homogeneous"}},
        "environment":{"type":"constant","color":[0.25,0.5,1]}
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    for (bool active : {false, true}) {
        CAPTURE(active);
        scene->global_medium_idx = active ? 0u : LU_INVALID_INDEX;
        const AccelScene accel(*scene);
        RenderConfig config;
        config.num_threads = 2;
        config.spp = 64;
        config.adaptive_min_spp = 10;
        config.adaptive_check_interval = 8;
        config.adaptive_threshold = 0;
        AdaptiveStats stats;
        const auto uniform = render_cpu(accel, config, &stats);
        const auto pixels = uniform.beauty.pixel_count();
        CHECK(stats.total_samples == pixels * config.spp);
        CHECK(stats.avg_spp == config.spp);

        config.adaptive_threshold = 0.01f;
        const auto adaptive = render_cpu(accel, config, &stats);
        CHECK(stats.total_samples == pixels * (16 + config.adaptive_floor_spp));
        CHECK(stats.avg_spp == 16 + config.adaptive_floor_spp);
        CHECK(stats.avg_spp < config.spp * 0.5);
        const auto mean = [](const Image& image) {
            double sum = 0;
            for (const auto& pixel : image.pixels())
                sum += pixel.luminance();
            return sum / image.pixel_count();
        };
        REQUIRE(mean(uniform.beauty) > 0);
        CHECK(mean(adaptive.beauty) == Approx(mean(uniform.beauty)).margin(1e-6));
    }
}

TEST_CASE("A silhouette needs more samples than flat black and background pixels", "[core][adaptive]") {
    // At depth one, the rectangle is black, the environment white, and the middle pixel straddles the edge.
    const auto json = parse_json(R"({
        "camera":{"width":3,"height":1,"eye":[0,0,1],"fov":90},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"matte":{"type":"diffuse","albedo":[0.5,0.5,0.5]}},
        "objects":[{"type":"rectangle","material":"matte","transform":{"translate":[-2,0,0],"scale":[2,2,1]}}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);
    RenderConfig config;
    config.spp = 127;
    config.max_depth = 1;
    config.adaptive_min_spp = 16;
    config.adaptive_check_interval = 16;
    const auto reference = render_cpu(accel, config);
    REQUIRE(reference.beauty.at(1, 0).r == Approx(0.5f).margin(0.1));

    AdaptiveStats stats;
    config.adaptive_threshold = 0.01f;
    const auto adaptive = render_cpu(accel, config, &stats);
    CHECK(stats.total_samples == config.spp + 2 * (config.adaptive_min_spp + config.adaptive_floor_spp));
    CHECK(stats.avg_spp == Approx(double(stats.total_samples) / 3));
    for (uint32_t x = 0; x < 3; ++x) {
        // Only the two flat pixels reproduce uniform sampling exactly after a fresh scramble.
        if (x == 1)
            CHECK(adaptive.beauty.at(x, 0).r == Approx(0.5f).margin(0.1));
        else
            CHECK(adaptive.beauty.at(x, 0).r == reference.beauty.at(x, 0).r);
        CHECK(adaptive.albedo.at(x, 0).r == reference.albedo.at(x, 0).r);
        CHECK(adaptive.normal.at(x, 0).b == reference.normal.at(x, 0).b);
    }

    config.adaptive_threshold = 0.3f;
    const auto relaxed = render_cpu(accel, config, &stats);
    CHECK(stats.total_samples > 3 * (config.adaptive_min_spp + config.adaptive_floor_spp));
    CHECK(stats.total_samples < config.spp + 2 * (config.adaptive_min_spp + config.adaptive_floor_spp));
    CHECK(relaxed.beauty.at(1, 0).r == Approx(0.5f).margin(0.1));
}
