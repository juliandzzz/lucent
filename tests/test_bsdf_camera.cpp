#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/core/warp.hpp>
#include <lucent/render/bsdf.hpp>
#include <lucent/render/camera.hpp>
#include <lucent/render/integrator.hpp>

#include <array>

using Catch::Approx;
using namespace lucent;

namespace {

struct Scattering {
    CompiledScene scene;
    SurfaceHit hit;
    Vec3f wo = normalize(Vec3f{0.25f, 0.1f, 1});

    explicit Scattering(GpuMaterialType type) {
        hit.material_idx = 0;
        hit.hair_v = -0.28f;
        hit.hair_tangent = normalize(Vec3f{1, 0.6f, 0});
        auto& m = scene.materials.emplace_back();
        m.type = type;
        m.albedo_tex_idx = m.roughness_tex_idx = m.metallic_tex_idx = LU_INVALID_INDEX;
        m.albedo_const = {1, 1, 1, 0.5f};
        m.roughness = 0.32f;
        m.hair_params = {0.25f, 0.3f, deg_to_rad(2), 0.4f};
        if (type != MAT_CONDUCTOR && type != MAT_ROUGH_CONDUCTOR) m.eta = {1.5f, 1.5f, 1.5f, 1.38f};
        if (type == MAT_PHASE_HG) m.eta.x = 0.65f;
        if (type == MAT_PRINCIPLED) m.metallic = 0.4f;
        m.k_extra.w = 420;
    }
};

CompiledScene camera_scene(GpuCameraType type) {
    CompiledScene scene;
    auto& c = scene.camera;
    c.type = type;
    c.width = 640;
    c.height = 480;
    c.camera_to_world = c.world_to_camera = to_gpu_mat4(Mat4f::identity());
    c.shutter_open = 0.2f;
    c.shutter_close = 0.8f;
    c.fov_y_rad = deg_to_rad(60);
    c.bokeh_tex_idx = LU_INVALID_INDEX;
    c.aperture_radius = 0.1f;
    c.focus_distance = 4;
    c.sensor_width = 36;
    return scene;
}

void check_pdf(const CompiledScene& scene, const CameraRaySample& primary) {
    float pos, dir;
    eval_camera_pdf(scene, primary.ray, pos, dir);
    CHECK(pos == Approx(primary.pdf_pos).epsilon(2e-5));
    CHECK(dir == Approx(primary.pdf_dir).epsilon(2e-5));
}

} // namespace

TEST_CASE("White furnace bounds total scattered energy including null samples", "[bsdf]") {
    for (auto type : {MAT_DIFFUSE, MAT_CONDUCTOR, MAT_DIELECTRIC, MAT_ROUGH_CONDUCTOR, MAT_ROUGH_DIELECTRIC,
                      MAT_PRINCIPLED, MAT_IRIDESCENT, MAT_HAIR}) {
        CAPTURE(type);
        Scattering s(type);
        s.scene.materials[0].roughness = 0.2f;
        PCG32 rng(246);
        constexpr int count = 16384;
        std::array<double, 3> energy{};
        for (int i = 0; i < count; ++i) {
            const Vec2f u{rng.next_float(), rng.next_float()};
            const auto bs = sample_bsdf(s.scene, s.hit, s.wo, u, rng.next_float(), TransportMode::Importance);
            for (int j = 0; j < 3; ++j)
                energy[j] += bs.weight[j] / count;
        }
        for (double e : energy) {
            CHECK(e <= 1.005);
            CHECK(e > (type == MAT_PRINCIPLED ? 0.94 : 0.98));
        }
    }
}

TEST_CASE("Continuous BSDF PDFs integrate to sample mass and predict first moments", "[bsdf]") {
    for (auto type : {MAT_DIFFUSE, MAT_ROUGH_CONDUCTOR, MAT_ROUGH_DIELECTRIC, MAT_PRINCIPLED, MAT_IRIDESCENT, MAT_HAIR,
                      MAT_PHASE_HG}) {
        CAPTURE(type);
        Scattering s(type);
        auto& m = s.scene.materials[0];
        m.albedo_const = {0.45f, 0.78f, 0.2f, 0.5f};
        PCG32 rng(779);
        constexpr int count = 65536;
        double mass = 0, expected_z = 0, sampled_z = 0;
        int accepted = 0;
        float worst_error = 0;
        for (int i = 0; i < count; ++i) {
            // Randomized equal-area Fibonacci strata resolve the narrow transmitted GGX peak.
            const Vec2f uv{(i + rng.next_float()) / count, float(std::fmod(0.618033988749895 * i, 1.0))};
            const Vec3f wi = warp::square_to_uniform_sphere(uv);
            const double pdf = eval_bsdf(s.scene, s.hit, s.wo, wi).pdf;
            mass += pdf * kFourPi / count;
            expected_z += wi.z * pdf * kFourPi / count;
            const Vec2f u{rng.next_float(), rng.next_float()};
            const auto sample = sample_bsdf(s.scene, s.hit, s.wo, u, rng.next_float());
            if (!sample.is_valid()) continue;
            ++accepted;
            sampled_z += sample.wi.z / count;
            const auto e = eval_bsdf(s.scene, s.hit, s.wo, sample.wi);
            if (!sample.weight.is_finite() || !e.is_valid() || sample.is_delta) FAIL("invalid continuous event");
            worst_error = std::max(worst_error, std::abs(e.pdf / sample.pdf - 1));
            for (int j = 0; j < 3; ++j)
                worst_error =
                    std::max(worst_error, std::abs(sample.weight[j] * sample.pdf - e.value[j]) / (1 + e.value[j]));
        }
        // VNDF rays masked by the macro-surface are null events, not a renormalized BSDF.
        CHECK(mass == Approx(1).margin(0.02));
        CHECK(mass == Approx(double(accepted) / count).margin(0.006));
        CHECK(expected_z == Approx(sampled_z).margin(0.009));
        CHECK(worst_error < 2e-5f);
    }
}

TEST_CASE("Delta Fresnel, total internal reflection and adjoint scaling", "[bsdf]") {
    Scattering s(MAT_DIELECTRIC);
    const Vec3f normal{0, 0, 1};
    auto mirror = sample_bsdf(s.scene, s.hit, normal, {}, 0.039f);
    CHECK(mirror.is_delta);
    CHECK(mirror.pdf == 0);
    CHECK(mirror.wi == normal);
    auto glass = sample_bsdf(s.scene, s.hit, normal, {}, 0.041f);
    CHECK(glass.is_transmission);
    CHECK(glass.eta == Approx(1.5));
    CHECK(glass.weight.r == Approx(1 / 2.25));
    auto tir = sample_bsdf(s.scene, s.hit, {0.8f, 0, -0.6f}, {}, 0.999f);
    CHECK_FALSE(tir.is_transmission);
    CHECK(tir.wi.z < 0);
    CHECK(tir.weight.r == Approx(1));
    auto& m = s.scene.materials[0];
    m.type = MAT_ROUGH_DIELECTRIC;
    for (float side : {1.f, -1.f}) {
        auto rough = sample_bsdf(s.scene, s.hit, s.wo * side, {0.23f, 0.76f}, 0.6f);
        REQUIRE(rough.is_transmission);
        const auto adjoint = eval_bsdf(s.scene, s.hit, s.wo * side, rough.wi, TransportMode::Importance);
        CHECK(rough.weight.r * rough.pdf * sqr(rough.eta) == Approx(adjoint.value.r));
        CHECK(rough.eta == Approx(side > 0 ? 1.5 : 1 / 1.5));
    }
    m.type = MAT_CONDUCTOR;
    m.eta = {0.25f, 0.5f, 1, 0};
    m.k_extra = {3, 2, 1, 0};
    auto metal = sample_bsdf(s.scene, s.hit, normal, {}, 0.9f);
    CHECK(metal.weight.r == Approx((sqr(0.75f) + 9) / (sqr(1.25f) + 9)));
    CHECK(metal.weight.b == Approx(0.2));
    m.type = MAT_DIFFUSE;
    CHECK_FALSE(eval_bsdf(s.scene, s.hit, normal, -normal).is_valid());
    CHECK(sample_bsdf(s.scene, s.hit, -normal, Vec2f{0.5f}, 0).wi.z < 0);
}

TEST_CASE("Thin-film interference varies spectrally and reduces to a bare interface at zero thickness", "[bsdf]") {
    auto film = [](float nm) { return eval_thin_film_fresnel(1, 1, 1.38f, nm, Color3f{1.5f}, {}, false); };
    CHECK(film(0).r == Approx(0.04));
    for (auto a : {200.f, 450.f, 700.f}) {
        const auto color = film(a);
        CHECK(color.max_component() > color.average() + 0.001f);
        for (auto b : {200.f, 450.f, 700.f}) {
            if (a == b) continue;
            auto diff = color - film(b);
            CHECK((diff * diff).average() > 1e-6f);
        }
    }
    Scattering s(MAT_IRIDESCENT);
    auto& m = s.scene.materials[0];
    m.roughness = 0;
    CHECK(sample_bsdf(s.scene, s.hit, s.wo, {}, 0.99f).is_transmission);
    m.metallic = 1;
    m.eta = {0.2f, 0.5f, 0.8f, 1.38f};
    m.k_extra = {3, 2.5f, 2, 420};
    auto reflected = sample_bsdf(s.scene, s.hit, s.wo, {}, 0.99f);
    CHECK_FALSE(reflected.is_transmission);
    CHECK(reflected.is_delta);
    CHECK(reflected.weight.max_component() <= 1);
}

TEST_CASE("HG normalizes and positive g preserves incident direction", "[bsdf]") {
    const Vec3f wo = normalize(Vec3f{1, -2, 3});
    constexpr int n = 32768;
    for (float g : {-0.8f, 0.f, 0.65f, 0.9f}) {
        double integral = 0, mean = 0;
        for (int i = 0; i < n; ++i) {
            const float u = (i + 0.5f) / n;
            integral += kFourPi * eval_hg_phase(2 * u - 1, g) / n;
            float pdf;
            auto wi = sample_hg_phase(wo, g, {u, 0.37f}, pdf);
            mean += dot(-wo, wi) / n;
        }
        CHECK(integral == Approx(1).margin(0.0001));
        CHECK(mean == Approx(g).margin(0.0001));
    }
}

TEST_CASE("Perspective raster origin, shutter and reciprocal camera importance", "[camera]") {
    auto scene = camera_scene(CAM_PERSPECTIVE);
    const auto center = generate_camera_ray(scene, {320, 240}, {}, 0.25f);
    REQUIRE(center.valid);
    CHECK(center.ray.dir == Vec3f{0, 0, 1});
    CHECK(center.ray.time == Approx(0.35));
    const auto corner = generate_camera_ray(scene, {0, 0}, {}, 0);
    CHECK(corner.ray.dir.x < 0);
    CHECK(corner.ray.dir.y > 0);
    CHECK_FALSE(sample_camera_wi(scene, {0, 0, -5}, {}).valid);
    const Transform t = Transform::look_at({3, 1, 2}, {0, 0, 1}, {0, 1, 0});
    scene.camera.camera_to_world = to_gpu_mat4(t.matrix);
    scene.camera.world_to_camera = to_gpu_mat4(t.inv_matrix);
    for (auto type : {CAM_PERSPECTIVE, CAM_THINLENS}) {
        scene.camera.type = type;
        const Vec2f pixel{428.125f, 95.75f}, u{0.2f, 0.7f};
        const auto primary = generate_camera_ray(scene, pixel, u, 1);
        check_pdf(scene, primary);
        const auto connection = sample_camera_wi(scene, primary.ray.at(5), u);
        REQUIRE(connection.valid);
        CHECK(length(connection.raster_pos - pixel) < 0.001f);
        CHECK(length(connection.wi + primary.ray.dir) < 1e-5f);
        CHECK(connection.weight.r == Approx(primary.pdf_dir / 25));
        CHECK(connection.pdf == Approx(primary.pdf_pos * 25 / t.inverse_vector(primary.ray.dir).z));
    }
}

TEST_CASE("Thin lens focuses at one plane and samples the custom aperture density", "[camera]") {
    auto scene = camera_scene(CAM_THINLENS);
    auto ray = [&](Vec2f u) { return generate_camera_ray(scene, {411, 198}, u, 0).ray; };
    auto a = ray({0.2f, 0.1f}), b = ray({0.6f, 0.85f});
    CHECK(length(a.origin - b.origin) > 0.05f);
    CHECK(length(a.at(4 / a.dir.z) - b.at(4 / b.dir.z)) < 1e-5f);
    scene.camera.bokeh_tex_idx = 0;
    scene.bokeh_dist.build(std::array{0.f, 0.f, 0.f, 1.f}, 2, 2);
    const auto custom = generate_camera_ray(scene, {220, 180}, {0.3f, 0.8f}, 0);
    CHECK(custom.ray.origin.x == Approx(0.03));
    CHECK(custom.ray.origin.y == Approx(0.08));
    CHECK(custom.pdf_pos == Approx(100));
    check_pdf(scene, custom);
}

TEST_CASE("Convex lens Snell trace, etendue, reciprocal projection and clipping", "[camera]") {
    auto scene = camera_scene(CAM_REALISTIC_LENS);
    scene.lens_elements = {
        {50, 5, 1.5f, 10, 0, 0, 0, 0, {}, {}},
        {-50, 45, 1, 10, 0, 0, 0, 0, {}, {}},
    };
    const auto center = generate_camera_ray(scene, {320, 240}, Vec2f{0.5f}, 0);
    REQUIRE(center.valid);
    CHECK(center.ray.origin.z == Approx(0.05));
    CHECK(center.ray.dir.z == Approx(1));
    CHECK(center.weight.r == Approx(kPi * sqr(10.f / 45)));
    const auto off = generate_camera_ray(scene, {380, 210}, {0.65f, 0.4f}, 0);
    REQUIRE(off.valid);
    CHECK(off.ray.dir.x > 0);
    CHECK(off.weight.r < center.weight.r);
    check_pdf(scene, off);
    const auto back = sample_camera_wi(scene, {0.1f, 0.04f, 2}, {0.6f, 0.35f});
    REQUIRE(back.valid);
    const Ray reverse{back.lens_pos, -back.wi};
    float pos, dir;
    eval_camera_pdf(scene, reverse, pos, dir);
    CHECK(pos > 0);
    CHECK(dir > 0);
    CHECK(back.weight.r * back.pdf == Approx(1e6f / (36 * 27)));
    auto axial = sample_camera_wi(scene, center.ray.at(2), Vec2f{0.5f});
    REQUIRE(axial.valid);
    CHECK(length(axial.raster_pos - Vec2f{320, 240}) < 1e-5f);
    scene.lens_elements.insert(scene.lens_elements.begin() + 1, {0, 2, 1, 0.2f, 0, 0, 0, 1u, {}, {}});
    CHECK_FALSE(generate_camera_ray(scene, {320, 240}, {0.8f, 0.1f}, 0).valid);
}

TEST_CASE("Adaptive integrates global emitting media and tracks bounded grids", "[camera][volume]") {
    auto scene = camera_scene(CAM_PERSPECTIVE);
    scene.camera.width = scene.camera.height = 1;
    scene.camera.fov_y_rad = 0.001f;
    scene.global_medium_idx = 0;
    auto& m = scene.media.emplace_back();
    m.type = MEDIUM_HOMOGENEOUS;
    m.sigma_a = {2, 2, 2, 1};
    m.emission = {1, 2, 4, 0};
    RenderConfig config;
    config.num_threads = 1;
    config.spp = 1;
    auto result = render_cpu(AccelScene(scene), config);
    CHECK(result.beauty.at(0, 0).b == Approx(2));
    m.type = MEDIUM_HETEROGENEOUS_GRID;
    m.sigma_s.w = 4;
    m.bounds_min = {-1, -1, 1, 0};
    m.bounds_max = {1, 1, 2, 0};
    scene.volume_grids.push_back({1, 1, 1, 0, LU_INVALID_INDEX, 1, 0, 0});
    scene.volume_voxels.push_back(1);
    config.sampler = SamplerKind::Independent;
    config.spp = 16384;
    result = render_cpu(AccelScene(scene), config);
    CHECK(result.beauty.at(0, 0).g == Approx(1 - std::exp(-2.f)).margin(0.015));
}

TEST_CASE("Double Gauss rays reverse through the same optical stack", "[camera]") {
    const auto json = parse_json(R"({"camera":{"type":"realistic", "preset":"double_gauss",
        "eye":[0,0,0], "target":[0,0,5], "width":640, "height":480}})");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    const Vec2f pixel{359, 212};
    const auto sample = generate_camera_ray(*scene, pixel, {0.6f, 0.45f}, 0);
    REQUIRE(sample.valid);
    check_pdf(*scene, sample);
    // The reverse proposal samples the projected *front* cap, rather than the rear aperture.
    const float radius = scene->lens_elements.front().aperture_radius * 1e-3f;
    const auto p = from_gpu_mat4(scene->camera.world_to_camera).transform_point(sample.ray.origin);
    const float r = std::hypot(p.x, p.y) / radius, phi = std::atan2(p.y, p.x);
    Vec2f square;
    if (std::abs(p.x) > std::abs(p.y)) {
        const float x = std::copysign(r, p.x);
        square = {x, x * std::remainder(phi, kPi) * 4 / kPi};
    } else {
        const float y = std::copysign(r, p.y);
        square = {y * std::remainder(kHalfPi - phi, kPi) * 4 / kPi, y};
    }
    const auto connection = sample_camera_wi(*scene, sample.ray.at(4), 0.5f * (square + Vec2f{1}));
    REQUIRE(connection.valid);
    CHECK(length(connection.raster_pos - pixel) < 0.01f);
    CHECK(length(connection.lens_pos - sample.ray.origin) < 1e-6f);
}

TEST_CASE("An emitting mirror retains both local emission and the unweighted environment reflection",
          "[bsdf][transport]") {
    const auto json = parse_json(R"({
        "camera":{"eye":[0,0,1],"target":[0,0,0],"width":1,"height":1},
        "materials":{"mirror":{"type":"conductor","albedo":[1,1,1],"emission":[1,2,3]}},
        "environment":{"type":"constant","color":[4,3,2]},
        "objects":[{"type":"rectangle","material":"mirror"}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);
    RenderConfig config;
    config.spp = 4;
    config.max_depth = 2;
    const auto result = render_cpu(accel, config);
    for (int j = 0; j < 3; ++j)
        CHECK(result.beauty.at(0, 0)[j] == Approx(5));
    CHECK(result.albedo.at(0, 0).r == Approx(1));
    CHECK(result.normal.at(0, 0).b == Approx(1));
    config.firefly_clamp = 2;
    CHECK(render_cpu(accel, config).beauty.at(0, 0).luminance() == Approx(2));
}

TEST_CASE("A null boundary changes the RGB free-flight law without consuming depth", "[bsdf][volume]") {
    const auto json = parse_json(R"({
        "camera":{"eye":[0,0,2],"target":[0,0,0],"width":1,"height":1,"fov":0.01},
        "media":{"tint":{"type":"homogeneous","sigma_a":[0,0.5,1]}},
        "materials":{"wall":{"type":"medium_boundary"}},
        "objects":[{"type":"sphere","interior_medium":"tint","material":"wall"}],
        "environment":{"type":"constant","color":[1,1,1]}
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig config;
    config.spp = 16384;
    config.max_depth = 1;
    config.sampler = SamplerKind::Independent;
    const auto result = render_cpu(AccelScene(*scene), config);
    for (int j = 0; j < 3; ++j)
        CHECK(result.beauty.at(0, 0)[j] == Approx(std::exp(-float(j))).margin(0.02));
}
