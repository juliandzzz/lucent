#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/render/camera.hpp>
#include <lucent/render/integrator.hpp>

#include <algorithm>
#include <cmath>

using Catch::Approx;
using namespace lucent;

namespace {

constexpr Vec2f center{320, 240};

CompiledScene optical_camera(std::vector<GpuLensElement> elements) {
    CompiledScene scene;
    auto& c = scene.camera;
    c.type = CAM_REALISTIC_LENS;
    c.width = 640;
    c.height = 480;
    c.sensor_width = 36;
    c.camera_to_world = c.world_to_camera = to_gpu_mat4(Mat4f::identity());
    scene.lens_elements = std::move(elements);
    return scene;
}

float on_axis_radius_mm(const Ray& ray, float distance_m) {
    const auto hit = ray.at((distance_m - ray.origin.z) / ray.dir.z);
    return 1000 * std::hypot(hit.x, hit.y);
}

// Equal-area samples from the on-axis film point projected to the object plane.
float rms_spot_mm(const CompiledScene& scene) {
    float sum = 0;
    int count = 0;
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const Vec2f uv{(x + 0.5f) / 64, (y + 0.5f) / 64};
            const auto sample = generate_camera_ray(scene, center, uv, 0);
            if (!sample.valid) continue;
            sum += sqr(on_axis_radius_mm(sample.ray, scene.camera.focus_distance));
            ++count;
        }
    }
    REQUIRE(count > 256);
    return std::sqrt(sum / count);
}

} // namespace

TEST_CASE("Optical Bench patents retain stop diameters, glass, aspheres and floating groups", "[optics]") {
    struct Patent {
        const char* name;
        const char* filename;
        size_t count, stop, moving;
        std::ptrdiff_t aspheres, covers;
        uint32_t blades;
        float f_number, diameter, coating, far_gap, near_gap, near_focus;
    };
    const Patent patents[] = {
        {"nikkor_z_58_noct", "nikon_z_58_noct.txt", 30, 13, 21, 3, 2, 11, 0.98f, 47.918f, 0.002f, 2.68f, 21.29f, 0.5f},
        {"nikkor_z_50_f12", "nikon_z_50_f12.txt", 35, 17, 17, 3, 2, 9, 1.23f, 40.849f, 0.002f, 19.164f, 11.437f, 0.63f},
        {"nikkor_z_85_f12", "nikon_z_85_f12.txt", 28, 11, 8, 2, 0, 11, 1.22f, 41.064f, 0.002f, 3.427f, 10.312f, 0.845f},
        {"canon_rf_50_f12", "canon_rf_50_f12.txt", 25, 10, 18, 3, 0, 10, 1.25f, 30.871f, 0.0025f, 1.95f, 16.11f, 0.4f},
    };
    const std::filesystem::path assets = LUCENT_ASSET_DIR;
    for (const auto& p : patents) {
        CAPTURE(p.name);
        const auto far = load_lens_preset_or_file(p.name, assets / "lenses", kInfinity);
        const auto near = load_lens_preset_or_file(p.name, assets, p.near_focus);
        const auto file = load_lens_preset_or_file(p.filename, assets / "lenses", 2);
        REQUIRE(far);
        REQUIRE(near);
        REQUIRE(file);
        REQUIRE(far->elements.size() == p.count);
        REQUIRE(near->elements.size() == p.count);
        REQUIRE(file->elements.size() == p.count);
        CHECK(far->default_blades == p.blades);
        CHECK(far->full_open_f_number == Approx(p.f_number));
        const auto& elements = far->elements;
        CHECK(elements[p.stop].flags == 1u);
        CHECK(elements[p.stop].aperture_radius == Approx(p.diameter / 2));
        CHECK(elements.front().ar_reflectance == Approx(p.coating));
        CHECK(elements.front().abbe_vd > 15);
        CHECK(elements.back().ior == 1);
        CHECK(elements.back().thickness > 0);
        CHECK(std::ranges::count_if(elements, [](auto& e) { return e.flags & 2u; }) == p.aspheres);
        CHECK(std::ranges::count_if(elements, [](auto& e) { return e.flags & 4u; }) == p.covers);
        CHECK(elements[p.moving].thickness == Approx(p.far_gap));
        CHECK(near->elements[p.moving].thickness == Approx(p.near_gap).margin(0.001));
        const float gap = file->elements[p.moving].thickness;
        CHECK(gap > std::min(p.far_gap, p.near_gap));
        CHECK(gap < std::max(p.far_gap, p.near_gap));
        auto scene = optical_camera(file->elements);
        const auto paraxial = generate_camera_ray(scene, center, {0.502f, 0.5f}, 0);
        REQUIRE(paraxial.valid);
        CHECK(on_axis_radius_mm(paraxial.ray, 2) < 0.001f);
    }
    const auto z50 = load_lens_preset_or_file("lenses/nikon_z_50_f12.txt", assets / "lenses", 2);
    REQUIRE(z50);
    CHECK(z50->elements[21].curvature_radius == 0);
    CHECK(z50->elements[21].flags == 0);
    CHECK(z50->elements[23].conic_k == Approx(14.2295));
    CHECK(z50->elements[23].asph_12_16.z == Approx(-2.27720e-22));
    CHECK_FALSE(load_lens_preset_or_file("missing-lens.txt", assets, 2));
    CHECK_FALSE(load_lens_preset_or_file("nikkor_z_58_noct", assets, 0.1f));
}

TEST_CASE("Aspheric intersections satisfy conic and even polynomial sag to 0.1 micron", "[optics]") {
    GpuLensElement e{};
    e.flags = 2u;
    e.thickness = 40;
    e.aperture_radius = 16;
    e.ior = 1;
    e.conic_k = -0.75f;
    e.asph_4_10 = {3e-6f, -8e-9f, 7e-12f, -2e-15f};
    e.asph_12_16 = {3e-17f, -1e-19f, 4e-22f, 0};
    for (float radius : {45.f, -45.f}) {
        e.curvature_radius = radius;
        const auto scene = optical_camera({e});
        for (const auto uv : {Vec2f{0.65f, 0.4f}, Vec2f{0.87f, 0.7f}, Vec2f{0.2f, 0.92f}}) {
            const auto sample = generate_camera_ray(scene, center, uv, 0);
            REQUIRE(sample.valid);
            const auto p = sample.ray.origin * 1000;
            const double h = std::hypot(double(p.x), double(p.y));
            double sag = h * h / (radius * (1 + std::sqrt(1 - 0.25 * h * h / (radius * radius))));
            int power = 4;
            for (double coefficient : {3e-6, -8e-9, 7e-12, -2e-15, 3e-17, -1e-19, 4e-22}) {
                sag += coefficient * std::pow(h, power);
                power += 2;
            }
            CHECK(std::abs(p.z + sag - 40) < 1e-4);
        }
    }
}

TEST_CASE("Wide-open Noct f/0.95 and spherical Double Gauss focus spots", "[optics]") {
    auto camera = [](const char* preset) {
        auto json = parse_json(std::string(R"({"camera":{"type":"realistic","preset":")") + preset +
                               R"(","width":640,"height":480,"eye":[0,0,0],"target":[0,0,5],"f_number":0.95}})");
        REQUIRE(json);
        auto scene = load_scene_from_json(*json, {});
        REQUIRE(scene);
        return std::move(*scene);
    };
    const auto noct = camera("nikkor_z_58_noct");
    const auto gauss = camera("double_gauss");
    const float modern = rms_spot_mm(noct);
    const float spherical = rms_spot_mm(gauss);
    CAPTURE(modern, spherical);
    CHECK(modern < spherical);
}

TEST_CASE("A six-blade diaphragm transmits corners but clips across flats", "[optics]") {
    auto scene = optical_camera({{0, 20, 1, 5, 0, 0, 0, 1u, {}, {}}, {0, 20, 1, 10, 0, 0, 0, 0, {}, {}}});
    auto sample = [&](float radius, float azimuth) {
        const Vec2f uv = Vec2f{0.5f} + Vec2f{1, 4 * azimuth / kPi} * (radius / 40);
        return generate_camera_ray(scene, center, uv, 0).valid;
    };
    CHECK_FALSE(sample(5.3f, kPi / 6));
    scene.camera.aperture_blades = 6;
    CHECK(sample(4.99f, 0));
    CHECK_FALSE(sample(5.3f, 0));
    CHECK(sample(5.3f, kPi / 6));
    CHECK_FALSE(sample(5.8f, kPi / 6));
}

TEST_CASE("Cauchy refraction changes blue versus red focus and preserves reciprocal densities", "[optics]") {
    auto scene = optical_camera({{50, 5, 1.5f, 10, 55, 0, 0, 0, {}, {}}, {-50, 52, 1, 10, 0, 0, 0, 0, {}, {}}});
    auto focus = [&](float wavelength) {
        const auto sample = generate_camera_ray(scene, center, {0.6f, 0.5f}, 0, wavelength);
        REQUIRE(sample.valid);
        const auto& ray = sample.ray;
        CHECK(ray.wavelength_nm == wavelength);
        float pos, dir;
        eval_camera_pdf(scene, ray, pos, dir);
        CHECK(pos == Approx(sample.pdf_pos).epsilon(2e-5));
        CHECK(dir == Approx(sample.pdf_dir).epsilon(2e-5));
        return ray.origin.z - ray.origin.x * ray.dir.z / ray.dir.x;
    };
    CHECK(focus(450) == focus(650));
    scene.camera.spectral_lens = 1;
    const float blue = focus(450), red = focus(650);
    CHECK(blue > 0);
    CHECK(blue < red);
}

TEST_CASE("Two coated reflections produce finite re-emergent rays with the pair sampling weight", "[optics]") {
    const auto lens = load_lens_preset_or_file("nikkor_z_58_noct", {}, 5);
    REQUIRE(lens);
    auto scene = optical_camera(lens->elements);
    const Vec2f uv{0.525f, 0.5f};
    const auto direct = generate_camera_ray(scene, center, uv, 0);
    REQUIRE(direct.valid);
    scene.camera.ghost_intensity = 2;
    const auto primary = generate_camera_ray(scene, center, uv, 0, 0, 0.8f);
    REQUIRE(primary.valid);
    CHECK(primary.weight.r == Approx(direct.weight.r / 0.96f));
    constexpr int pairs = 29 * 28 / 2;
    int valid = 0;
    for (int i = 0; i < pairs; ++i) {
        const auto ghost = generate_camera_ray(scene, center, uv, 0, 0, 0.04f * (i + 0.5f) / pairs);
        if (!ghost.valid) continue;
        ++valid;
        REQUIRE(is_finite(ghost.ray.origin));
        REQUIRE(is_finite(ghost.ray.dir));
        REQUIRE(ghost.ray.dir.z > 0);
        REQUIRE(ghost.weight.r == Approx(direct.weight.r * 2 * pairs * sqr(0.002f) / 0.04f));
        REQUIRE(length(ghost.ray.origin - direct.ray.origin) > 1e-7f);
    }
    CHECK(valid > 100);
}

TEST_CASE("A flat cover plate refracts twice and translates an oblique ray", "[optics]") {
    const auto scene = optical_camera({{0, 3, 1.5f, 10, 55, 0, 0, 4u, {}, {}}, {0, 20, 1, 10, 0, 0, 0, 4u, {}, {}}});
    const auto sample = generate_camera_ray(scene, center, {0.75f, 0.5f}, 0);
    REQUIRE(sample.valid);
    CHECK(sample.ray.dir.x / sample.ray.dir.z == Approx(0.25));
    const double sin_glass = std::sin(std::atan(0.25)) / 1.5;
    CHECK(1000 * sample.ray.origin.x == Approx(5 + 3 * std::tan(std::asin(sin_glass))));
}

TEST_CASE("BDPT applies one spectral response per path and integrates white", "[optics][transport]") {
    auto input = parse_json(R"({"render":{"width":1,"height":1},"camera":{"spectral_lens":true},
        "environment":{"type":"constant","color":[1,1,1]}})");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    AccelScene accel(*scene);
    RenderConfig config;
    config.sampler = SamplerKind::Independent;
    config.num_threads = 1;
    config.spp = 1;
    config.max_depth = 1;
    const auto hero = render_bdpt_cpu(accel, config).beauty.at(0, 0);
    CHECK(hero.r != hero.g);
    config.spp = 16384;
    const auto white = render_bdpt_cpu(accel, config).beauty.at(0, 0);
    for (size_t channel = 0; channel < 3; ++channel)
        CHECK(white[channel] == Approx(1).margin(0.05));
}
