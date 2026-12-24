#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <lucent/metal/metal_backend.hpp>
#include <lucent/accel/accel.hpp>
#include <lucent/render/integrator.hpp>
#include <lucent/scene/mmlt.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <future>

#include "denoising_fixture.hpp"
#include "unbiased_transport.hpp"

#if LUCENT_WITH_METAL
namespace lucent::test {
void check_p04_fold(AovBuffers (*render)(const CompiledScene&, const RenderConfig&, AdaptiveStats*));
}

namespace {
using namespace lucent;

AovBuffers render_witness(const CompiledScene& scene, const RenderConfig& cfg, AdaptiveStats* stats) {
    auto result = render_metal(scene, cfg, stats);
    if (!result) FAIL(result.error());
    return std::move(*result);
}

TEST_CASE("Metal finite-chain MMLT uses only its production seed mass", "[metal][mlt][unbiased]") {
    lucent::test::check_finite_chain(render_witness);
}

TEST_CASE("Metal hybrid does not reroute a production miss", "[metal][hybrid][unbiased]") {
    lucent::test::check_hybrid_miss(render_witness);
}

TEST_CASE("Metal adaptive epochs preserve rare bright spots", "[metal][adaptive][unbiased]") {
    lucent::test::check_rare_bright_spot(render_witness);
}

GpuMaterial material(uint32_t type, Color3f base) {
    GpuMaterial m{};
    m.type = type;
    m.albedo_const = to_gpu4(base, 0.5f);
    m.roughness = type == MAT_DIFFUSE ? 0.f : 0.35f;
    m.eta = {1.5f, 1.5f, 1.5f, 1.38f};
    m.k_extra.w = 420;
    m.alpha_tex_idx = m.albedo_tex_idx = m.roughness_tex_idx = m.metallic_tex_idx = m.emission_tex_idx =
        LU_INVALID_INDEX;
    return m;
}

GpuInstance instance(uint32_t shape, uint32_t mat, Mat4f transform) {
    GpuInstance inst{};
    inst.shape_type = shape;
    inst.material_idx = mat;
    inst.to_world = to_gpu_mat4(transform);
    inst.to_local = to_gpu_mat4(transform.inverse());
    inst.light_idx = inst.normal_tex_idx = inst.alpha_tex_idx = inst.animated_idx = LU_INVALID_INDEX;
    inst.interior_medium_idx = inst.exterior_medium_idx = LU_INVALID_INDEX;
    return inst;
}

CompiledScene studio() {
    CompiledScene s;
    s.camera.width = 64;
    s.camera.height = 40;
    s.camera.fov_y_rad = deg_to_rad(50);
    s.camera.camera_to_world = s.camera.world_to_camera = to_gpu_mat4(Mat4f::identity());
    s.camera.bokeh_tex_idx = LU_INVALID_INDEX;
    s.camera.shutter_close = 1;
    s.materials = {material(MAT_DIFFUSE, {0.6f, 0.5f, 0.4f}),        material(MAT_DIFFUSE, {0.8f, 0.1f, 0.1f}),
                   material(MAT_DIELECTRIC, Color3f::white()),       material(MAT_IRIDESCENT, {0.8f, 0.9f, 1}),
                   material(MAT_ROUGH_DIELECTRIC, Color3f::white()), material(MAT_EMISSIVE_ONLY, {})};
    s.materials.back().emission_const = {8, 8, 8, 0};
    s.vertices = {{{-5, -3, 6, 0}, {0, 0, -1, 0}},
                  {{-5, 3, 6, 0}, {0, 0, -1, 1}},
                  {{5, 3, 6, 1}, {0, 0, -1, 1}},
                  {{5, -3, 6, 1}, {0, 0, -1, 0}}};
    s.triangles = {{0, 1, 2, 0}, {2, 3, 0, 0}};
    s.meshes.push_back({0, 4, 0, 2, {{-5, -3, 6}, {5, 3, 6}}});
    s.instances.push_back(instance(SHAPE_TRIANGLE_MESH, 0, Mat4f::identity()));
    s.sdf_nodes.push_back({SDF_SPHERE, -1, -1, 0, {0, 0, 0, 1}, {}});
    s.sdf_objects.push_back({0, 1, 0, 128, {-1, -1, -1, 0}, {1, 1, 1, 0}});
    for (uint32_t i = 0; i < 4; ++i) {
        auto transform = Mat4f::translate({1.25f * (float(i) - 1.5f), 0, 4}) * Mat4f::scale(Vec3f(0.55f));
        s.instances.push_back(instance(i == 2 ? SHAPE_SDF : SHAPE_SPHERE, i + 1, transform));
    }
    const auto ceiling = Mat4f::translate({0, 1.7f, 3.8f}) * Mat4f::rotate_axis({1, 0, 0}, kHalfPi);
    s.instances.push_back(instance(SHAPE_RECTANGLE, 5, ceiling));
    s.instances.back().light_idx = 0;
    GpuLight light{};
    light.type = LIGHT_AREA_RECT;
    light.instance_idx = 5;
    light.tex_idx = LU_INVALID_INDEX;
    light.position_radius = {-1, 1.7f, 2.8f, 0};
    light.dir_power = {2, 0, 0, 0};
    light.edge_y_pad = {0, 0, 2, 0};
    light.radiance = s.materials.back().emission_const;
    light.area = 4;
    light.selection_prob = 1;
    s.lights.push_back(light);
    GpuMedium fog{};
    fog.type = MEDIUM_HOMOGENEOUS;
    fog.grid_idx = LU_INVALID_INDEX;
    fog.sigma_a = {0.01f, 0.01f, 0.01f, 1};
    fog.sigma_s = {0.025f, 0.025f, 0.025f, 0.035f};
    s.media.push_back(fog);
    s.global_medium_idx = 0;
    return s;
}

AovBuffers render(const CompiledScene& s, IntegratorKind kind, uint32_t spp,
                  SamplerKind sampler = SamplerKind::Halton) {
    RenderConfig cfg;
    cfg.integrator = kind;
    cfg.spp = spp;
    cfg.sampler = sampler;
    auto result = render_metal(s, cfg);
    if (!result) FAIL(result.error());
    REQUIRE(result->beauty.width() == s.camera.width);
    REQUIRE(result->beauty.height() == s.camera.height);
    for (const Image* image : {&result->beauty, &result->albedo, &result->normal}) {
        REQUIRE(image->pixel_count() == size_t(s.camera.width) * s.camera.height);
        REQUIRE(std::ranges::all_of(image->pixels(), [](Color3f c) { return c.is_finite(); }));
    }
    return std::move(*result);
}

TEST_CASE("Metal wavefront splits radiance and follows glass for denoising guides", "[metal][wavefront][aov]") {
    lucent::test::check_denoising_aovs(render_witness);
}

TEST_CASE("Metal megakernel diagnostics retain the primary glass surface", "[metal][aov]") {
    const auto scene = lucent::test::denoising_scene();
    const auto film = render(scene, IntegratorKind::Albedo, 1);
    CHECK_FALSE(film.has_split_aovs());
    CHECK(film.beauty.at(7, 7).g == Catch::Approx(1));
    CHECK(film.albedo.at(7, 7).g == Catch::Approx(1));
    CHECK(film.normal.at(7, 7).r == Catch::Approx(0.5f).margin(1e-4f));
}

TEST_CASE("Metal device supports hardware traversal", "[metal]") {
    REQUIRE(is_metal_available());
    auto info = get_metal_device_info();
    REQUIRE(info.available);
    REQUIRE(info.supports_raytracing);
    REQUIRE_FALSE(info.device_name.empty());
}

TEST_CASE("Metal traces mesh and procedural objects into signed primary AOVs", "[metal]") {
    auto s = studio();
    auto a = render(s, IntegratorKind::Albedo, 17);
    REQUIRE(a.beauty.at(3, 30).r == Catch::Approx(0.6f));
    REQUIRE(a.beauty.at(12, 20).g == Catch::Approx(0.1f));
    REQUIRE(a.beauty.at(39, 20).b == Catch::Approx(1.0f));
    REQUIRE(a.albedo.at(39, 20).r == Catch::Approx(0.8f));
    REQUIRE(a.normal.at(39, 20).b < -0.85f);
    auto n = render(s, IntegratorKind::Normals, 4, SamplerKind::Stratified);
    REQUIRE(n.beauty.at(3, 30).r == Catch::Approx(0.5f));
    REQUIRE(n.beauty.at(3, 30).b == Catch::Approx(0.0f));
    REQUIRE(n.normal.at(3, 30).b == Catch::Approx(-1.0f));

    // Reusing a variant must not share mutable scene or intersection bindings.
    // Odd dimensions and multiple batches exercise the last partial tile.
    s.camera.width = 67;
    s.camera.height = 43;
    RenderConfig config;
    config.integrator = IntegratorKind::Albedo;
    config.spp = 17;
    auto other = s;
    other.materials[0].albedo_const.x = 0.125f;
    auto concurrent = std::async(std::launch::async, [&] { return render_metal(other, config); });
    auto first = render_metal(s, config);
    auto second = concurrent.get();
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    REQUIRE(first->beauty.at(66, 42).r == Catch::Approx(0.6f));
    REQUIRE(second->beauty.at(66, 42).r == Catch::Approx(0.125f));
}

float brightness(const Image& image) {
    float sum = 0;
    for (auto c : image.pixels())
        sum += c.luminance();
    return sum / float(image.pixel_count());
}

TEST_CASE("Metal MIS transport stays bright and stable across sample batches and media", "[metal]") {
    auto s = studio();
    const auto volume = render(s, IntegratorKind::Adaptive, 32);
    s.global_medium_idx = LU_INVALID_INDEX;
    const auto clear = render(s, IntegratorKind::Adaptive, 32);
    const auto independent = render(s, IntegratorKind::Adaptive, 17, SamplerKind::Independent);
    const float a = brightness(clear.beauty), v = brightness(volume.beauty);
    CAPTURE(a, v);
    REQUIRE(a > 0.1f);
    REQUIRE(a < 2.0f);
    REQUIRE(v > a * 0.5f);
    REQUIRE(v < a * 1.5f);
    REQUIRE(v != Catch::Approx(a));
    REQUIRE(brightness(independent.beauty) == Catch::Approx(a).epsilon(0.15));
    REQUIRE(clear.beauty.at(3, 30).luminance() > 0.01f);
    REQUIRE(clear.albedo.at(12, 20).r == Catch::Approx(0.8f));
    REQUIRE(clear.normal.at(12, 20).b < -0.85f);
    REQUIRE(brightness(volume.albedo) > 0.2f);
    REQUIRE(volume.normal.at(3, 30).b < -0.4f);
    const auto depth = render(s, IntegratorKind::Depth, 4);
    REQUIRE(depth.beauty.at(39, 20).r == Catch::Approx(3.5f).margin(0.1f));
}

TEST_CASE("Metal environment, Beer attenuation and output options", "[metal]") {
    auto s = studio();
    s.instances.clear();
    s.meshes.clear();
    s.vertices.clear();
    s.triangles.clear();
    GpuLight env{};
    env.type = LIGHT_ENVIRONMENT;
    env.tex_idx = LU_INVALID_INDEX;
    env.radiance = {0.25f, 0.5f, 1, 2};
    env.selection_prob = 1;
    s.env_light_idx = 0;
    s.lights = {env};
    s.global_medium_idx = LU_INVALID_INDEX;
    auto sky = render(s, IntegratorKind::Adaptive, 33);
    REQUIRE(sky.beauty.at(0, 0).b == 2);
    REQUIRE(sky.beauty.at(31, 12).r == 0.5f);
    REQUIRE(brightness(sky.albedo) == 0);
    RenderConfig cfg;
    cfg.output_aovs = false;
    cfg.firefly_clamp = 0.5f;
    cfg.spp = 1;
    auto clipped = render_metal(s, cfg);
    REQUIRE(clipped.has_value());
    REQUIRE(clipped->albedo.empty());
    REQUIRE(clipped->normal.empty());
    REQUIRE(clipped->beauty.at(10, 10).luminance() == Catch::Approx(0.5f).margin(0.0001f));
    cfg.spp = 0;
    REQUIRE_FALSE(render_metal(s, cfg));

    // Unit-thickness absorbing slab between camera and environment.
    s.global_medium_idx = 0;
    auto& fog = s.media[0];
    fog.type = MEDIUM_HETEROGENEOUS_GRID;
    fog.bounds_min = {-5, -5, 1, 0};
    fog.bounds_max = {5, 5, 2, 0};
    fog.grid_idx = 0;
    fog.sigma_a = {0.5f, 0.5f, 0.5f, 1};
    fog.sigma_s = {0, 0, 0, 0.5f};
    s.volume_grids.push_back({2, 2, 2, 0, LU_INVALID_INDEX, 1, 0, 0});
    s.volume_voxels.assign(8, 1.0f);
    s.camera.fov_y_rad = 0.001f;
    const auto attenuated = render(s, IntegratorKind::Adaptive, 32, SamplerKind::Independent);
    REQUIRE(brightness(attenuated.beauty) / brightness(sky.beauty) == Catch::Approx(std::exp(-0.5f)).margin(0.015f));
    fog.type = MEDIUM_HETEROGENEOUS_FIRE;
    fog.emission.w = 1;
    s.volume_grids[0].temperature_offset = 8;
    s.volume_voxels.resize(16, 3000);
    auto fire = render(s, IntegratorKind::Adaptive, 16);
    REQUIRE(brightness(fire.beauty) > brightness(attenuated.beauty) + 0.1f);
}

TEST_CASE("Metal motion, alpha, normal maps and cubic strands use the same traversal", "[metal]") {
    auto s = studio();
    s.global_medium_idx = LU_INVALID_INDEX;
    s.instances.resize(2);
    s.lights.clear();
    s.animated_transforms.push_back(
        {{-1.5f, 0, 4, 0}, {1.5f, 0, 4, 0}, {0, 0, 0, 1}, {0, 0, 0, 1}, {0.5f, 0.5f, 0.5f, 0}, {0.5f, 0.5f, 0.5f, 0}});
    s.instances[1].animated_idx = 0;
    auto moving = render(s, IntegratorKind::Albedo, 64);
    REQUIRE(moving.beauty.at(32, 20).r > 0.62f);
    REQUIRE(moving.beauty.at(32, 20).r < 0.76f);
    GpuTexture transparent{};
    transparent.type = TEX_CONSTANT;
    s.textures.push_back(transparent);
    s.instances[1].alpha_tex_idx = 0;
    GpuTexture normal{};
    normal.type = TEX_NORMAL;
    normal.width = normal.height = 1;
    normal.border_mode = BORDER_CLAMP;
    s.textures.push_back(normal);
    s.texture_pixels.push_back({1, 0.5f, 1, 0});
    s.instances[0].normal_tex_idx = 1;
    s.instances[0].normal_strength = 1;
    auto masked = render(s, IntegratorKind::Albedo, 8);
    REQUIRE(masked.beauty.at(32, 20).r == Catch::Approx(0.6f));
    REQUIRE(masked.normal.at(32, 20).r == Catch::Approx(std::sqrt(0.5f)));
    s.instances.push_back(instance(SHAPE_HAIR_CURVES, 1, Mat4f::identity()));
    s.hair_sets.push_back({0, 1, {}});
    s.hair_curves.push_back({{0, -1, 3, 0.2f}, {0, -0.5f, 3, 0}, {0, 0.5f, 3, 1}, {0, 1, 3, 0.18f}});
    s.materials[1].type = MAT_HAIR;
    s.materials[1].hair_params = {0.25f, 0.3f, 0.035f, 0};
    auto hair = render(s, IntegratorKind::Depth, 4);
    REQUIRE(hair.beauty.at(32, 20).r == Catch::Approx(2.82f).margin(0.03f));
    REQUIRE(hair.normal.at(32, 20).b < -0.85f);
}

TEST_CASE("Metal uses animated mesh barycentrics, shared geometry and custom lens pupils", "[metal]") {
    auto s = studio();
    s.instances.resize(1);
    s.instances.push_back(instance(SHAPE_TRIANGLE_MESH, 1, Mat4f::translate({0, 0, -1})));
    s.instances.push_back(instance(SHAPE_TRIANGLE_MESH, 2, Mat4f::identity()));
    s.instances[2].animated_idx = 0;
    s.animated_transforms.push_back(
        {{0, 0, -2, 0}, {0, 0, -4, 0}, {0, 0, 0, 1}, {0, 0, 0, 1}, {1, 1, 1, 0}, {1, 1, 1, 0}});
    s.camera.shutter_open = s.camera.shutter_close = 0.5f;
    s.camera.type = CAM_THINLENS;
    s.camera.focus_distance = 3;
    s.camera.aperture_radius = 0.3f;
    s.camera.bokeh_width = 2;
    s.camera.bokeh_height = 1;
    s.bokeh_marginal_cdf = {0, 1};
    s.bokeh_cond_cdf = {0, 0, 1};
    s.lights.clear();
    auto lens = render(s, IntegratorKind::Depth, 16);
    REQUIRE(lens.beauty.at(32, 20).r == Catch::Approx(3).margin(0.04));
    REQUIRE(lens.albedo.at(32, 20).r == Catch::Approx(1.0f));
    REQUIRE(lens.beauty.at(2, 20).r > lens.beauty.at(61, 20).r);
    s.instances.pop_back();
    s.camera.type = CAM_REALISTIC_LENS;
    s.camera.sensor_width = 36;
    s.camera.lens_element_count = 3;
    s.lens_elements = {
        {55, 5, 1.5f, 10, 0, 0, 0, 0, {}, {}}, {-55, 2, 1, 10, 0, 0, 0, 0, {}, {}}, {0, 50, 1, 5, 0, 0, 0, 1, {}, {}}};
    auto optical = render(s, IntegratorKind::Depth, 16);
    REQUIRE(optical.beauty.at(32, 20).r == Catch::Approx(4.943f).margin(0.04));
    REQUIRE(optical.albedo.at(32, 20).r == Catch::Approx(0.8f));
    s.lens_elements.pop_back();
    REQUIRE_FALSE(render_metal(s, RenderConfig{}));
}

TEST_CASE("Metal matches analytic directional and point-light falloff", "[metal]") {
    auto s = studio();
    s.instances.resize(1);
    s.global_medium_idx = LU_INVALID_INDEX;
    s.camera.fov_y_rad = 0.001f;
    GpuLight l{};
    l.type = LIGHT_DIRECTIONAL;
    l.dir_power = {0, 0, -1, 0};
    l.radiance = {kPi, kPi, kPi, 1};
    l.selection_prob = 1;
    s.lights = {l};
    auto sun = render(s, IntegratorKind::Adaptive, 2);
    REQUIRE(sun.beauty.at(32, 20).r == Catch::Approx(0.6f));
    s.lights[0].type = LIGHT_POINT;
    s.lights[0].position_radius.z = 4;
    float power = kFourPi * kPi * 4;
    s.lights[0].radiance = {power, power, power, 1};
    auto point = render(s, IntegratorKind::Adaptive, 2);
    REQUIRE(point.beauty.at(32, 20).r == Catch::Approx(0.6f).margin(1e-4f));
}

TEST_CASE("Metal wavefront covers partial edge tiles and a second wave exactly once", "[metal][wavefront]") {
    auto s = studio();
    s.global_medium_idx = LU_INVALID_INDEX;
    s.instances.resize(1);
    s.camera.width = 1025;
    s.camera.height = 513;
    s.camera.fov_y_rad = 0.001f;
    GpuLight sun{};
    sun.type = LIGHT_DIRECTIONAL;
    sun.dir_power = {0, 0, -1, 0};
    sun.radiance = {kPi, kPi, kPi, 1};
    sun.selection_prob = 1;
    s.lights = {sun};
    auto a = render(s, IntegratorKind::Adaptive, 3, SamplerKind::Stratified);
    auto uniform = [](const Image& image, Color3f expected) {
        return std::ranges::all_of(image.pixels(), [=](Color3f c) {
            auto diff = c - expected;
            return std::abs(diff.r) + std::abs(diff.g) + std::abs(diff.b) < 1e-4f;
        });
    };
    REQUIRE(uniform(a.beauty, {0.6f, 0.5f, 0.4f}));
    REQUIRE(uniform(a.albedo, {0.6f, 0.5f, 0.4f}));
    REQUIRE(uniform(a.normal, {0, 0, -1}));
}

TEST_CASE("Metal wavefront preserves the RNG stream through material cutouts", "[metal][wavefront]") {
    auto s = studio();
    s.global_medium_idx = LU_INVALID_INDEX;
    GpuTexture mask{};
    mask.type = TEX_CONSTANT;
    mask.color0 = {0.5f, 0.5f, 0.5f, 0};
    s.textures.push_back(mask);
    s.materials[1].alpha_tex_idx = 0;
    auto wave = render(s, IntegratorKind::Adaptive, 8, SamplerKind::Stratified);
    // The opaque backdrop never transmits. Its interior enables media traversal without changing any paths.
    s.instances.front().interior_medium_idx = 0;
    auto media = render(s, IntegratorKind::Adaptive, 8, SamplerKind::Stratified);
    double error = 0;
    for (size_t i = 0; i < wave.beauty.pixel_count(); ++i) {
        auto d = wave.beauty.pixels()[i] - media.beauty.pixels()[i];
        error += std::abs(d.r) + std::abs(d.g) + std::abs(d.b);
    }
    REQUIRE(brightness(wave.beauty) == Catch::Approx(brightness(media.beauty)).epsilon(0.01));
    REQUIRE(error / wave.beauty.pixel_count() < 0.01);
    REQUIRE(wave.albedo.at(12, 20).r > 0.6f);
    REQUIRE(wave.albedo.at(12, 20).r < 0.8f);
}

TEST_CASE("Metal samples sphere cones, mesh CDFs and equirectangular illumination", "[metal]") {
    auto s = studio();
    s.global_medium_idx = LU_INVALID_INDEX;
    s.camera.fov_y_rad = 0.01f;
    s.instances.resize(1);
    auto& l = s.lights[0];
    l.instance_idx = 1;
    l.type = LIGHT_AREA_SPHERE;
    s.instances.push_back(instance(SHAPE_SPHERE, 5, Mat4f::translate({1.5f, 0, 4})));
    s.instances[1].light_idx = 0;
    auto sphere = render(s, IntegratorKind::Adaptive, 32, SamplerKind::Independent);
    // A round emitter subtends pi*r^2/d^2 projected along its axis.
    REQUIRE(brightness(sphere.beauty) == Catch::Approx(0.51404f * 8 * 0.8f / 6.25f).margin(0.018f));
    l.type = LIGHT_AREA_MESH;
    l.tri_count = 2;
    l.area = 2.4f;
    s.mesh_light_cdfs = {0, 0.5f, 1};
    const auto transform = Mat4f::translate({1.5f, 0, 5.2f}) * Mat4f::scale({0.2f, 0.2f, -0.2f});
    s.instances[1] = instance(SHAPE_TRIANGLE_MESH, 5, transform);
    s.instances[1].light_idx = 0;
    auto mesh = render(s, IntegratorKind::Adaptive, 8);
    REQUIRE(brightness(mesh.beauty) > 0.15f);
    s.instances.pop_back();
    l.type = LIGHT_ENVIRONMENT;
    l.tex_idx = s.env_light_idx = 0;
    l.radiance = {1, 1, 1, 1};
    GpuTexture tex{};
    tex.type = TEX_IMAGE;
    tex.width = tex.height = 2;
    tex.scale_u = tex.scale_v = 1;
    s.textures.push_back(tex);
    s.texture_pixels.assign(4, {1, 1, 1, 1});
    s.env_dist.build(std::array{1.f, 1.f, 1.f, 1.f}, 2, 2);
    s.env_marginal_cdf = {0, 0.5f, 1};
    s.env_cond_cdf = {0, 0.5f, 1, 0, 0.5f, 1};
    s.env_pdf_table.assign(4, 1);
    auto sky = render(s, IntegratorKind::Adaptive, 16, SamplerKind::Independent);
    REQUIRE(brightness(sky.beauty) == Catch::Approx(0.51404f).margin(0.015f));
}

CompiledScene white_environment() {
    CompiledScene s;
    s.camera.width = 32;
    s.camera.height = 20;
    s.camera.fov_y_rad = deg_to_rad(45);
    s.camera.camera_to_world = s.camera.world_to_camera = to_gpu_mat4(Mat4f::identity());
    s.camera.bokeh_tex_idx = LU_INVALID_INDEX;
    GpuLight env{};
    env.type = LIGHT_ENVIRONMENT;
    env.tex_idx = LU_INVALID_INDEX;
    env.radiance = {1, 1, 1, 1};
    env.selection_prob = 1;
    s.env_light_idx = 0;
    s.lights = {env};
    s.light_dist.build(std::array{1.0f});
    return s;
}

// Same pixel/sample seeds on both backends. Compare RGB, not just mean luminance,
// so spectral tints, spatial structure and the light sampling PDFs are observable.
Image compare_transport(const CompiledScene& s, IntegratorKind kind, uint32_t spp, float tolerance) {
    auto gpu = render(s, kind, spp, SamplerKind::Independent);
    RenderConfig cfg;
    cfg.spp = spp;
    cfg.sampler = SamplerKind::Independent;
    cfg.integrator = kind;
    auto cpu = render_cpu(AccelScene(s), cfg);
    double error = 0, energy = 0;
    for (size_t i = 0; i < cpu.beauty.pixel_count(); ++i) {
        auto c = cpu.beauty.pixels()[i];
        auto d = c - gpu.beauty.pixels()[i];
        energy += c.r + c.g + c.b;
        error += std::abs(d.r) + std::abs(d.g) + std::abs(d.b);
    }
    REQUIRE(energy > 0);
    REQUIRE(error / energy < tolerance);
    return std::move(gpu.beauty);
}

TEST_CASE("BDPT pool covers partial waves and folds all t=1 splats", "[metal][wf-bdpt][parity]") {
    auto s = white_environment();
    s.camera.width = 257;
    s.camera.height = 129; // larger than a full 32K pool, odd row and final SIMD group
    const Color3f albedo{0.8f, 0.6f, 0.4f};
    s.materials.push_back(material(MAT_DIFFUSE, albedo));
    s.instances.push_back(
        instance(SHAPE_RECTANGLE, 0, Mat4f::translate({0, 0, 1}) * Mat4f::rotate_axis({0, 1, 0}, kPi)));
    s.world_bounds = {{-1, -1, 0.99f}, {1, 1, 1.01f}};
    for (auto kind : {IntegratorKind::BDPT, IntegratorKind::LightTracer}) {
        CAPTURE(kind);
        const auto image = compare_transport(s, kind, 11, 0.02f);
        CHECK(brightness(image) == Catch::Approx(albedo.luminance()).epsilon(0.025));
    }
}

TEST_CASE("Metal Bezier strands match CPU hair radiance", "[metal][hair][parity]") {
    auto s = white_environment();
    s.env_light_idx = LU_INVALID_INDEX;
    auto& sun = s.lights.front();
    sun.type = LIGHT_DIRECTIONAL;
    sun.dir_power = {0, 0, -1, 0};
    sun.radiance = {4, 4, 4, 0};
    auto fiber = material(MAT_HAIR, {0.5f, 0.3f, 0.1f});
    fiber.hair_params = {0.35f, 0.4f, 0.035f, 0};
    s.materials = {fiber};
    s.hair_curves = {
        {{-0.6f, -1, 3, 0.12f}, {-0.75f, -0.5f, 3, 0}, {-0.3f, 0.5f, 3, 1}, {-0.5f, 1, 3, 0.09f}},
        {{0, -1, 3, 0.14f}, {0.25f, -0.3f, 3.2f, 0}, {-0.25f, 0.3f, 3, 1}, {0, 1, 3, 0.1f}},
        {{0.5f, -1, 3, 0.1f}, {0.3f, -0.5f, 3, 0}, {0.75f, 0.5f, 3, 1}, {0.6f, 1, 3, 0.08f}},
    };
    s.hair_sets = {{0, 3, {{-1, -1.2f, 2.8f}, {1, 1.2f, 3.4f}}}};
    for (float x : {-0.9f, 0.9f})
        s.instances.push_back(instance(SHAPE_HAIR_CURVES, 0, Mat4f::translate({x, 0, 0})));

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.sampler = SamplerKind::Independent;
    cfg.spp = 64;
    SECTION("direct light on instanced static curves") { cfg.max_depth = 2; }
    SECTION("multiple scattering on animated curves") {
        cfg.max_depth = 8;
        for (auto& inst : s.instances) {
            inst.animated_idx = uint32_t(s.animated_transforms.size());
            const float x = inst.animated_idx ? 0.9f : -0.9f;
            s.animated_transforms.push_back(
                {{x, 0, 0, 0}, {x, 0, 0, 0}, {0, 0, 0, 1}, {0, 0, 0, 1}, {1, 1, 1, 0}, {1, 1, 1, 0}});
        }
    }
    auto cpu = render_cpu(AccelScene(s), cfg);
    auto gpu = render_metal(s, cfg);
    if (!gpu) FAIL(gpu.error());
    for (const auto* image : {&cpu.beauty, &gpu->beauty})
        REQUIRE(std::ranges::all_of(image->pixels(), [](Color3f c) { return c.is_finite(); }));
    const float expected = brightness(cpu.beauty);
    REQUIRE(expected > 0.01f);
    REQUIRE(brightness(gpu->beauty) == Catch::Approx(expected).epsilon(0.05));
}

TEST_CASE("Metal matches CPU rough diffuse and layered sphere transport", "[metal][bsdf][parity]") {
    auto s = white_environment();
    s.camera.fov_y_rad = deg_to_rad(20);
    s.instances = {instance(SHAPE_SPHERE, 0, Mat4f::translate({0, 0, 3}))};
    auto m = material(MAT_DIFFUSE, {0.72f, 0.42f, 0.18f});
    m.roughness = 0.85f;
    auto check_sphere = [&] {
        s.materials = {m};
        auto image = compare_transport(s, IntegratorKind::Adaptive, 64, 0.0005f);
        REQUIRE(brightness(image) > 0.1f);
    };
    SECTION("energy-preserving Oren-Nayar") { check_sphere(); }
    SECTION("principled diffuse lobe") {
        m.type = MAT_PRINCIPLED;
        check_sphere();
    }
    SECTION("dust on a metallic substrate") {
        m.type = MAT_MICROGRAIN;
        m.albedo_const.w = 0.48f;
        m.eta = {0.27f, 0.58f, 0.86f, 0.22f};
        m.k_extra = {1, 1.46f, 1.55f, 1.35f};
        check_sphere();
    }
}

TEST_CASE("Metal matches CPU spectral diffraction of a bright lamp through a fogged pane", "[metal][bsdf][parity]") {
    auto s = white_environment();
    s.camera.width = s.camera.height = 32;
    s.camera.fov_y_rad = deg_to_rad(18);
    s.has_spectral_features = true;
    auto pane = material(MAT_WAVE_OPTICS, Color3f::white());
    pane.albedo_const.w = 0.9f;
    pane.eta = {1.5f, 0, 0, 2};
    pane.k_extra = {0.28f, 0.12f, 0.85f, 0.08f};
    auto lamp = material(MAT_EMISSIVE_ONLY, {});
    lamp.emission_const = {20, 20, 20, 0};
    s.materials = {pane, lamp};
    s.instances = {instance(SHAPE_RECTANGLE, 0, Mat4f::translate({0, 0, 2})),
                   instance(SHAPE_SPHERE, 1, Mat4f::translate({0, 0, 5}) * Mat4f::scale(Vec3f(0.12f)))};
    s.instances[1].light_idx = 0;
    s.env_light_idx = LU_INVALID_INDEX;
    auto& light = s.lights[0];
    light.type = LIGHT_AREA_SPHERE;
    light.instance_idx = 1;
    light.radiance = lamp.emission_const;
    light.area = kFourPi * sqr(0.12f);
    auto image = compare_transport(s, IntegratorKind::Adaptive, 256, 0.0005f);

    // The blue diffraction pattern is tighter than the red one. Compare annuli
    // outside the geometric lamp, not noisy per-pixel spectral differences.
    Color3f inner{}, outer{};
    for (uint32_t y = 0; y < 32; ++y)
        for (uint32_t x = 0; x < 32; ++x) {
            float r2 = sqr(float(x) - 15.5f) + sqr(float(y) - 15.5f);
            if (r2 >= 16 && r2 < 36) inner += image.at(x, y);
            if (r2 >= 81 && r2 < 121) outer += image.at(x, y);
        }
    CAPTURE(inner.r, inner.b, outer.r, outer.b);
    REQUIRE(inner.b > inner.r);
    REQUIRE(outer.r > outer.b);

    // Hand-built scenes need the same hero-wavelength path even without the loader flag.
    s.has_spectral_features = false;
    auto inferred = render(s, IntegratorKind::Adaptive, 256, SamplerKind::Independent);
    REQUIRE(brightness(inferred.beauty) == Catch::Approx(brightness(image)));
}

TEST_CASE("Metal traces spectral aspheres, polygon stop and coated ghosts through cover glass", "[metal][lens]") {
    auto s = white_environment();
    s.has_spectral_features = true;
    s.camera.type = CAM_REALISTIC_LENS;
    s.camera.sensor_width = 24;
    s.camera.spectral_lens = 1;
    s.camera.aperture_blades = 6;
    s.camera.ghost_intensity = 30; // Amplify the faint two-bounce paths for a measurable signal.
    s.lens_elements = {{55, 5, 1.52f, 10, 35, -0.65f, 0.04f, 2, {2e-5f, -1e-8f, 0, 0}, {}},
                       {-55, 2, 1, 10, 0, 0, 0.04f, 0, {}, {}},
                       {0, 4, 1, 5, 0, 0, 0, 1, {}, {}},
                       {-120, 3, 1.46f, 8, 40, 0, 0.04f, 0, {}, {}},
                       {-80, 37, 1, 8, 0, 0, 0.04f, 0, {}, {}},
                       {0, 2, 1.5f, 20, 45, 0, 0.04f, 4, {}, {}},
                       {0, 1, 1, 20, 0, 0, 0.04f, 4, {}, {}}};
    s.camera.lens_element_count = uint32_t(s.lens_elements.size());
    // A black silhouette against the white field makes refractive direction changes visible.
    s.materials.push_back(material(MAT_EMISSIVE_ONLY, {}));
    s.instances.push_back(instance(SHAPE_SPHERE, 0, Mat4f::translate({0, 0, 4}) * Mat4f::scale(Vec3f(0.21f))));
    // GPU elliptical exit pupils reduce vignetting variance and decouple pupil draws from CPU.
    auto ghosts = compare_transport(s, IntegratorKind::Adaptive, 2048, 0.04f);
    s.camera.ghost_intensity = 0;
    auto direct = render(s, IntegratorKind::Adaptive, 128, SamplerKind::Independent);
    REQUIRE(brightness(direct.beauty) > 0.02f);
    REQUIRE(brightness(ghosts) > 1.03f * brightness(direct.beauty));
    s.camera.spectral_lens = 0;
    auto fixed = render(s, IntegratorKind::Adaptive, 128, SamplerKind::Independent);
    float change = 0;
    for (size_t i = 0; i < fixed.beauty.pixel_count(); ++i)
        change += std::abs(direct.beauty.pixels()[i].luminance() - fixed.beauty.pixels()[i].luminance());
    REQUIRE(change > 0.001f);
}

TEST_CASE("Metal tracks analytic cloud genera with DDA and HG-Draine under physical sky", "[metal][volume]") {
    auto s = white_environment();
    auto& sky = s.lights[0];
    sky.type = LIGHT_PHYSICAL_SKY;
    // The independently tracked paths rarely hit a narrow solar disk together.
    // Broaden the disk at constant integrated solar irradiance to bound variance.
    constexpr float radius = 0.20f;
    const float ratio = std::sin(0.5f * 0.04f) / std::sin(0.5f * radius);
    const float scale = ratio * ratio;
    sky.dir_power = {0.6f, 0.8f, 0, radius};
    sky.radiance = {1000 * scale, 900 * scale, 800 * scale, 2.5f};
    sky.position_radius = {0.18f, 0.16f, 0.14f, 1};
    GpuMedium m{};
    m.type = MEDIUM_PROCEDURAL_CLOUDSCAPE;
    m.grid_idx = LU_INVALID_INDEX;
    m.bounds_min = {-2, -1.7f, 1, 1};
    m.bounds_max = {2, 2.3f, 5, 0};
    m.octaves = 17;
    m.cloud_params = {12, 0.8f, 0, 0.25f};
    m.sigma_a = {0.1f, 0.1f, 0.1f, 1};
    m.sigma_s = {1.4f, 1.4f, 1.4f, 1.5f};
    s.media = {m};
    s.global_medium_idx = 0;
    for (int genus = 0; genus < 4; ++genus) {
        CAPTURE(genus);
        s.media[0].cloud_params.z = float(genus);
        build_medium_macro_grid(s, 0, 11, 13, 9); // Non-cubic grid with nonzero offsets after the first pass.
        // Tighter GPU majorants change free-flight draws relative to the CPU.
        // Compare converged transport rather than relying on matched null events.
        auto clouds = compare_transport(s, IntegratorKind::Adaptive, 2048, 0.05f);
        REQUIRE(brightness(clouds) > 0);
    }
    s.volume_macro_majorants.pop_back();
    REQUIRE_FALSE(render_metal(s, RenderConfig{}));

    // The ninth cloud exceeds the fixed texture array and must use its own
    // analytic density and CPU macro grid, not a previous medium’s texture.
    s.media.assign(9, m);
    s.global_medium_idx = 8;
    s.media[8].cloud_params.z = 3;
    build_medium_macro_grid(s, 8, 11, 13, 9);
    const auto host_grid = s.volume_macro_majorants;
    auto overflow = compare_transport(s, IntegratorKind::Adaptive, 256, 0.05f);
    REQUIRE(brightness(overflow) > 0);
    REQUIRE(s.volume_macro_majorants == host_grid);
}

TEST_CASE("Metal dispersive glass and random-walk subsurface spheres preserve spectral transport", "[metal][sss]") {
    auto s = white_environment();
    s.has_spectral_features = true;
    s.materials = {material(MAT_DIELECTRIC, Color3f::white()), material(MAT_SUBSURFACE, {0.9f, 0.45f, 0.15f}),
                   material(MAT_ROUGH_DIELECTRIC, Color3f::white())};
    s.materials[0].sss_dispersion.w = s.materials[2].sss_dispersion.w = 12;
    s.materials[1].sss_dispersion = {0.16f, 0.08f, 0.05f, 0};
    s.materials[1].k_extra.w = 0.35f;
    for (uint32_t i = 0; i < 3; ++i) {
        auto pose = Mat4f::translate({1.35f * (float(i) - 1), 0, 3.8f}) * Mat4f::scale(Vec3f(0.61f));
        s.instances.push_back(instance(SHAPE_SPHERE, i, pose));
    }
    auto image = compare_transport(s, IntegratorKind::Adaptive, 96, 0.04f);
    auto wax = image.at(16, 10);
    REQUIRE(wax.r > 0.15f);
    REQUIRE(wax.r > 2 * wax.b);
    s.materials[0].sss_dispersion.w = s.materials[2].sss_dispersion.w = 0;
    auto clear = render(s, IntegratorKind::Adaptive, 96, SamplerKind::Independent);
    for (uint32_t start : {3u, 21u}) {
        float change = 0;
        for (uint32_t y = 6; y < 14; ++y)
            for (uint32_t x = start; x < start + 8; ++x)
                change += std::abs(image.at(x, y).luminance() - clear.beauty.at(x, y).luminance());
        REQUIRE(change > 0.001f);
    }
}

TEST_CASE("Single scattering agrees for global fog and endpoints enclosed by a fog box",
          "[metal][transport][volume][parity]") {
    auto input = parse_json(R"({
        "render":{"width":12,"height":12},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":26},
        "lights":[{"type":"point","position":[1,0,1],"power":[120,120,120]}],
        "media":{"fog":{"type":"homogeneous","sigma_a":[0.2,0.2,0.2],"sigma_s":[0.5,0.5,0.5],"g":0.3}},
        "materials":{"black":{"type":"diffuse","albedo":[0,0,0]},"boundary":{"type":"medium_boundary"}},
        "objects":[
            {"type":"rectangle","material":"black"},
            {"type":"cube","material":"boundary","interior_medium":"fog",
             "transform":{"translate":[0,0,1],"scale":[4,4,4]}}
        ]
    })");
    REQUIRE(input);
    auto scene = load_scene_from_json(*input, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.spp = 256;
    cfg.sampler = SamplerKind::Independent;
    cfg.max_depth = 2;
    cfg.integrator = IntegratorKind::BDPT;
    cfg.num_threads = 4;
    cfg.output_aovs = false;
    // Only one scattering event fits. Integrating power/(4 pi r^2) * sigma_s *
    // p_HG * exp(-sigma_t * (r + t)) over camera distance t and the raster gives 0.151779.
    SECTION("camera and light inside the box") {}
    SECTION("global fog") {
        REQUIRE(scene->instances.size() == 2);
        scene->instances.pop_back();
        scene->global_medium_idx = 0;
    }
    const auto cpu = render_cpu(AccelScene(*scene), cfg);
    const auto gpu = render_metal(*scene, cfg);
    if (!gpu) FAIL(gpu.error());
    const auto c = brightness(cpu.beauty), g = brightness(gpu->beauty);
    CAPTURE(c, g);
    CHECK(c == Catch::Approx(0.151779).epsilon(0.06));
    CHECK(g == Catch::Approx(0.151779).epsilon(0.06));
    CHECK(g == Catch::Approx(c).epsilon(0.06));
}

TEST_CASE("Metal nested wavefront caps only the larger path state", "[metal][unified][nested][wavefront]") {
    CHECK(mmlt::wavefront_capacity(1920 * 1080, false) == (1u << 20));
    CHECK(mmlt::wavefront_capacity(1920 * 1080, true) == (1u << 18));
    for (bool nested : {false, true})
        CHECK(mmlt::wavefront_capacity(127, nested) == 127);
}

TEST_CASE("Metal nested white furnace preserves rough reflection and bypasses tiny budgets",
          "[metal][unified][nested][furnace]") {
    auto scene = white_environment();
    scene.camera.width = scene.camera.height = 12;
    scene.camera.fov_y_rad = deg_to_rad(24);
    auto mirror = material(MAT_ROUGH_CONDUCTOR, Color3f(0.8f));
    mirror.eta = {}; // Use the supplied normal-incidence reflectance, not a complex IOR.
    mirror.roughness = 0.10f;
    scene.materials.push_back(mirror);
    scene.instances.push_back(
        instance(SHAPE_RECTANGLE, 0, Mat4f::translate({0, 0, 2}) * Mat4f::rotate_axis({0, 1, 0}, kPi)));
    scene.world_bounds = {{-1, -1, 1.99f}, {1, 1, 2.01f}};
    RenderConfig cfg;
    cfg.spp = 64;
    cfg.max_depth = 4;
    cfg.adaptive_threshold = 0;
    cfg.firefly_clamp = 0;
    REQUIRE(scene_eligible_for_nested_bidirectional(scene, cfg));
    AdaptiveStats stats;
    const auto image = render_witness(scene, cfg, &stats);
    CAPTURE(stats.spp_bdpt, stats.spp_mmlt, stats.b_tilde);
    CHECK(stats.spp_bdpt > 0);
    CHECK(stats.spp_mmlt > 0);
    CHECK(std::isfinite(stats.b_tilde));
    CHECK(stats.b_tilde > 0);
    CHECK(brightness(image.beauty) == Catch::Approx(0.8f).epsilon(0.05));

    cfg.spp = 1;
    const auto tiny = render_witness(scene, cfg, &stats);
    CHECK(stats.spp_bdpt == 0);
    CHECK(stats.spp_mmlt == 0);
    CHECK(stats.b_tilde == 0);
    CHECK(stats.total_samples == tiny.beauty.pixel_count());
    CHECK(brightness(tiny.beauty) == Catch::Approx(0.8f).epsilon(0.05));
}

TEST_CASE("Metal empty nested pilot returns to fast wavefront", "[metal][unified][nested]") {
    auto scene = white_environment();
    scene.camera.width = scene.camera.height = 12;
    auto mirror = material(MAT_ROUGH_CONDUCTOR, Color3f(0.8f));
    mirror.roughness = 0.10f;
    scene.materials.push_back(mirror);
    // A glossy object behind the pinhole passes the static test but has no valid cut.
    scene.instances.push_back(instance(SHAPE_RECTANGLE, 0, Mat4f::translate({0, 0, -2})));
    scene.world_bounds = {{-1, -1, -2.01f}, {1, 1, -1.99f}};
    RenderConfig cfg;
    cfg.spp = 8;
    cfg.max_depth = 3;
    REQUIRE(scene_eligible_for_nested_bidirectional(scene, cfg));
    AdaptiveStats stats;
    const auto image = render_witness(scene, cfg, &stats);
    CHECK(stats.spp_bdpt == 0);
    CHECK(stats.spp_mmlt == 0);
    CHECK(stats.avg_spp == cfg.spp);
    CHECK(brightness(image.beauty) == Catch::Approx(1.0f));
    scene.materials.front().type = MAT_DIFFUSE;
    CHECK_FALSE(scene_eligible_for_nested_bidirectional(scene, cfg));
    const auto diffuse = render_witness(scene, cfg, &stats);
    CHECK(stats.spp_bdpt == 0);
    CHECK(stats.spp_mmlt == 0);
    CHECK(brightness(diffuse.beauty) == Catch::Approx(1.0f));
}

TEST_CASE("Metal Hybrid bypasses MMLT for a constant environment", "[metal][hybrid]") {
    auto scene = white_environment();
    scene.lights.front().radiance = {1, 2, 4, 1};
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Hybrid;
    cfg.spp = 7;
    cfg.max_depth = 4;
    cfg.output_aovs = false;
    SECTION("no specular materials") {}
    SECTION("a specular material exists but the hard pilot has no contributing paths") {
        scene.materials.push_back(material(MAT_DIELECTRIC, Color3f::white()));
        cfg.mlt_bootstrap = 37;
    }
    AdaptiveStats stats;
    auto image = render_metal(scene, cfg, &stats);
    if (!image) FAIL(image.error());
    CHECK(stats.spp_smooth == cfg.spp);
    CHECK(stats.spp_hard == 0);
    CHECK(stats.hard_energy == 0);
    REQUIRE(image->beauty.pixel_count() == size_t(scene.camera.width) * scene.camera.height);
    CHECK(std::ranges::all_of(image->beauty.pixels(), [](Color3f c) {
        return std::abs(c.r - 1) < 1e-5f && std::abs(c.g - 2) < 1e-5f && std::abs(c.b - 4) < 1e-5f;
    }));
}

TEST_CASE("Metal MMLT conserves constant RGB radiance over uneven chains", "[metal][mlt]") {
    auto scene = white_environment();
    scene.camera.width = 7;
    scene.camera.height = 5;
    scene.lights.front().radiance = {1, 2, 4, 1};
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::MMLT;
    cfg.spp = 3;
    cfg.max_depth = 1;
    cfg.mlt_bootstrap = 13;
    cfg.mlt_chains = 16;
    cfg.output_aovs = false;
    auto image = render_metal(scene, cfg);
    if (!image) FAIL(image.error());
    CHECK(image->albedo.empty());
    CHECK(image->normal.empty());
    REQUIRE(image->beauty.pixel_count() == 35);
    Color3f total;
    for (auto c : image->beauty.pixels())
        total += c;
    CHECK(total.r == Catch::Approx(35).epsilon(1e-5));
    CHECK(total.g == Catch::Approx(70).epsilon(1e-5));
    CHECK(total.b == Catch::Approx(140).epsilon(1e-5));
}

TEST_CASE("Metal and CPU MMLT agree on Cornell glass and indirect color", "[metal][mlt][parity]") {
    auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/cornell_box.json");
    REQUIRE(scene);
    scene->camera.width = scene->camera.height = 32;
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::MMLT;
    cfg.spp = 128;
    cfg.max_depth = 6;
    cfg.mlt_bootstrap = 32768;
    cfg.mlt_chains = 256;
    cfg.num_threads = 4;
    const auto cpu = render_cpu(AccelScene(*scene), cfg);
    const auto gpu = render_metal(*scene, cfg);
    if (!gpu) FAIL(gpu.error());
    auto mean = [](const AovBuffers& image) {
        REQUIRE(image.beauty.pixel_count() == 32 * 32);
        REQUIRE(image.albedo.pixel_count() == image.beauty.pixel_count());
        REQUIRE(image.normal.pixel_count() == image.beauty.pixel_count());
        CHECK(image.albedo.at(16, 16).r == Catch::Approx(0.73f).margin(0.001f));
        CHECK(image.normal.at(16, 16).b == Catch::Approx(1.0f).margin(0.001f));
        Color3f sum;
        for (auto c : image.beauty.pixels()) {
            REQUIRE(c.is_finite());
            sum += c;
        }
        return sum / float(image.beauty.pixel_count());
    };
    auto c = mean(cpu), g = mean(*gpu);
    REQUIRE(c.luminance() > 0.1f);
    for (int i = 0; i < 3; ++i)
        CHECK(g[i] == Catch::Approx(c[i]).epsilon(0.10));
}

TEST_CASE("Metal P04 fold conserves flux and reduces per-pixel variance", "[metal][transport][m06][p04]") {
    lucent::test::check_p04_fold(render_witness);
}

TEST_CASE("Metal M06 recovers above-water pinhole SDS and deferred chromatic floor light",
          "[metal][transport][sds][m06]") {
    auto scene = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/test_above_water_sds.json");
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.spp = 32;
    cfg.max_depth = 5;
    cfg.num_threads = 4;
    cfg.sampler = SamplerKind::Independent;
    cfg.integrator = IntegratorKind::Adaptive;
    auto compare = [&](bool dispersive) {
        const auto cpu = render_cpu(AccelScene(*scene), cfg);
        const auto gpu = render_metal(*scene, cfg);
        if (!gpu) FAIL(gpu.error());
        float peak_cpu = 0, peak_gpu = 0, sep_cpu = 0, sep_gpu = 0;
        double total_cpu = 0, total_gpu = 0, delta = 0;
        for (size_t i = 0; i < cpu.beauty.pixel_count(); ++i) {
            const auto a = cpu.beauty.pixels()[i], b = gpu->beauty.pixels()[i];
            peak_cpu = std::max(peak_cpu, a.r);
            peak_gpu = std::max(peak_gpu, b.r);
            sep_cpu = std::max(sep_cpu, std::abs(a.r - a.b));
            sep_gpu = std::max(sep_gpu, std::abs(b.r - b.b));
            total_cpu += a.r;
            total_gpu += b.r;
            delta += std::abs(a.r - b.r);
        }
        CAPTURE(total_cpu, total_gpu, peak_cpu, peak_gpu, sep_cpu, sep_gpu, delta / total_cpu);
        CHECK(total_gpu == Catch::Approx(total_cpu).epsilon(0.02));
        if (!dispersive) {
            CHECK(peak_cpu > 1);
            CHECK(peak_gpu > 1);
            CHECK(delta / total_cpu < 0.02);
            CHECK(sep_cpu == 0);
            CHECK(sep_gpu == 0);
        } else {
            CHECK(sep_cpu > 0.1f);
            CHECK(sep_gpu > 0.1f);
        }
    };
    SECTION("pinhole BDPT and MMLT have no directional SDS strategy") {
        for (auto kind : {IntegratorKind::BDPT, IntegratorKind::MMLT}) {
            cfg.integrator = kind;
            const auto control = render_metal(*scene, cfg);
            REQUIRE(control);
            CAPTURE(kind);
            CHECK(std::ranges::all_of(control->beauty.pixels(), [](auto c) { return c.is_black(); }));
        }
    }
    SECTION("light and camera cross the interface") { compare(false); }
    SECTION("only the shadow ray activates dispersion") {
        scene->camera.camera_to_world = to_gpu_mat4(Mat4f::look_at({0, 0.65f, 0}, {0, 0, 0}, {0, 0, 1}));
        auto& water = scene->materials[scene->instances[scene->m06_nodes.front().instance_idx].material_idx];
        water.eta.x = 1.5f;
        water.sss_dispersion.w = 18;
        scene->has_spectral_features = true;
        cfg.max_depth = 2;
        compare(true);
    }
}

} // namespace

TEST_CASE("CPU vs Apple Metal numerical parity on Cornell Box", "[metal][parity]") {
    auto loaded = load_scene_file(std::filesystem::path(LUCENT_ASSET_DIR) / "../scenes/cornell_box.json");
    REQUIRE(loaded.has_value());
    CompiledScene scene = std::move(*loaded);
    scene.camera.width = 96;
    scene.camera.height = 96;

    RenderConfig cfg{};
    cfg.spp = 64;
    cfg.max_depth = 6;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.sampler = SamplerKind::Independent;
    cfg.output_aovs = true;

    AccelScene accel(scene);
    AovBuffers cpu = render_cpu(accel, cfg);
    auto gpu_res = render_metal(scene, cfg);
    REQUIRE(gpu_res.has_value());
    const AovBuffers& gpu = *gpu_res;

    double cpu_sum = 0.0, gpu_sum = 0.0, mae = 0.0;
    const size_t n = cpu.beauty.pixel_count();
    REQUIRE(n == gpu.beauty.pixel_count());
    for (size_t i = 0; i < n; ++i) {
        const Color3f& c = cpu.beauty.pixels()[i];
        const Color3f& g = gpu.beauty.pixels()[i];
        REQUIRE(c.is_finite());
        REQUIRE(g.is_finite());
        cpu_sum += static_cast<double>(c.luminance());
        gpu_sum += static_cast<double>(g.luminance());
        mae += (std::abs(c.r - g.r) + std::abs(c.g - g.g) + std::abs(c.b - g.b)) / 3.0;
    }
    double cpu_mean = cpu_sum / static_cast<double>(n);
    double gpu_mean = gpu_sum / static_cast<double>(n);
    double mean_abs_err = mae / static_cast<double>(n);
    REQUIRE(cpu_mean > 0.1);
    REQUIRE(gpu_mean == Catch::Approx(cpu_mean).epsilon(0.05));
    REQUIRE(mean_abs_err < 0.08);
}

TEST_CASE("Apple Metal BDPT and LightTracer match CPU BDPT on Cornell Box, Bokeh (s=1,t=1), and Caustics",
          "[metal][bdpt][parity][wf-bdpt]") {
    if (!is_metal_available()) SKIP("Metal unavailable");
    using Catch::Approx;
    auto mean_luma = [](const AovBuffers& img) {
        double sum = 0.0;
        for (const auto& c : img.beauty.pixels()) {
            REQUIRE(c.is_finite());
            REQUIRE(std::min({c.r, c.g, c.b}) >= 0.0f);
            sum += c.luminance();
        }
        return sum / img.beauty.pixel_count();
    };
    // 1. Mini Cornell Box: full (s, t) indirect transport + AOVs
    {
        auto j = parse_json(R"({
            "render": {"width": 24, "height": 24},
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
                {"type":"rectangle", "material":"lamp", "transform":{"translate":[0,1.99,0], "rotate_deg":[90,0,0], "scale":[0.4,0.4,1]}}
            ]
        })");
        REQUIRE(j);
        auto scene = load_scene_from_json(*j, {});
        REQUIRE(scene);
        AccelScene accel(*scene);
        RenderConfig cfg;
        cfg.sampler = SamplerKind::Independent;
        cfg.spp = 128;
        cfg.max_depth = 5;
        cfg.num_threads = 4;
        cfg.integrator = IntegratorKind::BDPT;
        auto cpu_bdpt = render_bdpt_cpu(accel, cfg, false);
        auto gpu_bdpt = render_metal(*scene, cfg);
        REQUIRE(gpu_bdpt);
        cfg.integrator = IntegratorKind::LightTracer;
        auto gpu_lt = render_metal(*scene, cfg);
        REQUIRE(gpu_lt);
        double c = mean_luma(cpu_bdpt), g = mean_luma(*gpu_bdpt), lt = mean_luma(*gpu_lt);
        CAPTURE(c, g, lt);
        REQUIRE(c > 0.1);
        CHECK(g == Approx(c).epsilon(0.05));
        CHECK(lt == Approx(c).epsilon(0.07));
        CHECK(gpu_bdpt->albedo.at(12, 12).luminance() == Approx(0.7).margin(0.01));
    }
    // 2. Nikon Noct 17-element lens direct bokeh (s=1,t=1) + Elliptical Exit Pupil MIS
    {
        auto j = parse_json(R"({
            "render": {"width": 16, "height": 16, "max_depth": 2},
            "camera": {"type":"realistic","preset":"nikkor_z_58_noct","sensor_width":36,"eye":[0,0,-0.8],"target":[0,0,0],"focus_distance":0.8,"f_number":0.95,"aperture_blades":11},
            "materials": {"lamp": {"type": "emissive"}},
            "objects": [{"type": "sphere", "material": "lamp", "transform": {"translate": [0, 0, 1.4], "scale": 0.12}, "emission": [80, 40, 15]}]
        })");
        REQUIRE(j);
        auto scene = load_scene_from_json(*j, {});
        REQUIRE(scene);
        AccelScene accel(*scene);
        RenderConfig cfg;
        cfg.sampler = SamplerKind::Independent;
        cfg.spp = 256;
        cfg.max_depth = 2;
        cfg.num_threads = 4;
        cfg.output_aovs = false;
        cfg.integrator = IntegratorKind::BDPT;
        auto cpu_bdpt = render_bdpt_cpu(accel, cfg, false);
        auto gpu_bdpt = render_metal(*scene, cfg);
        REQUIRE(gpu_bdpt);
        cfg.integrator = IntegratorKind::LightTracer;
        auto gpu_lt = render_metal(*scene, cfg);
        REQUIRE(gpu_lt);
        double c = mean_luma(cpu_bdpt), g = mean_luma(*gpu_bdpt), lt = mean_luma(*gpu_lt);
        CAPTURE(c, g, lt);
        REQUIRE(c > 0.5);
        CHECK(g == Approx(c).epsilon(0.04));
        CHECK(lt == Approx(c).epsilon(0.04));
    }
    // 3. Refractive dispersive glass sphere caustic (s>=2, t=1) + Cauchy dispersion
    {
        auto j = parse_json(R"({
            "render": {"width": 24, "height": 24, "max_depth": 6},
            "camera": {"eye": [0,1.2,2.2], "target": [0,0.3,0], "fov": 42},
            "materials": {
                "floor": {"type": "diffuse", "albedo": [0.8,0.8,0.8]},
                "glass": {"type": "dielectric", "ior": 1.52, "abbe_vd": 28, "albedo": [1,1,1]}
            },
            "lights": [{"type": "point", "position": [0, 2.2, 0], "power": [45, 45, 45]}],
            "objects": [
                {"type":"rectangle", "material":"floor", "transform":{"scale":[3,3,1], "rotate_deg":[-90,0,0]}},
                {"type":"sphere", "material":"glass", "transform":{"translate":[0,0.5,0], "scale":0.45}}
            ]
        })");
        REQUIRE(j);
        auto scene = load_scene_from_json(*j, {});
        REQUIRE(scene);
        AccelScene accel(*scene);
        RenderConfig cfg;
        cfg.sampler = SamplerKind::Independent;
        cfg.spp = 128;
        cfg.max_depth = 6;
        cfg.num_threads = 4;
        cfg.output_aovs = false;
        cfg.integrator = IntegratorKind::BDPT;
        auto cpu_bdpt = render_bdpt_cpu(accel, cfg, false);
        auto gpu_bdpt = render_metal(*scene, cfg);
        REQUIRE(gpu_bdpt);
        double c = mean_luma(cpu_bdpt), g = mean_luma(*gpu_bdpt);
        CAPTURE(c, g);
        REQUIRE(c > 0.05);
        CHECK(g == Approx(c).epsilon(0.06));
    }
}

TEST_CASE("Metal wavefront per-pixel adaptive sampling", "[metal][adaptive]") {
    if (!is_metal_available()) SKIP("Metal unavailable");
    auto j = parse_json(R"({
        "render": {"width": 32, "height": 24, "max_depth": 4},
        "camera": {"eye": [0, 0.5, 2.5], "target": [0, 0.5, 0], "fov": 45},
        "environment": {"type": "constant", "color": [0.7, 0.75, 0.8]},
        "materials": {"mat": {"type": "diffuse", "albedo": [0.6, 0.4, 0.3]}},
        "objects": [{"type": "sphere", "material": "mat", "transform": {"translate": [0, 0.5, 0], "scale": 0.45}}]
    })");
    REQUIRE(j);
    auto scene = load_scene_from_json(*j, {});
    REQUIRE(scene);
    RenderConfig uniform_cfg;
    uniform_cfg.max_depth = 4;
    uniform_cfg.sampler = SamplerKind::Halton;
    uniform_cfg.integrator = IntegratorKind::Adaptive;
    SECTION("One sample per pixel is invariant to the convergence threshold") {
        uniform_cfg.spp = 1;
        const auto uniform = render_metal(*scene, uniform_cfg);
        REQUIRE(uniform);
        REQUIRE(brightness(uniform->beauty) > 0);
        auto adaptive_cfg = uniform_cfg;
        adaptive_cfg.adaptive_threshold = 0.05f;
        AdaptiveStats stats;
        const auto adaptive = render_metal(*scene, adaptive_cfg, &stats);
        REQUIRE(adaptive);
        CHECK(stats.total_samples == 32 * 24);
        CHECK(stats.avg_spp == 1);
        const auto equal_rgb = [](Color3f a, Color3f b) { return a.r == b.r && a.g == b.g && a.b == b.b; };
        CHECK(std::ranges::equal(adaptive->beauty.pixels(), uniform->beauty.pixels(), equal_rgb));
        CHECK(std::ranges::equal(adaptive->albedo.pixels(), uniform->albedo.pixels(), equal_rgb));
        CHECK(std::ranges::equal(adaptive->normal.pixels(), uniform->normal.pixels(), equal_rgb));
    }

    SECTION("Flat pixels converge before the full sample budget") {
        uniform_cfg.spp = 128;
        AdaptiveStats uniform_stats{};
        auto gpu_uniform = render_metal(*scene, uniform_cfg, &uniform_stats);
        REQUIRE(gpu_uniform);
        CHECK(uniform_stats.total_samples == uint64_t(32) * 24 * 128);
        CHECK(uniform_stats.avg_spp == Catch::Approx(128.0));

        RenderConfig adap_cfg = uniform_cfg;
        adap_cfg.adaptive_threshold = 0.05f;
        adap_cfg.adaptive_min_spp = 16;
        adap_cfg.adaptive_check_interval = 8;
        AdaptiveStats gpu_stats{}, cpu_stats{};
        auto gpu_adap = render_metal(*scene, adap_cfg, &gpu_stats);
        REQUIRE(gpu_adap);
        const AccelScene accel(*scene);
        auto cpu_adap = render_cpu(accel, adap_cfg, &cpu_stats);
        CAPTURE(gpu_stats.avg_spp, cpu_stats.avg_spp, gpu_stats.total_samples);
        CHECK(gpu_stats.total_samples < uniform_stats.total_samples / 2);
        CHECK(gpu_stats.avg_spp < 64.0);
        const double u_luma = brightness(gpu_uniform->beauty);
        const double g_luma = brightness(gpu_adap->beauty);
        const double c_luma = brightness(cpu_adap.beauty);
        REQUIRE(u_luma > 0);
        CAPTURE(u_luma, g_luma, c_luma);
        CHECK(g_luma == Catch::Approx(u_luma).epsilon(0.03));
        CHECK(g_luma == Catch::Approx(c_luma).epsilon(0.03));
    }
}

TEST_CASE("Metal SDF with procedural hair and >16-node trees match CPU", "[metal][sdf][hair]") {
    if (!is_metal_available()) SKIP("Metal unavailable");
    auto j = parse_json(R"({
        "render": {"width": 24, "height": 16, "max_depth": 4},
        "camera": {"eye": [0, 0.2, 2.2], "target": [0, 0.0, 0], "fov": 42},
        "environment": {"type": "constant", "radiance": [0.8, 0.8, 0.8]},
        "materials": {
            "gold": {"type": "diffuse", "albedo": [0.85, 0.65, 0.25]},
            "fur": {"type": "hair", "albedo": [0.75, 0.5, 0.2], "beta_m": 0.3, "beta_n": 0.35, "alpha_deg": 2.0}
        },
        "objects": [
            {"type": "sdf", "material": "gold", "bounds_min": [-1.2, -1.2, -1.2], "bounds_max": [1.2, 1.2, 1.2],
             "transform": {"translate": [-0.35, 0, 0], "scale": 0.4},
             "tree": {"op": "smooth_union", "k": 0.2,
                      "left": {"op": "torus", "major": 0.6, "minor": 0.2},
                      "right": {"op": "box", "half_extents": [0.2, 0.2, 0.6]}}},
            {"type": "hair", "material": "fur",
             "curves": [{"p": [[0.25, -0.3, 0], [0.3, -0.1, 0.05], [0.35, 0.1, -0.05], [0.4, 0.3, 0]], "r0": 0.04, "r1": 0.01}]}
        ]
    })");
    REQUIRE(j);
    auto scene = load_scene_from_json(*j, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.spp = 1;
    cfg.max_depth = 4;
    cfg.output_aovs = false;
    cfg.integrator = IntegratorKind::Normals;
    auto cpu_norm = render_cpu(AccelScene(*scene), cfg);
    auto gpu_norm = render_metal(*scene, cfg);
    REQUIRE(gpu_norm);
    CHECK(brightness(gpu_norm->beauty) == Catch::Approx(brightness(cpu_norm.beauty)).epsilon(0.05));

    cfg.integrator = IntegratorKind::BDPT;
    cfg.spp = 8;
    cfg.sampler = SamplerKind::Independent;
    auto cpu_bdpt = render_bdpt_cpu(AccelScene(*scene), cfg, false);
    auto gpu_bdpt = render_metal(*scene, cfg);
    REQUIRE(gpu_bdpt);
    CHECK(brightness(gpu_bdpt->beauty) == Catch::Approx(brightness(cpu_bdpt.beauty)).epsilon(0.08));

    // Exercise the >16-node SDF specialization (kHasLargeSdf).
    CompiledScene large = white_environment();
    large.camera.width = 24;
    large.camera.height = 16;
    large.materials.push_back(material(MAT_DIFFUSE, {0.7f, 0.5f, 0.3f}));
    large.sdf_nodes.push_back({SDF_SPHERE, -1, -1, 0, {-0.45f, 0, 0, 0.25f}, {}});
    for (int i = 1; i < 10; ++i) {
        const float x = -0.45f + 0.1f * float(i);
        const int leaf = int(large.sdf_nodes.size());
        large.sdf_nodes.push_back({SDF_SPHERE, -1, -1, 0, {x, 0, 0, 0.25f}, {}});
        large.sdf_nodes.push_back({SDF_UNION, leaf - 1, leaf, 0, {}, {}});
    }
    REQUIRE(large.sdf_nodes.size() == 19);
    large.sdf_objects.push_back({0, 19, 18, 96, {-1, -1, -1, 0}, {1, 1, 1, 0}});
    large.instances.push_back(instance(SHAPE_SDF, 0, Mat4f::translate({0, 0, 2.0f})));
    cfg.integrator = IntegratorKind::Normals;
    cfg.spp = 1;
    auto cpu_large = render_cpu(AccelScene(large), cfg);
    auto gpu_large = render_metal(large, cfg);
    REQUIRE(gpu_large);
    REQUIRE(brightness(gpu_large->beauty) > 0.05);
    CHECK(brightness(gpu_large->beauty) == Catch::Approx(brightness(cpu_large.beauty)).epsilon(0.03));
}
#endif
