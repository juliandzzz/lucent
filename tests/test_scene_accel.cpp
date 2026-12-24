#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/accel/accel.hpp>
#include <lucent/core/warp.hpp>
#include <chrono>

#include <fstream>

namespace {
using namespace lucent;
using Catch::Approx;
const std::filesystem::path assets = LUCENT_ASSET_DIR;

CompiledScene scene_from(std::string_view text) {
    auto json = parse_json(text);
    if (!json) FAIL(json.error());
    auto result = load_scene_from_json(*json, assets);
    if (!result) FAIL(result.error());
    return std::move(*result);
}

TEST_CASE("Binary PLY loader reads binary little-endian meshes", "[scene]") {
    struct TempFile {
        std::filesystem::path path;
        ~TempFile() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    };
    auto mesh = make_uv_sphere_mesh(16, 10);
    const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    TempFile f{std::filesystem::temp_directory_path() / ("lucent-bin-ply-" + stamp + ".ply")};
    {
        std::ofstream out(f.path, std::ios::binary);
        const size_t n_verts = mesh.vertices.size();
        const size_t n_faces = mesh.indices.size() / 3;
        out << "ply\nformat binary_little_endian 1.0\nelement vertex " << n_verts << "\n"
            << "property float x\nproperty float y\nproperty float z\n"
            << "property float nx\nproperty float ny\nproperty float nz\n"
            << "property float s\nproperty float t\n"
            << "element face " << n_faces << "\nproperty list uchar int vertex_indices\nend_header\n";
        for (const auto& v : mesh.vertices) {
            const float rec[8] = {v.pos_u.x,    v.pos_u.y,    v.pos_u.z, v.normal_v.x,
                                  v.normal_v.y, v.normal_v.z, v.pos_u.w, v.normal_v.w};
            out.write(reinterpret_cast<const char*>(rec), sizeof(rec));
        }
        for (size_t i = 0; i < mesh.indices.size(); i += 3) {
            const uint8_t cnt = 3;
            const int32_t idx[3] = {static_cast<int32_t>(mesh.indices[i]), static_cast<int32_t>(mesh.indices[i + 1]),
                                    static_cast<int32_t>(mesh.indices[i + 2])};
            out.write(reinterpret_cast<const char*>(&cnt), 1);
            out.write(reinterpret_cast<const char*>(idx), sizeof(idx));
        }
    }
    auto loaded = load_ply_mesh(f.path);
    REQUIRE(loaded);
    CHECK(loaded->vertices.size() == mesh.vertices.size());
    CHECK(loaded->indices.size() == mesh.indices.size());
    CHECK_FALSE(loaded->bounds.is_empty());
    CHECK(length(from_gpu_vec3(loaded->vertices.front().normal_v)) == Approx(1));
}

TEST_CASE("Polygon readers triangulate faces and smooth missing normals", "[scene]") {
    struct Fixture {
        std::filesystem::path path;
        ~Fixture() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    };
    auto base = std::filesystem::temp_directory_path();
    Fixture f{base / ("lucent-mesh-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};
    std::ofstream(f.path) << R"(ply
format ascii 1.0
element vertex 4
property uchar red
property float texture_v
property double x
property float z
property float y
property float texture_u
element face 1
property list uchar int vertex_indices
end_header
255 0 0 0 0 0
255 0 1 0 0 1
255 1 1 0 1 1
255 1 0 0 1 0
4 0 1 2 3
)";
    auto ply = load_ply_mesh(f.path);
    REQUIRE(ply);
    CHECK(ply->indices.size() == 6);
    CHECK(ply->vertices[2].pos_u.w == 1);
    CHECK(ply->vertices[2].normal_v.w == 0); // V flipped from bottom-left PLY space
    CHECK(ply->vertices[2].normal_v.z == 1);
    std::ofstream(f.path) << R"(v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vn 0 0 1
vt 1 1
f 1 -3/1 -2//1 -1/-1/-1
)";
    auto obj = load_obj_mesh(f.path);
    REQUIRE(obj);
    CHECK(obj->indices.size() == 6);
    CHECK(obj->vertices[1].normal_v.w == 0); // V flipped from bottom-left OBJ space
    for (const auto& v : obj->vertices)
        CHECK(v.normal_v.z == 1);
    std::ofstream(f.path) << "v 0 0 0\nf 0 1 2\n";
    CHECK_FALSE(load_obj_mesh(f.path));
    std::ofstream(f.path) << R"({ /* scene file */ "render":{"height":37,}, "objects":[{"type":"sphere"}] })";
    auto scene = load_scene_file(f.path);
    REQUIRE(scene);
    CHECK(scene->camera.height == 37);
    CHECK(scene->instances.size() == 1);
}

TEST_CASE("Generated primitives have outward winding and no collapsed triangles", "[scene]") {
    for (auto& m : {make_unit_cube_mesh(), make_uv_sphere_mesh(12, 6)}) {
        auto p = [&](size_t i) { return from_gpu_vec3(m.vertices[m.indices[i]].pos_u); };
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3f n = cross(p(i + 1) - p(i), p(i + 2) - p(i));
            CHECK(dot(n, p(i)) > 0);
        }
    }
}

TEST_CASE("Scene compiler resolves assets, JSONC defaults, and distribution tables", "[scene]") {
    struct TempDir {
        std::filesystem::path path;
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };
    const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    TempDir dir{std::filesystem::temp_directory_path() / ("lucent-scene-assets-" + stamp)};
    std::filesystem::create_directories(dir.path / "textures");
    Image tex(23, 25);
    for (uint32_t y = 0; y < 25; ++y) {
        for (uint32_t x = 0; x < 23; ++x) {
            tex.at(x, y) = Color3f{(x + 1.0f) / 23.0f, (y + 1.0f) / 25.0f, 0.5f};
        }
    }
    REQUIRE(tex.save_png(dir.path / "textures/env_fixture.png"));
    auto parsed = parse_json(R"({
        // Resolve relative image paths against the supplied asset directory.
        "render":{"width":64,"spp":12,"integrator":"bdpt"},
        "camera":{"type":"thinlens","width":32,"aperture_radius":0.01,"bokeh_texture":"map"},
        "textures":{"map":{"type":"normal","linear":false,"file":"textures/env_fixture.png"}},
        "lights":[{"type":"point","power":[5,5,5]}],
        "environment":{"type":"envmap","texture":"map","scale":2},
    })");
    REQUIRE(parsed);
    auto compiled = load_scene_from_json(*parsed, dir.path);
    REQUIRE(compiled);
    const auto& s = *compiled;
    REQUIRE(s.camera.width == 32);
    CHECK(s.default_spp == 12);
    CHECK(s.default_integrator == "bdpt");
    CHECK(s.textures[0].is_linear == 1);
    CHECK(s.bokeh_cond_cdf.size() == 25 * 24);
    CHECK(s.bokeh_marginal_cdf.size() == 26);
    CHECK(s.env_marginal_cdf.back() == 1);
    CHECK(s.env_cond_cdf.size() == 25 * 24);
    CHECK(s.env_pdf_table.size() == 23 * 25);
    const auto& env = s.lights[s.env_light_idx];
    REQUIRE(env.selection_prob > 0);
    CHECK(env.selection_prob < 1);
    auto d = sample_light_direct(s, {}, 1, {0.32f, 0.42f});
    CHECK(d.pdf == Approx(env.selection_prob * eval_envmap_pdf(s, d.wi)));
    CHECK(d.pdf == Approx(eval_light_direct_pdf(s, d.light_idx, {}, d.light_pos, {}, d.wi)));
    CHECK(d.radiance.luminance() > 0);
    CHECK(d.weight.luminance() * d.pdf == Approx(d.radiance.luminance()));
    auto a = scene_from(R"({"camera":{"type":"realistic","preset":"double_gauss","focus_distance":2}})");
    auto b = scene_from(R"({"camera":{"type":"realistic","preset":"double_gauss","focus_distance":20}})");
    REQUIRE(a.lens_elements.size() == 11);
    CHECK(a.lens_elements.back().thickness > b.lens_elements.back().thickness);
    auto bad = parse_json(R"({"objects":[{"type":"cube","material":"missing"}]})");
    REQUIRE(bad);
    CHECK_FALSE(load_scene_from_json(*bad, assets));
}

TEST_CASE("Scene compiler validates split denoising controls", "[scene]") {
    const auto defaults = scene_from("{}");
    CHECK_FALSE(defaults.default_postprocess.denoise_rse_adaptive);
    CHECK(defaults.default_postprocess.denoise_specular_blend == 1.0f);
    CHECK(defaults.default_postprocess.denoise_caustic_blend == 1.0f);
    CHECK(defaults.default_postprocess.denoise_subsurface_blend == 1.0f);

    const auto custom = scene_from(R"({"postprocess": {
        "denoise_rse_adaptive": true, "denoise_specular_blend": 0, "denoise_caustic_blend": 0.5,
        "denoise_subsurface_blend": 0.4
    }})");
    CHECK(custom.default_postprocess.denoise_rse_adaptive);
    CHECK(custom.default_postprocess.denoise_specular_blend == 0);
    CHECK(custom.default_postprocess.denoise_caustic_blend == 0.5f);
    CHECK(custom.default_postprocess.denoise_subsurface_blend == 0.4f);

    for (auto text :
         {R"({"postprocess":{"denoise_caustic_blend":-0.01}})", R"({"postprocess":{"denoise_caustic_blend":1.01}})",
          R"({"postprocess":{"denoise_caustic_blend":false}})", R"({"postprocess":{"denoise_specular_blend":1.01}})",
          R"({"postprocess":{"denoise_subsurface_blend":-0.01}})",
          R"({"postprocess":{"denoise_subsurface_blend":1.01}})",
          R"({"postprocess":{"denoise_subsurface_blend":false}})", R"({"postprocess":{"denoise_rse_adaptive":1}})"}) {
        CAPTURE(text);
        auto json = parse_json(text);
        REQUIRE(json);
        CHECK_FALSE(load_scene_from_json(*json, assets));
    }
}

TEST_CASE("Bilinear texels wrap negative UV fractions and honor border taps", "[scene]") {
    CompiledScene s;
    auto& t = s.textures.emplace_back();
    t.type = TEX_IMAGE;
    t.scale_u = t.scale_v = 1;
    t.width = t.height = 2;
    s.texture_pixels = {{0, 0, 0, 1}, {1, 0, 0, 1}, {2, 0, 0, 1}, {3, 0, 0, 1}};
    auto r = [&](float u, float v) { return eval_texture(s, 0, {u, v}).r; };
    CHECK(r(0.5f, 0.5f) == 1.5f);
    CHECK(r(-0.25f, 0.25f) == 1);
    CHECK(r(-0.125f, 0.25f) == 0.75f);
    CHECK(r(1.125f, 0.25f) == 0.25f);
    t.border_mode = BORDER_CLAMP;
    CHECK(r(3, -2) == 1);
    t.border_mode = BORDER_ZERO;
    CHECK(r(1, 0.25f) == 0.5f);
    CHECK(r(2, 0.25f) == 0);
    t.type = TEX_CHECKERBOARD;
    t.color1.x = 1;
    CHECK(r(-0.01f, 0.1f) == 1);
    CHECK(r(-0.01f, -0.01f) == 0);
}

TEST_CASE("Solid-angle emitters reproduce analytic PDF and selected geometry", "[scene][accel]") {
    auto s = scene_from(R"({"objects":[{"type":"rectangle","emission":[1,1,1]}]})");
    auto test = [&](Vec3f ref, float expected) {
        AccelScene accel(s);
        for (int i = 0; i < 17; ++i) {
            auto d = sample_light_direct(s, ref, 0.2f, {(i + 0.5f) / 17, 0.4f});
            REQUIRE(d.pdf == Approx(expected).epsilon(2e-5));
            auto h = accel.intersect({ref, d.wi});
            REQUIRE(h.valid());
            CHECK(h.t == Approx(d.distance).margin(2e-5));
            CHECK(eval_light_direct_pdf(s, d.light_idx, ref, h.position, h.geom_normal, d.wi) == Approx(d.pdf));
        }
    };
    test({0, 0, 1}, 3 * kInv2Pi);
    auto d = sample_light_direct(s, {0, 0, 1}, 0, {0.5f, 0.5f});
    CHECK(length(d.light_pos) < 1e-5f);
    s = scene_from(R"({"objects":[{"type":"sphere","emission":[1,2,3]}]})");
    test({0, 0, 2}, kInv2Pi / (1 - std::sqrt(0.75f)));
    test({0, 0, 0.5f}, kInv4Pi);
    s = scene_from(R"({"objects":[{"type":"cube","emission":[1,2,3],"transform":{"scale":[1,2,3]}}]})");
    REQUIRE(s.mesh_light_cdfs.size() == 13);
    CHECK(s.mesh_light_cdfs.back() == 1);
    CHECK(s.lights[0].area == Approx(22));
    auto e = sample_light_emission(s, 0, {0.5f, 0.8f}, {0.5f, 0.5f});
    CHECK(e.pdf_pos == Approx(1.f / 22));
    CHECK(e.pdf_dir == Approx(kInvPi));
    CHECK(dot(e.light_normal, e.ray.dir) == Approx(1));
    auto sample = sample_light_direct(s, {4, 5, 6}, 0, {0.6f, 0.8f});
    CHECK(sample.pdf ==
          Approx(eval_light_direct_pdf(s, 0, {4, 5, 6}, sample.light_pos, sample.light_normal, sample.wi)));
}

TEST_CASE("SAH handles invalid centroids and degenerate ranges", "[accel]") {
    BvhTree tree;
    std::vector<Bounds3f> boxes(64, Bounds3f(Vec3f{}));
    std::vector<Vec3f> bad(64, Vec3f(std::numeric_limits<float>::quiet_NaN()));
    tree.build(boxes, bad);
    REQUIRE(tree.nodes.size() == 1);
    CHECK(tree.nodes.front().prim_count() == 64);
    tree.build({}, {});
    CHECK(tree.nodes.empty());
    CHECK(tree.root_bounds.is_empty());
}

TEST_CASE("GPU BVH packs mesh and hair trees with absolute child and leaf offsets", "[accel]") {
    auto scene = scene_from(R"({"objects":[{"type":"cube"},
        {"type":"hair","generator":"fur_patch","count":16}]})");
    scene.meshes.emplace_back();
    scene.hair_sets.emplace_back();
    const AccelScene accel(scene);
    const auto gpu = accel.pack_gpu_bvh();
    REQUIRE(gpu.tlas_nodes.size() == accel.tlas().nodes.size());
    CHECK(gpu.tlas_indices == accel.tlas().prim_indices);
    CHECK(gpu.mesh_blas_root == std::vector<uint32_t>{0, LU_INVALID_INDEX});
    REQUIRE(gpu.hair_blas_root.size() == 2);
    CHECK(gpu.hair_blas_root[1] == LU_INVALID_INDEX);
    const auto root = gpu.hair_blas_root[0];
    REQUIRE(root > 0);
    REQUIRE(root < gpu.blas_nodes.size());
    REQUIRE_FALSE(gpu.blas_nodes[root].is_leaf());
    const auto first = scene.meshes.front().tri_count;
    REQUIRE(gpu.blas_indices.size() == first + 16);
    for (size_t i = root; i < gpu.blas_nodes.size(); ++i) {
        const auto& node = gpu.blas_nodes[i];
        CHECK_FALSE(node.bounds().is_empty());
        if (!node.is_leaf()) {
            CHECK(node.left_or_first > i);
            CHECK(node.left_or_first + 1 < gpu.blas_nodes.size());
        } else {
            CHECK(node.left_or_first >= first);
            REQUIRE(node.left_or_first + node.prim_count() <= gpu.blas_indices.size());
            for (uint32_t j = 0; j < node.prim_count(); ++j)
                CHECK(gpu.blas_indices[node.left_or_first + j] < 16);
        }
    }
}

TEST_CASE("Instanced two-level BVH agrees with brute-force slab intersections", "[accel]") {
    JsonValue::Array copies;
    for (int i = 0; i < 80; ++i)
        copies.emplace_back(JsonValue::Object{{"translate", JsonValue::Array{i % 10 * 2, i / 10 * 2, i % 5}}});
    auto obj = JsonValue::Object{{"type", std::string("cube")}, {"instances", std::move(copies)}};
    auto result = load_scene_from_json(JsonValue::Object{{"objects", JsonValue::Array{obj}}}, {});
    REQUIRE(result);
    auto& s = *result;
    REQUIRE(s.instances.size() == 80);
    CHECK(s.meshes.size() == 1);
    AccelScene accel(s);
    REQUIRE(accel.tlas().nodes.size() > 1);
    PCG32 rng(42);
    int hits = 0;
    for (int i = 0; i < 400; ++i) {
        Ray ray{{rng.next_float() * 20, rng.next_float() * 16, -2}, normalize({0.1f, 0.07f, 1})};
        float best = kInfinity;
        for (uint32_t j = 0; j < s.instances.size(); ++j) {
            auto box = s.instance_transform(j, 0).apply_bounds(s.meshes[0].local_bounds);
            float t = 0;
            if (box.intersect_slab(ray.origin, Vec3f(1) / ray.dir, ray.t_min, best, t)) best = t;
        }
        auto h = accel.intersect(ray);
        REQUIRE(h.valid() == is_finite(best));
        REQUIRE(accel.occluded(ray) == h.valid());
        if (!h.valid()) continue;
        ++hits;
        CHECK(h.t == Approx(best).margin(2e-5));
        ray.t_max = best - 1e-3f;
        CHECK_FALSE(accel.occluded(ray));
    }
    CHECK(hits > 50);
}

TEST_CASE("Motion bounds contain interpolated poses and ray time selects the pose", "[accel]") {
    auto s = scene_from(R"({"objects":[{"type":"sphere","radius":0.5,
       "transform":{"translate":[-2,0,0]},"transform_end":{"translate":[2,0,0]}}]})");
    AccelScene accel(s);
    Ray ray{{0, 0, -2}, {0, 0, 1}};
    CHECK_FALSE(accel.intersect(ray).valid());
    ray.time = 0.5f;
    auto h = accel.intersect(ray);
    REQUIRE(h.valid());
    CHECK(h.t == Approx(1.5f));
    CHECK(h.front_face);
    ray.time = 1;
    CHECK_FALSE(accel.occluded(ray));
    ray.origin.x = 2;
    CHECK(accel.occluded(ray));
}

TEST_CASE("Normal mapping applies at identity and stochastic alpha continues traversal", "[scene][accel]") {
    auto s = scene_from(R"({
        "textures":{"tilt":{"type":"constant","value":[1,0.5,1]},"cutout":{"type":"constant","value":0}},
        "materials":{"leaf":{"type":"diffuse","alpha":"cutout"}},
        "objects":[{"type":"rectangle","material":"leaf","normal_map":"tilt","normal_strength":0.5},
                   {"type":"sphere","center":[0,0,-2]}]})");
    AccelScene accel(s);
    Sampler rng;
    Ray ray{{0, 0, 2}, {0, 0, -1}};
    auto h = accel.intersect(ray);
    REQUIRE(h.instance_idx == 0);
    CHECK(h.geom_normal.z == 1);
    CHECK(h.shading_frame.normal.x == Approx(1 / std::sqrt(5.f)));
    CHECK(accel.intersect(ray, &rng).instance_idx == 1);
    ray.t_max = 2.5f;
    CHECK_FALSE(accel.occluded(ray, &rng));
    CHECK(accel.occluded(ray));
}

TEST_CASE("SDF tree, postorder subtraction and Mandelbulb trace finite normals", "[accel]") {
    auto s = scene_from(R"({"objects":[
        {"type":"sdf","nodes":[{"op":"sphere","radius":1},{"op":"sphere","radius":0.5},
         {"op":"subtract","left":0,"right":1}]},
        {"type":"sdf","tree":{"op":"smooth_union","k":0.2,"left":{"op":"box","half_extents":0.5},
         "right":{"op":"sphere","radius":0.5}}},
        {"type":"sdf","tree":{"op":"mandelbulb","power":8,"iterations":10}}]})");
    CHECK(eval_sdf_distance(s, 0, {}) == Approx(0.5f));
    CHECK(eval_sdf_distance(s, 1, {0.5f, 0, 0}) == Approx(-0.05f));
    CHECK(eval_sdf_normal(s, 0, {0, 0, 1}).z == Approx(1));
    float t;
    Vec2f uv;
    Vec3f n;
    REQUIRE(intersect_sdf(s, 0, {{0, 0, 4}, {0, 0, -2}}, t, n, uv));
    CHECK(t == Approx(1.5f));
    REQUIRE(intersect_sdf(s, 2, {{0.1f, 0.2f, 3}, {0, 0, -1}}, t, n, uv));
    CHECK(t > 1.5f);
    CHECK(t < 3);
    CHECK(length(n) == Approx(1));
}

TEST_CASE("Bezier curves return radius-aware hits and procedural generators share BLASes", "[accel]") {
    auto s = scene_from(R"({"objects":[
      {"type":"hair","curves":[{"p":[[0,-1,0],[0,-0.5,0],[0,0.5,0],[0,1,0]],"r0":0.1,"r1":0.1}]},
      {"type":"hair","generator":"fur_patch","count":8,"instances":[{"translate":[5,0,0]},{"translate":[8,0,0]}]},
      {"type":"hair","generator":"fur_sphere","count":10,"transform":{"translate":[-4,0,0]}}]})");
    REQUIRE(s.hair_curves.size() == 19);
    CHECK(s.hair_sets.size() == 3);
    AccelScene accel(s);
    auto h = accel.intersect({{0.05f, 0, -2}, {0, 0, 1}});
    REQUIRE(h.is_hair);
    CHECK(h.t == Approx(2 - std::sqrt(0.0075f)));
    CHECK(h.uv.x == Approx(0.5f));
    CHECK(h.hair_tangent.y == Approx(1));
    CHECK(std::abs(h.hair_v) == Approx(0.5f));
    CHECK_FALSE(accel.occluded({{0.11f, 0, -2}, {0, 0, 1}}));
}

TEST_CASE("SDF boundaries advance past the tolerance band without losing optical depth", "[accel]") {
    auto s = scene_from(R"({"media":{"mist":{"type":"homogeneous","sigma_a":0.5}},
        "materials":{"shell":{"type":"medium_boundary"}},
        "objects":[{"type":"sdf","tree":{"op":"sphere"},"interior_medium":"mist","material":"shell"}]})");
    AccelScene accel(s);
    Sampler rng;
    auto tr = accel.transmittance({{0, 0, -2}, {0, 0, 1}, 0, 4}, LU_INVALID_INDEX, rng);
    CHECK(tr.r == Approx(std::exp(-1.f)).margin(1e-4));
}

TEST_CASE("Bounded media use Beer attenuation, trilinear density and ratio tracking", "[scene][accel]") {
    auto s = scene_from(R"({
      "media":{"fog":{"type":"homogeneous","sigma_a":[0.5,0,0],"sigma_s":[0,0.7,0]},
               "cloud":{"type":"heterogeneous_cloud","resolution":[9,9,9],"sigma_s":1},
               "flame":{"type":"heterogeneous_fire","resolution":[9,9,9],"sigma_a":1}},
      "materials":{"bound":{"type":"none"}},
      "objects":[{"type":"sphere","material":"bound","interior_medium":"fog"}]})");
    AccelScene accel(s);
    Sampler rng;
    Ray ray{{0, 0, -2}, {0, 0, 1}, 0, 4};
    CHECK_FALSE(accel.occluded(ray));
    auto tr = accel.transmittance(ray, LU_INVALID_INDEX, rng);
    CHECK(tr.r == Approx(std::exp(-1.f)));
    CHECK(tr.g == Approx(std::exp(-1.4f)));
    CHECK(tr.b == 1);
    auto cloud = std::ranges::find(s.media, MEDIUM_HETEROGENEOUS_CLOUD, &GpuMedium::type);
    auto fire = std::ranges::find(s.media, MEDIUM_HETEROGENEOUS_FIRE, &GpuMedium::type);
    REQUIRE(cloud != s.media.end());
    REQUIRE(fire != s.media.end());
    CHECK(eval_medium_point(s, fire - s.media.begin(), {0, -0.5f, 0}).emission.r > 0);
    auto id = uint32_t(cloud - s.media.begin());
    auto& g = s.volume_grids[cloud->grid_idx];
    CHECK(g.max_density > 0);
    CHECK(eval_medium_point(s, id, {0, 0, 2}).density == 0);
    for (uint32_t i = 0; i < g.nx * g.ny * g.nz; ++i)
        s.volume_voxels[g.density_offset + i] = float(i % g.nx) / (g.nx - 1);
    cloud->sigma_s.w = 1;
    build_medium_macro_grid(s, id);
    CHECK(eval_medium_point(s, id, {0.125f, 0, 0}).density == Approx(0.5625f));
    s.instances.front().interior_medium_idx = id;
    float sum = 0;
    for (int i = 0; i < 8192; ++i)
        sum += accel.transmittance(ray, LU_INVALID_INDEX, rng).r;
    CHECK(sum / 8192 == Approx(std::exp(-1.f)).margin(0.012));
}

} // namespace
