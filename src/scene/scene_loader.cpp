#include <lucent/scene/scene.hpp>
#include <lucent/core/sampler.hpp>
#include <lucent/core/warp.hpp>

#include <limits>
#include <stdexcept>

namespace lucent {
namespace detail {
void compile_scene(CompiledScene&);
}
namespace {

using Json = JsonValue;
using Path = std::filesystem::path;
using Names = std::map<std::string, uint32_t, std::less<>>;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}

const Json& get(const Json& j, std::string_view name) {
    static const Json missing;
    if (auto v = j.find(name)) return *v;
    return missing;
}

const Json::Array& array(const Json& j, std::string_view name) {
    static const Json::Array empty;
    if (!j.contains(name)) return empty;
    require(get(j, name).is_array(), std::string(name) + " must be an array");
    return get(j, name).as_array();
}

bool boolean(const Json& j, std::string_view key, bool def) {
    if (!j.contains(key)) return def;
    const auto& v = get(j, key);
    require(v.is_bool(), "expected boolean: " + std::string(key));
    return v.as_bool();
}

float num(const Json& j, std::string_view key, float def = 0) {
    const auto& v = get(j, key);
    if (v.is_null()) return def;
    require(v.is_number() && is_finite(v.as_float()), "expected finite number: " + std::string(key));
    return v.as_float();
}

uint32_t integer(const Json& j, std::string_view key, uint32_t def, uint32_t min = 0) {
    double n = get(j, key).as_double(j.contains(key) ? -1.0 : def);
    require(n >= min && n <= LU_INVALID_INDEX && std::floor(n) == n, "invalid integer: " + std::string(key));
    return uint32_t(n);
}

std::string str(const Json& j, std::string_view key, std::string_view def = {}) {
    return get(j, key).as_string_or(def);
}

Vec3f vec(const Json& j, std::string_view key, Vec3f def = {}) {
    auto& v = get(j, key);
    if (v.is_null()) return def;
    require(v.is_number() ||
                (v.is_array() && v.as_array().size() == 3 && std::ranges::all_of(v.as_array(), &Json::is_number)),
            "invalid vector: " + std::string(key));
    require(is_finite(v.as_vec3()), "non-finite vector: " + std::string(key));
    return v.as_vec3();
}

uint32_t lookup(const Names& names, const Json& value) {
    if (value.is_null()) return LU_INVALID_INDEX;
    require(value.is_string(), "expected a named reference");
    auto it = names.find(value.as_string());
    require(it != names.end(), "unknown reference: " + value.as_string());
    return it->second;
}

uint32_t kind(std::string_view name, std::initializer_list<std::pair<std::string_view, uint32_t>> kinds) {
    for (auto [key, value] : kinds)
        if (name == key) return value;
    throw std::invalid_argument("unknown type: " + std::string(name));
}

struct Loader {
    const Path& base;
    CompiledScene scene{};
    Names textures{}, materials{}, media{};
    std::map<Path, uint32_t> meshes{};

    Path asset(const std::string& name) const {
        for (auto& dir : {base, base / "..", Path{}}) {
            auto p = dir / name;
            if (std::filesystem::is_regular_file(p)) return p.lexically_normal();
        }
        throw std::invalid_argument("asset not found: " + name);
    }

    uint32_t texture(const Json& j);
    uint32_t material(const Json& j);
    uint32_t medium(const Json& j);
    uint32_t mesh(const Json& j);
    uint32_t hair(const Json& j);
    uint32_t sdf(const Json& j);
    void object(const Json& j);
    void lighting(const Json& root);
    void settings(const Json& root);
};

uint32_t Loader::texture(const Json& j) {
    GpuTexture t{};
    t.type = kind(str(j, "type"), {{"constant", TEX_CONSTANT},
                                   {"checkerboard", TEX_CHECKERBOARD},
                                   {"image", TEX_IMAGE},
                                   {"normal", TEX_NORMAL},
                                   {"noise3d", TEX_NOISE3D}});
    t.border_mode =
        kind(str(j, "border", "repeat"), {{"repeat", BORDER_REPEAT}, {"zero", BORDER_ZERO}, {"clamp", BORDER_CLAMP}});
    auto scale = get(j, "scale").as_vec2(Vec2f(1));
    t.scale_u = scale.x;
    t.scale_v = scale.y;
    t.color0 = to_gpu4(get(j, t.type == TEX_CONSTANT ? "value" : "color0").as_color());
    t.color1 = to_gpu4(get(j, "color1").as_color(Color3f::white()));
    if (t.type == TEX_NOISE3D) t.color0.w = integer(j, "octaves", 4, 1);
    if (t.type == TEX_IMAGE || t.type == TEX_NORMAL) {
        t.is_linear = t.type == TEX_NORMAL || get(j, "linear").as_bool();
        auto img = Image::load(asset(str(j, "file")), t.is_linear);
        if (!img) throw std::invalid_argument(img.error());
        t.width = img->width();
        t.height = img->height();
        t.pixel_offset = scene.texture_pixels.size();
        require(!img->empty() && img->pixel_count() <= LU_INVALID_INDEX - t.pixel_offset, "invalid texture size");
        for (auto c : img->pixels())
            scene.texture_pixels.push_back(to_gpu4(c, 1));
    }
    scene.textures.push_back(t);
    return scene.textures.size() - 1;
}

uint32_t Loader::material(const Json& j) {
    GpuMaterial m{};
    m.type = kind(str(j, "type", "diffuse"), {{"diffuse", MAT_DIFFUSE},
                                              {"principled", MAT_PRINCIPLED},
                                              {"conductor", MAT_CONDUCTOR},
                                              {"dielectric", MAT_DIELECTRIC},
                                              {"rough_conductor", MAT_ROUGH_CONDUCTOR},
                                              {"rough_dielectric", MAT_ROUGH_DIELECTRIC},
                                              {"iridescent", MAT_IRIDESCENT},
                                              {"hair", MAT_HAIR},
                                              {"emissive", MAT_EMISSIVE_ONLY},
                                              {"subsurface", MAT_SUBSURFACE},
                                              {"micrograin", MAT_MICROGRAIN},
                                              {"wave_optics", MAT_WAVE_OPTICS},
                                              {"fabric", MAT_FABRIC},
                                              {"none", MAT_PHASE_HG},
                                              {"medium_boundary", MAT_PHASE_HG}});
    auto texture_id = [&](const char* key) {
        const auto& v = get(j, key);
        return v.is_string() ? lookup(textures, v) : LU_INVALID_INDEX;
    };
    m.albedo_tex_idx = texture_id("albedo");
    m.emission_tex_idx = texture_id("emission");
    m.alpha_tex_idx = lookup(textures, get(j, "alpha"));
    m.roughness_tex_idx = texture_id("roughness");
    m.metallic_tex_idx = texture_id("metallic");
    float default_rough = 0.25f;
    if (m.type == MAT_DIFFUSE) default_rough = 0.0f;
    if (m.type == MAT_WAVE_OPTICS) default_rough = 0.015f;
    if (m.type == MAT_MICROGRAIN) default_rough = 0.35f;
    if (m.type == MAT_FABRIC) default_rough = 0.75f;
    m.roughness = get(j, "roughness").as_float(default_rough);
    m.metallic = get(j, "metallic").as_float();
    bool metal =
        m.type == MAT_CONDUCTOR || m.type == MAT_ROUGH_CONDUCTOR || (m.type == MAT_IRIDESCENT && m.metallic > 0);
    float ior = num(j, "ior", m.type == MAT_HAIR ? 1.55f : 1.5f);
    m.eta = to_gpu4(get(j, "eta").as_color(Color3f(metal ? 0 : ior)), num(j, "film_ior", 1.38f));
    m.k_extra = to_gpu4(get(j, "k").as_color(), num(j, "film_thickness_nm", 420));
    m.emission_const =
        to_gpu4(get(j, "emission").as_color(m.emission_tex_idx == LU_INVALID_INDEX ? Color3f{} : Color3f::white()));
    auto albedo = get(j, "albedo").as_color(Color3f(m.type == MAT_DIFFUSE ? 0.8f : 1.f));
    float b = num(j, "beta_n", 0.3f);
    m.hair_params = {num(j, "beta_m", 0.25f), b, deg_to_rad(num(j, "alpha_deg", 2)), num(j, "anisotropy")};
    if (m.type == MAT_HAIR && (j.contains("eumelanin") || j.contains("pheomelanin"))) {
        auto absorption =
            Color3f{0.419f, 0.697f, 1.37f} * num(j, "eumelanin") + Color3f{0.187f, 0.4f, 1.05f} * num(j, "pheomelanin");
        float d = 5.969f + b * (-0.215f + b * (2.532f + b * (-10.73f + b * (5.574f + b * 0.245f))));
        for (int i = 0; i < 3; ++i)
            albedo[i] = std::exp(-d * safe_sqrt(absorption[i]));
        m.albedo_tex_idx = LU_INVALID_INDEX;
    }
    if (m.type == MAT_FABRIC) {
        for (int i = 0; i < 3; ++i)
            albedo[i] = std::clamp(albedo[i], 0.0f, 1.0f);
    }
    m.albedo_const = to_gpu4(albedo, num(j, "specular", 0.5f));
    float abbe = num(j, "abbe_vd", 0.0f);
    auto mfp = get(j, "mfp").as_color(Color3f{0.05f, 0.05f, 0.05f});
    m.sss_dispersion = to_gpu4(mfp, abbe);
    if (m.type == MAT_SUBSURFACE) m.k_extra.w = std::clamp(num(j, "g", 0.0f), -0.95f, 0.95f);
    if (m.type == MAT_MICROGRAIN) {
        auto sub_albedo = get(j, "substrate_albedo").as_color(Color3f{0.18f, 0.14f, 0.11f});
        m.albedo_const = to_gpu4(albedo, std::clamp(num(j, "coverage", 0.55f), 0.0f, 1.0f));
        m.eta = to_gpu4(sub_albedo, std::clamp(num(j, "substrate_roughness", 0.15f), 0.005f, 1.0f));
        m.k_extra = {
            std::clamp(num(j, "substrate_metallic", 0.0f), 0.0f, 1.0f),
            std::max(1.01f, num(j, "grain_ior", 1.5f)),
            std::max(1.01f, num(j, "substrate_ior", 1.5f)),
            std::clamp(num(j, "grain_aspect", 1.0f), 0.25f, 2.5f),
        };
    }
    if (m.type == MAT_WAVE_OPTICS) {
        m.albedo_const = to_gpu4(albedo, std::clamp(num(j, "transmission", 0.85f), 0.0f, 1.0f));
        m.eta = {std::max(1.01f, ior), std::max(0.f, num(j, "film_ior")), std::max(0.f, num(j, "film_thickness_nm")),
                 std::clamp(num(j, "particle_radius_um", 6.0f), 0.5f, 50.0f)};
        m.k_extra = {
            std::clamp(num(j, "packing_fraction", 0.28f), 0.01f, 0.55f),
            std::clamp(num(j, "polydispersity", 0.12f), 0.0f, 0.35f),
            std::clamp(num(j, "haze", 0.45f), 0.0f, 1.0f),
            std::clamp(m.roughness, 0.002f, 0.5f),
        };
        scene.has_spectral_features = true;
    }
    if (m.type == MAT_FABRIC) {
        m.roughness = std::clamp(m.roughness, 0.0f, 1.0f);
        auto sheen_color = get(j, "sheen_color").as_color(Color3f::white());
        for (int i = 0; i < 3; ++i)
            sheen_color[i] = std::clamp(sheen_color[i], 0.0f, 1.0f);
        m.eta = to_gpu4(sheen_color, std::clamp(num(j, "sheen_weight", 0.35f), 0.0f, 1.0f));
        float yarn_specular = std::clamp(num(j, "yarn_specular", 0.0f), 0.0f, 0.35f);
        m.k_extra = {
            std::clamp(num(j, "sheen_roughness", 0.45f), 0.04f, 1.0f),
            std::clamp(num(j, "translucency", 0.0f), 0.0f, 0.8f),
            yarn_specular,
            std::clamp(num(j, "yarn_roughness", 0.38f), 0.06f, 0.95f),
        };
        m.hair_params = {
            std::clamp(num(j, "warp_fraction", 0.5f), 0.0f, 1.0f),
            std::clamp(num(j, "yarn_aniso", 0.65f), 0.0f, 0.95f),
            0.0f,
            yarn_specular > 0.0f ? 1.0f : 0.0f,
        };
    }
    if (abbe > 1.0f) scene.has_spectral_features = true;
    scene.materials.push_back(m);
    return scene.materials.size() - 1;
}

uint32_t Loader::medium(const Json& j) {
    GpuMedium m{};
    auto type = str(j, "type");
    m.type = kind(type, {{"homogeneous", MEDIUM_HOMOGENEOUS},
                         {"heterogeneous_cloud", MEDIUM_HETEROGENEOUS_CLOUD},
                         {"heterogeneous_fire", MEDIUM_HETEROGENEOUS_FIRE},
                         {"procedural_cloudscape", MEDIUM_PROCEDURAL_CLOUDSCAPE}});
    m.grid_idx = LU_INVALID_INDEX;
    m.g = std::clamp(num(j, "g"), -0.99f, 0.99f);
    auto a = get(j, "sigma_a").as_color(), b = get(j, "sigma_s").as_color();
    for (int i = 0; i < 3; ++i)
        require(a[i] >= 0 && b[i] >= 0, "negative medium coefficient");
    float density = num(j, "density_scale", 1);
    require(density >= 0, "negative density");
    m.sigma_a = to_gpu4(a, density);
    m.sigma_s = to_gpu4(b, (a + b).max_component());
    m.emission = to_gpu4(get(j, "emission").as_color(), num(j, "temperature_scale", 1));
    float cloud_genus = 0.0f;
    if (const auto& cg = get(j, "cloud_genus"); cg.is_string()) {
        cloud_genus = static_cast<float>(kind(cg.as_string(), {{"cumulus", 0},
                                                               {"cumulonimbus", 1},
                                                               {"anvil", 1},
                                                               {"panorama", 2},
                                                               {"multi_genus", 2},
                                                               {"lenticularis", 3}}));
    } else {
        cloud_genus = num(j, "cloud_genus", 0.0f);
    }
    m.cloud_params = {
        num(j, "droplet_diameter_um", 0.0f),
        num(j, "coverage", 0.55f),
        cloud_genus,
        num(j, "wind_shear", 0.25f),
    };
    if (m.type != MEDIUM_HOMOGENEOUS) {
        auto lo = vec(j, "bounds_min", Vec3f(-1)), hi = vec(j, "bounds_max", Vec3f(1));
        for (int i = 0; i < 3; ++i)
            require(lo[i] < hi[i], "invalid volume bounds");
        m.bounds_min = to_gpu4(lo, num(j, "noise_scale", 1.0f));
        m.bounds_max = to_gpu4(hi, num(j, "noise_threshold", 0.0f));
        m.octaves = integer(j, "seed", 0);
        if (m.type == MEDIUM_PROCEDURAL_CLOUDSCAPE) {
            m.sigma_s.w *= density;
        } else {
            auto size = vec(j, "resolution", Vec3f(32));
            for (int i = 0; i < 3; ++i)
                require(size[i] >= 1 && size[i] <= 4096 && size[i] == std::floor(size[i]), "invalid grid resolution");
            auto build = m.type == MEDIUM_HETEROGENEOUS_FIRE ? build_procedural_fire_grid : build_procedural_cloud_grid;
            auto grid = build(scene, size.x, size.y, size.z, integer(j, "seed", 0));
            m.grid_idx = scene.volume_grids.size();
            scene.volume_grids.push_back(grid);
            m.sigma_s.w *= density * grid.max_density;
        }
    }
    uint32_t midx = static_cast<uint32_t>(scene.media.size());
    scene.media.push_back(m);
    if (m.type != MEDIUM_HOMOGENEOUS) {
        auto macro = vec(j, "macro_resolution", Vec3f(16));
        for (int i = 0; i < 3; ++i)
            require(macro[i] >= 1 && macro[i] <= 256 && macro[i] == std::floor(macro[i]), "invalid macro_resolution");
        build_medium_macro_grid(scene, midx, static_cast<uint32_t>(macro.x), static_cast<uint32_t>(macro.y),
                                static_cast<uint32_t>(macro.z));
    }
    return scene.media.size() - 1;
}

uint32_t Loader::mesh(const Json& j) {
    bool cube = str(j, "type") == "cube";
    Path p = cube ? Path{} : asset(str(j, "file"));
    if (auto it = meshes.find(p); it != meshes.end()) return it->second;
    RawMeshData data;
    if (cube)
        data = make_unit_cube_mesh();
    else {
        require(p.extension() == ".ply" || p.extension() == ".obj", "expected .ply or .obj");
        auto result = p.extension() == ".ply" ? load_ply_mesh(p) : load_obj_mesh(p);
        if (!result) throw std::invalid_argument(result.error());
        data = std::move(*result);
    }
    uint32_t id = scene.meshes.size(), base_vertex = scene.vertices.size();
    require(data.vertices.size() <= LU_INVALID_INDEX - base_vertex &&
                data.indices.size() / 3 <= LU_INVALID_INDEX - scene.triangles.size(),
            "geometry exceeds GPU index range");
    scene.meshes.push_back({base_vertex, uint32_t(data.vertices.size()), uint32_t(scene.triangles.size()),
                            uint32_t(data.indices.size() / 3), data.bounds});
    scene.vertices.insert(scene.vertices.end(), data.vertices.begin(), data.vertices.end());
    for (size_t i = 0; i < data.indices.size(); i += 3)
        scene.triangles.push_back(
            {base_vertex + data.indices[i], base_vertex + data.indices[i + 1], base_vertex + data.indices[i + 2], id});
    meshes.emplace(p, id);
    return id;
}

uint32_t Loader::hair(const Json& j) {
    HairSetRange range{};
    range.curve_offset = scene.hair_curves.size();
    auto add = [&](Vec3f a, Vec3f b, Vec3f c, Vec3f d, float r0, float r1) {
        require(r0 > 0 && r1 >= 0, "invalid hair radius");
        scene.hair_curves.push_back({to_gpu4(a, r0), to_gpu4(b, 0), to_gpu4(c, 1), to_gpu4(d, r1)});
        ++range.curve_count;
        Vec3f extent(std::max(r0, r1));
        for (auto p : {a, b, c, d})
            range.local_bounds.extend({p - extent, p + extent});
    };
    if (j.contains("curves")) {
        for (const auto& c : array(j, "curves")) {
            const auto& p = array(c, "p");
            require(p.size() == 4, "expected four Bezier control points");
            add(p[0].as_vec3(), p[1].as_vec3(), p[2].as_vec3(), p[3].as_vec3(), num(c, "r0", 0.01f),
                num(c, "r1", 0.002f));
        }
    } else {
        auto gen = str(j, "generator");
        require(gen == "fur_patch" || gen == "fur_sphere", "unknown hair generator");
        PCG32 rng(integer(j, "seed", 0));
        uint32_t count = integer(j, "count", 1000, 1);
        float len = num(j, "length", 0.2f), radius = num(j, "radius", 1), r = num(j, "hair_radius", 0.005f);
        for (uint32_t i = 0; i < count; ++i) {
            Vec2f u{rng.next_float(), rng.next_float()};
            bool sphere = gen == "fur_sphere";
            Vec3f n = sphere ? warp::square_to_uniform_sphere(u) : Vec3f{0, 1, 0};
            Vec3f root = radius * (sphere ? n : Vec3f{2 * u.x - 1, 0, 2 * u.y - 1});
            Vec3f tip = len * (0.75f + 0.5f * rng.next_float()) * n;
            Vec3f bend = len * (0.22f * warp::square_to_uniform_sphere({rng.next_float(), rng.next_float()}) -
                                Vec3f{0, 0.25f, 0});
            add(root, root + tip / 3, root + tip * (2.f / 3) + bend / 3, root + tip + bend, r, r * 0.15f);
        }
    }
    require(range.curve_count > 0, "empty hair set");
    scene.hair_sets.push_back(range);
    return scene.hair_sets.size() - 1;
}

uint32_t Loader::sdf(const Json& j) {
    GpuSdfObject o{};
    o.node_offset = scene.sdf_nodes.size();
    o.max_steps = integer(j, "max_steps", 128, 1);
    auto lo = vec(j, "bounds_min", Vec3f(-1.5f)), hi = vec(j, "bounds_max", Vec3f(1.5f));
    require(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z, "invalid SDF bounds");
    o.bounds_min = to_gpu4(lo);
    o.bounds_max = to_gpu4(hi);
    auto append = [&](auto&& self, const Json& node, int depth) -> int {
        require(depth < 256, "SDF tree too deep");
        GpuSdfNode n{};
        n.op = kind(str(node, "op", str(node, "type")), {{"sphere", SDF_SPHERE},
                                                         {"box", SDF_BOX},
                                                         {"plane", SDF_PLANE},
                                                         {"torus", SDF_TORUS},
                                                         {"mandelbulb", SDF_MANDELBULB},
                                                         {"union", SDF_UNION},
                                                         {"smooth_union", SDF_SMOOTH_UNION},
                                                         {"subtract", SDF_SUBTRACT},
                                                         {"intersect", SDF_INTERSECT}});
        n.center_r = to_gpu4(vec(node, "center"), num(node, "radius", num(node, "scale", 1)));
        n.left_idx = n.right_idx = -1;
        if (n.op >= SDF_UNION) {
            auto child = [&](const char* name, const char* index) {
                if (get(node, name).is_object()) return self(self, get(node, name), depth + 1);
                auto i = integer(node, node.contains(name) ? name : index, LU_INVALID_INDEX);
                require(i < o.node_count, "invalid post-order SDF reference");
                return int(i);
            };
            n.left_idx = child("left", "left_idx");
            n.right_idx = child("right", "right_idx");
            n.smooth_k = num(node, "k", num(node, "smooth_k", 0.1f));
        } else if (n.op == SDF_BOX)
            n.params = to_gpu4(vec(node, "half_extents", Vec3f(0.5f)));
        else if (n.op == SDF_TORUS)
            n.params = {num(node, "major", num(node, "major_radius", 0.75f)),
                        num(node, "minor", num(node, "minor_radius", 0.25f)), 0, 0};
        else if (n.op == SDF_PLANE)
            n.params = to_gpu4(normalize(vec(node, "normal", {0, 1, 0})), num(node, "d"));
        else if (n.op == SDF_MANDELBULB) {
            n.smooth_k = num(node, "power", 8);
            n.params.w = integer(node, "iterations", 10, 1);
            require(n.smooth_k > 1 && n.smooth_k <= 32 && n.params.w <= 256 && n.center_r.w > 0, "invalid mandelbulb");
        }
        require(o.node_count < 256, "SDF exceeds 256 nodes");
        scene.sdf_nodes.push_back(n);
        return int(o.node_count++);
    };
    if (j.contains("tree"))
        append(append, get(j, "tree"), 0);
    else
        for (const auto& node : array(j, "nodes"))
            append(append, node, 0);
    o.root_node = integer(j, "root_node", o.node_count - 1);
    require(o.root_node < o.node_count, "missing SDF root");
    scene.sdf_objects.push_back(o);
    return scene.sdf_objects.size() - 1;
}

struct Pose {
    Vec3f t;
    Quat r;
    Vec3f s;

    Transform transform() const { return Transform::from_trs(t, r, s); }
};

Pose pose(const Json& j) {
    require(j.is_object() || j.is_null(), "expected TRS transform");
    Pose p{vec(j, "translate"), Quat::from_euler_xyz(vec(j, "rotate_deg") * deg_to_rad(1)), vec(j, "scale", Vec3f(1))};
    require(p.s.x && p.s.y && p.s.z, "singular scale");
    return p;
}

void Loader::object(const Json& j) {
    GpuInstance inst{};
    auto type = str(j, "type");
    inst.shape_type = kind(type, {{"mesh", SHAPE_TRIANGLE_MESH},
                                  {"cube", SHAPE_TRIANGLE_MESH},
                                  {"sphere", SHAPE_SPHERE},
                                  {"rectangle", SHAPE_RECTANGLE},
                                  {"sdf", SHAPE_SDF},
                                  {"hair", SHAPE_HAIR_CURVES}});
    if (inst.shape_type == SHAPE_TRIANGLE_MESH) inst.shape_idx = mesh(j);
    if (type == "hair") inst.shape_idx = hair(j);
    if (type == "sdf") inst.shape_idx = sdf(j);
    inst.material_idx = lookup(materials, get(j, "material"));
    if (inst.material_idx == LU_INVALID_INDEX) inst.material_idx = material(Json{});
    if (j.contains("emission")) {
        auto copy = scene.materials[inst.material_idx];
        const auto& e = get(j, "emission");
        copy.emission_tex_idx = e.is_string() ? lookup(textures, e) : LU_INVALID_INDEX;
        copy.emission_const = to_gpu4(e.as_color(Color3f::white()));
        inst.material_idx = scene.materials.size();
        scene.materials.push_back(copy);
    }
    const auto& mat = scene.materials[inst.material_idx];
    inst.flags = mat.type == MAT_PHASE_HG ? LU_INSTANCE_MEDIUM_BOUNDARY : 0u;
    if (get(j, "thin_glass").as_bool(false) || get(j, "shadow_transparent").as_bool(false))
        inst.flags |= LU_INSTANCE_THIN_GLASS;
    inst.light_idx = inst.animated_idx = LU_INVALID_INDEX;
    inst.normal_tex_idx = lookup(textures, get(j, "normal_map"));
    inst.normal_strength = num(j, "normal_strength", 1);
    inst.alpha_tex_idx = j.contains("alpha_map") ? lookup(textures, get(j, "alpha_map")) : mat.alpha_tex_idx;
    inst.interior_medium_idx = lookup(media, get(j, "interior_medium"));
    inst.exterior_medium_idx = lookup(media, get(j, "exterior_medium"));
    auto add = [&](const Json& placement) {
        auto parent = pose(placement);
        auto at = [&](const Json& transform) {
            auto p = pose(transform);
            if (type == "sphere") {
                p.t = p.transform().apply_point(vec(j, "center"));
                float radius = num(j, "radius", 1);
                require(radius > 0, "invalid sphere radius");
                p.s *= radius;
            }
            return p;
        };
        auto start = at(get(j, "transform"));
        auto world = parent.transform() * start.transform();
        inst.to_world = to_gpu_mat4(world.matrix);
        inst.to_local = to_gpu_mat4(world.inv_matrix);
        if (j.contains("transform_end")) {
            auto end = at(get(j, "transform_end"));
            auto compose = [&](Pose p) {
                if (p.r.x || p.r.y || p.r.z)
                    require(parent.s.x == parent.s.y && parent.s.y == parent.s.z, "animated TRS cannot contain shear");
                return Pose{parent.transform().apply_point(p.t), parent.r * p.r, p.s * parent.s};
            };
            start = compose(start);
            end = compose(end);
            for (int i = 0; i < 3; ++i)
                require(start.s[i] * end.s[i] > 0, "animated scale crosses zero");
            auto q = [](Quat r) -> lu_float4 { return {r.x, r.y, r.z, r.w}; };
            inst.animated_idx = scene.animated_transforms.size();
            scene.animated_transforms.push_back(
                {to_gpu4(start.t), to_gpu4(end.t), q(start.r), q(end.r), to_gpu4(start.s), to_gpu4(end.s)});
        }
        scene.instances.push_back(inst);
    };
    if (!j.contains("instances"))
        add(Json{});
    else
        for (const auto& p : array(j, "instances"))
            add(p);
}

void Loader::lighting(const Json& root) {
    for (const auto& j : array(root, "lights")) {
        GpuLight l{};
        l.instance_idx = l.tex_idx = LU_INVALID_INDEX;
        l.type = kind(str(j, "type"), {{"point", LIGHT_POINT}, {"directional", LIGHT_DIRECTIONAL}});
        if (l.type == LIGHT_POINT) {
            l.position_radius = to_gpu4(vec(j, "position"));
            l.radiance = to_gpu4(get(j, "power").as_color(), 1);
        } else {
            auto d = normalize(vec(j, "direction"));
            require(length_squared(d) > 0, "missing light direction");
            l.dir_power = to_gpu4(d);
            l.radiance = to_gpu4(get(j, "radiance").as_color(), 1);
        }
        scene.lights.push_back(l);
    }
    const auto& env = get(root, "environment");
    if (env.is_null()) return;
    GpuLight l{};
    l.type = LIGHT_ENVIRONMENT;
    l.tex_idx = l.instance_idx = LU_INVALID_INDEX;
    auto type = str(env, "type", "constant");
    if (type == "envmap") {
        l.tex_idx = lookup(textures, get(env, "texture"));
        require(l.tex_idx != LU_INVALID_INDEX, "missing environment texture");
        l.radiance = to_gpu4(Color3f::white(), num(env, "scale", 1));
    } else {
        if (type == "physical_sky") {
            l.type = LIGHT_PHYSICAL_SKY;
            Vec3f sun_dir = normalize(vec(env, "sun_direction", {0.4f, 0.35f, -0.85f}));
            require(length_squared(sun_dir) > 0, "missing physical_sky sun_direction");
            float sun_rad = deg_to_rad(num(env, "sun_angular_radius_deg", 0.53f));
            l.dir_power = to_gpu4(sun_dir, sun_rad);
            l.radiance = to_gpu4(get(env, "sun_radiance").as_color(Color3f{25000.0f, 23000.0f, 21000.0f}),
                                 num(env, "turbidity", 2.5f));
            l.position_radius =
                to_gpu4(get(env, "ground_albedo").as_color(Color3f{0.18f, 0.16f, 0.14f}), num(env, "scale", 1.0f));
        } else {
            require(type == "constant", "unknown environment");
            l.radiance = to_gpu4(get(env, "color").as_color(env.as_color()), num(env, "scale", 1));
        }
    }
    scene.env_light_idx = scene.lights.size();
    scene.lights.push_back(l);
}

void lens(CompiledScene& s, const Json& j, const std::filesystem::path& base_dir) {
    auto& c = s.camera;
    if (j.contains("lens_elements")) {
        for (const auto& entry : array(j, "lens_elements")) {
            require(entry.is_array() && entry.as_array().size() == 4, "expected [radius, thickness, ior, aperture]");
            const auto& a = entry.as_array();
            for (const auto& term : a)
                require(term.is_number() && is_finite(term.as_float()), "invalid lens element");
            require(a[1].as_float() >= 0 && a[2].as_float() >= 0 && a[3].as_float() > 0, "invalid lens element");
            GpuLensElement elem{};
            elem.curvature_radius = a[0].as_float();
            elem.thickness = a[1].as_float();
            elem.ior = a[2].as_float();
            elem.aperture_radius = a[3].as_float();
            s.lens_elements.push_back(elem);
        }
        require(!s.lens_elements.empty() && s.lens_elements.back().thickness > 0, "missing film gap");
    } else {
        std::string spec = j.contains("lens_file") ? str(j, "lens_file") : str(j, "preset", "double_gauss");
        if (spec != "double_gauss") {
            auto loaded = load_lens_preset_or_file(spec, base_dir, c.focus_distance);
            if (!loaded) throw std::invalid_argument(loaded.error());
            s.lens_elements = std::move(loaded->elements);
            if (c.aperture_blades == 0) c.aperture_blades = loaded->default_blades;
            if (c.f_number > 0.0f && loaded->full_open_f_number > 0.0f) {
                float ratio = std::min(1.0f, loaded->full_open_f_number / c.f_number);
                for (auto& e : s.lens_elements)
                    if (e.flags & 1u) e.aperture_radius *= ratio;
            }
            for (auto& e : s.lens_elements)
                if ((e.flags & 1u) && c.aperture_radius > 0.0f)
                    e.aperture_radius = std::min(e.aperture_radius, c.aperture_radius);
            c.lens_element_count = static_cast<uint32_t>(s.lens_elements.size());
            return;
        }
        // Double Gauss front-to-film prescription, scaled to 50 mm effective focal length.
        s.lens_elements = {
            {29.475f, 3.76f, 1.67f, 12.6f, 47.1f, 0, 0.012f, 0, {}, {}},
            {84.83f, 0.12f, 1, 12.6f, 0, 0, 0.012f, 0, {}, {}},
            {19.275f, 4.025f, 1.67f, 11.5f, 47.1f, 0, 0.012f, 0, {}, {}},
            {40.77f, 3.275f, 1.699f, 11.5f, 30.1f, 0, 0.012f, 0, {}, {}},
            {12.75f, 5.19f, 1, 9, 0, 0, 0.012f, 0, {}, {}},
            {0, 4.66f, 1, 8.55f, 0, 0, 0, 1u, {}, {}},
            {-14.495f, 1.775f, 1.603f, 8.5f, 38.0f, 0, 0.012f, 0, {}, {}},
            {-43.025f, 4.3f, 1.658f, 8.5f, 50.9f, 0, 0.012f, 0, {}, {}},
            {-20.385f, 0.12f, 1, 10, 0, 0, 0.012f, 0, {}, {}},
            {-437, 3.095f, 1.717f, 10, 48.0f, 0, 0.012f, 0, {}, {}},
            {-28.395f, 38.47f, 1, 10, 0, 0, 0.012f, 0, {}, {}},
        };
        for (auto& e : s.lens_elements) {
            constexpr float scale = 50.f / 48.2077f;
            e.curvature_radius *= scale;
            e.thickness *= scale;
            e.aperture_radius *= scale;
        }
        // Paraxial reduced-angle trace. The object distance is measured from the film,
        // so solve again with the updated film gap until the conjugates agree.
        for (int pass = 0; pass < 8; ++pass) {
            double distance = 1000.0 * c.focus_distance;
            for (auto& e : s.lens_elements)
                distance -= e.thickness;
            require(distance > 0, "focus distance is inside the lens");
            double h = 1, angle = 1 / distance, n = 1;
            for (auto& e : s.lens_elements) {
                if (e.curvature_radius) angle -= h * (e.ior - n) / e.curvature_radius;
                n = e.ior;
                if (&e != &s.lens_elements.back()) h += angle * e.thickness / n;
            }
            require(angle < 0 && h > 0, "focus distance too close");
            s.lens_elements.back().thickness = float(-h * n / angle);
        }
    }
    for (auto& e : s.lens_elements) {
        if (!e.curvature_radius && !(e.flags & 4u)) e.flags |= 1u;
        if ((e.flags & 1u) && c.f_number > 0.0f) e.aperture_radius *= std::min(1.0f, 2.0f / c.f_number);
        if ((e.flags & 1u) && c.aperture_radius > 0.0f)
            e.aperture_radius = std::min(e.aperture_radius, c.aperture_radius);
    }
    c.lens_element_count = s.lens_elements.size();
}

void Loader::settings(const Json& root) {
    const auto& r = get(root, "render");
    scene.default_spp = integer(r, "spp", 64, 1);
    scene.default_max_depth = integer(r, "max_depth", 8);
    scene.default_sampler = str(r, "sampler", "halton");
    require(try_parse_sampler_kind(scene.default_sampler).has_value(), "unknown sampler: " + scene.default_sampler);
    if (r.contains("integrator")) {
        scene.default_integrator = str(r, "integrator");
        require(try_parse_integrator_kind(scene.default_integrator).has_value(),
                "unknown integrator: " + scene.default_integrator);
    }
    scene.default_firefly_clamp = num(r, "firefly_clamp");
    scene.default_adaptive_threshold = num(r, "adaptive_threshold", scene.default_adaptive_threshold);
    require(scene.default_adaptive_threshold >= 0, "adaptive_threshold must be non-negative");
    scene.default_adaptive_min_spp = integer(r, "adaptive_min_spp", scene.default_adaptive_min_spp, 4);
    scene.default_adaptive_check_interval =
        integer(r, "adaptive_check_interval", scene.default_adaptive_check_interval, 1);
    scene.default_mlt_chains = integer(r, "mlt_chains", scene.default_mlt_chains, 1);
    scene.default_mlt_bootstrap = integer(r, "mlt_bootstrap", scene.default_mlt_bootstrap, 1);
    scene.default_mlt_large_step_prob = num(r, "mlt_large_step_prob", scene.default_mlt_large_step_prob);
    require(scene.default_mlt_large_step_prob >= 0 && scene.default_mlt_large_step_prob <= 1,
            "mlt_large_step_prob must be in [0, 1]");
    const auto& p = get(root, "postprocess");
    scene.default_denoise = get(p, "denoise").as_bool();
    auto blend = [&](std::string_view key, float& value) {
        value = num(p, key, value);
        require(value >= 0 && value <= 1, std::string(key) + " must be in [0, 1]");
    };
    blend("denoise_blend", scene.default_denoise_blend);
    scene.default_denoise_split_aovs = boolean(p, "denoise_split_aovs", scene.default_denoise_split_aovs);
    scene.default_denoise_demodulate = boolean(p, "denoise_demodulate", scene.default_denoise_demodulate);
    scene.default_denoise_firefly_guard = boolean(p, "denoise_firefly_guard", scene.default_denoise_firefly_guard);
    scene.default_denoise_rse_adaptive = boolean(p, "denoise_rse_adaptive", scene.default_denoise_rse_adaptive);
    blend("denoise_specular_blend", scene.default_denoise_specular_blend);
    blend("denoise_caustic_blend", scene.default_denoise_caustic_blend);
    const auto memory_mb = integer(p, "max_memory_mb", 0);
    require(memory_mb <= std::numeric_limits<int>::max(), "max_memory_mb exceeds the supported integer range");
    scene.default_max_memory_mb = static_cast<int>(memory_mb);
    scene.default_input_scale = num(p, "input_scale");
    require(scene.default_input_scale >= 0, "input_scale must be non-negative");
    scene.default_tonemap = str(p, "tonemap", "aces");
    scene.default_exposure = num(p, "exposure");
    scene.default_bloom = get(p, "bloom").as_bool();
    scene.default_bloom_threshold = num(p, "bloom_threshold", 1);
    scene.default_bloom_intensity = num(p, "bloom_intensity", 0.15f);
    scene.default_vignette = num(p, "vignette");
    scene.default_chromatic_aberration = num(p, "chromatic_aberration");
    const auto& j = get(root, "camera");
    auto& c = scene.camera;
    c.type = kind(str(j, "type", "perspective"),
                  {{"perspective", CAM_PERSPECTIVE}, {"thinlens", CAM_THINLENS}, {"realistic", CAM_REALISTIC_LENS}});
    c.width = integer(j, "width", integer(r, "width", 800, 1), 1);
    c.height = integer(j, "height", integer(r, "height", 600, 1), 1);
    auto eye = vec(j, "eye", {0, 0, 5}), target = vec(j, "target");
    require(eye != target, "camera eye equals target");
    auto x = Transform::look_at(eye, target, vec(j, "up", {0, 1, 0}));
    c.camera_to_world = to_gpu_mat4(x.matrix);
    c.world_to_camera = to_gpu_mat4(x.inv_matrix);
    c.fov_y_rad = deg_to_rad(num(j, "fov", 45));
    c.focus_distance = num(j, "focus_distance", length(target - eye));
    c.sensor_width = num(j, "sensor_width", 36);
    c.aperture_radius = num(j, "aperture_radius");
    auto shutter = get(j, "shutter").as_vec2({0, 1});
    c.shutter_open = shutter.x;
    c.shutter_close = shutter.y;
    require(c.fov_y_rad > 0 && c.fov_y_rad < kPi && c.focus_distance > 0 && c.sensor_width > 0 &&
                c.aperture_radius >= 0 && shutter.x <= shutter.y,
            "invalid camera parameters");
    c.bokeh_tex_idx = LU_INVALID_INDEX;
    if (j.contains("bokeh_texture")) {
        auto name = str(j, "bokeh_texture");
        if (textures.contains(name))
            c.bokeh_tex_idx = textures.at(name);
        else
            c.bokeh_tex_idx = texture(Json::Object{{"type", std::string("image")}, {"file", name}, {"linear", true}});
    }
    c.f_number = num(j, "f_number", 0.0f);
    c.aperture_blades = integer(j, "aperture_blades", 0);
    c.spectral_lens = get(j, "spectral_lens").as_bool() ? 1u : 0u;
    c.ghost_intensity = num(j, "ghost_intensity", 0.0f);
    if (c.spectral_lens) scene.has_spectral_features = true;
    if (c.type == CAM_REALISTIC_LENS) lens(scene, j, base);
}

} // namespace

Result<CompiledScene> load_scene_from_json(const JsonValue& root, const std::filesystem::path& base_dir) try {
    require(root.is_object(), "scene must be an object");
    Loader loader{base_dir};
    auto definitions = [&](const char* key, Names& names, auto parse) {
        if (!root.contains(key)) return;
        require(get(root, key).is_object(), std::string(key) + " must be an object");
        for (const auto& [name, j] : get(root, key).as_object()) {
            require(j.is_object(), "expected object: " + name);
            names.emplace(name, (loader.*parse)(j));
        }
    };
    definitions("textures", loader.textures, &Loader::texture);
    definitions("materials", loader.materials, &Loader::material);
    definitions("media", loader.media, &Loader::medium);
    loader.scene.global_medium_idx = lookup(loader.media, get(root, "global_medium"));
    loader.settings(root);
    loader.lighting(root);
    for (const auto& j : array(root, "objects"))
        loader.object(j);
    detail::compile_scene(loader.scene);
    return std::move(loader.scene);
} catch (const std::exception& e) {
    return std::unexpected(e.what());
}

Result<CompiledScene> load_scene_file(const std::filesystem::path& path) {
    auto json = parse_json_file(path);
    if (!json) return std::unexpected(json.error());
    auto scene = load_scene_from_json(*json, path.parent_path());
    if (!scene) return std::unexpected(path.string() + ": " + scene.error());
    return scene;
}

} // namespace lucent
