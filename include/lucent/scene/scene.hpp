#pragma once

#include <lucent/core/color.hpp>
#include <lucent/core/distribution.hpp>
#include <lucent/core/image.hpp>
#include <lucent/core/json.hpp>
#include <lucent/core/math.hpp>
#include <lucent/core/types.hpp>
#include <lucent/scene/gpu_types.h>
#include <lucent/scene/render_config.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace lucent {

// Helper conversions between C++ math types and shared GPU POD types
[[nodiscard]] inline lu_float4 to_gpu4(const Vec3f& v, float w = 0.0f) noexcept { return {v.x, v.y, v.z, w}; }
[[nodiscard]] inline lu_float4 to_gpu4(const Color3f& c, float w = 0.0f) noexcept { return {c.r, c.g, c.b, w}; }
[[nodiscard]] inline Vec3f from_gpu_vec3(const lu_float4& v) noexcept { return {v.x, v.y, v.z}; }
[[nodiscard]] inline Color3f from_gpu_color(const lu_float4& c) noexcept { return {c.x, c.y, c.z}; }
[[nodiscard]] inline GpuMat4 to_gpu_mat4(const Mat4f& m) noexcept {
    GpuMat4 out{};
    for (size_t r = 0; r < 4; ++r) {
        out.rows[r] = {m(r, 0), m(r, 1), m(r, 2), m(r, 3)};
    }
    return out;
}
[[nodiscard]] inline Mat4f from_gpu_mat4(const GpuMat4& m) noexcept {
    Mat4f out{};
    for (size_t r = 0; r < 4; ++r) {
        out(r, 0) = m.rows[r].x;
        out(r, 1) = m.rows[r].y;
        out(r, 2) = m.rows[r].z;
        out(r, 3) = m.rows[r].w;
    }
    return out;
}

struct MeshRange {
    uint32_t vertex_offset = 0;
    uint32_t vertex_count = 0;
    uint32_t tri_offset = 0;
    uint32_t tri_count = 0;
    Bounds3f local_bounds{};
};

struct HairSetRange {
    uint32_t curve_offset = 0;
    uint32_t curve_count = 0;
    Bounds3f local_bounds{};
};

struct RawMeshData {
    std::vector<GpuVertex> vertices;
    std::vector<uint32_t> indices; // 3 per triangle
    Bounds3f bounds{};
};

// Flat, GPU-ready, self-contained compiled scene shared verbatim by CPU and Metal backends
struct CompiledScene {
    // Geometry buffers (shared BLASes)
    std::vector<GpuVertex> vertices;
    std::vector<GpuTriangle> triangles;
    std::vector<MeshRange> meshes;

    // SDF objects & CSG nodes
    std::vector<GpuSdfNode> sdf_nodes;
    std::vector<GpuSdfObject> sdf_objects;

    // Hair / Fur curves
    std::vector<GpuHairCurve> hair_curves;
    std::vector<HairSetRange> hair_sets;

    // Scene instances (TLAS)
    std::vector<GpuInstance> instances;
    std::vector<GpuAnimatedTransform> animated_transforms;

    // Materials & Textures
    std::vector<GpuMaterial> materials;
    std::vector<GpuTexture> textures;
    std::vector<lu_float4> texture_pixels;

    // Lights & Importance Sampling Tables
    std::vector<GpuLight> lights;
    std::vector<float> mesh_light_cdfs; // concatenated per-mesh-light triangle area CDFs
    Distribution1D light_dist;          // power-weighted light selection
    uint32_t env_light_idx = LU_INVALID_INDEX;
    Distribution2D env_dist;
    std::vector<float> env_marginal_cdf;
    std::vector<float> env_cond_cdf;
    std::vector<float> env_pdf_table;
    uint32_t local_light_cats = 0;
    uint32_t local_light_cont_slots = 0;
    std::array<uint8_t, 16> local_light_slot_map{};
    Color3f sky_sun_direct{};
    float env_mean_lum = 0.0f;
    float sky_mean_upper = 0.0f;
    float sky_mean_lower = 0.0f;

    // Participating Media & 3D Volume Grids
    std::vector<GpuMedium> media;
    std::vector<GpuVolumeGridDesc> volume_grids;
    std::vector<float> volume_voxels;
    // Paired peak-extinction bounds, indexed by GpuMedium::macro_offset (x fastest).
    std::vector<float> volume_macro_majorants;
    std::vector<float> volume_macro_minorants;
    bool has_spectral_features = false; // true if scene has dispersive materials or spectral lens
    uint32_t global_medium_idx = LU_INVALID_INDEX;

    // Camera & Optical Lens Stack + Custom Bokeh
    GpuCamera camera{};
    std::vector<GpuLensElement> lens_elements;
    Distribution2D bokeh_dist;
    std::vector<float> bokeh_marginal_cdf;
    std::vector<float> bokeh_cond_cdf;

    // World bounds & default render/postprocess hints parsed from scene file
    Bounds3f world_bounds{};
    bool has_thin_glass = false;         // true if scene has architectural thin glass / wave-optics panes
    bool has_refractive_casters = false; // true if scene has curved dielectric MNEE caustic casters
    std::vector<GpuM06Node> m06_nodes;
    bool has_facet_beams = false; // true if scene has precompiled exact flat-faceted TIR directional beams
    std::vector<GpuFacetPlane> facet_planes;
    std::vector<GpuFacetBeam> facet_beams;
    Bounds3f facet_beam_bounds{};
    std::vector<uint32_t> facet_grid_offsets; // size LU_FACET_GRID_RES^3 + 1 when has_facet_beams
    std::vector<uint32_t> facet_grid_indices; // conservative beam index list per voxel
    uint32_t default_spp = 64;
    uint32_t default_max_depth = 8;
    std::string default_integrator = "adaptive";
    std::string default_sampler = "halton";
    std::string default_tonemap = "aces";
    float default_exposure = 0.0f;
    bool default_denoise = false;
    float default_denoise_blend = 1.0f;
    bool default_denoise_split_aovs = true;
    bool default_denoise_demodulate = false;
    bool default_denoise_firefly_guard = true;
    bool default_denoise_rse_adaptive = false;
    float default_denoise_specular_blend = 1.0f;
    float default_denoise_caustic_blend = 1.0f;
    int default_max_memory_mb = 0;
    float default_input_scale = 0.0f;
    bool default_bloom = false;
    float default_bloom_threshold = 1.0f;
    float default_bloom_intensity = 0.15f;
    float default_vignette = 0.0f;
    float default_chromatic_aberration = 0.0f;
    float default_firefly_clamp = 0.0f;
    uint32_t default_mlt_chains = RenderConfig{}.mlt_chains;
    uint32_t default_mlt_bootstrap = RenderConfig{}.mlt_bootstrap;
    float default_mlt_large_step_prob = RenderConfig{}.mlt_large_step_prob;
    float default_adaptive_threshold = 0.0f;
    uint32_t default_adaptive_min_spp = 32;
    uint32_t default_adaptive_check_interval = 16;

    // Compute world/local transforms for an instance at shutter time t in [0, 1]
    [[nodiscard]] Transform instance_transform(uint32_t inst_idx, float time) const noexcept;
};

// Only referenced surface materials need specialized shading kernels.
struct SceneMaterialFeatures {
    bool sss = false, hair = false, fabric = false, micrograin = false, wave_optics = false;
};

[[nodiscard]] inline SceneMaterialFeatures scene_material_features(const CompiledScene& scene) {
    SceneMaterialFeatures features;
    for (const auto& inst : scene.instances) {
        if ((inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) || inst.material_idx == LU_INVALID_INDEX) continue;
        const auto type = scene.materials[inst.material_idx].type;
        features.sss |= type == MAT_SUBSURFACE;
        features.hair |= type == MAT_HAIR;
        features.fabric |= type == MAT_FABRIC;
        features.micrograin |= type == MAT_MICROGRAIN;
        features.wave_optics |= type == MAT_WAVE_OPTICS;
    }
    return features;
}

[[nodiscard]] inline bool scene_has_local_lights(const CompiledScene& scene) {
    return scene.local_light_cats >= 2u && scene.local_light_cont_slots <= scene.local_light_slot_map.size();
}

// Mesh loaders & procedural generators
[[nodiscard]] Result<RawMeshData> load_ply_mesh(const std::filesystem::path& path);
[[nodiscard]] Result<RawMeshData> load_obj_mesh(const std::filesystem::path& path);
[[nodiscard]] RawMeshData make_unit_cube_mesh();
[[nodiscard]] RawMeshData make_uv_sphere_mesh(uint32_t segs_u = 32, uint32_t segs_v = 16);

// Declarative JSONC scene parser & compiler (see docs/scene-format.md)
[[nodiscard]] Result<CompiledScene> load_scene_from_json(const JsonValue& root, const std::filesystem::path& base_dir);
[[nodiscard]] Result<CompiledScene> load_scene_file(const std::filesystem::path& path);

// Modern patent optical lens loader & presets (PhotonsToPhotos .txt format + built-in Nikon Noct / Z 50/1.2 / Canon RF 50/1.2 / Double Gauss)
struct LensPresetResult {
    std::vector<GpuLensElement> elements;
    float full_open_f_number = 2.0f;
    uint32_t default_blades = 0;
};
[[nodiscard]] Result<LensPresetResult> load_lens_preset_or_file(std::string_view preset_or_path,
                                                                const std::filesystem::path& base_dir,
                                                                float focus_distance_m);

// Texture evaluation (CPU, matches MSL shader exactly)
[[nodiscard]] Color3f eval_texture(const CompiledScene& scene, uint32_t tex_idx, Vec2f uv,
                                   const Vec3f& world_p = {}) noexcept;
[[nodiscard]] float eval_texture_scalar(const CompiledScene& scene, uint32_t tex_idx, Vec2f uv,
                                        const Vec3f& world_p = {}) noexcept;
[[nodiscard]] float procedural_fbm3d(const Vec3f& p, uint32_t octaves) noexcept;

// Volume grid / procedural medium evaluation (CPU, matches MSL shader)
struct MediumSamplePoint {
    Color3f sigma_a{};
    Color3f sigma_s{};
    Color3f emission{};
    float density = 0.0f;
};
[[nodiscard]] MediumSamplePoint eval_medium_point(const CompiledScene& scene, uint32_t medium_idx,
                                                  const Vec3f& world_p) noexcept;
[[nodiscard]] GpuVolumeGridDesc build_procedural_cloud_grid(CompiledScene& scene, uint32_t nx, uint32_t ny, uint32_t nz,
                                                            uint32_t seed);
[[nodiscard]] GpuVolumeGridDesc build_procedural_fire_grid(CompiledScene& scene, uint32_t nx, uint32_t ny, uint32_t nz,
                                                           uint32_t seed);
// Build 3D DDA extinction bounds for empty-space skipping and residual shadow tracking.
void build_medium_macro_grid(CompiledScene& scene, uint32_t medium_idx, uint32_t nx = 16, uint32_t ny = 16,
                             uint32_t nz = 16);
// Analytic infinite-resolution multi-genus volumetric cloudscape density (Cumulus / Anvil / Lenticularis / Altocumulus / Cirrus)
[[nodiscard]] float eval_procedural_cloudscape_density(const GpuMedium& m, const Vec3f& world_p) noexcept;

// Light sampling & evaluation (Point, Directional, AreaRect SphQuad, AreaSphere Cone, AreaMesh CDF, Envmap 2D CDF)
struct LightDirectSample {
    Vec3f wi{};            // unit direction from shading point toward light
    Vec3f light_pos{};     // point on light (or far point for directional/env)
    Vec3f light_normal{};  // surface normal on area light
    float distance = 0.0f; // distance to light (kInfinity for directional/env)
    Color3f radiance{};    // Le / (pdf_solid_angle * p_select) OR raw Le (see weight)
    Color3f weight{};      // Le / total_pdf_solid_angle
    float pdf = 0.0f;      // total solid-angle PDF including light selection probability
    uint32_t light_idx = LU_INVALID_INDEX;
    bool is_delta = false;
};

struct LightEmitSample {
    Ray ray{};
    Vec3f light_normal{};
    Color3f radiance{};   // raw Le
    float pdf_pos = 0.0f; // area PDF (or solid angle for env) * light selection prob
    float pdf_dir = 0.0f; // directional solid-angle PDF
    uint32_t light_idx = LU_INVALID_INDEX;
    bool is_delta_pos = false;
    bool is_delta_dir = false;
    bool is_infinite = false;
};

[[nodiscard]] Color3f eval_envmap(const CompiledScene& scene, const Vec3f& dir) noexcept;
[[nodiscard]] float eval_envmap_pdf(const CompiledScene& scene, const Vec3f& dir) noexcept;
// Physical Rayleigh + Mie atmospheric sky evaluation (for LIGHT_PHYSICAL_SKY)
[[nodiscard]] Color3f eval_physical_sky(const GpuLight& sky, const Vec3f& dir) noexcept;
[[nodiscard]] LightDirectSample sample_light_direct(const CompiledScene& scene, const Vec3f& ref_p, float u_light,
                                                    Vec2f u_pos, float time = 0.0f) noexcept;
[[nodiscard]] float eval_light_direct_pdf(const CompiledScene& scene, uint32_t light_idx, const Vec3f& ref_p,
                                          const Vec3f& light_p, const Vec3f& light_n, const Vec3f& wi,
                                          float time = 0.0f) noexcept;
[[nodiscard]] float eval_light_direct_pdf_cond(const CompiledScene& scene, uint32_t light_idx, const Vec3f& ref_p,
                                               const Vec3f& light_p, const Vec3f& light_n, const Vec3f& wi,
                                               float time = 0.0f) noexcept;
[[nodiscard]] float eval_sky_local_pdf(const GpuLight& sky, const Vec3f& dir, float q_d, float q_u, float q_g) noexcept;
[[nodiscard]] LightDirectSample sample_light_direct_cat(const CompiledScene& scene, uint32_t light_idx,
                                                        uint32_t sky_sub, float cat_prob, float q_d, float q_u,
                                                        float q_g, const Vec3f& ref_p, Vec2f u_pos,
                                                        float time = 0.0f) noexcept;
[[nodiscard]] LightEmitSample sample_light_emission(const CompiledScene& scene, float u_light, Vec2f u_pos, Vec2f u_dir,
                                                    float time = 0.0f) noexcept;
[[nodiscard]] Color3f eval_area_light_emission(const CompiledScene& scene, uint32_t light_idx, Vec2f uv,
                                               const Vec3f& geom_n, const Vec3f& wo) noexcept;
[[nodiscard]] Vec3f sample_env_direction(const CompiledScene& scene, Vec2f u) noexcept;
[[nodiscard]] bool sample_area_light_surface(const CompiledScene& scene, uint32_t light_idx, Vec2f u, float time,
                                             Vec3f& pos, Vec3f& normal, Color3f& le, float& pdf_area) noexcept;

} // namespace lucent
