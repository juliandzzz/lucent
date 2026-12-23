#pragma once

#include <lucent/core/sobol.h>
#include <lucent/scene/gpu_types.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace lucent::cuda_rt {

// Shared by the C++23 scene adapter and the CUDA C++20 translation unit.
#ifndef LUCENT_CUDA_FEATURE_BITS_DEFINED
#define LUCENT_CUDA_FEATURE_BITS_DEFINED
enum CudaFeatureBit : uint32_t {
    kHasMedia = 1u << 0,
    kHasProceduralCloud = 1u << 1,
    kHasSSS = 1u << 2,
    kHasRealisticLens = 1u << 3,
    kHasHair = 1u << 4,
    kHasSpectral = 1u << 5,
    kHasCustomShapes = 1u << 6,
    kHasSdf = 1u << 7,
    kHasAnalyticCloud = 1u << 8,
    kVolumeOnly = 1u << 9,
    kHasRoughDiffuse = 1u << 10,
    kHasMicrograin = 1u << 11,
    kHasWaveOptics = 1u << 12,
    kHasAlphaMask = 1u << 13,
    kHasTangentWork = 1u << 14,
    kHasIridescent = 1u << 15,
    kHasDielectric = 1u << 16,
    kHasExitPupil = 1u << 17,
    kHasSimple = 1u << 18,
    kHasComplex = 1u << 19,
    kHasProceduralHair = 1u << 20,
    kHasLargeSdf = 1u << 21,
    kHasTransmissiveShadow = 1u << 22,
    kHasFacetBeams = 1u << 24,
    kHasLocalLights = 1u << 25,
    kHasFabric = 1u << 26,
    kHasHeterogeneousMedia = 1u << 27,
    kHasBakedCloudOnly = 1u << 28,
};
#endif

inline constexpr uint32_t kHasThinGlass = 1u << 29;
inline constexpr uint32_t cloud_slots = 8;
inline constexpr uint32_t cloud_macro_side = 32;
inline constexpr uint32_t cloud_macro_cells = cloud_macro_side * cloud_macro_side * cloud_macro_side;

struct alignas(8) CudaOffset {
    uint32_t x, y;
};

template <typename T> struct CudaView {
    const T* data;
    size_t size;
};

struct CudaSceneView {
    uint32_t baked_clouds;
    CudaView<GpuVertex> vertices;
    CudaView<GpuTriangle> triangles;
    CudaView<GpuSdfNode> sdf_nodes;
    CudaView<GpuSdfObject> sdf_objects;
    CudaView<GpuHairCurve> hair_curves;
    CudaView<GpuInstance> instances;
    CudaView<GpuAnimatedTransform> animated_transforms;
    CudaView<GpuMaterial> materials;
    CudaView<GpuTexture> textures;
    CudaView<lu_float4> texture_pixels;
    CudaView<GpuLight> lights;
    CudaView<float> mesh_light_cdfs;
    CudaView<float> env_marginal_cdf;
    CudaView<float> env_cond_cdf;
    CudaView<float> env_pdf_table;
    CudaView<GpuMedium> media;
    CudaView<GpuVolumeGridDesc> volume_grids;
    CudaView<float> volume_voxels;
    CudaView<float> volume_macro_majorants;
    CudaView<float> volume_macro_minorants;
    CudaView<GpuLensElement> lens_elements;
    CudaView<float> bokeh_marginal_cdf;
    CudaView<float> bokeh_cond_cdf;
    CudaView<GpuM06Node> m06_nodes;
    CudaView<GpuFacetPlane> facet_planes;
    CudaView<GpuFacetBeam> facet_beams;
    CudaView<uint32_t> facet_grid_offsets;
    CudaView<uint32_t> facet_grid_indices;
    CudaView<GpuCamera> camera;
    CudaView<CudaOffset> offsets;
    CudaView<float> light_cdf;
    CudaView<lu_float4> exit_pupils;
    CudaView<sobol::Tables> sobol_tables;
    CudaView<GpuBvhNode> tlas_nodes;
    CudaView<uint32_t> tlas_indices;
    CudaView<GpuBvhNode> blas_nodes;
    CudaView<uint32_t> blas_indices;
    CudaView<uint32_t> mesh_blas_root;
    CudaView<uint32_t> hair_blas_root;
};

struct CudaWaveConfig {
    uint32_t features, slots, roots;
    ForkPolicy fork_policy[2]; // even and odd sample indices
    GpuRenderParams params;
};

// All arrays are borrowed for a single epoch. In refinement, active pixels
// are ordered by decreasing spp so every sample consumes one prefix.
struct CudaFilm {
    lu_float4 *beauty, *albedo, *normal;
    GpuSplitAov* split;
    GpuAdaptiveState* states;
    GpuVisCell* visibility;
    const uint32_t *active, *refinement_spp;
};

struct CudaDeviceSummary {
    char name[256];
    uint64_t vram_mb;
    int sm_count, major, minor;
};

struct CudaSession;
bool device_summary(CudaDeviceSummary& out) noexcept;
CudaSession* create_session(const CudaSceneView& view, const CudaWaveConfig& cfg, std::string& error);
void destroy_session(CudaSession* session) noexcept;
bool render_epoch(CudaSession& session, const CudaWaveConfig& cfg, CudaFilm film, std::string& error);

} // namespace lucent::cuda_rt
