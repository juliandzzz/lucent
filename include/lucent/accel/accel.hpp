#pragma once

#include <lucent/core/math.hpp>
#include <lucent/core/sampler.hpp>
#include <lucent/scene/scene.hpp>

#include <cstdint>
#include <vector>

namespace lucent {

struct SurfaceHit {
    float t = kInfinity;
    Vec3f position{};
    Vec3f geom_normal{};
    Frame shading_frame{};
    Vec2f uv{};
    Vec3f hair_tangent{}; // unit curve tangent for hair hits
    float hair_v = 0.5f;  // cross-section coordinate in [-1, 1] for hair
    uint32_t instance_idx = LU_INVALID_INDEX;
    uint32_t material_idx = LU_INVALID_INDEX;
    uint32_t light_idx = LU_INVALID_INDEX;
    uint32_t prim_idx = LU_INVALID_INDEX;
    uint32_t bvh_steps = 0;
    bool front_face = true;
    bool is_hair = false;
    bool is_medium_boundary = false;

    [[nodiscard]] bool valid() const noexcept { return instance_idx != LU_INVALID_INDEX && t < kInfinity; }
};

inline Bounds3f GpuBvhNode::bounds() const noexcept { return {{min_x, min_y, min_z}, {max_x, max_y, max_z}}; }

struct GpuBvhData {
    std::vector<GpuBvhNode> tlas_nodes;
    std::vector<uint32_t> tlas_indices;
    std::vector<GpuBvhNode> blas_nodes;
    std::vector<uint32_t> blas_indices;
    std::vector<uint32_t> mesh_blas_root;
    std::vector<uint32_t> hair_blas_root;
};

struct BvhTree {
    std::vector<BvhNode> nodes;
    std::vector<uint32_t> prim_indices;
    Bounds3f root_bounds{};

    void build(const std::vector<Bounds3f>& prim_bounds, const std::vector<Vec3f>& prim_centroids);
};

// SDF evaluation & sphere tracing (Feature E)
[[nodiscard]] float eval_sdf_distance(const CompiledScene& scene, uint32_t sdf_obj_idx, const Vec3f& local_p) noexcept;
[[nodiscard]] Vec3f eval_sdf_normal(const CompiledScene& scene, uint32_t sdf_obj_idx, const Vec3f& local_p) noexcept;
[[nodiscard]] bool intersect_sdf(const CompiledScene& scene, uint32_t sdf_obj_idx, const Ray& local_ray, float& out_t,
                                 Vec3f& out_normal, Vec2f& out_uv) noexcept;

// Cubic Bezier Hair Curve intersection (Feature P)
[[nodiscard]] Bounds3f hair_curve_bounds(const GpuHairCurve& c) noexcept;
[[nodiscard]] bool intersect_hair_curve(const GpuHairCurve& c, const Ray& local_ray, float& out_t, Vec3f& out_normal,
                                        Vec3f& out_tangent, Vec2f& out_uv, float& out_v) noexcept;

// Top-level + per-mesh / per-hair-set BLAS BVH2 acceleration structure
class AccelScene {
public:
    explicit AccelScene(const CompiledScene& scene);

    [[nodiscard]] const CompiledScene& scene() const noexcept { return m_scene; }

    // Closest-hit intersection with optional stochastic alpha masking (pass sampler != nullptr)
    [[nodiscard]] SurfaceHit intersect(const Ray& ray, Sampler* sampler = nullptr) const noexcept;

    // Fast any-hit shadow occlusion test (respects alpha masking and ignores medium-only boundaries)
    [[nodiscard]] bool occluded(const Ray& ray, Sampler* sampler = nullptr) const noexcept;

    // Volumetric shadow transmittance along ray [t_min, t_max] (surfaces block -> 0, volumes attenuate)
    [[nodiscard]] Color3f transmittance(const Ray& ray, uint32_t start_medium_idx, Sampler& sampler) const noexcept;

    [[nodiscard]] const BvhTree& tlas() const noexcept { return m_tlas; }

    // Roots use LU_INVALID_INDEX for empty BLASes. Child and leaf offsets are absolute; primitive IDs stay local.
    [[nodiscard]] GpuBvhData pack_gpu_bvh() const;

private:
    const CompiledScene& m_scene;
    BvhTree m_tlas;
    std::vector<BvhTree> m_mesh_blases;
    std::vector<BvhTree> m_hair_blases;
};

} // namespace lucent
