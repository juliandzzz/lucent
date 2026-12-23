#pragma once

#include <lucent/accel/accel.hpp>
#include <lucent/core/color.hpp>
#include <lucent/core/math.hpp>
#include <lucent/scene/scene.hpp>

#include <optional>

namespace lucent {

enum class TransportMode : uint8_t {
    Radiance = 0,   // Camera -> Light (standard path tracing)
    Importance = 1, // Light -> Camera (light tracer / BDPT light subpath)
};

struct BsdfEval {
    Color3f value{}; // f(wo, wi) * |cos(theta_i)| (for phase functions: albedo * p(wo, wi))
    float pdf = 0.0f;
    [[nodiscard]] bool is_valid() const noexcept { return pdf > 0.0f && !value.is_black(); }
};

struct BsdfSample {
    Vec3f wi{};       // sampled direction in local shading frame (or world for phase)
    Color3f weight{}; // f(wo, wi) * |cos(theta_i)| / pdf
    float pdf = 0.0f; // solid angle PDF (0 for pure Dirac delta)
    bool is_delta = false;
    bool is_transmission = false;
    float eta = 1.0f; // relative IOR (eta_t / eta_i) for adjoint/MIS tracking
    [[nodiscard]] bool is_valid() const noexcept { return !weight.is_black() && (is_delta || pdf > 0.0f); }
};

struct DenoisingGuide {
    Color3f albedo;
    Vec3f normal;
    bool continue_guide_chain = false;
    Color3f branch_tint = Color3f::white();
};

// wo and normal are world-space. The branch tint excludes radiance-mode eta scaling.
[[nodiscard]] DenoisingGuide eval_denoising_guide(const CompiledScene& scene, const SurfaceHit& hit, Vec3f wo,
                                                  const BsdfSample& sample = {}, float wavelength_nm = 0) noexcept;

[[nodiscard]] bool is_delta_material(const GpuMaterial& mat) noexcept;

// Local-frame BSDF evaluation & importance sampling (all directions outward in hit.shading_frame)
[[nodiscard]] BsdfEval eval_bsdf(const CompiledScene& scene, const SurfaceHit& hit, const Vec3f& wo_local,
                                 const Vec3f& wi_local, TransportMode mode = TransportMode::Radiance,
                                 float wavelength_nm = 0.0f,
                                 std::optional<float> cached_roughness = std::nullopt) noexcept;

[[nodiscard]] BsdfSample sample_bsdf(const CompiledScene& scene, const SurfaceHit& hit, const Vec3f& wo_local, Vec2f u,
                                     float u_lobe, TransportMode mode = TransportMode::Radiance,
                                     float wavelength_nm = 0.0f,
                                     std::optional<float> cached_roughness = std::nullopt) noexcept;

// Pre-sampling glass gate and conditional eye proposals. The external weight is not throughput.
[[nodiscard]] float clear_reflectance(const GpuMaterial& m, float cos_o) noexcept;
[[nodiscard]] BsdfSample sample_fork_bsdf(const CompiledScene& scene, const SurfaceHit& hit, Vec3f wo, Vec2f u,
                                          float choice, float wavelength_nm, ForkEvent event, float& weight) noexcept;

[[nodiscard]] Color3f eval_bsdf_albedo(const CompiledScene& scene, const SurfaceHit& hit) noexcept;
[[nodiscard]] float eval_bsdf_metallic(const CompiledScene& scene, const SurfaceHit& hit) noexcept;
[[nodiscard]] float eval_bsdf_roughness(const CompiledScene& scene, const SurfaceHit& hit,
                                        std::optional<float> cached = std::nullopt) noexcept;

// Standalone physics building blocks exposed for unit testing & volume integrators
[[nodiscard]] float eval_hg_phase(float cos_theta, float g) noexcept;
[[nodiscard]] Vec3f sample_hg_phase(const Vec3f& wo_world, float g, Vec2f u, float& out_pdf) noexcept;
// SIGGRAPH 2023 Jendersie & d'Eon Approximate Mie Cloud Phase Function (HG + Draine blend)
[[nodiscard]] float eval_mie_cloud_phase(float cos_theta, float droplet_diameter_um) noexcept;
[[nodiscard]] Vec3f sample_mie_cloud_phase(const Vec3f& wo_world, float droplet_diameter_um, Vec2f u,
                                           float& out_pdf) noexcept;
[[nodiscard]] Color3f eval_thin_film_fresnel(float cos_theta_i, float ext_ior, float film_ior, float film_thickness_nm,
                                             Color3f base_eta, Color3f base_k, bool is_conductor) noexcept;

} // namespace lucent
