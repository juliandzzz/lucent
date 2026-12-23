#pragma once

#include <lucent/core/color.hpp>
#include <lucent/core/math.hpp>
#include <lucent/scene/scene.hpp>

namespace lucent {

struct CameraRaySample {
    Ray ray{};
    Color3f weight = Color3f::white(); // throughput weight (accounts for vignetting / cos^4 / bokeh)
    float rr_scale = 1.0f;             // inverse camera pupil throughput scale for Russian Roulette
    float pdf_pos = 1.0f;
    float pdf_dir = 1.0f;
    bool valid = true;
};

struct CameraConnectSample {
    Vec3f wi{};       // unit direction from shading point toward camera lens
    Vec3f lens_pos{}; // world position on lens
    float distance = 0.0f;
    Vec2f raster_pos{}; // pixel coordinates in [0, width) x [0, height)
    Color3f weight{};   // We / pdf (splat contribution multiplier)
    float pdf = 0.0f;   // solid-angle PDF from ref_p
    bool valid = false;
};

// Generate a primary camera ray for continuous pixel coordinate (px, py) in [0, width) x [0, height)
[[nodiscard]] CameraRaySample generate_camera_ray(const CompiledScene& scene, Vec2f pixel_pos, Vec2f u_lens,
                                                  float u_time, float wavelength_nm = 0.0f,
                                                  float u_ghost = 0.5f) noexcept;

// Connect an arbitrary world-space vertex to the camera (used by LightTracer & BDPT)
[[nodiscard]] CameraConnectSample sample_camera_wi(const CompiledScene& scene, const Vec3f& ref_p, Vec2f u_lens,
                                                   float time = 0.0f, float wavelength_nm = 0.0f) noexcept;

// Evaluate camera ray PDFs for BDPT MIS
void eval_camera_pdf(const CompiledScene& scene, const Ray& ray, float& out_pdf_pos, float& out_pdf_dir) noexcept;

} // namespace lucent
