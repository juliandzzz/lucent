#pragma once

#include <lucent/core/math.hpp>

namespace lucent::warp {

[[nodiscard]] inline Vec2f square_to_concentric_disk(Vec2f u) noexcept {
    Vec2f offset = 2.0f * u - Vec2f{1.0f, 1.0f};
    if (offset.x == 0.0f && offset.y == 0.0f) return {0.0f, 0.0f};
    float r = 0.0f, theta = 0.0f;
    if (std::abs(offset.x) > std::abs(offset.y)) {
        r = offset.x;
        theta = (kPi * 0.25f) * (offset.y / offset.x);
    } else {
        r = offset.y;
        theta = kHalfPi - (kPi * 0.25f) * (offset.x / offset.y);
    }
    return {r * std::cos(theta), r * std::sin(theta)};
}

[[nodiscard]] inline Vec3f square_to_cosine_hemisphere(Vec2f u) noexcept {
    Vec2f d = square_to_concentric_disk(u);
    float z = safe_sqrt(1.0f - d.x * d.x - d.y * d.y);
    return {d.x, d.y, z};
}
[[nodiscard]] constexpr float cosine_hemisphere_pdf(float cos_theta) noexcept {
    return std::max(0.0f, cos_theta) * kInvPi;
}

[[nodiscard]] inline Vec3f square_to_uniform_hemisphere(Vec2f u) noexcept {
    float z = u.x;
    float r = safe_sqrt(1.0f - z * z);
    float phi = kTwoPi * u.y;
    return {r * std::cos(phi), r * std::sin(phi), z};
}
[[nodiscard]] constexpr float uniform_hemisphere_pdf() noexcept { return kInv2Pi; }

[[nodiscard]] inline Vec3f square_to_uniform_sphere(Vec2f u) noexcept {
    float z = 1.0f - 2.0f * u.x;
    float r = safe_sqrt(1.0f - z * z);
    float phi = kTwoPi * u.y;
    return {r * std::cos(phi), r * std::sin(phi), z};
}
[[nodiscard]] constexpr float uniform_sphere_pdf() noexcept { return kInv4Pi; }

[[nodiscard]] inline Vec3f square_to_uniform_cone(Vec2f u, float cos_theta_max) noexcept {
    float cos_theta = (1.0f - u.x) + u.x * cos_theta_max;
    float sin_theta = safe_sqrt(1.0f - cos_theta * cos_theta);
    float phi = kTwoPi * u.y;
    return {std::cos(phi) * sin_theta, std::sin(phi) * sin_theta, cos_theta};
}
[[nodiscard]] constexpr float uniform_cone_pdf(float cos_theta_max) noexcept {
    float denom = kTwoPi * (1.0f - cos_theta_max);
    return denom > 0.0f ? 1.0f / denom : 0.0f;
}

[[nodiscard]] constexpr float balance_heuristic(float pdf_a, float pdf_b) noexcept {
    float sum = pdf_a + pdf_b;
    return sum > 0.0f ? pdf_a / sum : 0.0f;
}
[[nodiscard]] constexpr float power_heuristic(float pdf_a, float pdf_b) noexcept {
    float a2 = pdf_a * pdf_a;
    float b2 = pdf_b * pdf_b;
    float sum = a2 + b2;
    return sum > 0.0f ? a2 / sum : 0.0f;
}

[[nodiscard]] inline Vec2f direction_to_equirect_uv(const Vec3f& d) noexcept {
    float u = (std::atan2(d.z, d.x) + kPi) * kInv2Pi;
    float v = safe_acos(d.y) * kInvPi;
    return {u, v};
}

[[nodiscard]] inline Vec3f equirect_uv_to_direction(Vec2f uv) noexcept {
    float phi = uv.x * kTwoPi - kPi;
    float theta = uv.y * kPi;
    float sin_theta = std::sin(theta);
    return {sin_theta * std::cos(phi), std::cos(theta), sin_theta * std::sin(phi)};
}

} // namespace lucent::warp
