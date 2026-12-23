#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <numbers>
#include <string>

namespace lucent {

template <typename T> using Result = std::expected<T, std::string>;

inline constexpr float kPi = std::numbers::pi_v<float>;
inline constexpr float kTwoPi = 2.0f * kPi;
inline constexpr float kFourPi = 4.0f * kPi;
inline constexpr float kInvPi = std::numbers::inv_pi_v<float>;
inline constexpr float kInv2Pi = 0.5f * kInvPi;
inline constexpr float kInv4Pi = 0.25f * kInvPi;
inline constexpr float kHalfPi = 0.5f * kPi;
inline constexpr float kEpsilon = 1e-4f;
inline constexpr float kShadowEpsilon = 1e-4f;
inline constexpr float kInfinity = std::numeric_limits<float>::infinity();
inline constexpr float kOneMinusEpsilon = 0.99999994f;
inline constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;

[[nodiscard]] constexpr float sqr(float x) noexcept { return x * x; }
[[nodiscard]] constexpr float lerp(float a, float b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] constexpr float clamp01(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }
[[nodiscard]] inline float safe_sqrt(float x) noexcept { return std::sqrt(std::max(0.0f, x)); }
[[nodiscard]] inline float safe_acos(float x) noexcept { return std::acos(std::clamp(x, -1.0f, 1.0f)); }
[[nodiscard]] constexpr float deg_to_rad(float deg) noexcept { return deg * (kPi / 180.0f); }
[[nodiscard]] constexpr float rad_to_deg(float rad) noexcept { return rad * (180.0f / kPi); }
[[nodiscard]] inline bool is_finite(float x) noexcept { return std::isfinite(x); }

} // namespace lucent
