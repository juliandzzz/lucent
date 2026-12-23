#pragma once

#include <lucent/core/types.hpp>

#include <algorithm>
#include <cmath>

namespace lucent {

struct alignas(16) Color3f {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float _pad = 0.0f;

    constexpr Color3f() = default;
    constexpr explicit Color3f(float v) : r(v), g(v), b(v), _pad(0.0f) {}
    constexpr Color3f(float r_, float g_, float b_) : r(r_), g(g_), b(b_), _pad(0.0f) {}

    constexpr float& operator[](size_t i) noexcept { return i == 0 ? r : (i == 1 ? g : b); }
    constexpr float operator[](size_t i) const noexcept { return i == 0 ? r : (i == 1 ? g : b); }
    constexpr Color3f operator+(const Color3f& o) const noexcept { return {r + o.r, g + o.g, b + o.b}; }
    constexpr Color3f operator-(const Color3f& o) const noexcept { return {r - o.r, g - o.g, b - o.b}; }
    constexpr Color3f operator*(const Color3f& o) const noexcept { return {r * o.r, g * o.g, b * o.b}; }
    constexpr Color3f operator/(const Color3f& o) const noexcept { return {r / o.r, g / o.g, b / o.b}; }
    constexpr Color3f operator*(float s) const noexcept { return {r * s, g * s, b * s}; }
    constexpr Color3f operator/(float s) const noexcept {
        float inv = 1.0f / s;
        return {r * inv, g * inv, b * inv};
    }
    constexpr Color3f& operator+=(const Color3f& o) noexcept {
        r += o.r;
        g += o.g;
        b += o.b;
        return *this;
    }
    constexpr Color3f& operator-=(const Color3f& o) noexcept {
        r -= o.r;
        g -= o.g;
        b -= o.b;
        return *this;
    }
    constexpr Color3f& operator*=(const Color3f& o) noexcept {
        r *= o.r;
        g *= o.g;
        b *= o.b;
        return *this;
    }
    constexpr Color3f& operator*=(float s) noexcept {
        r *= s;
        g *= s;
        b *= s;
        return *this;
    }
    constexpr Color3f& operator/=(float s) noexcept {
        float inv = 1.0f / s;
        r *= inv;
        g *= inv;
        b *= inv;
        return *this;
    }

    [[nodiscard]] constexpr float luminance() const noexcept { return 0.212671f * r + 0.715160f * g + 0.072169f * b; }
    [[nodiscard]] constexpr float max_component() const noexcept { return std::max({r, g, b}); }
    [[nodiscard]] constexpr float average() const noexcept { return (r + g + b) * (1.0f / 3.0f); }
    [[nodiscard]] constexpr bool is_black() const noexcept { return r <= 0.0f && g <= 0.0f && b <= 0.0f; }
    [[nodiscard]] inline bool is_finite() const noexcept {
        return std::isfinite(r) && std::isfinite(g) && std::isfinite(b);
    }
    [[nodiscard]] constexpr Color3f clamp_non_negative() const noexcept {
        return {std::max(0.0f, r), std::max(0.0f, g), std::max(0.0f, b)};
    }
    [[nodiscard]] static constexpr Color3f black() noexcept { return {0.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Color3f white() noexcept { return {1.0f, 1.0f, 1.0f}; }
};

constexpr Color3f operator*(float s, const Color3f& c) noexcept { return c * s; }
constexpr Color3f lerp(const Color3f& a, const Color3f& b, float t) noexcept { return a * (1.0f - t) + b * t; }
inline Color3f exp_color(const Color3f& c) noexcept { return {std::exp(c.r), std::exp(c.g), std::exp(c.b)}; }

[[nodiscard]] inline float srgb_to_linear(float u) noexcept {
    if (u <= 0.04045f) return u / 12.92f;
    return std::pow((u + 0.055f) / 1.055f, 2.4f);
}
[[nodiscard]] inline float linear_to_srgb(float u) noexcept {
    u = clamp01(u);
    if (u <= 0.0031308f) return 12.92f * u;
    return 1.055f * std::pow(u, 1.0f / 2.4f) - 0.055f;
}
[[nodiscard]] inline Color3f srgb_to_linear(const Color3f& c) noexcept {
    return {srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b)};
}
[[nodiscard]] inline Color3f linear_to_srgb(const Color3f& c) noexcept {
    return {linear_to_srgb(c.r), linear_to_srgb(c.g), linear_to_srgb(c.b)};
}

// Physically inspired Planck blackbody color approximation for volumetric fire (kelvin in [800, 12000])
[[nodiscard]] inline Color3f blackbody_rgb(float kelvin) noexcept {
    float t = std::clamp(kelvin, 800.0f, 12000.0f) / 100.0f;
    float r = 1.0f, g = 1.0f, b = 1.0f;
    if (t <= 66.0f) {
        r = 1.0f;
        g = std::clamp((99.4708025861f * std::log(t) - 161.1195681661f) / 255.0f, 0.0f, 1.0f);
        b = t <= 19.0f ? 0.0f
                       : std::clamp((138.5177312231f * std::log(t - 10.0f) - 305.0447927307f) / 255.0f, 0.0f, 1.0f);
    } else {
        r = std::clamp(329.698727446f * std::pow(t - 60.0f, -0.1332047592f) / 255.0f, 0.0f, 1.0f);
        g = std::clamp(288.1221695283f * std::pow(t - 60.0f, -0.0755148492f) / 255.0f, 0.0f, 1.0f);
        b = 1.0f;
    }
    // Convert sRGB tint to linear and scale intensity via Stefan-Boltzmann-like normalized power
    Color3f linear = srgb_to_linear(Color3f{r, g, b});
    float scale = std::pow(std::max(0.0f, kelvin / 2500.0f), 4.0f);
    return linear * scale;
}

// Analytic CIE 1931 XYZ -> linear sRGB spectral sensitivity for Hero-Wavelength rendering
// Normalized over [380, 750] nm so a uniform white spectrum integrates to (1, 1, 1).
[[nodiscard]] inline Color3f wavelength_to_rgb(float lambda_nm) noexcept {
    auto gauss = [](float x, float mu, float s1, float s2) noexcept {
        float t = (x - mu) * (x < mu ? s1 : s2);
        return std::exp(-0.5f * t * t);
    };
    float x = 1.056f * gauss(lambda_nm, 599.8f, 0.0264f, 0.0323f) +
              0.362f * gauss(lambda_nm, 442.0f, 0.0624f, 0.0374f) - 0.065f * gauss(lambda_nm, 501.1f, 0.0490f, 0.0382f);
    float y = 0.821f * gauss(lambda_nm, 568.8f, 0.0213f, 0.0247f) + 0.286f * gauss(lambda_nm, 530.9f, 0.0613f, 0.0322f);
    float z = 1.217f * gauss(lambda_nm, 437.0f, 0.0845f, 0.0278f) + 0.681f * gauss(lambda_nm, 459.0f, 0.0385f, 0.0725f);
    float r = 3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
    float g = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
    float b = 0.0556434f * x - 0.2040259f * y + 1.0572252f * z;
    constexpr float kNormR = 2.10187144f;
    constexpr float kNormG = 3.20485173f;
    constexpr float kNormB = 3.38516579f;
    return Color3f{std::max(0.0f, r) * kNormR, std::max(0.0f, g) * kNormG, std::max(0.0f, b) * kNormB};
}

// Cauchy dispersion using Fraunhofer d (587.56nm), F (486.13nm), C (656.27nm) and Abbe number V_d
[[nodiscard]] inline float cauchy_ior(float nd, float abbe_vd, float lambda_nm) noexcept {
    if (nd <= 1.0f || abbe_vd <= 1.0f || lambda_nm <= 0.0f) return nd;
    constexpr float kInvD2 = 1.0f / (587.56f * 587.56f);
    constexpr float kInvF2 = 1.0f / (486.13f * 486.13f);
    constexpr float kInvC2 = 1.0f / (656.27f * 656.27f);
    constexpr float kInvSpan = 1.0f / (kInvF2 - kInvC2);
    float lam = std::clamp(lambda_nm, 360.0f, 780.0f);
    float delta = ((nd - 1.0f) / abbe_vd) * (1.0f / (lam * lam) - kInvD2) * kInvSpan;
    return std::max(1.0001f, nd + delta);
}

// 4-wavelength Hero Wavelength Spectral Sampling (Wilkie et al., EGSR 2014).
[[nodiscard]] inline float hwss_lambda(float hero_nm, uint32_t k) noexcept {
    const float shifted = (hero_nm - 380.0f) + float(k) * (370.0f * 0.25f);
    return 380.0f + (shifted >= 370.0f ? shifted - 370.0f : shifted);
}

struct HwssPacket {
    float w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float pdf[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    bool active = false;

    [[nodiscard]] float sum_pdf() const noexcept { return pdf[0] + pdf[1] + pdf[2] + pdf[3]; }
    [[nodiscard]] bool collapsed() const noexcept { return (pdf[1] + pdf[2] + pdf[3]) <= 0.0f; }
    void collapse_hero() noexcept {
        const float r = pdf[0] > 0.0f ? (w[0] / pdf[0]) : 0.0f;
        w[0] = r;
        w[1] = w[2] = w[3] = 0.0f;
        pdf[0] = 1.0f;
        pdf[1] = pdf[2] = pdf[3] = 0.0f;
    }
    void normalize() noexcept {
        if (pdf[0] > 0.0f) {
            const float inv = 1.0f / pdf[0];
            for (int k = 0; k < 4; ++k) {
                w[k] *= inv;
                pdf[k] *= inv;
            }
        }
    }
    [[nodiscard]] Color3f rgb(float hero_nm) const noexcept {
        if (!active || hero_nm <= 0.0f) return Color3f::white();
        const float denom = sum_pdf();
        if (!(denom > 0.0f)) return {};
        Color3f c{};
        for (uint32_t k = 0; k < 4; ++k) {
            if (w[k] > 0.0f) c += wavelength_to_rgb(hwss_lambda(hero_nm, k)) * w[k];
        }
        return c / denom;
    }
};

} // namespace lucent
