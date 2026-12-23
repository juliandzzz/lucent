#pragma once

#ifndef __METAL_VERSION__
#include <lucent/scene/gpu_types.h>
#endif

// Air / lossless film / glass. Shared by the CPU, Metal and CUDA thin-pane BSDFs.
#ifdef __METAL_VERSION__
namespace wave_optics {
using RGB = float3;
#elif defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
#include <algorithm>
#include <cmath>
namespace lucent::wave_optics {
using RGB = ::float3;
using std::clamp;
LU_HD inline float cos(float a) { return cosf(a); }
LU_HD inline float sqrt(float a) { return sqrtf(a); }
#else
#include <lucent/core/color.hpp>
namespace lucent::wave_optics {
using RGB = Color3f;
using std::clamp;
using std::cos;
using std::sqrt;
#endif

LU_HD inline float airy_power(float a, float b, float phase_cos) {
    // |(a + b exp(i phase)) / (1 + ab exp(i phase))|^2 for real Fresnel amplitudes.
    const float ab = a * b, interference = 2 * ab * phase_cos;
    return (a * a + b * b + interference) / (1 + ab * ab + interference);
}

LU_HD inline float reflectance(float c, float film, float thickness_nm, float glass, float wavelength_nm) {
    constexpr float four_pi = 12.566370614359172f;
    const float f2 = film * film, g2 = glass * glass;
    // Form n² - sin²(theta) without losing c² at grazing incidence when n = 1.
    const float fz2 = (f2 - 1) + c * c, gz2 = (g2 - 1) + c * c;
    if (c == 0 || fz2 <= 0 || gz2 <= 0) return 1;
    const float f = sqrt(fz2), g = sqrt(gz2);
    const float phase_cos = cos(four_pi * f * thickness_nm / wavelength_nm);
    const float s = airy_power((c - f) / (c + f), (f - g) / (f + g), phase_cos);
    const float p = airy_power((f2 * c - f) / (f2 * c + f), (g2 * f - f2 * g) / (g2 * f + f2 * g), phase_cos);
    return clamp(0.5f * (s + p), 0.f, 1.f);
}

struct Ballistic {
    RGB reflection, transmission;
    float transmit_prob;
};

LU_HD inline Ballistic coated(RGB r, float transmission) {
    // Absorption reduces power, not the probability mass of the GGX proposal.
#if defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
    const RGB t{(1 - r.x) * transmission, (1 - r.y) * transmission, (1 - r.z) * transmission};
    const float tr = t.x + t.y + t.z, re = r.x + r.y + r.z;
#else
    const RGB t = (RGB(1) - r) * transmission;
    const float tr = t.r + t.g + t.b, re = r.r + r.g + r.b;
#endif
    return {r, t, tr == 0 ? 0.f : clamp(tr / (tr + re), 0.05f, 0.95f)};
}

} // namespace wave_optics
