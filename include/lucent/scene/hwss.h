#pragma once

#ifndef __METAL_VERSION__
#include <lucent/scene/gpu_types.h>
#endif

// Ideal dispersive eye paths: one common reflection or one wavelength-specific Snell ray.
#ifdef __METAL_VERSION__
namespace hwss_delta {
using Vector = float3;
using RGB = float3;
using Lanes = float4;
struct Packet {
    Lanes w, pdf;
};
#elif defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
#include <algorithm>
#include <cmath>
namespace lucent::cuda_rt {
LU_HD float hwss_lambda(float hero_nm, unsigned k);
LU_HD float cauchy_ior(float nd, float abbe, float lambda_nm);
LU_HD ::float3 wavelength_to_rgb(float lambda_nm);
} // namespace lucent::cuda_rt
namespace lucent::hwss_delta {
using Vector = ::float3;
using RGB = ::float3;
using Lanes = ::float4;
struct Packet {
    Lanes w, pdf;
};
using cuda_rt::cauchy_ior;
using cuda_rt::hwss_lambda;
using cuda_rt::wavelength_to_rgb;
using std::max;
using std::min;
LU_HD inline float abs(float x) { return fabsf(x); }
LU_HD inline float sqrt(float x) { return sqrtf(x); }
LU_HD inline Vector operator/(Vector a, float b) { return {a.x / b, a.y / b, a.z / b}; }
LU_HD inline Vector normalize(Vector v) { return v / sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
// CUDA built-in vectors have named components but no subscript operator.
LU_HD inline float& at(Lanes& v, unsigned i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
#else
#include <lucent/core/color.hpp>
#include <lucent/core/math.hpp>
#include <array>
namespace lucent::hwss_delta {
using Vector = Vec3f;
using RGB = Color3f;
using Lanes = std::array<float, 4>;
using Packet = HwssPacket;
using std::abs;
using std::max;
using std::min;
using std::sqrt;
#endif

#if defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
#define HWSS_AT(v, i) at(v, i)
#else
#define HWSS_AT(v, i) (v)[i]
#endif

struct Sample {
    Packet packet;
    float lambda_nm, eta;
    Vector wi;
    RGB weight;
    bool transmitted;
};

LU_HD inline unsigned select_lane(Lanes mass, float total, float u, float lambda_nm) {
    float target = u * total;
    // A fixed wavelength order keeps the QMC map independent of the cyclic hero label.
    const unsigned first = (4u - unsigned((lambda_nm - 380.f) / 92.5f)) & 3u;
    unsigned last = 0;
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned k = (first + j) & 3u;
        if (!(HWSS_AT(mass, k) > 0)) continue;
        if (target < HWSS_AT(mass, k)) return k;
        target -= HWSS_AT(mass, k);
        last = k;
    }
    return last; // Roundoff at the upper endpoint must never select a TIR or inactive lane.
}

LU_HD inline Sample sample(Packet prefix, float lambda_nm, Vector wo, RGB color, float nd, float abbe, float branch,
                           float lane) {
    if (wo.z == 0) return {};
    const float c = min(abs(wo.z), 1.f);
    Lanes eta{}, ct{}, f{}, reflected{};
    float r = 0, t = 0;
    for (unsigned k = 0; k < 4; ++k) {
        if (HWSS_AT(prefix.pdf, k) <= 0) continue;
        const float n = cauchy_ior(nd > 0 ? nd : 1.5f, abbe, hwss_lambda(lambda_nm, k));
        const float e = wo.z < 0 ? 1 / n : n;
        HWSS_AT(eta, k) = e;
        const float z = e == 1 ? c : sqrt(max(0.f, 1 - (1 - c * c) / (e * e)));
        HWSS_AT(ct, k) = z;
        const float s = (c - e * z) / (c + e * z);
        const float p = (e * c - z) / (e * c + z);
        HWSS_AT(f, k) = z == 0 ? 1.f : 0.5f * (s * s + p * p);
        HWSS_AT(reflected, k) = HWSS_AT(prefix.pdf, k) * HWSS_AT(f, k);
        r += HWSS_AT(reflected, k);
        t += HWSS_AT(prefix.pdf, k) * (1 - HWSS_AT(f, k));
    }

    // Sample the smaller mass directly so a nearly certain event cannot round away its complement.
    if (r <= t ? branch < r / (r + t) : branch >= t / (r + t)) {
        // The next continuous BSDF samples lane zero. Relabel by p_k F_k / r without losing any lane.
        const unsigned hero = select_lane(reflected, r, lane, lambda_nm);
        Packet out = prefix;
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned k = (hero + j) & 3u;
            HWSS_AT(out.w, j) = HWSS_AT(prefix.w, k) * HWSS_AT(f, k) / r;
            HWSS_AT(out.pdf, j) = HWSS_AT(reflected, k) / r;
        }
        return {out, hwss_lambda(lambda_nm, hero), HWSS_AT(eta, hero), {-wo.x, -wo.y, wo.z}, RGB{1, 1, 1}, false};
    }

    Lanes score{};
    float total = 0;
    for (unsigned k = 0; k < 4; ++k) {
        if (HWSS_AT(prefix.pdf, k) <= 0 || HWSS_AT(f, k) == 1) continue;
        const RGB rgb = wavelength_to_rgb(hwss_lambda(lambda_nm, k));
#if defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
        const float y = 0.212671f * rgb.x + 0.715160f * rgb.y + 0.072169f * rgb.z;
#else
        const float y = 0.212671f * rgb.r + 0.715160f * rgb.g + 0.072169f * rgb.b;
#endif
        HWSS_AT(score, k) = abs(HWSS_AT(prefix.w, k)) * (1 - HWSS_AT(f, k)) * y;
        total += HWSS_AT(score, k);
    }
    if (!(total > 0)) return {};
    const unsigned k = select_lane(score, total, lane, lambda_nm);
    const float e = HWSS_AT(eta, k);
    const Vector wi = normalize(Vector{-wo.x / e, -wo.y / e, wo.z < 0 ? HWSS_AT(ct, k) : -HWSS_AT(ct, k)});
    // t = sum(p) P(transmit). Only color and the radiance Jacobian belong in beta.
    Packet out = prefix;
    HWSS_AT(out.w, 0) = HWSS_AT(prefix.w, k) * (1 - HWSS_AT(f, k)) / (t * (HWSS_AT(score, k) / total));
    HWSS_AT(out.pdf, 0) = 1;
    for (unsigned j = 1; j < 4; ++j) {
        HWSS_AT(out.w, j) = 0;
        HWSS_AT(out.pdf, j) = 0;
    }
    return {out, hwss_lambda(lambda_nm, k), e, wi, color / (e * e), true};
}

#undef HWSS_AT
} // namespace hwss_delta
