#pragma once

#include "cuda_math.cuh"
#include "lucent/core/sobol.h"

namespace lucent::cuda_rt {

inline constexpr float pi = M_PI_F, tau = 2.0f * M_PI_F, eps = 1e-4f, far_t = 1e20f;

// Shared with cuda_bridge.h, with bit indices matching the Metal pipeline constants.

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

using FeatureBit = CudaFeatureBit;

struct Scene {
    const GpuInstance* instances;
    const GpuVertex* vertices;
    const GpuTriangle* triangles;
    const GpuMaterial* materials;
    const GpuTexture* textures;
    const lu_float4* texture_pixels;
    const GpuLight* lights;
    const float* mesh_light_cdfs;
    const float* env_marginal_cdf;
    const float* env_cond_cdf;
    const float* env_pdf_table;
    const GpuMedium* media;
    const GpuVolumeGridDesc* volume_grids;
    const float* volume_voxels;
    const GpuSdfNode* sdf_nodes;
    const GpuSdfObject* sdf_objects;
    const GpuHairCurve* hair_curves;
    const GpuLensElement* lens_elements;
    const float* bokeh_marginal_cdf;
    const float* bokeh_cond_cdf;
    const GpuAnimatedTransform* animated_transforms;
    const GpuCamera* camera;
    const uint2* offsets;
    const float* light_cdf;
    const float* volume_macro_majorants;
    cudaTextureObject_t cloud_textures[8];
    const lu_float4* exit_pupils;
    const GpuFacetPlane* facet_planes;
    const GpuFacetBeam* facet_beams;
    const uint32_t* facet_grid_offsets;
    const uint32_t* facet_grid_indices;
    const GpuM06Node* m06_nodes;
    const sobol::Tables* sobol_tables;
    GpuVisCell* vis_cells;
    const float* volume_macro_minorants;
    const GpuBvhNode* tlas_nodes;
    const uint32_t* tlas_indices;
    uint32_t tlas_node_count;
    const GpuBvhNode* blas_nodes;
    const uint32_t* blas_indices;
    const uint32_t* mesh_blas_root;
    const uint32_t* hair_blas_root;
    uint32_t feature_mask;
};

LU_HD inline bool has_media(const Scene& s) { return (s.feature_mask & kHasMedia) != 0; }
LU_HD inline bool has_procedural_cloud(const Scene& s) { return (s.feature_mask & kHasProceduralCloud) != 0; }
LU_HD inline bool has_sss(const Scene& s) { return (s.feature_mask & kHasSSS) != 0; }
LU_HD inline bool has_realistic_lens(const Scene& s) { return (s.feature_mask & kHasRealisticLens) != 0; }
LU_HD inline bool has_hair(const Scene& s) { return (s.feature_mask & kHasHair) != 0; }
LU_HD inline bool has_spectral(const Scene& s) { return (s.feature_mask & kHasSpectral) != 0; }
LU_HD inline bool has_custom_shapes(const Scene& s) { return (s.feature_mask & kHasCustomShapes) != 0; }
LU_HD inline bool has_sdf(const Scene& s) { return (s.feature_mask & kHasSdf) != 0; }
LU_HD inline bool has_analytic_cloud(const Scene& s) { return (s.feature_mask & kHasAnalyticCloud) != 0; }
LU_HD inline bool is_volume_only(const Scene& s) { return (s.feature_mask & kVolumeOnly) != 0; }
LU_HD inline bool has_rough_diffuse(const Scene& s) { return (s.feature_mask & kHasRoughDiffuse) != 0; }
LU_HD inline bool has_micrograin(const Scene& s) { return (s.feature_mask & kHasMicrograin) != 0; }
LU_HD inline bool has_wave_optics(const Scene& s) { return (s.feature_mask & kHasWaveOptics) != 0; }
LU_HD inline bool has_alpha_mask(const Scene& s) { return (s.feature_mask & kHasAlphaMask) != 0; }
LU_HD inline bool has_tangent_work(const Scene& s) { return (s.feature_mask & kHasTangentWork) != 0; }
LU_HD inline bool has_iridescent(const Scene& s) { return (s.feature_mask & kHasIridescent) != 0; }
LU_HD inline bool has_dielectric(const Scene& s) { return (s.feature_mask & kHasDielectric) != 0; }
LU_HD inline bool has_exit_pupil(const Scene& s) { return (s.feature_mask & kHasExitPupil) != 0; }
LU_HD inline bool has_simple(const Scene& s) { return (s.feature_mask & kHasSimple) != 0; }
LU_HD inline bool has_complex(const Scene& s) { return (s.feature_mask & kHasComplex) != 0; }
LU_HD inline bool has_procedural_hair(const Scene& s) { return (s.feature_mask & kHasProceduralHair) != 0; }
LU_HD inline bool has_large_sdf(const Scene& s) { return (s.feature_mask & kHasLargeSdf) != 0; }
LU_HD inline bool has_transmissive_shadow(const Scene& s) { return (s.feature_mask & kHasTransmissiveShadow) != 0; }
LU_HD inline bool has_facet_beams(const Scene& s) { return (s.feature_mask & kHasFacetBeams) != 0; }
LU_HD inline bool has_local_lights(const Scene& s) { return (s.feature_mask & kHasLocalLights) != 0; }
LU_HD inline bool has_fabric(const Scene& s) { return (s.feature_mask & kHasFabric) != 0; }
LU_HD inline bool has_heterogeneous_media(const Scene& s) { return (s.feature_mask & kHasHeterogeneousMedia) != 0; }
LU_HD inline bool has_baked_cloud_only(const Scene& s) { return (s.feature_mask & kHasBakedCloudOnly) != 0; }

LU_HD inline float sq(float x) { return x * x; }
LU_HD inline float root(float x) { return sqrt(max(0.0f, x)); }
LU_HD inline float peak(float3 c) { return max(c.x, max(c.y, c.z)); }
// Fast math can fold isfinite away; test IEEE-754 exponent bits directly.
LU_HD inline bool finite_rgb(float3 c) { return all((as_uint(c) & 0x7f800000u) != 0x7f800000u); }
LU_HD inline bool finite_f(float x) { return (as_uint(x) & 0x7f800000u) != 0x7f800000u; }
LU_HD inline float luma(float3 c) { return dot(c, f3(0.2126f, 0.7152f, 0.0722f)); }
LU_HD inline float3 unit(float3 v, float3 fallback = f3(0, 0, 1)) {
    return dot(v, v) > 1e-20f ? normalize(v) : fallback;
}
LU_HD inline float3x3 frame(float3 n) {
    float s = copysign(1.0f, n.z), a = -1.0f / (s + n.z), b = n.x * n.y * a;
    return float3x3(f3(1 + s * n.x * n.x * a, s * b, -s * n.x), f3(b, s + n.y * n.y * a, -n.y), n);
}
LU_HD inline float3 polar(float z, float phi) { return f3(root(1 - z * z) * f2(cos(phi), sin(phi)), z); }
LU_HD inline float2 latlong(float3 d) { return f2((atan2(d.z, d.x) + pi) / tau, acos(clamp(d.y, -1.0f, 1.0f)) / pi); }
LU_HD inline float2 disk(float2 u) {
    float2 a = u * 2 - 1;
    if (all(a == 0)) return f2(0);
    bool x = abs(a.x) > abs(a.y);
    float angle = pi * 0.25f * (x ? a.y / a.x : 2 - a.x / a.y);
    return (x ? a.x : a.y) * f2(cos(angle), sin(angle));
}

struct Ray {
    float3 o, d;
    float time;
};

LU_HD inline float2 interval(float3 o, float3 d, float3 lo, float3 hi) {
    float3 inv = 1.0f / select(d, copysign(f3(1e-30f), d), abs(d) < 1e-30f);
    float3 a = (lo - o) * inv, b = (hi - o) * inv;
    return f2(peak(min(a, b)), -peak(-max(a, b)));
}

__device__ inline uint hash32(uint x) { return sobol::hash(x); }
static __device__ __constant__ uint primes[64] = {
    2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,  61,  67,  71,  73,  79,
    83,  89,  97,  101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311};
struct Random {
    uint64_t state, inc;
    uint pixel, sample, dim, kind, spp, screen;
    sobol::PagePtr page;
    sobol::MaskPtr mask;
    uint child;
};
__device__ inline float pcg(Random& r) {
    uint64_t old = r.state;
    r.state = old * 6364136223846793005ull + r.inc;
    uint x = uint(((old >> 18) ^ old) >> 27), rot = uint(old >> 59);
    return float(((x >> rot) | (x << ((0u - rot) & 31))) >> 8) * 0x1p-24f;
}
__device__ inline sobol::PagePtr sobol_page(const Scene& s, const GpuRenderParams& p) {
    if (!p.sobol_use_pages) return nullptr;
    return p.adaptive_epoch == LU_ADAPTIVE_REFINEMENT ? &s.sobol_tables->refinement : &s.sobol_tables->base;
}

__device__ inline Random sampler_for(const Scene& s, uint2 xy, uint index, const GpuRenderParams& p,
                                     uint tail_salt = 0) {
    uint address = xy.x * 73856093u ^ xy.y * 19349663u;
    uint h = hash32(address ^ p.seed ^ tail_salt);
    bool blue = p.sampler_kind == SAMPLER_SOBOL && p.sobol_blue_noise;
    Random r = {0,
                uint64_t(p.seed) * 4 + 3,
                p.sampler_kind == SAMPLER_SOBOL ? address : h,
                index,
                0,
                p.sampler_kind,
                p.spp,
                blue ? sobol::screen_address(xy.x, xy.y) : 0u,
                sobol_page(s, p),
                blue ? &s.sobol_tables->mask : nullptr,
                0u};
    pcg(r);
    r.state += (uint64_t(h) << 32) | uint64_t(index + 1);
    pcg(r);
    return r;
}
__device__ inline float random1(Random& r) {
    uint d = r.dim++;
    if (r.kind == SAMPLER_SOBOL && d < sobol::Dimensions)
        return sobol::sample(r.sample, d, uint(r.inc >> 2), r.pixel, r.screen, r.page, r.mask, r.child);
    if (r.kind == SAMPLER_HALTON && d < 64) {
        uint base = primes[d], seed = r.pixel ^ (d * 2654435761u);
        float value = 0, weight = 1;
        uint i = 0;
        for (uint n = r.sample; n; n /= base) {
            weight /= base;
            value += weight * float((n % base + hash32(seed ^ (i++ * 0x9e3779b9u))) % base);
        }
        return fract(value + float(hash32(seed ^ 0xa5a5a5a5u) >> 8) * 0x1p-24f);
    }
    if (r.kind == SAMPLER_STRATIFIED && d < 16) {
        uint stratum = (r.sample + hash32(r.pixel ^ d * 0x9e3779b9u)) % r.spp;
        return min(0.99999994f, (float(stratum) + pcg(r)) / r.spp);
    }
    return pcg(r);
}
__device__ inline float2 random2(Random& r) {
    if (r.kind == SAMPLER_SOBOL) r.dim += r.dim & 1u;
    if (r.kind == SAMPLER_STRATIFIED && r.dim < 16) {
        uint n = max(1u, uint(sqrt(float(r.spp))));
        uint i = (r.sample + hash32(r.pixel ^ r.dim * 0x9e3779b9u)) % (n * n);
        r.dim += 2;
        float x = pcg(r);
        return min(0.99999994f, (f2(i % n, i / n) + f2(x, pcg(r))) / float(n));
    }
    float x = random1(r);
    return f2(x, random1(r));
}

__device__ inline float random1_at(Random& r, uint d) {
    if (r.kind != SAMPLER_SOBOL) return random1(r);
    if (d >= sobol::Dimensions) return pcg(r);
    return sobol::sample(r.sample, d, uint(r.inc >> 2), r.pixel, r.screen, r.page, r.mask, r.child);
}

__device__ inline float2 random2_at(Random& r, uint d) {
    if (r.kind != SAMPLER_SOBOL) return random2(r);
    float x = random1_at(r, d);
    return f2(x, random1_at(r, d + 1));
}

// Keep the within-bin variate separate: adding it to a large mesh index
// rounds away barycentric precision and can select a zero-area neighbor.
struct Bin {
    uint index;
    float fraction;
};
__device__ inline Bin cdf_sample(const float* cdf, uint n, float u) {
    uint lo = 0, hi = n;
    while (lo + 1 < hi) {
        uint m = (lo + hi) / 2;
        if (cdf[m] <= u)
            lo = m;
        else
            hi = m;
    }
    return {lo, saturate((u - cdf[lo]) / max(1e-20f, cdf[lo + 1] - cdf[lo]))};
}
__device__ inline float2 sample2d(const float* marginal, const float* conditional, uint w, uint h, float2 u) {
    Bin y = cdf_sample(marginal, h, u.y);
    Bin x = cdf_sample(conditional + y.index * (w + 1), w, u.x);
    float2 uv = f2(x.index, y.index) + f2(x.fraction, y.fraction);
    return min(0.99999994f, uv / f2(w, h));
}

struct Transform {
    float3x3 linear, inverse;
    float3 offset;
};
__device__ inline float3x3 linear_part(GpuMat4 m) {
    return transpose(float3x3(xyz(m.rows[0]), xyz(m.rows[1]), xyz(m.rows[2])));
}
__device__ inline float3 translation(GpuMat4 m) { return f3(m.rows[0].w, m.rows[1].w, m.rows[2].w); }
__device__ inline Transform transform_at(const Scene& s, GpuInstance inst, float time) {
    if (inst.animated_idx == LU_INVALID_INDEX)
        return {linear_part(inst.to_world), linear_part(inst.to_local), translation(inst.to_world)};
    GpuAnimatedTransform a = s.animated_transforms[inst.animated_idx];
    float t = saturate(time);
    float4 q = lu_f4(a.r0), b = lu_f4(a.r1);
    if (dot(q, b) < 0) b = -b;
    float theta = acos(saturate(dot(q, b)));
    q = theta < 0.031625f ? normalize(mix(q, b, t)) : (sin(theta * (1 - t)) * q + sin(theta * t) * b) / sin(theta);
    float3 x = xyz(q), v = mix(xyz(a.s0), xyz(a.s1), t);
    float3x3 m;
    for (uint i = 0; i < 3; ++i) {
        float3 e = f3(0);
        component(e, i) = 1;
        m[i] = e + 2 * cross(x, cross(x, e) + q.w * e);
    }
    return {float3x3(m[0] * v.x, m[1] * v.y, m[2] * v.z), transpose(float3x3(m[0] / v.x, m[1] / v.y, m[2] / v.z)),
            mix(xyz(a.t0), xyz(a.t1), t)};
}

// Analytic CIE 1931 fits and Fraunhofer d/F/C dispersion, as in core/color.hpp.
LU_HD inline float gauss(float x, float mu, float s1, float s2) {
    float t = (x - mu) * (x < mu ? s1 : s2);
    return exp(-0.5f * t * t);
}
LU_HD inline float3 wavelength_to_rgb(float lambda_nm) {
    float x = 1.056f * gauss(lambda_nm, 599.8f, 0.0264f, 0.0323f) +
              0.362f * gauss(lambda_nm, 442.0f, 0.0624f, 0.0374f) - 0.065f * gauss(lambda_nm, 501.1f, 0.0490f, 0.0382f);
    float y = 0.821f * gauss(lambda_nm, 568.8f, 0.0213f, 0.0247f) + 0.286f * gauss(lambda_nm, 530.9f, 0.0613f, 0.0322f);
    float z = 1.217f * gauss(lambda_nm, 437.0f, 0.0845f, 0.0278f) + 0.681f * gauss(lambda_nm, 459.0f, 0.0385f, 0.0725f);
    float r = 3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
    float g = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
    float b = 0.0556434f * x - 0.2040259f * y + 1.0572252f * z;
    return max(0.0f, f3(r, g, b)) * f3(2.10187144f, 3.20485173f, 3.38516579f);
}
LU_HD inline float cauchy_ior(float nd, float abbe_vd, float lambda_nm) {
    if (nd <= 1.0f || abbe_vd <= 1.0f || lambda_nm <= 0.0f) return nd;
    constexpr float kInvD2 = 1.0f / (587.56f * 587.56f);
    constexpr float kInvF2 = 1.0f / (486.13f * 486.13f);
    constexpr float kInvC2 = 1.0f / (656.27f * 656.27f);
    constexpr float kInvSpan = 1.0f / (kInvF2 - kInvC2);
    float lam = clamp(lambda_nm, 360.0f, 780.0f);
    float delta = ((nd - 1.0f) / abbe_vd) * (1.0f / (lam * lam) - kInvD2) * kInvSpan;
    return max(1.0001f, nd + delta);
}
LU_HD inline float hwss_lambda(float hero_nm, uint k) {
    float shifted = (hero_nm - 380.0f) + float(k) * (370.0f * 0.25f);
    return 380.0f + (shifted >= 370.0f ? shifted - 370.0f : shifted);
}
LU_HD inline float3 hwss_rgb(float hero_nm, float4 spec_w, float4 spec_pdf) {
    float denom = spec_pdf.x + spec_pdf.y + spec_pdf.z + spec_pdf.w;
    if (!(denom > 0.0f)) return f3(0);
    float3 c = f3(0);
    if (spec_w.x > 0.0f) c += wavelength_to_rgb(hwss_lambda(hero_nm, 0u)) * spec_w.x;
    if (spec_w.y > 0.0f) c += wavelength_to_rgb(hwss_lambda(hero_nm, 1u)) * spec_w.y;
    if (spec_w.z > 0.0f) c += wavelength_to_rgb(hwss_lambda(hero_nm, 2u)) * spec_w.z;
    if (spec_w.w > 0.0f) c += wavelength_to_rgb(hwss_lambda(hero_nm, 3u)) * spec_w.w;
    return c / denom;
}
LU_HD inline float3 hwss_mul(float lambda_nm, float4 spec_w, float4 spec_pdf) {
    return (lambda_nm > 0.0f) ? hwss_rgb(lambda_nm, spec_w, spec_pdf) : f3(1);
}
LU_HD inline bool hwss_collapsed(float4 spec_pdf) { return (spec_pdf.y + spec_pdf.z + spec_pdf.w) <= 0.0f; }
LU_HD inline void hwss_normalize(float4& spec_w, float4& spec_pdf) {
    if (spec_pdf.x > 0.0f) {
        float inv = 1.0f / spec_pdf.x;
        spec_w *= inv;
        spec_pdf *= inv;
    }
}

LU_HD inline float fresnel_dielectric(float c, float eta) {
    if (eta == 1) return 0;
    float t = root(1 - (1 - c * c) / sq(eta));
    if (t == 0) return 1;
    return 0.5f * (sq((c - eta * t) / (c + eta * t)) + sq((eta * c - t) / (eta * c + t)));
}
LU_HD inline float pow5(float x) { return sq(sq(x)) * x; }
LU_HD inline float2 product(float2 a, float2 b) { return a.x * b + a.y * f2(-b.y, b.x); }
LU_HD inline float2 ratio(float2 a, float2 b) { return product(a, b * f2(1, -1)) / max(1e-20f, dot(b, b)); }
LU_HD inline float2 amplitude(float n1, float c, float2 n2, float sin2, int pol) {
    if (all(n2 == 0)) return f2(-1, 0);
    float2 nn = product(n2, n2), z = nn - f2(sin2, 0);
    float2 q = sqrt(max(0.0f, 0.5f * (length(z) + f2(z.x, -z.x))));
    float2 a = pol ? nn * c : f2(n1 * c, 0), b = pol ? n1 * q : q;
    return ratio(a - b, a + b);
}
LU_HD inline float3 fresnel_conductor(float c, float3 eta, float3 k, float3 color = f3(1)) {
    if (peak(eta) <= 0) return mix(color, f3(1), pow5(1 - c));
    float3 f = f3(0);
    for (int j = 0; j < 3; ++j)
        for (int pol = 0; pol < 2; ++pol) {
            float2 r = amplitude(1, c, f2(component(eta, j), component(k, j)), 1 - c * c, pol);
            component(f, j) += 0.5f * dot(r, r);
        }
    return f;
}

} // namespace lucent::cuda_rt
