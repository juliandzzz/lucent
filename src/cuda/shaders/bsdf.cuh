#pragma once

#include "geometry.cuh"
#include "lucent/scene/wave_optics.h"

namespace lucent::cuda_rt {

// Material tags replace per-pipeline Metal specialization; the same kernel shades every surface.

// Belcour–Barla: integrate each Airy harmonic against analytic XYZ fits in
// reciprocal wavelength. Complex amplitudes retain the conductor phase shift.
__device__ inline float2 gaussian(float phase, float a, float mean, float variance) {
    return a * sqrt(tau * variance) * exp(-0.5f * variance * phase * phase) * f2(cos(mean * phase), sin(mean * phase));
}
__device__ inline float2 sensitivity(float opd, int j) {
    float p = tau * opd * 0.001f;
    float2 x = gaussian(p, 0.54856f, 1.6810f, 0.0043278f) + gaussian(p, 0.09747f, 2.2399f, 0.0045282f);
    float2 y = gaussian(p, 0.44201f, 1.7953f, 0.0093046f), z = gaussian(p, 0.52481f, 2.2084f, 0.0066121f);
    if (j == 0) return 3.2406f * x - 1.5372f * y - 0.4986f * z;
    if (j == 1) return -0.9689f * x + 1.8758f * y + 0.0415f * z;
    return 0.0557f * x - 0.2040f * y + 1.0570f * z;
}
__device__ inline float3 thin_film(float c, float ext, float ior, float thickness, float3 eta, float3 k,
                                   bool metallic) {
    if (c == 0) return f3(1);
    if (thickness <= 0 || ior == ext || ior <= 0)
        return metallic ? fresnel_conductor(c, eta / ext, k / ext, f3(1)) : f3(fresnel_dielectric(c, eta.x / ext));
    float sin2 = sq(ext) * (1 - c * c), ct = root(1 - sin2 / sq(ior));
    if (ct == 0) return f3(1);
    float opd = 2 * ior * thickness * ct;
    float3 result = f3(0);
    for (int j = 0; j < 3; ++j) {
        float2 coeff[2], step[2];
        for (int pol = 0; pol < 2; ++pol) {
            float2 r = amplitude(ext, c, f2(ior, 0), sin2, pol);
            float2 t = amplitude(ior, ct, f2(component(eta, j), component(k, j)), sin2, pol);
            float a = dot(r, r), b = dot(t, t), mean = a + sq(1 - a) * b / max(1e-8f, 1 - a * b);
            component(result, j) += 0.5f * mean;
            step[pol] = -product(r, t);
            coeff[pol] = f2(mean - 1, 0);
        }
        for (int m = 1; m <= 16 && m * opd < 5000; ++m) {
            coeff[0] = product(coeff[0], step[0]);
            coeff[1] = product(coeff[1], step[1]);
            component(result, j) += product(sensitivity(m * opd, j), coeff[0] + coeff[1]).x / sensitivity(0, j).x;
            if (max(length(coeff[0]), length(coeff[1])) < 1e-5f) break;
        }
    }
    return saturate(result);
}

struct Surface {
    const GpuMaterial* m;
    float roughness, metallic;
    float3 color, wo;
    float2 alpha;
    float eta, diffuse_prob, lambda_nm;
    uint delta;
};
__device__ inline Surface shading_surface(const Scene& s, Hit h, float3 wo, float lambda_nm) {
    const GpuMaterial& m = s.materials[s.instances[h.id].material_idx];
    float3 color =
        m.albedo_tex_idx == LU_INVALID_INDEX ? xyz(m.albedo_const) : texture_value(s, m.albedo_tex_idx, h.uv, h.p);
    float roughness =
        m.roughness_tex_idx == LU_INVALID_INDEX ? m.roughness : luma(texture_value(s, m.roughness_tex_idx, h.uv, h.p));
    float metallic = saturate(
        m.metallic_tex_idx == LU_INVALID_INDEX ? m.metallic : luma(texture_value(s, m.metallic_tex_idx, h.uv, h.p)));
    float aspect = sqrt(1 - 0.9f * clamp(m.hair_params.w, -1.0f, 1.0f));
    float2 alpha = max(0.001f, sq(roughness) * f2(1 / aspect, aspect));
    float eta = m.eta.x > 0 ? m.eta.x : 1.5f;
    if ((m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) && m.sss_dispersion.w > 1 && lambda_nm > 0)
        eta = cauchy_ior(eta, m.sss_dispersion.w, lambda_nm);
    if (wo.z < 0) eta = 1 / eta;
    bool delta = m.type == MAT_CONDUCTOR || m.type == MAT_DIELECTRIC || (m.type == MAT_ROUGH_DIELECTRIC && eta == 1) ||
                 (m.type == MAT_IRIDESCENT && roughness < 0.01f);
    float p = 0;
    if (m.type == MAT_PRINCIPLED) {
        float diff = (1 - metallic) * luma(color), spec = mix(0.08f * m.albedo_const.w, luma(color), metallic);
        p = clamp(diff / max(1e-6f, diff + spec), 0.0f, 0.95f);
    }
    if (m.type == MAT_WAVE_OPTICS) {
        alpha = f2(max(0.001f, sq(m.k_extra.w)));
        eta = 1; // The exit interface cancels refraction, including the roulette eta scale.
    }
    if (m.type == MAT_FABRIC) eta = 1; // Thin sheet: xyz(eta) encodes sheen, not refraction.
    return {&m, roughness, metallic, color, wo, alpha, eta, p, lambda_nm, delta};
}
__device__ inline Surface hwss_surface_at(const Surface& base, float lam_k) {
    Surface b = base;
    const GpuMaterial& m = *b.m;
    b.lambda_nm = lam_k;
    if ((m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) && m.sss_dispersion.w > 1.0f && lam_k > 0.0f) {
        float eta = cauchy_ior(m.eta.x > 0.0f ? m.eta.x : 1.5f, m.sss_dispersion.w, lam_k);
        b.eta = b.wo.z < 0.0f ? (1.0f / eta) : eta;
    }
    return b;
}

struct Fresnel {
    float3 reflected, transmitted;
    float probability;
};
__device__ inline Fresnel fresnel(const Surface& b, float c) {
    const GpuMaterial& m = *b.m;
    c = saturate(c);
    if (m.type == MAT_ROUGH_DIELECTRIC || m.type == MAT_DIELECTRIC || m.type == MAT_SUBSURFACE) {
        float f = fresnel_dielectric(c, b.eta);
        return {f3(f), (m.type == MAT_SUBSURFACE ? f3(1) : b.color) * (1 - f), f};
    }
    if (m.type == MAT_PRINCIPLED) {
        float3 f0 = mix(f3(0.08f * m.albedo_const.w), b.color, b.metallic);
        return {mix(f0, f3(1), pow5(1 - c)), f3(0), 1};
    }
    if (m.type == MAT_IRIDESCENT) {
        float3 f = f3(0), t = f3(0);
        if (b.metallic < 1) {
            float ext = b.wo.z > 0 ? 1 : 1 / b.eta;
            float3 a = thin_film(c, ext, m.eta.w, m.k_extra.w, f3(ext * b.eta), f3(0), false);
            f = (1 - b.metallic) * a;
            t = (1 - b.metallic) * (1 - a) * b.color;
        }
        if (b.metallic > 0) {
            float3 n = xyz(m.eta), k = xyz(m.k_extra);
            if (peak(n) <= 0) {
                n = f3(1);
                k = 2 * sqrt(max(0.0f, b.color) / max(1e-7f, 1 - b.color));
            }
            f += b.metallic * thin_film(c, 1, m.eta.w, m.k_extra.w, n, k, true);
        }
        return {f, t, peak(t) <= 0 ? 1 : luma(f) / luma(f + t)};
    }
    return {fresnel_conductor(c, xyz(m.eta), xyz(m.k_extra), b.color), f3(0), 1};
}

struct Evaluation {
    float3 value;
    float pdf;
};
struct Scatter {
    float3 wi, weight;
    float pdf;
    uint delta;
};

// Chiang/Marschner R, TT, TRT and geometric internal-reflection tail.
struct Fiber {
    float4 v, sn, cs, phi, prob;
    float3 attenuation[4];
    float scale, cdf_min;
};
__device__ inline Fiber fiber(const Surface& b, float h) {
    Fiber f;
    float bm = clamp(b.m->hair_params.x, 0.01f, 1.0f), bn = clamp(b.m->hair_params.y, 0.01f, 1.0f);
    f.v = sq(0.726f * bm + 0.812f * bm * bm + 3.7f * pow(bm, 20.0f)) * f4(1, 0.25f, 4, 4);
    f.scale = 0.6266571f * (0.265f * bn + 1.194f * bn * bn + 5.372f * pow(bn, 22.0f));
    float e = exp(-pi / f.scale);
    f.cdf_min = e / (1 + e);
    float eta = b.m->eta.x > 1 ? b.m->eta.x : 1.55f;
    float co = root(1 - sq(b.wo.z)), ct = root(1 - sq(b.wo.z / eta));
    h = clamp(h, -1.0f, 1.0f);
    float gamma = asin(clamp(h * co / (eta * ct), -1.0f, 1.0f)), a = fresnel_dielectric(co * root(1 - h * h), eta);
    float d = 5.969f + bn * (-0.215f + bn * (2.532f + bn * (-10.73f + bn * (5.574f + 0.245f * bn))));
    float3 k = log(max(b.color, 1e-8f)) / d;
    float3 tr = exp(-2 * k * k * cos(gamma) / ct), internal = tr * a;
    f.attenuation[0] = f3(a);
    f.attenuation[1] = tr * sq(1 - a);
    f.attenuation[2] = f.attenuation[1] * internal;
    f.attenuation[3] = f.attenuation[2] * internal / max(1e-8f, 1 - internal);
    f.phi = atan2(b.wo.y, b.wo.x) - 2 * asin(h) + f4(0, 1, 2, 3) * (2 * gamma + pi);
    float4 theta = atan2(b.wo.z, co) + f4(-2, 1, 4, 0) * b.m->hair_params.z;
    f.sn = sin(theta);
    f.cs = abs(cos(theta));
    for (uint j = 0; j < 4; ++j)
        component(f.prob, j) = luma(f.attenuation[j]);
    f.prob /= max(1e-20f, dot(f.prob, f4(1)));
    return f;
}
__device__ inline float longitudinal(float si, float ci, float so, float co, float v) {
    float a = ci * co / v, b = si * so / v, log_i0;
    if (a > 12) {
        float t = 1 / (8 * a);
        log_i0 = a - 0.5f * log(tau * a) + log(1 + t * (1 + t * (4.5f + t * 37.5f)));
    } else {
        float term = 1, sum = 1;
        for (int i = 1; i < 24; ++i) {
            term *= a * a / (4 * i * i);
            sum += term;
            if (term < 1e-8f * sum) break;
        }
        log_i0 = log(sum);
    }
    return exp(log_i0 - b - 1 / v) / (v * (1 - exp(-2 / v)));
}
__device__ inline Evaluation eval_fiber(const Fiber& f, float3 wi) {
    Evaluation out = {};
    for (int j = 0; j < 4; ++j) {
        float phi = atan2(wi.y, wi.x) - component(f.phi, j);
        float e = exp(-abs(phi - tau * round(phi / tau)) / f.scale);
        float az = j == 3 ? 1 / tau : e / (f.scale * sq(1 + e) * (1 - 2 * f.cdf_min));
        float pdf =
            az * longitudinal(wi.z, root(1 - wi.z * wi.z), component(f.sn, j), component(f.cs, j), component(f.v, j));
        out.value += f.attenuation[j] * pdf;
        out.pdf += component(f.prob, j) * pdf;
    }
    return out;
}
__device__ inline float3 sample_fiber(const Fiber& f, float2 u, float choice) {
    int j = 0;
    while (j < 3 && choice >= component(f.prob, j))
        choice -= component(f.prob, j++);
    float c = 1 + component(f.v, j) * log(mix(exp(-2 / component(f.v, j)), 1.0f, max(u.x, 1e-8f)));
    float si = -c * component(f.sn, j) + root(1 - c * c) * cos(tau * u.y) * component(f.cs, j);
    float r = saturate(choice / max(component(f.prob, j), 1e-30f));
    float t = clamp(mix(f.cdf_min, 1 - f.cdf_min, r), 1e-8f, 0.99999994f);
    return polar(si, j == 3 ? tau * r : component(f.phi, j) + f.scale * log(t / (1 - t)));
}

__device__ inline float phase(float c, float g) {
    c = clamp(c, -1.0f, 1.0f) * copysign(1.0f, g);
    float d = sq(1 - abs(g)) + 2 * abs(g) * (1 - c);
    return (1 - g) * (1 + g) / (2 * tau * d * sqrt(d));
}
__device__ inline float hg_cosine(float g, float u) {
    float x = 2 * u - 1;
    // In float precision avoid cancellation both near isotropy and near the HG pole.
    if (abs(g) > 0.5f) return (1 + g * g - sq((1 - g * g) / (1 + g * x))) / (2 * g);
    float n = 2 * x + g * (3 + x * x + g * (2 * x + g * (x * x - 1)));
    return n / (2 * sq(1 + g * x));
}
__device__ inline float3 sample_phase(float3 d, float g, float2 u) {
    return frame(d) * polar(clamp(hg_cosine(g, u.x), -1.0f, 1.0f), tau * u.y);
}
// Jendersie & d’Eon (2023): forward HG peak plus Draine side/backscatter.
struct CloudPhase {
    float g_hg, g_d, alpha, w_d;
};
__device__ inline CloudPhase cloud_phase(GpuMedium m) {
    if (m.cloud_params.x <= 0) return {m.g, 0, 0, 0};
    float d = clamp(m.cloud_params.x, 5.0f, 50.0f);
    return {exp(-0.0990567f / (d - 1.67154f)), exp(-2.20679f / (d + 3.91029f)) - 0.428934f,
            exp(3.62489f - 8.29288f / (d + 5.52825f)), exp(-0.599085f / (d - 0.641583f)) - 0.665888f};
}
__device__ inline float medium_phase(CloudPhase p, float c) {
    if (p.w_d == 0) return phase(c, p.g_hg);
    c = clamp(c, -1.0f, 1.0f);
    float draine = phase(c, p.g_d) * (1 + p.alpha * c * c) / (1 + p.alpha * (1 + 2 * sq(p.g_d)) / 3);
    return mix(phase(c, p.g_hg), draine, p.w_d);
}
__device__ inline float draine_cdf(float v, float q, float b) {
    return (1 + b * q * q) / v + b * v * (2 * q - v * v / 3);
}
__device__ inline float draine_cosine(CloudPhase p, float u) {
    // Invert the Draine CDF in v = sqrt(1 + g² - 2g cos(theta)).
    float g = p.g_d, q = 1 + g * g, b = p.alpha / (4 * g * g);
    float lo = 1 - g, hi = 1 + g;
    float target = mix(draine_cdf(hi, q, b), draine_cdf(lo, q, b), u);
    float v = (1 - g * g) / (1 + g * (2 * u - 1));
    for (int i = 0; i < 16; ++i) {
        float error = draine_cdf(v, q, b) - target;
        if (abs(error) < 1e-5f) break;
        if (error > 0)
            lo = v;
        else
            hi = v;
        float next = v + error * v * v / (1 + b * sq(q - v * v));
        v = next > lo && next < hi ? next : (lo + hi) / 2;
    }
    return (q - v * v) / (2 * g);
}
__device__ inline float3 sample_medium_phase(float3 d, CloudPhase p, float2 u) {
    float c = u.x < p.w_d ? draine_cosine(p, u.x / p.w_d) : hg_cosine(p.g_hg, (u.x - p.w_d) / (1 - p.w_d));
    return frame(d) * polar(clamp(c, -1.0f, 1.0f), tau * u.y);
}
__device__ inline float lambda_ggx(float3 w, float2 a) {
    float2 v = xy(w) * a;
    return 0.5f * (sqrt(1 + dot(v, v) / sq(w.z)) - 1);
}
__device__ inline float3 vndf(float3 wo, float2 a, float2 u) {
    float side = sign(wo.z);
    float3 v = normalize(f3(xy(wo) * a, wo.z) * side);
    float3 t = unit(f3(-v.y, v.x, 0), f3(1, 0, 0));
    float x = sqrt(u.x) * cos(tau * u.y), y = mix(root(1 - x * x), sqrt(u.x) * sin(tau * u.y), 0.5f * (1 + v.z));
    float3 m = t * x + cross(v, t) * y + v * root(1 - x * x - y * y);
    return normalize(f3(a * xy(m), max(0.0f, m.z))) * side;
}

__device__ inline float eon_loss(float cosine, float af, float r) {
    // The FON directional-albedo fit is in 1 - mu, not mu: G vanishes at normal incidence.
    const float x = 1 - abs(cosine);
    const float g = x * (0.0571085289f + x * (0.491881867f + x * (-0.332181442f + x * 0.0714429953f)));
    return max(0.f, 1 - af * (1 + r * g));
}

// Return f*pi so the cosine sampler's weight is exactly rho in the Lambert limit.
__device__ inline float3 eval_eon(float3 rho, float roughness, float3 wo, float3 wi) {
    const float r = saturate(roughness);
    if (r <= 1e-4f) return rho;
    constexpr float k1 = 0.5f - 2 / (3 * M_PI_F), k2 = 2.f / 3 - 28 / (15 * M_PI_F);
    const float af = 1 / (1 + k1 * r), avg = af * (1 + k2 * r);
    const float s = dot(wi, wo) - wi.z * wo.z;
    const float t = s > 0 ? max(abs(wi.z), abs(wo.z)) : 1;
    const float3 single = rho * (af * (1 + r * s / t));
    const float3 multiple = rho * rho * avg / (f3(1) - rho * (1 - avg));
    return single + multiple * (eon_loss(wo.z, af, r) * eon_loss(wi.z, af, r) / max(1e-6f, 1 - avg));
}

__device__ inline float pdf_eon(float3 wi) { return abs(wi.z) * M_1_PI_F; }

__device__ inline float3 sample_eon(float3 wo, float2 u) {
    float2 d = disk(u);
    return f3(d, root(1 - d.x * d.x - d.y * d.y)) * copysign(1.f, wo.z);
}

__device__ inline float3 diffuse_color(const Surface& b, float3 wi) { return eval_eon(b.color, b.roughness, b.wo, wi); }

__device__ inline float distribution_ggx(float3 wm, float2 alpha) {
    float3 m = f3(xy(wm) / alpha, wm.z);
    return M_1_PI_F / (alpha.x * alpha.y * sq(dot(m, m)));
}

// Scalar GGX reflection without Fresnel, shared by both layers and by the thin pane.
struct GgxReflection {
    float value, pdf;
};
__device__ inline GgxReflection ggx_reflection(float2 alpha, float3 wo, float3 wi, float3 wm) {
    float density = 0.25f * distribution_ggx(wm, alpha) / abs(wo.z);
    float masking = 1 + lambda_ggx(wo, alpha);
    return {density / (masking + lambda_ggx(wi, alpha)), density / masking};
}

// Square-root coordinates resolve the directional albedo peak at grazing incidence.
__device__ inline float charlie_albedo(float alpha, float mu) {
    const float a = saturate((sqrt(alpha) - 0.2f) / 0.8f) * 15;
    const float u = sqrt(saturate(mu)) * 31;
    const int i = min(int(a), 14), j = min(int(u), 30);
    const float lo = mix(kCharlieAlbedo[i][j], kCharlieAlbedo[i][j + 1], u - j);
    const float hi = mix(kCharlieAlbedo[i + 1][j], kCharlieAlbedo[i + 1][j + 1], u - j);
    return mix(lo, hi, a - i);
}

// Estevez & Kulla (2017), with the symmetric terminator softening on both legs.
__device__ inline float charlie_log_fit(float x, float t) {
    const float a = mix(21.5473f, 25.3245f, t), b = mix(3.82987f, 3.32435f, t);
    const float c = mix(0.19823f, 0.16801f, t), d = mix(-1.97760f, -1.27393f, t);
    return a / (1 + b * pow(max(x, 1e-6f), c)) + d * x + mix(-4.32054f, -4.85967f, t);
}

__device__ inline float charlie_lambda(float mu, float t) {
    const float l = mu < 0.5f ? charlie_log_fit(mu, t) : 2 * charlie_log_fit(0.5f, t) - charlie_log_fit(1 - mu, t);
    return exp(l * (1 + 2 * sq(sq(sq(1 - mu)))));
}

__device__ inline float charlie_reflection(float alpha, float hz, float mu_o, float mu_i) {
    const float inv = 1 / alpha, t = sq(1 - alpha);
    const float d = (2 + inv) * pow(max(1 - hz * hz, 1e-12f), 0.5f * inv) * (0.5f * M_1_PI_F);
    return d / (4 * mu_o * (1 + charlie_lambda(mu_o, t) + charlie_lambda(mu_i, t)));
}

struct Fabric {
    float2 warp_alpha;
    float alpha, scale, albedo_o, p_trans, p_sheen, p_yarn, p_diff;
};

__device__ inline Fabric fabric(const Surface& b) {
    const GpuMaterial& m = *b.m;
    const float perp = sq(clamp(m.k_extra.w, 0.06f, 0.95f));
    const float2 warp_alpha = f2(max(0.0025f, perp * (1 - 0.85f * m.hair_params.y)), perp);
    const float alpha = clamp(m.k_extra.x, 0.04f, 1.f);
    const float scale = peak(xyz(m.eta)) * m.eta.w;
    const float albedo_o = charlie_albedo(alpha, abs(b.wo.z));
    const float p_trans = clamp(m.k_extra.y * (1 - scale * albedo_o), 0.f, 0.8f);
    const float p_sheen = (1 - p_trans) * clamp(scale * (0.15f + 0.85f * albedo_o), 0.f, 0.5f);
    const float p_yarn = (1 - p_trans) * clamp(m.k_extra.z * 0.5f, 0.f, 0.35f);
    return {warp_alpha, alpha, scale, albedo_o, p_trans, p_sheen, p_yarn, 1 - p_trans - p_sheen - p_yarn};
}

__device__ inline Evaluation eval_fabric(const Surface& b, float3 wi) {
    const GpuMaterial& m = *b.m;
    const Fabric l = fabric(b);
    const float3 wo = b.wo, rho = saturate(b.color);
    const float trans = m.k_extra.y, yarn = m.k_extra.z;
    const float mu_o = abs(wo.z), mu_i = abs(wi.z);
    const float ts = saturate(1 - l.scale * max(l.albedo_o, charlie_albedo(l.alpha, mu_i)));
    const float ty = 1 - yarn * (0.04f + 0.96f * pow5(1 - min(mu_o, mu_i)));
    const float cosine = pdf_eon(wi);
    if (wo.z * wi.z < 0) return {rho * (trans * ts * ty * cosine), l.p_trans * cosine};

    const float3 h = normalize(wo + wi);
    float3 value = eval_eon(rho, b.roughness, wo, wi) * ((1 - trans) * ts * ty * cosine);
    float pdf = l.p_diff * cosine + l.p_sheen * (0.5f * M_1_PI_F);
    if (l.scale > 0) value += xyz(m.eta) * m.eta.w * charlie_reflection(l.alpha, h.z, mu_o, mu_i);
    if (yarn > 0) {
        const GgxReflection warp_lobe = ggx_reflection(l.warp_alpha, wo, wi, h);
        const GgxReflection weft_lobe = ggx_reflection(yx(l.warp_alpha), wo, wi, h);
        const float f = 0.04f + 0.96f * pow5(1 - saturate(dot(wo, h)));
        value += ts * yarn * f * mix(weft_lobe.value, warp_lobe.value, m.hair_params.x);
        pdf += l.p_yarn * mix(weft_lobe.pdf, warp_lobe.pdf, m.hair_params.x);
    }
    return {value, pdf};
}

__device__ inline float3 sample_fabric(const Surface& b, float2 u, float choice) {
    const Fabric l = fabric(b);
    const float3 wo = b.wo;
    if (choice < l.p_trans) return sample_eon(-wo, u);
    if (choice < l.p_trans + l.p_sheen) return polar(u.x, tau * u.y) * sign(wo.z);
    if (choice < l.p_trans + l.p_sheen + l.p_yarn) {
        const bool warp = choice < l.p_trans + l.p_sheen + l.p_yarn * b.m->hair_params.x;
        const float3 wi = reflect(-wo, vndf(wo, warp ? l.warp_alpha : yx(l.warp_alpha), u));
        // A rejected VNDF reflection is not a sample of the transmission lobe.
        return wo.z * wi.z > 0 ? wi : f3(0);
    }
    return sample_eon(wo, u);
}

struct GrainLayer {
    float3 color;
    float roughness, metallic, ior, alpha;
};
struct Micrograin {
    GrainLayer grain, substrate;
    float beta, aspect;
};
__device__ inline Micrograin micrograin(const Surface& b) {
    const GpuMaterial& m = *b.m;
    float alpha = clamp(sq(b.roughness) / max(0.25f, m.k_extra.w), 0.002f, 1.f);
    const float beta = -log1pf(-clamp(m.albedo_const.w, 0.f, 0.9999f));
    return {{b.color, b.roughness, b.metallic, m.k_extra.y, alpha},
            {xyz(m.eta), m.eta.w, m.k_extra.x, m.k_extra.z, max(0.001f, sq(m.eta.w))},
            beta,
            m.k_extra.w};
}

__device__ inline float diffuse_probability(GrainLayer l) {
    float diffuse = (1 - l.metallic) * luma(l.color);
    float spec = mix(sq((l.ior - 1) / (l.ior + 1)), luma(l.color), l.metallic);
    return min(0.9f, diffuse / max(1e-6f, diffuse + spec));
}

__device__ inline Evaluation eval_layer(GrainLayer l, float3 wo, float3 wi, float3 wm) {
    GgxReflection reflection = ggx_reflection(f2(l.alpha), wo, wi, wm);
    float c = saturate(dot(wo, wm));
    float3 f = mix(f3(fresnel_dielectric(c, l.ior)), fresnel_conductor(c, f3(0), f3(0), l.color), l.metallic);
    float body =
        (1 - l.metallic) * (1 - fresnel_dielectric(abs(wo.z), l.ior)) * (1 - fresnel_dielectric(abs(wi.z), l.ior));
    float3 diffuse = eval_eon(l.color, l.roughness, wo, wi) * (body * pdf_eon(wi));
    float p = diffuse_probability(l);
    return {f * reflection.value + diffuse, (1 - p) * reflection.pdf + p * pdf_eon(wi)};
}

__device__ inline float grain_transmittance(const Micrograin& m, float mu) {
    float k = sqrt(1 + sq(m.aspect) * (1 - sq(mu)) / max(1e-4f, sq(mu)));
    return exp(-m.beta * k);
}

__device__ inline Evaluation eval_micrograin(const Micrograin& m, float3 wo, float3 wi) {
    if (wo.z * wi.z <= 0) return {};
    float3 wm = normalize(wo + wi);
    Evaluation g = eval_layer(m.grain, wo, wi, wm), s = eval_layer(m.substrate, wo, wi, wm);
    float to = grain_transmittance(m, wo.z), ti = grain_transmittance(m, wi.z);
    // Each layer must be visible on both legs; the sampling PDF only conditions on wo.
    return {s.value * min(to, ti) + g.value * (1 - max(to, ti)), s.pdf * to + g.pdf * (1 - to)};
}

__device__ inline float3 sample_micrograin(const Micrograin& m, float3 wo, float2 u, float choice) {
    float to = grain_transmittance(m, wo.z);
    bool sub = choice < to;
    GrainLayer layer = sub ? m.substrate : m.grain;
    float diffuse_end = (sub ? 0.f : to) + (sub ? to : 1 - to) * diffuse_probability(layer);
    return choice < diffuse_end ? sample_eon(wo, u) : reflect(-wo, vndf(wo, f2(layer.alpha), u));
}

// Squared jinc. Factoring out the first two J1 zeros keeps the Chebyshev fit
// well-conditioned in float; beyond 8 use the asymptotic sine/cosine expansion.
__device__ inline float airy(float x) {
    if (x < 8) {
        const float z = sq(x), t = z / 32 - 1;
        const float p =
            0.281807970f +
            t * (-0.389858892f +
                 t * (0.229216553f +
                      t * (-0.078159131f + t * (0.017692980f + t * (-0.0028744465f +
                                                                    t * (0.0003529896f + t * (-0.0000343768f +
                                                                                              t * 0.00000266075f)))))));
        return sq((1 - z / 14.68197064f) * (1 - z / 49.21845632f) * p);
    }
    const float y = 8 / x, z = y * y;
    const float p = 1 + z * (0.00183105f + z * (-0.000035163965f + z * (0.00000245752f - z * 0.000000240337f)));
    const float q =
        0.046875f + z * (-0.00020026909f + z * (0.0000084492f + z * (-0.00000088229f + z * 0.00000010579f)));
    const float c = cos(x), s = sin(x);
    return 4 * M_1_PI_F * sq(((s - c) * p + (s + c) * y * q) / x) / x;
}

__device__ inline float moment(float n, float a, float b, float c) { return a / (3 + n) + b / (4 + n) + c / (6 + n); }

__device__ inline float percus_yevick(float u, float e) {
    const float inv = 1 / sq(sq(1 - e));
    const float a = sq(1 + 2 * e) * inv, b = -6 * e * sq(1 + 0.5f * e) * inv, c = 0.5f * e * a;
    const float z = sq(u);
    float g;
    if (u < 2) {
        // Expand sinc before integrating the hard-sphere direct correlation; the
        // trigonometric expression cancels through order u^5 at the origin.
        g = moment(0, a, b, c) -
            z * (moment(2, a, b, c) / 6 -
                 z * (moment(4, a, b, c) / 120 -
                      z * (moment(6, a, b, c) / 5040 -
                           z * (moment(8, a, b, c) / 362880 -
                                z * (moment(10, a, b, c) / 39916800 - z * moment(12, a, b, c) / 6227020800.f)))));
    } else {
        const float s = sin(u), d = cos(u);
        const float g1 = (s - u * d) / (z * u);
        const float g2 = (2 * u * s - (z - 2) * d - 2) / sq(z);
        const float g3 = (-sq(z) * d + 4 * ((3 * z - 6) * d + (z - 6) * u * s + 6)) / (sq(z) * z);
        g = a * g1 + b * g2 + c * g3;
    }
    return 1 / max(1e-3f, 1 + 24 * e * g);
}

// Plane mass relative to uncorrelated monodisperse Airy: integral x I(x) S(2x) dx / 2.
// Tensor Chebyshev interpolation (5 x 4 nodes in packing [0,.55] and p^2 [0,.35^2]),
// with a +.001 upper margin. Integrate I*(S-1) to x=100 and add the analytic Airy tail.
__device__ inline float diffraction_mass(float e, float p) {
    const float a = 1.0008674f + e * (-2.5553416f + e * (2.7450072f + e * (-2.0201353f + e * 1.0298973f)));
    const float b = 1.2022183f + e * (0.5368399f + e * (0.7443185f + e * (0.7348092f + e * 0.7907988f)));
    const float c = 1.9056150f + e * (-1.4371489f + e * (-10.428784f + e * (18.957375f - e * 53.334824f)));
    const float d = 3.9248441f + e * (2.5183471f + e * (43.234062f + e * (-114.89433f + e * 246.01160f)));
    return a + sq(p) * (b + sq(p) * (c + sq(p) * d));
}

__device__ inline float diffraction(float x, float packing, float spread) {
    float intensity = airy(x);
    if (spread > 0) intensity = 0.6f * intensity + 0.2f * (airy(x * (1 - spread)) + airy(x * (1 + spread)));
    return intensity * percus_yevick(2 * x, packing) * (0.25f * M_1_PI_F) / diffraction_mass(packing, spread);
}

// In x = kr |xy(wi) + xy(wo)| space, sample a Gaussian core, a folded Gaussian in
// x^2 (constant area Jacobian), and a Cauchy tail for the x^-3 Airy envelope.
inline constexpr float core = 0.45f, ring = 0.2f, tail = 0.3f, cosine_mix = 0.05f;
__device__ inline float ring_gaussian(float t) { return exp(-sq(t) / 32) * (0.39894228f / 4); }
__device__ inline float plane_pdf(float r2) {
    const float center = exp(-r2 / 8) * ((0.5f * M_1_PI_F) / 4);
    const float annulus = M_1_PI_F * (ring_gaussian(r2 - sq(M_PI_F)) + ring_gaussian(r2 + sq(M_PI_F)));
    const float wide = 4 * (0.5f * M_1_PI_F) / ((16 + r2) * sqrt(16 + r2));
    return core * center + ring * annulus + tail * wide;
}

__device__ inline float3 sample_diffraction(float3 wo, float2 u, float choice, float kr) {
    if (choice >= core + ring + tail) return sample_eon(wo, u);
    float phi = tau * u.y, r;
    if (choice < core) {
        r = sqrt(-8 * log(1 - u.x));
    } else if (choice < core + ring) {
        const float normal = sqrt(-2 * log(1 - u.x)) * cos(phi);
        r = sqrt(abs(sq(M_PI_F) + 4 * normal));
        phi = tau * (choice - core) / ring;
    } else {
        r = 4 * sqrt(1 / sq(1 - u.x) - 1);
    }
    const float x = r / kr * cos(phi) - wo.x, y = r / kr * sin(phi) - wo.y;
    // Outside the projected unit disk the mode is evanescent: a null event.
    return {x, y, copysign(root(1 - x * x - y * y), wo.z)};
}

__device__ inline float wave_kr(const Surface& b) {
    return tau * b.m->eta.w / (b.lambda_nm > 0 ? b.lambda_nm * 1e-3f : 0.55f);
}

__device__ inline wave_optics::Ballistic wave_ballistic(const GpuMaterial& m, float c, float lambda_nm) {
    const float trans = saturate(m.albedo_const.w);
    if (!lu_wave_coated(m.eta)) {
        const float t = trans * (1 - fresnel_dielectric(c, m.eta.x));
        return {f3(1 - t), f3(t), t};
    }
    const float glass = cauchy_ior(m.eta.x, m.sss_dispersion.w, lambda_nm);
    const float3 r = lambda_nm > 0 ? f3(wave_optics::reflectance(c, m.eta.y, m.eta.z, glass, lambda_nm))
                                   : thin_film(c, 1, m.eta.y, m.eta.z, f3(glass), f3(0), false);
    return wave_optics::coated(r, trans);
}

__device__ inline Evaluation eval_wave_optics(const Surface& b, float3 wi, float* proposal_sum = nullptr) {
    float3 wo = b.wo;
    float haze = b.m->k_extra.z, trans = saturate(b.m->albedo_const.w), kr = wave_kr(b);
    bool transmit = wo.z * wi.z < 0;
    // Thin pane: the exit face undoes refraction. Folding z maps both ballistic
    // events onto the same GGX reflection Jacobian, with net relative eta=1.
    if (transmit) wi.z = -wi.z;
    Evaluation e{};
    if (haze < 1) {
        const float3 wm = normalize(wo + wi);
        GgxReflection reflection = ggx_reflection(b.alpha, wo, wi, wm);
        const auto f = wave_ballistic(*b.m, saturate(dot(wo, wm)), b.lambda_nm);
        const float3 power = transmit ? f.transmission : f.reflection;
        e.value = b.color * (power * (1 - haze) * reflection.value);
        const float p = transmit ? f.transmit_prob : 1 - f.transmit_prob;
        e.pdf = (1 - haze) * p * reflection.pdf;
        if (proposal_sum) *proposal_sum += p * reflection.pdf;
    }
    if (haze > 0) {
        const float r2 = sq(kr) * (sq(wo.x + wi.x) + sq(wo.y + wi.y));
        const float d = transmit ? trans : 1 - trans;
        const float select = haze * d * abs(wi.z);
        const float density = sq(kr) * plane_pdf(r2) + cosine_mix * M_1_PI_F;
        float intensity = diffraction(sqrt(r2), b.m->k_extra.x, b.m->k_extra.y);
        e.value += b.color * (select * sq(kr) * intensity);
        e.pdf += select * density;
        if (proposal_sum) *proposal_sum += d * abs(wi.z) * density;
    }
    return e;
}

__device__ inline float3 sample_wave_optics(const Surface& b, float2 u, float choice, ForkEvent event) {
    float3 wo = b.wo;
    float haze = b.m->k_extra.z, trans = saturate(b.m->albedo_const.w);
    bool transmit;
    float3 wi;
    if (event == ForkEvent::Haze || (event == ForkEvent::Ordinary && choice < haze)) {
        const float side = event == ForkEvent::Haze ? choice : choice / haze;
        transmit = side < trans;
        wi = sample_diffraction(wo, u, transmit ? side / trans : (side - trans) / (1 - trans), wave_kr(b));
    } else {
        float3 wm = vndf(wo, b.alpha, u);
        wi = reflect(-wo, wm);
        const auto f = wave_ballistic(*b.m, saturate(dot(wo, wm)), b.lambda_nm);
        transmit =
            event == ForkEvent::Ballistic ? choice < f.transmit_prob : choice - haze < (1 - haze) * f.transmit_prob;
    }
    if (wo.z * wi.z <= 0) return f3(0);
    if (transmit) wi.z = -wi.z;
    return wi;
}

__device__ inline Evaluation evaluate(const Surface& b, float3 wi, float hair_v) {
    float3 wo = b.wo;
    if (b.m->type == MAT_HAIR) return eval_fiber(fiber(b, hair_v), wi);
    if (b.m->type == MAT_PHASE_HG) {
        float pdf = phase(dot(-wo, wi), b.m->eta.x);
        return {b.color * pdf, pdf};
    }
    if (b.delta || wi.z == 0 || wo.z == 0 || b.m->type == MAT_EMISSIVE_ONLY) return {};
    if (b.m->type == MAT_FABRIC) return eval_fabric(b, wi);
    if (b.m->type == MAT_MICROGRAIN) return eval_micrograin(micrograin(b), wo, wi);
    if (b.m->type == MAT_WAVE_OPTICS) return eval_wave_optics(b, wi);
    bool transmit = wo.z * wi.z < 0;
    if (b.m->type == MAT_DIFFUSE) {
        if (transmit) return {};
        float pdf = pdf_eon(wi);
        return {diffuse_color(b, wi) * pdf, pdf};
    }
    if (transmit && (b.eta == 1 ||
                     (b.m->type != MAT_ROUGH_DIELECTRIC && b.m->type != MAT_IRIDESCENT && b.m->type != MAT_SUBSURFACE)))
        return {};
    float3 wm = unit(wo + wi * (transmit ? b.eta : 1.0f));
    if (wm.z * wo.z < 0) wm = -wm;
    float co = dot(wo, wm), ci = dot(wi, wm);
    if (co <= 0 || wm.z == 0 || (transmit ? ci >= 0 : ci <= 0)) return {};
    Fresnel f = fresnel(b, co);
    float D = distribution_ggx(wm, b.alpha);
    float lo = lambda_ggx(wo, b.alpha), G1 = 1 / (1 + lo), G2 = 1 / (1 + lo + lambda_ggx(wi, b.alpha));
    float denom = co + b.eta * ci;
    if (transmit && denom == 0) return {};
    float jacobian = transmit ? abs(ci) * sq(b.eta) / sq(denom) : 0.25f / co;
    float density = D * co * jacobian / abs(wo.z);
    float3 value = (transmit ? f.transmitted / sq(b.eta) : f.reflected) * (density * G2);
    float pdf = (1 - b.diffuse_prob) * (transmit ? 1 - f.probability : f.probability) * density * G1;
    if (b.m->type == MAT_PRINCIPLED) {
        float transmission = (1 - pow5(1 - abs(wi.z))) * (1 - pow5(1 - abs(wo.z)));
        float body = (1 - b.metallic) * (1 - 0.08f * b.m->albedo_const.w) * transmission;
        value += diffuse_color(b, wi) * (body * pdf_eon(wi));
        pdf += b.diffuse_prob * pdf_eon(wi);
    }
    return {value, pdf};
}
__device__ inline Scatter sample_surface(const Surface& b, float hair_v, float2 u, float choice,
                                         ForkEvent event = ForkEvent::Ordinary, float* external = nullptr) {
    float3 wi, wo = b.wo;
    if (b.m->type == MAT_HAIR)
        wi = sample_fiber(fiber(b, hair_v), u, choice);
    else if (b.m->type == MAT_PHASE_HG)
        wi = sample_phase(-wo, b.m->eta.x, u);
    else if (wo.z == 0)
        return {};
    else if (b.m->type == MAT_FABRIC)
        wi = sample_fabric(b, u, choice);
    else if (b.m->type == MAT_MICROGRAIN)
        wi = sample_micrograin(micrograin(b), wo, u, choice);
    else if (b.m->type == MAT_WAVE_OPTICS) {
        wi = sample_wave_optics(b, u, choice, event);
        if (wi.z == 0) return {};
        float sum = 0;
        Evaluation e = eval_wave_optics(b, wi, external ? &sum : nullptr);
        if (e.pdf <= 0) return {};
        if (external) *external = e.pdf / sum;
        return {wi, e.value / e.pdf, e.pdf, false};
    } else if (b.m->type == MAT_DIFFUSE || choice < b.diffuse_prob) {
        wi = sample_eon(wo, u);
        if (b.m->type == MAT_DIFFUSE) return {wi, diffuse_color(b, wi), pdf_eon(wi), false};
    } else {
        float3 m = b.delta ? f3(0, 0, sign(wo.z)) : vndf(wo, b.alpha, u);
        float co = dot(wo, m);
        if (co <= 0) return {};
        Fresnel f = fresnel(b, co);
        bool transmit = event == ForkEvent::Transmit || (event == ForkEvent::Ordinary && choice >= f.probability);
        if (external) *external = transmit ? 1 - f.probability : f.probability;
        wi = transmit ? refract(-wo, m, 1 / b.eta) : reflect(-wo, m);
        if ((transmit ? wi.z * wo.z >= 0 : wi.z * wo.z <= 0)) return {};
        if (b.delta || (transmit && b.eta == 1)) {
            float3 w = transmit ? f.transmitted / ((1 - f.probability) * sq(b.eta)) : f.reflected / f.probability;
            return {wi, w, 0, true};
        }
    }
    Evaluation e = evaluate(b, wi, hair_v);
    if (e.pdf <= 0) return {};
    float3 weight = b.m->type == MAT_SUBSURFACE && wi.z * wo.z < 0 ? f3(1) : e.value / e.pdf;
    return {wi, weight, e.pdf, false};
}

__device__ inline Surface surface(const Scene& s, Hit h, float3 wo, float lambda_nm) {
    return shading_surface(s, h, wo, lambda_nm);
}

__device__ inline Scatter sample_surface_fork(const Surface& b, float hair_v, float2 u, float choice, ForkEvent event,
                                              float* external = nullptr) {
    return sample_surface(b, hair_v, u, choice, event, external);
}

} // namespace lucent::cuda_rt
