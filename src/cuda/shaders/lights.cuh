#pragma once

#include "media.cuh"
#include "lucent/scene/vis_cache.h"

namespace lucent::cuda_rt {
using namespace lucent;

// Sky/environment, spherical-quad/mesh area light sampling, and per-vertex local light guiding.

__device__ inline float mis(float a, float b) { return a > 0 ? 1 / (1 + sq(b / a)) : 0; }
__device__ inline float3 intensity(const Scene& s, GpuLight l, float2 uv) {
    return l.tex_idx == LU_INVALID_INDEX ? xyz(l.radiance) : xyz(l.radiance) * texture_value(s, l.tex_idx, uv, f3(0));
}
// Sample solar cap, upper and lower hemispheres with overlapping support.
inline constexpr float sun_prob = 0.4f, sky_prob = 0.5f, ground_prob = 1 - sun_prob - sky_prob;
__device__ inline float solar_cap(GpuLight l) { return 2 * sq(sinf(0.5f * clamp(l.dir_power.w, 1e-6f, pi / 2))); }
__device__ inline bool in_sun(GpuLight l, float3 d) {
    float3 delta = d - xyz(l.dir_power);
    return dot(delta, delta) <= 2 * solar_cap(l);
}
__device__ inline float3 sky_direction(GpuLight l, float2 u) {
    float phi = tau * u.y;
    if (u.x < sun_prob) {
        float h = solar_cap(l) * (u.x / sun_prob);
        return frame(xyz(l.dir_power)) * f3(root(h * (2 - h)) * f2(cosf(phi), sinf(phi)), 1 - h);
    }
    float y = u.x < sun_prob + sky_prob ? (u.x - sun_prob) / sky_prob : (u.x - 1) / ground_prob;
    float3 d = polar(y, phi);
    return f3(d.x, d.z, d.y);
}
__device__ inline float air_mass(float y) { return 1 / sqrtf(sq(max(y, 0.0f)) + 0.001f); }
__device__ inline float3 environment(const Scene& s, GpuLight l, float3 d) {
    if (l.type != LIGHT_PHYSICAL_SKY) return intensity(s, l, latlong(d)) * l.radiance.w;
    float3 sun = xyz(l.dir_power), sunlight = xyz(l.radiance) * l.position_radius.w;
    float3 irradiance = sunlight * (tau * solar_cap(l));
    float mu = clamp(dot(d, sun), -1.0f, 1.0f);
    float3 rayleigh = f3(0.058f, 0.135f, 0.33f);
    float mie = 0.021f * clamp(l.radiance.w, 1.0f, 12.0f);
    float3 optical_depth = rayleigh + mie;
    float3 direct = exp(-optical_depth * air_mass(sun.y));
    float3 scattering = 1 - exp(-optical_depth * air_mass(d.y));
    float phase_r = 0.75f * (1 + mu * mu) / (2 * tau);
    float phase_m = phase(mu, 0.78f);
    float3 incident = irradiance * exp(optical_depth * (-0.5f * air_mass(sun.y))) * saturate(1 + 8 * sun.y);
    float3 sky = incident * scattering * (rayleigh * phase_r + mie * phase_m) / optical_depth;
    if (d.y >= 0) return in_sun(l, d) ? sky + sunlight * direct : sky;
    float3 ground = xyz(l.position_radius) / pi * (irradiance * direct * max(0.0f, sun.y) + incident * 0.1f);
    return mix(sky, ground, smoothstep(0.0f, 1.0f, -d.y * 16));
}
__device__ inline float environment_pdf(const Scene& s, const GpuRenderParams& p, GpuLight l, float3 wi) {
    if (l.type == LIGHT_PHYSICAL_SKY) {
        float density = wi.y >= 0 ? sky_prob : ground_prob;
        if (in_sun(l, wi)) density += sun_prob / solar_cap(l);
        return density / tau;
    }
    if (!p.env_width || !p.env_height) return 1 / (2 * tau);
    uint2 size = u2(p.env_width, p.env_height);
    uint2 i = min(u2(latlong(wi) * f2(size)), size - 1);
    float sine = length(xz(wi));
    return sine > 0 ? s.env_pdf_table[i.y * p.env_width + i.x] / (tau * pi * sine) : 0;
}

// Spherical rectangle inversion (Ureña et al.). For distant or skewed
// rectangles, use area sampling; evaluation uses the identical criterion.
struct SphQuad {
    float2 lo, hi, b;
    float z, start, omega;
};
__device__ inline float spherical_integral(float x, float z, float2 b) {
    float2 a = asin(clamp(b * (x / length(f2(x, z))), -1.0f, 1.0f));
    return a.x + a.y;
}
__device__ inline SphQuad spherical_quad(Transform tr, float3 ref) {
    float3 x = normalize(tr.linear[0]), y = normalize(tr.linear[1]);
    float3 d = tr.offset - ref - tr.linear[0] - tr.linear[1];
    SphQuad q = {};
    q.z = fabsf(dot(d, cross(x, y)));
    if (q.z < 1e-7f || fabsf(dot(x, y)) > 1e-5f) return q;
    q.lo = f2(dot(d, x), dot(d, y));
    q.hi = q.lo + 2 * f2(length(tr.linear[0]), length(tr.linear[1]));
    q.b = f2(-q.lo.y / length(f2(q.lo.y, q.z)), q.hi.y / length(f2(q.hi.y, q.z)));
    q.start = spherical_integral(q.lo.x, q.z, q.b);
    float omega = spherical_integral(q.hi.x, q.z, q.b) - q.start;
    if (omega > 1e-4f) q.omega = omega;
    return q;
}
__device__ inline float2 sample_quad(SphQuad q, float2 u) {
    if (q.omega == 0) return u;
    float a = q.start + q.omega * u.x, f = q.b.y + q.b.x * cosf(a), sn = sinf(a);
    float x = clamp(q.z * sn / sqrtf(max(1e-30f, f * f + (sq(q.b.x) - 1) * sn * sn)), q.lo.x, q.hi.x);
    float d = length(f2(x, q.z));
    float h = mix(q.lo.y / length(f2(d, q.lo.y)), q.hi.y / length(f2(d, q.hi.y)), u.y);
    float y = clamp(h * d / sqrtf(max(1e-30f, 1 - h * h)), q.lo.y, q.hi.y);
    return (f2(x, y) - q.lo) / (q.hi - q.lo);
}
__device__ inline float cap_width(Transform tr, float3 ref) {
    float3 x = tr.linear[0], y = tr.linear[1], z = tr.linear[2];
    float r2 = dot(x, x), tol = 1e-5f * r2;
    if (fabsf(dot(y, y) - r2) > tol || fabsf(dot(z, z) - r2) > tol || fabsf(dot(x, y)) > tol ||
        fabsf(dot(x, z)) > tol || fabsf(dot(y, z)) > tol)
        return 0;
    float3 d = tr.offset - ref;
    float d2 = dot(d, d);
    if (d2 < r2) return -1;
    float sin2 = r2 / d2;
    return sin2 / (1 + root(1 - sin2));
}

// For deforming instances the stored CDF remains a valid proposal; convert
// each sampled triangle probability using its instantaneous transformed area.
__device__ inline float area_pdf(const Scene& s, GpuLight l, Transform tr, float3 ref, float3 point, float3 n,
                                 uint32_t prim) {
    float density;
    if (l.type == LIGHT_AREA_RECT) {
        float omega = spherical_quad(tr, ref).omega;
        if (omega > 0) return 1 / omega;
        density = 0.25f / length(cross(tr.linear[0], tr.linear[1]));
    } else if (l.type == LIGHT_AREA_SPHERE) {
        float width = cap_width(tr, ref);
        if (width != 0) return width < 0 ? 1 / (2 * tau) : 1 / (tau * width);
        float3x3 f = frame(unit(tr.inverse * (point - tr.offset)));
        density = 1 / (2 * tau * length(cross(tr.linear * f[0], tr.linear * f[1])));
    } else {
        GpuTriangle tri = s.triangles[prim];
        float3 v = xyz(s.vertices[tri.i0].pos_u);
        float3 a = tr.linear * (xyz(s.vertices[tri.i1].pos_u) - v), b = tr.linear * (xyz(s.vertices[tri.i2].pos_u) - v);
        uint32_t i = l.cdf_offset + prim - l.tri_offset;
        density = 2 * (s.mesh_light_cdfs[i + 1] - s.mesh_light_cdfs[i]) / length(cross(a, b));
    }
    float3 d = point - ref;
    float c = fabsf(dot(unit(d), n));
    return c > 0 ? density * dot(d, d) / c : 0;
}
struct Direct {
    float3 wi, le;
    float distance, pdf;
    uint32_t delta;
    float3 light_pos, light_normal;
    uint32_t light_idx;
};

enum class Vertex { Surface, Volume, SubsurfaceExit };

using WfLightQ = vis::Replay;

__device__ inline bool vis_pilot(const Scene& s, const GpuRenderParams& p) {
    return s.vis_cells && has_local_lights(s) && p.adaptive_epoch == LU_ADAPTIVE_BASE &&
           vis::eligible(p.num_lights, p.local_light_cats);
}

__device__ inline float local_luma(float3 c) { return dot(c, f3(0.212671f, 0.715160f, 0.072169f)); }

__device__ inline uint32_t local_light_slot(const GpuRenderParams& p, uint32_t li) {
    return (p.local_light_slot_map[li >> 2] >> ((li & 3u) * 8u)) & 0xFFu;
}

__device__ inline float eval_sky_local_pdf(GpuLight l, float3 wi, float q_d, float q_u, float q_g) {
    float density = (wi.y >= 0.0f ? q_u : q_g) / tau;
    if (in_sun(l, wi)) density += q_d / (tau * solar_cap(l));
    return density;
}

__device__ inline float eval_prev_sky_pdf(const Scene& s, const GpuRenderParams& p, WfLightQ prev_q, float3 wi) {
    uint32_t id = p.env_light_idx;
    GpuLight env = s.lights[id];
    if (has_local_lights(s) && vis::eligible(p.num_lights, p.local_light_cats) && id < 16u) {
        uint32_t sl = local_light_slot(p, id);
        if (env.type == LIGHT_PHYSICAL_SKY && sl + 2u < 16u) {
            return eval_sky_local_pdf(env, wi, prev_q.pdf(sl), prev_q.pdf(sl + 1u), prev_q.pdf(sl + 2u));
        }
        if (sl < 16u) return prev_q.pdf(sl) * environment_pdf(s, p, env, wi);
    }
    return (s.light_cdf[id + 1] - s.light_cdf[id]) * environment_pdf(s, p, env, wi);
}

__device__ inline float eval_prev_area_pdf(const Scene& s, const GpuRenderParams& p, WfLightQ prev_q, uint32_t id,
                                           Transform tr, float3 ref, float3 pt, float3 n, uint32_t prim) {
    float cond = area_pdf(s, s.lights[id], tr, ref, pt, n, prim);
    if (has_local_lights(s) && vis::eligible(p.num_lights, p.local_light_cats) && id < 16u) {
        uint32_t sl = local_light_slot(p, id);
        if (sl < 16u) return prev_q.pdf(sl) * cond;
    }
    return (s.light_cdf[id + 1] - s.light_cdf[id]) * cond;
}

__device__ inline float projected_quad_solid_angle(Transform tr, float3 ref, float3 n_eff, bool two_sided) {
    if (two_sided) return spherical_quad(tr, ref).omega;
    float3 c[4] = {
        tr.offset + tr.linear * f3(-1, -1, 0) - ref,
        tr.offset + tr.linear * f3(1, -1, 0) - ref,
        tr.offset + tr.linear * f3(1, 1, 0) - ref,
        tr.offset + tr.linear * f3(-1, 1, 0) - ref,
    };
    float3 poly[8];
    int n_pts = 0;
    for (int i = 0; i < 4; ++i) {
        float3 a = c[i], b = c[(i + 1) & 3];
        float da = dot(n_eff, a), db = dot(n_eff, b);
        if (da >= 0.0f) poly[n_pts++] = a;
        if ((da >= 0.0f) != (db >= 0.0f)) {
            float denom = da - db;
            if (fabsf(denom) > 1e-8f) poly[n_pts++] = a + (b - a) * (da / denom);
        }
    }
    if (n_pts < 3) return 0.0f;
    for (int i = 0; i < n_pts; ++i) {
        float l = length(poly[i]);
        if (l < 1e-7f) return 0.0f;
        poly[i] /= l;
    }
    float acc = 0.0f;
    for (int i = 0; i < n_pts; ++i) {
        float3 a = poly[i], b = poly[(i + 1) % n_pts];
        float3 cr = cross(a, b);
        float sin_t = length(cr);
        if (sin_t < 1e-7f) continue;
        float ang = atan2f(sin_t, dot(a, b));
        acc += dot(n_eff, cr / sin_t) * ang;
    }
    return 0.5f * fabsf(acc);
}

__device__ inline Direct light_sample_cat(const Scene& s, const GpuRenderParams& p, uint32_t id, uint32_t sky_sub,
                                          float prob, float q_d, float q_u, float q_g, float3 ref, float time,
                                          float2 u) {
    GpuLight l = s.lights[id];
    if (l.type == LIGHT_POINT) {
        float3 d = xyz(l.position_radius) - ref;
        if (dot(d, d) <= sq(eps)) return {};
        return {normalize(d), xyz(l.radiance) / (2 * tau * dot(d, d)),
                length(d),    prob,
                true,         xyz(l.position_radius),
                f3(0),        id};
    }
    if (l.type == LIGHT_DIRECTIONAL)
        return {unit(xyz(l.dir_power)), xyz(l.radiance), far_t, prob, true, f3(0), f3(0), id};
    if (l.type == LIGHT_PHYSICAL_SKY) {
        float phi = tau * u.y;
        float3 wi;
        if (sky_sub == 0u) {
            float h = solar_cap(l) * u.x;
            float r = root(h * (2.0f - h));
            wi = frame(unit(xyz(l.dir_power))) * f3(r * cosf(phi), r * sinf(phi), 1.0f - h);
        } else {
            float y = (sky_sub == 1u) ? u.x : (u.x - 1.0f);
            float r = root(1.0f - y * y);
            wi = f3(r * cosf(phi), y, r * sinf(phi));
        }
        return {wi, environment(s, l, wi), far_t, eval_sky_local_pdf(l, wi, q_d, q_u, q_g), false, f3(0), f3(0), id};
    }
    if (l.type == LIGHT_ENVIRONMENT) {
        float3 wi;
        if (p.env_width && p.env_height) {
            float2 uv = sample2d(s.env_marginal_cdf, s.env_cond_cdf, p.env_width, p.env_height, u);
            float3 d = polar(cosf(pi * clamp(uv.y, 1e-6f, 1 - 1e-6f)), tau * uv.x - pi);
            wi = f3(d.x, d.z, d.y);
        } else
            wi = polar(1 - 2 * u.x, tau * u.y);
        return {wi, environment(s, l, wi), far_t, prob * environment_pdf(s, p, l, wi), false, f3(0), f3(0), id};
    }
    Transform tr = transform_at(s, s.instances[l.instance_idx], time);
    float3 point, n;
    float2 uv;
    uint32_t prim = 0;
    if (l.type == LIGHT_AREA_RECT) {
        uv = sample_quad(spherical_quad(tr, ref), u);
        point = tr.offset + tr.linear * f3(2 * uv - 1, 0);
        n = unit(transpose(tr.inverse) * f3(0, 0, 1));
    } else if (l.type == LIGHT_AREA_SPHERE) {
        float width = cap_width(tr, ref);
        float3 local = polar(1 - 2 * u.x, tau * u.y);
        if (width > 0) {
            float h = u.x * width;
            float3 d = tr.offset - ref;
            float3 wi = frame(unit(d)) * f3(root(h * (2 - h)) * f2(cosf(tau * u.y), sinf(tau * u.y)), 1 - h);
            float3 perp = cross(wi, d);
            float t = dot(wi, d) - root(dot(tr.linear[0], tr.linear[0]) - dot(perp, perp));
            local = unit(tr.inverse * (wi * t - d));
        }
        point = tr.offset + tr.linear * local;
        n = unit(transpose(tr.inverse) * local);
        uv = latlong(local);
    } else {
        Bin f = cdf_sample(s.mesh_light_cdfs + l.cdf_offset, l.tri_count, u.x);
        prim = l.tri_offset + f.index;
        GpuTriangle tri = s.triangles[prim];
        GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
        float r = sqrtf(f.fraction), x = 1 - r, y = r * (1 - u.y), z = r * u.y;
        float4 v = lu_f4(a.pos_u) * x + lu_f4(b.pos_u) * y + lu_f4(c.pos_u) * z;
        point = tr.offset + tr.linear * xyz(v);
        n = unit(transpose(tr.inverse) * cross(xyz(b.pos_u) - xyz(a.pos_u), xyz(c.pos_u) - xyz(a.pos_u)));
        uv = f2(v.w, a.normal_v.w * x + b.normal_v.w * y + c.normal_v.w * z);
    }
    float3 d = point - ref;
    if (dot(d, n) >= 0) return {};
    return {unit(d), intensity(s, l, uv), length(d), prob * area_pdf(s, l, tr, ref, point, n, prim), false, point, n,
            id};
}

__device__ inline Direct light_sample(const Scene& s, const GpuRenderParams& p, float3 ref, float time, float pick,
                                      float2 u) {
    uint32_t id = cdf_sample(s.light_cdf, p.num_lights, pick).index;
    GpuLight l = s.lights[id];
    float prob = s.light_cdf[id + 1] - s.light_cdf[id];
    if (l.type != LIGHT_PHYSICAL_SKY) return light_sample_cat(s, p, id, 0u, prob, 0, 0, 0, ref, time, u);
    float3 wi = sky_direction(l, u);
    return {wi, environment(s, l, wi), far_t, prob * environment_pdf(s, p, l, wi), false, f3(0), f3(0), id};
}

__device__ inline float3 eval_local_response(const Scene& s, Vertex kind, Ray r, uint32_t medium, const Hit& h,
                                             const Surface& bsdf, float3x3 basis, float3 w) {
    if (is_volume_only(s) || (has_media(s) && kind == Vertex::Volume)) {
        float ph = medium_phase(cloud_phase(s.media[medium]), dot(r.d, w));
        return f3(ph);
    }
    if (has_sss(s) && kind == Vertex::SubsurfaceExit) {
        float c = dot(h.ng, w);
        return c > 0.0f ? f3(c / pi) : f3(0);
    }
    float3 wi = transpose(basis) * w;
    if (has_sss(s) && bsdf.m->type == MAT_SUBSURFACE && wi.z * bsdf.wo.z <= 0.0f) return f3(0);
    Evaluation e = evaluate(bsdf, wi, h.hair_v);
    return (e.pdf > 0.0f && peak(e.value) > 0.0f) ? e.value : f3(0);
}

__device__ inline Direct sample_direct_light(const Scene& s, const GpuRenderParams& p, Vertex kind, Ray r, float3 point,
                                             uint32_t medium, const Hit& h, const Surface& bsdf, float3x3 basis,
                                             float pick, float2 u, WfLightQ& out_q, vis::Trial& trial) {
    if (!has_local_lights(s) || !vis::eligible(p.num_lights, p.local_light_cats)) {
        return light_sample(s, p, point, r.time, pick, u);
    }
    uint32_t n_lights = p.num_lights;
    uint32_t J = p.local_light_cats;
    float g[LU_VIS_CATEGORIES];
    float score[LU_VIS_CATEGORIES];
    uint8_t cat_light[LU_VIS_CATEGORIES];
    uint8_t cat_sub[LU_VIS_CATEGORIES];
    uint8_t cat_slot[LU_VIS_CATEGORIES];

    bool two_sided = (is_volume_only(s) || (has_media(s) && kind == Vertex::Volume));
    float3 n_eff = h.basis[2];
    float rho = 1.0f;
    if (has_sss(s) && kind == Vertex::SubsurfaceExit) {
        n_eff = h.ng;
        rho = 1.0f;
    } else if (!two_sided) {
        if (dot(n_eff, -r.d) < 0.0f) n_eff = -n_eff;
        uint32_t mt = bsdf.m->type;
        two_sided = (mt == MAT_WAVE_OPTICS || mt == MAT_ROUGH_DIELECTRIC || mt == MAT_SUBSURFACE || mt == MAT_HAIR ||
                     mt == MAT_PHASE_HG ||
                     ((mt == MAT_PRINCIPLED || (has_fabric(s) && mt == MAT_FABRIC)) && bsdf.m->k_extra.y > 0.0f));
        rho = max(local_luma(bsdf.color), 0.05f);
    }

    uint32_t j = 0u;
    float sum_s = 0.0f;
    for (uint32_t li = 0u; li < n_lights; ++li) {
        GpuLight l = s.lights[li];
        float p_g = s.light_cdf[li + 1u] - s.light_cdf[li];
        uint32_t sl = local_light_slot(p, li);
        if (l.type == LIGHT_PHYSICAL_SKY) {
            float3 sun = unit(xyz(l.dir_power));
            float s_d = max(
                0.0f, local_luma(eval_local_response(s, kind, r, medium, h, bsdf, basis, sun) * xyz(p.sky_sun_direct)));
            float cu = two_sided ? 0.5f : 0.5f * (1.0f + n_eff.y);
            float cg = two_sided ? 0.5f : 0.5f * (1.0f - n_eff.y);
            float s_u = max(0.0f, rho * p.sky_hemi_means.x * cu);
            float s_g = max(0.0f, rho * p.sky_hemi_means.y * cg);
            float g_sub[3] = {p_g * 0.4f, p_g * 0.5f, p_g * 0.1f};
            float s_sub[3] = {s_d, s_u, s_g};
            for (uint32_t k = 0u; k < 3u; ++k) {
                g[j] = g_sub[k];
                score[j] = finite_f(s_sub[k]) ? s_sub[k] : 0.0f;
                sum_s += score[j];
                cat_light[j] = uint8_t(li);
                cat_sub[j] = uint8_t(k);
                cat_slot[j] = uint8_t(sl + k);
                ++j;
            }
            continue;
        }
        float sc = 0.0f;
        if (l.type == LIGHT_POINT) {
            float3 d = xyz(l.position_radius) - point;
            float r2 = max(dot(d, d), 1e-6f);
            float3 w = d * rsqrtf(r2);
            sc = max(0.0f, local_luma(eval_local_response(s, kind, r, medium, h, bsdf, basis, w) * xyz(l.radiance)) /
                               (2.0f * tau * r2));
        } else if (l.type == LIGHT_DIRECTIONAL) {
            float3 w = unit(xyz(l.dir_power));
            sc = max(0.0f, local_luma(eval_local_response(s, kind, r, medium, h, bsdf, basis, w) * xyz(l.radiance)));
        } else if (l.type == LIGHT_ENVIRONMENT) {
            sc = max(0.0f, rho * p.sky_sun_direct.w);
        } else if (l.type == LIGHT_AREA_RECT) {
            Transform tr = transform_at(s, s.instances[l.instance_idx], r.time);
            float3 nl = unit(transpose(tr.inverse) * f3(0, 0, 1));
            if (dot(point - tr.offset, nl) > 0.0f) {
                float c_sa = projected_quad_solid_angle(tr, point, n_eff, two_sided);
                sc = max(0.0f, rho * local_luma(xyz(l.radiance)) * c_sa / pi);
            }
        } else if (l.type == LIGHT_AREA_SPHERE) {
            Transform tr = transform_at(s, s.instances[l.instance_idx], r.time);
            float3 to_c = tr.offset - point;
            float r2 = max(dot(to_c, to_c), 1e-6f);
            float3 axis = to_c * rsqrtf(r2);
            float cos_c = two_sided ? 0.5f : max(0.0f, dot(n_eff, axis));
            float det_m = fabsf(dot(tr.linear[0], cross(tr.linear[1], tr.linear[2])));
            float a_proj = pi * det_m * length(tr.inverse * axis);
            sc = max(0.0f, rho * local_luma(xyz(l.radiance)) * min(a_proj / r2, pi) * cos_c / pi);
        } else {
            auto gb = s.instances[l.instance_idx].bound;
            float3 to_c = xyz(gb) - point;
            float r2 = max(dot(to_c, to_c), gb.w * gb.w + 1e-4f);
            float cos_c = two_sided ? 0.5f : max(0.15f, dot(n_eff, to_c * rsqrtf(r2)));
            sc = max(0.0f, rho * local_luma(xyz(l.radiance)) * min(l.area / r2, pi) * cos_c / pi);
        }
        g[j] = p_g;
        score[j] = finite_f(sc) ? sc : 0.0f;
        sum_s += score[j];
        cat_light[j] = uint8_t(li);
        cat_sub[j] = 0;
        cat_slot[j] = uint8_t(sl);
        ++j;
    }

    float inv_s = (sum_s > 0.0f && finite_f(sum_s)) ? (1.0f / sum_s) : 0.0f;
    uint32_t normal = kind == Vertex::Volume ? 6u : vis::face(n_eff);
    GpuVisCell* cell = nullptr;
    if (s.vis_cells && p.adaptive_epoch != LU_UNIFORM)
        cell = s.vis_cells + vis::index(point - xyz(p.world_center_radius), normal);
    auto draw = vis::select(J, g, score, inv_s, cat_slot, pick, out_q,
                            p.adaptive_epoch == LU_ADAPTIVE_REFINEMENT ? cell : nullptr);
    if (cell && p.adaptive_epoch == LU_ADAPTIVE_BASE) trial = vis::visit(*cell, normal, draw, inv_s);
    uint32_t lid = uint32_t(cat_light[draw.category]);
    uint32_t sub = uint32_t(cat_sub[draw.category]);
    float cat_prob = draw.probability;
    float q_d = 0.0f, q_u = 0.0f, q_g = 0.0f;
    if (s.lights[lid].type == LIGHT_PHYSICAL_SKY) {
        uint32_t sl = local_light_slot(p, lid);
        q_d = out_q.pdf(sl);
        q_u = out_q.pdf(sl + 1u);
        q_g = out_q.pdf(sl + 2u);
    }
    return light_sample_cat(s, p, lid, sub, cat_prob, q_d, q_u, q_g, point, r.time, u);
}

__device__ inline float3 sky_radiance(const Scene& s, const GpuRenderParams& p, Ray r, float prev_pdf, float3 beta,
                                      WfLightQ prev_q, uint32_t refract_chain_len = 0u) {
    uint32_t id = p.env_light_idx;
    if (id < p.num_lights) {
        GpuLight env = s.lights[id];
        float weight = 1.0f;
        if (prev_pdf > 0.0f && (refract_chain_len == 0u || (env.type == LIGHT_PHYSICAL_SKY && in_sun(env, r.d)))) {
            float pdf = eval_prev_sky_pdf(s, p, prev_q, r.d);
            weight = mis(prev_pdf, pdf);
        }
        return beta * environment(s, env, r.d) * weight;
    }
    return f3(0);
}

__device__ inline float3 light_emission_mis(const Scene& s, const GpuRenderParams& p, const Hit& h, const Surface& bsdf,
                                            Ray r, float3 previous, float prev_pdf, float3 beta, WfLightQ prev_q) {
    GpuInstance inst = s.instances[h.id];
    if (inst.light_idx < p.num_lights && dot(h.ng, r.d) < 0) {
        uint32_t id = inst.light_idx;
        GpuLight light = s.lights[id];
        float weight = 1;
        if (prev_pdf > 0) {
            float pdf =
                eval_prev_area_pdf(s, p, prev_q, id, transform_at(s, inst, r.time), previous, h.p, h.ng, h.prim);
            weight = mis(prev_pdf, pdf);
        }
        return beta * intensity(s, light, h.uv) * weight;
    } else if (inst.material_idx != LU_INVALID_INDEX && inst.light_idx == LU_INVALID_INDEX && dot(h.ng, r.d) < 0) {
        uint32_t tex = bsdf.m->emission_tex_idx;
        return beta * (tex == LU_INVALID_INDEX ? xyz(bsdf.m->emission_const) : texture_value(s, tex, h.uv, h.p));
    }
    return f3(0);
}

} // namespace lucent::cuda_rt
