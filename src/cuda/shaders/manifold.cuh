#pragma once

#include "lights.cuh"
#include "lucent/scene/m06.h"

namespace lucent::cuda_rt {
using namespace lucent;

// Architectural Thin-Glass Transmittance, Flat-Faceted TIR Beams (M04), and Manifold NEE (M01 / SMS).
inline constexpr uint32_t kMneeMaxChain = 6u;
inline constexpr uint32_t kMneeMaxIterations = 7u;

__device__ inline float mnee_origin_eps(float3 p) {
    float s = max(fabsf(p.x), max(fabsf(p.y), fabsf(p.z)));
    return clamp(2e-5f * max(1.0f, s), 2e-5f, eps);
}

struct MneeMat2 {
    float a, b, c, d;
};
__device__ inline float mnee_det(MneeMat2 m) { return m.a * m.d - m.b * m.c; }
__device__ inline bool mnee_invert(MneeMat2 m, MneeMat2& out) {
    float dt = mnee_det(m);
    if (fabsf(dt) < 1e-14f || !finite_f(dt)) return false;
    float inv = 1.0f / dt;
    out = {m.d * inv, -m.b * inv, -m.c * inv, m.a * inv};
    return true;
}
__device__ inline MneeMat2 mnee_mul(MneeMat2 x, MneeMat2 y) {
    return {x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d, x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d};
}
__device__ inline MneeMat2 mnee_sub(MneeMat2 x, MneeMat2 y) { return {x.a - y.a, x.b - y.b, x.c - y.c, x.d - y.d}; }
__device__ inline float2 mnee_mulv(MneeMat2 m, float2 v) { return f2(m.a * v.x + m.b * v.y, m.c * v.x + m.d * v.y); }

__device__ inline bool mnee_is_dispersive(const GpuMaterial& m) {
    return (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) && m.sss_dispersion.w > 1.0f;
}

// Use |lambda_nm| so deferred negative wavelengths still evaluate Cauchy dispersion along caustic branches.
__device__ inline float mnee_dielectric_ior(const GpuMaterial& m, float lambda_nm) {
    float ior_d = m.eta.x > 0.0f ? m.eta.x : 1.5f;
    return cauchy_ior(ior_d, m.sss_dispersion.w, fabsf(lambda_nm));
}

__device__ inline float3 thin_glass_transmittance(const Scene& s, const Hit& h, float3 ray_dir, float lambda_nm) {
    uint32_t mat_idx = s.instances[h.id].material_idx;
    if (mat_idx == LU_INVALID_INDEX) return f3(0);
    const GpuMaterial& m = s.materials[mat_idx];
    float3 albedo =
        m.albedo_tex_idx == LU_INVALID_INDEX ? xyz(m.albedo_const) : texture_value(s, m.albedo_tex_idx, h.uv, h.p);
    float c = saturate(fabsf(dot(h.ng, ray_dir)));
    float ior = mnee_dielectric_ior(m, lambda_nm);
    float f = fresnel_dielectric(c, ior);
    return albedo * (1.0f - f);
}

__device__ inline float3 visibility(const Scene& s, const GpuRenderParams& p, Ray shadow, float end, uint32_t medium,
                                    float lambda_nm, Random& rng, uint32_t& caster_idx, float3& caster_hit_pos,
                                    float lo) {
    caster_idx = LU_INVALID_INDEX;
    caster_hit_pos = f3(0);
    if (!has_media(s) && !has_alpha_mask(s) && !has_transmissive_shadow(s))
        return occluded_opaque(s, shadow, end, lo) ? f3(0) : f3(1);
    float3 tr = f3(1), unused = f3(0);
    uint32_t steps = 0u;
    float seg_lo = lo;
    while (end > seg_lo && steps++ < 128u) {
        WfHit raw = closest_raw(s, shadow, end, rng, seg_lo);
        bool thin = false;
        if (raw.id != LU_INVALID_INDEX) {
            const GpuInstance& inst = s.instances[raw.id];
            bool is_med = is_volume_only(s) || (inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) != 0u;
            thin = has_transmissive_shadow(s) && (inst.flags & LU_INSTANCE_THIN_GLASS) != 0u;
            if (!is_med && !thin) {
                if (has_transmissive_shadow(s) && (inst.flags & LU_INSTANCE_REFRACTIVE_CASTER) != 0u) {
                    caster_idx = raw.id;
                    caster_hit_pos = shadow.o + shadow.d * raw.t;
                }
                return f3(0);
            }
        }
        if (has_media(s)) medium_segment(s, medium, shadow, raw.t, true, rng, tr, unused);
        if (raw.id == LU_INVALID_INDEX || peak(tr) <= 0 || !finite_rgb(tr)) break;
        Hit h = unpack_hit(s, shadow, raw, !thin);
        GpuInstance inst = s.instances[h.id];
        if (thin) {
            tr *= thin_glass_transmittance(s, h, shadow.d, lambda_nm);
            if (peak(tr) <= 0 || !finite_rgb(tr)) return f3(0);
        }
        if (has_media(s)) medium = on_side(p, inst, h.ng, shadow.d);
        if (all(h.p == shadow.o)) return f3(0);
        shadow.o = h.p;
        end -= h.t;
        seg_lo = mnee_origin_eps(h.p);
    }
    return tr;
}

struct MneeVertex {
    float3 p, n, ng;
    MneeMat2 block; // Curvature until this row is eliminated, then U for back substitution.
    float ior;
    uint32_t inst_side;
    __device__ inline uint32_t instance() const { return inst_side & 0x7fffffffu; }
    __device__ inline bool same_side(float cosine) const { return inst_side >> 31 ? cosine < 0 : cosine > 0; }
};
static_assert(sizeof(MneeVertex) == 60, "MNEE chain vertex layout mismatch");

struct RefractAnchor {
    float3 x0, p1;
    float q_c;
    uint32_t caster_idx, medium;
};

// Only the tangent projections of dn are needed by the diagonal block.
__device__ inline void mnee_curvature(MneeVertex& v, float3 ds, float3 dt) {
    ds -= v.n * dot(v.n, ds);
    dt -= v.n * dot(v.n, dt);
    float3x3 sf = frame(v.n);
    v.block = {dot(sf[0], ds), dot(sf[0], dt), dot(sf[1], ds), dot(sf[1], dt)};
}

__device__ inline float3 mnee_mapped_normal(const Scene& s, const GpuInstance& inst, float2 uv, float3 p, float3 n,
                                            float3 du, float3 dv) {
    float3 local = texture_value(s, inst.normal_tex_idx, uv, p) * 2 - f3(1);
    local.x *= inst.normal_strength;
    local.y *= inst.normal_strength;
    return unit(surface_frame(n, du, dv) * local, n);
}

// The compiler marks only spheres and triangle meshes as refractive casters. Preserve
// the shading normal even on UV-free replay: a normal map changes the Newton basin.
template <bool need_uv>
__device__ inline float2 mnee_unpack_hit(const Scene& s, WfHit h, float3 p, float time, MneeVertex& v) {
    const GpuInstance& inst = s.instances[h.id];
    Transform tr = transform_at(s, inst, time);
    float3x3 inv_t = transpose(tr.inverse);
    bool mapped = has_tangent_work(s) && inst.normal_tex_idx != LU_INVALID_INDEX && inst.normal_strength > 0;
    bool textured = need_uv && s.materials[inst.material_idx].albedo_tex_idx != LU_INVALID_INDEX;
    float2 uv = f2(0);
    v.p = p;
    if (inst.shape_type == SHAPE_SPHERE) {
        float3 n_loc = unit(tr.inverse * (p - tr.offset));
        float3 raw = inv_t * n_loc;
        float3 n = unit(raw);
        v.ng = n;
        if (mapped || textured) uv = latlong(n_loc);
        if (mapped) {
            float3 du = f3(-n_loc.z, 0, n_loc.x);
            n = mnee_mapped_normal(s, inst, uv, p, n, tr.linear * du, tr.linear * cross(n_loc, du));
        }
        v.n = dot(n, v.ng) >= 0 ? n : -n;
        float3x3 gf = frame(v.ng);
        float ln = max(length(raw), 1e-12f);
        float3 dp_s = tr.inverse * gf[0], dp_t = tr.inverse * gf[1];
        float3 ds = (inv_t * (dp_s - n_loc * dot(n_loc, dp_s))) / ln;
        float3 dt = (inv_t * (dp_t - n_loc * dot(n_loc, dp_t))) / ln;
        mnee_curvature(v, ds, dt);
        return uv;
    }

    GpuTriangle tri = s.triangles[s.offsets[h.id].x + h.prim];
    GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
    float3 e = xyz(b.pos_u) - xyz(a.pos_u), f = xyz(c.pos_u) - xyz(a.pos_u);
    float3 ng = unit(cross(e, f));
    v.ng = unit(inv_t * ng);
    float2 bary = h.uv;
    float w = 1 - bary.x - bary.y;
    float4 attr = lu_f4(a.normal_v) * w + lu_f4(b.normal_v) * bary.x + lu_f4(c.normal_v) * bary.y;
    float3 n = unit(inv_t * unit(xyz(attr), ng));
    if (dot(n, v.ng) < 0) n = -n;
    if (mapped || textured) uv = f2(a.pos_u.w * w + b.pos_u.w * bary.x + c.pos_u.w * bary.y, attr.w);
    if (mapped) {
        float2 st = f2(a.pos_u.w, a.normal_v.w);
        float2 t1 = f2(b.pos_u.w, b.normal_v.w) - st, t2 = f2(c.pos_u.w, c.normal_v.w) - st;
        float det = t1.x * t2.y - t1.y * t2.x;
        float3 du = f3(0), dv = f3(0);
        if (fabsf(det) > 1e-12f) {
            du = (t2.y * e - t1.y * f) / det;
            dv = (t1.x * f - t2.x * e) / det;
        }
        n = mnee_mapped_normal(s, inst, uv, p, n, tr.linear * du, tr.linear * dv);
    }
    v.n = dot(n, v.ng) >= 0 ? n : -n;
    v.block = {};
    float3 ln0 = xyz(a.normal_v), ln1 = xyz(b.normal_v), ln2 = xyz(c.normal_v);
    if (dot(ln0, ln0) > 1e-12f && dot(ln1, ln1) > 1e-12f && dot(ln2, ln2) > 1e-12f) {
        float3x3 gf = frame(v.ng);
        float3 vs = gf[0], vt = gf[1];
        float3 v0 = tr.offset + tr.linear * xyz(a.pos_u);
        float3 v1 = tr.offset + tr.linear * xyz(b.pos_u);
        float3 v2 = tr.offset + tr.linear * xyz(c.pos_u);
        float3 e1 = v1 - v0, e2 = v2 - v0;
        MneeMat2 J = {dot(e1, vs), dot(e2, vs), dot(e1, vt), dot(e2, vt)};
        MneeMat2 Jinv;
        if (mnee_invert(J, Jinv)) {
            float3 dp = v.p - v0;
            float2 st = mnee_mulv(Jinv, f2(dot(dp, vs), dot(dp, vt)));
            float3 a_raw = ln0 * (1.0f - st.x - st.y) + ln1 * st.x + ln2 * st.y;
            float3 v_raw = inv_t * a_raw;
            float len_raw = length(v_raw);
            if (len_raw > 1e-12f) {
                float sign_n = dot(v_raw, v.ng) >= 0.0f ? 1.0f : -1.0f;
                float3 dv_du = inv_t * (ln1 - ln0);
                float3 dv_dv = inv_t * (ln2 - ln0);
                float3 ds = (dv_du * Jinv.a + dv_dv * Jinv.c) * (sign_n / len_raw);
                float3 dt = (dv_du * Jinv.b + dv_dv * Jinv.d) * (sign_n / len_raw);
                mnee_curvature(v, ds, dt);
            }
        }
    }
    return uv;
}

__device__ inline bool mnee_trace_skip_thin(const Scene& s, Ray& r, float lo, float hi, WfHit& out, Random& rng) {
    float seg_lo = lo;
    for (uint32_t step = 0u; step < 16u && hi > seg_lo; ++step) {
        WfHit h = closest_raw(s, r, hi, rng, seg_lo);
        if (h.id == LU_INVALID_INDEX) return false;
        uint32_t flags = s.instances[h.id].flags;
        if ((flags & (LU_INSTANCE_MEDIUM_BOUNDARY | LU_INSTANCE_THIN_GLASS)) != 0u) {
            float3 p = r.o + r.d * h.t;
            if (all(p == r.o)) return false;
            r.o = p;
            hi -= h.t;
            seg_lo = mnee_origin_eps(p);
            continue;
        }
        out = h;
        return true;
    }
    return false;
}

__device__ inline bool mnee_eliminate(MneeVertex* chain, uint32_t k, float3 x0, float3 light_pos, float3 light_dir,
                                      float3 light_normal, bool is_infinite, bool is_area, float3* dxs, float& max_err,
                                      float& det_T) {
    // The upper block replaces the consumed curvature. Stage the two RHS components
    // in the displacement buffer until back substitution lifts them to world space.
    float2 prev_step = f2(0);
    float det_R = 0;
    float3 prev_s = f3(0), prev_t = f3(0);
    float3x3 cur_gf = frame(chain[0].ng);
    max_err = 0.0f;
    float prod_u = 1.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        MneeVertex& vi = chain[i];
        float3 vi_s = cur_gf[0], vi_t = cur_gf[1];
        float3x3 sf = frame(vi.n);
        float3 vi_ns = sf[0], vi_nt = sf[1];
        float3 x_prev = x0;
        if (i > 0u) x_prev = chain[i - 1u].p;
        float3 to_prev = x_prev - vi.p;
        float d_o = length(to_prev);
        if (d_o < 1e-7f) return false;
        float3 wo = to_prev / d_o;
        bool fin_next = (i + 1u < k) || !is_infinite;
        float d_i = 0.0f;
        float3 wi = light_dir;
        if (fin_next) {
            float3 x_next = light_pos;
            if (i + 1u < k) x_next = chain[i + 1u].p;
            float3 to_next = x_next - vi.p;
            d_i = length(to_next);
            if (d_i < 1e-7f) return false;
            wi = to_next / d_i;
        }
        float eta = (dot(vi.ng, wo) >= 0.0f) ? vi.ior : (1.0f / vi.ior);
        float3 h = wo + eta * wi;
        float H = length(h);
        if (H < 1e-6f) return false;
        float3 hh = h / H;
        float2 ci = f2(dot(hh, vi_ns), dot(hh, vi_nt));
        max_err = max(max_err, max(fabsf(ci.x), fabsf(ci.y)));
        float2 ri = -ci;
        MneeMat2 Ai = {0, 0, 0, 0};
        if (i > 0u) {
            float3 dwo_s = (prev_s - wo * dot(wo, prev_s)) / d_o;
            float3 dwo_t = (prev_t - wo * dot(wo, prev_t)) / d_o;
            float3 dhh_s = (dwo_s - hh * dot(hh, dwo_s)) / H;
            float3 dhh_t = (dwo_t - hh * dot(hh, dwo_t)) / H;
            Ai = {dot(dhh_s, vi_ns), dot(dhh_t, vi_ns), dot(dhh_s, vi_nt), dot(dhh_t, vi_nt)};
        }
        MneeMat2 Ci = {0, 0, 0, 0};
        float3x3 next_gf = float3x3(1);
        if (i + 1u < k) {
            next_gf = frame(chain[i + 1u].ng);
            float3 vn_s = next_gf[0], vn_t = next_gf[1];
            float3 dwi_s = (vn_s - wi * dot(wi, vn_s)) / d_i;
            float3 dwi_t = (vn_t - wi * dot(wi, vn_t)) / d_i;
            float3 es = eta * dwi_s, et = eta * dwi_t;
            float3 dhh_s = (es - hh * dot(hh, es)) / H;
            float3 dhh_t = (et - hh * dot(hh, et)) / H;
            Ci = {dot(dhh_s, vi_ns), dot(dhh_t, vi_ns), dot(dhh_s, vi_nt), dot(dhh_t, vi_nt)};
        } else {
            float3x3 lf = is_infinite ? frame(light_dir) : frame(is_area ? light_normal : wi);
            float3 es = is_infinite ? (eta * lf[0]) : (eta * (lf[0] - wi * dot(wi, lf[0])) / d_i);
            float3 et = is_infinite ? (eta * lf[1]) : (eta * (lf[1] - wi * dot(wi, lf[1])) / d_i);
            float3 dhh_s = (es - hh * dot(hh, es)) / H;
            float3 dhh_t = (et - hh * dot(hh, et)) / H;
            det_R = fabsf(mnee_det({dot(dhh_s, vi_ns), dot(dhh_t, vi_ns), dot(dhh_s, vi_nt), dot(dhh_t, vi_nt)}));
        }
        float3 dh_s = -(vi_s - wo * dot(wo, vi_s)) / d_o;
        float3 dh_t = -(vi_t - wo * dot(wo, vi_t)) / d_o;
        if (fin_next) {
            dh_s -= eta * (vi_s - wi * dot(wi, vi_s)) / d_i;
            dh_t -= eta * (vi_t - wi * dot(wi, vi_t)) / d_i;
        }
        float3 dhh_s = (dh_s - hh * dot(hh, dh_s)) / H;
        float3 dhh_t = (dh_t - hh * dot(hh, dh_t)) / H;
        float hn = dot(hh, vi.n);
        MneeMat2 Bi = {dot(dhh_s, vi_ns) - hn * vi.block.a, dot(dhh_t, vi_ns) - hn * vi.block.b,
                       dot(dhh_s, vi_nt) - hn * vi.block.c, dot(dhh_t, vi_nt) - hn * vi.block.d};
        MneeMat2 D = Bi;
        if (i > 0u) D = mnee_sub(Bi, mnee_mul(Ai, chain[i - 1u].block));
        MneeMat2 Mi;
        if (!mnee_invert(D, Mi)) return false;
        if (i + 1u < k) {
            vi.block = mnee_mul(Mi, Ci);
            prod_u *= fabsf(mnee_det(vi.block));
        } else {
            det_T = fabsf(mnee_det(Mi)) * det_R * prod_u;
        }
        if (i > 0u) ri -= mnee_mulv(Ai, prev_step);
        prev_step = mnee_mulv(Mi, ri);
        dxs[i] = f3(prev_step, 0);
        prev_s = vi_s;
        prev_t = vi_t;
        cur_gf = next_gf;
    }
    return finite_f(det_T);
}

__device__ inline float3 mnee_sample_seed_dir(float3 x0, float3 center, float radius, float3 hit_pos,
                                              float3 fallback_dir, float2 u) {
    bool local_branch = u.x < 0.5f;
    float ux = local_branch ? (2.0f * u.x) : (2.0f * (u.x - 0.5f));
    float3 target_c = local_branch ? hit_pos : center;
    float target_r = max(local_branch ? (0.28f * radius) : radius, 1e-5f);
    float3 to_c = target_c - x0;
    float dist = length(to_c);
    if (dist > target_r * 1.001f) {
        float sin_max = min(0.9995f, target_r / dist);
        float cos_max = root(1.0f - sin_max * sin_max);
        float cos_t = 1.0f - ux * (1.0f - cos_max);
        float sin_t = root(1.0f - cos_t * cos_t);
        float phi = tau * u.y;
        return unit(frame(to_c / dist) * f3(sin_t * cosf(phi), sin_t * sinf(phi), cos_t));
    }
    float cos_t = ux;
    float sin_t = root(1.0f - cos_t * cos_t);
    float phi = tau * u.y;
    return unit(frame(fallback_dir) * f3(sin_t * cosf(phi), sin_t * sinf(phi), cos_t));
}

template <bool need_uv>
__device__ inline bool mnee_solve_seed(const Scene& s, float3 x0, float3 seed_dir, float time, float lambda_nm,
                                       Direct light, bool is_infinite, bool is_area, uint32_t expected_caster_idx,
                                       Random& rng, MneeVertex* chain, float2* uvs, uint32_t& out_k, float& out_det_T,
                                       uint32_t match_k = 0u) {
    // Only the SIMD Bernoulli trials (match_k) own private RNG streams. Shared alpha
    // streams must consume the same cutout draws even along a doomed projection.
    bool can_skip_traces = !has_alpha_mask(s) || match_k != 0u;
    uint32_t k = 0u, grazing = 0u;
    Ray seed = {x0, seed_dir, time};
    for (uint32_t step = 0u; step < 32u; ++step) {
        WfHit sh = closest_raw(s, seed, far_t, rng, mnee_origin_eps(seed.o));
        if (sh.id == LU_INVALID_INDEX) break;
        float3 p = seed.o + seed.d * sh.t;
        uint32_t flags = s.instances[sh.id].flags;
        if ((flags & (LU_INSTANCE_MEDIUM_BOUNDARY | LU_INSTANCE_THIN_GLASS)) != 0u) {
            if (all(p == seed.o)) return false;
            seed.o = p;
            continue;
        }
        if ((flags & LU_INSTANCE_REFRACTIVE_CASTER) != 0u) {
            if (!is_infinite && k > 0u && length(p - x0) >= light.distance) break;
            if (k >= kMneeMaxChain || (match_k && k >= match_k)) return false;
            if (can_skip_traces && !k && sh.id != expected_caster_idx) return false;
            float2 uv = mnee_unpack_hit<need_uv>(s, sh, p, time, chain[k]);
            if (need_uv) uvs[k] = uv;
            float cosine = dot(chain[k].ng, seed.d);
            if (cosine == 0) grazing |= 1u << k;
            chain[k].inst_side = sh.id | (cosine < 0 ? 0x80000000u : 0u);
            chain[k].ior = mnee_dielectric_ior(s.materials[s.instances[sh.id].material_idx], lambda_nm);
            ++k;
            if (all(p == seed.o)) return false;
            seed.o = p;
            continue;
        }
        break;
    }
    if (k == 0u || (match_k && k != match_k) || chain[0].instance() != expected_caster_idx) return false;
    if (k == 1u && (s.instances[expected_caster_idx].flags & LU_INSTANCE_M06) != 0u &&
        s.lights[light.light_idx].type == LIGHT_DIRECTIONAL)
        return false;

    float3 dxs[kMneeMaxChain];
    float max_err = 1.0f, prev_err = 1e9f, det_T = 0.0f;
    bool converged = false;
    for (uint32_t iter = 0u; iter < kMneeMaxIterations; ++iter) {
        if (!mnee_eliminate(chain, k, x0, light.light_pos, light.wi, light.light_normal, is_infinite, is_area, dxs,
                            max_err, det_T))
            return false;
        if (max_err < 1e-4f) {
            converged = true;
            break;
        }
        // The next elimination tests convergence. A final projection cannot be accepted,
        // and a grazing seed cannot pass the side test on any projection attempt.
        if (can_skip_traces && (iter + 1u == kMneeMaxIterations || grazing)) return false;
        if (iter >= 2u && max_err > 0.20f && max_err >= prev_err * 0.92f) return false;
        prev_err = max_err;
        // Retries depend only on the unprojected positions and the invariant instance/side.
        // Each successful prefix can overwrite the other fields, even if a later vertex fails.
        float3 positions[kMneeMaxChain];
        float2 step = f2(0);
        for (uint32_t j = k; j > 0u; --j) {
            uint32_t i = j - 1u;
            float2 rhs = xy(dxs[i]);
            step = i + 1u < k ? rhs - mnee_mulv(chain[i].block, step) : rhs;
            float3x3 gf = frame(chain[i].ng);
            float3 dx = gf[0] * step.x + gf[1] * step.y;
            float3 x_prev = x0;
            if (i > 0u) x_prev = chain[i - 1u].p;
            float max_step = 0.5f * length(x_prev - chain[i].p);
            if (i + 1u < k || !is_infinite) {
                float3 x_next = light.light_pos;
                if (i + 1u < k) x_next = chain[i + 1u].p;
                max_step = min(max_step, 0.5f * length(x_next - chain[i].p));
            }
            float len = length(dx);
            if (len > max_step && len > 1e-12f) dx *= max_step / len;
            positions[i] = chain[i].p;
            dxs[i] = dx;
        }
        float beta = 1.0f;
        bool projected = false;
        for (uint32_t sub = 0u; sub < 3u; ++sub) {
            bool ok = true;
            float3 prev_p = x0;
            for (uint32_t i = 0u; i < k; ++i) {
                float3 target = positions[i] + dxs[i] * beta;
                float3 to_t = target - prev_p;
                float dist = length(to_t);
                if (dist < 1e-7f) {
                    ok = false;
                    break;
                }
                float3 dir = to_t / dist;
                float proj_lo = min(mnee_origin_eps(prev_p), 0.1f * dist);
                Ray projection = {prev_p, dir, time};
                WfHit ph;
                if (!mnee_trace_skip_thin(s, projection, proj_lo, far_t, ph, rng) || ph.id != chain[i].instance() ||
                    (grazing & (1u << i))) {
                    ok = false;
                    break;
                }
                prev_p = projection.o + dir * ph.t;
                float2 uv = mnee_unpack_hit<need_uv>(s, ph, prev_p, time, chain[i]);
                if (!chain[i].same_side(dot(chain[i].ng, dir))) {
                    ok = false;
                    break;
                }
                if (need_uv) uvs[i] = uv;
            }
            if (ok) {
                projected = true;
                break;
            }
            beta *= 0.5f;
        }
        if (!projected) return false;
    }
    if (!converged || !(det_T > 0.0f)) return false;

    for (uint32_t i = 0u; i < k; ++i) {
        const MneeVertex& vi = chain[i];
        float3 prev_pos = x0;
        if (i > 0u) prev_pos = chain[i - 1u].p;
        float3 wo = unit(prev_pos - vi.p);
        float3 wi = light.wi;
        if (i + 1u < k)
            wi = unit(chain[i + 1u].p - vi.p);
        else if (!is_infinite)
            wi = unit(light.light_pos - vi.p);
        float co_s = dot(vi.n, wo), ci_s = dot(vi.n, wi);
        float co_g = dot(vi.ng, wo), ci_g = dot(vi.ng, wi);
        if (co_s * ci_s >= 0.0f || co_g * ci_g >= 0.0f) return false;
        float eta = (co_g >= 0.0f) ? vi.ior : (1.0f / vi.ior);
        if (fresnel_dielectric(saturate(fabsf(co_s)), eta) >= 0.9999f) return false;
    }
    if (is_area) {
        float3 from_l = unit(chain[k - 1u].p - light.light_pos);
        if (dot(from_l, light.light_normal) <= 0.0f) return false;
    }
    out_k = k;
    out_det_T = det_T;
    return true;
}

// M01: Companion single-seed replay for continuous PT paths hitting a finite sun disk or area light.
__device__ inline float mnee_paired_seed_pt_mis(const Scene& s, const GpuRenderParams& p, RefractAnchor anchor,
                                                float3 last_refract_pos, uint32_t light_idx, float3 hit_pos,
                                                float3 hit_normal, float3 ray_dir, float p_y, bool is_infinite,
                                                bool is_area, float time, float lambda_nm, uint32_t chain_len,
                                                Random& rng) {
    if (anchor.caster_idx >= p.num_instances || anchor.q_c <= 0.0f || p_y <= 0.0f) return 1.0f;
    float3 shadow_dir = ray_dir;
    float shadow_dist = far_t;
    float seps = mnee_origin_eps(anchor.x0);
    if (!is_infinite) {
        float3 to_l = hit_pos - anchor.x0;
        shadow_dist = length(to_l);
        if (shadow_dist <= 2.0f * seps) return 1.0f;
        shadow_dir = to_l / shadow_dist;
    }
    uint32_t hit_caster = LU_INVALID_INDEX;
    float3 hit_caster_pos = f3(0);
    float3 tr = visibility(s, p, {anchor.x0, shadow_dir, time}, is_infinite ? far_t : (shadow_dist - seps),
                           anchor.medium, lambda_nm, rng, hit_caster, hit_caster_pos, seps);
    if (peak(tr) > 0.0f || hit_caster != anchor.caster_idx) return 1.0f;

    Direct light = {shadow_dir, f3(0), shadow_dist, 0, false, hit_pos, hit_normal, light_idx};
    float4 caster_bound = lu_f4(s.instances[anchor.caster_idx].bound);
    float3 bound_c = xyz(caster_bound);
    float bound_r = caster_bound.w;
    float3 seed_dir = mnee_sample_seed_dir(anchor.x0, bound_c, bound_r, hit_caster_pos, shadow_dir, random2(rng));
    MneeVertex tmp_chain[kMneeMaxChain];
    uint32_t tmp_k = 0u;
    float tmp_det = 0.0f;
    if (!mnee_solve_seed<false>(s, anchor.x0, seed_dir, time, lambda_nm, light, is_infinite, is_area, anchor.caster_idx,
                                rng, tmp_chain, nullptr, tmp_k, tmp_det))
        return 1.0f;
    float match_tol = max(2e-3f * bound_r, 2e-4f);
    if (tmp_k != chain_len || length(tmp_chain[0].p - anchor.p1) >= match_tol ||
        length(tmp_chain[tmp_k - 1u].p - last_refract_pos) >= match_tol)
        return 1.0f;
    float3 to_x1 = tmp_chain[0].p - anchor.x0;
    float d_01 = length(to_x1);
    if (d_01 < 1e-6f) return 1.0f;
    float cos_1o = fabsf(dot(tmp_chain[0].ng, to_x1 / d_01));
    float g_unscaled = (cos_1o / (d_01 * d_01)) * tmp_det;
    if (!(g_unscaled > 0.0f) || !finite_f(g_unscaled)) return 1.0f;
    float qg = anchor.q_c * g_unscaled;
    float denom = p_y * p_y + qg * qg;
    return denom > 0.0f ? (qg * qg) / denom : 1.0f;
}

// M04: Exact zero-Newton flat-faceted directional TIR & dispersive beam caustics (TT / TRT / TRRT).
__device__ inline uint32_t facet_grid_cell(float3 x0, float3 gmin, float3 gmax) {
    float3 ext = max(gmax - gmin, f3(1e-4f));
    int3 c = clamp(i3((x0 - gmin) / ext * float(LU_FACET_GRID_RES)), i3(0), i3(int(LU_FACET_GRID_RES) - 1));
    return (uint32_t(c.z) * LU_FACET_GRID_RES + uint32_t(c.y)) * LU_FACET_GRID_RES + uint32_t(c.x);
}

__device__ inline uint32_t facet_candidates(const Scene& s, float3 x0, float3 ng, uint32_t first, uint32_t end,
                                            uint32_t stride) {
    // Compact survivors per lane before entering the divergent dispersion and ray-tracing loops.
    // Low bits are visited first to preserve both RNG consumption and summation order.
    uint32_t candidates = 0u;
    for (uint32_t gi = first, bit = 1u; gi < end; gi += stride, bit <<= 1u) {
        GpuFacetBeam beam = s.facet_beams[s.facet_grid_indices[gi]];
        if (dot(ng, xyz(beam.d0_sin)) <= -beam.d0_sin.w) continue;
        float3 oc_b = xyz(beam.center_r) - x0;
        float proj_b = dot(oc_b, xyz(beam.d0_sin));
        if (proj_b < -beam.center_r.w) continue;
        float r_eff = beam.center_r.w + max(proj_b, 0.0f) * beam.d0_sin.w;
        float3 perp_b = oc_b - xyz(beam.d0_sin) * proj_b;
        if (dot(perp_b, perp_b) > r_eff * r_eff) continue;
        // Tight 2D ribbon cull: dispersive beams form a thin fan in span(dir_lambda0, dir_lambda1), not a full cone.
        float3 fan_n = cross(xyz(beam.dir_lambda0), xyz(beam.dir_lambda1));
        float fan_len = length(fan_n);
        if (fan_len > 1e-5f) {
            float out_plane = fabsf(dot(oc_b, fan_n / fan_len));
            if (out_plane > beam.center_r.w + max(proj_b, 0.0f) * beam.dir_lambda1.w) continue;
        }
        candidates |= bit;
    }
    return candidates;
}

__device__ inline uint32_t facet_stride(uint32_t count) {
    constexpr uint32_t max_eval = 24u;
    static_assert(max_eval <= 32u, "Beam candidates must fit a lane mask");
    return (count + max_eval - 1u) / max_eval;
}

__device__ inline uint32_t facet_first(uint32_t begin, uint32_t stride, Random& rng) {
    return begin + (stride > 1u ? min(uint32_t(random1(rng) * float(stride)), stride - 1u) : 0u);
}

__device__ inline float3 eval_facet_beams(const Scene& s, const GpuRenderParams& p, const Hit& h, Ray r, float3 x0,
                                          uint32_t medium, float lambda_nm, float4 spec_w, float4 spec_pdf,
                                          bool is_sss_exit, const Surface& bsdf, float3x3 basis, Random& rng,
                                          uint32_t candidates = 0u, uint32_t lane = 0u, uint32_t lanes = 1u) {
    if (!has_facet_beams(s) || p.num_facet_beams == 0u) return f3(0);
    if (any(x0 < xyz(p.facet_beam_min)) || any(x0 > xyz(p.facet_beam_max))) return f3(0);
    uint32_t cell = facet_grid_cell(x0, xyz(p.facet_beam_min), xyz(p.facet_beam_max));
    uint32_t g_beg = s.facet_grid_offsets[cell];
    uint32_t g_end = s.facet_grid_offsets[cell + 1u];
    if (g_beg >= g_end) return f3(0);

    float hero_lambda = fabsf(lambda_nm);
    bool hwss_active = has_spectral(s) && lambda_nm > 0.0f;
    float hwss_denom = hwss_active ? (spec_pdf.x + spec_pdf.y + spec_pdf.z + spec_pdf.w) : 4.0f;
    float3 non_disp_spec = hwss_mul(lambda_nm, spec_w, spec_pdf);
    float3 total = f3(0);
    // Exact unbiased strided beam subsetting when a cell holds many beams (>24): uniformly draw offset in
    // [0, stride) and scale by float(stride) so E[sum] = exact full sum while bounding SIMD tail work.
    uint32_t stride = facet_stride(g_end - g_beg);
    uint32_t first = facet_first(g_beg, stride, rng);
    float beam_scale = float(stride);
    if (!candidates) candidates = facet_candidates(s, x0, h.ng, first, g_end, stride);
    while (candidates) {
        uint32_t gi = first + ctz(candidates) * stride;
        candidates &= candidates - 1u;
        const GpuFacetBeam& beam = s.facet_beams[s.facet_grid_indices[gi]];
        float3 oc_b = xyz(beam.center_r) - x0;
        uint32_t k = beam.k_rt & 0xFu;
        uint32_t rt_bits = (beam.k_rt >> 4) & 0xFu;
        if (k < 2u || k > 4u) continue;
        const GpuMaterial& mat = s.materials[beam.material_idx];
        bool disp = has_spectral(s) && mnee_is_dispersive(mat) && hero_lambda > 0.0f;
        uint32_t n_wl = disp ? 4u : 1u;
        float3 albedo = xyz(mat.albedo_const);
        GpuLight l = s.lights[beam.light_idx];
        float3 D = unit(xyz(l.dir_power));
        float4 first_plane = lu_f4(s.facet_planes[beam.plane_idx[0]].normal_d);
        float plane_dist = first_plane.w - dot(xyz(first_plane), x0);
        float3 beam_c = xyz(beam.center_r);
        float r_pad = beam.center_r.w + 2e-4f;
        float r_pad2 = r_pad * r_pad;
        float4 gb = lu_f4(s.instances[beam.inst_idx].bound);
        uint32_t int_med = s.instances[beam.inst_idx].interior_medium_idx;
        uint32_t exit_med = s.instances[beam.inst_idx].exterior_medium_idx;
        if (exit_med == LU_INVALID_INDEX) exit_med = p.global_medium_idx;
        float3 oc = xyz(gb) - x0;
        float gb_r2 = gb.w * gb.w * 1.04f;

        float3 channel = f3(0);
        for (uint32_t kw = lane; kw < n_wl; kw += lanes) {
            float wl_weight = 1.0f;
            float lam_k = hero_lambda;
            if (disp) {
                float wk = kw == 0u ? spec_w.x : (kw == 1u ? spec_w.y : (kw == 2u ? spec_w.z : spec_w.w));
                wl_weight = hwss_active ? (hwss_denom > 0.0f ? wk / hwss_denom : 0.0f) : 0.25f;
                if (wl_weight <= 0.0f) continue;
                lam_k = hwss_lambda(hero_lambda, kw);
            }
            float ior = mnee_dielectric_ior(mat, lam_k);
            if (ior <= 1.0001f) continue;

            // Per-wavelength early reject using the 380..720nm direction fan before trig/refraction math.
            if (disp) {
                float t_lam = saturate((lam_k - 380.0f) * (1.0f / 340.0f));
                float3 d_est = normalize(mix(xyz(beam.dir_lambda0), xyz(beam.dir_lambda1), t_lam));
                float p_est = dot(oc_b, d_est);
                float r_est = beam.center_r.w + max(p_est, 0.0f) * (beam.dir_lambda1.w + 0.025f);
                float3 perp_e = oc_b - d_est * p_est;
                if (dot(perp_e, perp_e) > r_est * r_est) continue;
            }
            float3 dirs[4];
            float3 d_next = D, f_spec = f3(1);
            float jac = 1.0f;
            bool valid = true;
            for (int i = int(k) - 1; i >= 0; --i) {
                float3 n = xyz(s.facet_planes[beam.plane_idx[i]].normal_d);
                bool is_refl = ((rt_bits >> uint32_t(i)) & 1u) != 0u;
                if (is_refl) {
                    float c = dot(n, d_next);
                    if (c >= -1e-4f) {
                        valid = false;
                        break;
                    }
                    d_next -= n * (2.0f * c);
                    f_spec *= fresnel_dielectric(saturate(-c), 1.0f / ior);
                } else if (i == int(k) - 1) {
                    float cos_out = dot(n, d_next);
                    if (cos_out <= 1e-4f) {
                        valid = false;
                        break;
                    }
                    float3 d_par = (d_next - n * cos_out) / ior;
                    float sin2_in = dot(d_par, d_par);
                    if (sin2_in >= 1.0f - 1e-6f) {
                        valid = false;
                        break;
                    }
                    float cos_in = root(1.0f - sin2_in);
                    d_next = d_par + n * cos_in;
                    f_spec *= albedo * (1.0f - fresnel_dielectric(saturate(cos_out), ior));
                    jac *= cos_out / cos_in;
                } else {
                    float c_in = dot(n, d_next);
                    if (c_in >= -1e-4f) {
                        valid = false;
                        break;
                    }
                    float3 d_par = (d_next - n * c_in) * ior;
                    float sin2_out = dot(d_par, d_par);
                    if (sin2_out >= 1.0f - 1e-6f) {
                        valid = false;
                        break;
                    }
                    float cos_out = root(1.0f - sin2_out);
                    d_next = d_par - n * cos_out;
                    f_spec *= albedo * (1.0f - fresnel_dielectric(saturate(cos_out), ior));
                    jac *= -c_in / cos_out;
                }
                dirs[i] = d_next;
            }
            if (!valid || peak(f_spec) <= 0.0f || !(jac > 0.0f) || !finite_f(jac)) continue;

            float3 d0 = d_next;
            if (dot(h.ng, d0) <= 0.0f) continue;
            float denom0 = dot(xyz(first_plane), d0);
            if (denom0 >= -1e-5f) continue;
            float t_pl0 = plane_dist / denom0;
            if (t_pl0 <= 0.0f) continue;
            float3 dp0 = (x0 + d0 * t_pl0) - beam_c;
            if (dot(dp0, dp0) > r_pad2) continue;
            float proj = dot(oc, d0);
            if (proj < -gb.w) continue;
            float3 perp = oc - d0 * proj;
            if (dot(perp, perp) > gb_r2) continue;

            Evaluation e;
            if (has_sss(s) && is_sss_exit) {
                e.pdf = dot(h.ng, d0) / pi;
                if (e.pdf <= 0.0f) continue;
                e.value = f3(e.pdf);
            } else {
                float3 wi_local = transpose(basis) * d0;
                if (has_sss(s) && bsdf.m->type == MAT_SUBSURFACE && wi_local.z * bsdf.wo.z <= 0.0f) continue;
                Surface b_eval = disp ? hwss_surface_at(bsdf, lam_k) : bsdf;
                e = evaluate(b_eval, wi_local, h.hair_v);
                if (e.pdf <= 0.0f || peak(e.value) <= 0.0f) continue;
            }

            float3 cur_p = x0;
            uint32_t cur_med = medium;
            if (has_media(s) && !is_sss_exit && dot(h.ng, r.d) * dot(h.ng, d0) > 0.0f)
                cur_med = on_side(p, s.instances[h.id], h.ng, d0);
            float3 tr = f3(1);
            bool hit_ok = true;
            for (uint32_t seg = 0u; seg < k; ++seg) {
                Ray seg_ray = {cur_p, dirs[seg], r.time};
                float seg_lo = mnee_origin_eps(cur_p);
                WfHit sh;
                if (seg == 0u) {
                    if (!mnee_trace_skip_thin(s, seg_ray, seg_lo, far_t, sh, rng)) {
                        hit_ok = false;
                        break;
                    }
                } else {
                    sh = closest_raw(s, seg_ray, far_t, rng, seg_lo);
                }
                if (sh.id != beam.inst_idx) {
                    hit_ok = false;
                    break;
                }
                // build_facet_beams only emits static triangle meshes. Compare the
                // actual face normal, not its shading normal or a nearest-plane proxy.
                GpuTriangle tri = s.triangles[s.offsets[sh.id].x + sh.prim];
                float3 a = xyz(s.vertices[tri.i0].pos_u);
                float3 ng = unit(cross(xyz(s.vertices[tri.i1].pos_u) - a, xyz(s.vertices[tri.i2].pos_u) - a));
                ng = unit(transpose(linear_part(s.instances[sh.id].to_local)) * ng);
                if (dot(ng, xyz(s.facet_planes[beam.plane_idx[seg]].normal_d)) < 0.998f) {
                    hit_ok = false;
                    break;
                }
                uint32_t med = seg == 0u ? cur_med : int_med;
                if (has_media(s) && med != LU_INVALID_INDEX && s.media[med].type == MEDIUM_HOMOGENEOUS) {
                    const GpuMedium& hm = s.media[med];
                    tr *= exp(-(xyz(hm.sigma_a) + xyz(hm.sigma_s)) * sh.t);
                }
                cur_p = seg_ray.o + seg_ray.d * sh.t;
            }
            if (!hit_ok || peak(tr) <= 0.0f) continue;

            uint32_t dummy_c = LU_INVALID_INDEX;
            float3 dummy_p = f3(0);
            tr *= visibility(s, p, {cur_p, D, r.time}, far_t, exit_med, lam_k, rng, dummy_c, dummy_p,
                             mnee_origin_eps(cur_p));
            if (peak(tr) <= 0.0f || !finite_rgb(tr)) continue;

            float3 contrib = e.value * xyz(l.radiance) * jac * f_spec * tr;
            if (disp)
                contrib *= wavelength_to_rgb(lam_k) * wl_weight;
            else
                contrib *= non_disp_spec;
            if (finite_rgb(contrib)) {
                if (lanes == 1u)
                    total += contrib;
                else
                    channel = contrib;
            }
        }
        if (lanes == 4u) {
            for (int j = 0; j < 4; ++j)
                total += quad_shuffle(channel, j);
        }
    }
    return total * beam_scale;
}

__device__ inline bool p04_camera(const Scene& s, const GpuRenderParams& p) {
    return !has_media(s) && !has_spectral(s) && p.max_depth > 1 && s.camera->type == CAM_PERSPECTIVE &&
           p.num_lights == 1 && s.lights[0].type == LIGHT_DIRECTIONAL;
}

__device__ inline bool p04_receiver(const Scene& s, uint32_t id) {
    const GpuInstance& inst = s.instances[id];
    return inst.shape_type == SHAPE_RECTANGLE && !(inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) &&
           inst.material_idx != LU_INVALID_INDEX && s.materials[inst.material_idx].type == MAT_DIFFUSE;
}

__device__ inline m06::Film p04_film(GpuCamera c, float2 center) {
    float3x3 basis = linear_part(c.camera_to_world);
    float pitch = 2 * tanf(.5f * c.fov_y_rad) / c.height;
    return {translation(c.camera_to_world), basis * f3(center.x * pitch, -center.y * pitch, 1), basis[0] * pitch,
            -basis[1] * pitch};
}

struct M06Traversal {
    float3x3 L;
    m06::ConeQuery cone;
    float3 D;
    float4 front;
};

__device__ inline M06Traversal m06_traversal(Transform xf, float3 D, float ior) {
    // The maximum absolute row sum of L^T L also bounds nested nonuniform TRS (shear).
    float3 a = xf.linear[0], b = xf.linear[1], c = xf.linear[2];
    float ab = fabsf(dot(a, b)), ac = fabsf(dot(a, c)), bc = fabsf(dot(b, c));
    float scale = sqrtf(max(dot(a, a) + ab + ac, max(dot(b, b) + ab + bc, dot(c, c) + ac + bc)));
    float3x3 L = transpose(xf.linear);
    return {L, m06::cone_query(L * D, scale, ior), D, f4(0)};
}

__device__ inline bool m06_cone(const M06Traversal& query, GpuM06Node node, float3 center, float radius) {
    float rho = node.ball.w * query.cone.scale + radius;
    float distance = length(center);
    if (distance <= rho || node.cone.w >= 1) return true;
    float3 w = center / distance;
    return m06::candidate(query.L * w, query.cone, xyz(node.cone), node.cone.w, rho, distance, dot(w, query.D));
}

__device__ inline bool m06_behind(float4 front, float3 center, float radius) {
    return dot(xyz(front), center) <= -radius * front.w - 1e-4f;
}

__device__ inline bool m06_next(const Scene& s, Transform xf, uint32_t end, uint32_t& i, float3 x,
                                const M06Traversal& query, float radius, GpuM06Node& node) {
    while (i < end) {
        node = s.m06_nodes[i++];
        float3 center = xf.offset + xf.linear * xyz(node.ball) - x;
        if (m06_behind(query.front, center, node.ball.w) || (radius >= 0 && !m06_cone(query, node, center, radius))) {
            i = node.end;
            continue;
        }
        if (node.prim_idx != LU_INVALID_INDEX) return true;
    }
    return false;
}

// P04 queries a projected pixel ball. A negative radius disables all culling.
__device__ inline bool m06_next(const Scene& s, Transform xf, uint32_t end, uint32_t& i, float3 x, float3 D, float ior,
                                float radius, GpuM06Node& node) {
    M06Traversal query = m06_traversal(xf, D, ior);
    return m06_next(s, xf, end, i, x, query, radius, node);
}

__device__ inline m06::Patch m06_leaf(const Scene& s, GpuM06Node node, Transform xf, float3 x, float3& ng) {
    float3x3 invt = transpose(xf.inverse);
    GpuTriangle tri = s.triangles[node.prim_idx];
    GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
    float3 e = xyz(b.pos_u) - xyz(a.pos_u), f = xyz(c.pos_u) - xyz(a.pos_u);
    float3 p0 = xf.offset + xf.linear * xyz(a.pos_u) - x, E = xf.linear * e, F = xf.linear * f;
    ng = unit(invt * cross(e, f));
    float3 n = invt * xyz(a.normal_v);
    float3 nu = invt * xyz(b.normal_v) - n, nv = invt * xyz(c.normal_v) - n;
    return {p0, E, F, n, nu, nv};
}

__device__ inline float3 m06_path(const Scene& s, const GpuRenderParams& p, const Hit& h, Ray ray, float3 x,
                                  uint32_t medium, float lambda_nm, bool is_sss_exit, const Surface& bsdf,
                                  float3x3 basis, float3 D, Random& rng, GpuM06Node node, const m06::Patch& t,
                                  float3 ng, float eta, bool reflection, m06::Root root, float3 y, float3 w, float r) {
    GpuInstance inst = s.instances[node.instance_idx];
    const GpuMaterial& mat = s.materials[inst.material_idx];
    float u = root.u, v = root.v;
    float fr = fresnel_dielectric(fabsf(dot(w, unit(t.n + t.nu * u + t.nv * v))), eta);
    float spec = reflection ? fr : 1 - fr;
    if (!(spec > 0)) return f3(0);
    float3 value;
    if (has_sss(s) && is_sss_exit)
        value = f3(max(dot(h.ng, w), 0.0f) / pi);
    else {
        float3 wi = transpose(basis) * w;
        if (has_sss(s) && bsdf.m->type == MAT_SUBSURFACE && wi.z * bsdf.wo.z <= 0) return f3(0);
        value = evaluate(bsdf, wi, h.hair_v).value;
    }
    if (peak(value) <= 0) return f3(0);
    uint32_t med = medium;
    if (has_media(s) && !is_sss_exit && dot(h.ng, ray.d) * dot(h.ng, w) > 0)
        med = on_side(p, s.instances[h.id], h.ng, w);
    float lo = min(mnee_origin_eps(x), r * 0.1f);
    uint32_t unused_id = LU_INVALID_INDEX;
    float3 unused_pos = f3(0);
    float3 tr = visibility(s, p, {x, w, ray.time}, r - lo, med, lambda_nm, rng, unused_id, unused_pos, lo);
    if (peak(tr) <= 0) return f3(0);
    if (has_media(s)) med = on_side(p, inst, ng, D);
    tr *= visibility(s, p, {y, D, ray.time}, far_t, med, lambda_nm, rng, unused_id, unused_pos, mnee_origin_eps(y));
    if (has_spectral(s) && lambda_nm < 0 && mnee_is_dispersive(mat)) tr *= wavelength_to_rgb(-lambda_nm);
    if (!reflection) {
        float3 tint = xyz(mat.albedo_const);
        if (mat.albedo_tex_idx != LU_INVALID_INDEX) {
            GpuTriangle tri = s.triangles[node.prim_idx];
            GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
            float2 uv = f2(a.pos_u.w, a.normal_v.w) * (1 - u - v) + f2(b.pos_u.w, b.normal_v.w) * u +
                        f2(c.pos_u.w, c.normal_v.w) * v;
            tint = texture_value(s, mat.albedo_tex_idx, uv, y);
        }
        tr *= tint;
    }
    value *= tr * (root.g * spec);
    return finite_rgb(value) ? value : f3(0);
}

struct M06Leaf {
    m06::Patch triangle;
    float3 ng;
    float eta;
    uint32_t reflection;
    __device__ inline bool possible(float3 D) const { return m06::root_possible(triangle, D, reflection ? 1.0f : eta); }
    __device__ inline m06::Solutions solve(float3 D, float3 area) const {
        return m06::solve(triangle, D, reflection ? 1.0f : eta, reflection,
                          !reflection && dot(ng, triangle.p) > 0 && eta < 1 ? area : f3(0));
    }
};

__device__ inline M06Leaf m06_patch(const Scene& s, GpuM06Node node, Transform xf, float3 x, float3 D, float ior) {
    M06Leaf leaf;
    leaf.triangle = m06_leaf(s, node, xf, x, leaf.ng);
    float side = dot(leaf.ng, leaf.triangle.p);
    leaf.reflection = side * dot(leaf.ng, D) < 0;
    leaf.eta = side > 0 ? 1.0f / ior : ior;
    return leaf;
}

template <typename RootsPtr>
__device__ inline void accumulate_m06(const Scene& s, const GpuRenderParams& p, const Hit& h, Ray ray, float3 x,
                                      uint32_t medium, float lambda_nm, bool is_sss_exit, const Surface& bsdf,
                                      float3x3 basis, float3 D, Random& rng, GpuM06Node node, const M06Leaf& leaf,
                                      RootsPtr roots, float3& sum) {
    const m06::Patch& triangle = leaf.triangle;
    for (int j = 0; j < roots->count; ++j) {
        m06::Root root = roots->roots[j];
        float u = root.u, v = root.v;
        if (!m06::owns(node.ownership, u, v)) continue;
        float3 d = triangle.p + triangle.e * u + triangle.f * v;
        sum += m06_path(s, p, h, ray, x, medium, lambda_nm, is_sss_exit, bsdf, basis, D, rng, node, triangle, leaf.ng,
                        leaf.eta, leaf.reflection, root, x + d, unit(d), length(d));
    }
}

__device__ inline float3 eval_m06(const Scene& s, const GpuRenderParams& p, const Hit& h, Ray ray, float3 x,
                                  uint32_t medium, float lambda_nm, bool is_sss_exit, const Surface& bsdf,
                                  float3x3 basis, Direct light, Random& rng, bool primary) {
    float3 D = light.wi, sum = f3(0);
    float3 area = f3(0);
    if (primary && !is_sss_exit && p04_camera(s, p) && p04_receiver(s, h.id))
        area = m06::pixel_area(p04_film(s.camera[0], f2(0)), x, h.ng);
    for (uint32_t i = 0u; i < p.num_m06_nodes;) {
        GpuM06Node tree = s.m06_nodes[i];
        GpuInstance inst = s.instances[tree.instance_idx];
        const GpuMaterial& mat = s.materials[inst.material_idx];
        Transform xf = transform_at(s, inst, ray.time);
        float ior = mnee_dielectric_ior(mat, lambda_nm);
        M06Traversal query = m06_traversal(xf, D, ior);
        GpuM06Node node;
        while (m06_next(s, xf, tree.end, i, x, query, 0, node)) {
            M06Leaf leaf = m06_patch(s, node, xf, x, D, ior);
            if (!leaf.possible(D)) continue;
            m06::Solutions roots = leaf.solve(D, area);
            accumulate_m06(s, p, h, ray, x, medium, lambda_nm, is_sss_exit, bsdf, basis, D, rng, node, leaf, &roots,
                           sum);
        }
    }
    return sum * (light.le / light.pdf);
}

inline constexpr uint32_t kMneeTrialLimit = 128u;
struct MneeTrial {
    float3 star_p0;
    uint32_t k; // Nonzero only for a contributing delta-light seed.
    float3 star_pk;
    float match_tol;
    float inv_prob, weight;
};

struct MneeSeed {
    MneeVertex chain[kMneeMaxChain];
    float2 uvs[kMneeMaxChain];
    uint32_t k, is_area, is_infinite;
    float det_T;
};

__device__ inline bool mnee_sample_chain(const Scene& s, const GpuRenderParams& p, float3 x0, float time,
                                         float lambda_nm, Direct light, uint32_t caster_idx, float3 caster_hit_pos,
                                         Random& rng, MneeSeed& seed) {
    if (!has_transmissive_shadow(s) || caster_idx >= p.num_instances || light.light_idx >= p.num_lights) return false;
    GpuLight l = s.lights[light.light_idx];
    GpuInstance caster = s.instances[caster_idx];
    if (has_facet_beams(s) && (caster.flags & LU_INSTANCE_FACET_CASTER) != 0u && l.type == LIGHT_DIRECTIONAL)
        return false;
    seed.is_infinite = (l.type == LIGHT_DIRECTIONAL || l.type == LIGHT_PHYSICAL_SKY || l.type == LIGHT_ENVIRONMENT);
    seed.is_area = (l.type == LIGHT_AREA_RECT || l.type == LIGHT_AREA_SPHERE || l.type == LIGHT_AREA_MESH);
    if (!light.delta && !seed.is_area && !(l.type == LIGHT_PHYSICAL_SKY && in_sun(l, light.wi))) return false;
    float4 bound = lu_f4(caster.bound);
    float3 seed_dir = mnee_sample_seed_dir(x0, xyz(bound), bound.w, caster_hit_pos, light.wi, random2(rng));
    return mnee_solve_seed<true>(s, x0, seed_dir, time, lambda_nm, light, seed.is_infinite, seed.is_area, caster_idx,
                                 rng, seed.chain, seed.uvs, seed.k, seed.det_T);
}

__device__ inline float3 eval_mnee_seed(const Scene& s, const GpuRenderParams& p, const Hit& h, Ray r, float3 x0,
                                        uint32_t medium, float lambda_nm, bool is_sss_exit, const Surface& bsdf,
                                        float3x3 basis, Direct light, uint32_t caster_idx, const MneeSeed& seed,
                                        Random& rng, MneeTrial& trial) {
    const MneeVertex* chain = seed.chain;
    uint32_t k = seed.k;
    bool is_infinite = seed.is_infinite, is_area = seed.is_area;

    float3 to_x1 = chain[0].p - x0;
    float d_01 = length(to_x1);
    if (d_01 < 1e-6f) return f3(0);
    float3 omega_0 = to_x1 / d_01;
    Evaluation e;
    if (has_sss(s) && is_sss_exit) {
        e.pdf = dot(h.ng, omega_0) / pi;
        if (e.pdf <= 0.0f) return f3(0);
        e.value = f3(e.pdf);
    } else {
        float3 wi_local = transpose(basis) * omega_0;
        if (has_sss(s) && bsdf.m->type == MAT_SUBSURFACE && wi_local.z * bsdf.wo.z <= 0.0f) return f3(0);
        e = evaluate(bsdf, wi_local, h.hair_v);
        if (e.pdf <= 0.0f || peak(e.value) <= 0.0f) return f3(0);
    }

    float3 f_spec = f3(1);
    float eta_factor = 1.0f;
    bool hit_dispersive = false;
    for (uint32_t i = 0u; i < k; ++i) {
        const MneeVertex& vi = chain[i];
        float3 prev_pos = x0;
        if (i > 0u) prev_pos = chain[i - 1u].p;
        float3 wo = unit(prev_pos - vi.p);
        float co_s = dot(vi.n, wo), co_g = dot(vi.ng, wo);
        float eta = (co_g >= 0.0f) ? vi.ior : (1.0f / vi.ior);
        float f = fresnel_dielectric(saturate(fabsf(co_s)), eta);
        const GpuMaterial& mat = s.materials[s.instances[vi.instance()].material_idx];
        float3 albedo = mat.albedo_tex_idx == LU_INVALID_INDEX
                            ? xyz(mat.albedo_const)
                            : texture_value(s, mat.albedo_tex_idx, seed.uvs[i], vi.p);
        f_spec *= albedo * (1.0f - f);
        eta_factor /= (eta * eta);
        hit_dispersive = hit_dispersive || mnee_is_dispersive(mat);
    }
    float cos_1o = fabsf(dot(chain[0].ng, omega_0));
    float g_unscaled = (cos_1o / (d_01 * d_01)) * seed.det_T;
    float g_rad = eta_factor * g_unscaled;
    if (!(g_rad > 0.0f) || !finite_f(g_rad)) return f3(0);

    uint32_t cur_med = medium;
    if (has_media(s) && !is_sss_exit && dot(h.ng, r.d) * dot(h.ng, omega_0) > 0.0f)
        cur_med = on_side(p, s.instances[h.id], h.ng, omega_0);
    float3 tr = f3(1);
    for (uint32_t seg = 0u; seg <= k; ++seg) {
        float3 a = x0;
        if (seg > 0u) a = chain[seg - 1u].p;
        float3 dir;
        float dist = far_t;
        float seg_eps = mnee_origin_eps(a);
        if (seg < k) {
            float3 d = chain[seg].p - a;
            dist = length(d);
            if (dist <= 1e-6f) return f3(0);
            seg_eps = min(seg_eps, 0.1f * dist);
            dir = d / dist;
            dist -= seg_eps;
        } else if (is_infinite) {
            dir = light.wi;
        } else {
            float3 d = light.light_pos - a;
            dist = length(d);
            if (dist <= 2.0f * seg_eps) return f3(0);
            dir = d / dist;
            dist -= seg_eps;
        }
        uint32_t dummy_caster = LU_INVALID_INDEX;
        float3 dummy_pos = f3(0);
        tr *= visibility(s, p, {a, dir, r.time}, dist, cur_med, lambda_nm, rng, dummy_caster, dummy_pos, seg_eps);
        if (peak(tr) <= 0.0f || !finite_rgb(tr)) return f3(0);
        if (has_media(s) && seg < k) {
            GpuInstance inst = s.instances[chain[seg].instance()];
            float3 next_d = light.wi;
            if (seg + 1u < k)
                next_d = unit(chain[seg + 1u].p - chain[seg].p);
            else if (!is_infinite)
                next_d = unit(light.light_pos - chain[seg].p);
            cur_med = on_side(p, inst, chain[seg].ng, next_d);
        }
    }

    float3 spec_weight = f3(1);
    if (has_spectral(s) && lambda_nm < 0.0f && hit_dispersive) spec_weight = wavelength_to_rgb(-lambda_nm);

    // M01 Zero-Bernoulli Paired-Seed MIS for finite emitters (physical sky sun & area lights).
    if (!light.delta) {
        float p_y = light.pdf;
        if (is_area) {
            float cos_l0 = fabsf(dot(light.light_normal, light.wi));
            if (cos_l0 < 1e-6f) return f3(0);
            p_y = light.pdf * cos_l0 / (light.distance * light.distance);
        }
        if (p_y <= 0.0f) return f3(0);
        float qg = e.pdf * g_unscaled;
        float denom = p_y * p_y + qg * qg;
        if (!(denom > 0.0f)) return f3(0);
        float eff = (p_y * g_unscaled) / denom;
        float3 out = e.value * light.le * (eta_factor * eff) * f_spec * tr * spec_weight;
        return finite_rgb(out) ? out : f3(0);
    }

    // Curved-caster Dirac-delta lights: Bernoulli inverse-probability estimator.
    float3 le_div_pdf;
    if (s.lights[light.light_idx].type == LIGHT_POINT)
        le_div_pdf = (light.le * (light.distance * light.distance)) / light.pdf;
    else
        le_div_pdf = light.le / light.pdf;
    float ref_g = is_infinite ? 1.0f : (1.0f / max(light.distance * light.distance, 1e-6f));
    float g_clamped = min(g_rad, 1e4f * ref_g);
    float3 contrib = e.value * le_div_pdf * g_clamped * f_spec * tr * spec_weight;
    if (peak(contrib) <= 0.0f || !finite_rgb(contrib)) return f3(0);

    float bound_r = s.instances[caster_idx].bound.w;
    trial = {chain[0].p, k, chain[k - 1u].p, max(2e-3f * bound_r, 2e-4f), 1.0f, 1.0f};
    return contrib;
}

// A completed pass carries the exact prefix sum and PCG position into the next half-open trial range.
__device__ inline bool mnee_bernoulli(const Scene& s, float3 x0, float time, float lambda_nm, Direct light,
                                      uint32_t caster_idx, float3 caster_hit_pos, Random& rng, MneeTrial& state,
                                      uint2 range) {
    float4 bound = lu_f4(s.instances[caster_idx].bound);
    bool is_infinite = s.lights[light.light_idx].type == LIGHT_DIRECTIONAL;
    MneeVertex chain[kMneeMaxChain];
    for (uint32_t trial = range.x; trial < range.y; ++trial) {
        uint32_t k = 0u;
        float det = 0.0f;
        float3 td = mnee_sample_seed_dir(x0, xyz(bound), bound.w, caster_hit_pos, light.wi, random2(rng));
        if (mnee_solve_seed<false>(s, x0, td, time, lambda_nm, light, is_infinite, false, caster_idx, rng, chain,
                                   nullptr, k, det) &&
            k == state.k && length(chain[0].p - state.star_p0) < state.match_tol &&
            length(chain[k - 1u].p - state.star_pk) < state.match_tol)
            return true;
        state.inv_prob += state.weight;
        if (trial >= 4u) {
            if (random1(rng) >= 0.78f) return true;
            state.weight /= 0.78f;
        }
    }
    return range.y == kMneeTrialLimit;
}

__device__ inline float3 mnee_weight(float3 contrib, float inv_prob) {
    float3 out = contrib * inv_prob;
    return finite_rgb(out) ? out : f3(0);
}

__device__ inline float3 eval_mnee(const Scene& s, const GpuRenderParams& p, const Hit& h, Ray r, float3 x0,
                                   uint32_t medium, float lambda_nm, bool is_sss_exit, const Surface& bsdf,
                                   float3x3 basis, Direct light, uint32_t caster_idx, float3 caster_hit_pos,
                                   Random& rng) {
    MneeSeed seed;
    if (!mnee_sample_chain(s, p, x0, r.time, lambda_nm, light, caster_idx, caster_hit_pos, rng, seed)) return f3(0);
    MneeTrial trial = {};
    float3 c = eval_mnee_seed(s, p, h, r, x0, medium, lambda_nm, is_sss_exit, bsdf, basis, light, caster_idx, seed, rng,
                              trial);
    if (!trial.k) return c;
    mnee_bernoulli(s, x0, r.time, lambda_nm, light, caster_idx, caster_hit_pos, rng, trial, u2(0, kMneeTrialLimit));
    return mnee_weight(c, trial.inv_prob);
}

__device__ inline Surface shading_surface(const Scene& s, const Hit& h, Ray r, float lambda_nm, float3x3& basis) {
    uint32_t material = s.instances[h.id].material_idx;
    if (material == LU_INVALID_INDEX) return {};
    bool hair_material = has_hair(s) && s.materials[material].type == MAT_HAIR;
    basis = hair_material ? frame(unit(h.tangent, h.basis[0])) : h.basis;
    return surface(s, h, transpose(basis) * (-r.d), lambda_nm);
}

// One splat per triangle stratum, gathered by its own pixel. Replay the unused
// pinhole aperture pair; neither queues nor other pixels own this sample.
__device__ inline float3 splat_p04(const Scene& s, const GpuRenderParams& p, uint2 xy, uint32_t index, float time) {
    Random rng = sampler_for(s, xy, index, p, p.sampler_kind == SAMPLER_SOBOL ? 0x48a4dcb3u : 0u);
    random2(rng);
    float2 uv = random2(rng);
    random1(rng); // Do not reuse the shutter sample for stochastic visibility.
    if (rng.kind == SAMPLER_SOBOL) rng.dim = sobol::Dimensions;
    if (uv.x + uv.y > 1) uv = f2(1) - uv;
    m06::Film film = p04_film(s.camera[0], f2(xy) + f2(.5f) - .5f * f2(float(p.width), float(p.height)));
    float3 D = unit(xyz(s.lights[0].dir_power)), sum = f3(0);
    for (uint32_t id = 0; id < p.num_instances; ++id) {
        if (!p04_receiver(s, id)) continue;
        Transform receiver = transform_at(s, s.instances[id], time);
        float3 plane = receiver.offset, normal = unit(transpose(receiver.inverse)[2]), origin;
        float radius;
        if (!m06::pixel_bounds(film, plane, normal, origin, radius)) continue;
        for (uint32_t i = 0u; i < p.num_m06_nodes;) {
            GpuM06Node tree = s.m06_nodes[i];
            GpuInstance inst = s.instances[tree.instance_idx];
            const GpuMaterial& mat = s.materials[inst.material_idx];
            Transform xf = transform_at(s, inst, time);
            float ior = mnee_dielectric_ior(mat, 0);
            GpuM06Node node;
            while (m06_next(s, xf, tree.end, i, origin, D, ior, radius, node)) {
                if (!m06::owns(node.ownership, uv.x, uv.y)) continue;
                float3 ng;
                m06::Patch t = m06_leaf(s, node, xf, f3(0), ng);
                if (!(dot(ng, D) > 0)) continue;
                m06::Splat sample = m06::splat(t, D, 1 / ior, uv.x, uv.y, film, plane, normal);
                if (!(sample.g > 0)) continue;
                Ray ray = {film.eye, unit(sample.x - film.eye), time};
                Hit h = closest(s, ray, far_t, rng);
                if (h.id != id) continue;
                float3x3 basis;
                Surface bsdf = shading_surface(s, h, ray, 0, basis);
                sum +=
                    m06_path(s, p, h, ray, sample.x, LU_INVALID_INDEX, 0, false, bsdf, basis, D, rng, node, t, ng,
                             1 / ior, false, {uv.x, uv.y, sample.g}, t.p + t.e * uv.x + t.f * uv.y, sample.w, sample.r);
            }
        }
    }
    return sum * xyz(s.lights[0].radiance);
}

} // namespace lucent::cuda_rt
