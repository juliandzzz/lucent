#pragma once

#include <lucent/accel/accel.hpp>
#include <lucent/core/color.hpp>
#include <lucent/core/math.hpp>
#include <lucent/core/warp.hpp>
#include <lucent/render/bsdf.hpp>
#include <lucent/scene/m06.h>
#include <lucent/scene/scene.hpp>

#include <algorithm>
#include <cmath>

namespace lucent {

float sample_medium_segment(const CompiledScene&, uint32_t, const Ray&, float, Sampler&, Color3f& throughput,
                            Color3f& radiance) noexcept;

namespace mnee {

inline constexpr uint32_t kMaxChain = 6;
inline constexpr uint32_t kMaxIterations = 7;

// Scale-aware ray origin offset: 0.02 mm near small droplets (below 0.04 mm cloche clearance),
// scaling safely up to kShadowEpsilon (0.1 mm) at large world coordinates.
[[nodiscard]] inline float origin_eps(const Vec3f& p) noexcept {
    const float s = std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)});
    return std::clamp(2e-5f * std::max(1.0f, s), 2e-5f, kShadowEpsilon);
}

struct Mat2 {
    float a = 0, b = 0, c = 0, d = 0;
    [[nodiscard]] float det() const noexcept { return a * d - b * c; }
    [[nodiscard]] bool invert(Mat2& out) const noexcept {
        const float dt = det();
        if (std::abs(dt) < 1e-14f || !std::isfinite(dt)) return false;
        const float inv = 1.0f / dt;
        out = {d * inv, -b * inv, -c * inv, a * inv};
        return true;
    }
    [[nodiscard]] Mat2 operator*(const Mat2& o) const noexcept {
        return {a * o.a + b * o.c, a * o.b + b * o.d, c * o.a + d * o.c, c * o.b + d * o.d};
    }
    [[nodiscard]] Mat2 operator-(const Mat2& o) const noexcept { return {a - o.a, b - o.b, c - o.c, d - o.d}; }
    [[nodiscard]] Vec2f operator*(const Vec2f& v) const noexcept { return {a * v.x + b * v.y, c * v.x + d * v.y}; }
};

[[nodiscard]] inline float fresnel_dielectric(float cos_i, float eta) noexcept {
    cos_i = clamp01(cos_i);
    if (std::abs(eta - 1.0f) < 1e-6f) return 0.0f;
    const float sin2_t = (1.0f - cos_i * cos_i) / (eta * eta);
    if (sin2_t >= 1.0f) return 1.0f;
    const float cos_t = std::sqrt(1.0f - sin2_t);
    const float r_par = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    const float r_perp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    return 0.5f * (r_par * r_par + r_perp * r_perp);
}

[[nodiscard]] inline bool is_dispersive_material(const GpuMaterial& m) noexcept {
    return (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) && m.sss_dispersion.w > 1.0f;
}

// Use |lambda_nm| so deferred negative wavelengths still evaluate Cauchy dispersion along caustic branches.
[[nodiscard]] inline float dielectric_ior(const GpuMaterial& m, float lambda_nm) noexcept {
    return cauchy_ior(m.eta.x, m.sss_dispersion.w, std::abs(lambda_nm));
}

[[nodiscard]] inline bool is_physical_sky_sun(const GpuLight& l, const Vec3f& wi) noexcept {
    if (l.type != LIGHT_PHYSICAL_SKY) return false;
    const float cap = 2.0f * sqr(std::sin(0.5f * std::clamp(l.dir_power.w, 1e-6f, kHalfPi)));
    const Vec3f delta = wi - from_gpu_vec3(l.dir_power);
    return length_squared(delta) <= 2.0f * cap;
}

[[nodiscard]] inline uint32_t medium_side(const CompiledScene& scene, const SurfaceHit& hit,
                                          const Vec3f& dir) noexcept {
    const auto& inst = scene.instances[hit.instance_idx];
    if (dot(hit.geom_normal, dir) < 0.0f) return inst.interior_medium_idx;
    return inst.exterior_medium_idx != LU_INVALID_INDEX ? inst.exterior_medium_idx : scene.global_medium_idx;
}

[[nodiscard]] inline Color3f thin_glass_transmittance(const CompiledScene& scene, const SurfaceHit& hit,
                                                      const Vec3f& ray_dir, float lambda_nm) noexcept {
    const auto& m = scene.materials[hit.material_idx];
    const Color3f albedo = eval_bsdf_albedo(scene, hit);
    const float c = std::abs(dot(hit.geom_normal, ray_dir));
    const float ior = dielectric_ior(m, lambda_nm);
    const float f = fresnel_dielectric(c, ior);
    return albedo * (1.0f - f);
}

// Visibility transmittance stepping through medium boundaries AND LU_INSTANCE_THIN_GLASS.
[[nodiscard]] inline Color3f shadow_visibility(const AccelScene& accel, Ray shadow, uint32_t medium, bool volumes,
                                               Sampler& sampler, uint32_t* caster_idx = nullptr,
                                               Vec3f* caster_hit_pos = nullptr) noexcept {
    if (caster_idx) *caster_idx = LU_INVALID_INDEX;
    const auto& scene = accel.scene();
    if (!volumes && !scene.has_thin_glass && !caster_idx)
        return accel.occluded(shadow, &sampler) ? Color3f{} : Color3f::white();
    Color3f tr = Color3f::white();
    uint32_t steps = 0;
    while (shadow.t_max > shadow.t_min && steps++ < 128u) {
        const auto h = accel.intersect(shadow, &sampler);
        if (h.valid()) {
            const uint32_t flags = scene.instances[h.instance_idx].flags;
            const bool is_med = (flags & LU_INSTANCE_MEDIUM_BOUNDARY) != 0u;
            const bool is_thin = (flags & LU_INSTANCE_THIN_GLASS) != 0u;
            if (!is_med && !is_thin) {
                if (caster_idx && (flags & LU_INSTANCE_REFRACTIVE_CASTER) != 0u) {
                    *caster_idx = h.instance_idx;
                    if (caster_hit_pos) *caster_hit_pos = h.position;
                }
                return {};
            }
        }
        const float seg_t = h.valid() ? h.t : shadow.t_max;
        if (volumes && medium < scene.media.size()) {
            const auto& m = scene.media[medium];
            if (m.type == MEDIUM_HOMOGENEOUS) {
                const Color3f ext = from_gpu_color(m.sigma_a) + from_gpu_color(m.sigma_s);
                tr *= exp_color(ext * -seg_t);
            } else if (m.type != MEDIUM_NONE) {
                Ray seg = shadow;
                seg.t_max = seg_t;
                tr *= accel.transmittance(seg, medium, sampler);
            }
            if (tr.is_black() || !tr.is_finite()) return {};
        }
        if (!h.valid()) break;
        const auto& inst = scene.instances[h.instance_idx];
        if (inst.flags & LU_INSTANCE_THIN_GLASS) {
            tr *= thin_glass_transmittance(scene, h, shadow.dir, shadow.wavelength_nm);
            if (tr.is_black() || !tr.is_finite()) return {};
        }
        if (volumes) medium = medium_side(scene, h, shadow.dir);
        if (h.position == shadow.origin) return {};
        shadow.origin = h.position;
        shadow.t_min = origin_eps(h.position);
        shadow.t_max -= h.t;
    }
    return tr;
}

struct Vertex {
    Vec3f p{}, n{}, ng{}, s{}, t{}, ns{}, nt{}, dn_ds{}, dn_dt{};
    Color3f albedo{};
    uint32_t inst_idx = LU_INVALID_INDEX;
    float ior = 1.5f;
    float seed_dot = 0.0f;
    bool dispersive = false;
};

struct RefractAnchor {
    Vec3f x0{};
    Vec3f p1{};
    float q_c = 0.0f;
    uint32_t caster_idx = LU_INVALID_INDEX;
};

inline void fill_vertex(const CompiledScene& scene, const SurfaceHit& hit, const Vec3f& ray_dir, float time,
                        float lambda_nm, Vertex& v) noexcept {
    v.p = hit.position;
    v.ng = hit.geom_normal;
    v.n = dot(hit.shading_frame.normal, v.ng) >= 0.0f ? hit.shading_frame.normal : -hit.shading_frame.normal;
    // Geometric tangent frame (s, t) for position parameterization; shading frame (ns, nt) for Snell constraint.
    const Frame gf = Frame::from_normal(v.ng);
    v.s = gf.tangent;
    v.t = gf.bitangent;
    const Frame sf = Frame::from_normal(v.n);
    v.ns = sf.tangent;
    v.nt = sf.bitangent;
    v.dn_ds = {};
    v.dn_dt = {};
    v.inst_idx = hit.instance_idx;
    const auto& inst = scene.instances[hit.instance_idx];
    const auto& mat = scene.materials[hit.material_idx];
    v.ior = dielectric_ior(mat, lambda_nm);
    v.dispersive = is_dispersive_material(mat);
    v.albedo = eval_bsdf_albedo(scene, hit);
    v.seed_dot = dot(v.ng, ray_dir);
    const auto tr = scene.instance_transform(hit.instance_idx, time);
    auto inv_t = [&](const Vec3f& u) -> Vec3f {
        const auto& m = tr.inv_matrix.m;
        return {m[0][0] * u.x + m[1][0] * u.y + m[2][0] * u.z, m[0][1] * u.x + m[1][1] * u.y + m[2][1] * u.z,
                m[0][2] * u.x + m[1][2] * u.y + m[2][2] * u.z};
    };
    if (inst.shape_type == SHAPE_SPHERE) {
        const Vec3f n_loc = normalize(tr.inverse_point(v.p));
        const float ln = std::max(length(inv_t(n_loc)), 1e-12f);
        auto deriv = [&](const Vec3f& e) -> Vec3f {
            const Vec3f dp = tr.inverse_vector(e);
            const Vec3f dn_loc = dp - n_loc * dot(n_loc, dp);
            const Vec3f u = inv_t(dn_loc) / ln;
            return u - v.n * dot(v.n, u);
        };
        v.dn_ds = deriv(v.s);
        v.dn_dt = deriv(v.t);
    } else if (inst.shape_type == SHAPE_TRIANGLE_MESH && hit.prim_idx < scene.triangles.size()) {
        const auto& tri = scene.triangles[hit.prim_idx];
        const Vec3f v0 = tr.apply_point(from_gpu_vec3(scene.vertices[tri.i0].pos_u));
        const Vec3f v1 = tr.apply_point(from_gpu_vec3(scene.vertices[tri.i1].pos_u));
        const Vec3f v2 = tr.apply_point(from_gpu_vec3(scene.vertices[tri.i2].pos_u));
        const Vec3f ln0 = from_gpu_vec3(scene.vertices[tri.i0].normal_v);
        const Vec3f ln1 = from_gpu_vec3(scene.vertices[tri.i1].normal_v);
        const Vec3f ln2 = from_gpu_vec3(scene.vertices[tri.i2].normal_v);
        if (length_squared(ln0) > 1e-12f && length_squared(ln1) > 1e-12f && length_squared(ln2) > 1e-12f) {
            const Vec3f e1 = v1 - v0, e2 = v2 - v0;
            const Mat2 J{dot(e1, v.s), dot(e2, v.s), dot(e1, v.t), dot(e2, v.t)};
            Mat2 Jinv{};
            if (J.invert(Jinv)) {
                // Exact barycentric coordinates & derivative of s * inv_t(a) / ||inv_t(a)||.
                const Vec3f dp = v.p - v0;
                const Vec2f uv = Jinv * Vec2f{dot(dp, v.s), dot(dp, v.t)};
                const float u = uv.x, w = uv.y;
                const Vec3f a_raw = ln0 * (1.0f - u - w) + ln1 * u + ln2 * w;
                const Vec3f v_raw = inv_t(a_raw);
                const float len_raw = length(v_raw);
                if (len_raw > 1e-12f) {
                    const float sign_n = dot(v_raw, v.ng) >= 0.0f ? 1.0f : -1.0f;
                    const Vec3f dv_du = inv_t(ln1 - ln0);
                    const Vec3f dv_dv = inv_t(ln2 - ln0);
                    const Vec3f ds = (dv_du * Jinv.a + dv_dv * Jinv.c) * (sign_n / len_raw);
                    const Vec3f dt = (dv_du * Jinv.b + dv_dv * Jinv.d) * (sign_n / len_raw);
                    v.dn_ds = ds - v.n * dot(v.n, ds);
                    v.dn_dt = dt - v.n * dot(v.n, dt);
                }
            }
        }
    }
}

inline bool trace_skip_thin(const AccelScene& accel, Ray ray, SurfaceHit& out, Sampler& sampler) noexcept {
    const auto& scene = accel.scene();
    for (uint32_t step = 0; step < 16u && ray.t_max > ray.t_min; ++step) {
        const auto h = accel.intersect(ray, &sampler);
        if (!h.valid()) return false;
        const uint32_t flags = scene.instances[h.instance_idx].flags;
        if (flags & (LU_INSTANCE_MEDIUM_BOUNDARY | LU_INSTANCE_THIN_GLASS)) {
            if (h.position == ray.origin) return false;
            ray.origin = h.position;
            ray.t_min = origin_eps(h.position);
            ray.t_max -= h.t;
            continue;
        }
        out = h;
        return true;
    }
    return false;
}

inline bool assemble_and_solve(const Vertex* chain, uint32_t k, const Vec3f& x0, const Vec3f& light_pos,
                               const Vec3f& light_dir, const Vec3f& light_normal, bool is_infinite, bool is_area,
                               Vec2f* steps, float& max_err, float& det_T) noexcept {
    Mat2 A[kMaxChain]{}, B[kMaxChain]{}, C[kMaxChain]{};
    Vec2f r[kMaxChain]{};
    Mat2 R_last{};
    max_err = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        const Vertex& vi = chain[i];
        const Vec3f x_prev = (i == 0) ? x0 : chain[i - 1].p;
        const Vec3f to_prev = x_prev - vi.p;
        const float d_o = length(to_prev);
        if (d_o < 1e-7f) return false;
        const Vec3f wo = to_prev / d_o;
        const bool fin_next = (i + 1 < k) || !is_infinite;
        float d_i = 0.0f;
        Vec3f wi = light_dir;
        if (fin_next) {
            const Vec3f x_next = (i + 1 < k) ? chain[i + 1].p : light_pos;
            const Vec3f to_next = x_next - vi.p;
            d_i = length(to_next);
            if (d_i < 1e-7f) return false;
            wi = to_next / d_i;
        }
        const float eta = (dot(vi.ng, wo) >= 0.0f) ? vi.ior : (1.0f / vi.ior);
        const Vec3f h = wo + eta * wi;
        const float H = length(h);
        if (H < 1e-6f) return false;
        const Vec3f hh = h / H;
        const Vec2f ci{dot(hh, vi.ns), dot(hh, vi.nt)};
        max_err = std::max(max_err, std::max(std::abs(ci.x), std::abs(ci.y)));
        r[i] = {-ci.x, -ci.y};
        auto proj_h = [&](const Vec3f& d) -> Vec3f { return (d - hh * dot(hh, d)) / H; };
        if (i > 0) {
            const Vertex& vp = chain[i - 1];
            const Vec3f dwo_s = (vp.s - wo * dot(wo, vp.s)) / d_o;
            const Vec3f dwo_t = (vp.t - wo * dot(wo, vp.t)) / d_o;
            const Vec3f dhh_s = proj_h(dwo_s), dhh_t = proj_h(dwo_t);
            A[i] = {dot(dhh_s, vi.ns), dot(dhh_t, vi.ns), dot(dhh_s, vi.nt), dot(dhh_t, vi.nt)};
        }
        if (i + 1 < k) {
            const Vertex& vn = chain[i + 1];
            const Vec3f dwi_s = (vn.s - wi * dot(wi, vn.s)) / d_i;
            const Vec3f dwi_t = (vn.t - wi * dot(wi, vn.t)) / d_i;
            const Vec3f dhh_s = proj_h(eta * dwi_s), dhh_t = proj_h(eta * dwi_t);
            C[i] = {dot(dhh_s, vi.ns), dot(dhh_t, vi.ns), dot(dhh_s, vi.nt), dot(dhh_t, vi.nt)};
        } else {
            const Frame lf =
                is_infinite ? Frame::from_normal(light_dir) : Frame::from_normal(is_area ? light_normal : wi);
            const Vec3f dhh_s =
                is_infinite ? proj_h(eta * lf.tangent) : proj_h(eta * (lf.tangent - wi * dot(wi, lf.tangent)) / d_i);
            const Vec3f dhh_t = is_infinite ? proj_h(eta * lf.bitangent)
                                            : proj_h(eta * (lf.bitangent - wi * dot(wi, lf.bitangent)) / d_i);
            R_last = {dot(dhh_s, vi.ns), dot(dhh_t, vi.ns), dot(dhh_s, vi.nt), dot(dhh_t, vi.nt)};
        }
        Vec3f dh_s = -(vi.s - wo * dot(wo, vi.s)) / d_o;
        Vec3f dh_t = -(vi.t - wo * dot(wo, vi.t)) / d_o;
        if (fin_next) {
            dh_s -= eta * (vi.s - wi * dot(wi, vi.s)) / d_i;
            dh_t -= eta * (vi.t - wi * dot(wi, vi.t)) / d_i;
        }
        const Vec3f dhh_s = proj_h(dh_s), dhh_t = proj_h(dh_t);
        const float hn = dot(hh, vi.n);
        B[i] = {dot(dhh_s, vi.ns) - hn * dot(vi.ns, vi.dn_ds), dot(dhh_t, vi.ns) - hn * dot(vi.ns, vi.dn_dt),
                dot(dhh_s, vi.nt) - hn * dot(vi.nt, vi.dn_ds), dot(dhh_t, vi.nt) - hn * dot(vi.nt, vi.dn_dt)};
    }
    Mat2 M[kMaxChain]{}, U[kMaxChain]{};
    Vec2f y[kMaxChain]{};
    for (uint32_t i = 0; i < k; ++i) {
        const Mat2 D = (i == 0) ? B[0] : (B[i] - A[i] * U[i - 1]);
        if (!D.invert(M[i])) return false;
        if (i + 1 < k) U[i] = M[i] * C[i];
        const Vec2f rhs = (i == 0) ? r[0] : (r[i] - A[i] * y[i - 1]);
        y[i] = M[i] * rhs;
    }
    steps[k - 1] = y[k - 1];
    for (int i = int(k) - 2; i >= 0; --i)
        steps[i] = y[i] - U[i] * steps[i + 1];
    float prod = std::abs(M[k - 1].det()) * std::abs(R_last.det());
    for (uint32_t i = 0; i + 1 < k; ++i)
        prod *= std::abs(U[i].det());
    det_T = prod;
    return std::isfinite(det_T);
}

// Deterministic 50/50 mixture: tight local cone around the straight shadow hit + full caster bounding cone.
[[nodiscard]] inline Vec3f sample_caster_seed_dir(const Vec3f& x0, const Vec3f& center, float radius,
                                                  const Vec3f& hit_pos, const Vec3f& fallback_dir, Vec2f u) noexcept {
    const bool local_branch = u.x < 0.5f;
    const float ux = local_branch ? (2.0f * u.x) : (2.0f * (u.x - 0.5f));
    const Vec3f target_c = local_branch ? hit_pos : center;
    const float target_r = std::max(local_branch ? (0.28f * radius) : radius, 1e-5f);
    const Vec3f to_c = target_c - x0;
    const float dist = length(to_c);
    if (dist > target_r * 1.001f) {
        const float sin_max = std::min(0.9995f, target_r / dist);
        const float cos_max = std::sqrt(std::max(0.0f, 1.0f - sin_max * sin_max));
        const float cos_t = 1.0f - ux * (1.0f - cos_max);
        const float sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
        const float phi = kTwoPi * u.y;
        return normalize(
            Frame::from_normal(to_c / dist).to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t}));
    }
    const float cos_t = ux;
    const float sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
    const float phi = kTwoPi * u.y;
    return normalize(Frame::from_normal(fallback_dir).to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t}));
}

inline bool solve_seed_chain(const AccelScene& accel, const Vec3f& x0, const Vec3f& seed_dir, float time,
                             float lambda_nm, const LightDirectSample& light, bool is_infinite, bool is_area,
                             uint32_t expected_caster_idx, Sampler& sampler, Vertex* chain, uint32_t& out_k,
                             float& out_det_T) noexcept {
    const auto& scene = accel.scene();
    uint32_t k = 0;
    Ray seed{x0, seed_dir, origin_eps(x0), kInfinity, time, lambda_nm};
    for (uint32_t step = 0; step < 32u; ++step) {
        const auto h = accel.intersect(seed, &sampler);
        if (!h.valid()) break;
        const auto& inst = scene.instances[h.instance_idx];
        if (inst.flags & (LU_INSTANCE_MEDIUM_BOUNDARY | LU_INSTANCE_THIN_GLASS)) {
            if (h.position == seed.origin) return false;
            seed.origin = h.position;
            seed.t_min = origin_eps(h.position);
            continue;
        }
        if (inst.flags & LU_INSTANCE_REFRACTIVE_CASTER) {
            if (!is_infinite && k > 0 && length(h.position - x0) >= light.distance) break;
            if (k >= kMaxChain) return false;
            fill_vertex(scene, h, seed.dir, time, lambda_nm, chain[k++]);
            if (h.position == seed.origin) return false;
            seed.origin = h.position;
            seed.t_min = origin_eps(h.position);
            continue;
        }
        break;
    }
    if (k == 0 || chain[0].inst_idx != expected_caster_idx) return false;
    if (k == 1 && (scene.instances[expected_caster_idx].flags & LU_INSTANCE_M06) &&
        scene.lights[light.light_idx].type == LIGHT_DIRECTIONAL)
        return false;

    Vec2f steps[kMaxChain]{};
    float max_err = 1.0f, prev_err = 1e9f, det_T = 0.0f;
    bool converged = false;
    for (uint32_t iter = 0; iter < kMaxIterations; ++iter) {
        if (!assemble_and_solve(chain, k, x0, light.light_pos, light.wi, light.light_normal, is_infinite, is_area,
                                steps, max_err, det_T))
            return false;
        if (max_err < 1e-4f) {
            converged = true;
            break;
        }
        if (iter >= 2u && max_err > 0.20f && max_err >= prev_err * 0.92f) return false;
        prev_err = max_err;
        Vec3f dxs[kMaxChain]{};
        for (uint32_t i = 0; i < k; ++i) {
            Vec3f dx = chain[i].s * steps[i].x + chain[i].t * steps[i].y;
            const Vec3f x_prev = (i == 0) ? x0 : chain[i - 1].p;
            float max_step = 0.5f * length(x_prev - chain[i].p);
            if (i + 1 < k || !is_infinite) {
                const Vec3f x_next = (i + 1 < k) ? chain[i + 1].p : light.light_pos;
                max_step = std::min(max_step, 0.5f * length(x_next - chain[i].p));
            }
            const float len = length(dx);
            if (len > max_step && len > 1e-12f) dx *= max_step / len;
            dxs[i] = dx;
        }
        float beta = 1.0f;
        bool projected = false;
        for (uint32_t sub = 0; sub < 3u; ++sub) {
            Vertex next_chain[kMaxChain]{};
            bool ok = true;
            Vec3f prev_p = x0;
            for (uint32_t i = 0; i < k; ++i) {
                const Vec3f target = chain[i].p + dxs[i] * beta;
                const Vec3f to_t = target - prev_p;
                const float dist = length(to_t);
                if (dist < 1e-7f) {
                    ok = false;
                    break;
                }
                const Vec3f dir = to_t / dist;
                SurfaceHit ph{};
                const float proj_eps = std::min(origin_eps(prev_p), 0.1f * dist);
                if (!trace_skip_thin(accel, {prev_p, dir, proj_eps, kInfinity, time, lambda_nm}, ph, sampler) ||
                    ph.instance_idx != chain[i].inst_idx || dot(ph.geom_normal, dir) * chain[i].seed_dot <= 0.0f) {
                    ok = false;
                    break;
                }
                fill_vertex(scene, ph, dir, time, lambda_nm, next_chain[i]);
                prev_p = next_chain[i].p;
            }
            if (ok) {
                for (uint32_t i = 0; i < k; ++i)
                    chain[i] = next_chain[i];
                projected = true;
                break;
            }
            beta *= 0.5f;
        }
        if (!projected) return false;
    }
    if (!converged || !(det_T > 0.0f)) return false;

    // Verify physical transmission (non-TIR, opposite sides of both normals) at every interface.
    for (uint32_t i = 0; i < k; ++i) {
        const Vertex& vi = chain[i];
        const Vec3f wo = normalize(((i == 0) ? x0 : chain[i - 1].p) - vi.p);
        const Vec3f wi = (i + 1 < k) ? normalize(chain[i + 1].p - vi.p)
                                     : (is_infinite ? light.wi : normalize(light.light_pos - vi.p));
        const float co_s = dot(vi.n, wo), ci_s = dot(vi.n, wi);
        const float co_g = dot(vi.ng, wo), ci_g = dot(vi.ng, wi);
        if (co_s * ci_s >= 0.0f || co_g * ci_g >= 0.0f) return false;
        const float eta = (co_g >= 0.0f) ? vi.ior : (1.0f / vi.ior);
        if (fresnel_dielectric(std::abs(co_s), eta) >= 0.9999f) return false;
    }
    if (is_area) {
        const Vec3f from_l = normalize(chain[k - 1].p - light.light_pos);
        if (dot(from_l, light.light_normal) <= 0.0f) return false;
    }
    out_k = k;
    out_det_T = det_T;
    return true;
}

// M01: Companion single-seed replay for continuous PT paths hitting a finite sun disk or area light.
[[nodiscard]] inline float paired_seed_pt_mis(const AccelScene& accel, const RefractAnchor& anchor,
                                              const Vec3f& last_refract_pos, uint32_t light_idx, const Vec3f& hit_pos,
                                              const Vec3f& hit_normal, const Vec3f& ray_dir, float p_y,
                                              bool is_infinite, bool is_area, float time, float lambda_nm,
                                              uint32_t chain_len, bool volumes, uint32_t medium,
                                              Sampler& sampler) noexcept {
    const auto& scene = accel.scene();
    if (anchor.caster_idx >= scene.instances.size() || anchor.q_c <= 0.0f || p_y <= 0.0f) return 1.0f;
    Vec3f shadow_dir = ray_dir;
    float shadow_dist = kInfinity;
    if (!is_infinite) {
        const Vec3f to_l = hit_pos - anchor.x0;
        shadow_dist = length(to_l);
        if (shadow_dist <= 2.0f * origin_eps(anchor.x0)) return 1.0f;
        shadow_dir = to_l / shadow_dist;
    }
    // Eligibility gate MUST match bridge B: straight shadow from anchor.x0 must hit anchor.caster_idx.
    uint32_t hit_caster = LU_INVALID_INDEX;
    Vec3f hit_caster_pos{};
    const float seps = origin_eps(anchor.x0);
    const Ray shadow{anchor.x0, shadow_dir, seps, is_infinite ? kInfinity : (shadow_dist - seps), time, lambda_nm};
    const Color3f tr = shadow_visibility(accel, shadow, medium, volumes, sampler, &hit_caster, &hit_caster_pos);
    if (!tr.is_black() || hit_caster != anchor.caster_idx) return 1.0f;

    LightDirectSample light{};
    light.light_idx = light_idx;
    light.wi = shadow_dir;
    light.light_pos = hit_pos;
    light.light_normal = hit_normal;
    light.distance = shadow_dist;
    light.is_delta = false;
    const auto& caster = scene.instances[anchor.caster_idx];
    const Vec3f bound_c = from_gpu_vec3(caster.bound);
    const float bound_r = caster.bound.w;
    const Vec3f seed_dir =
        sample_caster_seed_dir(anchor.x0, bound_c, bound_r, hit_caster_pos, shadow_dir, sampler.next_2d());
    Vertex tmp_chain[kMaxChain]{};
    uint32_t tmp_k = 0;
    float tmp_det = 0.0f;
    if (!solve_seed_chain(accel, anchor.x0, seed_dir, time, lambda_nm, light, is_infinite, is_area, anchor.caster_idx,
                          sampler, tmp_chain, tmp_k, tmp_det))
        return 1.0f;
    const float match_tol = std::max(2e-3f * bound_r, 2e-4f);
    if (tmp_k != chain_len || length(tmp_chain[0].p - anchor.p1) >= match_tol ||
        length(tmp_chain[tmp_k - 1].p - last_refract_pos) >= match_tol)
        return 1.0f;
    const Vec3f to_x1 = tmp_chain[0].p - anchor.x0;
    const float d_01 = length(to_x1);
    if (d_01 < 1e-6f) return 1.0f;
    const float cos_1o = std::abs(dot(tmp_chain[0].ng, to_x1 / d_01));
    const float g_unscaled = (cos_1o / (d_01 * d_01)) * tmp_det;
    if (!(g_unscaled > 0.0f) || !std::isfinite(g_unscaled)) return 1.0f;
    const float qg = anchor.q_c * g_unscaled;
    const float denom = p_y * p_y + qg * qg;
    return denom > 0.0f ? (qg * qg) / denom : 1.0f;
}

// M04: Exact zero-Newton flat-faceted directional TIR & dispersive beam caustics (TT / TRT / TRRT).
[[nodiscard]] inline Color3f eval_facet_beams(const AccelScene& accel, const SurfaceHit& hit, const Ray& ray,
                                              const Vec3f& x0, uint32_t medium, bool is_sss_exit, bool volumes,
                                              Sampler& sampler, const HwssPacket& hwss = {}) noexcept {
    const auto& scene = accel.scene();
    if (!scene.has_facet_beams || scene.facet_beams.empty()) return {};
    const auto& bb = scene.facet_beam_bounds;
    if (x0.x < bb.min.x || x0.y < bb.min.y || x0.z < bb.min.z || x0.x > bb.max.x || x0.y > bb.max.y || x0.z > bb.max.z)
        return {};

    const Vec3f raw_ext = bb.max - bb.min;
    const Vec3f ext{std::max(raw_ext.x, 1e-4f), std::max(raw_ext.y, 1e-4f), std::max(raw_ext.z, 1e-4f)};
    const int ix = std::clamp(int((x0.x - bb.min.x) / ext.x * float(LU_FACET_GRID_RES)), 0, int(LU_FACET_GRID_RES) - 1);
    const int iy = std::clamp(int((x0.y - bb.min.y) / ext.y * float(LU_FACET_GRID_RES)), 0, int(LU_FACET_GRID_RES) - 1);
    const int iz = std::clamp(int((x0.z - bb.min.z) / ext.z * float(LU_FACET_GRID_RES)), 0, int(LU_FACET_GRID_RES) - 1);
    const uint32_t cell = (uint32_t(iz) * LU_FACET_GRID_RES + uint32_t(iy)) * LU_FACET_GRID_RES + uint32_t(ix);
    if (cell + 1u >= scene.facet_grid_offsets.size()) return {};
    const uint32_t g_beg = scene.facet_grid_offsets[cell];
    const uint32_t g_end = scene.facet_grid_offsets[cell + 1u];
    if (g_beg >= g_end) return {};

    const float hero_lambda = std::abs(ray.wavelength_nm);
    const float hwss_denom = hwss.active ? hwss.sum_pdf() : 4.0f;
    const Color3f non_disp_spec = hwss.rgb(hero_lambda);
    Color3f total{};
    for (uint32_t gi = g_beg; gi < g_end; ++gi) {
        const auto& beam = scene.facet_beams[scene.facet_grid_indices[gi]];
        const Vec3f d0_m = from_gpu_vec3(beam.d0_sin);
        if (dot(hit.geom_normal, d0_m) <= -beam.d0_sin.w) continue;
        const Vec3f oc_b = from_gpu_vec3(beam.center_r) - x0;
        const float proj_b = dot(oc_b, d0_m);
        if (proj_b < -beam.center_r.w) continue;
        const float r_eff = beam.center_r.w + std::max(proj_b, 0.0f) * beam.d0_sin.w;
        const Vec3f perp_b = oc_b - d0_m * proj_b;
        if (length_squared(perp_b) > r_eff * r_eff) continue;
        const Vec3f dl0 = from_gpu_vec3(beam.dir_lambda0);
        const Vec3f dl1 = from_gpu_vec3(beam.dir_lambda1);
        const Vec3f fan_n = cross(dl0, dl1);
        const float fan_len = length(fan_n);
        if (fan_len > 1e-5f) {
            const float out_plane = std::abs(dot(oc_b, fan_n / fan_len));
            if (out_plane > beam.center_r.w + std::max(proj_b, 0.0f) * beam.dir_lambda1.w) continue;
        }
        if (beam.inst_idx >= scene.instances.size() || beam.light_idx >= scene.lights.size() ||
            beam.material_idx >= scene.materials.size())
            continue;
        const uint32_t k = beam.k_rt & 0xFu;
        const uint32_t rt_bits = (beam.k_rt >> 4) & 0xFu;
        if (k < 2u || k > 4u) continue;
        const auto& mat = scene.materials[beam.material_idx];
        const bool disp = is_dispersive_material(mat) && hero_lambda > 0.0f;
        const uint32_t n_wl = disp ? 4u : 1u;
        const Color3f albedo = from_gpu_color(mat.albedo_const);
        const auto& l = scene.lights[beam.light_idx];
        const Vec3f D = normalize(from_gpu_vec3(l.dir_power));
        Vec3f normals[4]{};
        float plane_d[4]{};
        for (uint32_t i = 0; i < k; ++i) {
            const auto pl = scene.facet_planes[beam.plane_idx[i]].normal_d;
            normals[i] = from_gpu_vec3(pl);
            plane_d[i] = pl.w;
        }
        const Vec3f beam_c = from_gpu_vec3(beam.center_r);
        const float r_pad2 = sqr(beam.center_r.w + 2e-4f);
        const auto& gb = scene.instances[beam.inst_idx].bound;
        const Vec3f oc = from_gpu_vec3(gb) - x0;
        const float gb_r2 = gb.w * gb.w * 1.04f;

        for (uint32_t kw = 0; kw < n_wl; ++kw) {
            float wl_weight = 1.0f;
            float lam_k = hero_lambda;
            if (disp) {
                wl_weight = hwss.active ? (hwss_denom > 0.0f ? hwss.w[kw] / hwss_denom : 0.0f) : 0.25f;
                if (wl_weight <= 0.0f) continue;
                lam_k = hwss_lambda(hero_lambda, kw);
            }
            if (disp) {
                const float t_lam = std::clamp((lam_k - 380.0f) * (1.0f / 340.0f), 0.0f, 1.0f);
                const Vec3f d_est = normalize(lerp(dl0, dl1, t_lam));
                const float p_est = dot(oc_b, d_est);
                const float r_est = beam.center_r.w + std::max(p_est, 0.0f) * (beam.dir_lambda1.w + 0.025f);
                const Vec3f perp_e = oc_b - d_est * p_est;
                if (length_squared(perp_e) > r_est * r_est) continue;
            }
            const float ior = dielectric_ior(mat, lam_k);
            if (ior <= 1.0001f) continue;

            Vec3f dirs[5]{};
            dirs[k] = D;
            Color3f f_spec = Color3f::white();
            float jac = 1.0f;
            bool valid = true;
            for (int i = int(k) - 1; i >= 0; --i) {
                const Vec3f n = normals[i];
                const Vec3f d_next = dirs[i + 1];
                const bool is_refl = ((rt_bits >> uint32_t(i)) & 1u) != 0u;
                if (is_refl) {
                    const float c = dot(n, d_next);
                    if (c >= -1e-4f) {
                        valid = false;
                        break;
                    }
                    dirs[i] = d_next - n * (2.0f * c);
                    const float f = fresnel_dielectric(-c, 1.0f / ior);
                    f_spec *= Color3f{f};
                } else if (i == int(k) - 1) {
                    const float cos_out = dot(n, d_next);
                    if (cos_out <= 1e-4f) {
                        valid = false;
                        break;
                    }
                    const Vec3f d_par = (d_next - n * cos_out) / ior;
                    const float sin2_in = length_squared(d_par);
                    if (sin2_in >= 1.0f - 1e-6f) {
                        valid = false;
                        break;
                    }
                    const float cos_in = std::sqrt(1.0f - sin2_in);
                    dirs[i] = d_par + n * cos_in;
                    const float f = fresnel_dielectric(cos_out, ior);
                    f_spec *= albedo * (1.0f - f);
                    jac *= cos_out / cos_in;
                } else {
                    const float c_in = dot(n, d_next);
                    if (c_in >= -1e-4f) {
                        valid = false;
                        break;
                    }
                    const Vec3f d_par = (d_next - n * c_in) * ior;
                    const float sin2_out = length_squared(d_par);
                    if (sin2_out >= 1.0f - 1e-6f) {
                        valid = false;
                        break;
                    }
                    const float cos_out = std::sqrt(1.0f - sin2_out);
                    dirs[i] = d_par - n * cos_out;
                    const float f = fresnel_dielectric(cos_out, ior);
                    f_spec *= albedo * (1.0f - f);
                    jac *= (-c_in) / cos_out;
                }
            }
            if (!valid || f_spec.is_black() || !(jac > 0.0f) || !std::isfinite(jac)) continue;

            const Vec3f d0 = dirs[0];
            if (dot(hit.geom_normal, d0) <= 0.0f) continue;
            const float denom0 = dot(normals[0], d0);
            if (denom0 >= -1e-5f) continue;
            const float t_pl0 = (plane_d[0] - dot(normals[0], x0)) / denom0;
            if (t_pl0 <= 0.0f) continue;
            const Vec3f dp0 = (x0 + d0 * t_pl0) - beam_c;
            if (length_squared(dp0) > r_pad2) continue;
            const float proj = dot(oc, d0);
            if (proj < -gb.w) continue;
            const Vec3f perp = oc - d0 * proj;
            if (length_squared(perp) > gb_r2) continue;
            BsdfEval e{};
            if (is_sss_exit) {
                e.pdf = dot(hit.geom_normal, d0) * kInvPi;
                if (e.pdf <= 0.0f) continue;
                e.value = Color3f{e.pdf};
            } else {
                const auto& frame = hit.shading_frame;
                e = eval_bsdf(scene, hit, frame.to_local(-ray.dir), frame.to_local(d0), TransportMode::Radiance,
                              disp ? lam_k : ray.wavelength_nm);
                if (!e.is_valid()) continue;
            }

            Vec3f cur_p = x0;
            uint32_t cur_med = medium;
            if (volumes && !is_sss_exit && dot(hit.geom_normal, ray.dir) * dot(hit.geom_normal, d0) > 0.0f)
                cur_med = medium_side(scene, hit, d0);
            Color3f tr = Color3f::white();
            bool hit_ok = true;
            for (uint32_t seg = 0; seg < k; ++seg) {
                SurfaceHit sh{};
                const Ray seg_ray{cur_p, dirs[seg], origin_eps(cur_p), kInfinity, ray.time, lam_k};
                if (seg == 0) {
                    if (!trace_skip_thin(accel, seg_ray, sh, sampler) || sh.instance_idx != beam.inst_idx ||
                        dot(sh.geom_normal, normals[0]) < 0.998f) {
                        hit_ok = false;
                        break;
                    }
                    if (volumes && cur_med < scene.media.size() && scene.media[cur_med].type == MEDIUM_HOMOGENEOUS) {
                        const auto& hm = scene.media[cur_med];
                        tr *= exp_color((from_gpu_color(hm.sigma_a) + from_gpu_color(hm.sigma_s)) * -sh.t);
                    }
                } else {
                    sh = accel.intersect(seg_ray, &sampler);
                    if (!sh.valid() || sh.instance_idx != beam.inst_idx || dot(sh.geom_normal, normals[seg]) < 0.998f) {
                        hit_ok = false;
                        break;
                    }
                    const uint32_t int_med = scene.instances[beam.inst_idx].interior_medium_idx;
                    if (volumes && int_med < scene.media.size() && scene.media[int_med].type == MEDIUM_HOMOGENEOUS) {
                        const auto& hm = scene.media[int_med];
                        tr *= exp_color((from_gpu_color(hm.sigma_a) + from_gpu_color(hm.sigma_s)) * -sh.t);
                    }
                }
                cur_p = sh.position;
            }
            if (!hit_ok || tr.is_black()) continue;

            uint32_t exit_med = scene.instances[beam.inst_idx].exterior_medium_idx;
            if (exit_med == LU_INVALID_INDEX) exit_med = scene.global_medium_idx;
            const Ray to_light{cur_p, D, origin_eps(cur_p), kInfinity, ray.time, lam_k};
            tr *= shadow_visibility(accel, to_light, exit_med, volumes, sampler);
            if (tr.is_black() || !tr.is_finite()) continue;

            Color3f contrib = e.value * from_gpu_color(l.radiance) * jac * f_spec * tr;
            if (disp)
                contrib *= wavelength_to_rgb(lam_k) * wl_weight;
            else
                contrib *= non_disp_spec;
            if (contrib.is_finite()) total += contrib;
        }
    }
    return total;
}

inline m06::V wide(Vec3f v) { return {v.x, v.y, v.z}; }

// Traverse one preorder tree per caster; the straight shadow is neither a
// visibility test nor a support test for bent rays.
template <class Visitor>
inline void visit_m06(const CompiledScene& scene, Vec3f x, Vec3f D, float time, float lambda, Visitor visit,
                      double radius = 0) {
    for (uint32_t i = 0; i < scene.m06_nodes.size();) {
        const auto& tree = scene.m06_nodes[i];
        const auto& inst = scene.instances[tree.instance_idx];
        const auto xf = scene.instance_transform(tree.instance_idx, time);
        const auto transpose = xf.matrix.transpose();
        const auto light = wide(transpose.transform_vector(D));
        const float scale = std::max({length(xf.apply_vector({1, 0, 0})), length(xf.apply_vector({0, 1, 0})),
                                      length(xf.apply_vector({0, 0, 1}))});
        const float ior = dielectric_ior(scene.materials[inst.material_idx], lambda);
        while (i < tree.end) {
            const auto& node = scene.m06_nodes[i];
            Vec3f d = xf.apply_point(from_gpu_vec3(node.ball)) - x;
            const auto w = wide(transpose.transform_vector(normalize(d)));
            if (radius >= 0 && !m06::candidate(w, light, wide(from_gpu_vec3(node.cone)), node.cone.w,
                                               node.ball.w * scale + radius, length(d), scale, ior)) {
                i = node.end;
                continue;
            }
            ++i;
            if (node.prim_idx != LU_INVALID_INDEX) visit(node, inst, xf, ior);
        }
    }
}

inline Vec3f narrow(m06::V v) { return {float(v.x), float(v.y), float(v.z)}; }

inline bool p04_camera(const CompiledScene& s, bool volumes) {
    return !volumes && s.camera.type == CAM_PERSPECTIVE && !s.has_spectral_features && s.lights.size() == 1 &&
           s.lights.front().type == LIGHT_DIRECTIONAL;
}

inline bool p04_receiver(const CompiledScene& scene, const GpuInstance& inst) {
    return inst.shape_type == SHAPE_RECTANGLE && !(inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) &&
           inst.material_idx < scene.materials.size() && scene.materials[inst.material_idx].type == MAT_DIFFUSE;
}

inline m06::Film p04_film(const GpuCamera& c, float i = 0, float j = 0) {
    const auto m = from_gpu_mat4(c.camera_to_world);
    float pitch = 2 * std::tan(0.5f * c.fov_y_rad) / c.height;
    return {wide(m.transform_point({})), wide(m.transform_vector({i * pitch, -j * pitch, 1})),
            wide(m.transform_vector({pitch, 0, 0})), wide(m.transform_vector({0, -pitch, 0}))};
}

struct M06Leaf {
    Vec3f p, E, F, ng, n, nu, nv;
    m06::Patch patch() const { return {wide(p), wide(E), wide(F), wide(n), wide(nu), wide(nv)}; }
};

inline M06Leaf m06_leaf(const CompiledScene& scene, const GpuM06Node& node, const Transform& xf, Vec3f x) {
    const auto& tri = scene.triangles[node.prim_idx];
    const auto& a = scene.vertices[tri.i0];
    const auto& b = scene.vertices[tri.i1];
    const auto& c = scene.vertices[tri.i2];
    const auto p0 = from_gpu_vec3(a.pos_u);
    const auto e = from_gpu_vec3(b.pos_u) - p0, f = from_gpu_vec3(c.pos_u) - p0;
    const auto p = xf.apply_point(p0) - x, E = xf.apply_vector(e), F = xf.apply_vector(f);
    const auto ng = xf.apply_normal(cross(e, f));
    const auto invt = xf.inv_matrix.transpose();
    const auto n = invt.transform_vector(from_gpu_vec3(a.normal_v));
    const auto nu = invt.transform_vector(from_gpu_vec3(b.normal_v)) - n,
               nv = invt.transform_vector(from_gpu_vec3(c.normal_v)) - n;
    return {p, E, F, ng, n, nu, nv};
}

// Both charts evaluate the same two visibility segments, material and Fresnel.
inline Color3f m06_path(const AccelScene& accel, const SurfaceHit& hit, const Ray& ray, Vec3f x, uint32_t medium,
                        bool is_sss_exit, bool volumes, Vec3f D, Sampler& sampler, const GpuM06Node& node,
                        const M06Leaf& leaf, float eta, bool reflection, m06::Root root, Vec3f y, Vec3f w, float r) {
    const auto& scene = accel.scene();
    const auto& inst = scene.instances[node.instance_idx];
    const auto& mat = scene.materials[inst.material_idx];
    const float u = float(root.u), v = float(root.v);
    const auto& [p, E, F, ng, n, nu, nv] = leaf;
    const float cos_s = std::abs(dot(w, normalize(n + nu * u + nv * v)));
    const float fr = fresnel_dielectric(cos_s, eta);
    const float spec = reflection ? fr : 1 - fr;
    if (!(spec > 0)) return {};
    Color3f bsdf;
    if (is_sss_exit)
        bsdf = Color3f{std::max(0.0f, dot(hit.geom_normal, w)) * kInvPi};
    else {
        const auto& frame = hit.shading_frame;
        bsdf = eval_bsdf(scene, hit, frame.to_local(-ray.dir), frame.to_local(w), TransportMode::Radiance,
                         ray.wavelength_nm)
                   .value;
    }
    if (bsdf.is_black()) return {};
    auto med = medium;
    if (volumes && !is_sss_exit && dot(hit.geom_normal, ray.dir) * dot(hit.geom_normal, w) > 0)
        med = medium_side(scene, hit, w);
    const float eps = std::min(origin_eps(x), r * 0.1f);
    auto tr = shadow_visibility(accel, {x, w, eps, r - eps, ray.time, ray.wavelength_nm}, med, volumes, sampler);
    if (tr.is_black()) return {};
    SurfaceHit interface{};
    interface.position = y;
    interface.geom_normal = ng;
    interface.instance_idx = node.instance_idx;
    interface.material_idx = inst.material_idx;
    if (volumes) med = medium_side(scene, interface, D);
    tr *=
        shadow_visibility(accel, {y, D, origin_eps(y), kInfinity, ray.time, ray.wavelength_nm}, med, volumes, sampler);
    if (ray.wavelength_nm < 0 && is_dispersive_material(mat)) tr *= wavelength_to_rgb(-ray.wavelength_nm);
    if (!reflection) {
        const auto& tri = scene.triangles[node.prim_idx];
        const auto& a = scene.vertices[tri.i0];
        const auto& b = scene.vertices[tri.i1];
        const auto& c = scene.vertices[tri.i2];
        const auto uv = [](const GpuVertex& vertex) { return Vec2f{vertex.pos_u.w, vertex.normal_v.w}; };
        interface.uv = uv(a) * (1 - u - v) + uv(b) * u + uv(c) * v;
        tr *= eval_bsdf_albedo(scene, interface);
    }
    const auto value = bsdf * tr * (float(root.g) * spec);
    return value.is_finite() ? value : Color3f{};
}

[[nodiscard]] inline Color3f eval_m06(const AccelScene& accel, const SurfaceHit& hit, const Ray& ray, Vec3f x,
                                      uint32_t medium, bool is_sss_exit, bool volumes, const LightDirectSample& light,
                                      Sampler& sampler, bool p04) {
    const auto& scene = accel.scene();
    const Vec3f D = light.wi;
    Color3f sum{};
    m06::V area{};
    if (p04 && p04_receiver(scene, scene.instances[hit.instance_idx]))
        area = m06::pixel_area(p04_film(scene.camera), wide(x), wide(hit.geom_normal));
    visit_m06(scene, x, D, ray.time, ray.wavelength_nm,
              [&](const GpuM06Node& node, const GpuInstance&, const Transform& xf, float ior) {
                  const auto leaf = m06_leaf(scene, node, xf, x);
                  const auto& [p, E, F, ng, n, nu, nv] = leaf;
                  const float side = dot(ng, p);
                  const bool reflection = side * dot(ng, D) < 0;
                  const float eta = side > 0 ? 1.0f / ior : ior;
                  const auto roots = m06::solve(leaf.patch(), wide(D), reflection ? 1 : eta, reflection,
                                                !reflection && side > 0 && eta < 1 ? area : m06::V{});
                  for (int i = 0; i < roots.count; ++i) {
                      const auto root = roots.roots[i];
                      if (!m06::owns(node.ownership, root.u, root.v)) continue;
                      const float u = float(root.u), v = float(root.v);
                      const auto d = p + E * u + F * v;
                      sum += m06_path(accel, hit, ray, x, medium, is_sss_exit, volumes, D, sampler, node, leaf, eta,
                                      reflection, root, x + d, normalize(d), length(d));
                  }
              });
    return sum * light.weight;
}

// Launch once per primary sample, even on a camera miss. The unused pinhole
// aperture pair is uniform in every triangle stratum. A camera first-hit test
// handles partial pixels and occlusion without conditioning on the raster draw.
inline Color3f splat_p04(const AccelScene& accel, uint32_t px, uint32_t py, float time, Vec2f uv, Sampler& sampler) {
    const auto& scene = accel.scene();
    const auto& c = scene.camera;
    const auto film = p04_film(c, px + .5f - .5f * c.width, py + .5f - .5f * c.height);
    const auto D = from_gpu_vec3(scene.lights.front().dir_power);
    if (uv.x + uv.y > 1) uv = Vec2f{1, 1} - uv;
    Color3f sum{};
    for (uint32_t id = 0; id < scene.instances.size(); ++id) {
        if (!p04_receiver(scene, scene.instances[id])) continue;
        const auto floor = scene.instance_transform(id, time);
        const auto plane = wide(floor.apply_point({})), h = wide(floor.apply_normal({0, 0, 1}));
        m06::V center;
        double radius;
        if (!m06::pixel_bounds(film, plane, h, center, radius)) continue;
        visit_m06(
            scene, narrow(center), D, time, 0,
            [&](const GpuM06Node& node, const GpuInstance&, const Transform& xf, float ior) {
                if (!m06::owns(node.ownership, uv.x, uv.y)) return;
                const auto leaf = m06_leaf(scene, node, xf, {});
                if (!(dot(leaf.ng, D) > 0)) return;
                const auto sample = m06::splat(leaf.patch(), wide(D), 1.f / ior, uv.x, uv.y, film, plane, h);
                if (!(sample.g > 0)) return;
                const auto x = narrow(sample.x);
                const Ray ray{narrow(film.eye), normalize(narrow(sample.x - film.eye)), kEpsilon, kInfinity, time};
                const auto hit = accel.intersect(ray, &sampler);
                if (hit.instance_idx != id) return;
                sum += m06_path(accel, hit, ray, x, LU_INVALID_INDEX, false, false, D, sampler, node, leaf, 1.f / ior,
                                false, {uv.x, uv.y, sample.g}, leaf.p + leaf.E * uv.x + leaf.F * uv.y, narrow(sample.w),
                                float(sample.r));
            },
            radius);
    }
    return sum * from_gpu_color(scene.lights.front().radiance);
}

// Refractive Manifold NEE: zero-Bernoulli Paired-Seed MIS (M01) on finite emitters,
// Bernoulli SMS on curved-caster Dirac-delta lights (flat-faceted directional casters owned by M04).
[[nodiscard]] inline Color3f eval_mnee(const AccelScene& accel, const SurfaceHit& hit, const Ray& ray, const Vec3f& x0,
                                       uint32_t medium, bool is_sss_exit, bool volumes, const LightDirectSample& light,
                                       uint32_t caster_idx, const Vec3f& caster_hit_pos, Sampler& sampler) noexcept {
    const auto& scene = accel.scene();
    if (!scene.has_refractive_casters || caster_idx >= scene.instances.size() || light.light_idx >= scene.lights.size())
        return {};
    const auto& l = scene.lights[light.light_idx];
    const auto& caster = scene.instances[caster_idx];
    if ((caster.flags & LU_INSTANCE_FACET_CASTER) && l.type == LIGHT_DIRECTIONAL) return {};
    const bool is_infinite =
        (l.type == LIGHT_DIRECTIONAL || l.type == LIGHT_PHYSICAL_SKY || l.type == LIGHT_ENVIRONMENT);
    const bool is_area = (l.type == LIGHT_AREA_RECT || l.type == LIGHT_AREA_SPHERE || l.type == LIGHT_AREA_MESH);
    if (!light.is_delta && !is_area && !is_physical_sky_sun(l, light.wi)) return {};

    const Vec3f bound_c = from_gpu_vec3(caster.bound);
    const float bound_r = caster.bound.w;

    // 1. Draw initial random seed in deterministic 50/50 local-hit + bounding-cone mixture and solve.
    Vertex chain[kMaxChain]{};
    uint32_t k = 0;
    float det_T = 0.0f;
    const Vec3f seed_dir = sample_caster_seed_dir(x0, bound_c, bound_r, caster_hit_pos, light.wi, sampler.next_2d());
    if (!solve_seed_chain(accel, x0, seed_dir, ray.time, ray.wavelength_nm, light, is_infinite, is_area, caster_idx,
                          sampler, chain, k, det_T))
        return {};

    // 2. Evaluate BSDF, Fresnel chain, dispersion activation, and geometric Jacobian.
    const Vec3f to_x1 = chain[0].p - x0;
    const float d_01 = length(to_x1);
    if (d_01 < 1e-6f) return {};
    const Vec3f omega_0 = to_x1 / d_01;
    BsdfEval e{};
    if (is_sss_exit) {
        e.pdf = dot(hit.geom_normal, omega_0) * kInvPi;
        if (e.pdf <= 0.0f) return {};
        e.value = Color3f{e.pdf};
    } else {
        const auto& frame = hit.shading_frame;
        e = eval_bsdf(scene, hit, frame.to_local(-ray.dir), frame.to_local(omega_0), TransportMode::Radiance,
                      ray.wavelength_nm);
        if (!e.is_valid()) return {};
    }

    Color3f f_spec = Color3f::white();
    float eta_factor = 1.0f;
    bool hit_dispersive = false;
    for (uint32_t i = 0; i < k; ++i) {
        const Vertex& vi = chain[i];
        const Vec3f wo = normalize(((i == 0) ? x0 : chain[i - 1].p) - vi.p);
        const float co_s = dot(vi.n, wo), co_g = dot(vi.ng, wo);
        const float eta = (co_g >= 0.0f) ? vi.ior : (1.0f / vi.ior);
        const float f = fresnel_dielectric(std::abs(co_s), eta);
        f_spec *= vi.albedo * (1.0f - f);
        eta_factor /= (eta * eta);
        hit_dispersive = hit_dispersive || vi.dispersive;
    }
    const float cos_1o = std::abs(dot(chain[0].ng, omega_0));
    const float g_unscaled = (cos_1o / (d_01 * d_01)) * det_T;
    const float g_rad = eta_factor * g_unscaled;
    if (!(g_rad > 0.0f) || !std::isfinite(g_rad)) return {};

    // 3. Verify visibility & accumulate medium/thin-glass transmittance along every converged segment.
    uint32_t cur_med = medium;
    if (volumes && !is_sss_exit && dot(hit.geom_normal, ray.dir) * dot(hit.geom_normal, omega_0) > 0.0f)
        cur_med = medium_side(scene, hit, omega_0);
    Color3f tr = Color3f::white();
    for (uint32_t seg = 0; seg <= k; ++seg) {
        const Vec3f a = (seg == 0) ? x0 : chain[seg - 1].p;
        Vec3f dir{};
        float dist = kInfinity;
        float seg_eps = origin_eps(a);
        if (seg < k) {
            const Vec3f d = chain[seg].p - a;
            dist = length(d);
            if (dist <= 1e-6f) return {};
            seg_eps = std::min(seg_eps, 0.1f * dist);
            dir = d / dist;
            dist -= seg_eps;
        } else if (is_infinite) {
            dir = light.wi;
        } else {
            const Vec3f d = light.light_pos - a;
            dist = length(d);
            if (dist <= 2.0f * seg_eps) return {};
            dir = d / dist;
            dist -= seg_eps;
        }
        tr *= shadow_visibility(accel, {a, dir, seg_eps, dist, ray.time, ray.wavelength_nm}, cur_med, volumes, sampler);
        if (tr.is_black() || !tr.is_finite()) return {};
        if (volumes && seg < k) {
            const auto& inst = scene.instances[chain[seg].inst_idx];
            const Vec3f next_d = (seg + 1 < k) ? normalize(chain[seg + 1].p - chain[seg].p)
                                               : (is_infinite ? light.wi : normalize(light.light_pos - chain[seg].p));
            if (dot(chain[seg].ng, next_d) < 0.0f)
                cur_med = inst.interior_medium_idx;
            else
                cur_med =
                    inst.exterior_medium_idx != LU_INVALID_INDEX ? inst.exterior_medium_idx : scene.global_medium_idx;
        }
    }

    // Deferred spectral activation (W04): collapse |lambda| once if caustic branch hits dispersive glass.
    Color3f spec_weight = Color3f::white();
    if (ray.wavelength_nm < 0.0f && hit_dispersive) spec_weight = wavelength_to_rgb(-ray.wavelength_nm);

    // 4a. M01 Zero-Bernoulli Paired-Seed MIS for finite emitters (physical sky sun disk & area lights).
    if (!light.is_delta) {
        float p_y = light.pdf;
        if (is_area) {
            const float cos_l0 = std::abs(dot(light.light_normal, light.wi));
            if (cos_l0 < 1e-6f) return {};
            p_y = light.pdf * cos_l0 / (light.distance * light.distance);
        }
        if (p_y <= 0.0f) return {};
        const float qg = e.pdf * g_unscaled;
        const float denom = p_y * p_y + qg * qg;
        if (!(denom > 0.0f)) return {};
        const float eff = (p_y * g_unscaled) / denom; // = (g_unscaled / p_y) * power_heuristic(p_y / g_unscaled, e.pdf)
        const Color3f out = e.value * light.radiance * (eta_factor * eff) * f_spec * tr * spec_weight;
        return out.is_finite() ? out : Color3f{};
    }

    // 4b. Curved-caster Dirac-delta lights (point / directional): Bernoulli inverse-probability estimator.
    Color3f le_div_pdf{};
    if (l.type == LIGHT_POINT)
        le_div_pdf = (light.radiance * (light.distance * light.distance)) / light.pdf;
    else
        le_div_pdf = light.radiance / light.pdf;
    const float ref_g = is_infinite ? 1.0f : (1.0f / std::max(light.distance * light.distance, 1e-6f));
    const float g_clamped = std::min(g_rad, 1e4f * ref_g);
    const Color3f contrib = e.value * le_div_pdf * g_clamped * f_spec * tr * spec_weight;
    if (contrib.is_black() || !contrib.is_finite()) return {};

    const float match_tol = std::max(2e-3f * bound_r, 2e-4f);
    const Vec3f star_p0 = chain[0].p;
    const Vec3f star_pk = chain[k - 1].p;
    float inv_prob = 1.0f;
    float weight = 1.0f;
    for (uint32_t trial = 0; trial < 128u; ++trial) {
        Vertex tmp_chain[kMaxChain]{};
        uint32_t tmp_k = 0;
        float tmp_det = 0.0f;
        const Vec3f td = sample_caster_seed_dir(x0, bound_c, bound_r, caster_hit_pos, light.wi, sampler.next_2d());
        if (solve_seed_chain(accel, x0, td, ray.time, ray.wavelength_nm, light, is_infinite, is_area, caster_idx,
                             sampler, tmp_chain, tmp_k, tmp_det) &&
            tmp_k == k && length(tmp_chain[0].p - star_p0) < match_tol &&
            length(tmp_chain[k - 1].p - star_pk) < match_tol)
            break;
        inv_prob += weight;
        if (trial >= 4u) {
            if (sampler.next_1d() >= 0.78f) break;
            weight /= 0.78f;
        }
    }
    return contrib * inv_prob;
}

} // namespace mnee
} // namespace lucent
