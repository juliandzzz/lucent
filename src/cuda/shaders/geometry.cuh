#pragma once

#include "textures.cuh"

namespace lucent::cuda_rt {

__device__ inline float sphere_t(float3 o, float3 d, float radius, float near_t) {
    float a = dot(d, d), center = -dot(o, d) / a;
    float3 perp = o + center * d;
    float det = (radius * radius - dot(perp, perp)) / a;
    if (det < 0) return far_t;
    float t = center - sqrt(det);
    return t >= near_t ? t : center + sqrt(det);
}

__device__ inline float mandelbulb(float3 p, float power, int steps) {
    float3 z = p;
    float dr = 1, r = 0;
    for (int i = 0; i < steps; ++i) {
        r = length(z);
        if (r > 2) return 0.5f * log(r) * r / dr;
        if (r < 1e-8f) return -0.1f;
        float a = acos(clamp(z.z / r, -1.0f, 1.0f)) * power, b = atan2(z.y, z.x) * power;
        float m = pow(r, power - 1);
        dr = m * power * dr + 1;
        z = m * r * f3(sin(a) * cos(b), sin(a) * sin(b), cos(a)) + p;
    }
    return -1e-5f;
}
template <uint N> __device__ inline float eval_distance_field(const Scene& s, GpuSdfObject obj, float3 p) {
    float values[N];
    for (uint i = 0; i <= obj.root_node; ++i) {
        GpuSdfNode n = s.sdf_nodes[obj.node_offset + i];
        float3 q = p - xyz(n.center_r);
        float r = n.center_r.w;
        switch (n.op) {
        case SDF_SPHERE:
            values[i] = length(q) - r;
            break;
        case SDF_BOX: {
            float3 a = abs(q) - xyz(n.params);
            values[i] = length(max(a, 0.0f)) + min(peak(a), 0.0f);
            break;
        }
        case SDF_TORUS:
            values[i] = length(f2(length(xz(q)) - n.params.x, q.y)) - n.params.y;
            break;
        case SDF_PLANE:
            values[i] = dot(q, xyz(n.params)) + n.params.w;
            break;
        case SDF_MANDELBULB:
            r = r > 0 ? r : 1;
            values[i] =
                mandelbulb(q / r, n.smooth_k > 1 ? n.smooth_k : 8, n.params.w > 0 ? int(min(n.params.w, 256.0f)) : 10) *
                r;
            break;
        default: {
            float a = values[n.left_idx], b = values[n.right_idx];
            if (n.op == SDF_SUBTRACT)
                values[i] = max(a, -b);
            else if (n.op == SDF_INTERSECT)
                values[i] = max(a, b);
            else if (n.op == SDF_SMOOTH_UNION && n.smooth_k > 0) {
                float h = saturate(0.5f + 0.5f * (b - a) / n.smooth_k);
                values[i] = mix(b, a, h) - n.smooth_k * h * (1 - h);
            } else
                values[i] = min(a, b);
        }
        }
    }
    return values[obj.root_node];
}
__device__ inline float distance_field(const Scene& s, GpuSdfObject obj, float3 p) {
    return obj.root_node < 16 ? eval_distance_field<16>(s, obj, p) : eval_distance_field<256>(s, obj, p);
}

__device__ inline float3 bezier(GpuHairCurve c, float u) {
    float v = 1 - u;
    return v * v * v * xyz(c.p0_r0) + 3 * v * v * u * xyz(c.p1_v0) + 3 * v * u * u * xyz(c.p2_v1) +
           u * u * u * xyz(c.p3_r1);
}
__device__ inline float3 tangent(GpuHairCurve c, float u) {
    float3 a = xyz(c.p1_v0) - xyz(c.p0_r0), b = xyz(c.p2_v1) - xyz(c.p1_v0), d = xyz(c.p3_r1) - xyz(c.p2_v1);
    return unit(mix(mix(a, b, u), mix(b, d, u), u), unit(xyz(c.p3_r1) - xyz(c.p0_r0)));
}

// Intersect a tapered swept segment, including rounded ends at joins.
__device__ inline float strand(float3 o, float3 d, float3 a, float3 b, float r0, float r1, float lo, float& u) {
    // Shift the quadratic close to the strand to preserve subpixel radii.
    float mid = dot(0.5f * (a + b) - o, d) / dot(d, d);
    o += mid * d;
    lo -= mid;
    float3 v = b - a, w = o - a;
    float inv = 1 / max(1e-20f, dot(v, v));
    float x = dot(w, v) * inv, y = dot(d, v) * inv;
    float3 p = w - x * v, q = d - y * v;
    float r = mix(r0, r1, x), dr = (r1 - r0) * y;
    float A = dot(q, q) - dr * dr, B = dot(p, q) - r * dr, C = dot(p, p) - r * r;
    // Match the leading hemispheres of the CPU swept-segment joins, not internal spheres.
    float t = sphere_t(w, d, r0, -far_t), end = sphere_t(o - b, d, r1, -far_t);
    if (t < lo || x + y * t > 0) t = far_t;
    u = 0;
    if (end >= lo && end < t && x + y * end >= 1) {
        t = end;
        u = 1;
    }
    float det = B * B - A * C;
    if (det >= 0 && abs(A) > 1e-15f) {
        for (int sign = -1; sign <= 1; sign += 2) {
            float test = (-B + sign * sqrt(det)) / A, f = x + y * test;
            if (test >= lo && test < t && f >= 0 && f <= 1) {
                t = test;
                u = f;
            }
        }
    }
    return t + mid;
}

__device__ inline float3x3 surface_frame(float3 n, float3 du, float3 dv) {
    float3 x = du - dot(n, du) * n;
    if (dot(x, x) < 1e-16f) return frame(n);
    x = normalize(x);
    float3 y = cross(n, x);
    return float3x3(x, dot(y, dv) < 0 ? -y : y, n);
}
struct Hit {
    float t;
    uint id, prim;
    float3 p, ng, tangent;
    float3x3 basis;
    float2 uv;
    float hair_v;
};

// CUDA float2 has 8-byte alignment; wavefront buffers use Metal’s packed 20-byte hit stride.
struct PackedFloat2 {
    float x, y;
    LU_HD PackedFloat2() = default;
    LU_HD PackedFloat2(float2 v) : x(v.x), y(v.y) {}
    LU_HD operator float2() const { return f2(x, y); }
};
struct WfHit {
    uint id, prim;
    float t;
    PackedFloat2 uv;
};
static_assert(sizeof(WfHit) == 20);

// Rays stay unnormalized in object space so all candidates compare in world t.
__device__ inline float intersect_sphere(float3 o, float3 d, float lo, float hi) {
    float t = sphere_t(o, d, 1, lo);
    return t >= lo && t < hi ? t : hi;
}

__device__ inline float intersect_rectangle(float3 o, float3 d, float lo, float hi) {
    if (abs(d.z) < 1e-12f) return hi;
    float t = -o.z / d.z;
    return t >= lo && t < hi && all(abs(xy(o) + t * xy(d)) <= 1) ? t : hi;
}

__device__ inline float intersect_triangle(const Scene& s, uint prim, float3 o, float3 d, float lo, float hi,
                                           float2& uv) {
    const auto& tri = s.triangles[prim];
    const float3 a = xyz(s.vertices[tri.i0].pos_u), e = xyz(s.vertices[tri.i1].pos_u) - a,
                 f = xyz(s.vertices[tri.i2].pos_u) - a;
    const float3 p = cross(d, f), q = cross(o - a, e);
    const float det = dot(p, e);
    if (abs(det) < 1e-12f) return hi;
    uv = f2(dot(p, o - a), dot(q, d)) / det;
    const float t = dot(q, f) / det;
    return all(uv >= 0) && uv.x + uv.y <= 1 && t >= lo && t < hi ? t : hi;
}

#ifdef __CUDACC__
__device__ __noinline__ float intersect_sdf(const Scene& s, uint shape, float3 o, float3 d, float lo, float hi) {
#else
__device__ inline float intersect_sdf(const Scene& s, uint shape, float3 o, float3 d, float lo, float hi) {
#endif
    const auto& obj = s.sdf_objects[shape];
    float2 bounds = interval(o, d, xyz(obj.bounds_min), xyz(obj.bounds_max));
    float t = max(lo, bounds.x), scale = 1 / length(d);
    for (uint i = 0; i < obj.max_steps && t <= bounds.y && t < hi; ++i) {
        float distance = abs(distance_field(s, obj, o + d * t));
        if (distance < 5e-5f) return t;
        t += distance * scale;
    }
    return hi;
}

// Each BLAS primitive is a whole curve (no Metal procedural sub-segment ID).
#ifdef __CUDACC__
__device__ __noinline__ float intersect_hair_curve(const GpuHairCurve& c, float3 o, float3 d, float lo, float hi,
                                                   float2& uv) {
#else
__device__ inline float intersect_hair_curve(const GpuHairCurve& c, float3 o, float3 d, float lo, float hi,
                                             float2& uv) {
#endif
    const float3 p0 = xyz(c.p0_r0), p1 = xyz(c.p1_v0), p2 = xyz(c.p2_v1), p3 = xyz(c.p3_r1);
    const float max_r = max(c.p0_r0.w, c.p3_r1.w);
    const float3 bmin = min(min(p0, p1), min(p2, p3)) - f3(max_r);
    const float3 bmax = max(max(p0, p1), max(p2, p3)) + f3(max_r);
    const float2 box = interval(o, d, bmin, bmax);
    if (box.x > box.y || box.y < lo || box.x >= hi) return hi;
    float3 a = p0;
    float ra = c.p0_r0.w, best = hi;
    float3 e = p0 - 2 * p1 + p2;
    float3 bend = p1 - 2 * p2 + p3;
    float error = max(length(e), length(bend));
    float radius = max(1e-7f, min(c.p0_r0.w, c.p3_r1.w));
    int steps = int(clamp(ceil(sqrt(error / (0.25f * radius))), 1.0f, 16.0f));
    for (int j = 1; j <= steps; ++j) {
        float u = float(j) / steps, f;
        float3 b = bezier(c, u);
        float rb = mix(c.p0_r0.w, c.p3_r1.w, u);
        float t = strand(o, d, a, b, ra, rb, lo, f);
        if (t < best) {
            best = t;
            uv = f2((j - 1 + f) / steps, 0);
        }
        a = b;
        ra = rb;
    }
    return best;
}

// A miss returns t_max. Test parallel slabs explicitly: 0*infinity at an AABB face is NaN.
__device__ inline float intersect_aabb(float3 o, float3 inv_d, float3 lo, float3 hi, float t_min, float t_max) {
    float exit = t_max;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const float p = component(o, i), inv = component(inv_d, i);
        const float l = component(lo, i), h = component(hi, i);
        if (!finite_f(inv)) {
            if (p < l || p > h) return t_max;
            continue;
        }
        float a = (l - p) * inv, b = (h - p) * inv;
        t_min = max(t_min, min(a, b));
        exit = min(exit, max(a, b));
    }
    return t_min <= exit ? t_min : t_max;
}

__device__ inline float node_entry(const GpuBvhNode& node, float3 o, float3 inv, float lo, float hi) {
    return intersect_aabb(o, inv, f3(node.min_x, node.min_y, node.min_z), f3(node.max_x, node.max_y, node.max_z), lo,
                          hi);
}

// The CPU builder stops splitting at depth 63. Keep at most one deferred sibling per level.
template <class Visit>
__device__ inline bool traverse_bvh(const GpuBvhNode* nodes, const uint32_t* indices, uint root, float3 o, float3 d,
                                    float lo, const float& hi, Visit visit) {
    const float3 inv = 1.0f / d;
    uint stack[64];
    int size = 0;
    stack[size++] = root;
    while (size) {
        uint idx = stack[--size];
        if (node_entry(nodes[idx], o, inv, lo, hi) >= hi) continue;
        while (!nodes[idx].is_leaf()) {
            const uint left = nodes[idx].left_or_first, right = left + 1;
            const float a = node_entry(nodes[left], o, inv, lo, hi), b = node_entry(nodes[right], o, inv, lo, hi);
            if (min(a, b) >= hi) break;
            if (max(a, b) < hi) stack[size++] = a < b ? right : left;
            idx = a < b ? left : right;
        }
        const auto& node = nodes[idx];
        for (uint i = 0; i < node.prim_count(); ++i)
            if (visit(indices[node.left_or_first + i])) return true;
    }
    return false;
}

__device__ inline WfHit intersect_scene(const Scene& s, Ray r, float lo, float hi, bool any_hit = false) {
    WfHit hit = {LU_INVALID_INDEX, 0, hi, f2(0)};
    if (!s.tlas_node_count || !(lo < hi) || !finite_rgb(r.o) || !finite_rgb(r.d)) return hit;
    traverse_bvh(s.tlas_nodes, s.tlas_indices, 0, r.o, r.d, lo, hit.t, [&](uint id) {
        const auto& inst = s.instances[id];
        if (any_hit && (inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY)) return false;
        const Transform m = transform_at(s, inst, r.time);
        const float3 o = m.inverse * (r.o - m.offset), d = m.inverse * r.d;
        const uint shape = inst.shape_idx;
        float t;
        switch (inst.shape_type) {
        case SHAPE_TRIANGLE_MESH: {
            const uint root = s.mesh_blas_root[shape];
            if (root == LU_INVALID_INDEX) return false;
            const uint base = s.offsets[id].x;
            return traverse_bvh(s.blas_nodes, s.blas_indices, root, o, d, lo, hit.t, [&](uint prim) {
                float2 uv{};
                float candidate = intersect_triangle(s, base + prim, o, d, lo, hit.t, uv);
                if (candidate >= hit.t) return false;
                hit = {id, prim, candidate, uv};
                return any_hit;
            });
        }
        case SHAPE_HAIR_CURVES: {
            const uint root = s.hair_blas_root[shape];
            if (root == LU_INVALID_INDEX) return false;
            const uint base = s.offsets[id].x;
            return traverse_bvh(s.blas_nodes, s.blas_indices, root, o, d, lo, hit.t, [&](uint prim) {
                float2 uv{};
                float candidate = intersect_hair_curve(s.hair_curves[base + prim], o, d, lo, hit.t, uv);
                if (candidate >= hit.t) return false;
                hit = {id, prim, candidate, uv};
                return any_hit;
            });
        }
        case SHAPE_SPHERE:
            t = intersect_sphere(o, d, lo, hit.t);
            break;
        case SHAPE_RECTANGLE:
            t = intersect_rectangle(o, d, lo, hit.t);
            break;
        case SHAPE_SDF:
            t = intersect_sdf(s, shape, o, d, lo, hit.t);
            break;
        default:
            return false;
        }
        if (t >= hit.t) return false;
        hit = {id, 0, t, f2(0)};
        return any_hit;
    });
    return hit;
}

__device__ inline bool occluded_opaque(const Scene& s, Ray r, float hi, float lo = eps) {
    return intersect_scene(s, r, lo, hi, true).id != LU_INVALID_INDEX;
}

// Wavefront hits carry local primitive IDs; shading and mesh light PDFs use global IDs.
__device__ inline uint hit_primitive(const Scene& s, WfHit h) {
    uint type = s.instances[h.id].shape_type;
    return type == SHAPE_TRIANGLE_MESH || type == SHAPE_HAIR_CURVES ? s.offsets[h.id].x + h.prim : 0;
}

__device__ inline float2 triangle_uv(GpuVertex a, GpuVertex b, GpuVertex c, float2 uv) {
    float w = 1 - uv.x - uv.y;
    return f2(a.pos_u.w * w + b.pos_u.w * uv.x + c.pos_u.w * uv.y,
              a.normal_v.w * w + b.normal_v.w * uv.x + c.normal_v.w * uv.y);
}

__device__ inline float3 sdf_normal(const Scene& s, uint shape, float3 p) {
    GpuSdfObject obj = s.sdf_objects[shape];
    // 1e-3f step avoids float32 fast-math cancellation in SDF finite differences.
    const float h_sdf = 1e-3f;
    const float3 offsets[4] = {f3(1, -1, -1), f3(-1, -1, 1), f3(-1, 1, -1), f3(1, 1, 1)};
    float3 gradient = f3(0);
    for (uint k = 0; k < 4; ++k)
        gradient += offsets[k] * distance_field(s, obj, p + offsets[k] * h_sdf);
    return unit(gradient);
}

__device__ inline float strand_v(float3 ng, float3 d, float3 du) {
    return clamp(dot(ng, unit(cross(d, du), f3(0))), -1.0f, 1.0f);
}

// Alpha needs the same object-space parameterization as shading, but no frame or normal map.
__device__ inline float2 unpack_alpha_uv(const Scene& s, Ray r, WfHit h) {
    const float3 point = r.o + r.d * h.t;
    GpuInstance inst = s.instances[h.id];
    if (inst.shape_type == SHAPE_TRIANGLE_MESH) {
        GpuTriangle tri = s.triangles[hit_primitive(s, h)];
        return triangle_uv(s.vertices[tri.i0], s.vertices[tri.i1], s.vertices[tri.i2], h.uv);
    }
    Transform m = transform_at(s, inst, r.time);
    float3 p = m.inverse * (point - m.offset);
    if (inst.shape_type == SHAPE_RECTANGLE) return xy(p) * 0.5f + 0.5f;
    if (inst.shape_type == SHAPE_SDF) return latlong(sdf_normal(s, inst.shape_idx, p));
    if (inst.shape_type == SHAPE_HAIR_CURVES) {
        GpuHairCurve c = s.hair_curves[hit_primitive(s, h)];
        float u = h.uv.x;
        float v = strand_v(unit(p - bezier(c, u)), m.inverse * r.d, tangent(c, u));
        return f2(u, 0.5f * (v + 1));
    }
    return latlong(unit(p));
}

__device__ inline Hit unpack_hit(const Scene& s, Ray r, WfHit h, bool geometry_only = false) {
    Hit hit = {};
    hit.t = h.t;
    hit.id = h.id;
    if (hit.id == LU_INVALID_INDEX) return hit;
    hit.p = r.o + r.d * hit.t;
    GpuInstance inst = s.instances[hit.id];
    Transform m = transform_at(s, inst, r.time);
    float3 p = m.inverse * (hit.p - m.offset), ng, n, dpdu = f3(0), dpdv = f3(0);
    uint prim = hit_primitive(s, h);
    hit.prim = prim;
    if (inst.shape_type == SHAPE_TRIANGLE_MESH) {
        GpuTriangle tri = s.triangles[prim];
        GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
        ng = unit(cross(xyz(b.pos_u) - xyz(a.pos_u), xyz(c.pos_u) - xyz(a.pos_u)));
        if (!geometry_only) {
            float2 uv = h.uv;
            float w = 1 - uv.x - uv.y;
            n = unit(xyz(a.normal_v) * w + xyz(b.normal_v) * uv.x + xyz(c.normal_v) * uv.y, ng);
            hit.uv = triangle_uv(a, b, c, uv);
            if (has_tangent_work(s)) {
                float2 st = f2(a.pos_u.w, a.normal_v.w);
                float2 t1 = f2(b.pos_u.w, b.normal_v.w) - st, t2 = f2(c.pos_u.w, c.normal_v.w) - st;
                float det = t1.x * t2.y - t1.y * t2.x;
                if (abs(det) > 1e-12f) {
                    float3 e1 = xyz(b.pos_u) - xyz(a.pos_u), e2 = xyz(c.pos_u) - xyz(a.pos_u);
                    dpdu = (t2.y * e1 - t1.y * e2) / det;
                    dpdv = (t1.x * e2 - t2.x * e1) / det;
                }
            }
        }
    } else if (inst.shape_type == SHAPE_RECTANGLE) {
        n = ng = f3(0, 0, 1);
        if (!geometry_only) hit.uv = xy(p) * 0.5f + 0.5f;
        dpdu.x = 1;
        dpdv.y = 1;
    } else if (inst.shape_type == SHAPE_SDF) {
        n = ng = sdf_normal(s, inst.shape_idx, p);
        if (!geometry_only) hit.uv = latlong(n);
    } else if (inst.shape_type == SHAPE_HAIR_CURVES) {
        GpuHairCurve c = s.hair_curves[prim];
        float u = h.uv.x;
        n = ng = unit(p - bezier(c, u));
        if (!geometry_only) {
            dpdu = tangent(c, u);
            hit.tangent = unit(m.linear * dpdu);
            hit.hair_v = strand_v(ng, m.inverse * r.d, dpdu);
            hit.uv = f2(u, 0.5f * (hit.hair_v + 1));
        }
    } else {
        n = ng = unit(p);
        if (!geometry_only) {
            hit.uv = latlong(n);
            dpdu = f3(-n.z, 0, n.x);
            dpdv = cross(n, dpdu);
        }
    }
    hit.ng = unit(transpose(m.inverse) * ng);
    if (geometry_only) return hit;
    n = unit(transpose(m.inverse) * n);
    if (dot(n, hit.ng) < 0) n = -n;
    // Preserve the analytic local axes for correlated CPU/GPU sampling on quadrics.
    if (!has_tangent_work(s) && (inst.shape_type == SHAPE_TRIANGLE_MESH || inst.shape_type == SHAPE_RECTANGLE)) {
        hit.basis = frame(n);
        return hit;
    }
    float3 du = m.linear * dpdu, dv = m.linear * dpdv;
    hit.basis = surface_frame(n, du, dv);
    if (has_tangent_work(s) && inst.normal_tex_idx != LU_INVALID_INDEX && inst.normal_strength > 0) {
        float3 local = texture_value(s, inst.normal_tex_idx, hit.uv, hit.p) * 2 - 1;
        local.x *= inst.normal_strength;
        local.y *= inst.normal_strength;
        hit.basis = surface_frame(unit(hit.basis * local, n), du, dv);
    }
    return hit;
}

__device__ inline WfHit closest_raw(const Scene& s, Ray r, float hi, Random& rng, float lo = eps) {
    if (!has_alpha_mask(s)) return intersect_scene(s, r, lo, hi);
    for (;;) {
        WfHit h = intersect_scene(s, r, lo, hi);
        if (h.id == LU_INVALID_INDEX) return h;
        GpuInstance inst = s.instances[h.id];
        uint mask = inst.alpha_tex_idx;
        if (mask == LU_INVALID_INDEX && inst.material_idx != LU_INVALID_INDEX)
            mask = s.materials[inst.material_idx].alpha_tex_idx;
        if (mask == LU_INVALID_INDEX) return h;
        float3 point = r.o + r.d * h.t;
        float2 uv = unpack_alpha_uv(s, r, h);
        if (random1(rng) < luma(texture_value(s, mask, uv, point))) return h;
        lo = h.t + max(eps, abs(h.t) * 1.2e-7f);
        if (lo >= hi) {
            h.id = LU_INVALID_INDEX;
            h.t = hi;
            return h;
        }
    }
}

__device__ inline Hit closest(const Scene& s, Ray r, float hi, Random& rng) {
    return unpack_hit(s, r, closest_raw(s, r, hi, rng), is_volume_only(s));
}

__device__ inline Hit intersect_geom_only(const Scene& s, Ray r, float hi, Random& rng, float lo = eps) {
    return unpack_hit(s, r, closest_raw(s, r, hi, rng, lo), true);
}

} // namespace lucent::cuda_rt
