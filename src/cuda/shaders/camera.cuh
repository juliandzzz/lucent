#pragma once

#include "common.cuh"

namespace lucent::cuda_rt {

// Multi-element realistic lens tracing, ghost reflections, and primary camera rays.

// Vertex-relative sag (mm) and analytic gradient of z - vertex + sag(x² + y²).
__device__ inline bool lens_sag(GpuLensElement e, float2 xy, float& sag, float3& gradient) {
    float u = dot(xy, xy), c = e.curvature_radius != 0 ? 1 / e.curvature_radius : 0;
    float q = 1 - (1 + e.conic_k) * c * c * u;
    if (!(q > 0)) return false;
    float rad = sqrt(q), slope = c / rad;
    sag = c * u / (1 + rad);
    if (e.flags & 2u) {
        float4 a = lu_f4(e.asph_4_10), b = lu_f4(e.asph_12_16);
        sag += u * u * (a.x + u * (a.y + u * (a.z + u * (a.w + u * (b.x + u * (b.y + u * b.z))))));
        slope += u * (4 * a.x +
                      u * (6 * a.y + u * (8 * a.z + u * (10 * a.w + u * (12 * b.x + u * (14 * b.y + u * 16 * b.z))))));
    }
    gradient = f3(xy * slope, 1);
    return true;
}
__device__ inline bool lens_hit(GpuLensElement e, float z, float3& p, float3 d, float3& n, uint blades) {
    float3 offset = p - f3(0, 0, z);
    float r = e.curvature_radius, t = -offset.z / d.z;
    if (r != 0) {
        // Rationalized vertex-side root also seeds the asphere Newton solve.
        float b = dot(offset, d) + r * d.z, c = dot(offset, offset) + 2 * r * offset.z;
        float det = b * b - c;
        if (det >= 0) {
            float rad = copysign(sqrt(det), r * d.z);
            t = b * rad > 0 ? -c / (b + rad) : rad - b;
        } else if (!(e.flags & 2u))
            return false;
    }
    if (e.flags & 2u) {
        for (int step = 0; step < 8; ++step) {
            float3 q = offset + t * d;
            float sag;
            if (!lens_sag(e, xy(q), sag, n)) return false;
            float error = q.z + sag;
            if (abs(error) < 1e-5f) break;
            float derivative = dot(n, d);
            if (step == 7 || abs(derivative) < 1e-7f) return false;
            t -= error / derivative;
        }
    } else
        n = r == 0 ? f3(0, 0, 1) : (offset + t * d + f3(0, 0, r)) / r;
    if (t < -eps || !(n.z > 0)) return false;
    p += t * d;
    n = normalize(n);
    float radius = e.aperture_radius;
    if ((e.flags & 1u) && blades >= 5) {
        float sector = tau / blades, phi = atan2(p.y, p.x);
        float angle = phi - sector * round(phi / sector);
        radius /= 0.9f * cos(angle) + 0.1f;
    }
    return dot(xy(p), xy(p)) <= sq(radius);
}
__device__ inline float lens_index(GpuLensElement e, float lambda_nm) {
    return cauchy_ior(e.ior > 0 ? e.ior : 1, e.abbe_vd, lambda_nm);
}
struct Ghost {
    int front, rear;
    float weight;
};
__device__ inline Ghost sample_ghost(const GpuLensElement* stack, int count, float intensity, float u) {
    constexpr float probability = 0.04f;
    if (intensity <= 0) return {-1, -1, 1};
    uint surfaces = 0;
    for (int i = 0; i < count; ++i)
        if (!(stack[i].flags & 1u)) ++surfaces;
    if (surfaces < 2) return {-1, -1, 1};
    if (u >= probability) return {-1, -1, 1 / (1 - probability)};
    // Uniform pair of coated surfaces, excluding stops.
    uint pairs = surfaces * (surfaces - 1) / 2;
    uint pick = min(pairs - 1, uint(u / probability * pairs));
    int front = -1;
    for (int i = 0; i < count; ++i) {
        if (stack[i].flags & 1u) continue;
        if (front < 0) {
            if (pick < --surfaces)
                front = i;
            else
                pick -= surfaces;
        } else if (pick-- == 0) {
            float ar = stack[front].ar_reflectance * stack[i].ar_reflectance;
            return {front, i, ar * intensity * pairs / probability};
        }
    }
    return {-1, -1, 1};
}
__device__ inline bool trace_lens(const Scene& s, const GpuLensElement* stack, GpuCamera cam, float2 lens,
                                  float lambda_nm, float u_ghost, float3& o, float3& d, float& weight,
                                  float& rr_scale) {
    int count = int(cam.lens_element_count);
    // Aim through cover glass at the apparent pupil, not the nearby sensor cover.
    float pupil_z = 0, radius = 0;
    int pupil = count - 1;
    for (; pupil >= 0; --pupil) {
        GpuLensElement e = stack[pupil];
        if (e.flags & 4u) {
            pupil_z += e.thickness / lens_index(e, lambda_nm);
            continue;
        }
        pupil_z += e.thickness;
        radius = e.aperture_radius;
        float sag;
        float3 gradient;
        if (pupil + 1 < count && lens_sag(e, f2(radius, 0), sag, gradient)) pupil_z -= sag;
        break;
    }
    if (pupil < 0) {
        pupil_z = stack[count - 1].thickness;
        radius = stack[count - 1].aperture_radius;
    }
    if (!(pupil_z > 0 && radius > 0)) return false;
    Ghost ghost = sample_ghost(stack, count, cam.ghost_intensity, u_ghost);
    float pupil_weight;
    if (has_exit_pupil(s) && ghost.front < 0) {
        float aspect = float(cam.width) / float(cam.height);
        float max_r = 0.5f * cam.sensor_width * sqrt(1.0f + 1.0f / sq(aspect));
        float r_film = length(xy(o));
        float fbin = clamp(r_film / max(1e-5f, max_r) * 31.0f, 0.0f, 31.0f);
        uint b0 = uint(fbin), b1 = min(31u, b0 + 1u);
        float4 ep = mix(lu_f4(s.exit_pupils[b0]), lu_f4(s.exit_pupils[b1]), fbin - float(b0));
        float2 p_rot = f2(ep.x, 0) + disk(lens) * yz(ep);
        float2 dir = r_film > 1e-6f ? xy(o) / r_film : f2(1, 0);
        float2 p_pupil = f2(dir.x * p_rot.x - dir.y * p_rot.y, dir.y * p_rot.x + dir.x * p_rot.y);
        d = unit(f3(p_pupil, pupil_z) - o);
        pupil_weight = pi * (ep.y * ep.z / sq(pupil_z)) * sq(sq(d.z));
    } else {
        d = unit(f3(disk(lens) * radius, pupil_z) - o);
        pupil_weight = pi * sq(radius / pupil_z) * sq(sq(d.z));
    }
    weight = pupil_weight * ghost.weight;
    rr_scale = pupil_weight > 1e-6f ? 1.0f / pupil_weight : 1.0f;
    int i = count - 1;
    float z = stack[i].thickness;
    bool from_film = true;
    while (i >= 0 && i < count) {
        GpuLensElement e = stack[i];
        if (from_film ? d.z <= 0 : d.z >= 0) return false;
        float3 n;
        if (!lens_hit(e, z, o, d, n, cam.aperture_blades)) return false;
        if (!(e.flags & 1u)) {
            float3 facing = from_film ? -n : n;
            float c = -dot(facing, d);
            if (!(c > 0)) return false;
            if ((from_film && i == ghost.front) || (!from_film && i == ghost.rear)) {
                d = normalize(d + (2 * c) * facing);
                if (!from_film) ghost.front = -1;
                from_film = !from_film;
            } else {
                float after = lens_index(e, lambda_nm);
                float before = i > 0 ? lens_index(stack[i - 1], lambda_nm) : 1;
                float eta = from_film ? after / before : before / after;
                float t2 = 1 - sq(eta) * (1 - c * c);
                if (t2 <= 0) return false;
                d = normalize(eta * d + (eta * c - sqrt(t2)) * facing);
            }
        }
        if (from_film) {
            if (--i >= 0) z += stack[i].thickness;
        } else {
            ++i;
            z -= e.thickness;
        }
    }
    return from_film && d.z > 0;
}
__device__ inline bool camera_ray(const Scene& s, float2 pixel, float2 lens, float time, float lambda_nm, float u_ghost,
                                  Ray& r, float& weight, float& rr_scale) {
    GpuCamera cam = s.camera[0];
    float aspect = float(cam.width) / cam.height;
    float2 ndc = (pixel / f2(cam.width, cam.height) * 2 - 1) * f2(aspect, -1);
    float3 o = f3(0), d = unit(f3(ndc * tan(0.5f * cam.fov_y_rad), 1));
    weight = 1;
    rr_scale = 1;
    if (cam.type == CAM_THINLENS && cam.aperture_radius > 0 && cam.focus_distance > 0) {
        float2 aperture = disk(lens);
        if (cam.bokeh_width && cam.bokeh_height)
            aperture =
                sample2d(s.bokeh_marginal_cdf, s.bokeh_cond_cdf, cam.bokeh_width, cam.bokeh_height, lens) * 2 - 1;
        o = f3(aperture * cam.aperture_radius, 0);
        d = unit(d * (cam.focus_distance / d.z) - o);
    } else if (has_realistic_lens(s)) {
        const GpuLensElement* stack = s.lens_elements + cam.lens_element_offset;
        o = f3(-0.5f * cam.sensor_width * ndc / aspect, 0);
        if (!trace_lens(s, stack, cam, lens, cam.spectral_lens ? lambda_nm : 0, u_ghost, o, d, weight, rr_scale))
            return false;
        o *= 0.001f;
    }
    float3x3 basis = linear_part(cam.camera_to_world);
    r = {basis * o + translation(cam.camera_to_world), unit(basis * d), mix(cam.shutter_open, cam.shutter_close, time)};
    return true;
}

} // namespace lucent::cuda_rt
