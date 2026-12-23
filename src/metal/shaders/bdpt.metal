// ============================================================================
// Apple Metal Bidirectional Path Tracing (BDPT) & Light Tracing
// Full (s, t) Veach MIS including (s=1, t=1) direct light-to-camera bokeh,
// realistic 17-element lens reverse tracing + elliptical exit pupil parity,
// Cauchy spectral dispersion, and Metal 3.0 atomic float film splatting.
// ============================================================================

constant uint kBdptMaxVerts = LU_MMLT_DEPTHS + 1u;
constant uint kBdptMaxBoundaries = 16u;
constant uint kVtxCamera = 0u;
constant uint kVtxLight = 1u;
constant uint kVtxSurface = 2u;
constant uint kVtxMedium = 3u;
constant uint kVtxFlagDelta = 4u;
constant uint kVtxFlagInf = 8u;
constant uint kVtxFlagSbNeg = 16u;
constant uint kVtxFlagSpecularLike = 32u;

using BdptVertex = GpuBdptLightVertex;

inline uint bdpt_vtype(thread const BdptVertex& v) { return v.flags & 3u; }
inline bool bdpt_is_delta(thread const BdptVertex& v) { return (v.flags & kVtxFlagDelta) != 0u; }
inline bool bdpt_is_inf(thread const BdptVertex& v) { return (v.flags & kVtxFlagInf) != 0u; }
inline bool bdpt_connectable(thread const BdptVertex& v) {
    return !bdpt_is_delta(v) && (bdpt_vtype(v) == kVtxSurface || (kHasMedia && bdpt_vtype(v) == kVtxMedium));
}

inline float3x3 bdpt_basis(thread const BdptVertex& v) {
    float3 sn = float3(v.sn), st = float3(v.st);
    float3 sb = cross(sn, st) * ((v.flags & kVtxFlagSbNeg) != 0u ? -1.0f : 1.0f);
    return float3x3(st, sb, sn);
}

inline Hit bdpt_hit(thread const BdptVertex& v) {
    Hit h = {};
    h.p = float3(v.pos);
    h.ng = float3(v.ng);
    h.basis = bdpt_basis(v);
    h.uv = float2(v.uv);
    h.id = v.inst_id;
    h.prim = v.prim;
    h.hair_v = v.hair_v;
    h.tangent = float3(v.st);
    return h;
}

inline float bdpt_area_pdf(float pdf, thread const BdptVertex& src, thread const BdptVertex& dst, float3 wi) {
    if (bdpt_is_inf(dst)) return pdf;
    float projected = kHasMedia && bdpt_vtype(dst) == kVtxMedium ? pdf : pdf * abs(dot(float3(dst.ng), wi));
    if (bdpt_is_inf(src)) return projected;
    float3 delta = float3(dst.pos) - float3(src.pos);
    float d2 = dot(delta, delta);
    return d2 > 0.0f ? projected / d2 : 0.0f;
}

inline float bdpt_disk_pdf(constant GpuRenderParams& p) {
    float r = max(1e-3f, p.world_center_radius.w);
    return M_1_PI_F / (r * r);
}

inline float bdpt_adjoint_cosine(float3 ng, float3 ns, float3 wo, float3 wi) {
    if (all(ns == ng)) return 1.0f;
    float den = dot(wo, ng) * dot(wi, ns);
    return den != 0.0f ? abs(dot(wo, ns) * dot(wi, ng) / den) : 0.0f;
}

inline bool bdpt_is_transmissive_eta(uint mtype) {
    return mtype == MAT_DIELECTRIC || mtype == MAT_ROUGH_DIELECTRIC || mtype == MAT_IRIDESCENT;
}

Evaluation bdpt_scatter_eval(constant Scene& s, thread const BdptVertex& v, float3 wo, float3 wi, bool radiance_mode,
                             float lambda_nm) {
    if (kHasMedia && bdpt_vtype(v) == kVtxMedium) {
        float density = medium_phase(cloud_phase(s.media[v.medium]), dot(-wo, wi));
        return {float3(density), density};
    }
    if (v.inst_id == LU_INVALID_INDEX) return {};
    uint mat = s.instances[v.inst_id].material_idx;
    if (mat == LU_INVALID_INDEX) return {};
    Hit h = bdpt_hit(v);
    float3x3 basis = h.basis;
    if (kHasHair && s.materials[mat].type == MAT_HAIR) basis = frame(unit(h.tangent, h.basis[0]));
    float3 wo_l = transpose(basis) * wo;
    float3 wi_l = transpose(basis) * wi;
    Surface b = surface(s, h, wo_l, lambda_nm);
    Evaluation e = evaluate(b, wi_l, h.hair_v);
    if (!radiance_mode) {
        if (wi_l.z * wo_l.z < 0.0f && bdpt_is_transmissive_eta(b.m->type)) e.value *= sq(b.eta);
        e.value *= bdpt_adjoint_cosine(h.ng, h.basis[2], wo, wi);
    }
    return e;
}

inline bool bdpt_medium_interface(GpuInstance inst) {
    return (inst.flags & 1u) || inst.interior_medium_idx != LU_INVALID_INDEX ||
           inst.exterior_medium_idx != LU_INVALID_INDEX;
}

// The first declared interface tells which medium contains the ray origin, even behind ordinary geometry.
uint bdpt_initial_medium(constant Scene& s, World world, Table functions, constant GpuRenderParams& p, Ray r) {
    for (uint i = 0u; i < kBdptMaxBoundaries; ++i) {
        WfHit h = intersect_scene(world, functions, r, eps, far_t);
        if (h.id == LU_INVALID_INDEX) break;
        GpuInstance inst = s.instances[h.id];
        if (bdpt_medium_interface(inst)) return on_side(p, inst, unpack_hit(s, r, h, true).ng, -r.d);
        float3 next = r.o + r.d * h.t;
        if (all(r.o == next)) break;
        r.o = next;
    }
    return p.global_medium_idx;
}

inline uint bdpt_outgoing_medium(constant Scene& s, constant GpuRenderParams& p, thread const BdptVertex& v,
                                 float3 wi) {
    if (bdpt_vtype(v) == kVtxSurface && dot(float3(v.wo), float3(v.ng)) * dot(wi, float3(v.ng)) < 0.0f) {
        GpuInstance inst = s.instances[v.inst_id];
        if (bdpt_medium_interface(inst)) return on_side(p, inst, float3(v.ng), wi);
    }
    return v.medium;
}

// The reverse walk collides only on the first piece; the forward walk only on the last.
inline float2 bdpt_flight_pdf(float3 tr, float3 sigma, bool src_volume, bool dst_volume) {
    float survival = mean(tr);
    float collision = mean(sigma * tr);
    return float2(dst_volume ? collision : survival, src_volume ? collision : survival);
}

float3 bdpt_transmittance(constant Scene& s, World world, Table functions, constant GpuRenderParams& p, Ray ray,
                          float distance, uint medium, bool src_volume, bool dst_volume, thread Random& rng,
                          thread float2& flight) {
    if (distance <= 2.0f * eps) return float3(0);
    float3 tr = 1.0f;
    for (uint piece = 0u; piece <= kBdptMaxBoundaries; ++piece) {
        // Shorten the visibility test, not the physical length used for absorption and MIS.
        WfHit raw = closest_raw(s, world, functions, ray, distance - eps, rng);
        bool last = raw.id == LU_INVALID_INDEX;
        if (!last && !(s.instances[raw.id].flags & 1u)) return float3(0);
        if (medium != LU_INVALID_INDEX && s.media[medium].type == MEDIUM_HOMOGENEOUS) {
            float3 sigma = s.media[medium].sigma_a.xyz + s.media[medium].sigma_s.xyz;
            float3 segment = exp(-sigma * (last ? distance : raw.t));
            tr *= segment;
            flight *= bdpt_flight_pdf(segment, sigma, piece == 0u && src_volume, last && dst_volume);
        } else if (medium != LU_INVALID_INDEX && s.media[medium].type > MEDIUM_HOMOGENEOUS) {
            // Leave MIS survival at one in both directions. Local extinction cancels across
            // splits; using the stochastic shadow estimate in the heuristic would bias it.
            float3 unused = 0;
            medium_segment(s, medium, ray, last ? distance : raw.t, true, rng, tr, unused);
        }
        if (last || peak(tr) <= 0.0f) return tr;
        Hit h = unpack_hit(s, ray, raw, true);
        if (all(h.p == ray.o)) return float3(0);
        medium = on_side(p, s.instances[h.id], h.ng, ray.d);
        ray.o = h.p;
        distance -= h.t;
    }
    return float3(0);
}

inline bool bdpt_occluded(constant Scene& s, World world, Table functions, Ray r, float hi, thread Random& rng) {
    if (hi <= eps) return true;
    if (!kHasAlphaMask) return occluded_opaque(world, functions, r, hi, eps);
    return closest_raw(s, world, functions, r, hi, rng, eps).id != LU_INVALID_INDEX;
}

// --- Camera projection, realistic lens reverse tracing, and PDFs ---
inline float2 bdpt_project(GpuCamera c, float2 pixel, float width) {
    return (width / float(c.width)) * float2(pixel.x - 0.5f * float(c.width), 0.5f * float(c.height) - pixel.y);
}

inline bool bdpt_raster(GpuCamera c, float2 point, float width, thread float2& pixel) {
    pixel = float2(0.5f * float(c.width) + point.x * float(c.width) / width,
                   0.5f * float(c.height) - point.y * float(c.width) / width);
    return pixel.x >= 0.0f && pixel.y >= 0.0f && pixel.x < float(c.width) && pixel.y < float(c.height);
}

inline float bdpt_view_width(GpuCamera c) { return 2.0f * tan(0.5f * c.fov_y_rad) * float(c.width) / float(c.height); }

inline float bdpt_view_pdf(GpuCamera c, float cosine) {
    float vw = bdpt_view_width(c);
    float area = vw * vw * float(c.height) / float(c.width);
    return 1.0f / (area * cosine * cosine * cosine);
}

inline bool bdpt_thin_lens(GpuCamera c) {
    return c.type == CAM_THINLENS && c.aperture_radius > 0 && c.focus_distance > 0;
}

inline bool bdpt_project_view(GpuCamera c, float3 p, float3 d, thread float2& pixel) {
    if (d.z <= 0.0f) return false;
    float focus = bdpt_thin_lens(c) ? c.focus_distance : 1.0f;
    float3 q = p + d * ((focus - p.z) / d.z);
    return bdpt_raster(c, q.xy / focus, bdpt_view_width(c), pixel);
}

inline float bdpt_bokeh_pdf(constant Scene& s, GpuCamera c, float2 uv) {
    uint w = c.bokeh_width, h = c.bokeh_height;
    uint ix = min(w - 1u, uint(saturate(uv.x) * float(w)));
    uint iy = min(h - 1u, uint(saturate(uv.y) * float(h)));
    float py = (s.bokeh_marginal_cdf[iy + 1] - s.bokeh_marginal_cdf[iy]) * float(h);
    uint row = iy * (w + 1u);
    float px = (s.bokeh_cond_cdf[row + ix + 1] - s.bokeh_cond_cdf[row + ix]) * float(w);
    return px * py;
}

inline float3 bdpt_sample_aperture(constant Scene& s, GpuCamera c, float2 u, thread float& pdf) {
    if (!bdpt_thin_lens(c)) {
        pdf = 1.0f;
        return float3(0);
    }
    if (c.bokeh_width && c.bokeh_height) {
        float2 uv = sample2d(s.bokeh_marginal_cdf, s.bokeh_cond_cdf, c.bokeh_width, c.bokeh_height, u);
        pdf = bdpt_bokeh_pdf(s, c, uv) / (4.0f * sq(c.aperture_radius));
        float2 p = uv * 2.0f - 1.0f;
        return float3(p * c.aperture_radius, 0.0f);
    }
    float2 p = disk(u);
    pdf = M_1_PI_F / sq(c.aperture_radius);
    return float3(p * c.aperture_radius, 0.0f);
}

bool bdpt_lens_hit(GpuLensElement e, float z, thread float3& p, float3 d, thread float3& n, uint blades, bool first) {
    float3 offset = p - float3(0, 0, z);
    float r = e.curvature_radius, t = -offset.z / d.z;
    if (r != 0.0f) {
        float b = dot(offset, d) + r * d.z, c = dot(offset, offset) + 2.0f * r * offset.z;
        float det = b * b - c;
        if (det >= 0.0f) {
            float rad = copysign(sqrt(det), r * d.z);
            t = b * rad > 0.0f ? -c / (b + rad) : rad - b;
        } else if (!(e.flags & 2u))
            return false;
    }
    if (e.flags & 2u) {
        for (int step = 0; step < 8; ++step) {
            float3 q = offset + t * d;
            float sag;
            if (!lens_sag(e, q.xy, sag, n)) return false;
            float error = q.z + sag;
            if (abs(error) < 1e-5f) break;
            float derivative = dot(n, d);
            if (step == 7 || abs(derivative) < 1e-7f) return false;
            t -= error / derivative;
        }
    } else
        n = r == 0.0f ? float3(0, 0, 1) : (offset + t * d + float3(0, 0, r)) / r;
    if ((!first && t < -eps) || !(n.z > 0.0f)) return false;
    p += t * d;
    n = normalize(n);
    float radius = e.aperture_radius;
    if ((e.flags & 1u) && blades >= 5u) {
        float sector = tau / float(blades), phi = atan2(p.y, p.x);
        float angle = phi - sector * round(phi / sector);
        radius /= 0.9f * cos(angle) + 0.1f;
    }
    return dot(p.xy, p.xy) <= sq(radius);
}

void bdpt_lens_params(device const GpuLensElement* stack, int count, float lambda_nm, thread float& front_z,
                      thread float& pupil_z, thread float& pupil_radius) {
    front_z = 0.0f;
    for (int i = 0; i < count; ++i)
        front_z += stack[i].thickness;
    pupil_z = 0.0f;
    pupil_radius = 0.0f;
    int pupil = count - 1;
    for (; pupil >= 0; --pupil) {
        GpuLensElement e = stack[pupil];
        if (e.flags & 4u) {
            pupil_z += e.thickness / lens_index(e, lambda_nm);
            continue;
        }
        pupil_z += e.thickness;
        pupil_radius = e.aperture_radius;
        float sag;
        float3 gradient;
        if (pupil + 1 < count && lens_sag(e, float2(pupil_radius, 0.0f), sag, gradient)) pupil_z -= sag;
        break;
    }
    if (pupil < 0) {
        pupil_z = stack[count - 1].thickness;
        pupil_radius = stack[count - 1].aperture_radius;
    }
}

bool bdpt_lens_trace(device const GpuLensElement* stack, int count, uint blades, float lambda_nm, float front_z,
                     thread float3& p, thread float3& d, bool from_film, thread float3& front_normal, Ghost ghost) {
    int i = from_film ? count - 1 : 0;
    float z = from_film ? stack[count - 1].thickness : front_z;
    bool first = !from_film;
    while (i >= 0 && i < count) {
        GpuLensElement e = stack[i];
        if (from_film ? d.z <= 0.0f : d.z >= 0.0f) return false;
        float3 n;
        if (!bdpt_lens_hit(e, z, p, d, n, blades, first)) return false;
        first = false;
        if (i == 0) front_normal = n;
        if (!(e.flags & 1u)) {
            float3 facing = from_film ? -n : n;
            float c = -dot(facing, d);
            if (!(c > 0.0f)) return false;
            if ((from_film && i == ghost.front) || (!from_film && i == ghost.rear)) {
                d = normalize(d + (2.0f * c) * facing);
                if (!from_film) ghost.front = -1;
                from_film = !from_film;
            } else {
                float after = lens_index(e, lambda_nm);
                float before = i > 0 ? lens_index(stack[i - 1], lambda_nm) : 1.0f;
                float eta = from_film ? after / before : before / after;
                float t2 = 1.0f - sq(eta) * (1.0f - c * c);
                if (t2 <= 0.0f) return false;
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
    return from_film ? d.z > 0.0f : d.z < 0.0f;
}

inline float4 bdpt_exit_pupil(constant Scene& s, GpuCamera cam, float2 sensor_xy) {
    float aspect = float(cam.width) / float(cam.height);
    float max_r = 0.5f * cam.sensor_width * sqrt(1.0f + 1.0f / sq(aspect));
    float r_film = length(sensor_xy);
    float fbin = clamp(r_film / max(1e-5f, max_r) * 31.0f, 0.0f, 31.0f);
    uint b0 = uint(fbin), b1 = min(31u, b0 + 1u);
    return mix(s.exit_pupils[b0], s.exit_pupils[b1], fbin - float(b0));
}

bool bdpt_lens_reverse(constant Scene& s, GpuCamera cam, float3 p_mm, float3 dir, float lambda_nm, thread float2& pixel,
                       thread float& pos, thread float& angle) {
    int count = int(cam.lens_element_count);
    if (count <= 0) return false;
    device const GpuLensElement* stack = s.lens_elements + cam.lens_element_offset;
    float front_z, pupil_z, radius;
    float lam = cam.spectral_lens ? lambda_nm : 0.0f;
    bdpt_lens_params(stack, count, lam, front_z, pupil_z, radius);
    if (!(pupil_z > 0.0f && radius > 0.0f)) return false;
    float3 p = p_mm, d = -dir, n = float3(0, 0, 1);
    if (!bdpt_lens_trace(stack, count, cam.aperture_blades, lam, front_z, p, d, false, n, {-1, -1, 1.0f})) return false;
    float3 pupil = p + d * ((pupil_z - p.z) / d.z);
    if (dot(pupil.xy, pupil.xy) > sq(radius)) return false;
    float3 sensor = p - d * (p.z / d.z);
    if (!bdpt_raster(cam, -sensor.xy, cam.sensor_width, pixel)) return false;
    float ep_area_pi = sq(radius);
    if (kHasExitPupil) {
        float4 ep = bdpt_exit_pupil(s, cam, sensor.xy);
        ep_area_pi = ep.y * ep.z;
    }
    float film_area = sq(cam.sensor_width) * float(cam.height) / float(cam.width);
    float front_area = pi * sq(stack[0].aperture_radius);
    float exposure = pi * (ep_area_pi / sq(pupil_z)) * sq(sq(-d.z));
    pos = 1e6f * n.z / front_area;
    angle = front_area * dot(n, dir) / (n.z * film_area * exposure);
    return pos > 0.0f && angle > 0.0f;
}

struct BdptCameraRay {
    Ray ray;
    float weight;
    float pdf_pos;
    float pdf_dir;
    bool valid;
};

BdptCameraRay bdpt_generate_camera_ray(constant Scene& s, float2 pixel, float2 lens, float u_time, float lambda_nm,
                                       float u_ghost) {
    GpuCamera cam = s.camera[0];
    BdptCameraRay out = {};
    float3 p = float3(0), d = float3(0, 0, 1);
    out.weight = 1.0f;
    if (kHasRealisticLens && cam.type == CAM_REALISTIC_LENS) {
        int count = int(cam.lens_element_count);
        if (count <= 0) return out;
        device const GpuLensElement* stack = s.lens_elements + cam.lens_element_offset;
        float front_z, pupil_z, radius;
        float lam = cam.spectral_lens ? lambda_nm : 0.0f;
        bdpt_lens_params(stack, count, lam, front_z, pupil_z, radius);
        if (!(pupil_z > 0.0f && radius > 0.0f)) return out;
        float2 sensor = -bdpt_project(cam, pixel, cam.sensor_width);
        p = float3(sensor, 0.0f);
        Ghost ghost = sample_ghost(stack, count, cam.ghost_intensity, u_ghost);
        float ep_area_pi = sq(radius);
        if (kHasExitPupil && ghost.front < 0) {
            float4 ep = bdpt_exit_pupil(s, cam, sensor);
            float r_film = length(sensor);
            float2 p_rot = float2(ep.x, 0.0f) + disk(lens) * ep.yz;
            float2 dir2 = r_film > 1e-6f ? sensor / r_film : float2(1.0f, 0.0f);
            float2 p_pupil = float2(dir2.x * p_rot.x - dir2.y * p_rot.y, dir2.y * p_rot.x + dir2.x * p_rot.y);
            d = unit(float3(p_pupil, pupil_z) - p);
            ep_area_pi = ep.y * ep.z;
        } else {
            d = unit(float3(disk(lens) * radius, pupil_z) - p);
        }
        float cos_film = d.z;
        float3 fn = float3(0, 0, 1);
        if (!bdpt_lens_trace(stack, count, cam.aperture_blades, lam, front_z, p, d, true, fn, ghost)) return out;
        float film_area = sq(cam.sensor_width) * float(cam.height) / float(cam.width);
        float front_area = pi * sq(stack[0].aperture_radius);
        float exposure = pi * (ep_area_pi / sq(pupil_z)) * sq(sq(cos_film));
        out.pdf_pos = 1e6f * fn.z / front_area;
        out.pdf_dir = front_area * dot(fn, d) / (fn.z * film_area * exposure);
        out.weight = exposure * ghost.weight;
        p *= 0.001f;
    } else {
        float2 screen = bdpt_project(cam, pixel, bdpt_view_width(cam));
        p = bdpt_sample_aperture(s, cam, lens, out.pdf_pos);
        float focus = bdpt_thin_lens(cam) ? cam.focus_distance : 1.0f;
        d = unit(float3(screen, 1.0f) * focus - p);
        out.pdf_dir = bdpt_view_pdf(cam, d.z);
    }
    float3x3 basis = linear_part(cam.camera_to_world);
    out.ray = {basis * p + translation(cam.camera_to_world), unit(basis * d),
               mix(cam.shutter_open, cam.shutter_close, u_time)};
    out.valid = true;
    return out;
}

struct BdptCameraConnect {
    float3 lens_pos;
    float3 wi;
    float2 raster_pos;
    float distance;
    float pdf;
    float weight;
    bool valid;
};

BdptCameraConnect bdpt_sample_camera_wi(constant Scene& s, float3 ref, float2 u_lens, float lambda_nm) {
    GpuCamera cam = s.camera[0];
    float3x3 w2c = linear_part(cam.world_to_camera);
    float3 local = w2c * ref + translation(cam.world_to_camera);
    BdptCameraConnect out = {};
    float pos_pdf = 0.0f, importance = 0.0f, cosine = 0.0f;
    float3 p = float3(0);
    if (kHasRealisticLens && cam.type == CAM_REALISTIC_LENS) {
        int count = int(cam.lens_element_count);
        if (count <= 0) return out;
        device const GpuLensElement* stack = s.lens_elements + cam.lens_element_offset;
        float front_z, pupil_z, radius;
        bdpt_lens_params(stack, count, cam.spectral_lens ? lambda_nm : 0.0f, front_z, pupil_z, radius);
        float2 xy = disk(u_lens) * stack[0].aperture_radius;
        float sag;
        float3 gradient;
        if (!lens_sag(stack[0], xy, sag, gradient)) return out;
        p = float3(xy, front_z - sag);
        float3 d = unit(local * 1e3f - p);
        float angle = 0.0f;
        if (!bdpt_lens_reverse(s, cam, p, d, lambda_nm, out.raster_pos, pos_pdf, angle)) return out;
        float3 n = normalize(gradient);
        cosine = dot(n, d);
        float film_area = sq(cam.sensor_width) * float(cam.height) / float(cam.width);
        importance = 1e6f / film_area;
        p *= 0.001f;
    } else {
        p = bdpt_sample_aperture(s, cam, u_lens, pos_pdf);
        float3 d = unit(local - p);
        if (!bdpt_project_view(cam, p, d, out.raster_pos)) return out;
        cosine = d.z;
        importance = pos_pdf * bdpt_view_pdf(cam, cosine) / cosine;
    }
    float3x3 c2w = linear_part(cam.camera_to_world);
    out.lens_pos = c2w * p + translation(cam.camera_to_world);
    float3 delta = out.lens_pos - ref;
    out.distance = length(delta);
    if (out.distance <= 0.0f || cosine <= 0.0f || pos_pdf <= 0.0f) return out;
    out.wi = delta / out.distance;
    out.pdf = pos_pdf * sq(out.distance) / cosine;
    out.weight = importance / out.pdf;
    out.valid = true;
    return out;
}

void bdpt_eval_camera_pdf(constant Scene& s, float3 origin, float3 dir, float lambda_nm, thread float& pos,
                          thread float& angle) {
    GpuCamera cam = s.camera[0];
    float3x3 w2c = linear_part(cam.world_to_camera);
    float3 p = w2c * origin + translation(cam.world_to_camera);
    float3 d = unit(w2c * dir);
    pos = 0.0f;
    angle = 0.0f;
    float2 pixel;
    if (kHasRealisticLens && cam.type == CAM_REALISTIC_LENS) {
        bdpt_lens_reverse(s, cam, p * 1e3f, d, lambda_nm, pixel, pos, angle);
        return;
    }
    if (abs(p.z) > eps || !bdpt_project_view(cam, p, d, pixel)) return;
    if (!bdpt_thin_lens(cam)) {
        if (dot(p, p) > sq(eps)) return;
        pos = 1.0f;
    } else if (cam.bokeh_width && cam.bokeh_height) {
        float2 uv = p.xy / (2.0f * cam.aperture_radius) + 0.5f;
        if (uv.x < 0.0f || uv.y < 0.0f || uv.x > 1.0f || uv.y > 1.0f) return;
        pos = bdpt_bokeh_pdf(s, cam, uv) / (4.0f * sq(cam.aperture_radius));
    } else if (dot(p.xy, p.xy) <= sq(cam.aperture_radius)) {
        pos = M_1_PI_F / sq(cam.aperture_radius);
    }
    if (pos > 0.0f) angle = bdpt_view_pdf(cam, d.z);
}

// --- Light emission & direct sampling for BDPT ---
struct BdptEmitSample {
    Ray ray;
    float3 light_normal;
    float3 radiance;
    float pdf_pos;
    float pdf_dir;
    uint light_idx;
    uint prim;
    bool is_delta_pos;
    bool is_delta_dir;
    bool is_infinite;
};

BdptEmitSample bdpt_sample_light_emission(constant Scene& s, constant GpuRenderParams& p, float pick, float2 u_pos,
                                          float2 u_dir, float time) {
    BdptEmitSample e = {};
    if (!p.num_lights) return e;
    uint id = cdf_sample(s.light_cdf, p.num_lights, pick).index;
    GpuLight l = s.lights[id];
    float prob = s.light_cdf[id + 1] - s.light_cdf[id];
    e.light_idx = id;
    e.ray.time = time;
    e.pdf_pos = prob;
    if (l.type == LIGHT_POINT) {
        e.ray.o = l.position_radius.xyz;
        e.ray.d = polar(1.0f - 2.0f * u_dir.x, tau * u_dir.y);
        e.is_delta_pos = true;
        e.pdf_dir = 1.0f / (2.0f * tau);
        e.radiance = l.radiance.xyz / (2.0f * tau);
    } else if (l.type == LIGHT_DIRECTIONAL || l.type == LIGHT_ENVIRONMENT || l.type == LIGHT_PHYSICAL_SKY) {
        e.is_infinite = true;
        e.is_delta_dir = (l.type == LIGHT_DIRECTIONAL);
        float3 wi;
        if (e.is_delta_dir)
            wi = unit(l.dir_power.xyz);
        else if (l.type == LIGHT_PHYSICAL_SKY)
            wi = sky_direction(l, u_dir);
        else if (p.env_width && p.env_height) {
            float2 uv = sample2d(s.env_marginal_cdf, s.env_cond_cdf, p.env_width, p.env_height, u_dir);
            wi = polar(cos(pi * clamp(uv.y, 1e-6f, 1.0f - 1e-6f)), tau * uv.x - pi).xzy;
        } else
            wi = polar(1.0f - 2.0f * u_dir.x, tau * u_dir.y);
        e.ray.d = -wi;
        e.light_normal = -wi;
        e.pdf_dir = e.is_delta_dir ? 1.0f : environment_pdf(s, p, l, wi);
        e.radiance = e.is_delta_dir ? l.radiance.xyz : environment(s, l, wi);
        float radius = max(1e-3f, p.world_center_radius.w);
        float2 q = disk(u_pos);
        e.ray.o = p.world_center_radius.xyz + radius * (frame(wi) * float3(q, 1.0f));
        e.pdf_pos *= M_1_PI_F / sq(radius);
    } else {
        Transform tr = transform_at(s, s.instances[l.instance_idx], time);
        float3 pt, n;
        float2 uv;
        float pdf_area = 0.0f;
        if (l.type == LIGHT_AREA_RECT) {
            pt = tr.offset + tr.linear * float3(2.0f * u_pos - 1.0f, 0.0f);
            n = unit(transpose(tr.inverse) * float3(0, 0, 1));
            uv = u_pos;
            pdf_area = 0.25f / length(cross(tr.linear[0], tr.linear[1]));
        } else if (l.type == LIGHT_AREA_SPHERE) {
            float3 local = polar(1.0f - 2.0f * u_pos.x, tau * u_pos.y);
            pt = tr.offset + tr.linear * local;
            n = unit(transpose(tr.inverse) * local);
            uv = latlong(local);
            float3x3 f = frame(local);
            pdf_area = 1.0f / (2.0f * tau * length(cross(tr.linear * f[0], tr.linear * f[1])));
        } else {
            Bin f = cdf_sample(s.mesh_light_cdfs + l.cdf_offset, l.tri_count, u_pos.x);
            e.prim = l.tri_offset + f.index;
            GpuTriangle tri = s.triangles[e.prim];
            GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
            float r = sqrt(f.fraction), x = 1.0f - r, y = r * (1.0f - u_pos.y), z = r * u_pos.y;
            float4 v = a.pos_u * x + b.pos_u * y + c.pos_u * z;
            pt = tr.offset + tr.linear * v.xyz;
            float3 e1 = tr.linear * (b.pos_u.xyz - a.pos_u.xyz);
            float3 e2 = tr.linear * (c.pos_u.xyz - a.pos_u.xyz);
            n = unit(transpose(tr.inverse) * cross(b.pos_u.xyz - a.pos_u.xyz, c.pos_u.xyz - a.pos_u.xyz));
            uv = float2(v.w, a.normal_v.w * x + b.normal_v.w * y + c.normal_v.w * z);
            uint ci = l.cdf_offset + f.index;
            pdf_area = 2.0f * (s.mesh_light_cdfs[ci + 1] - s.mesh_light_cdfs[ci]) / max(1e-20f, length(cross(e1, e2)));
        }
        e.ray.o = pt;
        e.light_normal = n;
        float2 q = disk(u_dir);
        float cz = root(1.0f - dot(q, q));
        e.ray.d = unit(frame(n) * float3(q, cz));
        e.pdf_pos *= pdf_area;
        e.pdf_dir = cz * M_1_PI_F;
        e.radiance = intensity(s, l, uv);
    }
    return e;
}

struct BdptDirectSample {
    float3 wi, le, light_pos, light_normal;
    float distance, pdf;
    uint light_idx, prim;
    bool is_delta, is_inf;
};

BdptDirectSample bdpt_sample_light_direct(constant Scene& s, constant GpuRenderParams& p, float3 ref, float time,
                                          float pick, float2 u) {
    BdptDirectSample d = {};
    if (!p.num_lights) return d;
    uint id = cdf_sample(s.light_cdf, p.num_lights, pick).index;
    GpuLight l = s.lights[id];
    float prob = s.light_cdf[id + 1] - s.light_cdf[id];
    d.light_idx = id;
    if (l.type == LIGHT_POINT) {
        float3 delta = l.position_radius.xyz - ref;
        float d2 = dot(delta, delta);
        if (d2 <= sq(eps)) return {};
        d.distance = sqrt(d2);
        d.wi = delta / d.distance;
        d.light_pos = l.position_radius.xyz;
        d.le = l.radiance.xyz / (2.0f * tau * d2);
        d.pdf = prob;
        d.is_delta = true;
        return d;
    }
    if (l.type == LIGHT_DIRECTIONAL) {
        d.wi = unit(l.dir_power.xyz);
        d.light_pos = ref + d.wi * 1e6f;
        d.le = l.radiance.xyz;
        d.distance = far_t;
        d.pdf = prob;
        d.is_delta = true;
        d.is_inf = true;
        return d;
    }
    if (l.type == LIGHT_ENVIRONMENT || l.type == LIGHT_PHYSICAL_SKY) {
        float3 wi;
        if (l.type == LIGHT_PHYSICAL_SKY)
            wi = sky_direction(l, u);
        else if (p.env_width && p.env_height) {
            float2 uv = sample2d(s.env_marginal_cdf, s.env_cond_cdf, p.env_width, p.env_height, u);
            wi = polar(cos(pi * clamp(uv.y, 1e-6f, 1.0f - 1e-6f)), tau * uv.x - pi).xzy;
        } else
            wi = polar(1.0f - 2.0f * u.x, tau * u.y);
        d.wi = wi;
        d.light_pos = ref + wi * 1e6f;
        d.le = environment(s, l, wi);
        d.distance = far_t;
        d.pdf = prob * environment_pdf(s, p, l, wi);
        d.is_inf = true;
        return d;
    }
    Transform tr = transform_at(s, s.instances[l.instance_idx], time);
    float3 pt, n;
    float2 uv;
    uint prim = 0;
    if (l.type == LIGHT_AREA_RECT) {
        uv = sample_quad(spherical_quad(tr, ref), u);
        pt = tr.offset + tr.linear * float3(2.0f * uv - 1.0f, 0.0f);
        n = unit(transpose(tr.inverse) * float3(0, 0, 1));
    } else if (l.type == LIGHT_AREA_SPHERE) {
        float width = cap_width(tr, ref);
        float3 local = polar(1.0f - 2.0f * u.x, tau * u.y);
        if (width > 0.0f) {
            float h = u.x * width;
            float3 delta = tr.offset - ref;
            float3 wi =
                frame(unit(delta)) * float3(root(h * (2.0f - h)) * float2(cos(tau * u.y), sin(tau * u.y)), 1.0f - h);
            float3 perp = cross(wi, delta);
            float t = dot(wi, delta) - root(dot(tr.linear[0], tr.linear[0]) - dot(perp, perp));
            local = unit(tr.inverse * (wi * t - delta));
        }
        pt = tr.offset + tr.linear * local;
        n = unit(transpose(tr.inverse) * local);
        uv = latlong(local);
    } else {
        Bin f = cdf_sample(s.mesh_light_cdfs + l.cdf_offset, l.tri_count, u.x);
        prim = l.tri_offset + f.index;
        GpuTriangle tri = s.triangles[prim];
        GpuVertex a = s.vertices[tri.i0], b = s.vertices[tri.i1], c = s.vertices[tri.i2];
        float r = sqrt(f.fraction), x = 1.0f - r, y = r * (1.0f - u.y), z = r * u.y;
        float4 v = a.pos_u * x + b.pos_u * y + c.pos_u * z;
        pt = tr.offset + tr.linear * v.xyz;
        n = unit(transpose(tr.inverse) * cross(b.pos_u.xyz - a.pos_u.xyz, c.pos_u.xyz - a.pos_u.xyz));
        uv = float2(v.w, a.normal_v.w * x + b.normal_v.w * y + c.normal_v.w * z);
    }
    float3 delta = pt - ref;
    if (dot(delta, n) >= 0.0f) return {};
    d.distance = length(delta);
    d.wi = delta / d.distance;
    d.light_pos = pt;
    d.light_normal = n;
    d.le = intensity(s, l, uv);
    d.pdf = prob * area_pdf(s, l, tr, ref, pt, n, prim);
    d.prim = prim;
    return d;
}

float bdpt_eval_light_direct_pdf(constant Scene& s, constant GpuRenderParams& p, uint id, float3 ref, float3 pt,
                                 float3 n, uint prim, float3 wi, float time) {
    if (id >= p.num_lights) return 0.0f;
    GpuLight l = s.lights[id];
    float prob = s.light_cdf[id + 1] - s.light_cdf[id];
    if (l.type == LIGHT_ENVIRONMENT || l.type == LIGHT_PHYSICAL_SKY) return prob * environment_pdf(s, p, l, wi);
    if (l.type == LIGHT_POINT || l.type == LIGHT_DIRECTIONAL) return 0.0f;
    return prob * area_pdf(s, l, transform_at(s, s.instances[l.instance_idx], time), ref, pt, n, prim);
}

// --- Subpath generation ---
// MMLT uses primary coordinates plus auxiliary stochastic visibility; BDPT uses two walk streams.
inline Random bdpt_rng(ulong seed, ulong increment) {
    Random rng = {};
    rng.inc = increment;
    pcg(rng);
    rng.state += seed;
    pcg(rng);
    return rng;
}

inline Random bdpt_light_rng(uint2 xy, uint index, constant GpuRenderParams& p) {
    uint seed = lu_bdpt_light_seed(p.seed);
    uint address = xy.x * 73856093u ^ xy.y * 19349663u;
    uint h = hash32(address ^ seed);
    Random r = bdpt_rng((ulong(h) << 32) | ulong(index + 1u), ulong(seed) * 4ul + 3ul);
    r.pixel = p.sampler_kind == SAMPLER_SOBOL ? address : h;
    r.sample = index;
    r.kind = p.sampler_kind;
    r.spp = p.spp;
    return r;
}

struct BdptSampler {
    Random rng;
    thread const float* primary;
    uint path_filter;
    float3 volume_emission;
};

inline float bdpt_sample1(thread BdptSampler& samples, uint dim) {
    return samples.primary ? samples.primary[dim] : random1(samples.rng);
}

inline float2 bdpt_sample2(thread BdptSampler& samples, uint dim) {
    return samples.primary ? float2(samples.primary[dim], samples.primary[dim + 1u]) : random2(samples.rng);
}

// One primary dimension per edge. Conditional on survival, recycle the residual across null interfaces.
bool bdpt_walk_edge(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                    thread BdptSampler& samples, uint dim, bool src_volume, thread Ray& ray, thread uint& medium,
                    thread float3& beta, thread float2& flight, thread Hit& h, thread bool& scattered,
                    thread float3& emission) {
    float u = -1.0f;
    for (uint piece = 0u; piece <= kBdptMaxBoundaries; ++piece) {
        h = closest(s, world, functions, ray, far_t, samples.rng);
        if (kHasMedia && medium != LU_INVALID_INDEX && s.media[medium].type == MEDIUM_HOMOGENEOUS) {
            float3 sigma_s = s.media[medium].sigma_s.xyz;
            float3 sigma = sigma_s + s.media[medium].sigma_a.xyz;
            if (!samples.primary || u < 0.0f) u = bdpt_sample1(samples, dim);
            float x = 3.0f * u;
            float rate = sigma[min(2u, uint(x))];
            float t = rate > 0.0f ? -log(1.0f - fract(x)) / rate : far_t;
            scattered = t < h.t;
            float traveled = min(t, h.t);
            // Cancel the common exponential for throughput, but restore it for absolute flight PDFs.
            float minimum = -peak(-sigma);
            float3 tr = exp(-(sigma - minimum) * traveled);
            float2 density = bdpt_flight_pdf(tr, sigma, piece == 0u && src_volume, scattered);
            if (!(density.x > 0.0f)) return false;
            flight *= density * exp(-minimum * traveled);
            float3 le = s.media[medium].emission.xyz;
            if (scattered)
                emission += beta * tr * le / density.x;
            else if (peak(sigma) == 0 && h.t < far_t)
                emission += beta * le * h.t;
            beta *= tr * (scattered ? sigma_s : float3(1)) / density.x;
            if (peak(beta) <= 0.0f || !finite_rgb(beta)) return false;
            if (scattered) {
                h.p = ray.o + t * ray.d;
                return true;
            }
            if (samples.primary && peak(sigma) > 0.0f) {
                u = rate > 0.0f ? min(0.99999994f, 1.0f - exp(-rate * (t - h.t))) : fract(x);
            }
        } else if (kHasMedia && medium != LU_INVALID_INDEX && s.media[medium].type > MEDIUM_HOMOGENEOUS) {
            // One flight coordinate, regardless of how many null events the DDA visits.
            if (u < 0.0f) u = bdpt_sample1(samples, dim);
            Random tracking = bdpt_rng(uint(u * 0x1p24f), 2ul * (piece + 2u) + 1ul);
            float t = medium_segment(s, medium, ray, h.t, false, tracking, beta, emission);
            if (peak(beta) <= 0.0f || !finite_rgb(beta)) return false;
            if (t < h.t) {
                scattered = true;
                h.p = ray.o + t * ray.d;
                return true;
            }
            u = random1(tracking);
        }
        if (h.id == LU_INVALID_INDEX || !(s.instances[h.id].flags & 1u)) return true;
        if (length(h.p - ray.o) <= eps) return false;
        if (kHasMedia) medium = on_side(p, s.instances[h.id], h.ng, ray.d);
        ray.o = h.p;
    }
    return false;
}

uint bdpt_extend_path(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                      thread BdptSampler& samples, thread BdptVertex* path, uint limit, bool from_camera, Ray ray,
                      float3 beta, float pdf, float lambda_nm) {
    uint medium = kHasMedia ? bdpt_initial_medium(s, world, functions, p, ray) : LU_INVALID_INDEX;
    path[0].medium = medium;
    uint count = 1u;
    uint specular = 0u;
    while (count < limit && peak(beta) > 0.0f && finite_rgb(beta)) {
        uint dim = (from_camera ? 7u : 77u) + 4u * (count - 1u);
        float2 flight = 1.0f;
        bool scattered = false;
        Hit h;
        float3 emission = 0;
        bool reached = bdpt_walk_edge(s, world, functions, p, samples, dim, bdpt_vtype(path[count - 1u]) == kVtxMedium,
                                      ray, medium, beta, flight, h, scattered, emission);
        // Absorption still emits. Only the terminal camera edge contributes to a single MMLT depth.
        specular += (path[count - 1u].flags & kVtxFlagSpecularLike) != 0u;
        if (kHasMedia && from_camera && (!samples.primary || count + 1u == limit) &&
            (samples.path_filter == 0u || (specular >= 2u) == (samples.path_filter == 2u)))
            samples.volume_emission += emission;
        if (!reached) break;
        BdptVertex v = {};
        v.wo = -ray.d;
        v.beta = beta;
        v.medium = medium;
        v.flight = flight;
        v.inst_id = LU_INVALID_INDEX;
        v.light_id = LU_INVALID_INDEX;
        if (kHasMedia && scattered) {
            v.pos = h.p;
            v.flags = kVtxMedium;
            v.pdf_fwd = bdpt_area_pdf(pdf, path[count - 1u], v, ray.d);
            path[count++] = v;
            if (count == limit) break;
            CloudPhase ph = cloud_phase(s.media[medium]);
            float3 wi = sample_medium_phase(ray.d, ph, bdpt_sample2(samples, dim + 1u));
            pdf = medium_phase(ph, dot(ray.d, wi));
            path[count - 2u].pdf_rev = bdpt_area_pdf(pdf, v, path[count - 2u], -ray.d);
            ray = {h.p, wi, ray.time};
            continue;
        }
        if (h.id == LU_INVALID_INDEX) {
            if (from_camera && p.env_light_idx < p.num_lights) {
                v.pdf_fwd = pdf;
                v.light_id = p.env_light_idx;
                v.flags = kVtxLight | kVtxFlagInf;
                path[count++] = v;
            }
            break;
        }
        GpuInstance inst = s.instances[h.id];
        float3x3 basis;
        Surface b = shading_surface(s, h, ray, lambda_nm, basis);
        bool is_delta = (inst.material_idx != LU_INVALID_INDEX) && b.delta;
        v.pos = h.p;
        v.ng = h.ng;
        v.sn = h.basis[2];
        v.st = (kHasHair && inst.material_idx != LU_INVALID_INDEX && s.materials[inst.material_idx].type == MAT_HAIR)
                   ? unit(h.tangent, h.basis[0])
                   : h.basis[0];
        v.uv = h.uv;
        v.hair_v = h.hair_v;
        v.inst_id = h.id;
        v.light_id = inst.light_idx;
        v.prim = h.prim;
        uint sb_neg = dot(cross(float3(v.sn), float3(v.st)), h.basis[1]) < 0.0f ? kVtxFlagSbNeg : 0u;
        v.flags = kVtxSurface | (is_delta ? kVtxFlagDelta : 0u) | sb_neg;
        if (is_delta || (inst.material_idx != LU_INVALID_INDEX && lu_specular_like(b.m->type, b.roughness)))
            v.flags |= kVtxFlagSpecularLike;
        if (inst.material_idx != LU_INVALID_INDEX) v.gloss = lu_nested_gloss(b.m->type, b.roughness);
        v.pdf_fwd = bdpt_area_pdf(pdf, path[count - 1], v, ray.d);
        path[count] = v;
        uint cur = count++;
        if (count == limit || inst.material_idx == LU_INVALID_INDEX) break;
        float2 u = bdpt_sample2(samples, dim + 1u);
        Scatter sc = sample_surface(b, h.hair_v, u, bdpt_sample1(samples, dim + 3u));
        if (peak(sc.weight) <= 0.0f || !finite_rgb(sc.weight)) break;
        float3 wi = unit(basis * sc.wi);
        if (sc.delta)
            path[cur].flags |= kVtxFlagDelta;
        else
            path[cur].flags &= ~kVtxFlagDelta;
        if (!sc.delta) {
            float rev = bdpt_scatter_eval(s, path[cur], wi, float3(path[cur].wo), !from_camera, lambda_nm).pdf;
            path[cur - 1].pdf_rev = bdpt_area_pdf(rev, path[cur], path[cur - 1], float3(path[cur].wo));
        }
        pdf = sc.pdf;
        if (!from_camera) {
            if (sc.wi.z * b.wo.z < 0.0f && bdpt_is_transmissive_eta(b.m->type)) sc.weight *= sq(b.eta);
            sc.weight *= bdpt_adjoint_cosine(h.ng, h.basis[2], float3(path[cur].wo), wi);
        }
        beta *= sc.weight;
        if (kHasMedia) medium = bdpt_outgoing_medium(s, p, v, wi);
        ray = {h.p, wi, ray.time};
    }
    return count;
}

uint bdpt_camera_subpath(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                         thread BdptSampler& samples, thread BdptVertex* cam, uint limit, float2 pixel,
                         thread float& time, thread float& lambda_nm) {
    float2 lens = bdpt_sample2(samples, 2u);
    float shutter = bdpt_sample1(samples, 4u);
    lambda_nm = kHasSpectral ? 380.0f + 370.0f * bdpt_sample1(samples, 5u) : 0.0f;
    float u_ghost = s.camera[0].ghost_intensity > 0.0f ? bdpt_sample1(samples, 6u) : 0.5f;
    time = mix(s.camera[0].shutter_open, s.camera[0].shutter_close, shutter);
    cam[0] = {};
    if (limit == 1u) return 1u;
    BdptCameraRay cr = bdpt_generate_camera_ray(s, pixel, lens, shutter, lambda_nm, u_ghost);
    cam[0].pos = cr.ray.o;
    cam[0].pdf_fwd = cr.pdf_pos;
    cam[0].beta = float3(cr.weight);
    cam[0].inst_id = LU_INVALID_INDEX;
    cam[0].light_id = LU_INVALID_INDEX;
    cam[0].flags = kVtxCamera;
    if (!cr.valid) return 1u;
    return bdpt_extend_path(s, world, functions, p, samples, cam, limit, true, cr.ray, float3(cr.weight), cr.pdf_dir,
                            lambda_nm);
}

uint bdpt_light_subpath(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                        thread BdptSampler& samples, thread BdptVertex* light, uint limit, float time,
                        float lambda_nm) {
    if (!limit || !p.num_lights) return 0u;
    float pick = bdpt_sample1(samples, 72u);
    float2 u_pos = bdpt_sample2(samples, 73u);
    float2 u_dir = bdpt_sample2(samples, 75u);
    BdptEmitSample e = bdpt_sample_light_emission(s, p, pick, u_pos, u_dir, time);
    if (!(e.pdf_pos > 0.0f && e.pdf_dir > 0.0f)) return 0u;
    light[0] = {};
    light[0].pos = e.ray.o;
    light[0].ng = e.light_normal;
    light[0].wo = e.ray.d;
    light[0].beta = e.radiance / e.pdf_pos;
    float prob = s.light_cdf[e.light_idx + 1] - s.light_cdf[e.light_idx];
    light[0].pdf_fwd = e.is_infinite ? prob * e.pdf_dir : e.pdf_pos;
    light[0].inst_id = LU_INVALID_INDEX;
    light[0].light_id = e.light_idx;
    light[0].prim = e.prim;
    light[0].flags =
        kVtxLight | ((e.is_delta_pos || e.is_delta_dir) ? kVtxFlagDelta : 0u) | (e.is_infinite ? kVtxFlagInf : 0u);
    float cosine = (e.is_infinite || e.is_delta_pos) ? 1.0f : abs(dot(e.light_normal, e.ray.d));
    return bdpt_extend_path(s, world, functions, p, samples, light, limit, false, e.ray,
                            float3(light[0].beta) * (cosine / e.pdf_dir), e.is_infinite ? bdpt_disk_pdf(p) : e.pdf_dir,
                            lambda_nm);
}

// --- Connected path Veach power-heuristic MIS ---
// MIS and MMLT share the exact same cuts. Only eye connections gather a strided device path.
struct BdptPoolPath {
    device const BdptVertex* vertices;
    uint stride;

    BdptVertex operator[](uint i) const thread { return vertices[i * stride]; }
};

template <typename LightPath>
inline BdptVertex bdpt_get(LightPath light, uint nl, thread const BdptVertex* cam, uint nc, uint i) {
    return i < nl ? light[i] : cam[nl + nc - 1u - i];
}

template <typename LightPath>
inline bool bdpt_is_hard(LightPath light, uint nl, thread const BdptVertex* cam, uint nc) {
    // Count only interior vertices, even when the camera walk hit the emitter (nl == 0).
    uint specular = 0u;
    for (uint i = 1u; i + 1u < nl + nc; ++i) {
        if ((bdpt_get(light, nl, cam, nc, i).flags & kVtxFlagSpecularLike) != 0u && ++specular == 2u) return true;
    }
    return false;
}

template <typename LightPath>
inline float3 bdpt_dir(LightPath light, uint nl, thread const BdptVertex* cam, uint nc, uint a_i, uint b_i) {
    BdptVertex a = bdpt_get(light, nl, cam, nc, a_i);
    BdptVertex b = bdpt_get(light, nl, cam, nc, b_i);
    if (bdpt_is_inf(a)) return float3(a.wo);
    if (bdpt_is_inf(b)) return -float3(b.wo);
    return unit(float3(b.pos) - float3(a.pos));
}

// Edge j runs from j-1 to j in light-to-camera order. Camera-walk flight PDFs face the other way.
template <typename LightPath>
inline float2 bdpt_edge_pdf(LightPath light, uint nl, thread const BdptVertex* cam, uint nc, uint j,
                            float2 connection) {
    if (!kHasMedia) return float2(1);
    if (j < nl) return float2(light[j].flight);
    if (j > nl) return float2(cam[nl + nc - j].flight).yx;
    return connection;
}

template <typename LightPath>
float bdpt_from_light(constant Scene& s, constant GpuRenderParams& p, LightPath light, uint nl,
                      thread const BdptVertex* cam, uint nc, uint i, float lambda_nm, float2 connection) {
    BdptVertex src = bdpt_get(light, nl, cam, nc, i - 1u);
    BdptVertex dst = bdpt_get(light, nl, cam, nc, i);
    float flight = bdpt_edge_pdf(light, nl, cam, nc, i, connection).x;
    if (i > 1u && bdpt_is_delta(src)) return flight;
    if (i < nl) return dst.pdf_fwd * flight;
    if (i > nl + 1u) return dst.pdf_rev * flight;
    float3 wi = bdpt_dir(light, nl, cam, nc, i - 1u, i);
    float pdf = 0.0f;
    if (i == 1u) {
        if (bdpt_is_inf(src))
            pdf = bdpt_disk_pdf(p);
        else if (s.lights[src.light_id].type == LIGHT_POINT)
            pdf = 1.0f / (2.0f * tau);
        else
            pdf = max(0.0f, dot(float3(src.ng), wi)) * M_1_PI_F;
    } else {
        pdf = bdpt_scatter_eval(s, src, bdpt_dir(light, nl, cam, nc, i - 1u, i - 2u), wi, false, lambda_nm).pdf;
    }
    return bdpt_area_pdf(pdf, src, dst, wi) * flight;
}

template <typename LightPath>
float bdpt_from_camera(constant Scene& s, LightPath light, uint nl, thread const BdptVertex* cam, uint nc, uint i,
                       float lambda_nm, float2 connection) {
    BdptVertex src = bdpt_get(light, nl, cam, nc, i + 1u);
    BdptVertex dst = bdpt_get(light, nl, cam, nc, i);
    float flight = bdpt_edge_pdf(light, nl, cam, nc, i + 1u, connection).y;
    if (bdpt_is_delta(src)) return flight;
    if (i >= nl) return dst.pdf_fwd * flight;
    if (i + 2u < nl) return dst.pdf_rev * flight;
    float3 wi = bdpt_dir(light, nl, cam, nc, i + 1u, i);
    float pdf = 0.0f;
    if (bdpt_vtype(src) == kVtxCamera) {
        float pos = 0.0f;
        bdpt_eval_camera_pdf(s, float3(src.pos), wi, lambda_nm, pos, pdf);
    } else {
        pdf = bdpt_scatter_eval(s, src, bdpt_dir(light, nl, cam, nc, i + 1u, i + 2u), wi, true, lambda_nm).pdf;
    }
    return bdpt_area_pdf(pdf, src, dst, wi) * flight;
}

float bdpt_emission_pdf(constant Scene& s, thread const BdptVertex& source, uint nl, uint nc, float direct,
                        float time) {
    if (nl >= 2u || (nl == 1u && nc == 1u)) return source.pdf_fwd;
    GpuLight l = s.lights[source.light_id];
    if (l.type != LIGHT_AREA_RECT && l.type != LIGHT_AREA_SPHERE) return direct;
    float prob = s.light_cdf[source.light_id + 1] - s.light_cdf[source.light_id];
    Transform tr = transform_at(s, s.instances[l.instance_idx], time);
    if (l.type == LIGHT_AREA_RECT) return prob * 0.25f / length(cross(tr.linear[0], tr.linear[1]));
    float3 local = unit(tr.inverse * (float3(source.pos) - tr.offset));
    float3x3 f = frame(local);
    return prob / (2.0f * tau * length(cross(tr.linear * f[0], tr.linear * f[1])));
}

inline float safe_sq(float r) {
    float a = abs(r);
    return a > 1e18f ? 1e36f : a * a;
}

template <typename LightPath>
float bdpt_mis_weight(constant Scene& s, constant GpuRenderParams& p, LightPath light, uint nl,
                      thread const BdptVertex* cam, uint nc, float time, float lambda_nm, float2 connection) {
    uint n = nl + nc - 1u;
    BdptVertex source = bdpt_get(light, nl, cam, nc, 0u);
    GpuLight emitter = s.lights[source.light_id];
    if (n == 1u) {
        if (bdpt_is_inf(source) || emitter.type == LIGHT_POINT) return 1.0f;
        float hit = bdpt_from_camera(s, light, nl, cam, nc, 0u, lambda_nm, connection);
        float direct = 0.0f;
        if (emitter.type == LIGHT_AREA_MESH) {
            BdptVertex first = bdpt_get(light, nl, cam, nc, 1u);
            float3 wi = bdpt_dir(light, nl, cam, nc, 1u, 0u);
            float pdf = bdpt_eval_light_direct_pdf(s, p, source.light_id, float3(first.pos), float3(source.pos),
                                                   float3(source.ng), source.prim, wi, time);
            direct = bdpt_area_pdf(pdf, first, source, wi);
        }
        float emit = bdpt_emission_pdf(s, source, nl, nc, direct, time);
        float chosen = (nl == 0u) ? hit : emit;
        float other = (nl == 0u) ? emit : hit;
        if (!(chosen > 0.0f)) return 0.0f;
        return 1.0f / (1.0f + safe_sq(other / chosen));
    }
    BdptVertex first = bdpt_get(light, nl, cam, nc, 1u);
    bool singular = emitter.type == LIGHT_POINT || emitter.type == LIGHT_DIRECTIONAL;
    float hit = singular ? 0.0f : bdpt_from_camera(s, light, nl, cam, nc, 0u, lambda_nm, connection);
    float prob = s.light_cdf[source.light_id + 1] - s.light_cdf[source.light_id];
    float direct = prob;
    if (nl == 1u)
        direct = source.pdf_fwd;
    else if (!singular) {
        float3 wi = bdpt_dir(light, nl, cam, nc, 1u, 0u);
        float pdf = bdpt_eval_light_direct_pdf(s, p, source.light_id, float3(first.pos), float3(source.pos),
                                               float3(source.ng), source.prim, wi, time);
        direct = bdpt_area_pdf(pdf, first, source, wi);
    }
    float emit = bdpt_emission_pdf(s, source, nl, nc, direct, time);
    float sum = 1.0f;
    float ratio = 1.0f;
    for (uint k = nl; k >= 2u; --k) {
        float num = bdpt_from_camera(s, light, nl, cam, nc, k - 1u, lambda_nm, connection);
        float den = bdpt_from_light(s, p, light, nl, cam, nc, k - 1u, lambda_nm, connection);
        ratio *= (den > 0.0f) ? (num / den) : 0.0f;
        if (k > 2u && !bdpt_is_delta(bdpt_get(light, nl, cam, nc, k - 2u)) &&
            !bdpt_is_delta(bdpt_get(light, nl, cam, nc, k - 1u)))
            sum += safe_sq(ratio);
    }
    float denom = (nl == 0u) ? hit : (nl == 1u ? direct : emit);
    if (!(denom > 0.0f)) return 0.0f;
    float base = ratio / denom;
    if (nl != 0u && !singular) sum += safe_sq(base * hit);
    if (nl != 1u && !bdpt_is_delta(first)) sum += safe_sq(base * direct);
    ratio = nl < 2u ? base * emit : 1.0f;
    for (uint k = max(1u, nl); k < n; ++k) {
        float num = bdpt_from_light(s, p, light, nl, cam, nc, k, lambda_nm, connection);
        float den = bdpt_from_camera(s, light, nl, cam, nc, k, lambda_nm, connection);
        ratio *= (den > 0.0f) ? (num / den) : 0.0f;
        if (!bdpt_is_delta(bdpt_get(light, nl, cam, nc, k)) && !bdpt_is_delta(bdpt_get(light, nl, cam, nc, k + 1u)))
            sum += safe_sq(ratio);
    }
    return finite_rgb(float3(sum)) && sum > 0.0f ? 1.0f / sum : 0.0f;
}

// --- Connect subpaths (s, t) ---
template <typename LightPath>
float3 bdpt_connect(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                    thread BdptSampler& samples, float time, float lambda_nm, uint ns, LightPath light, uint nc,
                    thread const BdptVertex* cam, bool lt_only, uint path_filter, thread float2& raster) {
    BdptVertex c = cam[nc - 1u];
    BdptVertex endpoint = {};
    float3 value = float3(0);
    Ray shadow = {float3(0), float3(0, 0, 1), time};
    float shadow_distance = 0.0f;
    bool use_light_ep = false;
    bool use_cam_ep = false;
    if (ns == 0u) {
        if (c.light_id >= p.num_lights) return float3(0);
        if (lt_only && !bdpt_is_inf(c)) return float3(0);
        GpuLight l = s.lights[c.light_id];
        if (bdpt_is_inf(c)) {
            value = float3(c.beta) * environment(s, l, -float3(c.wo));
        } else {
            if (dot(float3(c.ng), float3(c.wo)) <= 0.0f) return float3(0);
            value = float3(c.beta) * intensity(s, l, float2(c.uv));
        }
    } else if (ns == 1u && nc == 1u) {
        BdptVertex l = light[0];
        if (bdpt_is_inf(l)) return float3(0);
        uint ltype = s.lights[l.light_id].type;
        if (ltype == LIGHT_POINT && s.camera[0].type == CAM_PERSPECTIVE) return float3(0);
        BdptCameraConnect lens = bdpt_sample_camera_wi(s, float3(l.pos), bdpt_sample2(samples, 142u), lambda_nm);
        if (!lens.valid) return float3(0);
        if (ltype == LIGHT_POINT) {
            value = float3(l.beta) * lens.weight;
        } else {
            float cos_l = dot(float3(l.ng), lens.wi);
            if (cos_l <= 0.0f) return float3(0);
            value = float3(l.beta) * (cos_l * lens.weight);
        }
        shadow.o = float3(l.pos);
        shadow.d = lens.wi;
        shadow_distance = lens.distance;
        raster = lens.raster_pos;
        endpoint.pos = lens.lens_pos;
        endpoint.inst_id = LU_INVALID_INDEX;
        endpoint.light_id = LU_INVALID_INDEX;
        endpoint.flags = kVtxCamera;
        use_cam_ep = true;
    } else if (ns == 1u) {
        if (!p.num_lights || !bdpt_connectable(c)) return float3(0);
        float pick = bdpt_sample1(samples, 141u);
        BdptDirectSample d = bdpt_sample_light_direct(s, p, float3(c.pos), time, pick, bdpt_sample2(samples, 142u));
        if (!(d.pdf > 0.0f) || peak(d.le) <= 0.0f) return float3(0);
        Evaluation f = bdpt_scatter_eval(s, c, float3(c.wo), d.wi, true, lambda_nm);
        value = float3(c.beta) * f.value * (d.le / d.pdf);
        shadow.o = float3(c.pos);
        shadow.d = d.wi;
        shadow_distance = d.distance;
        endpoint.pos = d.light_pos;
        endpoint.ng = d.light_normal;
        endpoint.wo = -d.wi;
        endpoint.inst_id = LU_INVALID_INDEX;
        endpoint.light_id = d.light_idx;
        endpoint.prim = d.prim;
        endpoint.flags = kVtxLight | (d.is_delta ? kVtxFlagDelta : 0u) | (d.is_inf ? kVtxFlagInf : 0u);
        endpoint.pdf_fwd = d.is_delta ? d.pdf : bdpt_area_pdf(d.pdf, c, endpoint, d.wi);
        use_light_ep = true;
    } else {
        BdptVertex l = light[ns - 1u];
        if (bdpt_is_delta(l)) return float3(0);
        shadow.o = float3(l.pos);
        if (nc == 1u) {
            BdptCameraConnect lens = bdpt_sample_camera_wi(s, float3(l.pos), bdpt_sample2(samples, 142u), lambda_nm);
            if (!lens.valid) return float3(0);
            shadow.d = lens.wi;
            shadow_distance = lens.distance;
            Evaluation f = bdpt_scatter_eval(s, l, float3(l.wo), lens.wi, false, lambda_nm);
            value = float3(l.beta) * f.value * lens.weight;
            raster = lens.raster_pos;
            endpoint.pos = lens.lens_pos;
            endpoint.inst_id = LU_INVALID_INDEX;
            endpoint.light_id = LU_INVALID_INDEX;
            endpoint.flags = kVtxCamera;
            use_cam_ep = true;
        } else {
            if (!bdpt_connectable(c)) return float3(0);
            float3 delta = float3(c.pos) - float3(l.pos);
            float d2 = dot(delta, delta);
            if (d2 <= sq(eps)) return float3(0);
            float dist = sqrt(d2);
            shadow.d = delta / dist;
            shadow_distance = dist;
            Evaluation fl = bdpt_scatter_eval(s, l, float3(l.wo), shadow.d, false, lambda_nm);
            Evaluation fc = bdpt_scatter_eval(s, c, float3(c.wo), -shadow.d, true, lambda_nm);
            value = float3(l.beta) * fl.value * fc.value * float3(c.beta) / d2;
        }
    }
    if (peak(value) <= 0.0f || !finite_rgb(value)) return float3(0);

    float2 connection = 1.0f;
    if (ns > 0u) {
        if (kHasMedia) {
            // NEE casts from the camera subpath; all other shadows run light-to-camera.
            BdptVertex src = use_light_ep ? c : light[ns - 1u];
            uint medium = bdpt_vtype(src) == kVtxLight ? bdpt_initial_medium(s, world, functions, p, shadow)
                                                       : bdpt_outgoing_medium(s, p, src, shadow.d);
            value *= bdpt_transmittance(
                s, world, functions, p, shadow, shadow_distance, medium, bdpt_vtype(src) == kVtxMedium,
                !use_light_ep && !use_cam_ep && bdpt_vtype(c) == kVtxMedium, samples.rng, connection);
            if (peak(value) <= 0.0f) return float3(0);
            if (use_light_ep) connection = connection.yx;
        } else if (bdpt_occluded(s, world, functions, shadow, shadow_distance - eps, samples.rng))
            return float3(0);
    }
    // Keep stochastic visibility draws identical between filtered passes.
    if ((path_filter == 1u || path_filter == 2u) && bdpt_is_hard(light, ns, cam, nc) != (path_filter == 2u))
        return float3(0);
    if (lt_only) return value;
    if (use_light_ep) {
        value *= bdpt_mis_weight(s, p, &endpoint, 1u, cam, nc, time, lambda_nm, connection);
    } else if (use_cam_ep) {
        value *= bdpt_mis_weight(s, p, light, ns, &endpoint, 1u, time, lambda_nm, connection);
    } else {
        value *= bdpt_mis_weight(s, p, light, ns, cam, nc, time, lambda_nm, connection);
    }
    if (path_filter == LU_NESTED_BDPT || path_filter == LU_NESTED_MMLT) {
        float gloss = 0.0f;
        for (uint i = 1u; i + 1u < ns + nc; ++i)
            gloss = max(gloss, bdpt_get(light, ns, cam, nc, i).gloss);
        const float y = dot(value, float3(0.212671f, 0.715160f, 0.072169f));
        value *= lu_nested_share(path_filter, gloss, ns + nc, y, p.nested_b_tilde);
    }
    return value;
}

float3 bdpt_mmlt_strategy(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                          thread const float* u, uint depth, uint strategies, uint path_filter, thread float2& raster) {
    raster = float2(0);
    uint ns = min(strategies - 1u, uint(u[140] * float(strategies)));
    uint nc = depth + 2u - ns;
    BdptSampler samples = {{}, u, path_filter, float3(0)};
    // Slot 71 seeds alpha tests and ratio tracking, separate from the primary coordinates.
    if (kHasAlphaMask || kHasMedia) samples.rng = bdpt_rng(uint(u[71] * 0x1p24f), 3ul);
    // A single strategy needs only ns + nc vertices, even at maximum depth.
    BdptVertex path[kBdptMaxVerts];
    thread BdptVertex* cam = path + ns;
    float2 pixel = float2(u[0], u[1]) * float2(p.width, p.height);
    float time, lambda_nm;
    uint reached = bdpt_camera_subpath(s, world, functions, p, samples, cam, nc, pixel, time, lambda_nm);
    if (reached != nc && ns != 0u) return float3(0);
    // NEE samples its endpoint in bdpt_connect; (1, 1) instead needs an emitted light vertex.
    if ((ns > 1u || nc == 1u) && bdpt_light_subpath(s, world, functions, p, samples, path, ns, time, lambda_nm) != ns)
        return float3(0);
    float3 value = ns == 0u ? samples.volume_emission : float3(0);
    if (reached == nc)
        value += bdpt_connect(s, world, functions, p, samples, time, lambda_nm, ns, path, nc, cam, false, path_filter,
                              pixel);
    if (peak(value) <= 0.0f) return float3(0);
    raster = pixel;
    float3 sens = kHasSpectral ? wavelength_to_rgb(lambda_nm) : float3(1.0f);
    return float(strategies) * value * sens;
}

// One slot per (pixel, sample), including failed emissions. Replay only the camera prefix
// for the joint time/wavelength draw; tracing either walk never shifts the other stream.
kernel void bdpt_trace_light_pool(constant Scene& s [[buffer(0)]], World world [[buffer(1)]],
                                  Table functions [[buffer(2)]], constant GpuRenderParams& p [[buffer(3)]],
                                  constant uint& base [[buffer(7)]], device atomic_float* splats [[buffer(8)]],
                                  device BdptVertex* pool [[buffer(9)]], device uint* lengths [[buffer(10)]],
                                  uint2 tid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    uint index = base + tid.x;
    if (index >= p.width * p.height) return;
    uint2 xy = uint2(index % p.width, index / p.width);
    bool lt_only = (p.integrator_kind == INTEGRATOR_LIGHT_TRACER);
    uint path_filter = p.integrator_kind == INTEGRATOR_HYBRID ? 1u : p.path_filter;
    uint depth = min(p.max_depth, kBdptMaxVerts - 1u);
    uint slot = tid.y * grid.x + tid.x;
    uint sample = p.sample_offset + tid.y;
    BdptSampler samples = {sampler_for(s, xy, sample, p), nullptr, path_filter, float3(0)};
    float2 pixel = float2(xy) + random2(samples.rng);
    BdptVertex camera;
    float time, lambda_nm;
    bdpt_camera_subpath(s, world, functions, p, samples, &camera, 1u, pixel, time, lambda_nm);
    samples.rng = bdpt_light_rng(xy, sample, p);
    BdptVertex light[kBdptMaxVerts - 1u];
    uint nl = bdpt_light_subpath(s, world, functions, p, samples, light, depth, time, lambda_nm);
    lengths[slot] = nl;
    for (uint j = 0u; j < nl; ++j)
        pool[j * grid.x * grid.y + slot] = light[j];

    float3 sens = kHasSpectral ? wavelength_to_rgb(lambda_nm) : float3(1.0f);
    float2 raster = float2(0);
    for (uint ns = 1u; ns <= nl; ++ns) {
        float3 val = bdpt_connect(s, world, functions, p, samples, time, lambda_nm, ns, light, 1u, &camera, lt_only,
                                  path_filter, raster);
        if (peak(val) <= 0.0f) continue;
        if (raster.x < 0.0f || raster.y < 0.0f) continue;
        uint rx = uint(raster.x), ry = uint(raster.y);
        if (rx >= p.width || ry >= p.height) continue;
        val = finish_sample(p, val) * sens;
        uint si = (ry * p.width + rx) * 3u;
        atomic_fetch_add_explicit(&splats[si + 0u], val.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&splats[si + 1u], val.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&splats[si + 2u], val.z, memory_order_relaxed);
    }
}

kernel void bdpt_connect_eye_wave(constant Scene& s [[buffer(0)]], World world [[buffer(1)]],
                                  Table functions [[buffer(2)]], constant GpuRenderParams& p [[buffer(3)]],
                                  device float4* beauty [[buffer(4)]], device float4* albedo [[buffer(5)]],
                                  device float4* normal [[buffer(6)]], constant uint& base [[buffer(7)]],
                                  device const BdptVertex* pool [[buffer(9)]],
                                  device const uint* lengths [[buffer(10)]], uint2 tid [[thread_position_in_grid]],
                                  uint2 grid [[threads_per_grid]]) {
    uint index = base + tid.x;
    if (index >= p.width * p.height) return;
    uint2 xy = uint2(index % p.width, index / p.width);
    bool lt_only = (p.integrator_kind == INTEGRATOR_LIGHT_TRACER);
    uint path_filter = p.integrator_kind == INTEGRATOR_HYBRID ? 1u : p.path_filter;
    uint depth = min(p.max_depth, kBdptMaxVerts - 1u);
    float3 sum = p.sample_offset ? beauty[index].xyz : float3(0);
    float4 a = p.sample_offset && p.output_aovs ? albedo[index] : float4(0);
    float4 n = p.sample_offset && p.output_aovs ? normal[index] : float4(0);
    for (uint i = 0u; i < p.sample_batch; ++i) {
        BdptSampler samples = {sampler_for(s, xy, i + p.sample_offset, p), nullptr, path_filter, float3(0)};
        thread Random& rng = samples.rng;
        float2 pixel = float2(xy) + random2(rng);
        BdptVertex cam[kBdptMaxVerts];
        float time, lambda_nm;
        uint nc = bdpt_camera_subpath(s, world, functions, p, samples, cam, lt_only ? 2u : depth + 1u, pixel, time,
                                      lambda_nm);
        float3 sens = kHasSpectral ? wavelength_to_rgb(lambda_nm) : float3(1.0f);
        if (p.output_aovs && nc > 1u && bdpt_vtype(cam[1]) == kVtxSurface) {
            Hit h1 = bdpt_hit(cam[1]);
            uint mat1 = s.instances[h1.id].material_idx;
            if (mat1 != LU_INVALID_INDEX) {
                GpuMaterial m1 = s.materials[mat1];
                a += float4(m1.albedo_tex_idx == LU_INVALID_INDEX ? m1.albedo_const.xyz
                                                                  : texture_value(s, m1.albedo_tex_idx, h1.uv, h1.p),
                            1.0f);
            }
            n += float4(float3(cam[1].sn), 1.0f);
        }
        uint slot = i * grid.x + tid.x;
        uint nl = lengths[slot];
        BdptPoolPath light = {pool + slot, grid.x * p.sample_batch};
        float2 raster = float2(0);
        float3 sample_val = samples.volume_emission;
        // If camera subpath ended at kBdptMaxVerts inside a pure-delta chain (e.g. diamond TIR),
        // continue specular bounces so high-IOR gems never truncate to black.
        if (!kHasMedia && path_filter == 0u && !lt_only && nc == kBdptMaxVerts && bdpt_is_delta(cam[nc - 1u])) {
            BdptVertex cur = cam[nc - 1u];
            float3 beta_c = float3(cur.beta);
            Ray ray_c = {float3(cur.pos), -float3(cur.wo), time};
            for (uint ex = 0u; ex < 12u && peak(beta_c) > 0.0f && finite_rgb(beta_c); ++ex) {
                if (ex > 0u) {
                    Hit hc = closest(s, world, functions, ray_c, far_t, rng);
                    if (hc.id == LU_INVALID_INDEX) {
                        if (p.env_light_idx < p.num_lights)
                            sample_val += beta_c * environment(s, s.lights[p.env_light_idx], ray_c.d);
                        break;
                    }
                    GpuInstance ic = s.instances[hc.id];
                    if (ic.flags & 1u) {
                        if (length(hc.p - ray_c.o) <= eps) break;
                        ray_c.o = hc.p;
                        continue;
                    }
                    if (ic.light_idx < p.num_lights && dot(hc.ng, ray_c.d) < 0.0f) {
                        sample_val += beta_c * intensity(s, s.lights[ic.light_idx], hc.uv);
                        break;
                    }
                    if (ic.material_idx == LU_INVALID_INDEX) break;
                    float3x3 bc;
                    Surface sc_s = shading_surface(s, hc, ray_c, lambda_nm, bc);
                    if (!sc_s.delta) {
                        if (p.num_lights > 0u) {
                            BdptDirectSample dl =
                                bdpt_sample_light_direct(s, p, hc.p, time, random1(rng), random2(rng));
                            if (dl.pdf > 0.0f && peak(dl.le) > 0.0f &&
                                !bdpt_occluded(s, world, functions, {hc.p, dl.wi, time}, dl.distance - eps, rng)) {
                                Evaluation ev = evaluate(sc_s, transpose(bc) * dl.wi, hc.hair_v);
                                sample_val += beta_c * ev.value * (dl.le / dl.pdf);
                            }
                        }
                        break;
                    }
                    Scatter ss = sample_surface(sc_s, hc.hair_v, random2(rng), random1(rng));
                    if (peak(ss.weight) <= 0.0f || !finite_rgb(ss.weight)) break;
                    beta_c *= ss.weight;
                    ray_c = {hc.p, unit(bc * ss.wi), time};
                } else {
                    Hit hc = bdpt_hit(cur);
                    float3x3 bc = hc.basis;
                    Surface sc_s = surface(s, hc, transpose(bc) * float3(cur.wo), lambda_nm);
                    Scatter ss = sample_surface(sc_s, hc.hair_v, random2(rng), random1(rng));
                    if (peak(ss.weight) <= 0.0f || !finite_rgb(ss.weight)) break;
                    beta_c *= ss.weight;
                    ray_c = {hc.p, unit(bc * ss.wi), time};
                }
            }
        }
        for (uint nt = 2u; nt <= nc; ++nt) {
            sample_val += bdpt_connect(s, world, functions, p, samples, time, lambda_nm, 0u, light, nt, cam, lt_only,
                                       path_filter, raster);
            if (lt_only || nt > depth) continue;
            sample_val += bdpt_connect(s, world, functions, p, samples, time, lambda_nm, 1u, light, nt, cam, false,
                                       path_filter, raster);
            for (uint ns = 2u; ns <= nl && ns + nt <= depth + 1u; ++ns) {
                sample_val += bdpt_connect(s, world, functions, p, samples, time, lambda_nm, ns, light, nt, cam, false,
                                           path_filter, raster);
            }
        }
        sum += finish_sample(p, sample_val) * sens;
    }
    beauty[index] = float4(sum, 0.0f);
    if (p.output_aovs) {
        albedo[index] = a;
        normal[index] = n;
    }
}
