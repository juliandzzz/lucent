#pragma once

#include "manifold.cuh"
#include <lucent/scene/hwss.h>

namespace lucent::cuda_rt {
using namespace lucent;

// Avoid a per-thread local copy when passing the scene and parameters by reference.
#if defined(__CUDACC__) && __CUDACC_VER_MAJOR__ >= 12
#define LU_GRID_CONST const __grid_constant__
#else
#define LU_GRID_CONST const
#endif

// WfState keeps Metal’s 72-byte stride; a CUDA float4 would round it up to 80.
struct WfPacket {
    float x, y, z, w;
};
__device__ inline WfPacket pack_packet(float4 v) { return {v.x, v.y, v.z, v.w}; }
__device__ inline float4 unpack_packet(WfPacket v) { return f4(v.x, v.y, v.z, v.w); }

__device__ inline void add_rgb(lu_float4& dest, float3 rgb) {
    dest.x += rgb.x;
    dest.y += rgb.y;
    dest.z += rgb.z;
}

template <typename F> __device__ __forceinline__ void for_each_work(uint count, F process) {
    for (uint tid = blockIdx.x * blockDim.x + threadIdx.x; tid < count; tid += gridDim.x * blockDim.x)
        process(tid);
}

enum class TraversalPass : uint32_t { Unified, Primary, Deferred };

enum class Bounce { Dead, Scatter, Transmit, Inward };
__device__ inline Bounce scatter_surface(const Scene& s, Surface& bsdf, const Hit& h, Ray r, float3x3 basis,
                                         Random& rng, uint depth, float3& beta, float& prev_pdf, float& eta_scale,
                                         float& lambda_nm, float4& spec_w, float4& spec_pdf, float3& wi,
                                         ForkEvent event = ForkEvent::Ordinary, float* external = nullptr) {
    float2 u = random2_at(rng, sobol::bounce(depth, sobol::Scatter));
    float choice = random1_at(rng, sobol::bounce(depth, sobol::Coin));
    Scatter bs;
    if (has_spectral(s) && has_dielectric(s) && lambda_nm > 0 && bsdf.m->type == MAT_DIELECTRIC &&
        bsdf.m->sss_dispersion.w > 1 && !hwss_collapsed(spec_pdf)) {
        const auto step = hwss_delta::sample({spec_w, spec_pdf}, lambda_nm, bsdf.wo, bsdf.color, bsdf.m->eta.x,
                                             bsdf.m->sss_dispersion.w, choice, u.x);
        if (peak(step.weight) <= 0) return Bounce::Dead;
        spec_w = step.packet.w;
        spec_pdf = step.packet.pdf;
        lambda_nm = bsdf.lambda_nm = step.lambda_nm;
        bsdf.eta = step.eta;
        bs = {step.wi, step.weight, 0, true};
    } else {
        // Capture the scalar hero correction before the packet replaces the reverse density.
        bs = sample_surface(bsdf, h.hair_v, u, choice, event, external);
    }
    if (peak(bs.weight) <= 0) return Bounce::Dead;
    bool transmitted = bsdf.wo.z * bs.wi.z < 0 && bsdf.m->type != MAT_HAIR && bsdf.m->type != MAT_PHASE_HG;
    bool smooth_spec = has_spectral(s) && lambda_nm > 0.0f &&
                       ((has_wave_optics(s) && bsdf.m->type == MAT_WAVE_OPTICS) ||
                        (has_dielectric(s) && bsdf.m->type == MAT_ROUGH_DIELECTRIC && bsdf.m->sss_dispersion.w > 1.0f));
    if (smooth_spec) {
        float alb_max = peak(bsdf.color);
        float p_prev = spec_pdf.x + spec_pdf.y + spec_pdf.z + spec_pdf.w;
        if (alb_max <= 0.0f || !(p_prev > 0.0f)) return Bounce::Dead;
        float4 val4 = f4(0), pdf4 = f4(0);
        for (uint kw = 0u; kw < 4u; ++kw) {
            float pk = kw == 0u ? spec_pdf.x : (kw == 1u ? spec_pdf.y : (kw == 2u ? spec_pdf.z : spec_pdf.w));
            if (pk <= 0.0f) continue;
            Evaluation ek = evaluate(hwss_surface_at(bsdf, hwss_lambda(lambda_nm, kw)), bs.wi, h.hair_v);
            float vk = peak(ek.value) / alb_max;
            if (kw == 0u) {
                val4.x = vk;
                pdf4.x = ek.pdf;
            } else if (kw == 1u) {
                val4.y = vk;
                pdf4.y = ek.pdf;
            } else if (kw == 2u) {
                val4.z = vk;
                pdf4.z = ek.pdf;
            } else {
                val4.w = vk;
                pdf4.w = ek.pdf;
            }
        }
        spec_w *= val4;
        spec_pdf *= pdf4;
        if (!(spec_pdf.x > 0.0f)) return Bounce::Dead;
        prev_pdf = (spec_pdf.x + spec_pdf.y + spec_pdf.z + spec_pdf.w) / p_prev;
        hwss_normalize(spec_w, spec_pdf);
        beta *= bsdf.color;
    } else {
        beta *= bs.weight;
        prev_pdf = bs.delta ? 0 : bs.pdf;
    }
    wi = unit(basis * bs.wi);
    if (has_sss(s) && transmitted && bsdf.m->type == MAT_SUBSURFACE && dot(r.d, h.ng) < 0) {
        return dot(wi, h.ng) < 0 ? Bounce::Inward : Bounce::Dead;
    }
    if (transmitted) eta_scale *= sq(bsdf.eta);
    return transmitted ? Bounce::Transmit : Bounce::Scatter;
}

__device__ inline float3 exit_direction(float3 ng, Random& rng, float& prev_pdf) {
    float2 xy = disk(random2(rng));
    float cosine = root(1 - dot(xy, xy));
    float3 wi = frame(ng) * f3(xy, cosine);
    prev_pdf = cosine / pi;
    return wi;
}

__device__ inline bool survive(const GpuRenderParams& p, uint depth, Random& rng, float eta_scale, float3& beta,
                               float lambda_nm = 0.0f, float4 spec_w = f4(1), float4 spec_pdf = f4(1)) {
    if (depth >= p.rr_start_depth) {
        float3 w = hwss_mul(lambda_nm, spec_w, spec_pdf);
        float w_peak = peak(w);
        float rr_energy = (lambda_nm > 0.0f && hwss_collapsed(spec_pdf))
                              ? (w_peak > 0.0f ? peak(beta * (w / w_peak)) * luma(w) : 0.0f)
                              : peak(beta * w);
        float survival = min(0.95f, rr_energy * eta_scale);
        if (random1_at(rng, sobol::bounce(depth, sobol::Roulette)) >= survival) return false;
        beta /= survival;
    }
    return true;
}

__device__ inline bool material_is_spectral(const Scene& s, const GpuMaterial& m) {
    return (has_wave_optics(s) && m.type == MAT_WAVE_OPTICS) ||
           (has_dielectric(s) && (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) &&
            m.sss_dispersion.w > 1);
}

__device__ inline bool primary_ray(const Scene& s, uint2 xy, Random& rng, Ray& r, float& lambda_nm, float3& beta,
                                   float& rr_scale, float4& spec_w, float4& spec_pdf) {
    float2 pixel = f2(xy) + random2_at(rng, sobol::Film);
    float2 lens = random2_at(rng, sobol::Pupil);
    float weight;
    float time = random1_at(rng, sobol::Shutter);
    float lam = has_spectral(s) ? 380 + 370 * random1_at(rng, sobol::Wavelength) : 0;
    float u_ghost = s.camera->ghost_intensity > 0 ? random1_at(rng, sobol::Ghost) : 0;
    if (rng.kind == SAMPLER_SOBOL) rng.dim = sobol::Dimensions;
    bool lens_spectral = has_spectral(s) && s.camera->spectral_lens != 0;
    if (!camera_ray(s, pixel, lens, time, lens_spectral ? lam : 0, u_ghost, r, weight, rr_scale)) return false;
    beta = f3(weight);
    if (lens_spectral) {
        lambda_nm = lam;
        spec_w = f4(1.0f, 0.0f, 0.0f, 0.0f);
        spec_pdf = f4(1.0f, 0.0f, 0.0f, 0.0f);
    } else {
        // Negative lambda_nm defers HWSS activation until a dispersive or wave-optics hit.
        lambda_nm = -lam;
        spec_w = f4(1.0f);
        spec_pdf = f4(1.0f);
    }
    return true;
}

__device__ inline float sample_scale(const GpuRenderParams& p, float3 color, float lambda_nm, float4 spec_w,
                                     float4 spec_pdf) {
    if (p.firefly_clamp > 0) {
        float metric = luma(color);
        if (lambda_nm > 0 && hwss_collapsed(spec_pdf)) {
            float3 w = hwss_rgb(lambda_nm, spec_w, spec_pdf);
            metric = (color.x + color.y + color.z) / max(w.x + w.y + w.z, 1.0f);
        }
        if (metric > p.firefly_clamp) return p.firefly_clamp / metric;
    }
    return 1;
}

// Denoising guides, wavefront queue layouts, and all wavefront path-tracing kernels.

struct DenoisingGuide {
    float3 albedo, normal;
    uint continue_chain;
    float3 branch_tint;
};

__device__ inline DenoisingGuide eval_denoising_guide(const Surface& b, const Hit& h, float3 wo, bool transmitted,
                                                      bool delta) {
    float3 n = unit(h.basis[2], f3(0));
    if (dot(n, wo) < 0) n = -n;
    if (!b.m || b.m->type == MAT_EMISSIVE_ONLY) return {f3(0), n, false, f3(1)};
    const GpuMaterial& m = *b.m;
    float mu = saturate(abs(b.wo.z));
    float3 a = b.color, tint = b.color;
    float alpha = sq(b.roughness);
    switch (m.type) {
    case MAT_PHASE_HG:
        return {};
    case MAT_HAIR: {
        float3 t = unit(h.tangent, f3(0));
        float3 radial = wo - t * dot(wo, t);
        if (dot(t, t) > 0 && dot(radial, radial) > 1e-10f) n = normalize(radial);
        break;
    }
    case MAT_FABRIC: {
        float3 layer = xyz(m.eta) * (m.eta.w * charlie_albedo(clamp(m.k_extra.x, 0.04f, 1.f), mu));
        a = a * (1 - peak(layer)) + layer;
        break;
    }
    case MAT_MICROGRAIN:
        a = mix(b.color, xyz(m.eta), grain_transmittance(micrograin(b), mu));
        break;
    case MAT_CONDUCTOR:
    case MAT_ROUGH_CONDUCTOR:
    case MAT_IRIDESCENT:
    case MAT_DIELECTRIC:
    case MAT_ROUGH_DIELECTRIC: {
        Fresnel f = fresnel(b, mu);
        a = f.reflected;
        if (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC) a += f.transmitted;
        float probability = transmitted ? 1 - f.probability : f.probability;
        if (probability > 0) tint = (transmitted ? f.transmitted : f.reflected) / probability;
        break;
    }
    case MAT_WAVE_OPTICS: {
        alpha = sq(m.k_extra.w);
        // Guides are stored as RGB even when transport uses a hero wavelength.
        const auto f = wave_ballistic(m, mu, 0);
        a *= transmitted ? f.transmission : f.reflection;
        if (lu_wave_coated(m.eta)) tint = transmitted ? 1 - f.reflection : f.reflection;
        break;
    }
    default:
        break;
    }
    return {finite_rgb(a) ? saturate(a) : f3(0), n,
            lu_continue_guide_chain(m.type, alpha, b.delta || delta, transmitted),
            finite_rgb(tint) ? saturate(tint) : f3(0)};
}

// Keep the incoming prefix until emitter hits have been recorded, then classify the next edge.
__device__ inline void record_lighting(WfGuide& g, float3 c) {
    switch (g.path) {
    case LU_AOV_VOLUME:
        g.volume += c;
        break;
    case LU_AOV_CAMERA:
        g.emission += c;
        break;
    case LU_AOV_DIFFUSE:
        g.diffuse += c;
        break;
    case LU_AOV_CAUSTIC:
        g.caustic += c;
        break;
    case LU_AOV_TRANSMISSION:
        g.transmission += c;
        break;
    default:
        g.specular += c;
        break;
    }
}

__device__ inline void record_guide(WfGuide& g, const Surface& b, const Hit& h, float3 wo, Bounce event, float pdf) {
    bool transmitted = event == Bounce::Transmit, delta = event != Bounce::Dead && pdf == 0;
    if (b.m && b.m->type != MAT_EMISSIVE_ONLY) {
        float alpha = sq(b.m->type == MAT_WAVE_OPTICS ? b.m->k_extra.w : b.roughness);
        bool glossy = lu_aov_glossy(b.m->type, alpha, b.delta || delta, b.metallic);
        g.path = lu_aov_scatter(g.path, glossy, transmitted);
    }
    if (!(g.flags & 1u)) return;
    DenoisingGuide guide = eval_denoising_guide(b, h, wo, transmitted, delta);
    const bool has_guide = (g.flags & 2u) != 0u;
    if (!has_guide) {
        g.first_albedo = to_ct_f3(guide.albedo);
        g.first_normal = to_ct_f3(guide.normal);
        g.demod_weight = b.m ? lu_demod_weight(b.m->type, b.metallic) : 0;
    }
    if (!has_guide || !guide.continue_chain) {
        g.albedo = to_ct_f3(f3(g.throughput) * guide.albedo);
        g.normal = to_ct_f3(guide.normal);
        g.flags |= 2u;
    }
    if (guide.continue_chain)
        g.flags |= 1u;
    else
        g.flags &= ~1u;
    g.throughput = to_ct_f3(f3(g.throughput) * guide.branch_tint);
}

// One prefix and at most two fixed suffix slots per root. Only the root can write the film.
struct WfSlot {
    float3 radiance;
    uint pixel;
};
struct WfState {
    float3 beta;
    float eta_scale;
    float prev_pdf, lambda_nm;
    uint hash, dimension;
    uint64_t rng_state;
    WfPacket spec_w;
    WfPacket spec_pdf;
};
struct WfRay {
    float3 o;
    uint slot;
    float3 d;
    float time;
};
struct WfShadowRay {
    WfRay ray;
    float3 value;
    float end;
};
struct WfSssWork {
    WfRay ray;
    float3 sigma_t;
    uint id;
    float3 alpha;
    float g;
};
struct WfVolState {
    float3 previous;
    uint medium;
};
struct Counter {
    uint queued;
    uint count;
};
struct WfShadowMeta {
    float3 beta;
    float lambda_nm;
    float3 light_pos;
    float light_pdf;
    float3 light_normal;
    uint light_idx_flags; // low 24: light index; bits 24-26: delta, SSS exit, volume
    float3 light_le;
    uint hit_idx;
    float3 exit_ng;
    uint medium;
};
struct WfManifoldWork {
    WfShadowRay shadow;
    WfShadowMeta meta;
    WfRay src_ray;
    WfHit src_hit;
    float3 hit_pos;
    uint caster_idx;
    uint depth;
    uint first, next;
};
struct WfManifoldPath {
    float3 sum;
    uint tail; // One-based work index, zero when empty.
};
static_assert(sizeof(WfManifoldPath) == 16, "Wavefront manifold accumulation layout mismatch");
struct WfFacetWork {
    float3 beta;
    float lambda_nm;
    float3 p;
    uint slot;
    float3 exit_ng;
    uint hit_idx;
    uint medium;
    float time;
    uint candidates, _p1;
    WfPacket spec_w;
    WfPacket spec_pdf;
};
struct WfRefractAnchor {
    float3 x0;
    float q_c;
    float3 p1;
    uint caster_idx;
    uint medium;
    uint _p0, _p1, _p2;
};
struct WfReplayWork {
    float3 contrib;
    float p_y;
    float3 hit_pos;
    uint slot;
    float3 hit_normal;
    uint light_idx_flags; // low 24: light_idx, bit 24: is_infinite, bit 25: is_area, bits 26..29: chain_len
    float3 last_p;
    float time;
    float3 ray_dir;
    float lambda_nm;
};
enum QueueIndex {
    Active,
    ManifoldQ,
    VolWork,
    MissQ,
    SimpleQ,
    ComplexQ,
    ReplayQ,
    Shadow,
    FacetQ,
    Walk,
    SmsQ,
    M06Q,
    LeafQ,
    SerialM06Q,
    M06CandQ,
    SmsTrialQ,
    MedRayQ,
    MedShadowQ,
    QueueCount
};
static_assert(sizeof(WfGuide) == 144 && sizeof(WfLightQ) == 32 && sizeof(WfFork) == 16);
// Host allocation strides in WaveBuffers.
static_assert(sizeof(WfState) == 72, "Wavefront state layout mismatch");
static_assert(sizeof(WfSlot) == 16 && sizeof(WfRay) == 32 && sizeof(WfHit) == 20, "Wavefront path layout mismatch");
static_assert(sizeof(WfShadowRay) == 48 && sizeof(WfSssWork) == 64 && sizeof(WfVolState) == 16 && sizeof(Counter) == 8,
              "Wavefront work layout mismatch");
static_assert(sizeof(WfShadowMeta) == 80 && sizeof(WfManifoldWork) == 208 && sizeof(WfFacetWork) == 96 &&
                  sizeof(WfRefractAnchor) == 48 && sizeof(WfReplayWork) == 80,
              "Wavefront manifold layout mismatch");

__device__ inline uint reserve_work(Counter& queue) {
    // A compacted warp may be only partially active here.
    const uint mask = __activemask();
    const uint lead = uint(__ffs(mask) - 1);
    const uint lane = threadIdx.x & 31u;
    const uint base = lane == lead ? atomicAdd(&queue.queued, uint(__popc(mask))) : 0u;
    return __shfl_sync(mask, base, lead) + uint(__popc(mask & ((1u << lane) - 1u)));
}

// One lane per wavelength is legal only when visibility cannot advance the per-hit RNG.
__device__ inline uint facet_lanes(const Scene& s) {
    return has_spectral(s) && !has_alpha_mask(s) && !has_heterogeneous_media(s) ? 4u : 1u;
}

// One block snapshots queues after all producers in the stream finish.
// Retained manifold work stays queued until another bounce would overflow its storage.
__global__ void wf_prepare_indirect(Counter* queues, uint first, uint last, uint retain) {
    const uint kind = first + threadIdx.x;
    if (kind > last) return;
    Counter& queue = queues[kind];
    uint n = queue.queued;
    if (kind == ManifoldQ && n <= retain)
        n = 0;
    else
        queue.queued = 0;
    queue.count = n;
}

inline constexpr uint kWfRefractShift = 29u;
inline constexpr uint kWfPrevVolume = 0x10000000u;
inline constexpr uint kWfFlagMask = 0xF0000000u;
inline constexpr uint kWfDimMask = 0x0FFFFFFFu;
__device__ inline uint wf_refract_chain(WfState st) { return st.dimension >> kWfRefractShift; }
__device__ inline bool wf_prev_volume(WfState st) { return (st.dimension & kWfPrevVolume) != 0u; }
__device__ inline void wf_set_refract_flags(WfState& st, uint n, bool prev_vol) {
    st.dimension = (st.dimension & kWfDimMask) | ((n & 7u) << kWfRefractShift) | (prev_vol ? kWfPrevVolume : 0u);
}

__device__ inline Random fork_rng(Random rng, const GpuRenderParams& p) {
    uint seed = sobol::child_seed(p.seed, rng.page);
    rng.child = true;
    rng.pixel = sobol::child_pixel(rng.pixel);
    uint h = rng.kind == SAMPLER_SOBOL ? hash32(rng.pixel ^ seed) : rng.pixel;
    rng.state = 0;
    rng.inc = uint64_t(seed) * 4 + 3;
    pcg(rng);
    rng.state += (uint64_t(h) << 32) | uint64_t(rng.sample + 1);
    pcg(rng);
    return rng;
}

__device__ inline Random restore_rng(const Scene& s, const GpuRenderParams& p, WfState state, uint slot) {
    const bool child = p.fork_stride && slot >= 2 * p.fork_stride;
    const uint seed = child ? sobol::child_seed(p.seed, sobol_page(s, p)) : p.seed;
    return {state.rng_state,
            uint64_t(seed) * 4 + 3,
            state.hash,
            p.sample_offset,
            state.dimension & kWfDimMask,
            p.sampler_kind,
            p.spp,
            0u,
            sobol_page(s, p),
            nullptr,
            child};
}

template <typename StatePtr> __device__ inline void save_rng(StatePtr state, Random rng) {
    state->rng_state = rng.state;
    state->dimension = (state->dimension & kWfFlagMask) | (rng.dim & kWfDimMask);
}

__device__ inline WfRay work_ray(Ray r, uint slot) { return {f3(r.o), slot, f3(r.d), r.time}; }
__device__ inline Ray unpack_ray(WfRay ray) { return {ray.o, ray.d, ray.time}; }

// Enumerate 8x8 tiles without padding out partial edge tiles or dropping the last row.
__device__ inline uint2 wave_pixel(uint i, const GpuRenderParams& p) {
    uint y = (i / p.width) & ~7u, height = min(8u, p.height - y);
    i -= y * p.width;
    uint x = (i / height) & ~7u, width = min(8u, p.width - x);
    i -= x * height;
    return u2(x + i % width, y + i / width);
}

__global__ void wf_raygen(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, float4* beauty, float4* albedo,
                          float4* normal, WfGuide* guides, uint base, WfSlot* slots, WfState* states, WfRay* rays,
                          GpuAdaptiveState* adaptive_state, Counter* queues, WfVolState* vol_states,
                          const uint* active_pixels, WfFork* forks, uint count) {
    for_each_work(count, [&](uint slot) {
        uint pixel;
        uint2 xy;
        if (p.adaptive_epoch == LU_ADAPTIVE_REFINEMENT) {
            pixel = active_pixels[base + slot];
            xy = u2(pixel % p.width, pixel / p.width);
        } else {
            xy = wave_pixel(base + slot, p);
            pixel = xy.y * p.width + xy.x;
        }
        if (p.sample_offset == 0) {
            beauty[pixel] = f4(0);
            if (p.adaptive_epoch == LU_ADAPTIVE_BASE) adaptive_state[pixel] = GpuAdaptiveState{};
            if (p.output_aovs && p.adaptive_epoch != LU_ADAPTIVE_REFINEMENT) {
                albedo[pixel] = f4(0);
                normal[pixel] = f4(0);
            }
        }
        slots[slot] = WfSlot{f3(0), pixel};
        if (p.fork_stride) forks[slot] = WfFork{};
        if (p.output_aovs) {
            WfGuide guide = {};
            guide.throughput = to_ct_f3(f3(1));
            guide.flags = 1u;
            guides[slot] = guide;
        }
        Random rng = sampler_for(s, xy, p.sample_offset, p);
        Ray r;
        float lambda_nm, rr_scale;
        float3 beta;
        float4 spec_w, spec_pdf;
        if (!primary_ray(s, xy, rng, r, lambda_nm, beta, rr_scale, spec_w, spec_pdf) || peak(beta) <= 0 ||
            !finite_rgb(beta)) {
            states[slot] = WfState{};
            return;
        }
        states[slot] = WfState{
            f3(beta), rr_scale, 0, lambda_nm, rng.pixel, rng.dim, rng.state, pack_packet(spec_w), pack_packet(spec_pdf)};
        if (has_media(s) || has_transmissive_shadow(s) || has_local_lights(s))
            vol_states[slot] = WfVolState{f3(r.o), p.global_medium_idx};
        rays[reserve_work(queues[Active])] = work_ray(r, slot);
    });
}

__device__ inline bool is_complex_mat(uint type) {
    return type == MAT_DIELECTRIC || type == MAT_ROUGH_DIELECTRIC || type == MAT_IRIDESCENT || type == MAT_SUBSURFACE ||
           type == MAT_FABRIC || type == MAT_MICROGRAIN || type == MAT_WAVE_OPTICS || type == MAT_HAIR ||
           type == MAT_PHASE_HG;
}

__device__ inline void classify_hit(const Scene& s, uint i, uint id, Counter* queues, uint* simple_idx,
                                    uint* complex_idx) {
    if (has_simple(s) && has_complex(s)) {
        uint mat = s.instances[id].material_idx;
        if (mat != LU_INVALID_INDEX && is_complex_mat(s.materials[mat].type)) {
            complex_idx[reserve_work(queues[ComplexQ])] = i;
        } else {
            simple_idx[reserve_work(queues[SimpleQ])] = i;
        }
    } else if (has_complex(s)) {
        complex_idx[reserve_work(queues[ComplexQ])] = i;
    } else {
        simple_idx[reserve_work(queues[SimpleQ])] = i;
    }
}

__device__ inline Random wf_stage_rng(const GpuRenderParams& p, uint state_hash, uint depth, uint salt,
                                      uint sampler_kind = SAMPLER_INDEPENDENT) {
    if (p.sampler_kind == SAMPLER_SOBOL) state_hash ^= p.seed;
    uint h = hash32(state_hash ^ (depth * 0x9e3779b9u) ^ salt);
    // Auxiliary stages own salted PCG streams, not a second copy of the film pair.
    if (sampler_kind == SAMPLER_SOBOL) sampler_kind = SAMPLER_INDEPENDENT;
    Random rng = {0, uint64_t(p.seed) * 4 + 3, h, p.sample_offset, 0, sampler_kind, p.spp, 0, nullptr, nullptr, false};
    pcg(rng);
    rng.state += (uint64_t(h) << 32) | uint64_t(p.sample_offset + 1);
    pcg(rng);
    return rng;
}

__device__ inline void enqueue_sky_or_replay(const Scene& s, const GpuRenderParams& p, Ray r, WfState state,
                                             float3 beta, uint slot, WfSlot* slots, WfReplayWork* replay_work,
                                             Counter* queues, WfLightQ prev_q, WfGuide* guides) {
    float3 eff_beta = beta * hwss_mul(state.lambda_nm, unpack_packet(state.spec_w), unpack_packet(state.spec_pdf));
    uint chain_len = has_transmissive_shadow(s) ? wf_refract_chain(state) : 0u;
    if (has_transmissive_shadow(s) && chain_len > 0u && state.prev_pdf > 0.0f && p.env_light_idx < p.num_lights &&
        s.lights[p.env_light_idx].type == LIGHT_PHYSICAL_SKY && in_sun(s.lights[p.env_light_idx], r.d)) {
        uint id = p.env_light_idx;
        float p_y = eval_prev_sky_pdf(s, p, prev_q, r.d);
        float3 contrib = eff_beta * environment(s, s.lights[id], r.d);
        if (peak(contrib) > 0.0f && finite_rgb(contrib)) {
            uint flags = (id & 0xFFFFFFu) | (1u << 24) | ((chain_len & 0xFu) << 26);
            replay_work[reserve_work(queues[ReplayQ])] =
                WfReplayWork{f3(contrib), p_y, f3(0), slot, f3(0), flags, f3(r.o), r.time, f3(r.d), state.lambda_nm};
        }
        return;
    }
    float3 sky = sky_radiance(s, p, r, state.prev_pdf, eff_beta, prev_q, chain_len);
    slots[slot].radiance += sky;
    if (p.output_aovs) record_lighting(guides[slot], sky);
}

// Only a deferred dispatch reads the media queue.
__device__ inline bool is_hetero_medium(const Scene& s, uint idx) {
    if (idx == LU_INVALID_INDEX) return false;
    uint t = s.media[idx].type;
    return t != MEDIUM_NONE && t != MEDIUM_HOMOGENEOUS;
}

// WaveBuffers bounds the slot count below 2^31. Only an uncrossed, already integrated hit needs a tag.
inline constexpr uint kMedRayHasHit = 1u << 31;
enum class Boundary { Ok, Dead, DeferHit, DeferMedium };

__device__ inline Boundary cross_boundary_lean(const Scene& s, bool split, const GpuRenderParams& p, WfHit raw, Ray& r,
                                               uint& medium) {
    float3 next_o = r.o + r.d * raw.t;
    if (all(next_o == r.o)) return Boundary::Dead;
    GpuInstance inst = s.instances[raw.id];
    Transform m = transform_at(s, inst, r.time);
    float3 ng;
    if (inst.shape_type == SHAPE_TRIANGLE_MESH) {
        GpuTriangle tri = s.triangles[hit_primitive(s, raw)];
        float3 a = xyz(s.vertices[tri.i0].pos_u);
        ng = unit(cross(xyz(s.vertices[tri.i1].pos_u) - a, xyz(s.vertices[tri.i2].pos_u) - a));
    } else if (inst.shape_type == SHAPE_RECTANGLE) {
        ng = f3(0, 0, 1);
    } else if (inst.shape_type == SHAPE_SPHERE) {
        ng = unit(m.inverse * (next_o - m.offset));
    } else {
        return Boundary::DeferHit;
    }
    medium = on_side(p, inst, unit(transpose(m.inverse) * ng), r.d);
    r.o = next_o;
    return split && is_hetero_medium(s, medium) ? Boundary::DeferMedium : Boundary::Ok;
}

__device__ inline Boundary cross_boundary(const Scene& s, const GpuRenderParams& p, WfHit raw, Ray& r, uint& medium) {
    Hit h = unpack_hit(s, r, raw, true);
    if (all(h.p == r.o)) return Boundary::Dead;
    medium = on_side(p, s.instances[raw.id], h.ng, r.d);
    r.o = h.p;
    return Boundary::Ok;
}

__global__ void wf_intersect(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfSlot* slots, WfGuide* guides,
                             WfState* states, WfRay* rays, WfHit* hits, uint* media_idx, Counter* queues, uint depth,
                             WfReplayWork* replay_work, WfVolState* vol_states, WfRay* vol_work, uint* miss_idx,
                             uint* simple_idx, uint* complex_idx, const WfLightQ* light_q, TraversalPass pass) {
    const bool deferred = pass == TraversalPass::Deferred;
    const bool split = pass == TraversalPass::Primary;
    for_each_work(queues[deferred ? MedRayQ : Active].count, [&](uint tid) {
        uint entry = deferred ? media_idx[tid] : tid;
        uint i = deferred ? entry & ~kMedRayHasHit : tid;
        WfRay ray = rays[i];
        if (!has_media(s) && has_transmissive_shadow(s) && p.num_m06_nodes && depth == 0 && p04_camera(s, p)) {
            uint pixel = slots[ray.slot].pixel;
            float3 splat = splat_p04(s, p, u2(pixel % p.width, pixel / p.width), p.sample_offset, ray.time);
            slots[ray.slot].radiance += splat;
            if (p.output_aovs) guides[ray.slot].caustic += splat;
        }
        if (!has_media(s)) {
            Random rng = {};
            if (has_alpha_mask(s)) rng = restore_rng(s, p, states[ray.slot], ray.slot);
            WfHit raw = closest_raw(s, unpack_ray(ray), far_t, rng);
            if (has_alpha_mask(s)) save_rng(&states[ray.slot], rng);
            if (raw.id == LU_INVALID_INDEX) {
                if (p.env_light_idx < p.num_lights) miss_idx[reserve_work(queues[MissQ])] = i;
                return;
            }
            hits[i] = raw;
            classify_hit(s, i, raw.id, queues, simple_idx, complex_idx);
            return;
        }
        uint slot = ray.slot;
        uint medium = vol_states[slot].medium;
        if (split && is_hetero_medium(s, medium)) {
            media_idx[reserve_work(queues[MedRayQ])] = i;
            return;
        }
        Ray r = unpack_ray(ray);
        if (deferred && (entry & kMedRayHasHit) && cross_boundary(s, p, hits[i], r, medium) == Boundary::Dead) return;
        WfState& state = states[slot];
        Random rng = restore_rng(s, p, state, slot);
        float3 beta = state.beta, radiance = f3(0);
        WfHit raw;
        float scatter_t;
        Boundary status = Boundary::Ok;
        for (;;) {
            raw = closest_raw(s, r, far_t, rng);
            scatter_t = medium_segment(s, medium, r, raw.t, false, rng, beta, radiance);
            if (peak(beta) <= 0 || !finite_rgb(beta)) {
                status = Boundary::Dead;
                break;
            }
            if (scatter_t < far_t || raw.id == LU_INVALID_INDEX) break;
            if (!is_volume_only(s) && !(s.instances[raw.id].flags & LU_INSTANCE_MEDIUM_BOUNDARY)) break;
            status = deferred || is_volume_only(s) ? cross_boundary(s, p, raw, r, medium)
                                                   : cross_boundary_lean(s, split, p, raw, r, medium);
            if (status != Boundary::Ok) break;
        }
        vol_states[slot].medium = medium;
        state.beta = beta;
        save_rng(&state, rng);
        if (peak(radiance) > 0) {
            float3 emitted =
                radiance * hwss_mul(state.lambda_nm, unpack_packet(state.spec_w), unpack_packet(state.spec_pdf));
            slots[slot].radiance += emitted;
            if (p.output_aovs) guides[slot].volume += emitted;
        }
        if (status == Boundary::Dead) return;
        if (scatter_t < far_t) {
            if (p.output_aovs) {
                guides[slot].flags &= ~1u;
                guides[slot].path = LU_AOV_VOLUME;
            }
            if (depth + 1 < p.max_depth) {
                vol_work[reserve_work(queues[VolWork])] = work_ray({r.o + r.d * scatter_t, r.d, r.time}, slot);
            }
            return;
        }
        if (is_volume_only(s)) {
            WfLightQ prev_q = has_local_lights(s) && state.prev_pdf > 0 ? light_q[slot] : WfLightQ{};
            enqueue_sky_or_replay(s, p, r, state, beta, slot, slots, replay_work, queues, prev_q, guides);
            return;
        }
        rays[i].o = f3(r.o);
        if (split && status != Boundary::Ok) {
            bool has_hit = status == Boundary::DeferHit;
            if (has_hit) hits[i] = raw;
            media_idx[reserve_work(queues[MedRayQ])] = has_hit ? i | kMedRayHasHit : i;
            return;
        }
        if (raw.id == LU_INVALID_INDEX) {
            if (p.env_light_idx < p.num_lights) miss_idx[reserve_work(queues[MissQ])] = i;
            return;
        }
        hits[i] = raw;
        classify_hit(s, i, raw.id, queues, simple_idx, complex_idx);
    });
}

__global__ void wf_miss(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfGuide* guides, WfSlot* slots,
                        const WfState* states, const WfRay* rays, Counter* queues, WfReplayWork* replay_work,
                        const uint* miss_idx, const WfLightQ* light_q) {
    for_each_work(queues[MissQ].count, [&](uint i) {
        uint idx = miss_idx[i];
        WfRay ray = rays[idx];
        WfState state = states[ray.slot];
        WfLightQ prev_q = has_local_lights(s) && state.prev_pdf > 0 ? light_q[ray.slot] : WfLightQ{};
        enqueue_sky_or_replay(s, p, unpack_ray(ray), state, f3(state.beta), ray.slot, slots, replay_work, queues,
                              prev_q, guides);
    });
}

// One word per queued shadow, after the fixed visibility grid. The
// transmissive metadata is optional and is never read by the opaque fast path.
__device__ inline uint* vis_shadows(const Scene& s) { return reinterpret_cast<uint*>(s.vis_cells + vis::cell_count); }

__device__ inline void observe_shadow(const Scene& s, const GpuRenderParams& p, uint i, float3 origin, float3 tr) {
    if (vis_pilot(s, p)) vis::observe(s.vis_cells, origin - xyz(p.world_center_radius), vis_shadows(s)[i], tr);
}

__device__ inline void queue_light(const Scene& s, const GpuRenderParams& p, Vertex kind, Ray r, float lambda_nm,
                                   float4 spec_w, float4 spec_pdf, const Hit& h, const Surface& bsdf, float3x3 basis,
                                   float3 beta, Random& rng, uint slot, uint medium, uint hit_idx, WfShadowRay* shadows,
                                   uint* shadow_media, WfShadowMeta* shadow_meta, Counter* queues, WfLightQ& out_q,
                                   uint depth = 0) {
    float pick = random1_at(rng, sobol::bounce(depth, sobol::Ticket));
    vis::Trial trial{};
    Direct light = sample_direct_light(s, p, kind, r, h.p, medium, h, bsdf, basis, pick,
                                       random2_at(rng, sobol::bounce(depth, sobol::Light)), out_q, trial);
    float seps = mnee_origin_eps(h.p);
    if (light.distance <= 2 * seps || light.pdf <= 0 || peak(light.le) <= 0) return;
    bool bent = has_transmissive_shadow(s) && p.num_m06_nodes && kind != Vertex::Volume &&
                s.lights[light.light_idx].type == LIGHT_DIRECTIONAL;
    Evaluation e = {};
    float3 spectral_eval = f3(0);
    bool use_hwss_bsdf = false;
    uint shadow_medium = medium;
    if (is_volume_only(s) || (has_media(s) && kind == Vertex::Volume)) {
        e.pdf = medium_phase(cloud_phase(s.media[medium]), dot(r.d, light.wi));
        e.value = f3(e.pdf);
    } else if (has_sss(s) && kind == Vertex::SubsurfaceExit) {
        e.pdf = max(0.0f, dot(h.ng, light.wi)) / pi;
        e.value = f3(e.pdf);
    } else {
        float3 wi = transpose(basis) * light.wi;
        const bool inward = has_sss(s) && bsdf.m->type == MAT_SUBSURFACE && wi.z * bsdf.wo.z <= 0;
        bool mat_spec = (has_wave_optics(s) && bsdf.m->type == MAT_WAVE_OPTICS) ||
                        (has_dielectric(s) && bsdf.m->type == MAT_ROUGH_DIELECTRIC && bsdf.m->sss_dispersion.w > 1.0f);
        if (inward) {
            if (!bent) return;
        } else if (has_spectral(s) && lambda_nm > 0.0f && mat_spec) {
            float denom = spec_pdf.x + spec_pdf.y + spec_pdf.z + spec_pdf.w;
            if (!(denom > 0.0f)) return;
            float pdf_acc = 0.0f;
            for (uint kw = 0u; kw < 4u; ++kw) {
                float pk = kw == 0u ? spec_pdf.x : (kw == 1u ? spec_pdf.y : (kw == 2u ? spec_pdf.z : spec_pdf.w));
                if (pk <= 0.0f) continue;
                float wk = kw == 0u ? spec_w.x : (kw == 1u ? spec_w.y : (kw == 2u ? spec_w.z : spec_w.w));
                float lam_k = hwss_lambda(lambda_nm, kw);
                Evaluation ek = evaluate(hwss_surface_at(bsdf, lam_k), wi, h.hair_v);
                pdf_acc += pk * ek.pdf;
                if (wk > 0.0f && ek.pdf > 0.0f && peak(ek.value) > 0.0f)
                    spectral_eval += ek.value * wavelength_to_rgb(lam_k) * wk;
            }
            e.pdf = pdf_acc / denom;
            spectral_eval /= denom;
            if (!bent && (e.pdf <= 0.0f || peak(spectral_eval) <= 0.0f)) return;
            use_hwss_bsdf = true;
        } else {
            e = evaluate(bsdf, wi, h.hair_v);
        }
        if (has_media(s) && dot(h.ng, r.d) * dot(h.ng, light.wi) > 0)
            shadow_medium = on_side(p, s.instances[h.id], h.ng, light.wi);
    }
    if (!use_hwss_bsdf && (e.pdf <= 0 || peak(e.value) <= 0)) {
        if (!bent) return;
        e.value = f3(0);
    }
    float weight = light.delta ? 1 : mis(light.pdf, e.pdf);
    float3 eff_beta = beta * hwss_mul(lambda_nm, spec_w, spec_pdf);
    float3 value = (use_hwss_bsdf ? (beta * spectral_eval) : (eff_beta * e.value)) * light.le * (weight / light.pdf);
    Ray shadow = {h.p, light.wi, r.time};
    uint idx = reserve_work(queues[Shadow]);
    shadows[idx] = WfShadowRay{work_ray(shadow, slot), f3(value), light.distance - seps};
    if (vis_pilot(s, p)) {
        float3 response = use_hwss_bsdf ? spectral_eval : e.value * hwss_mul(lambda_nm, spec_w, spec_pdf);
        vis_shadows(s)[idx] = vis::encode(trial, response * light.le * (weight / light.pdf));
    }
    if (has_media(s)) shadow_media[idx] = shadow_medium;
    if (has_transmissive_shadow(s)) {
        uint flags = (light.light_idx & 0xFFFFFFu) | (light.delta ? (1u << 24) : 0u) |
                     (kind == Vertex::SubsurfaceExit ? (1u << 25) : 0u) | (kind == Vertex::Volume ? (1u << 26) : 0u);
        shadow_meta[idx] = WfShadowMeta{f3(eff_beta),
                                        lambda_nm,
                                        f3(light.light_pos),
                                        light.pdf,
                                        f3(light.light_normal),
                                        flags,
                                        f3(light.le),
                                        hit_idx,
                                        f3(h.ng),
                                        medium};
    }
}

__device__ inline void queue_bounce(const GpuRenderParams& p, uint depth, uint slot, Ray r, WfState state, float3 beta,
                                    Random& rng, WfState* states, WfRay* next, Counter* queues) {
    if (!survive(p, depth + 1, rng, state.eta_scale, beta, state.lambda_nm, unpack_packet(state.spec_w),
                 unpack_packet(state.spec_pdf)) ||
        peak(beta) <= 0 || !finite_rgb(beta))
        return;
    state.beta = beta;
    save_rng(&state, rng);
    states[slot] = state;
    next[reserve_work(queues[Active])] = work_ray(r, slot);
}

inline constexpr uint kFacetSalt = 0x27d4eb2fu;
__device__ inline void queue_facets(const Scene& s, const GpuRenderParams& p, const Hit& h, WfState state, float3 beta,
                                    float time, uint slot, uint depth, uint medium, uint hit_idx, WfFacetWork* work,
                                    Counter* queues) {
    if (!has_facet_beams(s) || !p.num_facet_beams || any(h.p < xyz(p.facet_beam_min)) ||
        any(h.p > xyz(p.facet_beam_max)))
        return;
    uint cell = facet_grid_cell(h.p, xyz(p.facet_beam_min), xyz(p.facet_beam_max));
    uint begin = s.facet_grid_offsets[cell], end = s.facet_grid_offsets[cell + 1u];
    if (begin == end) return;
    // Replay the same stride draw in the consumer so its visibility RNG is unchanged.
    Random rng = wf_stage_rng(p, state.hash, depth, kFacetSalt);
    uint stride = facet_stride(end - begin);
    uint first = facet_first(begin, stride, rng);
    uint mask = facet_candidates(s, h.p, h.ng, first, end, stride);
    if (!mask) return;
    work[reserve_work(queues[FacetQ])] =
        WfFacetWork{f3(beta), state.lambda_nm, f3(h.p),       slot, f3(h.ng), hit_idx, medium, time, mask,
                    0u,       state.spec_w,    state.spec_pdf};
}

__global__ void wf_shade(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfGuide* guides, WfSlot* slots,
                         WfState* states, const WfRay* rays, WfRay* next, const WfHit* hits, WfShadowRay* shadows,
                         WfSssWork* walks, WfFacetWork* facet_work, Counter* queues, GpuAdaptiveState* adaptive_state,
                         uint depth, WfReplayWork* replay_work, WfVolState* vol_states, uint* shadow_media,
                         const uint* work_indices, WfFork* forks, WfLightQ* light_q, uint queue_id,
                         WfShadowMeta* shadow_meta, WfRefractAnchor* refract_anchors) {
    for_each_work(queues[queue_id].count, [&](uint i) {
        uint idx = work_indices[i];
        WfHit raw = hits[idx];
        WfRay ray = rays[idx];
        uint slot = ray.slot;
        Ray r = unpack_ray(ray);
        WfState state = states[slot];
        float3 beta = state.beta;
        Hit h = unpack_hit(s, r, raw);
        if (depth == 0 && p.sample_offset == 0 && p.adaptive_epoch == LU_ADAPTIVE_BASE)
            adaptive_state[slots[slot].pixel].tag =
                lu_adaptive_tag(s.instances[h.id].material_idx, h.ng.x, h.ng.y, h.ng.z, h.t);
        float3x3 basis;
        float4 spec_w = unpack_packet(state.spec_w);
        float4 spec_pdf = unpack_packet(state.spec_pdf);
        if (has_spectral(s) && state.lambda_nm < 0) {
            uint mat = s.instances[h.id].material_idx;
            if (mat != LU_INVALID_INDEX && material_is_spectral(s, s.materials[mat])) {
                state.lambda_nm = -state.lambda_nm;
                states[slot].lambda_nm = state.lambda_nm;
            }
        }
        Surface bsdf = shading_surface(s, h, r, max(state.lambda_nm, 0.0f), basis);
        float3 previous =
            (has_media(s) || has_transmissive_shadow(s) || has_local_lights(s)) ? f3(vol_states[slot].previous) : r.o;
        WfLightQ prev_q = has_local_lights(s) && state.prev_pdf > 0 ? light_q[slot] : WfLightQ{};
        uint chain_len = has_transmissive_shadow(s) ? wf_refract_chain(state) : 0u;
        GpuInstance hinst = s.instances[h.id];
        if (has_transmissive_shadow(s) && chain_len > 0u && state.prev_pdf > 0.0f && hinst.light_idx < p.num_lights &&
            dot(h.ng, r.d) < 0) {
            uint lid = hinst.light_idx;
            GpuLight light = s.lights[lid];
            float pdf_sa =
                eval_prev_area_pdf(s, p, prev_q, lid, transform_at(s, hinst, r.time), previous, h.p, h.ng, h.prim);
            float3 d_l = h.p - previous;
            float dist2 = dot(d_l, d_l);
            float cos_l = dist2 > 1e-12f ? abs(dot(h.ng, d_l / sqrt(dist2))) : 0.0f;
            float p_area = (dist2 > 1e-12f && cos_l > 1e-6f) ? (pdf_sa * cos_l / dist2) : 0.0f;
            float3 eff_beta = beta * hwss_mul(state.lambda_nm, spec_w, spec_pdf);
            float3 contrib = eff_beta * intensity(s, light, h.uv);
            if (peak(contrib) > 0.0f && finite_rgb(contrib)) {
                uint flags = (lid & 0xFFFFFFu) | (1u << 25) | ((chain_len & 0xFu) << 26);
                replay_work[reserve_work(queues[ReplayQ])] = WfReplayWork{
                    f3(contrib), p_area, f3(h.p), slot, f3(h.ng), flags, f3(r.o), r.time, f3(r.d), state.lambda_nm};
            }
        } else {
            float3 eff_beta = beta * hwss_mul(state.lambda_nm, spec_w, spec_pdf);
            float3 le = light_emission_mis(s, p, h, bsdf, r, previous, state.prev_pdf, eff_beta, prev_q);
            slots[slot].radiance += le;
            if (p.output_aovs) record_lighting(guides[slot], le);
        }
        if (depth + 1 == p.max_depth || !bsdf.m || bsdf.m->type == MAT_EMISSIVE_ONLY) {
            if (p.output_aovs) record_guide(guides[slot], bsdf, h, -r.d, Bounce::Dead, 0);
            return;
        }
        Random rng = restore_rng(s, p, state, slot);
        uint medium = has_media(s) ? vol_states[slot].medium : LU_INVALID_INDEX;
        WfLightQ next_q = {};
        bool has_next_q = false;
        if (p.num_lights && !bsdf.delta) {
            queue_light(s, p, Vertex::Surface, r, state.lambda_nm, spec_w, spec_pdf, h, bsdf, basis, beta, rng, slot,
                        medium, idx, shadows, shadow_media, shadow_meta, queues, next_q, depth + 1);
            has_next_q = true;
            queue_facets(s, p, h, state, beta, r.time, slot, depth, medium, idx, facet_work, queues);
        }
        // The prefix slot remains immutable for pending light, replay and manifold work.
        float reflectance = 0, haze = 0;
        if (slot < p.fork_stride) {
            if (has_dielectric(s) && lu_split_glass(p.fork_policy, depth, bsdf.m->type, bsdf.m->sss_dispersion.w))
                reflectance = fresnel(bsdf, abs(bsdf.wo.z)).probability;
            if (has_wave_optics(s) && lu_split_film(bsdf.m->type, bsdf.m->k_extra.z)) haze = bsdf.m->k_extra.z;
        }
        const bool fork = lu_fork_event(reflectance, haze > 0, 0) != ForkEvent::Ordinary;
        if (fork) {
            const float coin = random1_at(rng, sobol::bounce(depth + 1, sobol::Guide));
            const bool second = haze > 0 ? coin < haze : coin >= reflectance;
            forks[slot].guide = lu_child_slot(slot, p.fork_stride, uint(second));
        }
        for (uint j = 0; j < (fork ? 2u : 1u); ++j) {
            const uint target = fork ? lu_child_slot(slot, p.fork_stride, j) : slot;
            const ForkEvent proposal = lu_fork_event(reflectance, haze > 0, j);
            Random stream = j ? fork_rng(rng, p) : rng;
            WfState child = state;
            child.hash = stream.pixel;
            float3 throughput = beta;
            float4 w = spec_w, pdf = spec_pdf;
            uint chain = chain_len;
            float weight = 0;
            if (fork) {
                slots[target] = WfSlot{f3(0), slots[slot].pixel};
                if (p.output_aovs) {
                    WfGuide g = guides[slot];
                    g.diffuse = g.caustic = g.transmission = {};
                    g.specular = g.volume = g.emission = {};
                    guides[target] = g;
                }
                if (has_transmissive_shadow(s) && chain) refract_anchors[target] = refract_anchors[slot];
                if (has_local_lights(s)) light_q[target] = prev_q;
            }
            float3 wi;
            float sample_pdf = 0.0f;
            Bounce event =
                scatter_surface(s, bsdf, h, r, basis, stream, depth + 1, throughput, sample_pdf, child.eta_scale,
                                child.lambda_nm, w, pdf, wi, proposal, fork ? &weight : nullptr);
            if (fork) forks[slot].weight[j] = weight;
            if (p.output_aovs) record_guide(guides[target], bsdf, h, -r.d, event, sample_pdf);
            if (event == Bounce::Dead) continue;
            child.spec_w = pack_packet(w);
            child.spec_pdf = pack_packet(pdf);
            if (has_spectral(s) && child.lambda_nm > 0.0f) {
                states[target].lambda_nm = child.lambda_nm;
                states[target].spec_w = child.spec_w;
                states[target].spec_pdf = child.spec_pdf;
            }
            Ray continuation = {h.p, wi, r.time};
            if (has_sss(s) && event == Bounce::Inward) {
                WalkMedium m = walk_medium(bsdf);
                child.beta = throughput;
                save_rng(&child, stream);
                states[target] = child;
                walks[reserve_work(queues[Walk])] =
                    WfSssWork{work_ray(continuation, target), f3(m.sigma_t), h.id, f3(m.alpha), m.g};
                continue;
            }
            bool preserve_prev = false;
            if (event == Bounce::Transmit) {
                uint inst_flags = hinst.flags;
                if (has_transmissive_shadow(s) && (inst_flags & LU_INSTANCE_THIN_GLASS) != 0u && dot(wi, r.d) > 0.99f) {
                    preserve_prev = true;
                } else if (has_transmissive_shadow(s) && (inst_flags & LU_INSTANCE_REFRACTIVE_CASTER) != 0u &&
                           !wf_prev_volume(child) && child.prev_pdf > 0.0f && chain < kMneeMaxChain) {
                    if (chain == 0u) {
                        refract_anchors[target] =
                            WfRefractAnchor{f3(previous), child.prev_pdf, f3(h.p), h.id, medium, 0u, 0u, 0u};
                    }
                    ++chain;
                    preserve_prev = true;
                } else {
                    child.prev_pdf = sample_pdf;
                    chain = 0u;
                }
            } else {
                child.prev_pdf = sample_pdf;
                chain = 0u;
            }
            if (has_transmissive_shadow(s)) wf_set_refract_flags(child, chain, preserve_prev && wf_prev_volume(child));
            if (has_media(s) || has_transmissive_shadow(s) || has_local_lights(s)) {
                uint next_med = (has_media(s) && event == Bounce::Transmit) ? on_side(p, hinst, h.ng, wi) : medium;
                float3 next_prev = preserve_prev ? previous : h.p;
                vol_states[target] = WfVolState{f3(next_prev), next_med};
            }
            if (has_local_lights(s) && !preserve_prev && has_next_q) light_q[target] = next_q;
            queue_bounce(p, depth, target, continuation, child, throughput, stream, states, next, queues);
        }
        if (fork && p.output_aovs) {
            // The outstanding NEE shadow is an interface highlight, not light in the transmitted interior.
            bool glossy = lu_aov_glossy(bsdf.m->type, sq(bsdf.m->k_extra.w), bsdf.delta, bsdf.metallic);
            guides[slot].path = lu_aov_scatter(guides[slot].path, glossy, false);
        }
    });
}

__global__ void wf_vol_shade(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfState* states, WfRay* next,
                             WfShadowRay* shadows, Counter* queues, uint depth, WfVolState* vol_states,
                             const WfRay* vol_work, uint* shadow_media, WfLightQ* light_q, WfShadowMeta* shadow_meta) {
    for_each_work(queues[VolWork].count, [&](uint i) {
        WfRay ray = vol_work[i];
        uint slot = ray.slot;
        Ray r = unpack_ray(ray);
        WfState state = states[slot];
        uint medium = vol_states[slot].medium;
        float3 beta = state.beta;
        Random rng = restore_rng(s, p, state, slot);
        Hit h = {};
        h.p = r.o;
        if (p.num_lights) {
            WfLightQ next_q = {};
            queue_light(s, p, Vertex::Volume, r, state.lambda_nm, unpack_packet(state.spec_w),
                        unpack_packet(state.spec_pdf), h, Surface{}, float3x3(1), beta, rng, slot, medium,
                        LU_INVALID_INDEX, shadows, shadow_media, shadow_meta, queues, next_q, depth + 1);
            if (has_local_lights(s)) light_q[slot] = next_q;
        }
        CloudPhase phase_fn = cloud_phase(s.media[medium]);
        float3 wi = sample_medium_phase(r.d, phase_fn, random2_at(rng, sobol::bounce(depth + 1, sobol::Scatter)));
        state.prev_pdf = medium_phase(phase_fn, dot(r.d, wi));
        if (has_transmissive_shadow(s)) wf_set_refract_flags(state, 0u, true);
        vol_states[slot].previous = f3(r.o);
        queue_bounce(p, depth, slot, {r.o, wi, r.time}, state, beta, rng, states, next, queues);
    });
}

__global__ void wf_sss_step(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfState* states, WfRay* next,
                            WfShadowRay* shadows, const WfSssWork* walks, WfSssWork* remaining, Counter* queues,
                            uint depth, uint2 sss_args, WfVolState* vol_states, uint* shadow_media,
                            WfShadowMeta* shadow_meta, WfLightQ* light_q, WfFacetWork* facet_work) {
    for_each_work(queues[Walk].count, [&](uint i) {
        WfSssWork walk = walks[i];
        uint slot = walk.ray.slot;
        Ray r = unpack_ray(walk.ray);
        WfState state = states[slot];
        Random rng = restore_rng(s, p, state, slot);
        float3 beta = state.beta;
        Hit h = {};
        h.id = walk.id;
        WalkMedium medium = {walk.sigma_t, walk.alpha, walk.g};
        WalkResult result = subsurface_walk(s, r, h, medium, rng, beta, sss_args.x != 0, sss_args.y);
        if (result == WalkResult::Exit) {
            uint ext_med = has_media(s) ? on_side(p, s.instances[h.id], h.ng, h.ng) : LU_INVALID_INDEX;
            if (p.num_lights) {
                WfLightQ next_q = {};
                queue_light(s, p, Vertex::SubsurfaceExit, r, state.lambda_nm, unpack_packet(state.spec_w),
                            unpack_packet(state.spec_pdf), h, Surface{}, float3x3(1), beta, rng, slot, ext_med,
                            LU_INVALID_INDEX, shadows, shadow_media, shadow_meta, queues, next_q);
                if (has_local_lights(s)) light_q[slot] = next_q;
                queue_facets(s, p, h, state, beta, r.time, slot, depth, ext_med, LU_INVALID_INDEX, facet_work, queues);
            }
            if (has_transmissive_shadow(s)) wf_set_refract_flags(state, 0u, false);
            if (has_media(s) || has_transmissive_shadow(s) || has_local_lights(s))
                vol_states[slot] = WfVolState{f3(h.p), ext_med};
            float3 wi = exit_direction(h.ng, rng, state.prev_pdf);
            queue_bounce(p, depth, slot, {h.p, wi, r.time}, state, beta, rng, states, next, queues);
        } else if (result == WalkResult::Inside) {
            state.beta = beta;
            save_rng(&state, rng);
            states[slot] = state;
            walk.ray = work_ray(r, slot);
            remaining[reserve_work(queues[Walk])] = walk;
        }
    });
}

__global__ void wf_shadow(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfSlot* slots, WfGuide* guides,
                          const WfState* states, const WfRay* rays, const WfHit* hits, const WfShadowRay* shadows,
                          uint* media_idx, Counter* queues, uint depth, const uint* shadow_media, WfManifoldPath* paths,
                          const WfShadowMeta* shadow_meta, WfManifoldWork* manifold_work, TraversalPass pass) {
    const bool deferred = pass == TraversalPass::Deferred;
    const bool split = pass == TraversalPass::Primary;
    for_each_work(queues[deferred ? MedShadowQ : Shadow].count, [&](uint tid) {
        uint i = deferred ? media_idx[tid] : tid;
        uint shadow_med = has_media(s) ? shadow_media[i] : LU_INVALID_INDEX;
        if (split && has_media(s) && is_hetero_medium(s, shadow_med)) {
            media_idx[reserve_work(queues[MedShadowQ])] = i;
            return;
        }
        WfShadowRay shadow = shadows[i];
        if (!has_media(s) && !has_alpha_mask(s) && !has_transmissive_shadow(s)) {
            if (!occluded_opaque(s, unpack_ray(shadow.ray), shadow.end, mnee_origin_eps(f3(shadow.ray.o)))) {
                observe_shadow(s, p, i, f3(shadow.ray.o), f3(1));
                slots[shadow.ray.slot].radiance += f3(shadow.value);
                if (p.output_aovs) record_lighting(guides[shadow.ray.slot], f3(shadow.value));
            }
            return;
        }
        Ray r = unpack_ray(shadow.ray);
        float lo = mnee_origin_eps(r.o);
        uint slot = shadow.ray.slot;
        Random rng = {};
        if (deferred || is_volume_only(s) || has_alpha_mask(s))
            rng = wf_stage_rng(p, states[slot].hash, depth, 0x517cc1b7u, p.sampler_kind);
        uint caster_idx = LU_INVALID_INDEX;
        float3 caster_hit_pos = f3(0);
        float3 tr = f3(1);
        if (deferred || is_volume_only(s)) {
            float lambda_nm = has_transmissive_shadow(s) ? shadow_meta[i].lambda_nm : 0.0f;
            tr = visibility(s, p, r, shadow.end, shadow_med, lambda_nm, rng, caster_idx, caster_hit_pos, lo);
        } else {
            // Keep the original shadow and salted RNG replayable until visibility is resolved.
            float end = shadow.end;
            while (end > lo) {
                WfHit raw = closest_raw(s, r, end, rng, lo);
                if (raw.id != LU_INVALID_INDEX) {
                    uint flags = s.instances[raw.id].flags;
                    if (split && has_transmissive_shadow(s) && (flags & LU_INSTANCE_THIN_GLASS)) {
                        media_idx[reserve_work(queues[MedShadowQ])] = i;
                        return;
                    }
                    if (!has_media(s) || !(flags & LU_INSTANCE_MEDIUM_BOUNDARY)) {
                        if (has_transmissive_shadow(s) && (flags & LU_INSTANCE_REFRACTIVE_CASTER)) {
                            caster_idx = raw.id;
                            caster_hit_pos = r.o + r.d * raw.t;
                        }
                        tr = f3(0);
                        break;
                    }
                }
                if (!has_media(s)) break;
                float3 unused = f3(0);
                medium_segment(s, shadow_med, r, raw.t, true, rng, tr, unused);
                if (raw.id == LU_INVALID_INDEX || peak(tr) <= 0 || !finite_rgb(tr)) break;
                Boundary status = cross_boundary_lean(s, split, p, raw, r, shadow_med);
                if (status == Boundary::Dead) {
                    tr = f3(0);
                    break;
                }
                if (split && status != Boundary::Ok) {
                    media_idx[reserve_work(queues[MedShadowQ])] = i;
                    return;
                }
                end -= raw.t;
                lo = mnee_origin_eps(r.o);
            }
        }
        if (peak(tr) > 0) {
            observe_shadow(s, p, i, f3(shadow.ray.o), tr);
            slots[slot].radiance += f3(shadow.value) * tr;
            if (p.output_aovs) record_lighting(guides[slot], f3(shadow.value) * tr);
        }
        if (has_transmissive_shadow(s) && (caster_idx != LU_INVALID_INDEX || p.num_m06_nodes)) {
            uint flags = shadow_meta[i].light_idx_flags;
            bool is_volume = (flags & (1u << 26)) != 0u;
            uint light_idx = flags & 0xFFFFFFu;
            if (!is_volume && light_idx < p.num_lights) {
                GpuLight l = s.lights[light_idx];
                bool bent = p.num_m06_nodes && l.type == LIGHT_DIRECTIONAL;
                if (!bent && (caster_idx == LU_INVALID_INDEX ||
                              (has_facet_beams(s) && l.type == LIGHT_DIRECTIONAL &&
                               (s.instances[caster_idx].flags & LU_INSTANCE_FACET_CASTER) != 0u)))
                    return;
                bool is_delta = (flags & (1u << 24)) != 0u;
                bool is_area = (l.type == LIGHT_AREA_RECT || l.type == LIGHT_AREA_SPHERE || l.type == LIGHT_AREA_MESH);
                if (!is_delta && !is_area && !(l.type == LIGHT_PHYSICAL_SKY && in_sun(l, f3(shadow.ray.d)))) return;
                uint mi = reserve_work(queues[ManifoldQ]);
                // Shadow dispatches are ordered, with at most one shadow per slot per dispatch.
                uint tail = paths[slot].tail;
                if (tail) manifold_work[tail - 1u].next = mi + 1u;
                paths[slot].tail = mi + 1u;
                WfShadowMeta meta = shadow_meta[i];
                bool is_sss = (flags & (1u << 25)) != 0u || meta.hit_idx == LU_INVALID_INDEX;
                WfRay sray = is_sss ? shadow.ray : rays[meta.hit_idx];
                WfHit source_hit = is_sss ? WfHit{LU_INVALID_INDEX, 0u, 0.0f, f2(0)} : hits[meta.hit_idx];
                manifold_work[mi] = WfManifoldWork{shadow,     meta,  sray,       source_hit, f3(caster_hit_pos),
                                                   caster_idx, depth, tail == 0u, 0u};
            }
        }
    });
}

// Keep one event and one reduction link, even when both estimators contribute.
struct WfM06Work {
    uint event, first;
};
struct WfM06Leaf {
    uint event, node, next;
    m06::Solutions roots;
};
static_assert(sizeof(WfM06Leaf) == 88 && sizeof(WfM06Work) == 8, "M06 queue layout mismatch");

__device__ inline float3 m06_receiver_front(const Scene& s, const WfManifoldWork& work) {
    if ((work.meta.light_idx_flags & (1u << 25)) || work.src_hit.id == LU_INVALID_INDEX) return f3(0);
    const GpuInstance& inst = s.instances[work.src_hit.id];
    if (inst.material_idx == LU_INVALID_INDEX) return f3(0);
    const GpuMaterial& m = s.materials[inst.material_idx];
    if (!(m.type == MAT_DIFFUSE || m.type == MAT_CONDUCTOR || m.type == MAT_ROUGH_CONDUCTOR ||
          m.type == MAT_MICROGRAIN || m.type == MAT_PRINCIPLED || (m.type == MAT_FABRIC && m.k_extra.y <= 0)))
        return f3(0);
    // evaluate() tests the shading hemisphere. A smooth or mapped normal can admit directions below ng.
    WfHit h = work.src_hit;
    float3 n = work.meta.exit_ng;
    if (has_tangent_work(s) && inst.normal_tex_idx != LU_INVALID_INDEX && inst.normal_strength > 0) {
        n = unpack_hit(s, unpack_ray(work.src_ray), h).basis[2];
    } else if (inst.shape_type == SHAPE_TRIANGLE_MESH) {
        GpuTriangle tri = s.triangles[s.offsets[h.id].x + h.prim];
        float2 uv = f2(h.uv.x, h.uv.y);
        float3 v = xyz(s.vertices[tri.i0].normal_v) * (1 - uv.x - uv.y) + xyz(s.vertices[tri.i1].normal_v) * uv.x +
                   xyz(s.vertices[tri.i2].normal_v) * uv.y;
        if (dot(v, v) > 1e-20f) {
            float3 ns = unit(transpose(transform_at(s, inst, work.src_ray.time).inverse) * unit(v));
            n = dot(ns, n) < 0 ? -ns : ns;
        }
    }
    return dot(n, -f3(work.src_ray.d)) >= 0 ? n : -n;
}

// Keep receiver reconstruction and the stackless BVH walk off root misses. One index per event,
// even if several sheets overlap; classify visits all of them in the original order.
__global__ void wf_manifold_route(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, uint* sms_indices,
                                  Counter* queues, uint* m06_cand, WfManifoldWork* events) {
    for_each_work(queues[ManifoldQ].count, [&](uint i) {
        WfManifoldWork& work = events[i];
        work.shadow.value = f3(0);
        uint caster = work.caster_idx;
        bool directional = s.lights[work.meta.light_idx_flags & 0xFFFFFFu].type == LIGHT_DIRECTIONAL;
        bool sms = caster != LU_INVALID_INDEX &&
                   !(has_facet_beams(s) && directional && (s.instances[caster].flags & LU_INSTANCE_FACET_CASTER));
        if (sms) sms_indices[reserve_work(queues[SmsQ])] = i;
        if (!directional) return;

        float3 x = work.shadow.ray.o, D = work.shadow.ray.d;
        for (uint j = 0; j < p.num_m06_nodes; j = s.m06_nodes[j].end) {
            GpuM06Node root = s.m06_nodes[j];
            GpuInstance inst = s.instances[root.instance_idx];
            Transform xf = transform_at(s, inst, work.shadow.ray.time);
            float ior = mnee_dielectric_ior(s.materials[inst.material_idx], work.meta.lambda_nm);
            float3 center = xf.offset + xf.linear * xyz(root.ball) - x;
            if (m06_cone(m06_traversal(xf, D, ior), root, center, 0)) {
                m06_cand[reserve_work(queues[M06CandQ])] = i;
                break;
            }
        }
    });
}

__global__ void wf_manifold_classify(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfM06Work* sheets,
                                     Counter* queues, uint capacity, WfM06Leaf* leaves, uint* serial,
                                     const uint* m06_cand, const WfManifoldWork* events) {
    for_each_work(queues[M06CandQ].count, [&](uint lane) {
        uint i = m06_cand[lane];
        const WfManifoldWork& work = events[i];
        float3 front = m06_receiver_front(s, work);
        uint first = LU_INVALID_INDEX, last = LU_INVALID_INDEX;
        float3 x = work.shadow.ray.o, D = work.shadow.ray.d;
        for (uint j = 0; j < p.num_m06_nodes;) {
            GpuM06Node root = s.m06_nodes[j];
            GpuInstance inst = s.instances[root.instance_idx];
            Transform xf = transform_at(s, inst, work.shadow.ray.time);
            float ior = mnee_dielectric_ior(s.materials[inst.material_idx], work.meta.lambda_nm);
            M06Traversal query = m06_traversal(xf, D, ior);
            query.front = f4(front, length(query.L * front));
            GpuM06Node node;
            while (m06_next(s, xf, root.end, j, x, query, 0, node)) {
                if (!m06_patch(s, node, xf, x, D, ior).possible(D)) continue;
                uint leaf = reserve_work(queues[LeafQ]);
                if (leaf >= capacity) {
                    // Discard the partial list and solve this whole event serially. No truncation.
                    serial[reserve_work(queues[SerialM06Q])] = i;
                    return;
                }
                if (last == LU_INVALID_INDEX)
                    first = leaf;
                else
                    leaves[last].next = leaf;
                last = leaf;
                leaves[leaf].event = i;
                leaves[leaf].node = j - 1;
                leaves[leaf].next = LU_INVALID_INDEX;
            }
        }
        if (first != LU_INVALID_INDEX) sheets[reserve_work(queues[M06Q])] = WfM06Work{i, first};
    });
}

__device__ inline M06Leaf sheet_patch(const Scene& s, const WfManifoldWork& work, GpuM06Node node) {
    GpuInstance inst = s.instances[node.instance_idx];
    Transform xf = transform_at(s, inst, work.shadow.ray.time);
    float ior = mnee_dielectric_ior(s.materials[inst.material_idx], work.meta.lambda_nm);
    return m06_patch(s, node, xf, work.shadow.ray.o, work.shadow.ray.d, ior);
}

__global__ void wf_manifold_roots(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, const Counter* queues,
                                  WfM06Leaf* leaves, uint capacity, const WfManifoldWork* events) {
    for_each_work(min(queues[LeafQ].count, capacity), [&](uint i) {
        const WfManifoldWork& work = events[leaves[i].event];
        float3 area = f3(0);
        if (work.depth == 0 && !(work.meta.light_idx_flags & (1u << 25)) && p04_camera(s, p) &&
            p04_receiver(s, work.src_hit.id)) {
            area = m06::pixel_area(p04_film(s.camera[0], f2(0)), work.shadow.ray.o, work.meta.exit_ng);
        }
        M06Leaf leaf = sheet_patch(s, work, s.m06_nodes[leaves[i].node]);
        leaves[i].roots = leaf.solve(work.shadow.ray.d, area);
    });
}

__device__ inline Direct wf_manifold_light(const WfManifoldWork& event) {
    const WfShadowRay& shadow = event.shadow;
    const WfShadowMeta& meta = event.meta;
    return {f3(shadow.ray.d),
            f3(meta.light_le),
            shadow.end + mnee_origin_eps(shadow.ray.o),
            meta.light_pdf,
            (meta.light_idx_flags & (1u << 24)) != 0u,
            f3(meta.light_pos),
            f3(meta.light_normal),
            meta.light_idx_flags & 0xFFFFFFu};
}

struct ManifoldReceiver {
    Ray ray;
    Hit hit;
    Surface bsdf;
    float3x3 basis;
    uint sss_exit;
};

__device__ inline ManifoldReceiver wf_manifold_receiver(const Scene& s, const WfManifoldWork& event) {
    ManifoldReceiver r = {};
    r.sss_exit = (event.meta.light_idx_flags & (1u << 25)) != 0u;
    if (r.sss_exit || event.meta.hit_idx == LU_INVALID_INDEX) {
        r.ray = unpack_ray(event.shadow.ray);
        r.hit.p = r.ray.o;
        r.hit.ng = event.meta.exit_ng;
        r.basis = float3x3(1);
    } else {
        r.ray = unpack_ray(event.src_ray);
        r.hit = unpack_hit(s, r.ray, event.src_hit);
        r.bsdf = shading_surface(s, r.hit, r.ray, max(event.meta.lambda_nm, 0.0f), r.basis);
    }
    return r;
}

// Bernoulli forks independent PCG streams from the event state and trial number.
struct alignas(16) WfSmsTrial {
    MneeTrial trial;
    uint event;
    uint64_t state, inc;
};
static_assert(sizeof(WfSmsTrial) == 64 && alignof(WfSmsTrial) == 16, "SMS trial queue layout mismatch");

__global__ void wf_manifold_sms(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, const WfState* states,
                                const uint* sms, Counter* queues, WfSmsTrial* trials, WfManifoldWork* events) {
    for_each_work(queues[p.num_m06_nodes ? SmsQ : ManifoldQ].count, [&](uint i) {
        // Without sheets, every event in the retained batch already needs SMS.
        uint index = p.num_m06_nodes ? sms[i] : i;
        WfManifoldWork& event = events[index];
        Random rng = wf_stage_rng(p, states[event.shadow.ray.slot].hash, event.depth, 0x6c8e9cf5u);
        // Keep the receiver BSDF and textures out of the Newton solve and all failed seeds.
        MneeSeed seed;
        Direct light = wf_manifold_light(event);
        if (!mnee_sample_chain(s, p, event.shadow.ray.o, event.shadow.ray.time, event.meta.lambda_nm, light,
                               event.caster_idx, event.hit_pos, rng, seed)) {
            event.shadow.value = f3(0);
            return;
        }
        ManifoldReceiver r = wf_manifold_receiver(s, event);
        MneeTrial trial = {};
        float3 c = eval_mnee_seed(s, p, r.hit, r.ray, event.shadow.ray.o, event.meta.medium, event.meta.lambda_nm,
                                  r.sss_exit, r.bsdf, r.basis, light, event.caster_idx, seed, rng, trial);
        event.shadow.value = f3(c);
        if (trial.k) trials[reserve_work(queues[SmsTrialQ])] = WfSmsTrial{trial, index, rng.state, rng.inc};
    });
}

// One warp owns an event until the first match, roulette stop, or trial limit.
// Continuing in the same warp preserves the trial streams without a second queue.
__global__ void wf_manifold_sms_bernoulli(LU_GRID_CONST Scene s, const WfSmsTrial* input, const Counter* queues,
                                          WfManifoldWork* events) {
    constexpr uint simd_width = 32;
    const uint lane = threadIdx.x & 31u;
    const uint warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint total_warps = (gridDim.x * blockDim.x) >> 5;
    for (uint tg = warp_id; tg < queues[SmsTrialQ].count; tg += total_warps) {
        WfSmsTrial w = input[tg];
        WfManifoldWork& event = events[w.event];
        for (uint trial_base = 0; trial_base < kMneeTrialLimit; trial_base += simd_width) {
            uint trial = trial_base + lane;
            uint64_t seed_t = w.state ^ (uint64_t(trial + 1u) * 0x9e3779b97f4a7c15ul);
            uint64_t inc_t = (w.inc ^ (uint64_t(trial + 1u) * 0xbf58476d1ce4e5b9ul)) | 1ul;
            Random rng = {0ul, inc_t, 0, 0, 0, SAMPLER_INDEPENDENT, 0, 0, nullptr, nullptr, false};
            pcg(rng);
            rng.state += seed_t;
            pcg(rng);
            float2 u_seed = random2(rng);
            float u_rr = random1(rng);
            bool rr_stop = (trial >= 4u) && (trial < kMneeTrialLimit) && (u_rr >= 0.78f);
            uint first_rr = warp_min(rr_stop ? lane : simd_width);
            bool matched = false;
            if (lane <= first_rr && trial < kMneeTrialLimit) {
                Direct light = wf_manifold_light(event);
                auto bound = s.instances[event.caster_idx].bound;
                bool is_infinite = s.lights[light.light_idx].type == LIGHT_DIRECTIONAL;
                float3 x0 = event.shadow.ray.o;
                float3 td = mnee_sample_seed_dir(x0, xyz(bound), bound.w, event.hit_pos, light.wi, u_seed);
                MneeVertex chain[kMneeMaxChain];
                uint k = 0u;
                float det = 0.0f;
                // Per-lane trials have private RNG streams: a different chain length can never match.
                matched =
                    mnee_solve_seed<false>(s, x0, td, event.shadow.ray.time, event.meta.lambda_nm, light, is_infinite,
                                           false, event.caster_idx, rng, chain, nullptr, k, det, w.trial.k) &&
                    length(chain[0].p - w.trial.star_p0) < w.trial.match_tol &&
                    length(chain[k - 1u].p - w.trial.star_pk) < w.trial.match_tol;
            }
            uint first_match = warp_min(matched ? lane : simd_width);
            // Only lanes through first_rr can match. A match wins the tie; a failed stop counts.
            uint count = min(first_match, min(first_rr + 1u, kMneeTrialLimit - trial_base));
            if (lane == 0u) {
                for (uint j = 0u; j < count; ++j) {
                    w.trial.inv_prob += w.trial.weight;
                    if (trial_base + j >= 4u) w.trial.weight /= 0.78f;
                }
            }
            if (first_match < simd_width || first_rr < simd_width) break;
        }
        if (lane == 0u) event.shadow.value = f3(mnee_weight(event.shadow.value, w.trial.inv_prob));
    }
}

template <bool serial>
__device__ inline void solve_m06(const Scene& s, const GpuRenderParams& p, const WfState* states, WfManifoldWork& event,
                                 const WfM06Leaf* leaves, uint first) {
    uint slot = event.shadow.ray.slot;
    float3 x = event.shadow.ray.o;
    const WfShadowMeta& meta = event.meta;
    Direct light = wf_manifold_light(event);
    ManifoldReceiver r = wf_manifold_receiver(s, event);
    // The sheet estimator owns the same independent stream whether staged or retraversed on overflow.
    Random rng = wf_stage_rng(p, states[slot].hash, event.depth, 0x9e3779b9u);
    float3 sheet;
    if (serial) {
        sheet = eval_m06(s, p, r.hit, r.ray, x, meta.medium, meta.lambda_nm, r.sss_exit, r.bsdf, r.basis, light, rng,
                         event.depth == 0);
    } else {
        // Consume roots in BVH and solver order, including for stochastic visibility.
        float3 sum = f3(0);
        for (uint j = first; j != LU_INVALID_INDEX; j = leaves[j].next) {
            if (!leaves[j].roots.count) continue;
            GpuM06Node node = s.m06_nodes[leaves[j].node];
            M06Leaf leaf = sheet_patch(s, event, node);
            accumulate_m06(s, p, r.hit, r.ray, x, meta.medium, meta.lambda_nm, r.sss_exit, r.bsdf, r.basis, light.wi,
                           rng, node, leaf, &leaves[j].roots, sum);
        }
        sheet = sum * (light.le / light.pdf);
    }
    event.shadow.value = f3(f3(event.shadow.value) + sheet);
}

__global__ void wf_manifold_m06(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, const WfState* states,
                                const WfM06Work* sheets, const Counter* queues, const WfM06Leaf* leaves,
                                WfManifoldWork* events) {
    for_each_work(queues[M06Q].count, [&](uint i) {
        WfM06Work w = sheets[i];
        // Empty root lists are common; do not reconstruct and texture a receiver for them.
        while (!leaves[w.first].roots.count) {
            w.first = leaves[w.first].next;
            if (w.first == LU_INVALID_INDEX) return;
        }
        solve_m06<false>(s, p, states, events[w.event], leaves, w.first);
    });
}

__global__ void wf_manifold_m06_serial(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, const WfState* states,
                                       const Counter* queues, const uint* serial, WfManifoldWork* events) {
    for_each_work(queues[SerialM06Q].count,
                  [&](uint i) { solve_m06<true>(s, p, states, events[serial[i]], nullptr, 0); });
}

// One writer per slot. Accumulate in bounce order independent of SIMD scheduling and batch size.
__global__ void wf_manifold_reduce(const Counter* queues, WfManifoldPath* paths, const WfManifoldWork* manifold_work) {
    for_each_work(queues[ManifoldQ].count, [&](uint i) {
        if (!manifold_work[i].first) return;
        uint slot = manifold_work[i].shadow.ray.slot;
        float3 sum = f3(paths[slot].sum);
        uint index = i + 1u;
        while (index) {
            const WfManifoldWork& work = manifold_work[index - 1u];
            float3 contrib = f3(work.meta.beta) * f3(work.shadow.value);
            sum += peak(contrib) > 0.0f && finite_rgb(contrib) ? contrib : f3(0);
            index = work.next;
        }
        paths[slot] = WfManifoldPath{f3(sum), 0u};
    });
}

// Compacted M04 Flat-Faceted TIR Beam kernel: executes ONLY inside the union AABB of flat-faceted gems.
__global__ void wf_facet_beams(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfSlot* slots, WfGuide* guides,
                               const WfState* states, const WfRay* rays, const WfHit* hits,
                               const WfFacetWork* facet_work, const Counter* queues, uint depth) {
    const uint lanes = facet_lanes(s);
    for_each_work(queues[FacetQ].count * lanes, [&](uint tid) {
        uint i = tid / lanes, lane = tid % lanes;
        WfFacetWork w = facet_work[i];
        uint slot = w.slot;
        bool is_sss_exit = w.hit_idx == LU_INVALID_INDEX;
        Ray r = {f3(w.p), f3(0, 1, 0), w.time};
        Hit h = {};
        Surface bsdf = {};
        float3x3 basis = float3x3(1);
        if (is_sss_exit) {
            h.p = f3(w.p);
            h.ng = f3(w.exit_ng);
        } else {
            r = unpack_ray(rays[w.hit_idx]);
            h = unpack_hit(s, r, hits[w.hit_idx]);
            bsdf = shading_surface(s, h, r, max(w.lambda_nm, 0.0f), basis);
        }
        Random rng = wf_stage_rng(p, states[slot].hash, depth, kFacetSalt);
        float3 c =
            eval_facet_beams(s, p, h, r, f3(w.p), w.medium, w.lambda_nm, unpack_packet(w.spec_w),
                             unpack_packet(w.spec_pdf), is_sss_exit, bsdf, basis, rng, w.candidates, lane, lanes);
        if (!lane && peak(c) > 0.0f && finite_rgb(c)) {
            slots[slot].radiance += f3(w.beta) * c;
            if (p.output_aovs) guides[slot].caustic += f3(w.beta) * c;
        }
    });
}

// Compacted M01 Paired-Seed Companion Replay kernel: executes ONLY on rare refractive hits to finite sun/area lights.
__global__ void wf_manifold_replay(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, WfGuide* guides,
                                   WfSlot* slots, const WfState* states, const Counter* queues, uint depth,
                                   const WfReplayWork* replay_work, const WfRefractAnchor* refract_anchors) {
    for_each_work(queues[ReplayQ].count, [&](uint i) {
        WfReplayWork rw = replay_work[i];
        WfRefractAnchor ra = refract_anchors[rw.slot];
        RefractAnchor anchor = {f3(ra.x0), f3(ra.p1), ra.q_c, ra.caster_idx, ra.medium};
        uint flags = rw.light_idx_flags;
        uint light_idx = flags & 0xFFFFFFu;
        bool is_infinite = (flags & (1u << 24)) != 0u;
        bool is_area = (flags & (1u << 25)) != 0u;
        uint chain_len = (flags >> 26) & 0xFu;
        Random rng = wf_stage_rng(p, states[rw.slot].hash, depth, 0x165667b1u);
        float w_c = mnee_paired_seed_pt_mis(s, p, anchor, f3(rw.last_p), light_idx, f3(rw.hit_pos), f3(rw.hit_normal),
                                            f3(rw.ray_dir), rw.p_y, is_infinite, is_area, rw.time, rw.lambda_nm,
                                            chain_len, rng);
        slots[rw.slot].radiance += f3(rw.contrib) * w_c;
        if (p.output_aovs) guides[rw.slot].caustic += f3(rw.contrib) * w_c;
    });
}

__global__ void wf_accumulate(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, float4* beauty, float4* albedo,
                              float4* normal, const WfGuide* guides, GpuSplitAov* split, const WfSlot* slots,
                              const WfState* states, const WfFork* forks, GpuAdaptiveState* adaptive_state,
                              const WfManifoldPath* paths, uint count) {
    for_each_work(count, [&](uint i) {
        WfSlot slot = slots[i];
        float3 manifold = has_transmissive_shadow(s) ? f3(paths[i].sum) : f3(0);
        WfFork fork = p.fork_stride ? forks[i] : WfFork{};
        float3 rad = slot.radiance;
        if (fork.guide) {
            for (uint j = 0; j < 2; ++j) {
                uint child = lu_child_slot(i, p.fork_stride, j);
                rad += f3(slots[child].radiance) * fork.weight[j];
                if (has_transmissive_shadow(s)) manifold += f3(paths[child].sum) * fork.weight[j];
            }
        }
        rad += manifold;
        float scale = sample_scale(p, rad, states[i].lambda_nm, unpack_packet(states[i].spec_w),
                                   unpack_packet(states[i].spec_pdf));
        float3 sample = finite_rgb(rad) ? rad * scale : f3(0);
        if (p.output_aovs) {
            WfGuide g = guides[fork.guide ? fork.guide : i];
            GpuSplitAov passes = p.sample_offset ? split[slot.pixel] : GpuSplitAov{};
            // Guide moments span both epochs, unlike the separately weighted radiance sums.
            if (!p.sample_offset && p.adaptive_epoch == LU_ADAPTIVE_REFINEMENT) {
                passes.first_albedo = split[slot.pixel].first_albedo;
                passes.first_normal = split[slot.pixel].first_normal;
                passes.diffuse.w = split[slot.pixel].diffuse.w;
                passes.emission.w = split[slot.pixel].emission.w;
            }
            if (g.flags & 2u) {
                albedo[slot.pixel] += f4(f3(g.albedo), 1);
                normal[slot.pixel] += f4(f3(g.normal), 1);
                passes.first_albedo = to_ct_f4(lu_f4(passes.first_albedo) + f4(f3(g.first_albedo), 1));
                passes.first_normal = to_ct_f4(lu_f4(passes.first_normal) + f4(f3(g.first_normal), g.demod_weight));
                float y_a = luma(f3(g.first_albedo));
                passes.diffuse.w += y_a;
                passes.emission.w += sq(y_a);
            }
            if (finite_rgb(rad)) {
                if (fork.guide) {
                    g = guides[i];
                    for (uint j = 0; j < 2; ++j) {
                        WfGuide child = guides[lu_child_slot(i, p.fork_stride, j)];
                        g.diffuse += f3(child.diffuse) * fork.weight[j];
                        g.caustic += f3(child.caustic) * fork.weight[j];
                        g.transmission += f3(child.transmission) * fork.weight[j];
                        g.specular += f3(child.specular) * fork.weight[j];
                        g.volume += f3(child.volume) * fork.weight[j];
                        g.emission += f3(child.emission) * fork.weight[j];
                    }
                }
                add_rgb(passes.diffuse, f3(g.diffuse) * scale);
                add_rgb(passes.caustic, (f3(g.caustic) + manifold) * scale);
                add_rgb(passes.transmission, f3(g.transmission) * scale);
                add_rgb(passes.specular, f3(g.specular) * scale);
                add_rgb(passes.volume, f3(g.volume) * scale);
                add_rgb(passes.emission, f3(g.emission) * scale);
            }
            split[slot.pixel] = passes;
        }
        float4 acc = beauty[slot.pixel];
        acc += f4(sample, 0);
        acc.w += 1.0f;
        beauty[slot.pixel] = acc;
        if (p.output_aovs || p.adaptive_epoch == LU_ADAPTIVE_BASE) {
            bool resume = p.sample_offset || p.adaptive_epoch != LU_UNIFORM;
            GpuAdaptiveState state = resume ? adaptive_state[slot.pixel] : GpuAdaptiveState{};
            adaptive_state[slot.pixel] = lu_update_luminance(state, luma(sample));
        }
    });
}

// Diagnostic integrators use the same primary sampling and material reconstruction as transport.
__global__ void wf_trace_diag(LU_GRID_CONST Scene s, LU_GRID_CONST GpuRenderParams p, float4* beauty, float4* albedo,
                              float4* normal) {
    for_each_work(p.width * p.height, [&](uint i) {
        const uint2 pixel = u2(i % p.width, i / p.width);
        float3 sum = f3(0);
        float4 a = f4(0), n = f4(0);
        for (uint sample = 0; sample < p.spp; ++sample) {
            Random rng = sampler_for(s, pixel, sample, p);
            Ray ray;
            float lambda, rr_scale;
            float3 beta;
            float4 w, pdf;
            if (!primary_ray(s, pixel, rng, ray, lambda, beta, rr_scale, w, pdf)) continue;
            const float3 origin = ray.o;
            uint medium = p.global_medium_idx;
            while (p.max_depth) {
                Hit h = closest(s, ray, far_t, rng);
                float3 emission = f3(0);
                if (has_media(s) && medium_segment(s, medium, ray, h.t, false, rng, beta, emission) < far_t) break;
                if (h.id == LU_INVALID_INDEX || peak(beta) <= 0 || !finite_rgb(beta)) break;
                const GpuInstance& inst = s.instances[h.id];
                if (inst.flags & LU_INSTANCE_MEDIUM_BOUNDARY) {
                    if (all(h.p == ray.o)) break;
                    medium = on_side(p, inst, h.ng, ray.d);
                    ray.o = h.p;
                    continue;
                }
                if (lambda < 0 && inst.material_idx != LU_INVALID_INDEX &&
                    material_is_spectral(s, s.materials[inst.material_idx]))
                    lambda = -lambda;
                float3x3 basis;
                Surface bsdf = shading_surface(s, h, ray, max(lambda, 0.0f), basis);
                a += f4(bsdf.color, 1);
                n += f4(h.basis[2], 1);
                float3 c = p.integrator_kind == INTEGRATOR_NORMALS  ? h.basis[2] * 0.5f + 0.5f
                           : p.integrator_kind == INTEGRATOR_ALBEDO ? bsdf.color
                                                                    : f3(length(h.p - origin));
                if (finite_rgb(c)) sum += c * sample_scale(p, c, lambda, w, pdf);
                break;
            }
        }
        beauty[i] = f4(sum, 0);
        if (p.output_aovs) {
            albedo[i] = a;
            normal[i] = n;
        }
    });
}

#undef LU_GRID_CONST
} // namespace lucent::cuda_rt
