// Included after bdpt.metal when LU_NESTED_EYE=1; bootstrap replay and every proposal evaluate exactly one (s,t).
// The host and shader share fixed four-coordinate bounce slots in gpu_types.h.

// PCG sequence numbers partition depth, bootstrap vs mutation, and path index.
inline ulong mmlt_increment(uint d, bool mutation, uint i) {
    return (ulong(d) << 34) | (ulong(mutation) << 33) | (ulong(i) << 1) | 1ul;
}

inline void mmlt_uniform(thread float* u, uint seed, uint d, uint i, uint path_filter) {
    // PCG increments shift the CPU sequence left once.
    Random rng = bdpt_rng(seed, mmlt_increment(d, false, i) | (ulong(path_filter) << 39));
    for (uint j = 0; j < lu_mmlt_active_size(d, kHasMedia); ++j)
        u[lu_mmlt_index(j, d)] = pcg(rng);
}

struct MmltSample {
    float4 rgb_i;
    uint pixel;
};

inline MmltSample mmlt_evaluate(constant Scene& s, World world, Table functions, constant GpuRenderParams& p,
                                constant GpuMmltParams& m, thread const float* u) {
    float2 raster = 0;
    float3 value = bdpt_mmlt_strategy(s, world, functions, p, u, m.depth, m.strategies, m.path_filter, raster);
    float intensity =
        kHasSpectral ? (value.x + value.y + value.z) / 3.0f : dot(value, float3(0.212671f, 0.715160f, 0.072169f));
    if (!finite_rgb(value) || !(intensity > 0) || (as_type<uint>(intensity) & 0x7f800000u) == 0x7f800000u ||
        !all(raster >= 0) || !all(raster < float2(p.width, p.height)))
        return {};
    return {float4(value, intensity), uint(raster.y) * p.width + uint(raster.x)};
}

kernel void mmlt_bootstrap(constant Scene& s [[buffer(0)]], World world [[buffer(1)]], Table functions [[buffer(2)]],
                           constant GpuRenderParams& p [[buffer(3)]], constant uint& base [[buffer(7)]],
                           constant GpuMmltParams& m [[buffer(8)]], device float* intensities [[buffer(9)]],
                           uint tid [[thread_position_in_grid]]) {
    uint i = base + tid;
    float u[kMmltDims];
    mmlt_uniform(u, m.pool_seed, m.depth, i, m.path_filter);
    intensities[i] = mmlt_evaluate(s, world, functions, p, m, u).rgb_i.w;
}

kernel void mmlt_init_chains(constant Scene& s [[buffer(0)]], World world [[buffer(1)]], Table functions [[buffer(2)]],
                             constant GpuRenderParams& p [[buffer(3)]], constant uint& base [[buffer(7)]],
                             constant GpuMmltParams& m [[buffer(8)]], device const uint* seeds [[buffer(9)]],
                             device GpuMmltChain* chains [[buffer(10)]], uint tid [[thread_position_in_grid]]) {
    uint i = base + tid;
    float u[kMmltDims];
    mmlt_uniform(u, m.pool_seed, m.depth, seeds[i], m.path_filter);
    MmltSample c = mmlt_evaluate(s, world, functions, p, m, u);
    device GpuMmltChain& chain = chains[i];
    for (uint j = 0; j < lu_mmlt_active_size(m.depth, kHasMedia); ++j) {
        uint k = lu_mmlt_index(j, m.depth);
        chain.u[k] = u[k];
    }
    chain.rgb_i = c.rgb_i;
    chain.pixel = c.pixel;
    Random rng = bdpt_rng(p.seed, mmlt_increment(m.depth, true, i));
    chain.state_lo = uint(rng.state);
    chain.state_hi = uint(rng.state >> 32);
}

inline void mmlt_splat(device atomic_float* splats, MmltSample c, float probability) {
    if (!(probability > 0.0f && c.rgb_i.w > 0.0f)) return;
    float3 rgb = (c.rgb_i.xyz / c.rgb_i.w) * probability;
    ulong index = 3ul * c.pixel;
    atomic_fetch_add_explicit(&splats[index], rgb.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&splats[index + 1], rgb.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&splats[index + 2], rgb.z, memory_order_relaxed);
}

kernel void mmlt_mutate_chains(constant Scene& s [[buffer(0)]], World world [[buffer(1)]],
                               Table functions [[buffer(2)]], constant GpuRenderParams& p [[buffer(3)]],
                               constant uint& base [[buffer(7)]], constant GpuMmltParams& m [[buffer(8)]],
                               device GpuMmltChain* chains [[buffer(10)]], device atomic_float* splats [[buffer(13)]],
                               uint tid [[thread_position_in_grid]]) {
    uint i = base + tid;
    device GpuMmltChain& chain = chains[i];
    Random rng = {};
    rng.inc = mmlt_increment(m.depth, true, i);
    rng.state = (ulong(chain.state_hi) << 32) | chain.state_lo;
    MmltSample current = {chain.rgb_i, chain.pixel};
    float u[kMmltDims], proposal[kMmltDims];
    uint n = lu_mmlt_active_size(m.depth, kHasMedia);
    for (uint j = 0; j < n; ++j) {
        uint k = lu_mmlt_index(j, m.depth);
        u[k] = chain.u[k];
    }
    uint steps = m.steps + uint(i < m.extra_chains);
    for (uint step = 0; step < steps; ++step) {
        bool large = pcg(rng) < m.large_step_prob;
        for (uint j = 0; j < n; ++j) {
            uint k = lu_mmlt_index(j, m.depth);
            float r = pcg(rng);
            // One uniform splits into an independent sign and log-distance: [2^-6, 2^-1) on hero
            // wavelength (slot 5) to prevent monochromatic mottling, [2^-12, 2^-6) elsewhere.
            float d = fract(2.0f * r);
            float delta = k == 5u ? exp2(5.0f * d - 6.0f) : exp2(6.0f * d - 12.0f);
            proposal[k] = large ? r : fract(u[k] + (r < 0.5f ? delta : -delta));
        }
        MmltSample candidate = mmlt_evaluate(s, world, functions, p, m, proposal);
        float a = current.rgb_i.w > 0 ? min(1.0f, candidate.rgb_i.w / current.rgb_i.w) : 1.0f;
        mmlt_splat(splats, candidate, a);
        mmlt_splat(splats, current, 1.0f - a);
        if (pcg(rng) < a) {
            current = candidate;
            for (uint j = 0; j < n; ++j) {
                uint k = lu_mmlt_index(j, m.depth);
                u[k] = proposal[k];
            }
        }
    }
    for (uint j = 0; j < n; ++j) {
        uint k = lu_mmlt_index(j, m.depth);
        chain.u[k] = u[k];
    }
    chain.rgb_i = current.rgb_i;
    chain.pixel = current.pixel;
    chain.state_lo = uint(rng.state);
    chain.state_hi = uint(rng.state >> 32);
}

kernel void mmlt_fold_depth(device float4* beauty [[buffer(4)]], constant GpuMmltParams& m [[buffer(8)]],
                            device const float* splats [[buffer(13)]], uint i [[thread_position_in_grid]]) {
    ulong offset = 3ul * i;
    float3 rgb = float3(splats[offset], splats[offset + 1], splats[offset + 2]);
    beauty[i] += float4(rgb * m.scale, 0);
}
