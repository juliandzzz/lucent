#pragma once

#include "bsdf.cuh"
#include "camera.cuh"
#include "geometry.cuh"

namespace lucent::cuda_rt {
using namespace lucent;

// Homogeneous/heterogeneous media, procedural cloudscape baking, Woodcock/ratio tracking, and subsurface walk.

__device__ inline float3 blackbody(float kelvin) {
    float t = clamp(kelvin, 800.0f, 12000.0f) * 0.01f;
    float3 c = f3(1);
    if (t <= 66) {
        c.y = (99.470803f * logf(t) - 161.11957f) / 255;
        c.z = t <= 19 ? 0 : (138.51773f * logf(t - 10) - 305.0448f) / 255;
    } else {
        c.x = 329.69873f * powf(t - 60, -0.13320476f) / 255;
        c.y = 288.12217f * powf(t - 60, -0.07551485f) / 255;
    }
    c = saturate(c);
    c = select(c / 12.92f, pow((c + 0.055f) / 1.055f, f3(2.4f)), c > 0.04045f);
    return c * sq(sq(max(0.0f, kelvin / 2500)));
}
__device__ inline float trilinear(const Scene& s, GpuVolumeGridDesc grid, uint32_t offset, float3 uvw) {
    uint3 size = u3(grid.nx, grid.ny, grid.nz);
    float3 p = saturate(uvw) * f3(size - 1);
    uint3 base = u3(p);
    float3 f = fract(p);
    float v = 0;
    for (uint32_t j = 0; j < 8; ++j) {
        uint3 bit = (u3(j) >> u3(0, 1, 2)) & 1u;
        uint3 cell = min(base + bit, size - 1);
        float3 w = select(1 - f, f, bit != 0u);
        v += w.x * w.y * w.z * s.volume_voxels[offset + (cell.z * grid.ny + cell.y) * grid.nx + cell.x];
    }
    return v;
}
__device__ inline uint32_t lattice_hash(int3 cell) {
    uint3 c = u3(cell);
    return hash32(c.x * 73856093u ^ c.y * 19349663u ^ c.z * 83492791u);
}
__device__ inline float3 hash_bytes(uint32_t h) { return f3(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u); }
__device__ inline float worley3d(float3 p) {
    int3 cell = i3(floor(p));
    float3 f = fract(p);
    float min_d2 = 8;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                int3 offset = i3(x, y, z);
                float3 jitter = hash_bytes(lattice_hash(cell + offset)) / 255;
                float3 d = f3(offset) + jitter - f;
                min_d2 = min(min_d2, dot(d, d));
            }
    return saturate(1 - sqrtf(min_d2));
}
__device__ inline float perlin(float3 p) {
    int3 cell = i3(floor(p));
    float3 f = fract(p), fade = f * f * f * (f * (6 * f - 15) + 10);
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        int3 offset = (i3(i) >> i3(0, 1, 2)) & 1;
        uint32_t h = lattice_hash(cell + offset) & 15u;
        float3 d = f - f3(offset);
        float a = h < 8 ? d.x : d.y;
        float b = h < 4 ? d.y : (h == 12 || h == 14 ? d.x : d.z);
        float3 w = select(1 - fade, fade, offset != 0);
        sum += w.x * w.y * w.z * ((h & 1 ? -a : a) + (h & 2 ? -b : b));
    }
    return sum;
}
__device__ inline float lobe(float3 p, float3 center, float3 radius) {
    float3 q = (p - center) / radius;
    return saturate(1 - dot(q, q));
}
// This envelope also bounds every CPU-built macro cell. Erosion can only remove mass.
__device__ inline float cloud_envelope(int genus, float3 p) {
    float shape;
    switch (genus) {
    case 1: // Cumulonimbus anvil.
        shape = max(
            max(lobe(p, f3(.49f, .20f, .5f), f3(.37f, .26f, .34f)), lobe(p, f3(.46f, .49f, .5f), f3(.24f, .43f, .23f))),
            max(lobe(p, f3(.52f, .81f, .5f), f3(.47f, .105f, .43f)),
                lobe(p, f3(.46f, .87f, .49f), f3(.16f, .10f, .15f))));
        break;
    case 2: // Panorama with layered decks.
        shape = max(
            max(lobe(p, f3(.5f, .2f, .5f), f3(.78f, .20f, .78f)), lobe(p, f3(.48f, .4f, .5f), f3(.145f, .32f, .16f))),
            max(.38f * lobe(p, f3(.5f, .735f, .5f), f3(.84f, .075f, .84f)),
                .21f * lobe(p, f3(.5f, .91f, .5f), f3(.86f, .06f, .86f))));
        break;
    case 3: // Lenticular wave train.
        shape = max(max(lobe(p, f3(.48f, .30f, .5f), f3(.415f, .095f, .31f)),
                        lobe(p, f3(.50f, .49f, .5f), f3(.36f, .083f, .27f))),
                    max(lobe(p, f3(.53f, .655f, .5f), f3(.28f, .063f, .22f)),
                        lobe(p, f3(.54f, .78f, .5f), f3(.18f, .043f, .15f))));
        break;
    default: // Cumulus congestus.
        shape = max(max(lobe(p, f3(.49f, .19f, .5f), f3(.40f, .24f, .34f)),
                        lobe(p, f3(.46f, .43f, .48f), f3(.29f, .34f, .28f))),
                    max(lobe(p, f3(.52f, .67f, .5f), f3(.23f, .26f, .23f)),
                        lobe(p, f3(.68f, .40f, .57f), f3(.17f, .22f, .17f))));
        break;
    }
    return smoothstep(0.0f, .5f, shape) * smoothstep(.08f, .115f, p.y);
}
__device__ inline float cloud_density(GpuMedium m, float3 p) {
    float edge = -peak(-min(p, 1 - p));
    if (edge <= 0) return 0;
    int genus = int(roundf(m.cloud_params.z));
    float h = p.y, wind = clamp(m.cloud_params.w, -2.0f, 2.0f);
    p.x -= wind * .18f * h * h;
    float envelope = cloud_envelope(genus, p);
    if (envelope <= 0) return 0;
    float scale = m.bounds_min.w > 0 ? min(m.bounds_min.w, 128.0f) : 1;
    float3 q = p * scale + hash_bytes(hash32(m.octaves)) * .125f;
    float mask = envelope * smoothstep(0.0f, .085f, edge);
    float threshold = .55f - .5f * saturate(m.cloud_params.y) + m.bounds_max.w;
    if (genus == 3) {
        float ripples = perlin(q * f3(5, 34, 4));
        return mask * smoothstep(0.0f, .55f, .5f * envelope + .34f + .1f * ripples - threshold);
    }
    if (genus == 2 && h > .83f) {
        q.z += .06f * sinf(7 * q.x) + .035f * perlin(q * 6);
        float streaks = perlin(q * f3(3, 19, 65)) + .4f * perlin(q * f3(6, 38, 132));
        return mask * smoothstep(0.0f, .6f, .39f + .55f * streaks - threshold);
    }
    float3 r = q * 4, dx = f3(.04f, 0, 0), dz = f3(0, 0, .04f);
    float3 curl = f3(perlin(r + dz) - perlin(r - dz), 0, perlin(r - dx) - perlin(r + dx));
    q += curl * (.18f + .1f * fabsf(wind));
    float coarse = worley3d(q * 5), fine = worley3d(q * 12);
    float turbulence = perlin(q * 9) + .5f * perlin(q * 19) + .25f * perlin(q * 41) + .125f * perlin(q * 83);
    float billows = .66f * coarse + .34f * fine + .32f * turbulence;
    float detail = .37f * envelope + billows - .20f;
    if (genus == 1) detail = mix(detail, .52f + .35f * fine + .12f * turbulence, smoothstep(.7f, .8f, h));
    if (genus == 2) {
        float layer = smoothstep(.02f, .14f, length(xz(p) - f2(.48f, .5f)));
        detail += layer * (.8f * perlin(q * f3(6, 1, 6)) - .16f);
        float waves = sinf(86 * q.z + 24 * q.x + 3 * turbulence);
        detail = mix(detail, .5f * fine + .20f + .19f * waves, smoothstep(.62f, .70f, h));
    }
    return mask * smoothstep(0.0f, .48f, detail - threshold);
}

__device__ inline uint3 cloud_thread_position() {
    return u3(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y,
              blockIdx.z * blockDim.z + threadIdx.z);
}

__global__ void bake_cloudscape(GpuMedium m, cudaSurfaceObject_t density, uint3 dims) {
    uint3 pos = cloud_thread_position();
    if (pos.x >= dims.x || pos.y >= dims.y || pos.z >= dims.z) return;
    float3 uvw = (f3(pos) + 0.5f) / f3(dims);
    surf3Dwrite(cloud_density(m, uvw), density, pos.x * sizeof(float), pos.y, pos.z);
}

__global__ void tighten_cloud_macro_grid(GpuMedium m, float* rates, float* minorants, cudaTextureObject_t density,
                                         uint3 dims, uint3 macro_dims) {
    uint3 cell = cloud_thread_position();
    if (cell.x >= macro_dims.x || cell.y >= macro_dims.y || cell.z >= macro_dims.z) return;
    float3 size = f3(dims);
    float3 step = size / f3(macro_dims);
    // The trilinear footprint extends half a texel past both faces. Include the zero border before clipping.
    int3 extent = i3(dims.x, dims.y, dims.z);
    int3 lo = i3(floor(f3(cell) * step - 0.5f));
    int3 hi = i3(ceil(f3(cell + 1) * step - 0.5f));
    float lower = any(lo < 0) || any(hi >= extent) ? 0.0f : INFINITY;
    float upper = 0;
    lo = max(lo, 0);
    hi = min(hi, extent - 1);
    for (int z = lo.z; z <= hi.z; ++z)
        for (int y = lo.y; y <= hi.y; ++y)
            for (int x = lo.x; x <= hi.x; ++x) {
                float3 uvw = (f3(x, y, z) + 0.5f) / size;
                float d = tex3D<float>(density, uvw.x, uvw.y, uvw.z);
                lower = min(lower, d);
                upper = max(upper, d);
            }
    float scale = m.sigma_a.w * peak(xyz(m.sigma_s) + xyz(m.sigma_a));
    float rate = 1.01f * upper * scale;
    uint32_t offset = m.macro_offset + (cell.z * macro_dims.y + cell.y) * macro_dims.x + cell.x;
    rates[offset] = rate > 0 ? max(rate, 2e-6f) : 0;
    minorants[offset] = 0.999f * lower * scale;
}

struct MediumPoint {
    float density;
    float3 le;
};
__device__ inline MediumPoint field(const Scene& s, GpuMedium m, float3 point, bool shadow = false) {
    float3 uvw = (point - xyz(m.bounds_min)) / (xyz(m.bounds_max) - xyz(m.bounds_min));
    float density = 0, temp = 0;
    if (has_baked_cloud_only(s) || (has_procedural_cloud(s) && m.type == MEDIUM_PROCEDURAL_CLOUDSCAPE)) {
        if (has_analytic_cloud(s) && m.grid_idx == LU_INVALID_INDEX)
            density = cloud_density(m, uvw);
        else
            density = tex3D<float>(s.cloud_textures[m.grid_idx], uvw.x, uvw.y, uvw.z);
    } else if (m.grid_idx != LU_INVALID_INDEX) {
        GpuVolumeGridDesc g = s.volume_grids[m.grid_idx];
        density = trilinear(s, g, g.density_offset, uvw);
        if (!shadow && g.temperature_offset != LU_INVALID_INDEX) temp = trilinear(s, g, g.temperature_offset, uvw);
    } else if (m.type == MEDIUM_HETEROGENEOUS_CLOUD) {
        float3 q = 2 * uvw - 1;
        q.y *= 1.25f;
        float v = saturate(1.2f - length(q) + 1.8f * (fbm(q * 3, 6) - 0.6f));
        density = v * v * (3 - 2 * v);
    } else if (m.type == MEDIUM_HETEROGENEOUS_FIRE) {
        float3 q = 2 * uvw - 1;
        float h = uvw.y;
        float eddy = fbm(q * f3(4, 1.7f, 4), 5);
        q.x += h * (0.25f * sinf(8 * h));
        q.z += h * (0.2f * cosf(6 * h));
        float heat = saturate(1.25f - h - 1.7f * length(xz(q)) + 1.8f * (eddy - 0.5f));
        density = heat * saturate(12 * (1 - h));
        temp = 800 + 2300 * heat;
    }
    density *= m.sigma_a.w;
    if (shadow) return {density, f3(0)};
    float3 le = xyz(m.emission);
    if (temp > 0) le += blackbody(temp * m.emission.w);
    return {density, density * le};
}
__device__ inline float mean(float3 v) { return dot(v, f3(1.0f / 3)); }
__device__ inline float exponential(Random& rng, float rate) { return -logf(max(1e-8f, 1 - random1(rng))) / rate; }

// Amanatides–Woo traversal. Use one unbounded cell for scenes without a macro grid.
struct MacroGrid {
    int3 cell, extent, step;
    float3 next, delta;
};
__device__ inline MacroGrid macro_grid(GpuMedium m, Ray r, float start) {
    MacroGrid g = {};
    g.next = f3(far_t);
    if (!m.macro_nx) return g;
    g.extent = i3(m.macro_nx, m.macro_ny, m.macro_nz);
    float3 width = (xyz(m.bounds_max) - xyz(m.bounds_min)) / f3(g.extent);
    float3 origin = r.o - xyz(m.bounds_min);
    g.cell = i3(clamp((origin + r.d * start) / width, f3(0), f3(g.extent - 1)));
    g.step = select(i3(-1), i3(1), r.d > 0);
    float3 face = f3(g.cell + max(g.step, 0)) * width;
    float3 d = select(r.d, f3(1), r.d == 0);
    g.next = select((face - origin) / d, f3(far_t), r.d == 0);
    g.delta = width / abs(d);
    return g;
}

// Single-channel Woodcock free flight with RGB likelihood ratios, or ratio
// tracking on shadow segments. An escape never consumes a scattering vertex.
__device__ inline float medium_segment(const Scene& s, uint32_t idx, Ray r, float end, bool shadow, Random& rng,
                                       float3& beta, float3& radiance) {
    if (idx == LU_INVALID_INDEX) return far_t;
    GpuMedium m = s.media[idx];
    if (!has_baked_cloud_only(s) && m.type == MEDIUM_NONE) return far_t;
    float3 extinction = xyz(m.sigma_a) + xyz(m.sigma_s);
    uint32_t channel = shadow ? 0 : min(uint32_t(3 * random1(rng)), 2u);
    float t = 0;
    float3 likelihood = f3(1);
    MediumPoint point = {1, xyz(m.emission)};
    if (!has_heterogeneous_media(s) || (!has_baked_cloud_only(s) && m.type == MEDIUM_HOMOGENEOUS)) {
        if (shadow) {
            beta *= exp(-extinction * end);
            return far_t;
        }
        if (peak(extinction) == 0) {
            if (end < far_t) radiance += beta * point.le * end;
            return far_t;
        }
        t = component(extinction, channel) > 0 ? exponential(rng, component(extinction, channel)) : far_t;
        likelihood = exp(-(extinction + peak(-extinction)) * min(t, end));
        if (t >= end) {
            beta *= likelihood / max(1e-30f, mean(likelihood));
            return far_t;
        }
    } else {
        float2 bounds = interval(r.o, r.d, xyz(m.bounds_min), xyz(m.bounds_max));
        t = max(0.0f, bounds.x);
        end = min(end, bounds.y);
        if (t >= end) return far_t;
        float majorant = m.sigma_s.w;
        if (majorant <= 0) {
            if (!shadow) radiance += beta * field(s, m, r.o + r.d * mix(t, end, random1(rng))).le * (end - t);
            return far_t;
        }
        MacroGrid grid = macro_grid(m, r, t);
        float optical_depth = -1, speed = length(r.d);
        float ext_peak = peak(extinction);
        float3 ext_norm = ext_peak > 0 ? extinction / ext_peak : f3(0);
        for (;;) {
            int axis = grid.next.x < grid.next.y ? 0 : 1;
            if (grid.next.z < component(grid.next, axis)) axis = 2;
            float exit = min(end, component(grid.next, axis));
            float3 control = f3(0);
            if (has_baked_cloud_only(s) || m.macro_nx) {
                int3 cell = grid.cell;
                uint32_t offset = m.macro_offset + (cell.z * m.macro_ny + cell.y) * m.macro_nx + cell.x;
                majorant = s.volume_macro_majorants[offset];
                if (shadow && majorant > 0 && t < exit) {
                    float minorant = s.volume_macro_minorants[offset];
                    if (minorant > 0) {
                        control = ext_norm * minorant;
                        beta *= exp(-control * ((exit - t) * speed));
                        majorant -= minorant;
                    }
                }
            }
            // Apply Beer once per cell, even without events. Carry unspent optical
            // depth through vacuum and cells with a zero residual rate.
            bool collision = false;
            float rate = speed * majorant;
            while (majorant > 0 && t < exit) {
                if (optical_depth < 0) optical_depth = exponential(rng, 1);
                float capacity = (exit - t) * rate;
                if (optical_depth < capacity) {
                    float next = t + optical_depth / rate;
                    t = next > t ? next : t + max(1e-10f, fabsf(t) * 1.2e-7f);
                    optical_depth = -1;
                    point = field(s, m, r.o + r.d * t, shadow);
                    float3 sigma = extinction * point.density - control;
                    if (!shadow && random1(rng) < component(sigma, channel) / majorant) {
                        collision = true;
                        break;
                    }
                    float3 null_weight = max(0.0f, 1 - sigma / majorant);
                    if (shadow) {
                        beta *= null_weight;
                        if (peak(beta) <= 0) return far_t;
                        if (peak(beta) < 0.02f) {
                            float q = max(0.05f, peak(beta));
                            if (random1(rng) >= q) {
                                beta = f3(0);
                                return far_t;
                            }
                            beta /= q;
                        }
                    } else {
                        likelihood *= null_weight;
                        likelihood /= max(1e-30f, peak(likelihood));
                    }
                    continue;
                }
                optical_depth -= capacity;
                break;
            }
            if (collision) break;
            t = max(t, exit);
            component(grid.cell, axis) += component(grid.step, axis);
            if (t >= end || component(grid.cell, axis) < 0 ||
                component(grid.cell, axis) >= component(grid.extent, axis)) {
                if (!shadow) beta *= likelihood / max(1e-30f, mean(likelihood));
                return far_t;
            }
            component(grid.next, axis) += component(grid.delta, axis);
        }
    }
    beta *= likelihood / max(1e-30f, mean(likelihood * extinction * point.density));
    radiance += beta * point.le;
    beta *= xyz(m.sigma_s) * point.density;
    return t;
}
__device__ inline uint32_t on_side(const GpuRenderParams& p, GpuInstance inst, float3 ng, float3 d) {
    if (dot(ng, d) < 0) return inst.interior_medium_idx;
    return inst.exterior_medium_idx != LU_INVALID_INDEX ? inst.exterior_medium_idx : p.global_medium_idx;
}

struct WalkMedium {
    float3 sigma_t, alpha;
    float g;
};
enum class WalkResult { Dead, Exit, Inside };
// Burley/Chiang albedo remapping. Balance RGB exponential proposals by current throughput.
__device__ inline WalkMedium walk_medium(const Surface& b) {
    float3 a = saturate(b.color);
    float3 remap = 4.09712f + 4.20863f * a - sqrt(9.59217f + 41.6808f * a + 17.7126f * a * a);
    float3 alpha = clamp(1 - remap * remap, 0.01f, 0.999f);
    float3 sigma_t = 1 / max(xyz(b.m->sss_dispersion), 1e-4f);
    return {sigma_t, alpha, b.m->k_extra.w};
}

__device__ inline WalkResult subsurface_walk(const Scene& s, Ray& r, Hit& h, WalkMedium medium, Random& rng,
                                             float3& beta, bool entering, uint32_t batch_size = 0) {
    float3 sigma_t = medium.sigma_t;
    for (uint32_t step = 0; !batch_size || step < batch_size; ++step) {
        float energy = mean(beta);
        if (energy <= 0) return WalkResult::Dead;
        float u = random1(rng) * (3 * energy);
        uint32_t channel = u < beta.x ? 0 : (u < beta.x + beta.y ? 1 : 2);
        float distance = exponential(rng, component(sigma_t, channel));
        // Only a boundary origin needs a ray bias, not subsequent interior collisions.
        Hit boundary = intersect_geom_only(s, r, distance, rng, entering && step == 0 ? eps : 0);
        bool escape = boundary.id != LU_INVALID_INDEX;
        if (escape && (boundary.id != h.id || dot(r.d, boundary.ng) < 0)) return WalkResult::Dead;
        beta *= exp(-sigma_t * boundary.t);
        if (!escape) beta *= sigma_t;
        float likelihood = mean(beta) / energy;
        if (!(likelihood > 0)) return WalkResult::Dead;
        beta /= likelihood;
        if (escape) {
            h = boundary;
            return WalkResult::Exit;
        }
        beta *= medium.alpha;
        if (!entering || step >= 2) {
            float survival = min(0.99f, peak(beta));
            if (random1(rng) >= survival) return WalkResult::Dead;
            beta /= survival;
        }
        r.o += r.d * distance;
        r.d = sample_phase(r.d, medium.g, random2(rng));
    }
    return WalkResult::Inside;
}

} // namespace lucent::cuda_rt
