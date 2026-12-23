#include <lucent/scene/scene.hpp>
#include <lucent/core/sampler.hpp>

#include <stdexcept>

namespace lucent {
namespace {

struct Voxel {
    float density, kelvin;
};

float worley3d(Vec3f p) noexcept {
    Vec3f ip{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    Vec3f fp = p - ip;
    float min_d2 = 8.0f;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int ix = static_cast<int>(ip.x) + dx;
                int iy = static_cast<int>(ip.y) + dy;
                int iz = static_cast<int>(ip.z) + dz;
                uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 73856093u ^ static_cast<uint32_t>(iy) * 19349663u ^
                                      static_cast<uint32_t>(iz) * 83492791u);
                Vec3f jitter{
                    static_cast<float>(h & 0xFFu) / 255.0f,
                    static_cast<float>((h >> 8) & 0xFFu) / 255.0f,
                    static_cast<float>((h >> 16) & 0xFFu) / 255.0f,
                };
                Vec3f d = Vec3f{static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(dz)} + jitter - fp;
                min_d2 = std::min(min_d2, dot(d, d));
            }
    return clamp01(1.0f - std::sqrt(min_d2));
}

float smooth(float lo, float hi, float x) noexcept {
    float t = clamp01((x - lo) / (hi - lo));
    return t * t * (3 - 2 * t);
}

// Gradient noise, not the value-noise fBm used by the legacy voxel generator.
float perlin(Vec3f p) noexcept {
    Vec3f cell{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    Vec3f f = p - cell;
    auto gradient = [&](int x, int y, int z) {
        uint32_t h = hash_u32(uint32_t(int(cell.x) + x) * 73856093u ^ uint32_t(int(cell.y) + y) * 19349663u ^
                              uint32_t(int(cell.z) + z) * 83492791u) &
                     15u;
        float a = h < 8 ? f.x - x : f.y - y;
        float b = h < 4 ? f.y - y : h == 12 || h == 14 ? f.x - x : f.z - z;
        return (h & 1 ? -a : a) + (h & 2 ? -b : b);
    };
    auto fade = [](float t) { return t * t * t * (t * (6 * t - 15) + 10); };
    auto row = [&](int y, int z) { return lerp(gradient(0, y, z), gradient(1, y, z), fade(f.x)); };
    auto plane = [&](int z) { return lerp(row(0, z), row(1, z), fade(f.y)); };
    return lerp(plane(0), plane(1), fade(f.z));
}

float shear(const GpuMedium& m, float h) noexcept { return std::clamp(m.cloud_params.w, -2.f, 2.f) * 0.18f * h * h; }

// Evaluate a point (lo == hi) or a conservative maximum over a macro cell.
// Shear is monotone in height, and the closest point of the sheared AABB
// maximizes each ellipsoid. Erosion can only remove mass from this envelope.
float cloud_envelope(int genus, Vec3f lo, Vec3f hi) noexcept {
    auto lobe = [&](Vec3f center, Vec3f radius) {
        Vec3f q = (max_vec(lo, min_vec(hi, center)) - center) / radius;
        return clamp01(1 - dot(q, q));
    };
    float shape;
    switch (genus) {
    case 1: // Cumulonimbus: glaciated shelf and overshooting top.
        shape = std::max({lobe({.49f, .20f, .5f}, {.37f, .26f, .34f}), lobe({.46f, .49f, .5f}, {.24f, .43f, .23f}),
                          lobe({.52f, .81f, .5f}, {.47f, .105f, .43f}), lobe({.46f, .87f, .49f}, {.16f, .10f, .15f})});
        break;
    case 2: // Panorama: boundary layer, central tower and two thin high decks.
        shape = std::max({lobe({.5f, .2f, .5f}, {.78f, .20f, .78f}), lobe({.48f, .4f, .5f}, {.145f, .32f, .16f}),
                          .38f * lobe({.5f, .735f, .5f}, {.84f, .075f, .84f}),
                          .21f * lobe({.5f, .91f, .5f}, {.86f, .06f, .86f})});
        break;
    case 3: // Lenticular wave train.
        shape = std::max({lobe({.48f, .30f, .5f}, {.415f, .095f, .31f}), lobe({.50f, .49f, .5f}, {.36f, .083f, .27f}),
                          lobe({.53f, .655f, .5f}, {.28f, .063f, .22f}), lobe({.54f, .78f, .5f}, {.18f, .043f, .15f})});
        break;
    default: // Cumulus congestus.
        shape = std::max({lobe({.49f, .19f, .5f}, {.40f, .24f, .34f}), lobe({.46f, .43f, .48f}, {.29f, .34f, .28f}),
                          lobe({.52f, .67f, .5f}, {.23f, .26f, .23f}), lobe({.68f, .40f, .57f}, {.17f, .22f, .17f})});
    }
    return smooth(0, .5f, shape) * smooth(.08f, .115f, hi.y);
}

float cloud_density(const GpuMedium& m, Vec3f p) noexcept {
    float edge = std::min({p.x, p.y, p.z, 1 - p.x, 1 - p.y, 1 - p.z});
    if (edge <= 0) return 0;
    int genus = int(std::round(m.cloud_params.z));
    float h = p.y;
    p.x -= shear(m, h);
    float envelope = cloud_envelope(genus, p, p);
    if (envelope <= 0) return 0;
    float coverage = clamp01(m.cloud_params.y);
    float scale = m.bounds_min.w > 0 ? std::min(m.bounds_min.w, 128.f) : 1.f;
    uint32_t seed = hash_u32(m.octaves);
    Vec3f phase{float(seed & 255), float((seed >> 8) & 255), float((seed >> 16) & 255)};
    Vec3f q = p * scale + phase * .125f;
    float mask = envelope * smooth(0, .085f, edge);
    float threshold = .55f - .5f * coverage + m.bounds_max.w;
    if (genus == 3) {
        float ripples = perlin(q * Vec3f{5, 34, 4});
        return mask * smooth(0, .55f, .5f * envelope + .34f + .1f * ripples - threshold);
    }
    if (genus == 2 && h > .83f) {
        q.z += .06f * std::sin(7 * q.x) + .035f * perlin(q * 6);
        float streaks = perlin(q * Vec3f{3, 19, 65}) + .4f * perlin(q * Vec3f{6, 38, 132});
        return mask * smooth(0, .6f, .39f + .55f * streaks - threshold);
    }

    // Horizontal curl of a Perlin stream function bends the small billows.
    Vec3f r = q * 4;
    constexpr Vec3f dx{.04f, 0, 0}, dz{0, 0, .04f};
    Vec3f curl{perlin(r + dz) - perlin(r - dz), 0, perlin(r - dx) - perlin(r + dx)};
    q += curl * (.18f + .1f * std::abs(std::clamp(m.cloud_params.w, -2.f, 2.f)));
    float coarse = worley3d(q * 5);
    float fine = worley3d(q * 12);
    float turbulence = perlin(q * 9) + .5f * perlin(q * 19) + .25f * perlin(q * 41) + .125f * perlin(q * 83);
    float billows = .66f * coarse + .34f * fine + .32f * turbulence;
    float detail = .37f * envelope + billows - .20f;
    if (genus == 1) detail = lerp(detail, .52f + .35f * fine + .12f * turbulence, smooth(.7f, .8f, h));
    if (genus == 2) {
        float towers = smooth(.14f, .02f, std::hypot(p.x - .48f, p.z - .5f));
        detail += (1 - towers) * (.8f * perlin(q * Vec3f{6, 1, 6}) - .16f);
        float waves = std::sin(86 * q.z + 24 * q.x + 3 * turbulence);
        detail = lerp(detail, .5f * fine + .20f + .19f * waves, smooth(.62f, .70f, h));
    }
    return mask * smooth(0, .48f, detail - threshold);
}

Voxel field(Vec3f uvw, Vec3f phase, bool fire) noexcept {
    Vec3f p = uvw * 2 - Vec3f(1);
    if (!fire) {
        // Sculptural cumulus silhouette: flatter base, billowing convective crown + Worley cauliflower erosion
        float h = uvw.y;
        float base_grad = clamp01((h - 0.08f) / 0.16f);
        float top_grad = clamp01((0.96f - h) / 0.45f);
        float r_xz = std::hypot(p.x, p.z);
        // Multi-lobe convective tower silhouette
        float d_main = length(Vec3f{p.x * 1.05f, (h - 0.45f) * 1.9f, p.z * 1.05f});
        float d_top = length(Vec3f{(p.x - 0.12f) * 1.45f, (h - 0.68f) * 2.1f, (p.z + 0.08f) * 1.45f});
        float shape = std::max(1.0f - d_main, 0.92f - d_top);
        shape = clamp01(shape * base_grad * (0.45f + 0.55f * top_grad) + 0.18f * (1.0f - r_xz) * base_grad * top_grad);
        float perlin = procedural_fbm3d(phase + p * 2.4f, 5);
        float w1 = worley3d(phase * 0.1f + p * 2.8f);
        float w2 = worley3d(phase * 0.2f + p * 6.0f);
        float billow = 0.55f * w1 + 0.28f * w2 + 0.17f * perlin;
        float edge_fade = clamp01((1.0f - std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)})) * 6.0f);
        float d = clamp01((shape - 0.26f + 0.52f * (billow - 0.42f)) * 2.6f) * edge_fade;
        return {d * d * (3.0f - 2.0f * d), 0.0f};
    }
    // A rising, narrowing plume with a slower variation along its vertical axis.
    float h = uvw.y;
    float eddy = procedural_fbm3d(phase + p * Vec3f{4, 1.7f, 4}, 5);
    p.x += h * 0.25f * std::sin(8 * h + phase.x);
    p.z += h * 0.2f * std::cos(6 * h + phase.z);
    float heat = clamp01(1.25f - h - std::hypot(p.x, p.z) * 1.7f + (eddy - 0.5f) * 1.8f);
    return {heat * clamp01(12 * (1 - h)), 800 + 2300 * heat};
}

GpuVolumeGridDesc build(CompiledScene& s, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t seed, bool fire) {
    size_t base = s.volume_voxels.size();
    if (!nx || !ny || !nz || base >= LU_INVALID_INDEX ||
        uint64_t(nx) * ny > (LU_INVALID_INDEX - base) / nz / (fire ? 2 : 1))
        throw std::invalid_argument("invalid volume grid dimensions");
    uint32_t count = nx * ny * nz;
    GpuVolumeGridDesc grid{nx, ny, nz, uint32_t(base), fire ? uint32_t(base + count) : LU_INVALID_INDEX, 0, 0, 0};
    s.volume_voxels.resize(base + count * (fire ? 2 : 1));
    PCG32 rng(seed);
    Vec3f phase = Vec3f{rng.next_float(), rng.next_float(), rng.next_float()} * 100;
    auto coord = [](uint32_t i, uint32_t n) { return n == 1 ? 0.5f : float(i) / (n - 1); };
    uint32_t i = 0;
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < ny; ++y)
            for (uint32_t x = 0; x < nx; ++x, ++i) {
                auto v = field({coord(x, nx), coord(y, ny), coord(z, nz)}, phase, fire);
                s.volume_voxels[base + i] = v.density;
                if (fire) s.volume_voxels[grid.temperature_offset + i] = v.kelvin;
                grid.max_density = std::max(grid.max_density, v.density);
            }
    return grid;
}

float trilinear(const CompiledScene& s, const GpuVolumeGridDesc& g, uint32_t offset, Vec3f p) noexcept {
    p *= Vec3f{float(g.nx - 1), float(g.ny - 1), float(g.nz - 1)};
    uint32_t x = std::min(uint32_t(p.x), g.nx - 1), y = std::min(uint32_t(p.y), g.ny - 1),
             z = std::min(uint32_t(p.z), g.nz - 1);
    auto row = [&](uint32_t j, uint32_t k) {
        size_t a = offset + (size_t(k) * g.ny + j) * g.nx + x;
        return lerp(s.volume_voxels[a], s.volume_voxels[a + (x + 1 < g.nx)], p.x - x);
    };
    auto plane = [&](uint32_t k) { return lerp(row(y, k), row(std::min(y + 1, g.ny - 1), k), p.y - y); };
    return lerp(plane(z), plane(std::min(z + 1, g.nz - 1)), p.z - z);
}

} // namespace

GpuVolumeGridDesc build_procedural_cloud_grid(CompiledScene& s, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t seed) {
    return build(s, nx, ny, nz, seed, false);
}

GpuVolumeGridDesc build_procedural_fire_grid(CompiledScene& s, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t seed) {
    return build(s, nx, ny, nz, seed, true);
}

MediumSamplePoint eval_medium_point(const CompiledScene& s, uint32_t idx, const Vec3f& p) noexcept {
    if (idx >= s.media.size()) return {};
    const auto& m = s.media[idx];
    if (m.type == MEDIUM_NONE) return {};
    float density = 1;
    auto emission = from_gpu_color(m.emission);
    if (m.type != MEDIUM_HOMOGENEOUS) {
        Vec3f lo = from_gpu_vec3(m.bounds_min), uvw = (p - lo) / (from_gpu_vec3(m.bounds_max) - lo);
        if (!is_finite(uvw) || min_vec(uvw, Vec3f(1)) != uvw || max_vec(uvw, Vec3f{}) != uvw) return {};
        Voxel v{};
        if (m.type == MEDIUM_PROCEDURAL_CLOUDSCAPE) {
            v.density = cloud_density(m, uvw);
        } else if (m.grid_idx < s.volume_grids.size()) {
            const auto& g = s.volume_grids[m.grid_idx];
            v.density = trilinear(s, g, g.density_offset, uvw);
            if (g.temperature_offset != LU_INVALID_INDEX) v.kelvin = trilinear(s, g, g.temperature_offset, uvw);
        } else if (m.type == MEDIUM_HETEROGENEOUS_CLOUD || m.type == MEDIUM_HETEROGENEOUS_FIRE) {
            v = field(uvw, {}, m.type == MEDIUM_HETEROGENEOUS_FIRE);
        }
        density = v.density * m.sigma_a.w;
        if (v.kelvin > 0) emission += blackbody_rgb(v.kelvin * m.emission.w);
    }
    return {from_gpu_color(m.sigma_a) * density, from_gpu_color(m.sigma_s) * density, emission * density, density};
}

namespace {

struct DensityBounds {
    float lower, upper;
};

DensityBounds cell_density_bounds(const CompiledScene& s, const GpuMedium& m, Vec3f lo, Vec3f hi) noexcept {
    if (m.type == MEDIUM_NONE) return {};
    if (m.type == MEDIUM_HOMOGENEOUS) return {1, 1};
    // Analytic fields have no certified positive floor. Metal replaces these bounds after baking.
    if (m.type == MEDIUM_PROCEDURAL_CLOUDSCAPE) {
        float a = shear(m, lo.y), b = shear(m, hi.y);
        lo.x -= std::max(a, b);
        hi.x -= std::min(a, b);
        return {0, cloud_envelope(int(std::round(m.cloud_params.z)), lo, hi) * m.sigma_a.w};
    }
    if (m.grid_idx >= s.volume_grids.size()) return {0, m.sigma_a.w};

    // Trilinear interpolation is a convex combination. Include every voxel
    // with support in the cell, not just samples at the eight corners.
    const auto& g = s.volume_grids[m.grid_idx];
    // Cells touching the exterior must also bound the zero extension of the field.
    const bool border = lo.x == 0 || lo.y == 0 || lo.z == 0 || hi.x == 1 || hi.y == 1 || hi.z == 1;
    Vec3f intervals{float(g.nx - 1), float(g.ny - 1), float(g.nz - 1)};
    lo *= intervals;
    hi *= intervals;
    float lower = border ? 0 : kInfinity, upper = 0;
    for (uint32_t z = uint32_t(lo.z); z <= uint32_t(std::ceil(hi.z)); ++z)
        for (uint32_t y = uint32_t(lo.y); y <= uint32_t(std::ceil(hi.y)); ++y)
            for (uint32_t x = uint32_t(lo.x); x <= uint32_t(std::ceil(hi.x)); ++x) {
                size_t i = g.density_offset + (size_t(z) * g.ny + y) * g.nx + x;
                lower = std::min(lower, s.volume_voxels[i]);
                upper = std::max(upper, s.volume_voxels[i]);
            }
    // Cover interpolation and RGB coefficient rounding on both CPU and Metal.
    return {lower * m.sigma_a.w * 0.99999f, upper * m.sigma_a.w * 1.00001f};
}

} // namespace

void build_medium_macro_grid(CompiledScene& s, uint32_t index, uint32_t nx, uint32_t ny, uint32_t nz) {
    auto& m = s.media.at(index);
    const size_t base = s.volume_macro_majorants.size();
    if (!nx || !ny || !nz || base >= LU_INVALID_INDEX || uint64_t(nx) * ny > (LU_INVALID_INDEX - base) / nz)
        throw std::invalid_argument("invalid macro grid dimensions");
    s.volume_macro_majorants.resize(base + size_t(nx) * ny * nz);
    s.volume_macro_minorants.resize(s.volume_macro_majorants.size());
    m.macro_nx = nx;
    m.macro_ny = ny;
    m.macro_nz = nz;
    m.macro_offset = uint32_t(base);
    Vec3f resolution{float(nx), float(ny), float(nz)};
    float extinction = (from_gpu_color(m.sigma_a) + from_gpu_color(m.sigma_s)).max_component();
    size_t i = base;
    for (uint32_t z = 0; z < nz; ++z)
        for (uint32_t y = 0; y < ny; ++y)
            for (uint32_t x = 0; x < nx; ++x) {
                Vec3f pos{float(x), float(y), float(z)};
                const auto density = cell_density_bounds(s, m, pos / resolution, (pos + Vec3f(1)) / resolution);
                const float rate = extinction * density.upper;
                s.volume_macro_minorants[i] = extinction * density.lower;
                // Reserve [0,1e-6] for empty cells; never round real extinction down to vacuum.
                s.volume_macro_majorants[i++] = rate > 0 ? std::max(2e-6f, rate) : 0;
            }
}

float eval_procedural_cloudscape_density(const GpuMedium& m, const Vec3f& p) noexcept {
    Vec3f lo = from_gpu_vec3(m.bounds_min);
    Vec3f uvw = (p - lo) / (from_gpu_vec3(m.bounds_max) - lo);
    return is_finite(uvw) ? cloud_density(m, uvw) : 0;
}

} // namespace lucent
