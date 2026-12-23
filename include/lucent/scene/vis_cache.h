#pragma once

#ifndef __METAL_VERSION__
#include <lucent/scene/gpu_types.h>
#endif

#ifdef __METAL_VERSION__
namespace vis {
#define VIS_DEVICE device
#define VIS_THREAD thread
using Vector = float3;
using RGB = float3;
#else
#include <algorithm>
#ifndef __CUDA_ARCH__
#include <atomic>
#endif
#include <cmath>
#if !defined(__CUDACC__) && !defined(LUCENT_CUDA_SYNTAX_CHECK)
#include <lucent/core/color.hpp>
#include <lucent/core/math.hpp>
#endif
namespace lucent::vis {
#define VIS_DEVICE
#define VIS_THREAD
using std::clamp;
using std::min;
#if defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
using Vector = ::float3;
using RGB = ::float3;
LU_HD inline float abs(float x) { return fabsf(x); }
LU_HD inline float floor(float x) { return floorf(x); }
LU_HD inline float rint(float x) { return rintf(x); }
LU_HD inline float sqrt(float x) { return sqrtf(x); }
#else
using Vector = Vec3f;
using RGB = Color3f;
using std::abs;
using std::floor;
using std::rint;
using std::sqrt;
#endif
#endif

LU_HD inline float component(Vector v, lu_uint i) {
#if defined(__CUDACC__) || defined(LUCENT_CUDA_SYNTAX_CHECK)
    return i == 0 ? v.x : i == 1 ? v.y : v.z;
#else
    return v[i];
#endif
}

#if !defined(__METAL_VERSION__) && !defined(__CUDACC__) && !defined(LUCENT_CUDA_SYNTAX_CHECK)
LU_HD inline float component(RGB rgb, lu_uint i) { return rgb[i]; }
#endif

enum : lu_uint { tickets = 65536u, bank = 1792u, cell_count = 7u * bank, prior = 32u };

LU_HD inline bool eligible(lu_uint lights, lu_uint categories) {
    return lights >= 2 && lights <= LU_VIS_CACHE_MAX_LIGHTS && categories >= 2 && categories <= LU_VIS_CATEGORIES;
}

// A separate bank per oriented face (and one for volume events) prevents
// front/back leakage even on a hash collision. Keep 50 mm voxels in large scenes.
LU_HD inline lu_uint face(Vector n) {
    const lu_uint i = abs(n.x) >= abs(n.y) ? 0u : 1u;
    const lu_uint axis = abs(component(n, i)) >= abs(n.z) ? i : 2u;
    return 2u * axis + lu_uint(component(n, axis) < 0);
}

LU_HD inline lu_uint voxel(float x) { return lu_uint(lu_int(clamp(floor(20.0f * x + 0.5f), -1e9f, 1e9f))); }

LU_HD inline lu_uint index(Vector relative, lu_uint normal) {
    const lu_uint hash = voxel(relative.x) * 73856093u ^ voxel(relative.y) * 19349663u ^ voxel(relative.z) * 83492791u;
    return normal * bank + hash % bank;
}

LU_HD inline void accumulate(VIS_DEVICE GpuVisCell& cell, VIS_DEVICE lu_uint& sum, lu_uint value) {
#ifdef __METAL_VERSION__
    const lu_uint old =
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&sum), value, memory_order_relaxed);
    if (old + value < old)
        atomic_store_explicit(reinterpret_cast<device atomic_uint*>(&cell.overflow), 1u, memory_order_relaxed);
#elif defined(__CUDA_ARCH__)
    const lu_uint old = atomicAdd(&sum, value);
    if (old + value < old) {
        atomicExch(&sum, 0xFFFFFFFFu);
        atomicExch(&cell.overflow, 1u);
    }
#else
    const auto old = std::atomic_ref(sum).fetch_add(value, std::memory_order_relaxed);
    if (old + value < old) std::atomic_ref(cell.overflow).store(1u, std::memory_order_relaxed);
#endif
}

// The only pilot metadata carried past shade: face:3, category:5, sqrt RGB:24.
// Quantization and saturation apply to training only, never the film estimator.
struct Trial {
    lu_uint tag;
    float scale; // q_j / sum(analytic scores); the straight sample already includes MIS / A.
};

LU_HD inline lu_uint encode(Trial trial, RGB straight) {
    lu_uint word = trial.tag;
    for (lu_uint i = 0; i < 3; ++i) {
        const float x = component(straight, i) * trial.scale;
        const float v = x > 0 ? min(x, 1.0f) : 0.0f;
        word |= lu_uint(rint(255.0f * sqrt(v))) << (8u + 8u * i);
    }
    return word;
}

LU_HD inline void observe(VIS_DEVICE GpuVisCell* cells, Vector relative, lu_uint word, RGB tr) {
    float rgb[3];
    for (lu_uint i = 0; i < 3; ++i) {
        const float v = float((word >> (8u + 8u * i)) & 255u) / 255.0f;
        rgb[i] = v * v * component(tr, i);
    }
    const float y = 0.212671f * rgb[0] + 0.715160f * rgb[1] + 0.072169f * rgb[2];
    if (!(y > 0)) return;
    VIS_DEVICE auto& cell = cells[index(relative, (word >> 5u) & 7u)];
    accumulate(cell, cell.energy[word & 31u], lu_uint(rint(min(y, 1.0f) * 4095.0f)));
}

// Strictly positive counts for BOTH laws. In particular even an empirical zero
// gets one ticket, so flooring an odd half-count cannot violate the analytic guard.
LU_HD inline lu_uint cut(lu_uint k, lu_uint categories, float prefix, lu_uint last) {
    if (k + 1 == categories) return tickets;
    const lu_uint end = k + 1 + lu_uint(rint(float(tickets - categories) * prefix));
    return clamp(end, last + 1u, tickets - (categories - 1u - k));
}

#ifndef __METAL_VERSION__
// All backends call this once with all pilot workers drained. No per-path
// lookups of partial statistics and no writes during the independent restart.
LU_HD inline void freeze(GpuVisCell* cells, lu_uint categories) {
    for (lu_uint i = 0; i < cell_count; ++i) {
        auto& cell = cells[i];
        if (cell.overflow) continue;
        double total = 0, visits = 0;
        double mean[LU_VIS_CATEGORIES]{};
        for (lu_uint j = 0; j < categories; ++j) {
            if (!cell.visits[j]) continue;
            visits += cell.visits[j];
            mean[j] = double(cell.energy[j]) / cell.visits[j];
            total += mean[j];
        }
        if (!(total > 0)) continue;
        cell.alpha = lu_uint(std::round(0.5 * double(tickets) * visits / (visits + double(prior))));
        double prefix = 0;
        lu_uint last = 0;
        for (lu_uint j = 0; j < categories; ++j) {
            prefix += mean[j];
            const auto end = cut(j, categories, float(prefix / total), last);
            cell.energy[j] = end - last;
            last = end;
        }
    }
}
#endif

struct Replay {
    unsigned short q[16];
    LU_HD float pdf(lu_uint slot) const { return float(q[slot]) / float(tickets); }
};
static_assert(sizeof(Replay) == 32, "Light replay layout mismatch");

struct Draw {
    lu_uint category;
    float probability;
};

// Build the actual proposal and its reciprocal BSDF-hit law in the same pass.
// The carry rounds cumulative mixture cuts, exactly conserving all 65536 tickets.
LU_HD inline Draw select(lu_uint categories, VIS_THREAD const float* global, VIS_THREAD const float* score, float inv_s,
                         VIS_THREAD const unsigned char* slots, float u, VIS_THREAD Replay& replay,
                         VIS_DEVICE const GpuVisCell* frozen) {
    const lu_uint alpha = frozen ? frozen->alpha : 0u;
    const lu_uint ticket = min(lu_uint(u * float(tickets)), tickets - 1u);
    lu_uint last = 0, carry = tickets / 2, sum = 0;
    float prefix = 0;
    Draw draw{};
    for (lu_uint k = 0; k < categories; ++k) {
        const float q = inv_s > 0 ? 0.25f * global[k] + 0.75f * score[k] * inv_s : global[k];
        prefix = min(1.0f, prefix + q);
        const lu_uint end = cut(k, categories, prefix, last);
        lu_uint count = end - last;
        last = end;
        if (alpha) {
            // Each count <= 65535, hence the convex numerator plus carry fits uint32.
            const lu_uint mixed = (tickets - alpha) * count + alpha * frozen->energy[k] + carry;
            carry = mixed % tickets;
            count = mixed / tickets;
        }
        if (slots[k] < 16u) replay.q[slots[k]] = static_cast<unsigned short>(count);
        if (ticket >= sum && ticket < sum + count) draw = {k, float(count) / float(tickets)};
        sum += count;
    }
    return draw;
}

LU_HD inline Trial visit(VIS_DEVICE GpuVisCell& cell, lu_uint normal, Draw draw, float inv_s) {
    // Count before endpoint/BSDF rejection or queue compaction, including all null draws.
    accumulate(cell, cell.visits[draw.category], 1u);
    return {(normal << 5u) | draw.category, draw.probability * inv_s};
}

#undef VIS_DEVICE
#undef VIS_THREAD
} // namespace vis
