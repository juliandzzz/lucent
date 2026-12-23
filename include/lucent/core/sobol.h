#pragma once

#ifndef LU_HD
#ifdef __CUDACC__
#define LU_HD __host__ __device__
#else
#define LU_HD
#endif
#endif

// Shared by C++, Metal and CUDA. All arithmetic wraps at 32 bits.
#ifdef __METAL_VERSION__
namespace sobol {
using Word = uint;
#else
#include <cstdint>
namespace lucent::sobol {
using Word = uint32_t;
#endif

enum : Word { Pairs = 64, Dimensions = 2 * Pairs, Side = 64, Camera = 8 };
enum CameraSlot : Word { Film = 0, Pupil = 2, Shutter = 4, Wavelength = 5, Ghost = 6 };
enum Slot : Word { Ticket, Coin, Scatter, Light = 4, Roulette = 6, Guide = 7 };

// One-based depth. Never wrap a long path back into the camera dimensions.
LU_HD inline Word bounce(Word depth, Slot slot) {
    return depth && depth < Dimensions / 8 ? 8 * depth + Word(slot) : Dimensions;
}

struct alignas(16) Page {
    Word index[Pairs], owen[Dimensions], shift[Dimensions];
    Word seed, child_seed;
    Word child_shift[Dimensions];
};
struct alignas(16) Mask {
    unsigned char tile[Camera][Side * Side];
};
struct alignas(16) Tables {
    Page base, refinement;
    Mask mask;
};
static_assert(sizeof(Tables) == 36384, "Sobol table layout mismatch");

#ifdef __METAL_VERSION__
using PagePtr = device const Page*;
using MaskPtr = device const Mask*;
#else
using PagePtr = const Page*;
using MaskPtr = const Mask*;
const Mask& blue_mask();
#endif

LU_HD inline Word hash(Word x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

LU_HD inline Word reverse(Word x) {
#ifdef __METAL_VERSION__
    return metal::reverse_bits(x);
#elif defined(__CUDA_ARCH__)
    return __brev(x);
#elif defined(__clang__)
    return __builtin_bitreverse32(x);
#else
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
    x = ((x & 0x00ff00ffu) << 8) | ((x >> 8) & 0x00ff00ffu);
    return (x << 16) | (x >> 16);
#endif
}

// Laine-Karras style nested permutation in reversed-digit order (Burley 2020).
LU_HD inline Word permute(Word x, Word key) {
    x ^= x * 0x3d20adeau;
    x = (x + key) * (key | 1u);
    x ^= x * 0x05526c56u;
    return x ^ (x * 0x53a22864u);
}

// The y direction matrix is Pascal mod 2. In reversed order, row i XORs
// all columns j with (i & j) == i; five butterfly steps replace 32 columns.
LU_HD inline Word pascal_transform(Word x) {
    x ^= (x >> 1) & 0x55555555u;
    x ^= (x >> 2) & 0x33333333u;
    x ^= (x >> 4) & 0x0f0f0f0fu;
    x ^= (x >> 8) & 0x00ff00ffu;
    return x ^ (x >> 16);
}

// A tile shares a high-byte salt and a toroidal translation. Independent
// high-byte pixel hashes here would undo the high-pass spatial correlation.
LU_HD inline Word screen_address(Word x, Word y) {
    const Word salt = hash((x / Side) * 73856093u ^ (y / Side) * 19349663u);
    return (salt & 0xff000000u) | (((y + (salt >> 6)) % Side) * Side + (x + salt) % Side);
}

// Domain-separate the second suffix without ever looking at the other epoch.
LU_HD inline Word child_pixel(Word pixel) { return pixel ^ 0xb5297a4du; }
LU_HD inline Word child_seed(Word seed, PagePtr page) { return page ? page->child_seed : seed ^ 0x68e31da4u; }

LU_HD inline float sample(Word index, Word d, Word seed, Word pixel, Word screen, PagePtr page, MaskPtr mask,
                          bool child = false) {
    const Word pair = d / 2;
    // The seed-only replay has 32 random bits. Conditional on the low byte of
    // z (the scramble selector), permute maps the remaining 24 bits bijectively
    // to the shift. This guarantees each marginal, not a product law across d.
    // Adaptive renders instead supply independent, full pages.
    const Word z = hash(seed + 0x9e3779b9u * pair);
    const Word ki = page ? page->index[pair] : hash((z & 255u) + 0x85ebca6bu * (pair + 1u));
    const Word ko = page ? page->owen[d] : hash((z & 255u) + 0xc2b2ae35u * (d + 1u));
    const Word shift = page ? (child ? page->child_shift[d] : page->shift[d]) : permute(z, 0x27d4eb2du * (d + 1u));
    const Word i = reverse(permute(reverse(index), ki));
    const Word bits = reverse(permute((d & 1u) ? pascal_transform(i) : i, ko));
    Word digital = hash(pixel ^ (0x85ebca6bu * (d + 1u)));
    if (mask && d < Camera) {
        const Word tile = mask->tile[d][screen & (Side * Side - 1)];
        digital = (digital & 0x00ffffffu) ^ (tile << 24) ^ (screen & 0xff000000u);
    }
    return float((bits ^ shift ^ digital) >> 8) * 0x1p-24f;
}

} // namespace sobol
