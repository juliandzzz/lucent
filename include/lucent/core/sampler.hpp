#pragma once

#include <lucent/core/math.hpp>
#include <lucent/core/sobol.h>

#include <array>
#include <cstdint>

namespace lucent {

// Fast PCG32 PRNG (O'Neill 2014), zero heap allocation, value type
class PCG32 {
public:
    constexpr PCG32() = default;
    constexpr explicit PCG32(uint64_t seed, uint64_t seq = 1u) { seed_rng(seed, seq); }

    constexpr void seed_rng(uint64_t initstate, uint64_t initseq = 1u) noexcept {
        m_state = 0u;
        m_inc = (initseq << 1u) | 1u;
        next_uint();
        m_state += initstate;
        next_uint();
    }

    constexpr uint32_t next_uint() noexcept {
        uint64_t oldstate = m_state;
        m_state = oldstate * 6364136223846793005ULL + m_inc;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    }

    [[nodiscard]] constexpr float next_float() noexcept {
        return std::min(static_cast<float>(next_uint() >> 8) * (1.0f / 16777216.0f), kOneMinusEpsilon);
    }

private:
    uint64_t m_state = 0x853c49e6748fea9bULL;
    uint64_t m_inc = 0xda3e39cb94b95bdbULL;
};

inline constexpr std::array<uint32_t, 64> kFirstPrimes = {
    2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,  61,  67,  71,  73,  79,
    83,  89,  97,  101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311};

[[nodiscard]] inline uint32_t hash_u32(uint32_t x) noexcept { return sobol::hash(x); }

// Radical inverse in arbitrary prime base with Cranley-Patterson / digit-shift scrambling
[[nodiscard]] inline float scrambled_radical_inverse(uint32_t base, uint64_t index, uint32_t scramble) noexcept {
    double inv_base = 1.0 / static_cast<double>(base);
    double inv_base_n = 1.0;
    uint64_t reversed = 0;
    uint64_t n = index;
    uint32_t digit_idx = 0;
    while (n > 0 && digit_idx < 32) {
        uint64_t next = n / base;
        uint32_t digit = static_cast<uint32_t>(n - next * base);
        // Deterministic per-digit permutation preserving stratification
        uint32_t perm = (digit + hash_u32(scramble ^ (digit_idx * 0x9e3779b9u))) % base;
        reversed = reversed * base + perm;
        inv_base_n *= inv_base;
        n = next;
        ++digit_idx;
    }
    double val = static_cast<double>(reversed) * inv_base_n;
    // Cranley-Patterson rotation
    double shift = static_cast<double>(hash_u32(scramble ^ 0xa5a5a5a5u) >> 8) * (1.0 / 16777216.0);
    val += shift;
    if (val >= 1.0) val -= 1.0;
    return std::min(static_cast<float>(val), kOneMinusEpsilon);
}

enum class SamplerKind : uint32_t {
    Independent = 0,
    Halton = 1,
    Stratified = 2,
    Sobol = 3,
};

// Store the actual random inputs, not a salted derivative of the first epoch.
class SobolPages {
public:
    [[nodiscard]] static SobolPages fresh();

    template <class Generator> static SobolPages draw(Generator& words) {
        SobolPages pages;
        auto fill = [&](sobol::Page& p, uint32_t epoch) {
            // Disjoint key domains, even on a random collision. Shift tags occupy
            // a discarded bit so all 24 output bits remain free.
            for (auto& k : p.index)
                k = (uint32_t(words()) & ~0x10000u) | (epoch << 16);
            for (auto& k : p.owen)
                k = (uint32_t(words()) & ~0x10000u) | (epoch << 16);
            for (auto& s : p.shift)
                s = (uint32_t(words()) & ~3u) | epoch;
            p.seed = (uint32_t(words()) & ~3u) | epoch;
            p.child_seed = (uint32_t(words()) & ~3u) | epoch | 2u;
            for (auto& s : p.child_shift)
                s = (uint32_t(words()) & ~3u) | epoch | 2u;
        };
        fill(pages.m_base, 0);
        fill(pages.m_refinement, 1);
        return pages;
    }

    [[nodiscard]] const sobol::Page& base() const { return m_base; }
    [[nodiscard]] const sobol::Page& refinement() const { return m_refinement; }

private:
    SobolPages() = default;
    sobol::Page m_base, m_refinement;
};

// Non-virtual value-semantic sampler (zero heap allocation, zero virtual dispatch)
class Sampler {
public:
    constexpr Sampler() = default;
    explicit Sampler(SamplerKind kind, uint32_t seed = 1337u, uint32_t total_spp = 1u, bool blue_noise = true)
        : m_kind(kind), m_base_seed(seed), m_total_spp(std::max(1u, total_spp)),
          m_mask(kind == SamplerKind::Sobol && blue_noise ? &sobol::blue_mask() : nullptr) {
        m_strata_n = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<double>(m_total_spp))));
    }

    explicit Sampler(const sobol::Page& page, bool blue_noise = true)
        : Sampler(SamplerKind::Sobol, page.seed, 1, blue_noise) {
        m_page = &page;
    }

    void start_pixel_sample(Vec2i pixel, uint32_t sample_index) noexcept {
        m_sample_index = sample_index;
        m_dim = 0;
        const uint32_t address = uint32_t(pixel.x) * 73856093u ^ uint32_t(pixel.y) * 19349663u;
        const uint32_t h = hash_u32(address ^ m_base_seed);
        m_pixel_hash = m_kind == SamplerKind::Sobol ? address : h;
        if (m_mask) m_screen = sobol::screen_address(uint32_t(pixel.x), uint32_t(pixel.y));
        uint64_t s = (uint64_t(h) << 32) | uint64_t(sample_index + 1u);
        m_rng.seed_rng(s, static_cast<uint64_t>(m_base_seed) * 2u + 1u);
    }

    // The first suffix consumes the unused scatter/RR coordinates of the parent. The second
    // gets its own digital shifts and tail, with the same semantic depth and sample index.
    [[nodiscard]] Sampler fork() const noexcept {
        Sampler child = *this;
        child.m_child = true;
        child.m_pixel_hash = sobol::child_pixel(m_pixel_hash);
        child.m_base_seed = sobol::child_seed(m_base_seed, m_page);
        const auto h =
            m_kind == SamplerKind::Sobol ? hash_u32(child.m_pixel_hash ^ child.m_base_seed) : child.m_pixel_hash;
        child.m_rng.seed_rng((uint64_t(h) << 32) | uint64_t(m_sample_index + 1u),
                             uint64_t(child.m_base_seed) * 2u + 1u);
        return child;
    }

    void seed_raw(uint64_t seed, uint64_t seq = 1u) noexcept {
        m_kind = SamplerKind::Independent;
        m_rng.seed_rng(seed, seq);
    }

    // After the camera, variable-length work (visibility, tracking, SSS) uses
    // only the PCG tail. Fixed eye decisions address their own slots by depth.
    void start_auxiliary() noexcept {
        if (m_kind == SamplerKind::Sobol) m_dim = sobol::Dimensions;
    }

    [[nodiscard]] float at_1d(uint32_t d) noexcept {
        return m_kind == SamplerKind::Sobol ? sobol_sample(d) : next_1d();
    }

    [[nodiscard]] Vec2f at_2d(uint32_t d) noexcept {
        if (m_kind != SamplerKind::Sobol) return next_2d();
        if (d >= sobol::Dimensions) return {m_rng.next_float(), m_rng.next_float()};
        return {sobol_sample(d), sobol_sample(d + 1)};
    }

    [[nodiscard]] float next_1d() noexcept {
        uint32_t d = m_dim++;
        if (m_kind == SamplerKind::Sobol) return sobol_sample(d);
        if (m_kind == SamplerKind::Halton && d < kFirstPrimes.size()) {
            return scrambled_radical_inverse(kFirstPrimes[d], m_sample_index, m_pixel_hash ^ (d * 2654435761u));
        }
        if (m_kind == SamplerKind::Stratified && d < 16) {
            uint32_t stratum = (m_sample_index + hash_u32(m_pixel_hash ^ (d * 0x9e3779b9u))) % m_total_spp;
            return std::min((static_cast<float>(stratum) + m_rng.next_float()) / static_cast<float>(m_total_spp),
                            kOneMinusEpsilon);
        }
        return m_rng.next_float();
    }

    [[nodiscard]] Vec2f next_2d() noexcept {
        if (m_kind == SamplerKind::Sobol) m_dim += m_dim & 1u;
        if (m_kind == SamplerKind::Stratified && m_dim < 16) {
            uint32_t d = m_dim;
            m_dim += 2;
            uint32_t total = m_strata_n * m_strata_n;
            uint32_t idx = (m_sample_index + hash_u32(m_pixel_hash ^ (d * 0x9e3779b9u))) % total;
            uint32_t sx = idx % m_strata_n;
            uint32_t sy = idx / m_strata_n;
            float inv = 1.0f / static_cast<float>(m_strata_n);
            return {
                std::min((static_cast<float>(sx) + m_rng.next_float()) * inv, kOneMinusEpsilon),
                std::min((static_cast<float>(sy) + m_rng.next_float()) * inv, kOneMinusEpsilon),
            };
        }
        return {next_1d(), next_1d()};
    }

    [[nodiscard]] SamplerKind kind() const noexcept { return m_kind; }
    [[nodiscard]] uint32_t dimension() const noexcept { return m_dim; }

private:
    [[nodiscard]] float sobol_sample(uint32_t d) noexcept {
        if (d >= sobol::Dimensions) return m_rng.next_float();
        return sobol::sample(m_sample_index, d, m_base_seed, m_pixel_hash, m_screen, m_page, m_mask, m_child);
    }

    SamplerKind m_kind = SamplerKind::Independent;
    uint32_t m_base_seed = 1337u;
    uint32_t m_total_spp = 1u;
    uint32_t m_strata_n = 1u;
    uint32_t m_sample_index = 0u;
    uint32_t m_dim = 0u;
    uint32_t m_pixel_hash = 0u;
    uint32_t m_screen = 0;
    const sobol::Page* m_page = nullptr;
    const sobol::Mask* m_mask = nullptr;
    bool m_child = false;
    PCG32 m_rng{};
};

} // namespace lucent
