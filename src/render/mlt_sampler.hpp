#pragma once

#include <lucent/core/sampler.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace lucent::detail {

struct PrimarySample {
    float value = 0.0f;
    uint64_t last_mod_iter = 0;
    float value_backup = 0.0f;
    uint64_t last_mod_backup = 0;
};

class MLTSampler {
public:
    explicit MLTSampler(PCG32 rng) : m_rng(rng) {}

    void reseed(PCG32 rng) noexcept { m_rng = rng; }

    void start_iteration(bool large_step) noexcept {
        m_large_step = large_step;
        ++m_iteration;
        m_dimension = 0;
        m_previous_size = m_samples.size();
    }

    [[nodiscard]] float next_1d() {
        if (m_dimension == m_samples.size()) m_samples.emplace_back();
        auto& sample = m_samples[m_dimension++];
        sample.value_backup = sample.value;
        sample.last_mod_backup = sample.last_mod_iter;
        if (m_large_step) {
            sample.value = m_rng.next_float();
        } else {
            // A shorter accepted path may have skipped this coordinate. Reconstruct
            // its last independent draw and apply each intervening small mutation.
            if (!sample.last_mod_iter || sample.last_mod_iter < m_last_large_step) {
                sample.value = m_rng.next_float();
                sample.last_mod_iter = m_last_large_step;
            }
            for (auto i = sample.last_mod_iter; i < m_iteration; ++i) {
                sample.value = perturb(sample.value);
            }
        }
        sample.last_mod_iter = m_iteration;
        return sample.value;
    }

    [[nodiscard]] Vec2f next_2d() { return {next_1d(), next_1d()}; }

    void accept() noexcept {
        if (m_large_step) m_last_large_step = m_iteration;
    }

    void reject() {
        m_samples.resize(m_previous_size);
        for (size_t i = 0; i < std::min(m_dimension, m_previous_size); ++i) {
            auto& sample = m_samples[i];
            sample.value = sample.value_backup;
            sample.last_mod_iter = sample.last_mod_backup;
        }
        --m_iteration;
    }

    [[nodiscard]] std::span<const PrimarySample> samples() const noexcept { return m_samples; }

private:
    float perturb(float value) noexcept {
        constexpr float s1 = 1.0f / 1024.0f, s2 = 1.0f / 64.0f;
        float dv = s2 * std::exp(-std::log(s2 / s1) * m_rng.next_float());
        value += m_rng.next_float() < 0.5f ? -dv : dv;
        return std::min(value - std::floor(value), kOneMinusEpsilon);
    }

    PCG32 m_rng;
    std::vector<PrimarySample> m_samples;
    size_t m_dimension = 0;
    size_t m_previous_size = 0;
    uint64_t m_iteration = 0;
    uint64_t m_last_large_step = 0;
    bool m_large_step = true;
};

} // namespace lucent::detail
