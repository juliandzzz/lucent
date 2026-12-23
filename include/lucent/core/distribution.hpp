#pragma once

#include <lucent/core/math.hpp>

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace lucent {

// Fully owning 1D discrete/piecewise-constant distribution with CDF + Walker-Vose Alias Table.
// Safe to move/copy; zero dangling spans; safe at u == 1.0f.
class Distribution1D {
public:
    Distribution1D() = default;
    explicit Distribution1D(std::span<const float> values) { build(values); }

    void build(std::span<const float> values) {
        const size_t n = values.size();
        m_func.assign(n, 0.0f);
        m_cdf.assign(n + 1, 0.0f);
        m_alias_prob.assign(n, 1.0f);
        m_alias_idx.assign(n, 0u);
        m_integral = 0.0f;
        if (n == 0) return;

        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float v = std::max(0.0f, std::isfinite(values[i]) ? values[i] : 0.0f);
            m_func[i] = v;
            sum += static_cast<double>(v);
            m_cdf[i + 1] = static_cast<float>(sum);
        }
        m_integral = static_cast<float>(sum / static_cast<double>(n));
        if (sum > 0.0) {
            double inv_sum = 1.0 / sum;
            for (size_t i = 1; i < n; ++i)
                m_cdf[i] = static_cast<float>(static_cast<double>(m_cdf[i]) * inv_sum);
            m_cdf[n] = 1.0f;
        } else {
            for (size_t i = 0; i <= n; ++i)
                m_cdf[i] = static_cast<float>(i) / static_cast<float>(n);
        }

        // Build O(1) Walker-Vose alias table
        std::vector<float> scaled(n, 1.0f);
        std::vector<uint32_t> small_q, large_q;
        small_q.reserve(n);
        large_q.reserve(n);
        if (sum > 0.0) {
            double factor = static_cast<double>(n) / sum;
            for (size_t i = 0; i < n; ++i) {
                scaled[i] = static_cast<float>(static_cast<double>(m_func[i]) * factor);
                if (scaled[i] < 1.0f)
                    small_q.push_back(static_cast<uint32_t>(i));
                else
                    large_q.push_back(static_cast<uint32_t>(i));
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                m_alias_prob[i] = 1.0f;
                m_alias_idx[i] = static_cast<uint32_t>(i);
            }
            return;
        }
        while (!small_q.empty() && !large_q.empty()) {
            uint32_t s = small_q.back();
            small_q.pop_back();
            uint32_t l = large_q.back();
            large_q.pop_back();
            m_alias_prob[s] = scaled[s];
            m_alias_idx[s] = l;
            scaled[l] = (scaled[l] + scaled[s]) - 1.0f;
            if (scaled[l] < 1.0f)
                small_q.push_back(l);
            else
                large_q.push_back(l);
        }
        for (uint32_t l : large_q) {
            m_alias_prob[l] = 1.0f;
            m_alias_idx[l] = l;
        }
        for (uint32_t s : small_q) {
            m_alias_prob[s] = 1.0f;
            m_alias_idx[s] = s;
        }
    }

    [[nodiscard]] size_t size() const noexcept { return m_func.size(); }
    [[nodiscard]] bool empty() const noexcept { return m_func.empty(); }
    [[nodiscard]] float integral() const noexcept { return m_integral; }
    [[nodiscard]] std::span<const float> func() const noexcept { return m_func; }
    [[nodiscard]] std::span<const float> cdf() const noexcept { return m_cdf; }
    [[nodiscard]] std::span<const float> alias_prob() const noexcept { return m_alias_prob; }
    [[nodiscard]] std::span<const uint32_t> alias_idx() const noexcept { return m_alias_idx; }

    [[nodiscard]] float discrete_pmf(size_t idx) const noexcept {
        if (m_func.empty() || idx >= m_func.size()) return 0.0f;
        if (m_integral <= 0.0f) return 1.0f / static_cast<float>(m_func.size());
        return m_func[idx] / (m_integral * static_cast<float>(m_func.size()));
    }

    [[nodiscard]] float continuous_pdf(float u) const noexcept {
        if (m_func.empty()) return 0.0f;
        if (m_integral <= 0.0f) return 1.0f;
        size_t idx = std::min(static_cast<size_t>(clamp01(u) * static_cast<float>(m_func.size())), m_func.size() - 1);
        return m_func[idx] / m_integral;
    }

    [[nodiscard]] uint32_t sample_discrete(float u, float* out_pmf = nullptr,
                                           float* u_remapped = nullptr) const noexcept {
        if (m_func.empty()) {
            if (out_pmf) *out_pmf = 0.0f;
            return 0u;
        }
        u = std::clamp(u, 0.0f, kOneMinusEpsilon);
        auto it = std::upper_bound(m_cdf.begin(), m_cdf.end(), u);
        size_t idx = static_cast<size_t>(std::max<ptrdiff_t>(0, (it - m_cdf.begin()) - 1));
        idx = std::min(idx, m_func.size() - 1);
        if (out_pmf) *out_pmf = discrete_pmf(idx);
        if (u_remapped) {
            float denom = m_cdf[idx + 1] - m_cdf[idx];
            *u_remapped = denom > 0.0f ? clamp01((u - m_cdf[idx]) / denom) : 0.0f;
        }
        return static_cast<uint32_t>(idx);
    }

    [[nodiscard]] float sample_continuous(float u, float* out_pdf = nullptr,
                                          uint32_t* out_idx = nullptr) const noexcept {
        if (m_func.empty()) {
            if (out_pdf) *out_pdf = 0.0f;
            return 0.0f;
        }
        u = std::clamp(u, 0.0f, kOneMinusEpsilon);
        auto it = std::upper_bound(m_cdf.begin(), m_cdf.end(), u);
        size_t idx = static_cast<size_t>(std::max<ptrdiff_t>(0, (it - m_cdf.begin()) - 1));
        idx = std::min(idx, m_func.size() - 1);
        float du = u - m_cdf[idx];
        float denom = m_cdf[idx + 1] - m_cdf[idx];
        if (denom > 0.0f)
            du /= denom;
        else
            du = 0.0f;
        if (out_pdf) *out_pdf = m_integral > 0.0f ? (m_func[idx] / m_integral) : 1.0f;
        if (out_idx) *out_idx = static_cast<uint32_t>(idx);
        return (static_cast<float>(idx) + du) / static_cast<float>(m_func.size());
    }

    [[nodiscard]] uint32_t sample_alias(float u, float* out_pmf = nullptr) const noexcept {
        if (m_func.empty()) {
            if (out_pmf) *out_pmf = 0.0f;
            return 0u;
        }
        float scaled = std::clamp(u, 0.0f, kOneMinusEpsilon) * static_cast<float>(m_func.size());
        uint32_t bin = std::min(static_cast<uint32_t>(scaled), static_cast<uint32_t>(m_func.size() - 1));
        float frac = scaled - static_cast<float>(bin);
        uint32_t idx = (frac < m_alias_prob[bin]) ? bin : m_alias_idx[bin];
        if (out_pmf) *out_pmf = discrete_pmf(idx);
        return idx;
    }

private:
    std::vector<float> m_func;
    std::vector<float> m_cdf;
    std::vector<float> m_alias_prob;
    std::vector<uint32_t> m_alias_idx;
    float m_integral = 0.0f;
};

// Fully owning 2D piecewise-constant distribution for Environment Maps & Custom Bokeh
class Distribution2D {
public:
    Distribution2D() = default;
    Distribution2D(std::span<const float> data, uint32_t width, uint32_t height) { build(data, width, height); }

    void build(std::span<const float> data, uint32_t width, uint32_t height) {
        m_width = width;
        m_height = height;
        m_conditionals.clear();
        if (width == 0 || height == 0 || data.size() < static_cast<size_t>(width) * height) {
            m_marginal = Distribution1D{};
            return;
        }
        m_conditionals.resize(height);
        std::vector<float> row_integrals(height, 0.0f);
        for (uint32_t y = 0; y < height; ++y) {
            m_conditionals[y].build(data.subspan(static_cast<size_t>(y) * width, width));
            row_integrals[y] = m_conditionals[y].integral();
        }
        m_marginal.build(row_integrals);
    }

    [[nodiscard]] bool empty() const noexcept { return m_width == 0 || m_height == 0; }
    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }
    [[nodiscard]] float integral() const noexcept { return m_marginal.integral(); }
    [[nodiscard]] const Distribution1D& marginal() const noexcept { return m_marginal; }
    [[nodiscard]] const std::vector<Distribution1D>& conditionals() const noexcept { return m_conditionals; }

    [[nodiscard]] Vec2f sample_continuous(Vec2f u, float* out_pdf = nullptr) const noexcept {
        if (empty()) {
            if (out_pdf) *out_pdf = 0.0f;
            return {0.0f, 0.0f};
        }
        float pdf_v = 0.0f, pdf_u = 0.0f;
        uint32_t row = 0;
        float v = m_marginal.sample_continuous(u.y, &pdf_v, &row);
        row = std::min(row, m_height - 1);
        float su = m_conditionals[row].sample_continuous(u.x, &pdf_u);
        if (out_pdf) *out_pdf = pdf_u * pdf_v;
        return {su, v};
    }

    [[nodiscard]] float pdf(Vec2f uv) const noexcept {
        if (empty()) return 0.0f;
        uint32_t iu = std::min(static_cast<uint32_t>(clamp01(uv.x) * static_cast<float>(m_width)), m_width - 1);
        uint32_t iv = std::min(static_cast<uint32_t>(clamp01(uv.y) * static_cast<float>(m_height)), m_height - 1);
        if (m_marginal.integral() <= 0.0f) return 1.0f;
        return m_conditionals[iv].func()[iu] / m_marginal.integral();
    }

private:
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    Distribution1D m_marginal;
    std::vector<Distribution1D> m_conditionals;
};

} // namespace lucent
