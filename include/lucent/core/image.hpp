#pragma once

#include <lucent/core/aov_pass.h>
#include <lucent/core/color.hpp>
#include <lucent/core/math.hpp>
#include <lucent/core/types.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <vector>

namespace lucent {

class Image {
public:
    Image() = default;
    Image(uint32_t width, uint32_t height, Color3f fill = Color3f::black())
        : m_width(width), m_height(height), m_pixels(static_cast<size_t>(width) * height, fill) {}

    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }
    [[nodiscard]] bool empty() const noexcept { return m_pixels.empty(); }
    [[nodiscard]] size_t pixel_count() const noexcept { return m_pixels.size(); }

    [[nodiscard]] Color3f& at(uint32_t x, uint32_t y) noexcept {
        return m_pixels[static_cast<size_t>(y) * m_width + x];
    }
    [[nodiscard]] const Color3f& at(uint32_t x, uint32_t y) const noexcept {
        return m_pixels[static_cast<size_t>(y) * m_width + x];
    }
    [[nodiscard]] std::vector<Color3f>& pixels() noexcept { return m_pixels; }
    [[nodiscard]] const std::vector<Color3f>& pixels() const noexcept { return m_pixels; }

    void fill(Color3f c) noexcept { std::fill(m_pixels.begin(), m_pixels.end(), c); }

    [[nodiscard]] static Result<Image> load(const std::filesystem::path& path, bool is_linear = false);
    [[nodiscard]] Result<void> save(const std::filesystem::path& path) const;
    [[nodiscard]] Result<void> save_exr(const std::filesystem::path& path) const;
    [[nodiscard]] Result<void> save_png(const std::filesystem::path& path, bool apply_srgb = true) const;

private:
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    std::vector<Color3f> m_pixels;
};

struct AovBuffers {
    Image beauty;
    Image albedo, normal;             // First rough surface along the sampled specular chain.
    Image first_albedo, first_normal; // Camera-facing surface, even for mirrors and glass.
    std::array<Image, LU_AOV_PASS_COUNT> split;
    Image rse; // Eye-sample luminance relative standard error; negative if unavailable.
    std::vector<float> demod_weight;

    [[nodiscard]] Image& pass(GpuAovPass p) noexcept { return split[p]; }
    [[nodiscard]] const Image& pass(GpuAovPass p) const noexcept { return split[p]; }
    [[nodiscard]] Image& diffuse() noexcept { return split[LU_AOV_PASS_DIFFUSE]; }
    [[nodiscard]] const Image& diffuse() const noexcept { return split[LU_AOV_PASS_DIFFUSE]; }
    [[nodiscard]] Image& caustic() noexcept { return split[LU_AOV_PASS_CAUSTIC]; }
    [[nodiscard]] const Image& caustic() const noexcept { return split[LU_AOV_PASS_CAUSTIC]; }
    [[nodiscard]] Image& transmission() noexcept { return split[LU_AOV_PASS_TRANSMISSION]; }
    [[nodiscard]] const Image& transmission() const noexcept { return split[LU_AOV_PASS_TRANSMISSION]; }
    [[nodiscard]] Image& specular() noexcept { return split[LU_AOV_PASS_SPECULAR]; }
    [[nodiscard]] const Image& specular() const noexcept { return split[LU_AOV_PASS_SPECULAR]; }
    [[nodiscard]] Image& subsurface() noexcept { return split[LU_AOV_PASS_SUBSURFACE]; }
    [[nodiscard]] const Image& subsurface() const noexcept { return split[LU_AOV_PASS_SUBSURFACE]; }
    [[nodiscard]] Image& volume() noexcept { return split[LU_AOV_PASS_VOLUME]; }
    [[nodiscard]] const Image& volume() const noexcept { return split[LU_AOV_PASS_VOLUME]; }
    [[nodiscard]] Image& emission() noexcept { return split[LU_AOV_PASS_EMISSION]; }
    [[nodiscard]] const Image& emission() const noexcept { return split[LU_AOV_PASS_EMISSION]; }

    AovBuffers() = default;
    AovBuffers(uint32_t w, uint32_t h, bool with_aux = true, bool with_split = false) : beauty(w, h) {
        if (!with_aux) return;
        albedo = Image(w, h);
        normal = Image(w, h);
        if (!with_split) return;
        first_albedo = Image(w, h);
        first_normal = Image(w, h);
        rse = Image(w, h, Color3f(-1));
        demod_weight.assign(beauty.pixel_count(), 1.0f);
        for (auto& img : split)
            img = Image(w, h);
    }

    // Resolve coherence before unit normalization erases the angular spread of a mixed pixel.
    void resolve_guides(size_t i, float hits, Color3f a, Color3f n, Color3f first_a, Color3f first_n,
                        Vec2f first_luma_sums, float demod_fraction) {
        const float denom = std::max(hits, 1.0f);
        auto store = [&](Image& color, Image& direction, Color3f sum_a, Color3f sum_n) {
            color.pixels()[i] = sum_a / denom;
            const auto mean = sum_n / denom;
            const float len = length(Vec3f{mean.r, mean.g, mean.b});
            direction.pixels()[i] = len > 1e-4f ? mean / len : mean;
            return len;
        };
        store(albedo, normal, a, n);
        if (demod_weight.empty()) return;
        const float len = store(first_albedo, first_normal, first_a, first_n);
        const auto moments = first_luma_sums / denom;
        const float sigma = safe_sqrt(moments.y - sqr(moments.x));
        auto smoothstep = [](float lo, float hi, float x) {
            const float t = clamp01((x - lo) / (hi - lo));
            return t * t * (3 - 2 * t);
        };
        demod_weight[i] = demod_fraction * smoothstep(0.65f, 0.92f, len) * (1 - smoothstep(0.08f, 0.25f, sigma));
    }

    [[nodiscard]] bool has_split_aovs() const noexcept {
        return !beauty.empty() && std::ranges::all_of(split, [&](const Image& image) {
            return image.width() == beauty.width() && image.height() == beauty.height();
        });
    }

    [[nodiscard]] float hard_share(size_t i) const noexcept {
        if (!has_split_aovs()) return 0;
        const auto hard = specular().pixels()[i] + caustic().pixels()[i] + transmission().pixels()[i];
        return clamp01(hard.luminance() / std::max(1e-4f, beauty.pixels()[i].luminance()));
    }
};

} // namespace lucent
