#include <lucent/postprocess/postprocess.hpp>
#include <lucent/core/thread_pool.hpp>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <vector>

namespace lucent {

ToneMapOperator parse_tonemap_operator(std::string_view name) noexcept {
    auto is = [&](std::string_view key) {
        return std::ranges::equal(name, key, [](unsigned char a, char b) { return std::tolower(a) == b; });
    };
    if (is("none")) return ToneMapOperator::None;
    if (is("reinhard")) return ToneMapOperator::Reinhard;
    if (is("agx")) return ToneMapOperator::AgX;
    if (is("uncharted2")) return ToneMapOperator::Uncharted2;
    return ToneMapOperator::ACES;
}

Image apply_bloom(const Image& hdr, float threshold, float intensity, uint32_t radius) {
    if (hdr.empty() || intensity <= 0.0f || radius == 0) return hdr;
    const auto w = hdr.width(), h = hdr.height();
    const int64_t extent = std::min(radius, std::max(w, h));
    const float sigma = std::max(0.5f, extent / 3.0f);
    std::vector<float> weights(extent + 1);
    float sum = 0.0f;
    for (int64_t i = 0; i <= extent; ++i) {
        weights[i] = std::exp(-0.5f * sqr(i / sigma));
        sum += (i == 0 ? 1.0f : 2.0f) * weights[i];
    }
    for (float& weight : weights)
        weight /= sum;

    threshold = std::max(0.0f, threshold);
    const float knee = 0.5f * threshold;
    Image bright(w, h), horizontal(w, h);
    parallel_for(h, [&](uint32_t y, uint32_t) {
        for (uint32_t x = 0; x < w; ++x) {
            const Color3f c = hdr.at(x, y);
            const float lum = c.luminance();
            if (lum <= threshold - knee) continue;
            float excess = lum - threshold;
            if (excess < knee) excess = sqr(excess + knee) / (4.0f * knee);
            bright.at(x, y) = c * (excess / lum);
        }
    });
    parallel_for(h, [&](uint32_t y, uint32_t) {
        for (uint32_t x = 0; x < w; ++x) {
            Color3f blurred;
            for (int64_t i = -extent; i <= extent; ++i) {
                const auto sx = std::clamp<int64_t>(x + i, 0, w - 1);
                blurred += bright.at(sx, y) * weights[std::abs(i)];
            }
            horizontal.at(x, y) = blurred;
        }
    });
    parallel_for(h, [&](uint32_t y, uint32_t) {
        for (uint32_t x = 0; x < w; ++x) {
            Color3f blurred;
            for (int64_t i = -extent; i <= extent; ++i) {
                const auto sy = std::clamp<int64_t>(y + i, 0, h - 1);
                blurred += horizontal.at(x, sy) * weights[std::abs(i)];
            }
            bright.at(x, y) = hdr.at(x, y) + blurred * intensity;
        }
    });
    return bright;
}

namespace {

float agx_contrast(float value) {
    // AgX base contrast fit in the log2 exposure window [-12.47393, 4.02607].
    const float x = clamp01((std::log2(std::max(value, 1e-10f)) + 12.47393f) / 16.5f);
    return (((((15.5f * x - 40.14f) * x + 31.96f) * x - 6.868f) * x + 0.4298f) * x + 0.1191f) * x - 0.00232f;
}

Color3f agx(Color3f c) {
    // Linear sRGB inset and inverse outset. PNG encoding applies the display transfer later.
    const float r = agx_contrast(0.84247906f * c.r + 0.07843360f * c.g + 0.07922375f * c.b);
    const float g = agx_contrast(0.04232824f * c.r + 0.87846864f * c.g + 0.07916613f * c.b);
    const float b = agx_contrast(0.04237565f * c.r + 0.07843360f * c.g + 0.87914297f * c.b);
    return {
        std::pow(clamp01(1.19687901f * r - 0.09802088f * g - 0.09902974f * b), 2.2f),
        std::pow(clamp01(-0.05289685f * r + 1.15190313f * g - 0.09896118f * b), 2.2f),
        std::pow(clamp01(-0.05297164f * r - 0.09804345f * g + 1.15107367f * b), 2.2f),
    };
}

constexpr float hable(float x) {
    return (x * (0.15f * x + 0.05f) + 0.004f) / (x * (0.15f * x + 0.50f) + 0.06f) - 0.02f / 0.30f;
}

Color3f tonemap(Color3f c, ToneMapOperator op) {
    switch (op) {
    case ToneMapOperator::None:
        return c;
    case ToneMapOperator::Reinhard:
        return c / (c + Color3f::white());
    case ToneMapOperator::AgX:
        return agx(c);
    case ToneMapOperator::ACES: {
        auto aces = [](float x) {
            if (x >= 8.0f) return 1.0f;
            return clamp01((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
        };
        return {aces(c.r), aces(c.g), aces(c.b)};
    }
    case ToneMapOperator::Uncharted2: {
        auto filmic = [](float x) { return clamp01(hable(std::min(11.2f, x)) / hable(11.2f)); };
        return {filmic(c.r), filmic(c.g), filmic(c.b)};
    }
    }
    return c;
}

float sample_channel(const Image& image, double x, double y, size_t channel) {
    x = std::clamp(x, 0.0, image.width() - 1.0);
    y = std::clamp(y, 0.0, image.height() - 1.0);
    const auto x0 = static_cast<uint32_t>(x), y0 = static_cast<uint32_t>(y);
    const auto x1 = std::min(x0 + 1, image.width() - 1), y1 = std::min(y0 + 1, image.height() - 1);
    return lerp(lerp(image.at(x0, y0)[channel], image.at(x1, y0)[channel], x - x0),
                lerp(image.at(x0, y1)[channel], image.at(x1, y1)[channel], x - x0), y - y0);
}

} // namespace

Image apply_tonemap(const Image& hdr, ToneMapOperator op, float exposure) {
    const float scale = std::exp2(exposure);
    Image output(hdr.width(), hdr.height());
    parallel_for(hdr.height(), [&](uint32_t y, uint32_t) {
        for (uint32_t x = 0; x < hdr.width(); ++x) {
            output.at(x, y) = tonemap((hdr.at(x, y) * scale).clamp_non_negative(), op);
        }
    });
    return output;
}

Image apply_lens_fx(const Image& img, float vignette, float chromatic_aberration) {
    vignette = clamp01(vignette);
    if (!std::isfinite(chromatic_aberration)) chromatic_aberration = 0.0f;
    if (img.empty() || (vignette == 0.0f && chromatic_aberration == 0.0f)) return img;
    const double cx = (img.width() - 1.0) * 0.5, cy = (img.height() - 1.0) * 0.5;
    const double corner = std::max(0.5, std::hypot(cx, cy));
    Image output(img.width(), img.height());
    parallel_for(img.height(), [&](uint32_t y, uint32_t) {
        for (uint32_t x = 0; x < img.width(); ++x) {
            const double dx = x - cx, dy = y - cy;
            const float radius = std::sqrt(dx * dx + dy * dy) / corner;
            auto c = img.at(x, y);
            if (chromatic_aberration != 0.0f) {
                const double shift = chromatic_aberration * sqr(radius);
                c.r = sample_channel(img, x + dx * shift, y + dy * shift, 0);
                c.b = sample_channel(img, x - dx * shift, y - dy * shift, 2);
            }
            output.at(x, y) = c * lerp(1.0f, sqr(std::cos(kHalfPi * radius)), vignette);
        }
    });
    return output;
}

Result<Image> run_postprocess(const AovBuffers& aovs, const PostProcessConfig& config) {
    if (aovs.beauty.empty()) return std::unexpected("Cannot postprocess an empty image");
    Image processed;
    const Image* hdr = &aovs.beauty;
    if (config.denoise && config.denoise_blend > 0.0f) {
        auto denoised = denoise_oidn_pipeline(aovs, config);
        if (!denoised) return std::unexpected(denoised.error());
        processed = std::move(*denoised);
        hdr = &processed;
    }
    if (config.bloom) {
        processed = apply_bloom(*hdr, config.bloom_threshold, config.bloom_intensity, config.bloom_radius);
        hdr = &processed;
    }
    auto result = apply_tonemap(*hdr, config.tonemap, config.exposure);
    if (config.vignette > 0.0f || config.chromatic_aberration != 0.0f) {
        return apply_lens_fx(result, config.vignette, config.chromatic_aberration);
    }
    return result;
}

} // namespace lucent
