#include <lucent/postprocess/postprocess.hpp>

#if LUCENT_WITH_OIDN
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpedantic"
#endif
#include <OpenImageDenoise/oidn.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>
#endif

namespace lucent {

bool is_oidn_available() noexcept { return LUCENT_WITH_OIDN != 0; }

#if LUCENT_WITH_OIDN
namespace {

std::optional<std::string> oidn_error(oidn::DeviceRef& device, std::string_view step) {
    const char* message = nullptr;
    // A null device reports the per-thread error from newDevice.
    if (device.getError(message) == oidn::Error::None) return std::nullopt;
    return fmt::format("OIDN {}: {}", step, message ? message : "unknown error");
}

Result<oidn::DeviceRef> create_device(oidn::DeviceType type) {
    auto device = oidn::newDevice(type);
    if (auto error = oidn_error(device, "device creation")) return std::unexpected(*error);
    if (!device) return std::unexpected("OIDN returned no device");
    device.commit();
    if (auto error = oidn_error(device, "device commit")) return std::unexpected(*error);
    return device;
}

float nonnegative(float x) { return std::isfinite(x) ? std::max(0.0f, x) : 0.0f; }

Color3f radiance(Color3f c) { return {nonnegative(c.r), nonnegative(c.g), nonnegative(c.b)}; }

Color3f reflectance(Color3f c) {
    c = radiance(c);
    return {clamp01(c.r), clamp01(c.g), clamp01(c.b)};
}

Color3f unit_normal(Color3f n) {
    if (!n.is_finite()) return {};
    // Scale first to avoid overflow, preserving the zero background sentinel.
    const float scale = std::max({std::abs(n.r), std::abs(n.g), std::abs(n.b)});
    if (scale == 0.0f) return {};
    n = {n.r / scale, n.g / scale, n.b / scale};
    return n / std::sqrt(n.r * n.r + n.g * n.g + n.b * n.b);
}

Color3f modulation(Color3f albedo) {
    const auto a = reflectance(albedo);
    constexpr float floor = 0.01f;
    return {std::max(floor, a.r), std::max(floor, a.g), std::max(floor, a.b)};
}

// OIDN-owned shared storage is accessible to both host and device. Float3 has no Color3f padding.
struct PackedImage {
    oidn::BufferRef buffer;
    float* data;

    Color3f get(size_t i) const { return {data[3 * i], data[3 * i + 1], data[3 * i + 2]}; }
    void set(size_t i, Color3f c) {
        data[3 * i] = c.r;
        data[3 * i + 1] = c.g;
        data[3 * i + 2] = c.b;
    }
};

Result<PackedImage> allocate(oidn::DeviceRef& device, size_t count) {
    auto buffer = device.newBuffer(count * 3 * sizeof(float));
    if (auto error = oidn_error(device, "buffer allocation")) return std::unexpected(*error);
    if (!buffer) return std::unexpected("OIDN returned no buffer");
    auto* data = static_cast<float*>(buffer.getData());
    if (auto error = oidn_error(device, "buffer mapping")) return std::unexpected(*error);
    if (!data) return std::unexpected("OIDN cannot map buffer");
    return PackedImage{std::move(buffer), data};
}

void guard_fireflies(PackedImage& input, uint32_t width, uint32_t height) {
    if (width == 1 && height == 1) return;
    // Test against the original neighborhood so a correction cannot trigger another.
    std::vector<float> luma(static_cast<size_t>(width) * height);
    for (size_t i = 0; i < luma.size(); ++i)
        luma[i] = input.get(i).luminance();
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t i = static_cast<size_t>(y) * width + x;
            if (luma[i] <= 1.0f) continue;
            float peak = 0.0f;
            for (uint32_t v = y > 0 ? y - 1 : 0; v <= std::min(y + 1, height - 1); ++v) {
                for (uint32_t u = x > 0 ? x - 1 : 0; u <= std::min(x + 1, width - 1); ++u) {
                    const size_t j = static_cast<size_t>(v) * width + u;
                    if (i != j) peak = std::max(peak, luma[j]);
                }
            }
            // Require four stops over even the brightest neighbor, not the mean.
            if (luma[i] > 16.0f * peak) input.set(i, input.get(i) * (peak / luma[i]));
        }
    }
}

Result<oidn::FilterRef> rt_filter(oidn::DeviceRef& device, const PostProcessConfig& config) {
    auto filter = device.newFilter("RT");
    if (auto error = oidn_error(device, "RT filter creation")) return std::unexpected(*error);
    if (!filter) return std::unexpected("OIDN returned no RT filter");
    filter.set("quality", oidn::Quality::High);
    if (config.max_memory_mb > 0) filter.set("maxMemoryMB", config.max_memory_mb);
    if (auto error = oidn_error(device, "RT filter settings")) return std::unexpected(*error);
    return filter;
}

Result<oidn::BufferRef> prefilter(oidn::DeviceRef& device, const PostProcessConfig& config, const char* name,
                                  const Image& guide, Color3f (*sanitize)(Color3f)) {
    auto pixels = allocate(device, guide.pixel_count());
    if (!pixels) return std::unexpected(pixels.error());
    for (size_t i = 0; i < guide.pixel_count(); ++i)
        pixels->set(i, sanitize(guide.pixels()[i]));

    auto filter = rt_filter(device, config);
    if (!filter) return std::unexpected(filter.error());
    filter->setImage(name, pixels->buffer, oidn::Format::Float3, guide.width(), guide.height());
    filter->setImage("output", pixels->buffer, oidn::Format::Float3, guide.width(), guide.height());
    filter->commit();
    if (auto error = oidn_error(device, name)) return std::unexpected(*error);
    filter->execute();
    if (auto error = oidn_error(device, name)) return std::unexpected(*error);
    for (size_t i = 0; i < guide.pixel_count(); ++i)
        pixels->set(i, sanitize(pixels->get(i)));
    return std::move(pixels->buffer);
}

struct Guides {
    const Image* albedo;
    const Image* normal;
    oidn::BufferRef clean_albedo{};
    oidn::BufferRef clean_normal{};
};

Result<void> filter_hdr(oidn::DeviceRef& device, const PostProcessConfig& config, const Image& source, Guides* guides,
                        PackedImage& input, PackedImage& output) {
    const auto width = source.width(), height = source.height();
    auto filter = rt_filter(device, config);
    if (!filter) return std::unexpected(filter.error());
    if (guides && guides->albedo) {
        // Diffuse and transmission share the penetrated guide prefilters, not the HDR filter.
        if (!guides->clean_albedo) {
            auto a = prefilter(device, config, "albedo", *guides->albedo, reflectance);
            if (!a) return std::unexpected(a.error());
            guides->clean_albedo = std::move(*a);
            if (guides->normal) {
                auto n = prefilter(device, config, "normal", *guides->normal, unit_normal);
                if (!n) return std::unexpected(n.error());
                guides->clean_normal = std::move(*n);
            }
        }
        filter->setImage("albedo", guides->clean_albedo, oidn::Format::Float3, width, height);
        if (guides->normal) filter->setImage("normal", guides->clean_normal, oidn::Format::Float3, width, height);
        filter->set("cleanAux", true);
        if (auto error = oidn_error(device, "guides")) return std::unexpected(*error);
    }
    filter->setImage("color", input.buffer, oidn::Format::Float3, width, height);
    filter->setImage("output", output.buffer, oidn::Format::Float3, width, height);
    filter->set("hdr", true);
    if (std::isfinite(config.input_scale) && config.input_scale > 0) {
        filter->set("inputScale", config.input_scale);
    } else if (config.input_scale <= 0 && std::isfinite(config.exposure) && config.exposure != 0) {
        filter->set("inputScale", std::exp2(std::clamp(config.exposure, -12.0f, 12.0f)));
    }
    filter->commit();
    if (auto error = oidn_error(device, "HDR filter commit")) return std::unexpected(*error);
    filter->execute();
    if (auto error = oidn_error(device, "HDR filter execution")) return std::unexpected(*error);
    return {};
}

enum class Decay { Surface, Detail };

struct Pass {
    const Image& source;
    float blend;
    Guides* guides = nullptr;
    bool guard = false;
    bool demodulate = false;
    Decay decay = Decay::Surface;

    float weight(const Image* rse, size_t i) const {
        if (!rse) return blend;
        const float error = rse->pixels()[i].r;
        if (!std::isfinite(error) || error < 0) return blend;
        const float lo = decay == Decay::Detail ? 0.03f : 0.008f;
        const float hi = decay == Decay::Detail ? 0.25f : 0.06f;
        const float t = clamp01((error - lo) / (hi - lo));
        return blend * t * t * (3.0f - 2.0f * t);
    }
};

Result<Image> denoise(const Image& beauty, const Image* albedo, const Image* normal, const AovBuffers* split,
                      const PostProcessConfig& config) {
    if (beauty.empty()) return std::unexpected("Cannot denoise an empty image");
    const auto width = beauty.width(), height = beauty.height();
    const size_t count = beauty.pixel_count();
    auto matches = [&](const Image* img) {
        return img && img->width() == width && img->height() == height && img->pixel_count() == count;
    };
    if (count != static_cast<size_t>(width) * height) return std::unexpected("Invalid beauty image size");
    if (split && !std::ranges::all_of(split->split, [&](const Image& img) { return matches(&img); }))
        return std::unexpected("Split AOV dimensions do not match beauty");
    const float blend = clamp01(nonnegative(config.denoise_blend));
    if (blend == 0.0f) {
        Image copy = beauty;
        for (auto& pixel : copy.pixels())
            pixel = radiance(pixel);
        return copy;
    }

    using Type = oidn::DeviceType;
    const auto preferred = config.oidn_prefer_cuda ? Type::CUDA : config.oidn_prefer_metal ? Type::Metal : Type::CPU;
    auto device = create_device(preferred);
    if (!device && preferred != Type::CPU) {
        device = create_device(Type::Default);
        if (!device) device = create_device(Type::CPU);
    }
    if (!device) return std::unexpected(device.error());
    auto input = allocate(*device, count);
    if (!input) return std::unexpected(input.error());
    auto output = allocate(*device, count);
    if (!output) return std::unexpected(output.error());

    auto make_guides = [&](const Image* a, const Image* n) {
        return Guides{config.denoise_use_aux && matches(a) ? a : nullptr, matches(n) ? n : nullptr};
    };
    auto penetrated = make_guides(albedo, normal);
    const auto* rse = split && config.denoise_rse_adaptive && matches(&split->rse) ? &split->rse : nullptr;
    auto effective_mod = [&](size_t i) {
        const float weight = split->demod_weight.size() == count ? clamp01(nonnegative(split->demod_weight[i])) : 1.0f;
        return lerp(Color3f::white(), modulation(albedo->pixels()[i]), weight);
    };
    Image result(width, height);
    auto add_pass = [&](const Pass& pass) -> Result<void> {
        bool black = true;
        bool filter = false;
        for (size_t i = 0; i < count; ++i) {
            Color3f c = radiance(pass.source.pixels()[i]);
            if (pass.demodulate) c = radiance(c / effective_mod(i));
            input->set(i, c);
            black = black && c.is_black();
            filter = filter || pass.weight(rse, i) > 0.0f;
        }
        if (black) return {};
        if (filter) {
            if (pass.guard) guard_fireflies(*input, width, height);
            auto ok = filter_hdr(*device, config, pass.source, pass.guides, *input, *output);
            if (!ok) return std::unexpected(ok.error());
        }
        for (size_t i = 0; i < count; ++i) {
            const float weight = pass.weight(rse, i);
            Color3f c = radiance(pass.source.pixels()[i]);
            if (weight > 0) {
                c = lerp(input->get(i), radiance(output->get(i)), weight);
                if (pass.demodulate) c *= effective_mod(i);
            }
            result.pixels()[i] = radiance(result.pixels()[i] + c);
        }
        return {};
    };

    const bool guard = config.denoise_firefly_guard;
    if (split) {
        auto first = make_guides(&split->first_albedo, &split->first_normal);
        const float specular = blend * clamp01(nonnegative(config.denoise_specular_blend));
        const float caustic = blend * clamp01(nonnegative(config.denoise_caustic_blend));
        const float subsurface = blend * clamp01(nonnegative(config.denoise_subsurface_blend));
        const bool demodulate = config.denoise_demodulate && matches(albedo);
        const Pass passes[] = {
            {split->diffuse(), blend, &penetrated, guard, demodulate},
            {split->transmission(), blend, &penetrated},
            {.source = split->specular(), .blend = specular, .guides = &first, .decay = Decay::Detail},
            {.source = split->caustic(), .blend = caustic, .demodulate = demodulate, .decay = Decay::Detail},
            {split->subsurface(), subsurface},
            {split->volume(), blend},
        };
        for (const auto& pass : passes) {
            if (auto ok = add_pass(pass); !ok) return std::unexpected(ok.error());
        }
        for (size_t i = 0; i < count; ++i)
            result.pixels()[i] = radiance(result.pixels()[i] + radiance(split->emission().pixels()[i]));
    } else if (auto ok = add_pass({beauty, blend, &penetrated, guard}); !ok) {
        return std::unexpected(ok.error());
    }
    return result;
}

} // namespace

Result<Image> denoise_oidn(const Image& beauty, const Image* albedo, const Image* normal, bool prefer_metal) {
    PostProcessConfig config;
    config.oidn_prefer_metal = prefer_metal;
    return denoise(beauty, albedo, normal, nullptr, config);
}

Result<Image> denoise_oidn_pipeline(const AovBuffers& aovs, const PostProcessConfig& config) {
    const auto* split = config.denoise_split_aovs && aovs.has_split_aovs() ? &aovs : nullptr;
    return denoise(aovs.beauty, &aovs.albedo, &aovs.normal, split, config);
}
#else
Result<Image> denoise_oidn(const Image&, const Image*, const Image*, bool) {
    return std::unexpected("Denoising requires a build with OpenImageDenoise enabled");
}

Result<Image> denoise_oidn_pipeline(const AovBuffers& aovs, const PostProcessConfig&) {
    return denoise_oidn(aovs.beauty);
}
#endif

} // namespace lucent
