#pragma once

#include <lucent/core/image.hpp>
#include <lucent/core/types.hpp>

#include <string_view>

namespace lucent {

enum class ToneMapOperator : uint32_t {
    None = 0,
    Reinhard = 1,
    ACES = 2,
    AgX = 3,
    Uncharted2 = 4,
};

struct PostProcessConfig {
    bool denoise = false;
    float denoise_blend = 1.0f; // 0 bypasses denoising; split passes can reduce the base weight
    bool denoise_use_aux = true;
    bool denoise_split_aovs = true;
    bool denoise_demodulate = false;
    bool denoise_firefly_guard = true;
    bool denoise_rse_adaptive = false;
    float denoise_specular_blend = 1.0f;
    float denoise_caustic_blend = 1.0f;
    int max_memory_mb = 0;    // 0 leaves the OIDN filter budget at its default
    float input_scale = 0.0f; // 0 follows exposure, with auto scaling at 0 EV
    bool oidn_prefer_metal = true;
    bool oidn_prefer_cuda = false;
    ToneMapOperator tonemap = ToneMapOperator::ACES;
    float exposure = 0.0f; // EV stops (multiplier = 2^exposure)
    bool bloom = false;
    float bloom_threshold = 1.0f;
    float bloom_intensity = 0.15f;
    uint32_t bloom_radius = 12;
    float vignette = 0.0f;
    float chromatic_aberration = 0.0f;
};

[[nodiscard]] ToneMapOperator parse_tonemap_operator(std::string_view name) noexcept;

// Intel OpenImageDenoise (optional Metal/CUDA preference, CPU fallback)
[[nodiscard]] bool is_oidn_available() noexcept;
[[nodiscard]] Result<Image> denoise_oidn(const Image& beauty, const Image* albedo = nullptr,
                                         const Image* normal = nullptr, bool prefer_metal = true);
[[nodiscard]] Result<Image> denoise_oidn_pipeline(const AovBuffers& aovs, const PostProcessConfig& config);

// Post-processing stages (HDR -> HDR bloom/lens FX -> Tonemapped linear [0,1])
[[nodiscard]] Image apply_bloom(const Image& hdr, float threshold, float intensity, uint32_t radius);
[[nodiscard]] Image apply_tonemap(const Image& hdr, ToneMapOperator op, float exposure = 0.0f);
[[nodiscard]] Image apply_lens_fx(const Image& img, float vignette, float chromatic_aberration);
[[nodiscard]] Result<Image> run_postprocess(const AovBuffers& aovs, const PostProcessConfig& config);

} // namespace lucent
