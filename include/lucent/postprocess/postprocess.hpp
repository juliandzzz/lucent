#pragma once

#include <lucent/core/image.hpp>
#include <lucent/core/postprocess_config.hpp>
#include <lucent/core/types.hpp>

namespace lucent {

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
