#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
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
    float denoise_subsurface_blend = 1.0f;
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

[[nodiscard]] inline ToneMapOperator parse_tonemap_operator(std::string_view name) noexcept {
    auto is = [&](std::string_view key) {
        return std::ranges::equal(name, key, [](unsigned char a, char b) { return std::tolower(a) == b; });
    };
    if (is("none")) return ToneMapOperator::None;
    if (is("reinhard")) return ToneMapOperator::Reinhard;
    if (is("agx")) return ToneMapOperator::AgX;
    if (is("uncharted2")) return ToneMapOperator::Uncharted2;
    return ToneMapOperator::ACES;
}

} // namespace lucent
