#pragma once

// Canonical additive Split-AOV pass indices shared by C++23, Metal, and CUDA.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using lu_aov_uint = uint;
#else
#include <array>
#include <cstdint>
#include <string_view>
namespace lucent {
using lu_aov_uint = uint32_t;
#endif

enum GpuAovPass : lu_aov_uint {
    LU_AOV_PASS_DIFFUSE = 0,
    LU_AOV_PASS_CAUSTIC = 1,
    LU_AOV_PASS_TRANSMISSION = 2,
    LU_AOV_PASS_SPECULAR = 3,
    LU_AOV_PASS_SUBSURFACE = 4,
    LU_AOV_PASS_VOLUME = 5,
    LU_AOV_PASS_EMISSION = 6,
    LU_AOV_PASS_COUNT = 7,
};

#ifndef __METAL_VERSION__
inline constexpr std::array<std::string_view, LU_AOV_PASS_COUNT> kSplitAovNames = {
    "diffuse", "caustic", "transmission", "specular", "subsurface", "volume", "emission",
};
} // namespace lucent
#endif
