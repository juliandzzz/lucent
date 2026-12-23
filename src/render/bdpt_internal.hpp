#pragma once

#include <lucent/core/color.hpp>
#include <lucent/scene/mmlt.hpp>
#include <lucent/scene/render_config.hpp>

#include <array>
#include <cstddef>

namespace lucent {
class AccelScene;
struct AovBuffers;

namespace detail {

using MmltSamples = std::array<float, mmlt::dimensions>;

struct MmltContribution {
    size_t pixel = 0;
    Color3f value{};
    float intensity = 0.0f;
};

[[nodiscard]] MmltContribution evaluate_mmlt_strategy(const AccelScene& accel, uint32_t depth, uint32_t strategies,
                                                      const MmltSamples& u, PathFilter filter, float b_tilde = 0);

[[nodiscard]] AovBuffers render_nested_cpu(const AccelScene& accel, const RenderConfig& config, AdaptiveStats* stats);

} // namespace detail
} // namespace lucent
