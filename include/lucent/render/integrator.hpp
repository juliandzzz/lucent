#pragma once

#include <lucent/accel/accel.hpp>
#include <lucent/core/image.hpp>
#include <lucent/scene/render_config.hpp>

namespace lucent {

// Unified CPU render entrypoint
[[nodiscard]] AovBuffers render_cpu(const AccelScene& accel, const RenderConfig& config,
                                    AdaptiveStats* stats = nullptr);

[[nodiscard]] AovBuffers render_pathtracer_cpu(const AccelScene& accel, const RenderConfig& config,
                                               AdaptiveStats* stats = nullptr);
[[nodiscard]] AovBuffers render_bdpt_cpu(const AccelScene& accel, const RenderConfig& config,
                                         bool light_tracer_only = false);
[[nodiscard]] AovBuffers render_mmlt_cpu(const AccelScene& accel, const RenderConfig& config);
[[nodiscard]] AovBuffers render_hybrid_cpu(const AccelScene& accel, const RenderConfig& config,
                                           AdaptiveStats* stats = nullptr);

} // namespace lucent
