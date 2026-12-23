#pragma once

#include <lucent/core/image.hpp>
#include <lucent/core/types.hpp>
#include <lucent/scene/render_config.hpp>
#include <lucent/scene/scene.hpp>

#include <string>

namespace lucent {

struct MetalDeviceInfo {
    bool available = false;
    bool supports_raytracing = false;
    bool has_unified_memory = false;
    std::string device_name;
    uint64_t recommended_working_set_mb = 0;
};

[[nodiscard]] bool is_metal_available() noexcept;
[[nodiscard]] MetalDeviceInfo get_metal_device_info();

// Render CompiledScene using Apple Metal Hardware Raytracing (MTLAccelerationStructure) + Compute MSL
[[nodiscard]] Result<AovBuffers> render_metal(const CompiledScene& scene, const RenderConfig& config,
                                              AdaptiveStats* stats = nullptr);

} // namespace lucent
