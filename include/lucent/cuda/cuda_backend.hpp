#pragma once

#include <lucent/core/image.hpp>
#include <lucent/core/types.hpp>
#include <lucent/scene/render_config.hpp>
#include <lucent/scene/scene.hpp>

#include <cstdint>
#include <string>

namespace lucent {

struct CudaDeviceInfo {
    bool available = false;
    std::string device_name;
    uint64_t vram_mb = 0;
    int sm_count = 0;
    int major = 0;
    int minor = 0;
};

[[nodiscard]] bool is_cuda_available() noexcept;
[[nodiscard]] CudaDeviceInfo get_cuda_device_info();
[[nodiscard]] Result<AovBuffers> render_cuda(const CompiledScene& scene, const RenderConfig& config,
                                             AdaptiveStats* stats = nullptr);

} // namespace lucent
