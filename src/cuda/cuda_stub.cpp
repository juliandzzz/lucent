#include <lucent/cuda/cuda_backend.hpp>

namespace lucent {

bool is_cuda_available() noexcept { return false; }
CudaDeviceInfo get_cuda_device_info() { return {}; }

Result<AovBuffers> render_cuda(const CompiledScene&, const RenderConfig&, AdaptiveStats*) {
    return std::unexpected("CUDA not enabled in this build");
}

} // namespace lucent
