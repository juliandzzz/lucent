#include <lucent/metal/metal_backend.hpp>
namespace lucent {
bool is_metal_available() noexcept { return false; }
MetalDeviceInfo get_metal_device_info() { return {}; }
Result<AovBuffers> render_metal(const CompiledScene&, const RenderConfig&, AdaptiveStats*) {
    return std::unexpected("Metal not enabled");
}
} // namespace lucent
