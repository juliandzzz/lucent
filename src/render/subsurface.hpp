#pragma once

#include <lucent/accel/accel.hpp>

namespace lucent::detail {

struct WalkMedium {
    Color3f sigma_t, alpha;
    float g;
};

// Walk a closed instance from an inward ray. On escape, ray carries the final flight.
SurfaceHit subsurface_walk(const AccelScene& accel, Sampler& sampler, uint32_t instance, const WalkMedium& medium,
                           Ray& ray, Color3f& throughput) noexcept;

} // namespace lucent::detail
