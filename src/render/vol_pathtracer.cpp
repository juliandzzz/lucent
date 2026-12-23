#include <lucent/core/sampler.hpp>
#include <lucent/scene/scene.hpp>

namespace lucent {
namespace detail {
float track_medium(const CompiledScene&, uint32_t, const Ray&, float start, float end, Sampler&, Color3f& weight,
                   MediumSamplePoint* hit, int channel) noexcept;
}

namespace {

bool clip_to_grid(const GpuMedium& medium, const Ray& ray, float& start, float& end) noexcept {
    const Vec3f lo = from_gpu_vec3(medium.bounds_min), hi = from_gpu_vec3(medium.bounds_max);
    for (int i = 0; i < 3; ++i) {
        if (ray.dir[i] == 0) {
            if (ray.origin[i] < lo[i] || ray.origin[i] > hi[i]) return false;
        } else {
            const float a = (lo[i] - ray.origin[i]) / ray.dir[i];
            const float b = (hi[i] - ray.origin[i]) / ray.dir[i];
            start = std::max(start, std::min(a, b));
            end = std::min(end, std::max(a, b));
        }
    }
    return start < end;
}

float collision(float distance, const MediumSamplePoint& point, Color3f likelihood, Color3f& throughput,
                Color3f& radiance) noexcept {
    // Balance the RGB free-flight proposals; for gray extinction this is simply Le / sigma_t.
    const float density = (likelihood * (point.sigma_a + point.sigma_s)).average();
    throughput *= likelihood / density;
    radiance += throughput * point.emission;
    throughput *= point.sigma_s;
    return distance;
}

} // namespace

float sample_medium_segment(const CompiledScene& scene, uint32_t index, const Ray& ray, float end, Sampler& sampler,
                            Color3f& throughput, Color3f& radiance) noexcept {
    const auto& medium = scene.media[index];
    const int channel = int(3 * sampler.next_1d());
    if (medium.type == MEDIUM_HOMOGENEOUS) {
        const auto point = eval_medium_point(scene, index, ray.origin);
        const Color3f extinction = point.sigma_a + point.sigma_s;
        if (extinction.is_black()) {
            if (std::isfinite(end)) radiance += throughput * point.emission * end;
            return kInfinity;
        }
        const float rate = extinction[channel];
        const float t = rate > 0 ? -std::log1p(-sampler.next_1d()) / rate : kInfinity;
        // A common exponential factor cancels. Remove it before exponentiation to avoid underflow.
        const float minimum = std::min({extinction.r, extinction.g, extinction.b});
        Color3f tr;
        for (int i = 0; i < 3; ++i)
            tr[i] = extinction[i] == minimum ? 1 : std::exp(-(extinction[i] - minimum) * std::min(t, end));
        if (t < end) return collision(t, point, tr, throughput, radiance);
        throughput *= tr / tr.average();
        return kInfinity;
    }

    float start = 0;
    if (medium.type == MEDIUM_NONE || !clip_to_grid(medium, ray, start, end)) return kInfinity;
    const float majorant = medium.sigma_s.w;
    if (majorant <= 0) {
        const auto point = eval_medium_point(scene, index, ray.at(lerp(start, end, sampler.next_1d())));
        radiance += throughput * point.emission * (end - start);
        return kInfinity;
    }
    // Woodcock tracking in one randomly selected channel. Keep relative probabilities of the
    // same null-collision history in all channels to avoid turning colored extinction gray.
    Color3f likelihood = Color3f::white();
    MediumSamplePoint point;
    float t = detail::track_medium(scene, index, ray, start, end, sampler, likelihood, &point, channel);
    if (t < kInfinity) return collision(t, point, likelihood, throughput, radiance);
    throughput *= likelihood / likelihood.average();
    return kInfinity;
}

} // namespace lucent
