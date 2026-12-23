#include <lucent/accel/accel.hpp>
#include <lucent/core/warp.hpp>

namespace lucent {
namespace {

float mandelbulb(const GpuSdfNode& n, Vec3f p) noexcept {
    float scale = n.center_r.w > 0 ? n.center_r.w : 1;
    p /= scale;
    Vec3f z = p;
    float power = n.smooth_k > 1 ? n.smooth_k : 8, derivative = 1;
    int steps = n.params.w > 0 ? int(std::min(n.params.w, 256.f)) : 10;
    for (int i = 0; i < steps; ++i) {
        float r = length(z);
        if (r > 2) return scale * 0.5f * r * std::log(r) / derivative;
        if (r < 1e-8f) return -scale * 0.1f;
        float theta = power * safe_acos(z.z / r), phi = power * std::atan2(z.y, z.x);
        float f = std::pow(r, power - 1);
        derivative = f * power * derivative + 1;
        z = p + (f * r) * Vec3f{std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)};
    }
    return -scale * 1e-5f;
}

} // namespace

float eval_sdf_distance(const CompiledScene& s, uint32_t idx, const Vec3f& p) noexcept {
    if (idx >= s.sdf_objects.size()) return kInfinity;
    const auto& o = s.sdf_objects[idx];
    float values[256];
    if (o.root_node >= o.node_count || o.node_count > 256 || size_t(o.node_offset) + o.node_count > s.sdf_nodes.size())
        return kInfinity;
    for (uint32_t i = 0; i <= o.root_node; ++i) {
        const auto& n = s.sdf_nodes[o.node_offset + i];
        Vec3f q = p - from_gpu_vec3(n.center_r);
        switch (n.op) {
        case SDF_SPHERE:
            values[i] = length(q) - n.center_r.w;
            break;
        case SDF_BOX: {
            Vec3f d = abs_vec(q) - from_gpu_vec3(n.params);
            values[i] = length(max_vec(d, {})) + std::min(0.f, std::max({d.x, d.y, d.z}));
            break;
        }
        case SDF_TORUS:
            values[i] = std::hypot(std::hypot(q.x, q.z) - n.params.x, q.y) - n.params.y;
            break;
        case SDF_PLANE:
            values[i] = dot(q, from_gpu_vec3(n.params)) + n.params.w;
            break;
        case SDF_MANDELBULB:
            values[i] = mandelbulb(n, q);
            break;
        default: {
            if (uint32_t(n.left_idx) >= i || uint32_t(n.right_idx) >= i) return kInfinity;
            float a = values[n.left_idx], b = values[n.right_idx];
            if (n.op == SDF_SUBTRACT)
                values[i] = std::max(a, -b);
            else if (n.op == SDF_INTERSECT)
                values[i] = std::max(a, b);
            else if (n.op == SDF_SMOOTH_UNION && n.smooth_k > 0) {
                float h = clamp01(0.5f + 0.5f * (b - a) / n.smooth_k);
                values[i] = lerp(b, a, h) - n.smooth_k * h * (1 - h);
            } else
                values[i] = std::min(a, b);
            break;
        }
        }
    }
    return values[o.root_node];
}

Vec3f eval_sdf_normal(const CompiledScene& s, uint32_t id, const Vec3f& p) noexcept {
    Vec3f g;
    for (auto v : {Vec3f{1, -1, -1}, Vec3f{-1, -1, 1}, Vec3f{-1, 1, -1}, Vec3f{1, 1, 1}})
        g += v * eval_sdf_distance(s, id, p + v * 1e-4f);
    return normalize(g);
}

bool intersect_sdf(const CompiledScene& s, uint32_t id, const Ray& ray, float& t, Vec3f& normal, Vec2f& uv) noexcept {
    if (id >= s.sdf_objects.size()) return false;
    const auto& o = s.sdf_objects[id];
    auto lo = from_gpu_vec3(o.bounds_min), hi = from_gpu_vec3(o.bounds_max);
    float start = ray.t_min, end = ray.t_max;
    for (int axis = 0; axis < 3; ++axis) {
        float p = ray.origin[axis], d = ray.dir[axis];
        if (d == 0) {
            if (p < lo[axis] || p > hi[axis]) return false;
            continue;
        }
        float a = (lo[axis] - p) / d, b = (hi[axis] - p) / d;
        start = std::max(start, std::min(a, b));
        end = std::min(end, std::max(a, b));
    }
    float speed = length(ray.dir);
    if (!(speed > 0)) return false;
    for (uint32_t i = 0; i < o.max_steps && start <= end; ++i) {
        auto p = ray.at(start);
        float dist = std::abs(eval_sdf_distance(s, id, p));
        if (!is_finite(dist)) return false;
        if (dist < 5e-5f) {
            t = start;
            normal = eval_sdf_normal(s, id, p);
            if (length_squared(normal) == 0) normal = -ray.dir / speed;
            uv = warp::direction_to_equirect_uv(normal);
            return true;
        }
        start += dist / speed;
    }
    return false;
}

} // namespace lucent
