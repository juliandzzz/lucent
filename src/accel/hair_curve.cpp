#include <lucent/accel/accel.hpp>

namespace lucent {

Bounds3f hair_curve_bounds(const GpuHairCurve& c) noexcept {
    Bounds3f b;
    for (const auto& p : {c.p0_r0, c.p1_v0, c.p2_v1, c.p3_r1})
        b.extend(from_gpu_vec3(p));
    Vec3f r(std::max(c.p0_r0.w, c.p3_r1.w));
    return {b.min - r, b.max + r};
}

bool intersect_hair_curve(const GpuHairCurve& c, const Ray& ray, float& t, Vec3f& normal, Vec3f& tangent, Vec2f& uv,
                          float& v) noexcept {
    const Vec3f a = from_gpu_vec3(c.p0_r0), b = from_gpu_vec3(c.p1_v0), d = from_gpu_vec3(c.p2_v1),
                e = from_gpu_vec3(c.p3_r1);
    const float r0 = c.p0_r0.w, r1 = c.p3_r1.w;
    float speed = length(ray.dir);
    if (speed == 0) return false;
    Frame f = Frame::from_normal(ray.dir);
    auto local = [&](Vec3f p) { return f.to_local(p - ray.origin); };
    float closest = ray.t_max * speed, u = 0;
    Vec3f hit_normal;
    auto visit = [&](auto&& self, Vec3f p, Vec3f q, Vec3f r, Vec3f s, float u0, float u1, int depth) -> void {
        float rp = lerp(r0, r1, u0), rs = lerp(r0, r1, u1), radius = std::max(rp, rs);
        Vec3f lo = min_vec(min_vec(p, q), min_vec(r, s)), hi = max_vec(max_vec(p, q), max_vec(r, s));
        if (lo.x > radius || lo.y > radius || hi.x < -radius || hi.y < -radius || lo.z - radius > closest ||
            hi.z + radius < ray.t_min * speed)
            return;
        // de Casteljau subdivision until the deviation from a straight segment is sub-radius.
        float error = std::max(length_squared(p - 2 * q + r), length_squared(q - 2 * r + s));
        if (depth < 10 && error > sqr(0.08f * radius)) {
            Vec3f pq = (p + q) * 0.5f, qr = (q + r) * 0.5f, rs_mid = (r + s) * 0.5f;
            Vec3f l = (pq + qr) * 0.5f, h = (qr + rs_mid) * 0.5f, mid = (l + h) * 0.5f;
            float um = (u0 + u1) * 0.5f;
            self(self, p, pq, l, mid, u0, um, depth + 1);
            self(self, mid, h, rs_mid, s, um, u1, depth + 1);
            return;
        }
        Vec3f edge = s - p;
        float len = length(edge);
        if (!len) return;
        Vec3f axis = edge / len, dir{0, 0, 1};
        float slope = (rs - rp) / len, z0 = -dot(p, axis);
        Vec3f perp = -p - z0 * axis, delta = dir - axis.z * axis;
        float rad = rp + slope * z0, rate = slope * axis.z;
        // Ray against the tapered segment. Solve around its projected midpoint to avoid
        // cancellation for very fine hairs far from the origin.
        float mid = 0.5f * (p.z + s.z);
        perp += mid * delta;
        rad += mid * rate;
        double A = dot(delta, delta) - rate * rate, B = dot(perp, delta) - rad * rate, C = dot(perp, perp) - rad * rad;
        double disc = B * B - A * C;
        if (disc >= 0 && (A || B)) {
            double root = -B - std::copysign(std::sqrt(disc), B);
            for (double offset : {A ? root / A : double(kInfinity), root ? C / root : 0.0}) {
                float z = float(mid + offset), along = z0 + z * axis.z;
                if (z >= ray.t_min * speed && z < closest && along >= 0 && along <= len) {
                    closest = z;
                    u = lerp(u0, u1, along / len);
                    hit_normal = normalize(perp + float(offset) * delta - (rp + slope * along) * slope * axis);
                }
            }
        }
        // Rounded joints close the wedge between successive cylinder axes.
        auto cap = [&](Vec3f center, float radius, float param, float sign) {
            float h2 = sqr(radius) - sqr(center.x) - sqr(center.y);
            if (h2 < 0) return;
            float z = center.z - std::sqrt(h2);
            Vec3f n = z * dir - center;
            if (z >= ray.t_min * speed && z < closest && sign * dot(n, axis) >= 0) {
                closest = z;
                u = param;
                hit_normal = normalize(n);
            }
        };
        cap(p, rp, u0, -1);
        cap(s, rs, u1, 1);
    };
    visit(visit, local(a), local(b), local(d), local(e), 0, 1, 0);
    if (closest >= ray.t_max * speed) return false;
    t = closest / speed;
    tangent = normalize(sqr(1 - u) * (b - a) + 2 * u * (1 - u) * (d - b) + sqr(u) * (e - d));
    if (!length_squared(tangent)) tangent = normalize(e - a);
    normal = f.to_world(hit_normal);
    v = std::clamp(dot(normal, normalize(cross(ray.dir, tangent))), -1.f, 1.f);
    uv = {u, 0.5f * (1 + v)};
    return true;
}

} // namespace lucent
