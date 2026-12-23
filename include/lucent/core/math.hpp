#pragma once

#include <lucent/core/types.hpp>

#include <array>
#include <cmath>

namespace lucent {

struct Vec2i {
    int32_t x = 0;
    int32_t y = 0;
    constexpr Vec2i() = default;
    constexpr Vec2i(int32_t x_, int32_t y_) : x(x_), y(y_) {}
    constexpr bool operator==(const Vec2i&) const = default;
};

struct Vec3i {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;
    constexpr Vec3i() = default;
    constexpr Vec3i(int32_t x_, int32_t y_, int32_t z_) : x(x_), y(y_), z(z_) {}
    constexpr bool operator==(const Vec3i&) const = default;
};

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;
    constexpr Vec2f() = default;
    constexpr explicit Vec2f(float v) : x(v), y(v) {}
    constexpr Vec2f(float x_, float y_) : x(x_), y(y_) {}

    constexpr float& operator[](size_t i) noexcept { return i == 0 ? x : y; }
    constexpr float operator[](size_t i) const noexcept { return i == 0 ? x : y; }
    constexpr Vec2f operator-() const noexcept { return {-x, -y}; }
    constexpr Vec2f operator+(Vec2f o) const noexcept { return {x + o.x, y + o.y}; }
    constexpr Vec2f operator-(Vec2f o) const noexcept { return {x - o.x, y - o.y}; }
    constexpr Vec2f operator*(float s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2f operator*(Vec2f o) const noexcept { return {x * o.x, y * o.y}; }
    constexpr Vec2f operator/(float s) const noexcept { return {x / s, y / s}; }
    constexpr Vec2f& operator+=(Vec2f o) noexcept {
        x += o.x;
        y += o.y;
        return *this;
    }
    constexpr Vec2f& operator-=(Vec2f o) noexcept {
        x -= o.x;
        y -= o.y;
        return *this;
    }
    constexpr Vec2f& operator*=(float s) noexcept {
        x *= s;
        y *= s;
        return *this;
    }
    constexpr bool operator==(const Vec2f&) const = default;
};

constexpr Vec2f operator*(float s, Vec2f v) noexcept { return v * s; }
constexpr float dot(Vec2f a, Vec2f b) noexcept { return a.x * b.x + a.y * b.y; }
inline float length(Vec2f v) noexcept { return std::sqrt(dot(v, v)); }

struct alignas(16) Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float _pad = 0.0f;

    constexpr Vec3f() = default;
    constexpr explicit Vec3f(float v) : x(v), y(v), z(v), _pad(0.0f) {}
    constexpr Vec3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_), _pad(0.0f) {}

    constexpr float& operator[](size_t i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr float operator[](size_t i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr Vec3f operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3f operator*(const Vec3f& o) const noexcept { return {x * o.x, y * o.y, z * o.z}; }
    constexpr Vec3f operator/(const Vec3f& o) const noexcept { return {x / o.x, y / o.y, z / o.z}; }
    constexpr Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3f operator/(float s) const noexcept {
        float inv = 1.0f / s;
        return {x * inv, y * inv, z * inv};
    }
    constexpr Vec3f& operator+=(const Vec3f& o) noexcept {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    constexpr Vec3f& operator-=(const Vec3f& o) noexcept {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    constexpr Vec3f& operator*=(const Vec3f& o) noexcept {
        x *= o.x;
        y *= o.y;
        z *= o.z;
        return *this;
    }
    constexpr Vec3f& operator*=(float s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    constexpr Vec3f& operator/=(float s) noexcept {
        float inv = 1.0f / s;
        x *= inv;
        y *= inv;
        z *= inv;
        return *this;
    }
    constexpr bool operator==(const Vec3f& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

constexpr Vec3f operator*(float s, const Vec3f& v) noexcept { return v * s; }
[[nodiscard]] constexpr float dot(const Vec3f& a, const Vec3f& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr float length_squared(const Vec3f& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3f& v) noexcept { return std::sqrt(length_squared(v)); }
[[nodiscard]] constexpr Vec3f cross(const Vec3f& a, const Vec3f& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline Vec3f normalize(const Vec3f& v) noexcept {
    float len = length(v);
    return len > 0.0f ? v / len : Vec3f{0.0f, 0.0f, 0.0f};
}
[[nodiscard]] constexpr Vec3f min_vec(const Vec3f& a, const Vec3f& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
[[nodiscard]] constexpr Vec3f max_vec(const Vec3f& a, const Vec3f& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
[[nodiscard]] inline Vec3f abs_vec(const Vec3f& v) noexcept { return {std::abs(v.x), std::abs(v.y), std::abs(v.z)}; }
[[nodiscard]] constexpr Vec3f lerp(const Vec3f& a, const Vec3f& b, float t) noexcept { return a * (1.0f - t) + b * t; }
[[nodiscard]] inline bool is_finite(const Vec3f& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
[[nodiscard]] constexpr Vec3f reflect(const Vec3f& wi, const Vec3f& n) noexcept { return 2.0f * dot(wi, n) * n - wi; }

struct alignas(16) Vec4f {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    constexpr Vec4f() = default;
    constexpr Vec4f(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4f(const Vec3f& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    constexpr float& operator[](size_t i) noexcept { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
    constexpr float operator[](size_t i) const noexcept { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
    constexpr Vec3f xyz() const noexcept { return {x, y, z}; }
};

// Row-major 4x4 matrix
struct Mat4f {
    std::array<std::array<float, 4>, 4> m{{
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
    }};

    constexpr float& operator()(size_t r, size_t c) noexcept { return m[r][c]; }
    constexpr float operator()(size_t r, size_t c) const noexcept { return m[r][c]; }

    [[nodiscard]] static constexpr Mat4f identity() noexcept { return {}; }

    [[nodiscard]] static constexpr Mat4f translate(const Vec3f& t) noexcept {
        Mat4f r{};
        r(0, 3) = t.x;
        r(1, 3) = t.y;
        r(2, 3) = t.z;
        return r;
    }

    [[nodiscard]] static constexpr Mat4f scale(const Vec3f& s) noexcept {
        Mat4f r{};
        r(0, 0) = s.x;
        r(1, 1) = s.y;
        r(2, 2) = s.z;
        return r;
    }

    [[nodiscard]] static inline Mat4f rotate_axis(const Vec3f& axis, float radians) noexcept {
        Vec3f a = normalize(axis);
        float c = std::cos(radians), s = std::sin(radians), t = 1.0f - c;
        Mat4f r{};
        r(0, 0) = t * a.x * a.x + c;
        r(0, 1) = t * a.x * a.y - s * a.z;
        r(0, 2) = t * a.x * a.z + s * a.y;
        r(1, 0) = t * a.x * a.y + s * a.z;
        r(1, 1) = t * a.y * a.y + c;
        r(1, 2) = t * a.y * a.z - s * a.x;
        r(2, 0) = t * a.x * a.z - s * a.y;
        r(2, 1) = t * a.y * a.z + s * a.x;
        r(2, 2) = t * a.z * a.z + c;
        return r;
    }

    [[nodiscard]] static inline Mat4f look_at(const Vec3f& eye, const Vec3f& target, const Vec3f& up) noexcept {
        // Camera-to-world transform: +Z points from eye to target, +X right, +Y up (left-handed camera space)
        Vec3f fwd = normalize(target - eye);
        Vec3f right = normalize(cross(up, fwd));
        if (length_squared(right) < 1e-8f) {
            Vec3f fallback = std::abs(fwd.y) < 0.99f ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
            right = normalize(cross(fallback, fwd));
        }
        Vec3f cam_up = cross(fwd, right);
        Mat4f r{};
        r(0, 0) = right.x;
        r(0, 1) = cam_up.x;
        r(0, 2) = fwd.x;
        r(0, 3) = eye.x;
        r(1, 0) = right.y;
        r(1, 1) = cam_up.y;
        r(1, 2) = fwd.y;
        r(1, 3) = eye.y;
        r(2, 0) = right.z;
        r(2, 1) = cam_up.z;
        r(2, 2) = fwd.z;
        r(2, 3) = eye.z;
        return r;
    }

    [[nodiscard]] constexpr Mat4f operator*(const Mat4f& o) const noexcept {
        Mat4f res{};
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                res(i, j) = m[i][0] * o(0, j) + m[i][1] * o(1, j) + m[i][2] * o(2, j) + m[i][3] * o(3, j);
            }
        }
        return res;
    }

    [[nodiscard]] constexpr Mat4f transpose() const noexcept {
        Mat4f r{};
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                r(i, j) = m[j][i];
        return r;
    }

    [[nodiscard]] constexpr Vec3f transform_point(const Vec3f& p) const noexcept {
        float x = m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3];
        float y = m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3];
        float z = m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3];
        float w = m[3][0] * p.x + m[3][1] * p.y + m[3][2] * p.z + m[3][3];
        if (w != 1.0f && w != 0.0f) {
            float inv = 1.0f / w;
            return {x * inv, y * inv, z * inv};
        }
        return {x, y, z};
    }

    [[nodiscard]] constexpr Vec3f transform_vector(const Vec3f& v) const noexcept {
        return {
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        };
    }

    [[nodiscard]] inline Mat4f inverse() const noexcept {
        // Gauss-Jordan elimination in double precision for numerical stability
        double a[4][8]{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j)
                a[i][j] = static_cast<double>(m[i][j]);
            a[i][i + 4] = 1.0;
        }
        for (int i = 0; i < 4; ++i) {
            int pivot = i;
            double max_val = std::abs(a[i][i]);
            for (int r = i + 1; r < 4; ++r) {
                if (std::abs(a[r][i]) > max_val) {
                    max_val = std::abs(a[r][i]);
                    pivot = r;
                }
            }
            if (max_val < 1e-18) return Mat4f::identity();
            if (pivot != i) {
                for (int c = 0; c < 8; ++c)
                    std::swap(a[i][c], a[pivot][c]);
            }
            double inv_diag = 1.0 / a[i][i];
            for (int c = 0; c < 8; ++c)
                a[i][c] *= inv_diag;
            for (int r = 0; r < 4; ++r) {
                if (r == i) continue;
                double factor = a[r][i];
                for (int c = 0; c < 8; ++c)
                    a[r][c] -= factor * a[i][c];
            }
        }
        Mat4f inv{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                inv(i, j) = static_cast<float>(a[i][j + 4]);
        return inv;
    }
};

struct Quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;

    [[nodiscard]] static inline Quat from_axis_angle(const Vec3f& axis, float radians) noexcept {
        Vec3f a = normalize(axis);
        float half = 0.5f * radians;
        float s = std::sin(half);
        return {a.x * s, a.y * s, a.z * s, std::cos(half)};
    }

    [[nodiscard]] static inline Quat from_euler_xyz(const Vec3f& radians) noexcept {
        Quat qx = from_axis_angle({1, 0, 0}, radians.x);
        Quat qy = from_axis_angle({0, 1, 0}, radians.y);
        Quat qz = from_axis_angle({0, 0, 1}, radians.z);
        return qz * qy * qx;
    }

    [[nodiscard]] constexpr Quat operator*(const Quat& o) const noexcept {
        return {
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
            w * o.w - x * o.x - y * o.y - z * o.z,
        };
    }

    [[nodiscard]] inline Quat normalized() const noexcept {
        float n = std::sqrt(x * x + y * y + z * z + w * w);
        if (n <= 0.0f) return {};
        float inv = 1.0f / n;
        return {x * inv, y * inv, z * inv, w * inv};
    }

    [[nodiscard]] static inline Quat slerp(const Quat& a, const Quat& b, float t) noexcept {
        float cos_theta = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        Quat b2 = b;
        if (cos_theta < 0.0f) {
            cos_theta = -cos_theta;
            b2 = {-b.x, -b.y, -b.z, -b.w};
        }
        if (cos_theta > 0.9995f) {
            return Quat{lerp(a.x, b2.x, t), lerp(a.y, b2.y, t), lerp(a.z, b2.z, t), lerp(a.w, b2.w, t)}.normalized();
        }
        float theta = safe_acos(cos_theta);
        float sin_theta = std::sin(theta);
        float wa = std::sin((1.0f - t) * theta) / sin_theta;
        float wb = std::sin(t * theta) / sin_theta;
        return {wa * a.x + wb * b2.x, wa * a.y + wb * b2.y, wa * a.z + wb * b2.z, wa * a.w + wb * b2.w};
    }

    [[nodiscard]] inline Mat4f to_mat4() const noexcept {
        Quat q = normalized();
        float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
        float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
        float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
        Mat4f r{};
        r(0, 0) = 1.0f - 2.0f * (yy + zz);
        r(0, 1) = 2.0f * (xy - wz);
        r(0, 2) = 2.0f * (xz + wy);
        r(1, 0) = 2.0f * (xy + wz);
        r(1, 1) = 1.0f - 2.0f * (xx + zz);
        r(1, 2) = 2.0f * (yz - wx);
        r(2, 0) = 2.0f * (xz - wy);
        r(2, 1) = 2.0f * (yz + wx);
        r(2, 2) = 1.0f - 2.0f * (xx + yy);
        return r;
    }

    [[nodiscard]] static inline Quat from_mat4(const Mat4f& m) noexcept {
        float trace = m(0, 0) + m(1, 1) + m(2, 2);
        Quat q{};
        if (trace > 0.0f) {
            float s = std::sqrt(trace + 1.0f) * 2.0f;
            q.w = 0.25f * s;
            q.x = (m(2, 1) - m(1, 2)) / s;
            q.y = (m(0, 2) - m(2, 0)) / s;
            q.z = (m(1, 0) - m(0, 1)) / s;
        } else if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2)) {
            float s = std::sqrt(1.0f + m(0, 0) - m(1, 1) - m(2, 2)) * 2.0f;
            q.w = (m(2, 1) - m(1, 2)) / s;
            q.x = 0.25f * s;
            q.y = (m(0, 1) + m(1, 0)) / s;
            q.z = (m(0, 2) + m(2, 0)) / s;
        } else if (m(1, 1) > m(2, 2)) {
            float s = std::sqrt(1.0f + m(1, 1) - m(0, 0) - m(2, 2)) * 2.0f;
            q.w = (m(0, 2) - m(2, 0)) / s;
            q.x = (m(0, 1) + m(1, 0)) / s;
            q.y = 0.25f * s;
            q.z = (m(1, 2) + m(2, 1)) / s;
        } else {
            float s = std::sqrt(1.0f + m(2, 2) - m(0, 0) - m(1, 1)) * 2.0f;
            q.w = (m(1, 0) - m(0, 1)) / s;
            q.x = (m(0, 2) + m(2, 0)) / s;
            q.y = (m(1, 2) + m(2, 1)) / s;
            q.z = 0.25f * s;
        }
        return q.normalized();
    }
};

struct Ray {
    Vec3f origin{0.0f, 0.0f, 0.0f};
    Vec3f dir{0.0f, 0.0f, 1.0f};
    float t_min = kEpsilon;
    float t_max = kInfinity;
    float time = 0.0f;
    float wavelength_nm = 0.0f; // 0 = broadband RGB, >0 = spectral wavelength in [380, 750] nm

    [[nodiscard]] constexpr Vec3f at(float t) const noexcept { return origin + dir * t; }
};

struct Bounds3f {
    Vec3f min{kInfinity, kInfinity, kInfinity};
    Vec3f max{-kInfinity, -kInfinity, -kInfinity};

    constexpr Bounds3f() = default;
    constexpr Bounds3f(const Vec3f& p) : min(p), max(p) {}
    constexpr Bounds3f(const Vec3f& lo, const Vec3f& hi) : min(lo), max(hi) {}

    [[nodiscard]] constexpr bool is_empty() const noexcept { return min.x > max.x || min.y > max.y || min.z > max.z; }
    constexpr void extend(const Vec3f& p) noexcept {
        min = min_vec(min, p);
        max = max_vec(max, p);
    }
    constexpr void extend(const Bounds3f& b) noexcept {
        if (b.is_empty()) return;
        min = min_vec(min, b.min);
        max = max_vec(max, b.max);
    }
    [[nodiscard]] constexpr Vec3f diagonal() const noexcept { return max - min; }
    [[nodiscard]] constexpr Vec3f centroid() const noexcept { return (min + max) * 0.5f; }
    [[nodiscard]] constexpr float surface_area() const noexcept {
        if (is_empty()) return 0.0f;
        Vec3f d = diagonal();
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    }
    [[nodiscard]] constexpr int max_extent_axis() const noexcept {
        Vec3f d = diagonal();
        if (d.x >= d.y && d.x >= d.z) return 0;
        if (d.y >= d.z) return 1;
        return 2;
    }
    [[nodiscard]] constexpr bool intersect_slab(const Vec3f& origin, const Vec3f& inv_dir, float t_min, float t_max,
                                                float& out_t0) const noexcept {
        float tx1 = (min.x - origin.x) * inv_dir.x;
        float tx2 = (max.x - origin.x) * inv_dir.x;
        float t0 = std::min(tx1, tx2);
        float t1 = std::max(tx1, tx2);
        float ty1 = (min.y - origin.y) * inv_dir.y;
        float ty2 = (max.y - origin.y) * inv_dir.y;
        t0 = std::max(t0, std::min(ty1, ty2));
        t1 = std::min(t1, std::max(ty1, ty2));
        float tz1 = (min.z - origin.z) * inv_dir.z;
        float tz2 = (max.z - origin.z) * inv_dir.z;
        t0 = std::max(t0, std::min(tz1, tz2));
        t1 = std::min(t1, std::max(tz1, tz2));
        t0 = std::max(t0, t_min);
        t1 = std::min(t1, t_max);
        out_t0 = t0;
        return t1 >= t0;
    }
};

// Local shading frame with +Z along normal (Duff et al. 2017 branchless ONB)
struct Frame {
    Vec3f tangent{1.0f, 0.0f, 0.0f};
    Vec3f bitangent{0.0f, 1.0f, 0.0f};
    Vec3f normal{0.0f, 0.0f, 1.0f};

    [[nodiscard]] static inline Frame from_normal(const Vec3f& n) noexcept {
        Vec3f nn = normalize(n);
        float sign = std::copysign(1.0f, nn.z);
        float a = -1.0f / (sign + nn.z);
        float b = nn.x * nn.y * a;
        Vec3f t{1.0f + sign * nn.x * nn.x * a, sign * b, -sign * nn.x};
        Vec3f bt{b, sign + nn.y * nn.y * a, -nn.y};
        return {t, bt, nn};
    }

    [[nodiscard]] constexpr Vec3f to_local(const Vec3f& w) const noexcept {
        return {dot(w, tangent), dot(w, bitangent), dot(w, normal)};
    }
    [[nodiscard]] constexpr Vec3f to_world(const Vec3f& v) const noexcept {
        return tangent * v.x + bitangent * v.y + normal * v.z;
    }

    [[nodiscard]] static constexpr float cos_theta(const Vec3f& w) noexcept { return w.z; }
    [[nodiscard]] static inline float abs_cos_theta(const Vec3f& w) noexcept { return std::abs(w.z); }
    [[nodiscard]] static constexpr float sin2_theta(const Vec3f& w) noexcept {
        return std::max(0.0f, 1.0f - w.z * w.z);
    }
    [[nodiscard]] static inline float sin_theta(const Vec3f& w) noexcept { return std::sqrt(sin2_theta(w)); }
    [[nodiscard]] static inline float tan_theta(const Vec3f& w) noexcept { return sin_theta(w) / w.z; }
    [[nodiscard]] static constexpr float tan2_theta(const Vec3f& w) noexcept { return sin2_theta(w) / (w.z * w.z); }
    [[nodiscard]] static inline float cos_phi(const Vec3f& w) noexcept {
        float s = sin_theta(w);
        return s == 0.0f ? 1.0f : std::clamp(w.x / s, -1.0f, 1.0f);
    }
    [[nodiscard]] static inline float sin_phi(const Vec3f& w) noexcept {
        float s = sin_theta(w);
        return s == 0.0f ? 0.0f : std::clamp(w.y / s, -1.0f, 1.0f);
    }
    [[nodiscard]] static constexpr bool same_hemisphere(const Vec3f& a, const Vec3f& b) noexcept {
        return a.z * b.z > 0.0f;
    }
};

struct Transform {
    Mat4f matrix = Mat4f::identity();
    Mat4f inv_matrix = Mat4f::identity();

    constexpr Transform() = default;
    explicit Transform(const Mat4f& m) : matrix(m), inv_matrix(m.inverse()) {}
    constexpr Transform(const Mat4f& m, const Mat4f& inv) : matrix(m), inv_matrix(inv) {}

    [[nodiscard]] static inline Transform from_trs(const Vec3f& t, const Quat& r, const Vec3f& s) noexcept {
        return Transform(Mat4f::translate(t) * r.to_mat4() * Mat4f::scale(s));
    }
    [[nodiscard]] static inline Transform look_at(const Vec3f& eye, const Vec3f& target, const Vec3f& up) noexcept {
        Mat4f m = Mat4f::look_at(eye, target, up);
        return Transform(m, m.inverse());
    }

    [[nodiscard]] constexpr Vec3f apply_point(const Vec3f& p) const noexcept { return matrix.transform_point(p); }
    [[nodiscard]] constexpr Vec3f apply_vector(const Vec3f& v) const noexcept { return matrix.transform_vector(v); }
    [[nodiscard]] inline Vec3f apply_normal(const Vec3f& n) const noexcept {
        // Inverse-transpose
        return normalize({
            inv_matrix(0, 0) * n.x + inv_matrix(1, 0) * n.y + inv_matrix(2, 0) * n.z,
            inv_matrix(0, 1) * n.x + inv_matrix(1, 1) * n.y + inv_matrix(2, 1) * n.z,
            inv_matrix(0, 2) * n.x + inv_matrix(1, 2) * n.y + inv_matrix(2, 2) * n.z,
        });
    }
    [[nodiscard]] constexpr Vec3f inverse_point(const Vec3f& p) const noexcept { return inv_matrix.transform_point(p); }
    [[nodiscard]] constexpr Vec3f inverse_vector(const Vec3f& v) const noexcept {
        return inv_matrix.transform_vector(v);
    }
    [[nodiscard]] constexpr Ray inverse_ray(const Ray& r) const noexcept {
        return Ray{inverse_point(r.origin), inverse_vector(r.dir), r.t_min, r.t_max, r.time};
    }
    [[nodiscard]] constexpr Bounds3f apply_bounds(const Bounds3f& b) const noexcept {
        if (b.is_empty()) return b;
        Bounds3f out{};
        for (int i = 0; i < 8; ++i) {
            Vec3f corner{
                (i & 1) ? b.max.x : b.min.x,
                (i & 2) ? b.max.y : b.min.y,
                (i & 4) ? b.max.z : b.min.z,
            };
            out.extend(apply_point(corner));
        }
        return out;
    }
    [[nodiscard]] constexpr Transform operator*(const Transform& o) const noexcept {
        return Transform(matrix * o.matrix, o.inv_matrix * inv_matrix);
    }
};

// Rigid/TRS animated transform for Motion Blur (Feature J)
struct AnimatedTransform {
    Vec3f t0{0.0f, 0.0f, 0.0f}, t1{0.0f, 0.0f, 0.0f};
    Quat r0{}, r1{};
    Vec3f s0{1.0f, 1.0f, 1.0f}, s1{1.0f, 1.0f, 1.0f};
    bool is_animated = false;

    [[nodiscard]] inline Transform interpolate(float time) const noexcept {
        if (!is_animated) return Transform::from_trs(t0, r0, s0);
        float u = clamp01(time);
        return Transform::from_trs(lerp(t0, t1, u), Quat::slerp(r0, r1, u), lerp(s0, s1, u));
    }
    [[nodiscard]] inline Bounds3f motion_bounds(const Bounds3f& local_bounds) const noexcept {
        if (!is_animated) return Transform::from_trs(t0, r0, s0).apply_bounds(local_bounds);
        Bounds3f out{};
        constexpr int kSteps = 16;
        for (int i = 0; i <= kSteps; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(kSteps);
            out.extend(interpolate(u).apply_bounds(local_bounds));
        }
        return out;
    }
};

} // namespace lucent
