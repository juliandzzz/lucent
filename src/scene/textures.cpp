#include <lucent/scene/scene.hpp>
#include <lucent/core/sampler.hpp>

namespace lucent {
namespace {

float noise(Vec3f p) noexcept {
    auto fade = [](float t) { return t * t * t * (t * (6 * t - 15) + 10); };
    uint32_t cell[3]{};
    for (int i = 0; i < 3; ++i) {
        float base = std::floor(p[i]);
        cell[i] = static_cast<uint32_t>(static_cast<int>(std::fmod(base, 65536.f))) & 65535u;
        p[i] = fade(p[i] - base);
    }
    auto value = [&](uint32_t x, uint32_t y, uint32_t z) {
        uint32_t a = (cell[0] + x) & 65535u, b = (cell[1] + y) & 65535u, c = (cell[2] + z) & 65535u;
        return float(hash_u32(a ^ hash_u32(b ^ hash_u32(c))) >> 8) * (1.f / 16777216.f);
    };
    auto plane = [&](uint32_t z) {
        return lerp(lerp(value(0, 0, z), value(1, 0, z), p.x), lerp(value(0, 1, z), value(1, 1, z), p.x), p.y);
    };
    return lerp(plane(0), plane(1), p.z);
}

Color3f bilinear(const CompiledScene& s, const GpuTexture& t, Vec2f uv) noexcept {
    if (!t.width || !t.height) return {};
    for (int axis = 0; axis < 2; ++axis) {
        float& u = uv[axis];
        if (t.border_mode == BORDER_REPEAT)
            u -= std::floor(u);
        else if (t.border_mode == BORDER_CLAMP)
            u = clamp01(u);
        else if (u < -1 || u > 2)
            return {};
    }
    float x = uv.x * t.width - 0.5f, y = uv.y * t.height - 0.5f;
    int64_t i = std::floor(x), j = std::floor(y);
    auto tap = [&](int64_t a, int64_t b) -> Color3f {
        if (t.border_mode == BORDER_REPEAT) {
            a = (a + t.width) % t.width;
            b = (b + t.height) % t.height;
        } else if (t.border_mode == BORDER_CLAMP) {
            a = std::clamp<int64_t>(a, 0, t.width - 1);
            b = std::clamp<int64_t>(b, 0, t.height - 1);
        } else if (a < 0 || a >= t.width || b < 0 || b >= t.height)
            return {};
        return from_gpu_color(s.texture_pixels[t.pixel_offset + b * t.width + a]);
    };
    return lerp(lerp(tap(i, j), tap(i + 1, j), x - i), lerp(tap(i, j + 1), tap(i + 1, j + 1), x - i), y - j);
}

} // namespace

float procedural_fbm3d(const Vec3f& p, uint32_t octaves) noexcept {
    float f = 0, amplitude = 1, total = 0;
    Vec3f q = p;
    for (uint32_t i = 0; i < std::min(octaves, 24u) && is_finite(q); ++i) {
        f += amplitude * noise(q);
        total += amplitude;
        amplitude *= 0.5f;
        q = q * 2.03f + Vec3f{13.1f, 7.7f, 2.9f};
    }
    return total > 0 ? f / total : 0;
}

Color3f eval_texture(const CompiledScene& s, uint32_t idx, Vec2f uv, const Vec3f& p) noexcept {
    if (idx >= s.textures.size()) return {};
    const auto& t = s.textures[idx];
    uv = uv * Vec2f{t.scale_u, t.scale_v};
    if (!is_finite(uv.x) || !is_finite(uv.y)) return {};
    auto a = from_gpu_color(t.color0), b = from_gpu_color(t.color1);
    switch (t.type) {
    case TEX_CONSTANT:
        return a;
    case TEX_CHECKERBOARD: {
        auto odd = [](float f) { return std::fmod(std::floor(f), 2.f) != 0; };
        return odd(uv.x) != odd(uv.y) ? b : a;
    }
    case TEX_IMAGE:
    case TEX_NORMAL:
        return bilinear(s, t, uv);
    case TEX_NOISE3D:
        return lerp(a, b, procedural_fbm3d(p * t.scale_u, t.color0.w > 0 ? std::min(t.color0.w, 24.f) : 4));
    default:
        return {};
    }
}

float eval_texture_scalar(const CompiledScene& s, uint32_t idx, Vec2f uv, const Vec3f& p) noexcept {
    return eval_texture(s, idx, uv, p).luminance();
}

} // namespace lucent
