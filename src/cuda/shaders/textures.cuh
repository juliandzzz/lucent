#pragma once

#include "common.cuh"

namespace lucent::cuda_rt {

__device__ inline float fbm(float3 p, uint octaves) {
    float sum = 0, weight = 1, total = 0;
    for (uint j = 0; j < min(octaves, 24u); ++j) {
        float3 t = fract(p);
        t = t * t * t * (t * (6 * t - 15) + 10);
        uint3 cell = u3(i3(fmod(floor(p), 65536.0f)));
        for (uint i = 0; i < 8; ++i) {
            uint3 bit = (u3(i) >> u3(0, 1, 2)) & 1u;
            uint3 c = (cell + bit) & 65535u;
            float3 w = select(1 - t, t, bit != 0u);
            sum += weight * w.x * w.y * w.z * float(hash32(c.x ^ hash32(c.y ^ hash32(c.z))) >> 8) * 0x1p-24f;
        }
        total += weight;
        weight *= 0.5f;
        p = p * 2.03f + f3(13.1f, 7.7f, 2.9f);
    }
    return sum / max(total, 1.0f);
}
__device__ inline float3 tap(const Scene& s, GpuTexture tex, int2 i) {
    int2 dim = i2(tex.width, tex.height);
    if (tex.border_mode == BORDER_REPEAT)
        i = (i + dim) % dim;
    else if (tex.border_mode == BORDER_CLAMP)
        i = clamp(i, i2(0), dim - 1);
    else if (any(i < 0) || any(i >= dim))
        return f3(0);
    // Image::load already decoded sRGB image textures before upload.
    return xyz(s.texture_pixels[tex.pixel_offset + i.y * tex.width + i.x]);
}
__device__ inline float3 texture_value(const Scene& s, uint idx, float2 uv, float3 p) {
    GpuTexture t = s.textures[idx];
    uv *= f2(t.scale_u, t.scale_v);
    if (t.type == TEX_CONSTANT) return xyz(t.color0);
    if (t.type == TEX_CHECKERBOARD) {
        bool2 odd = fmod(floor(uv), 2.0f) != 0;
        return odd.x != odd.y ? xyz(t.color1) : xyz(t.color0);
    }
    if (t.type == TEX_NOISE3D)
        return mix(xyz(t.color0), xyz(t.color1), fbm(p * t.scale_u, t.color0.w > 0 ? uint(t.color0.w) : 4u));
    if (!t.width || !t.height) return f3(0);
    if (t.border_mode == BORDER_REPEAT)
        uv = fract(uv);
    else if (t.border_mode == BORDER_CLAMP)
        uv = saturate(uv);
    else if (any(uv < -1) || any(uv > 2))
        return f3(0);
    float2 xy = uv * f2(t.width, t.height) - 0.5f, f = fract(xy);
    int2 a = i2(floor(xy));
    return mix(mix(tap(s, t, a), tap(s, t, a + i2(1, 0)), f.x), mix(tap(s, t, a + i2(0, 1)), tap(s, t, a + 1), f.x),
               f.y);
}

} // namespace lucent::cuda_rt
