#pragma once

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#elif defined(LUCENT_CUDA_SYNTAX_CHECK)
#include "../../../scripts/cuda_syntax_stub.hpp"
#endif

#include <lucent/scene/gpu_types.h>
#include <bit>
#include <cmath>
#include <type_traits>

namespace lucent::cuda_rt {
using namespace lucent;
using uint = unsigned int;

#ifndef M_PI_F
inline constexpr float M_PI_F = 3.14159265358979323846f;
#endif
#ifndef M_1_PI_F
inline constexpr float M_1_PI_F = 0.31830988618379067154f;
#endif

// CUDA vectors are plain aggregates: a single argument here is a splat, not {x,0,...}.
LU_HD inline float2 f2(float x, float y) { return make_float2(x, y); }
LU_HD inline float2 f2(float x) { return f2(x, x); }
LU_HD inline float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
LU_HD inline float3 f3(float x) { return f3(x, x, x); }
LU_HD inline float4 f4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
LU_HD inline float4 f4(float x) { return f4(x, x, x, x); }
LU_HD inline int2 i2(int x, int y) { return make_int2(x, y); }
LU_HD inline int2 i2(int x) { return i2(x, x); }
LU_HD inline int3 i3(int x, int y, int z) { return make_int3(x, y, z); }
LU_HD inline int3 i3(int x) { return i3(x, x, x); }
LU_HD inline uint2 u2(uint x, uint y) { return make_uint2(x, y); }
LU_HD inline uint2 u2(uint x) { return u2(x, x); }
LU_HD inline uint3 u3(uint x, uint y, uint z) { return make_uint3(x, y, z); }
LU_HD inline uint3 u3(uint x) { return u3(x, x, x); }
LU_HD inline uint4 u4(uint x, uint y, uint z, uint w) { return make_uint4(x, y, z, w); }
LU_HD inline uint4 u4(uint x) { return u4(x, x, x, x); }
LU_HD inline float3 f3(float2 a, float z) { return f3(a.x, a.y, z); }
LU_HD inline float3 f3(float x, float2 b) { return f3(x, b.x, b.y); }
LU_HD inline float4 f4(float3 a, float w) { return f4(a.x, a.y, a.z, w); }
LU_HD inline float4 f4(float2 a, float2 b) { return f4(a.x, a.y, b.x, b.y); }
LU_HD inline float4 f4(float2 a, float z, float w) { return f4(a.x, a.y, z, w); }
LU_HD inline float2 f2(int2 a) { return f2(float(a.x), float(a.y)); }
LU_HD inline float2 f2(uint2 a) { return f2(float(a.x), float(a.y)); }
LU_HD inline float3 f3(int3 a) { return f3(float(a.x), float(a.y), float(a.z)); }
LU_HD inline float3 f3(uint3 a) { return f3(float(a.x), float(a.y), float(a.z)); }
LU_HD inline int2 i2(float2 a) { return i2(int(a.x), int(a.y)); }
LU_HD inline int3 i3(float3 a) { return i3(int(a.x), int(a.y), int(a.z)); }
LU_HD inline uint2 u2(float2 a) { return u2(uint(a.x), uint(a.y)); }
LU_HD inline uint3 u3(float3 a) { return u3(uint(a.x), uint(a.y), uint(a.z)); }
LU_HD inline uint3 u3(int3 a) { return u3(uint(a.x), uint(a.y), uint(a.z)); }

LU_HD inline float2 lu_f2(lu_float2 a) { return f2(a.x, a.y); }
LU_HD inline lu_float2 to_ct_f2(float2 a) { return {a.x, a.y}; }
LU_HD inline float3 lu_f3(lu_float3 a) { return f3(a.x, a.y, a.z); }
LU_HD inline lu_float3 to_ct_f3(float3 a) { return {a.x, a.y, a.z}; }
LU_HD inline float4 lu_f4(lu_float4 a) { return f4(a.x, a.y, a.z, a.w); }
LU_HD inline lu_float4 to_ct_f4(float4 a) { return {a.x, a.y, a.z, a.w}; }
LU_HD inline float2 f2(lu_float2 a) { return lu_f2(a); }
LU_HD inline float2 f2(float2 a) { return a; }
LU_HD inline float3 f3(lu_float3 a) { return lu_f3(a); }
LU_HD inline float3 f3(float3 a) { return a; }
LU_HD inline float4 f4(lu_float4 a) { return lu_f4(a); }
LU_HD inline float4 f4(float4 a) { return a; }
template <class V> LU_HD inline float2 xy(V a) { return f2(a.x, a.y); }
template <class V> LU_HD inline float2 xz(V a) { return f2(a.x, a.z); }
template <class V> LU_HD inline float2 yz(V a) { return f2(a.y, a.z); }
template <class V> LU_HD inline float2 yx(V a) { return f2(a.y, a.x); }
template <class V> LU_HD inline float3 xyz(V a) { return f3(a.x, a.y, a.z); }

// Comparison masks use one integer per lane, not byte-sized bool storage.
using bool2 = uint2;
using bool3 = uint3;
using bool4 = uint4;

namespace detail {
template <class V> struct Traits;
template <class T, int N, class Mask> struct VectorInfo {
    using scalar = T;
    using mask = Mask;
    static constexpr int size = N;
};
template <> struct Traits<float2> : VectorInfo<float, 2, bool2> {};
template <> struct Traits<float3> : VectorInfo<float, 3, bool3> {};
template <> struct Traits<float4> : VectorInfo<float, 4, bool4> {};
template <> struct Traits<int2> : VectorInfo<int, 2, bool2> {};
template <> struct Traits<int3> : VectorInfo<int, 3, bool3> {};
template <> struct Traits<uint2> : VectorInfo<uint, 2, bool2> {};
template <> struct Traits<uint3> : VectorInfo<uint, 3, bool3> {};
template <> struct Traits<uint4> : VectorInfo<uint, 4, bool4> {};
template <class V> using Scalar = typename Traits<V>::scalar;
template <class V> using Mask = typename Traits<V>::mask;
template <class V>
concept Vector = requires { typename Traits<V>::scalar; };
template <class V>
concept Floating = Vector<V> && std::is_same_v<Scalar<V>, float>;

template <class R, class V, class F> LU_HD inline R map(V a, F op) {
    if constexpr (Traits<V>::size == 2)
        return {op(a.x), op(a.y)};
    else if constexpr (Traits<V>::size == 3)
        return {op(a.x), op(a.y), op(a.z)};
    else
        return {op(a.x), op(a.y), op(a.z), op(a.w)};
}
template <class R, class V, class F> LU_HD inline R zip(V a, V b, F op) {
    if constexpr (Traits<V>::size == 2)
        return {op(a.x, b.x), op(a.y, b.y)};
    else if constexpr (Traits<V>::size == 3)
        return {op(a.x, b.x), op(a.y, b.y), op(a.z, b.z)};
    else
        return {op(a.x, b.x), op(a.y, b.y), op(a.z, b.z), op(a.w, b.w)};
}
} // namespace detail

// Do not index via (&v.x)[i]: the fields of CUDA aggregates are distinct subobjects.
template <class V> LU_HD inline auto& component(V& v, int i) {
    using T = detail::Traits<std::remove_const_t<V>>;
    if constexpr (T::size == 4)
        if (i == 3) return v.w;
    if constexpr (T::size >= 3)
        if (i == 2) return v.z;
    return i == 1 ? v.y : v.x;
}
template <detail::Vector V> LU_HD inline V splat(detail::Scalar<V> s) {
    return detail::map<V>(V{}, [=](auto) { return s; });
}

#define LU_VECTOR_BINARY(OP, R)                                                                                        \
    template <detail::Vector V> LU_HD inline R operator OP(V a, V b) {                                                 \
        return detail::zip<R>(a, b, [](auto x, auto y) { return x OP y; });                                            \
    }                                                                                                                  \
    template <detail::Vector V> LU_HD inline R operator OP(V a, detail::Scalar<V> b) { return a OP splat<V>(b); }      \
    template <detail::Vector V> LU_HD inline R operator OP(detail::Scalar<V> a, V b) { return splat<V>(a) OP b; }
LU_VECTOR_BINARY(+, V)
LU_VECTOR_BINARY(-, V)
LU_VECTOR_BINARY(*, V)
LU_VECTOR_BINARY(/, V)
LU_VECTOR_BINARY(%, V)
LU_VECTOR_BINARY(&, V)
LU_VECTOR_BINARY(|, V)
LU_VECTOR_BINARY(^, V)
LU_VECTOR_BINARY(<<, V)
LU_VECTOR_BINARY(>>, V)
LU_VECTOR_BINARY(==, detail::Mask<V>)
LU_VECTOR_BINARY(!=, detail::Mask<V>)
LU_VECTOR_BINARY(<, detail::Mask<V>)
LU_VECTOR_BINARY(>, detail::Mask<V>)
LU_VECTOR_BINARY(<=, detail::Mask<V>)
LU_VECTOR_BINARY(>=, detail::Mask<V>)
#undef LU_VECTOR_BINARY

#define LU_VECTOR_ASSIGN(OP)                                                                                           \
    template <detail::Vector V, class T> LU_HD inline V& operator OP## = (V & a, T b) { return a = a OP b; }
LU_VECTOR_ASSIGN(+)
LU_VECTOR_ASSIGN(-)
LU_VECTOR_ASSIGN(*)
LU_VECTOR_ASSIGN(/)
#undef LU_VECTOR_ASSIGN
LU_HD inline lu_float3& operator+=(lu_float3& a, float3 b) { return a = to_ct_f3(lu_f3(a) + b); }

template <detail::Vector V> LU_HD inline V operator-(V a) {
    return detail::map<V>(a, [](auto x) { return -x; });
}
template <detail::Vector V> LU_HD inline bool any(V v) {
    if constexpr (detail::Traits<V>::size == 4)
        if (v.w) return true;
    if constexpr (detail::Traits<V>::size >= 3)
        if (v.z) return true;
    return v.x || v.y;
}
template <detail::Vector V> LU_HD inline bool all(V v) {
    if constexpr (detail::Traits<V>::size == 4)
        if (!v.w) return false;
    if constexpr (detail::Traits<V>::size >= 3)
        if (!v.z) return false;
    return v.x && v.y;
}
template <class T> LU_HD inline T select(T a, T b, bool choice) { return choice ? b : a; }
template <detail::Vector V> LU_HD inline V select(V a, V b, detail::Mask<V> choice) {
    if (choice.x) a.x = b.x;
    if (choice.y) a.y = b.y;
    if constexpr (detail::Traits<V>::size >= 3)
        if (choice.z) a.z = b.z;
    if constexpr (detail::Traits<V>::size == 4)
        if (choice.w) a.w = b.w;
    return a;
}

using ::fmaxf;
using ::fminf;
LU_HD inline float min(float a, float b) { return fminf(a, b); }
LU_HD inline float max(float a, float b) { return fmaxf(a, b); }
template <class T>
    requires std::is_integral_v<T>
LU_HD inline T min(T a, T b) {
    return a < b ? a : b;
}
template <class T>
    requires std::is_integral_v<T>
LU_HD inline T max(T a, T b) {
    return a > b ? a : b;
}
LU_HD inline float abs(float x) { return ::fabsf(x); }
LU_HD inline int abs(int x) { return ::abs(x); }
LU_HD inline float fract(float x) { return x - ::floorf(x); }
LU_HD inline float sign(float x) { return float((x > 0) - (x < 0)); }
LU_HD inline float rsqrt(float x) { return ::rsqrtf(x); }
LU_HD inline float saturate(float x) { return min(1.0f, max(0.0f, x)); }
LU_HD inline uint as_uint(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    return std::bit_cast<uint>(x);
#endif
}
LU_HD inline float as_float(uint x) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(x);
#else
    return std::bit_cast<float>(x);
#endif
}
LU_HD inline uint2 as_uint(float2 x) { return u2(as_uint(x.x), as_uint(x.y)); }
LU_HD inline float2 as_float(uint2 x) { return f2(as_float(x.x), as_float(x.y)); }
LU_HD inline uint3 as_uint(float3 x) { return u3(as_uint(x.x), as_uint(x.y), as_uint(x.z)); }
LU_HD inline float3 as_float(uint3 x) { return f3(as_float(x.x), as_float(x.y), as_float(x.z)); }
LU_HD inline uint4 as_uint(float4 x) { return u4(as_uint(x.x), as_uint(x.y), as_uint(x.z), as_uint(x.w)); }
LU_HD inline float4 as_float(uint4 x) { return f4(as_float(x.x), as_float(x.y), as_float(x.z), as_float(x.w)); }

#define LU_VECTOR_MATH_2(F)                                                                                            \
    template <detail::Vector V> LU_HD inline V F(V a, V b) {                                                           \
        return detail::zip<V>(a, b, [](auto x, auto y) { return F(x, y); });                                           \
    }                                                                                                                  \
    template <detail::Vector V> LU_HD inline V F(V a, detail::Scalar<V> b) { return F(a, splat<V>(b)); }               \
    template <detail::Vector V> LU_HD inline V F(detail::Scalar<V> a, V b) { return F(splat<V>(a), b); }
LU_HD inline float fmod(float a, float b) { return ::fmodf(a, b); }
LU_HD inline float copysign(float a, float b) { return ::copysignf(a, b); }
LU_HD inline float pow(float a, float b) { return ::powf(a, b); }
LU_HD inline float atan2(float a, float b) { return ::atan2f(a, b); }
LU_VECTOR_MATH_2(min)
LU_VECTOR_MATH_2(max)
LU_VECTOR_MATH_2(fminf)
LU_VECTOR_MATH_2(fmaxf)
LU_VECTOR_MATH_2(fmod)
LU_VECTOR_MATH_2(copysign)
LU_VECTOR_MATH_2(pow)
#undef LU_VECTOR_MATH_2

#define LU_VECTOR_MATH(F)                                                                                              \
    template <detail::Vector V> LU_HD inline V F(V a) {                                                                \
        return detail::map<V>(a, [](auto x) { return F(x); });                                                         \
    }
#define LU_FLOAT_MATH(F)                                                                                               \
    LU_HD inline float F(float x) { return ::F##f(x); }                                                                \
    LU_VECTOR_MATH(F)
LU_VECTOR_MATH(abs)
LU_VECTOR_MATH(saturate)
LU_VECTOR_MATH(fract)
LU_VECTOR_MATH(sign)
LU_VECTOR_MATH(rsqrt)
LU_FLOAT_MATH(sqrt)
LU_FLOAT_MATH(log)
LU_FLOAT_MATH(log2)
LU_FLOAT_MATH(exp)
LU_FLOAT_MATH(exp2)
LU_FLOAT_MATH(floor)
LU_FLOAT_MATH(ceil)
LU_FLOAT_MATH(round)
LU_FLOAT_MATH(sin)
LU_FLOAT_MATH(cos)
LU_FLOAT_MATH(tan)
LU_FLOAT_MATH(asin)
LU_FLOAT_MATH(acos)
LU_FLOAT_MATH(atan)
#undef LU_FLOAT_MATH
#undef LU_VECTOR_MATH

template <class T, class L, class H> LU_HD inline T clamp(T x, L lo, H hi) { return min(max(x, lo), hi); }
template <class T, class U> LU_HD inline T mix(T a, T b, U t) { return a + (b - a) * t; }
template <class T, class U> LU_HD inline T smoothstep(U lo, U hi, T x) {
    T t = saturate((x - lo) / (hi - lo));
    return t * t * (3 - 2 * t);
}
LU_HD inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
LU_HD inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
LU_HD inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
LU_HD inline float3 cross(float3 a, float3 b) {
    return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
template <detail::Floating V> LU_HD inline float length(V a) { return sqrt(dot(a, a)); }
template <detail::Floating V> LU_HD inline V normalize(V a) { return a * rsqrt(dot(a, a)); }
LU_HD inline float3 reflect(float3 d, float3 n) { return d - 2 * dot(d, n) * n; }
LU_HD inline float3 refract(float3 d, float3 n, float eta) {
    float c = dot(n, d), k = 1 - eta * eta * (1 - c * c);
    return k < 0 ? f3(0) : eta * d - (eta * c + sqrt(k)) * n;
}

struct float3x3 {
    float3 c[3];
    LU_HD float3x3() = default;
    LU_HD explicit float3x3(float s) : c{{s, 0, 0}, {0, s, 0}, {0, 0, s}} {}
    LU_HD float3x3(float3 x, float3 y, float3 z) : c{x, y, z} {}
    LU_HD float3& operator[](int i) { return c[i]; }
    LU_HD const float3& operator[](int i) const { return c[i]; }
};
LU_HD inline float3 operator*(const float3x3& m, float3 v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z; }
LU_HD inline float3x3 operator*(const float3x3& a, const float3x3& b) { return {a * b[0], a * b[1], a * b[2]}; }
LU_HD inline float3x3 transpose(const float3x3& a) {
    return {f3(a[0].x, a[1].x, a[2].x), f3(a[0].y, a[1].y, a[2].y), f3(a[0].z, a[1].z, a[2].z)};
}

// Reductions and scans require a full warp. Divergent queue reservation uses its own active mask.
template <class T> __device__ __forceinline__ T warp_sum(T v) {
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, i);
    return v;
}
template <class T> __device__ __forceinline__ T warp_min(T v) {
    for (int i = 16; i; i >>= 1)
        v = min(v, __shfl_xor_sync(0xffffffffu, v, i));
    return v;
}
template <class T> __device__ __forceinline__ T warp_prefix_exclusive_sum(T v) {
    uint lane = threadIdx.x & 31u;
    v = __shfl_up_sync(0xffffffffu, v, 1);
    if (!lane) v = T(0);
    for (uint i = 1; i < 32; i <<= 1) {
        T prev = __shfl_up_sync(0xffffffffu, v, i);
        if (lane >= i) v += prev;
    }
    return v;
}
template <class T> __device__ __forceinline__ T warp_broadcast_first(T v) {
    uint mask = __activemask();
    return __shfl_sync(mask, v, __ffs(mask) - 1);
}
template <class T> __device__ __forceinline__ T quad_shuffle(T v, int index) {
    // Adjacent quads may be at different iterations of a facet chain.
    const uint quad_mask = 0xfu << (threadIdx.x & 28u);
    return __shfl_sync(quad_mask, v, index, 4);
}
__device__ __forceinline__ float3 quad_shuffle(float3 v, int index) {
    return f3(quad_shuffle(v.x, index), quad_shuffle(v.y, index), quad_shuffle(v.z, index));
}
__device__ __forceinline__ uint ctz(uint v) { return v ? uint(__ffs(v) - 1) : 32u; }

} // namespace lucent::cuda_rt
