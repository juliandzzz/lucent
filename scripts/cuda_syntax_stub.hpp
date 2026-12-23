#pragma once

// Type checking without the CUDA SDK. Runtime calls and warp intrinsics are declarations, not CPU emulation.
#if defined(LUCENT_CUDA_SYNTAX_CHECK) && !defined(__CUDACC__)
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __constant__
#define __shared__
#define __launch_bounds__(...)
#define __align__(n) alignas(n)
#ifndef LU_HD
#define LU_HD
#endif

using uint = unsigned int;
struct alignas(8) float2 {
    float x, y;
};
inline constexpr float2 make_float2(float x, float y) { return {x, y}; }
struct alignas(4) float3 {
    float x, y, z;
};
inline constexpr float3 make_float3(float x, float y, float z) { return {x, y, z}; }
struct alignas(16) float4 {
    float x, y, z, w;
};
inline constexpr float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
struct alignas(8) int2 {
    int x, y;
};
inline constexpr int2 make_int2(int x, int y) { return {x, y}; }
struct alignas(4) int3 {
    int x, y, z;
};
inline constexpr int3 make_int3(int x, int y, int z) { return {x, y, z}; }
struct alignas(8) uint2 {
    uint x, y;
};
inline constexpr uint2 make_uint2(uint x, uint y) { return {x, y}; }
struct alignas(4) uint3 {
    uint x, y, z;
};
inline constexpr uint3 make_uint3(uint x, uint y, uint z) { return {x, y, z}; }
struct alignas(16) uint4 {
    uint x, y, z, w;
};
inline constexpr uint4 make_uint4(uint x, uint y, uint z, uint w) { return {x, y, z, w}; }

struct dim3 {
    uint x, y, z;
    constexpr dim3(uint x = 1, uint y = 1, uint z = 1) : x(x), y(y), z(z) {}
    constexpr dim3(uint3 v) : dim3(v.x, v.y, v.z) {}
    constexpr operator uint3() const { return {x, y, z}; }
};
extern const uint3 threadIdx, blockIdx;
extern const dim3 blockDim, gridDim;
inline constexpr int warpSize = 32;

template <class T> T atomicAdd(T*, T);
template <class T> T atomicExch(T*, T);
template <class T> T atomicCAS(T*, T, T);
template <class T> T atomicMin(T*, T);
template <class T> T atomicMax(T*, T);
template <class T> T atomicOr(T*, T);
template <class T> T __shfl_sync(uint, T, int, int = warpSize);
template <class T> T __shfl_up_sync(uint, T, uint, int = warpSize);
template <class T> T __shfl_down_sync(uint, T, uint, int = warpSize);
template <class T> T __shfl_xor_sync(uint, T, int, int = warpSize);
uint __ballot_sync(uint, int);
int __all_sync(uint, int);
int __any_sync(uint, int);
uint __activemask();
void __syncwarp(uint = 0xffffffffu);
void __syncthreads();
void __threadfence();
int __popc(uint);
int __ffs(int);
int __clz(uint);
uint __brev(uint);
inline uint __float_as_uint(float x) { return std::bit_cast<uint>(x); }
inline float __uint_as_float(uint x) { return std::bit_cast<float>(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void sincosf(float x, float* s, float* c) {
    *s = std::sin(x);
    *c = std::cos(x);
}

using cudaTextureObject_t = unsigned long long;
using cudaSurfaceObject_t = unsigned long long;
using cudaStream_t = struct CUstream_st*;
using cudaEvent_t = struct CUevent_st*;
using cudaArray_t = struct cudaArray*;
template <class T> T tex3D(cudaTextureObject_t, float, float, float);
template <class T> void surf3Dwrite(T, cudaSurfaceObject_t, int, int, int);

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorNoDevice = 100 };
enum cudaMemcpyKind {
    cudaMemcpyHostToHost,
    cudaMemcpyHostToDevice,
    cudaMemcpyDeviceToHost,
    cudaMemcpyDeviceToDevice,
    cudaMemcpyDefault
};
enum cudaResourceType { cudaResourceTypeArray };
enum cudaTextureAddressMode { cudaAddressModeWrap, cudaAddressModeClamp, cudaAddressModeMirror, cudaAddressModeBorder };
enum cudaTextureFilterMode { cudaFilterModePoint, cudaFilterModeLinear };
enum cudaTextureReadMode { cudaReadModeElementType, cudaReadModeNormalizedFloat };
enum cudaLimit { cudaLimitStackSize };
inline constexpr uint cudaArraySurfaceLoadStore = 2, cudaStreamNonBlocking = 1, cudaHostAllocDefault = 0;
struct cudaDeviceProp {
    char name[256];
    std::size_t totalGlobalMem, sharedMemPerBlock;
    int major, minor, multiProcessorCount, warpSize, maxThreadsPerBlock, maxThreadsPerMultiProcessor, maxTexture3D[3];
};
struct cudaExtent {
    std::size_t width, height, depth;
};
struct cudaPitchedPtr {
    void* ptr;
    std::size_t pitch, xsize, ysize;
};
struct cudaMemcpy3DParms {
    cudaArray_t srcArray, dstArray;
    cudaPitchedPtr srcPtr, dstPtr;
    cudaExtent extent;
    cudaMemcpyKind kind;
};
struct cudaResourceDesc {
    cudaResourceType resType;
    struct {
        struct {
            cudaArray_t array;
        } array;
    } res;
};
struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3];
    cudaTextureFilterMode filterMode;
    cudaTextureReadMode readMode;
    int normalizedCoords;
};
struct cudaChannelFormatDesc {};
struct cudaResourceViewDesc;
template <class T> cudaChannelFormatDesc cudaCreateChannelDesc();
cudaExtent make_cudaExtent(std::size_t, std::size_t, std::size_t);
cudaPitchedPtr make_cudaPitchedPtr(void*, std::size_t, std::size_t, std::size_t);

const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaPeekAtLastError();
cudaError_t cudaGetLastError();
cudaError_t cudaGetDeviceCount(int*);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceSetLimit(cudaLimit, std::size_t);
cudaError_t cudaMemGetInfo(std::size_t*, std::size_t*);
template <class T> cudaError_t cudaMalloc(T**, std::size_t);
template <class T> cudaError_t cudaMallocHost(T**, std::size_t);
template <class T> cudaError_t cudaHostAlloc(T**, std::size_t, uint);
cudaError_t cudaFree(void*);
cudaError_t cudaFreeHost(void*);
cudaError_t cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
cudaError_t cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t = nullptr);
cudaError_t cudaMemset(void*, int, std::size_t);
cudaError_t cudaMemsetAsync(void*, int, std::size_t, cudaStream_t = nullptr);
cudaError_t cudaMalloc3DArray(cudaArray_t*, const cudaChannelFormatDesc*, cudaExtent, uint = 0);
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms*);
cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms*, cudaStream_t = nullptr);
cudaError_t cudaFreeArray(cudaArray_t);
cudaError_t cudaCreateTextureObject(cudaTextureObject_t*, const cudaResourceDesc*, const cudaTextureDesc*,
                                    const cudaResourceViewDesc*);
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t);
cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t*, const cudaResourceDesc*);
cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t);
cudaError_t cudaStreamCreate(cudaStream_t*);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, uint);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
#endif
