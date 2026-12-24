#pragma once

// Shared binary layouts for C++23, Metal and CUDA.
#include <lucent/core/aov_pass.h>
#ifndef LU_HD
#ifdef __CUDACC__
#define LU_HD __host__ __device__
#else
#define LU_HD
#endif
#endif

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using lu_uint = uint;
using lu_int = int;
using lu_float2 = float2;
using lu_float3 = packed_float3;
using lu_float4 = float4;
#define LU_ALIGN16 alignas(16)
#else
#include <bit>
#include <cstdint>
namespace lucent {
using lu_uint = uint32_t;
using lu_int = int32_t;
struct alignas(8) lu_float2 {
    float x = 0.0f, y = 0.0f;
};
struct lu_float3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};
struct alignas(16) lu_float4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};
#define LU_ALIGN16 alignas(16)
#endif

#ifdef __METAL_VERSION__
constant constexpr lu_uint LU_INVALID_INDEX = 0xFFFFFFFFu;
#else
inline constexpr lu_uint LU_INVALID_INDEX = 0xFFFFFFFFu;
#endif

#ifndef __METAL_VERSION__
struct Bounds3f;

// Binary BVH: children are consecutive, leaves reference the primitive-index array.
struct alignas(32) GpuBvhNode {
    float min_x = 0, min_y = 0, min_z = 0;
    lu_uint left_or_first = 0;
    float max_x = 0, max_y = 0, max_z = 0;
    lu_uint count_axis = 0; // low 30 bits: primitive count (0 for internal nodes); high 2: split axis

    [[nodiscard]] LU_HD bool is_leaf() const noexcept { return prim_count() != 0; }
    [[nodiscard]] LU_HD lu_uint prim_count() const noexcept { return count_axis & 0x3FFFFFFFu; }
    [[nodiscard]] LU_HD lu_uint split_axis() const noexcept { return count_axis >> 30; }
    [[nodiscard]] Bounds3f bounds() const noexcept;
};
static_assert(sizeof(GpuBvhNode) == 32 && alignof(GpuBvhNode) == 32);
using BvhNode = GpuBvhNode;
#endif

enum GpuSamplerKind : lu_uint {
    SAMPLER_INDEPENDENT = 0,
    SAMPLER_HALTON = 1,
    SAMPLER_STRATIFIED = 2,
    SAMPLER_SOBOL = 3,
};

enum GpuIntegratorKind : lu_uint {
    INTEGRATOR_ADAPTIVE = 0,
    INTEGRATOR_BDPT = 1,
    INTEGRATOR_LIGHT_TRACER = 2,
    INTEGRATOR_MMLT = 3,
    INTEGRATOR_HYBRID = 4,
    INTEGRATOR_NORMALS = 5,
    INTEGRATOR_ALBEDO = 6,
    INTEGRATOR_DEPTH = 7,
    INTEGRATOR_BVH_COST = 8,
};

// Material types
enum GpuMaterialType : lu_uint {
    MAT_DIFFUSE = 0,
    MAT_CONDUCTOR = 1,
    MAT_DIELECTRIC = 2,
    MAT_ROUGH_CONDUCTOR = 3,
    MAT_ROUGH_DIELECTRIC = 4,
    MAT_PRINCIPLED = 5,
    MAT_IRIDESCENT = 6,
    MAT_HAIR = 7,
    MAT_PHASE_HG = 8,
    MAT_EMISSIVE_ONLY = 9,
    MAT_SUBSURFACE = 10,
    MAT_MICROGRAIN = 11,  // SIGGRAPH Asia 2023/2024 porous micro-ellipsoid grain + substrate BSDF
    MAT_WAVE_OPTICS = 12, // EGSR 2025 correlated scatterers wave-optics diffraction BSDF (Airy * Percus-Yevick S(q))
    MAT_FABRIC = 13, // Estevez & Kulla Charlie microfiber sheen + warp/weft yarn specular + thin-sheet translucency
};

LU_HD inline bool lu_principled_is_metal(float metallic) { return metallic > 0.5f; }

// Rough metals, frosted glass, and subsurface dielectric coats terminate the guide, but do not become diffuse.
LU_HD inline bool lu_aov_glossy(lu_uint type, float alpha, bool delta, float metallic) {
    return delta || type == MAT_CONDUCTOR || type == MAT_ROUGH_CONDUCTOR || type == MAT_ROUGH_DIELECTRIC ||
           type == MAT_SUBSURFACE || (type == MAT_PRINCIPLED && lu_principled_is_metal(metallic)) ||
           (alpha < 0.05f && (type == MAT_IRIDESCENT || type == MAT_WAVE_OPTICS));
}

LU_HD inline bool lu_continue_guide_chain(lu_uint type, float alpha, bool delta, bool transmission) {
    return delta || (alpha < 0.05f && (type == MAT_ROUGH_CONDUCTOR || type == MAT_ROUGH_DIELECTRIC ||
                                       type == MAT_IRIDESCENT || (type == MAT_WAVE_OPTICS && transmission)));
}

LU_HD inline float lu_demod_weight(lu_uint type, float metallic) {
    if (type == MAT_PRINCIPLED) return lu_principled_is_metal(metallic) ? 0.0f : 1.0f;
    return type == MAT_DIFFUSE || type == MAT_FABRIC ? 1.0f : 0.0f;
}

// The eye prefix owns ordinary lighting; a smooth tail after a diffuse receiver owns only its light hits.
// Through-glass prefixes remain specular until an actual rough interior is reached.
enum GpuAovPath : lu_uint {
    LU_AOV_CAMERA,
    LU_AOV_GLASS_ONE,
    LU_AOV_GLASS_TWO,
    LU_AOV_GLASS_THREE,
    LU_AOV_GLASS_FOUR,
    LU_AOV_SPECULAR,
    LU_AOV_TRANSMISSION,
    LU_AOV_DIFFUSE,
    LU_AOV_SUBSURFACE,
    LU_AOV_VOLUME,
    LU_AOV_CAUSTIC
};

LU_HD inline GpuAovPath lu_aov_scatter(GpuAovPath path, bool glossy, bool transmitted) {
    if (path == LU_AOV_SPECULAR || path == LU_AOV_TRANSMISSION || path == LU_AOV_SUBSURFACE || path == LU_AOV_VOLUME)
        return path;
    if (path == LU_AOV_DIFFUSE || path == LU_AOV_CAUSTIC) return glossy ? LU_AOV_CAUSTIC : LU_AOV_DIFFUSE;
    if (!glossy) return path == LU_AOV_CAMERA ? LU_AOV_DIFFUSE : LU_AOV_TRANSMISSION;
    if (!transmitted || path == LU_AOV_GLASS_FOUR) return LU_AOV_SPECULAR;
    return GpuAovPath(lu_uint(path) + 1u);
}

LU_HD inline GpuAovPath lu_aov_subsurface(GpuAovPath path) {
    if (path == LU_AOV_CAMERA) return LU_AOV_SUBSURFACE;
    if (path >= LU_AOV_GLASS_ONE && path <= LU_AOV_GLASS_FOUR) return LU_AOV_TRANSMISSION;
    if (path == LU_AOV_CAUSTIC) return LU_AOV_DIFFUSE;
    return path;
}

LU_HD inline GpuAovPass lu_aov_pass(GpuAovPath path) {
    switch (path) {
    case LU_AOV_CAMERA:
        return LU_AOV_PASS_EMISSION;
    case LU_AOV_VOLUME:
        return LU_AOV_PASS_VOLUME;
    case LU_AOV_DIFFUSE:
        return LU_AOV_PASS_DIFFUSE;
    case LU_AOV_SUBSURFACE:
        return LU_AOV_PASS_SUBSURFACE;
    case LU_AOV_CAUSTIC:
        return LU_AOV_PASS_CAUSTIC;
    case LU_AOV_TRANSMISSION:
        return LU_AOV_PASS_TRANSMISSION;
    default:
        return LU_AOV_PASS_SPECULAR;
    }
}

struct LU_ALIGN16 GpuSplitAov {
    // passes[LU_AOV_PASS_DIFFUSE].w and passes[LU_AOV_PASS_EMISSION].w hold first-albedo luma sum & sum of squares.
    lu_float4 passes[LU_AOV_PASS_COUNT];
    lu_float4 first_albedo, first_normal; // w = guide hit count and summed demodulation weight, respectively.
};
static_assert(sizeof(GpuSplitAov) == (LU_AOV_PASS_COUNT + 2) * 16 && alignof(GpuSplitAov) == 16,
              "GpuSplitAov layout mismatch");

struct LU_ALIGN16 WfGuide {
    lu_float3 albedo, normal, first_albedo, first_normal, throughput;
    lu_uint flags; // bit 0: pending, bit 1: has_guide
    lu_float3 passes[LU_AOV_PASS_COUNT];
    GpuAovPath path;
    float demod_weight;
    GpuAovPath sss_path;
};
static_assert(sizeof(WfGuide) == 160 && alignof(WfGuide) == 16, "WfGuide layout mismatch");

// Path classification must agree at sampled vertices and unsampled connection cuts.
LU_HD inline bool lu_specular_like(lu_uint type, float roughness) {
    return type == MAT_DIELECTRIC || type == MAT_CONDUCTOR ||
           ((type == MAT_ROUGH_DIELECTRIC || type == MAT_IRIDESCENT) && roughness <= 0.08f) ||
           (type == MAT_ROUGH_CONDUCTOR && roughness <= 0.05f);
}

// Physical path statistics, independent of walk orientation and strategy.
// Depth counts edges, not vertices; the emitter itself never contributes gloss.
enum : lu_uint { LU_MMLT_DEPTHS = 16, LU_NESTED_MMLT = 3, LU_NESTED_BDPT = 4 };

LU_HD inline float lu_nested_gloss(lu_uint type, float roughness) {
    if (type == MAT_DIELECTRIC || type == MAT_CONDUCTOR) return 1.0f;
    if (type != MAT_ROUGH_DIELECTRIC && type != MAT_ROUGH_CONDUCTOR) return 0.0f;
    if (roughness <= 0.005f) return 1.0f;
    if (roughness >= 0.25f) return 0.0f;
    const float t = (0.25f - roughness) / (0.25f - 0.005f);
    return t * t * (3.0f - 2.0f * t);
}

LU_HD inline float lu_nested_gate(float max_gloss, lu_uint interiors, bool supported_light) {
    if (!supported_light || !interiors || interiors >= LU_MMLT_DEPTHS) return 0.0f;
    return 0.5f * max_gloss;
}

// Soft balance with fixed alpha=1/8. Divide by the larger term first to avoid
// overflow, including on high-energy caustics. b_tilde=0 probes the whole share.
LU_HD inline float lu_nested_soft_weight(float g, float b_tilde) {
    if (!(g > 0.0f)) return 0.0f;
    if (b_tilde == 0.0f) return 1.0f;
    const float ag = 0.125f * g;
    if (ag > b_tilde) return 1.0f / (1.0f + b_tilde / ag);
    const float r = ag / b_tilde;
    return r / (1.0f + r);
}

// C_j is multiplexed in MMLT, but summed over cuts in independent BDPT.
// Include the inverse cut PMF in BOTH scores, not in both film deposits.
LU_HD inline float lu_nested_share(lu_uint filter, float max_gloss, lu_uint vertices, float y, float b_tilde) {
    const float a = lu_nested_gate(max_gloss, vertices - 2u, true);
    const float w = lu_nested_soft_weight(a * y * float(vertices), b_tilde);
    return a * (filter == LU_NESTED_MMLT ? w : 1.0f - w);
}

// Directional albedo of the softened Charlie lobe (hemisphere integral of D*G/(4*mu_o)).
// Rows: sqrt(alpha) = 0.2 + 0.8*i/15; columns: sqrt(mu) = j/31.
#ifdef __METAL_VERSION__
constant constexpr float
#elif defined(__CUDACC__)
static __device__ __constant__ float
#else
inline constexpr float
#endif
    kCharlieAlbedo[16][32] = {
        {0.0000000f, 0.0000005f, 0.0000123f, 0.0000949f, 0.0004436f, 0.0015631f, 0.0045104f, 0.0110467f,
         0.0233248f, 0.0427575f, 0.0683314f, 0.0956789f, 0.1183598f, 0.1309820f, 0.1317235f, 0.1223992f,
         0.1066925f, 0.0883065f, 0.0699970f, 0.0534121f, 0.0393196f, 0.0279113f, 0.0190500f, 0.0124590f,
         0.0077518f, 0.0045305f, 0.0024420f, 0.0011803f, 0.0004880f, 0.0001577f, 0.0000317f, 0.0000010f},
        {0.0000000f, 0.0000004f, 0.0000114f, 0.0000882f, 0.0004155f, 0.0014776f, 0.0043140f, 0.0107260f,
         0.0230864f, 0.0433480f, 0.0713320f, 0.1034049f, 0.1331261f, 0.1540622f, 0.1627317f, 0.1594811f,
         0.1472419f, 0.1296917f, 0.1100083f, 0.0904236f, 0.0722742f, 0.0562341f, 0.0425498f, 0.0312897f,
         0.0222760f, 0.0152256f, 0.0098705f, 0.0059584f, 0.0032486f, 0.0015098f, 0.0005194f, 0.0000659f},
        {0.0000000f, 0.0000004f, 0.0000113f, 0.0000879f, 0.0004153f, 0.0014818f, 0.0043444f, 0.0108639f,
         0.0235706f, 0.0447363f, 0.0746529f, 0.1101245f, 0.1447850f, 0.1716969f, 0.1864416f, 0.1884088f,
         0.1799025f, 0.1643921f, 0.1451595f, 0.1246955f, 0.1046349f, 0.0859279f, 0.0690587f, 0.0543636f,
         0.0418347f, 0.0312810f, 0.0225287f, 0.0154234f, 0.0098244f, 0.0055960f, 0.0025994f, 0.0006851f},
        {0.0000000f, 0.0000004f, 0.0000118f, 0.0000923f, 0.0004366f, 0.0015570f, 0.0045631f, 0.0114142f,
         0.0248020f, 0.0472253f, 0.0792293f, 0.1177904f, 0.1564906f, 0.1880402f, 0.2074519f, 0.2135379f,
         0.2081994f, 0.1947393f, 0.1764614f, 0.1559826f, 0.1350971f, 0.1149086f, 0.0960348f, 0.0790023f,
         0.0639151f, 0.0506181f, 0.0389796f, 0.0288991f, 0.0203038f, 0.0131410f, 0.0073678f, 0.0029390f},
        {0.0000000f, 0.0000005f, 0.0000130f, 0.0001011f, 0.0004773f, 0.0016971f, 0.0049569f, 0.0123585f,
         0.0267824f, 0.0509157f, 0.0854120f, 0.1272022f, 0.1696476f, 0.2051130f, 0.2282335f, 0.2375032f,
         0.2346253f, 0.2228327f, 0.2054572f, 0.1851953f, 0.1639354f, 0.1428677f, 0.1226830f, 0.1040448f,
         0.0871297f, 0.0717804f, 0.0578667f, 0.0452969f, 0.0340189f, 0.0240134f, 0.0152856f, 0.0078492f},
        {0.0000000f, 0.0000005f, 0.0000147f, 0.0001143f, 0.0005376f, 0.0019026f, 0.0055265f, 0.0136993f,
         0.0295250f, 0.0558591f, 0.0933517f, 0.1387009f, 0.1848792f, 0.2238646f, 0.2500249f, 0.2617244f,
         0.2606372f, 0.2500279f, 0.2332893f, 0.2131874f, 0.1916735f, 0.1699884f, 0.1488601f, 0.1290543f,
         0.1107955f, 0.0939052f, 0.0782330f, 0.0636712f, 0.0501579f, 0.0376722f, 0.0262265f, 0.0158479f},
        {0.0000000f, 0.0000006f, 0.0000170f, 0.0001321f, 0.0006189f, 0.0021770f, 0.0062790f, 0.0154482f,
         0.0330461f, 0.0620802f, 0.1030966f, 0.1523917f, 0.2023945f, 0.2446492f, 0.2733366f, 0.2868399f,
         0.2869440f, 0.2770340f, 0.2606013f, 0.2404830f, 0.2186778f, 0.1964552f, 0.1745594f, 0.1538332f,
         0.1345333f, 0.1164519f, 0.0994109f, 0.0832774f, 0.0679678f, 0.0534443f, 0.0397079f, 0.0267766f},
        {0.0000000f, 0.0000007f, 0.0000200f, 0.0001552f, 0.0007227f, 0.0025240f, 0.0072209f, 0.0176123f,
         0.0373458f, 0.0695591f, 0.1145953f, 0.1681941f, 0.2221090f, 0.2674175f, 0.2981890f, 0.3129520f,
         0.3137166f, 0.3040608f, 0.2876050f, 0.2672608f, 0.2450637f, 0.2222979f, 0.1997097f, 0.1781998f,
         0.1580453f, 0.1390079f, 0.1208812f, 0.1035068f, 0.0867792f, 0.0706416f, 0.0550806f, 0.0401028f},
        {0.0000000f, 0.0000009f, 0.0000238f, 0.0001836f, 0.0008497f, 0.0029448f, 0.0083509f, 0.0201790f,
         0.0423815f, 0.0781955f, 0.1276617f, 0.1858261f, 0.2436649f, 0.2917827f, 0.3242179f, 0.3397543f,
         0.3407175f, 0.3309305f, 0.3141622f, 0.2933980f, 0.2707016f, 0.2473602f, 0.2241127f, 0.2019011f,
         0.1810149f, 0.1611859f, 0.1421824f, 0.1238248f, 0.1059894f, 0.0886055f, 0.0716497f, 0.0551241f},
        {0.0000000f, 0.0000010f, 0.0000283f, 0.0002172f, 0.0009988f, 0.0034338f, 0.0096504f, 0.0230971f,
         0.0480368f, 0.0877649f, 0.1419262f, 0.2047626f, 0.2664133f, 0.3170356f, 0.3507219f, 0.3666029f,
         0.3673825f, 0.3571586f, 0.3398550f, 0.3185253f, 0.2952512f, 0.2713140f, 0.2474376f, 0.2245919f,
         0.2030712f, 0.1825806f, 0.1628670f, 0.1437344f, 0.1250470f, 0.1067254f, 0.0887430f, 0.0711067f},
        {0.0000000f, 0.0000012f, 0.0000334f, 0.0002553f, 0.0011657f, 0.0039753f, 0.0110739f, 0.0262578f,
         0.0540889f, 0.0978741f, 0.1567853f, 0.2241938f, 0.2893929f, 0.3421498f, 0.3766935f, 0.3925661f,
         0.3928815f, 0.3820179f, 0.3640471f, 0.3420795f, 0.3182051f, 0.2936912f, 0.2692416f, 0.2458426f,
         0.2237882f, 0.2027599f, 0.1824872f, 0.1627627f, 0.1434429f, 0.1244453f, 0.1057453f, 0.0873612f},
        {0.0000000f, 0.0000015f, 0.0000389f, 0.0002956f, 0.0013409f, 0.0045383f, 0.0125389f, 0.0294756f,
         0.0601804f, 0.1079254f, 0.1713666f, 0.2429998f, 0.3113237f, 0.3657978f, 0.4008542f, 0.4164732f,
         0.4161734f, 0.4045949f, 0.3859374f, 0.3633537f, 0.3389319f, 0.3139195f, 0.2889975f, 0.2651595f,
         0.2426964f, 0.2212692f, 0.2005944f, 0.1804562f, 0.1607075f, 0.1412657f, 0.1221111f, 0.1032779f},
        {0.0000000f, 0.0000017f, 0.0000443f, 0.0003347f, 0.0015093f, 0.0050745f, 0.0139204f, 0.0324794f,
         0.0658065f, 0.1171046f, 0.1845242f, 0.2597607f, 0.3306336f, 0.3863911f, 0.4217033f, 0.4369668f,
         0.4360593f, 0.4238401f, 0.4046073f, 0.3815390f, 0.3567127f, 0.3313535f, 0.3061188f, 0.2820043f,
         0.2592965f, 0.2376401f, 0.2167416f, 0.1963798f, 0.1764058f, 0.1567384f, 0.1373642f, 0.1183339f},
        {0.0000000f, 0.0000019f, 0.0000488f, 0.0003676f, 0.0016498f, 0.0055180f, 0.0150527f, 0.0349184f,
         0.0703302f, 0.1244096f, 0.1948837f, 0.2728162f, 0.3455271f, 0.4021511f, 0.4375845f, 0.4525624f,
         0.4512345f, 0.4386140f, 0.4190600f, 0.3957579f, 0.3707695f, 0.3452974f, 0.3199780f, 0.2958073f,
         0.2730681f, 0.2513937f, 0.2304832f, 0.2101118f, 0.1901296f, 0.1704570f, 0.1510864f, 0.1320847f},
        {0.0000000f, 0.0000020f, 0.0000517f, 0.0003884f, 0.0017374f, 0.0057920f, 0.0157452f, 0.0363943f,
         0.0730381f, 0.1287342f, 0.2009496f, 0.2803856f, 0.3541024f, 0.4112112f, 0.4467696f, 0.4617141f,
         0.4603386f, 0.4477253f, 0.4282497f, 0.4050873f, 0.3802818f, 0.3550171f, 0.3299140f, 0.3059701f,
         0.2834687f, 0.2620361f, 0.2413668f, 0.2212332f, 0.2014844f, 0.1820415f, 0.1629016f, 0.1441454f},
        {0.0000000f, 0.0000020f, 0.0000522f, 0.0003911f, 0.0017481f, 0.0058223f, 0.0158141f, 0.0365241f,
         0.0732451f, 0.1290168f, 0.2012861f, 0.2807549f, 0.3545206f, 0.4117542f, 0.4475605f, 0.4628873f,
         0.4620068f, 0.4499656f, 0.4311044f, 0.4085720f, 0.3843937f, 0.3597416f, 0.3352290f, 0.3118596f,
         0.2899235f, 0.2690452f, 0.2489171f, 0.2293095f, 0.2100695f, 0.1911175f, 0.1724529f, 0.1541677f},
};

// GpuInstance::flags bitmask
enum GpuInstanceFlag : lu_uint {
    LU_INSTANCE_MEDIUM_BOUNDARY = 1u << 0,
    LU_INSTANCE_THIN_GLASS = 1u << 1,
    LU_INSTANCE_REFRACTIVE_CASTER = 1u << 2,
    LU_INSTANCE_FACET_CASTER = 1u << 3,
    LU_INSTANCE_M06 = 1u << 4,
};

// Texture types
enum GpuTextureType : lu_uint {
    TEX_CONSTANT = 0,
    TEX_CHECKERBOARD = 1,
    TEX_IMAGE = 2,
    TEX_NORMAL = 3,
    TEX_NOISE3D = 4,
};

enum GpuBorderMode : lu_uint {
    BORDER_REPEAT = 0,
    BORDER_CLAMP = 1,
    BORDER_ZERO = 2,
};

// Shape types
enum GpuShapeType : lu_uint {
    SHAPE_TRIANGLE_MESH = 0,
    SHAPE_SPHERE = 1,
    SHAPE_RECTANGLE = 2,
    SHAPE_SDF = 3,
    SHAPE_HAIR_CURVES = 4,
};

// Light types
enum GpuLightType : lu_uint {
    LIGHT_POINT = 0,
    LIGHT_DIRECTIONAL = 1,
    LIGHT_AREA_RECT = 2,
    LIGHT_AREA_SPHERE = 3,
    LIGHT_AREA_MESH = 4,
    LIGHT_ENVIRONMENT = 5,
    LIGHT_PHYSICAL_SKY = 6,
};

// Medium types
enum GpuMediumType : lu_uint {
    MEDIUM_NONE = 0,
    MEDIUM_HOMOGENEOUS = 1,
    MEDIUM_HETEROGENEOUS_GRID = 2,
    MEDIUM_HETEROGENEOUS_CLOUD = 3,
    MEDIUM_HETEROGENEOUS_FIRE = 4,
    MEDIUM_PROCEDURAL_CLOUDSCAPE = 5,
};

// Camera types
enum GpuCameraType : lu_uint {
    CAM_PERSPECTIVE = 0,
    CAM_THINLENS = 1,
    CAM_REALISTIC_LENS = 2,
};

// SDF operation types (post-order CSG tree)
enum GpuSdfOp : lu_uint {
    SDF_SPHERE = 0,
    SDF_BOX = 1,
    SDF_TORUS = 2,
    SDF_MANDELBULB = 3,
    SDF_PLANE = 4,
    SDF_UNION = 5,
    SDF_SMOOTH_UNION = 6,
    SDF_SUBTRACT = 7,
    SDF_INTERSECT = 8,
};

struct LU_ALIGN16 GpuMat4 {
    lu_float4 rows[4];
};

struct LU_ALIGN16 GpuVertex {
    lu_float4 pos_u;    // xyz = position, w = uv.x
    lu_float4 normal_v; // xyz = normal,   w = uv.y
};

struct LU_ALIGN16 GpuTriangle {
    lu_uint i0;
    lu_uint i1;
    lu_uint i2;
    lu_uint mesh_idx;
};

// Preorder per-instance forest. Local-space bounds survive animated TRS.
struct LU_ALIGN16 GpuM06Node {
    lu_float4 ball; // xyz = AABB center, w = radius
    lu_float4 cone; // xyz = normal axis, w = sin(half angle), 1 for unrestricted
    lu_uint instance_idx;
    lu_uint prim_idx;  // LU_INVALID_INDEX for an internal node
    lu_uint end;       // first node after the subtree
    lu_uint ownership; // bits 0..2: opposite edges; 3..5: vertices
};

struct LU_ALIGN16 GpuAnimatedTransform {
    lu_float4 t0; // xyz = start translation
    lu_float4 t1; // xyz = end translation
    lu_float4 r0; // xyzw = start quat
    lu_float4 r1; // xyzw = end quat
    lu_float4 s0; // xyz = start scale
    lu_float4 s1; // xyz = end scale
};

struct LU_ALIGN16 GpuInstance {
    GpuMat4 to_world;
    GpuMat4 to_local;
    lu_uint shape_type;          // GpuShapeType
    lu_uint shape_idx;           // index into meshes / sdfs / hair sets (0 for unit sphere/rect)
    lu_uint material_idx;        // index into materials
    lu_uint light_idx;           // LU_INVALID_INDEX if non-emissive
    lu_uint normal_tex_idx;      // LU_INVALID_INDEX if none
    lu_uint alpha_tex_idx;       // LU_INVALID_INDEX if none
    lu_uint animated_idx;        // LU_INVALID_INDEX if static
    lu_uint interior_medium_idx; // LU_INVALID_INDEX if none
    lu_uint exterior_medium_idx; // LU_INVALID_INDEX if global/vacuum
    float normal_strength;
    lu_uint flags; // LU_INSTANCE_* bitmask (medium boundary, thin glass, refractive caster)
    lu_uint _pad0;
    lu_float4 bound; // xyz = world bounding sphere center, w = radius (for SMS seeding)
};

struct LU_ALIGN16 GpuMaterial {
    lu_uint type;              // GpuMaterialType
    lu_uint albedo_tex_idx;    // LU_INVALID_INDEX -> use albedo_const
    lu_uint roughness_tex_idx; // LU_INVALID_INDEX -> use roughness
    lu_uint metallic_tex_idx;  // LU_INVALID_INDEX -> use metallic
    lu_uint emission_tex_idx;  // LU_INVALID_INDEX -> use emission_const
    lu_uint alpha_tex_idx;     // LU_INVALID_INDEX -> opaque
    float roughness;
    float metallic;
    lu_float4 albedo_const;   // rgb = base color, a = specular
    lu_float4 emission_const; // rgb = emission radiance, a = unused
    // For wave_optics: eta = (ior, film_ior, film_thickness_nm, particle_radius_um).
    lu_float4 eta;            // rgb = conductor eta (or dielectric ior in .x), w = film_ior
    lu_float4 k_extra;        // rgb = conductor k, w = film_thickness_nm
    lu_float4 hair_params;    // x = beta_m, y = beta_n, z = alpha_tilt_rad, w = anisotropy
    lu_float4 sss_dispersion; // xyz = SSS mean free path (mfp), w = Abbe V_d (0 = non-dispersive)
};

LU_HD inline bool lu_wave_coated(lu_float4 eta) { return eta.y > 0 && eta.z > 0; }

// A fork stratifies the old local proposal; it never replaces the BSDF or its reverse MIS density.
enum class ForkPolicy : lu_uint { Disabled, FirstEligible, ReserveFilm };
enum class ForkEvent : lu_uint { Ordinary, Reflect, Transmit, Ballistic, Haze };

LU_HD inline bool lu_split_glass(ForkPolicy policy, lu_uint depth, lu_uint type, float abbe) {
    return policy == ForkPolicy::FirstEligible && depth == 0 && type == MAT_DIELECTRIC && abbe <= 1;
}

LU_HD inline bool lu_split_film(lu_uint type, float haze) { return type == MAT_WAVE_OPTICS && haze > 0 && haze < 1; }

LU_HD inline ForkEvent lu_fork_event(float reflectance, bool film, lu_uint branch) {
    if (film) return branch ? ForkEvent::Haze : ForkEvent::Ballistic;
    if (reflectance >= 0.04f && 1 - reflectance >= 0.04f) return branch ? ForkEvent::Transmit : ForkEvent::Reflect;
    return ForkEvent::Ordinary;
}

LU_HD inline lu_uint lu_child_slot(lu_uint root, lu_uint stride, lu_uint branch) {
    return root + (branch + 1) * stride;
}

LU_HD inline lu_uint lu_slot_count(lu_uint roots, lu_uint stride) { return stride ? 3 * roots : roots; }

struct LU_ALIGN16 WfFork {
    float weight[2];
    lu_uint guide; // Absolute slot of the virtual unsplit guide; zero for an unsplit root.
    lu_uint _pad;
};
static_assert(sizeof(WfFork) == 16 && alignof(WfFork) == 16, "WfFork layout mismatch");

struct LU_ALIGN16 GpuTexture {
    lu_uint type;        // GpuTextureType
    lu_uint border_mode; // GpuBorderMode
    lu_uint width;
    lu_uint height;
    lu_uint pixel_offset; // offset into global texture_pixels (lu_float4)
    lu_uint is_linear;
    float scale_u;
    float scale_v;
    lu_float4 color0;
    lu_float4 color1;
};

struct LU_ALIGN16 GpuLight {
    lu_uint type;         // GpuLightType
    lu_uint instance_idx; // for area lights
    lu_uint tex_idx;      // for envmap / textured emitter
    lu_uint tri_offset;   // for LIGHT_AREA_MESH
    lu_uint tri_count;    // for LIGHT_AREA_MESH
    lu_uint cdf_offset;   // for LIGHT_AREA_MESH
    float area;
    float selection_prob;
    lu_float4 position_radius; // xyz = pos (point/sphere/rect origin), w = radius
    lu_float4 dir_power;       // xyz = dir (directional) or rect edge_x, w = power
    lu_float4 edge_y_pad;      // xyz = rect edge_y, w = unused
    lu_float4 radiance;        // rgb = radiance / power / intensity, w = scale
};

struct LU_ALIGN16 GpuMedium {
    lu_uint type;     // GpuMediumType
    lu_uint grid_idx; // index into volume grids
    lu_uint octaves;
    float g;              // Henyey-Greenstein asymmetry [-0.99, 0.99]
    lu_float4 sigma_a;    // rgb = absorption, w = density_scale
    lu_float4 sigma_s;    // rgb = scattering, w = majorant
    lu_float4 emission;   // rgb = base emission, w = temperature_scale
    lu_float4 bounds_min; // xyz = world/local min, w = noise_scale
    lu_float4 bounds_max; // xyz = world/local max, w = noise_threshold
    lu_float4
        cloud_params; // x = droplet_diameter_um (0->HG, >0->SIGGRAPH23 HG+Draine), y = coverage, z = cloud_genus, w = wind_shear
    lu_uint macro_nx;     // 3D DDA local majorant macro-grid X (0 = disabled)
    lu_uint macro_ny;     // 3D DDA local majorant macro-grid Y
    lu_uint macro_nz;     // 3D DDA local majorant macro-grid Z
    lu_uint macro_offset; // shared offset into macro majorant and minorant buffers
};

struct LU_ALIGN16 GpuVolumeGridDesc {
    lu_uint nx;
    lu_uint ny;
    lu_uint nz;
    lu_uint density_offset;     // offset into volume_voxels float buffer
    lu_uint temperature_offset; // LU_INVALID_INDEX if no temperature grid
    float max_density;
    lu_uint _pad0;
    lu_uint _pad1;
};

struct LU_ALIGN16 GpuSdfNode {
    lu_uint op;         // GpuSdfOp
    lu_int left_idx;    // relative or local node index, -1 if leaf
    lu_int right_idx;   // relative or local node index, -1 if leaf
    float smooth_k;     // smooth union radius or mandelbulb power
    lu_float4 center_r; // xyz = local center/offset, w = radius/scale
    lu_float4 params;   // xyz = box half-extents / torus (R,r,0) / plane normal, w = plane_d or iterations
};

struct LU_ALIGN16 GpuSdfObject {
    lu_uint node_offset;
    lu_uint node_count;
    lu_uint root_node;
    lu_uint max_steps;
    lu_float4 bounds_min;
    lu_float4 bounds_max;
};

struct LU_ALIGN16 GpuHairCurve {
    lu_float4 p0_r0; // xyz = cp0, w = radius0
    lu_float4 p1_v0; // xyz = cp1, w = v_min
    lu_float4 p2_v1; // xyz = cp2, w = v_max
    lu_float4 p3_r1; // xyz = cp3, w = radius1
};

struct LU_ALIGN16 GpuLensElement {
    float curvature_radius; // 0 = flat aperture stop
    float thickness;        // distance to next element along -z
    float ior;              // index of refraction after this surface (1.0 for air)
    float aperture_radius;  // physical half-diameter
    float abbe_vd;          // Abbe dispersion V_d (0 = non-dispersive)
    float conic_k;          // conic constant k (0 = sphere/even-asphere)
    float ar_reflectance;   // AR coating reflectance for physical ghosting (e.g. 0.004)
    lu_uint flags;          // bit 0: is_stop, bit 1: is_aspheric, bit 2: is_cover_glass
    lu_float4 asph_4_10;    // even polynomial aspheric coefficients A4, A6, A8, A10
    lu_float4 asph_12_16;   // even polynomial aspheric coefficients A12, A14, A16, unused
};

struct LU_ALIGN16 GpuCamera {
    GpuMat4 camera_to_world;
    GpuMat4 world_to_camera;
    lu_uint type; // GpuCameraType
    lu_uint width;
    lu_uint height;
    lu_uint bokeh_tex_idx; // LU_INVALID_INDEX if circular disk
    lu_uint bokeh_width;
    lu_uint bokeh_height;
    lu_uint lens_element_offset;
    lu_uint lens_element_count;
    float fov_y_rad;
    float aperture_radius;
    float focus_distance;
    float sensor_width;
    float shutter_open;
    float shutter_close;
    float bokeh_integral;
    float f_number;          // 0 = full open stop, >0 = stop down diaphragm proportionally
    lu_uint aperture_blades; // 0 = circular, 5..12 = polygonal/rounded diaphragm blades
    lu_uint spectral_lens;   // 1 = enable Cauchy wavelength dispersion through lens stack
    float ghost_intensity;   // 0 = disabled, >0 = physical AR-coated inter-element ghosting scale
    lu_uint _pad1;
};

#ifdef __METAL_VERSION__
constant constexpr lu_uint kMmltDims = 144;
#else
inline constexpr lu_uint kMmltDims = 144;
#endif

// Fixed physical streams: camera 0..70, alpha 71, light 72..136, strategy 140..143.
// A camera walk has d+1 flights but only d continuations. Keep the two BSDF
// streams in their original draw order; flights use separate, non-shifting slots.
LU_HD inline lu_uint lu_mmlt_active_size(lu_uint d, bool media) { return 17u + 6u * d + (media ? 2u * d + 1u : 0u); }

LU_HD inline lu_uint lu_mmlt_index(lu_uint i, lu_uint d) {
    if (i < 7u) return i;
    i -= 7u;
    if (i < 3u * d) return 8u + i + i / 3u;
    i -= 3u * d;
    if (i < 6u) return 71u + i;
    i -= 6u;
    if (i < 3u * d) return 78u + i + i / 3u;
    i -= 3u * d;
    if (i < 4u) return 140u + i;
    i -= 4u;
    return i <= d ? 7u + 4u * i : 77u + 4u * (i - d - 1u);
}

// One emitted prefix per lane, depth-major. The final flight pair starts at byte 120.
struct LU_ALIGN16 GpuBdptLightVertex {
    lu_float3 pos, ng, sn, st, wo, beta;
    lu_float2 uv;
    float pdf_fwd, pdf_rev, hair_v, gloss;
    lu_uint inst_id, light_id, prim, flags, medium;
    lu_float2 flight; // Incoming edge densities: sampled direction, then reverse.
};
static_assert(sizeof(GpuBdptLightVertex) == 128 && alignof(GpuBdptLightVertex) == 16,
              "GpuBdptLightVertex layout mismatch");

// A light walk must not inherit the variable number of random draws consumed by its paired eye.
LU_HD inline lu_uint lu_bdpt_light_seed(lu_uint seed) { return seed ^ 0xb5297a4du; }

struct LU_ALIGN16 GpuMmltParams {
    lu_uint depth;
    lu_uint strategies;
    lu_uint steps;
    lu_uint extra_chains; // first N chains take one extra step in the last batch
    float large_step_prob;
    float scale;         // depth fold only
    lu_uint path_filter; // PathFilter
    lu_uint pool_seed;   // disjoint planning or production stream
};

struct LU_ALIGN16 GpuMmltChain {
    float u[kMmltDims];
    lu_float4 rgb_i;
    lu_uint pixel;
    lu_uint state_lo;
    lu_uint state_hi;
};

enum : lu_uint { LU_FACET_GRID_RES = 48u };

struct LU_ALIGN16 GpuFacetPlane {
    lu_float4 normal_d; // xyz = world outward unit normal, w = dot(n, p)
};

struct LU_ALIGN16 GpuFacetBeam {
    lu_float4 center_r; // xyz = exit polygon center, w = conservative exit radius across wavelengths
    lu_float4 d0_sin;   // xyz = unit mid-wavelength exit dir toward gem, w = conservative dispersion sin(angle)
    lu_uint inst_idx;
    lu_uint light_idx;
    lu_uint k_rt; // bits [0..3]: k in 2..4, bits [4..7]: R/T bitmask (1=R, 0=T)
    lu_uint material_idx;
    lu_uint plane_idx[4];
    lu_float4 dir_lambda0; // xyz = exit dir d0 at 380nm, w = unused
    lu_float4 dir_lambda1; // xyz = exit dir d0 at 720nm (or == dir_lambda0 if non-dispersive), w = max_sin_dev
};

enum : lu_uint { LU_UNIFORM = 0, LU_ADAPTIVE_BASE = 1, LU_ADAPTIVE_REFINEMENT = 2 };

// 16 physical lights; a sky occupies three distinct lottery categories, even when
// its disk coincides with a directional atom. Replay slots exclude atoms entirely.
enum : lu_uint { LU_VIS_CACHE_MAX_LIGHTS = 16u, LU_VIS_CATEGORIES = LU_VIS_CACHE_MAX_LIGHTS + 2u };

struct LU_ALIGN16 GpuVisCell {
    lu_uint visits[LU_VIS_CATEGORIES];
    lu_uint energy[LU_VIS_CATEGORIES]; // Pilot fixed-point sums; replaced in place by frozen tickets.
    lu_uint overflow, alpha;
};
static_assert(sizeof(GpuVisCell) == 160 && alignof(GpuVisCell) == 16, "GpuVisCell layout mismatch");

struct LU_ALIGN16 GpuAdaptiveState {
    float mean;
    float m2;
    lu_uint samples;
    lu_uint tag; // Frozen first pilot primary surface; zero for no surface.
};
static_assert(sizeof(GpuAdaptiveState) == 16 && alignof(GpuAdaptiveState) == 16, "GpuAdaptiveState layout mismatch");

// Group nearby surfaces even without denoising AOVs. Four depth bins per octave,
// and a ternary code per geometric normal component. A tag affects work only.
LU_HD inline lu_uint lu_normal_bin(float x) { return x < -0.5f ? 0u : (x > 0.5f ? 2u : 1u); }

LU_HD inline lu_uint lu_adaptive_tag(lu_uint material, float nx, float ny, float nz, float distance) {
#ifdef __METAL_VERSION__
    const lu_uint depth = as_type<lu_uint>(distance) >> 21;
#elif defined(__CUDA_ARCH__)
    const lu_uint depth = __float_as_uint(distance) >> 21;
#else
    const lu_uint depth = std::bit_cast<lu_uint>(distance) >> 21;
#endif
    const lu_uint normal = lu_normal_bin(nx) + 3u * lu_normal_bin(ny) + 9u * lu_normal_bin(nz);
    return 0x80000000u | ((material * 0x9e3779b9u) ^ (depth * 32u + normal));
}

LU_HD inline GpuAdaptiveState lu_update_luminance(GpuAdaptiveState state, float value) {
    const float delta = value - state.mean;
    state.mean += delta / float(++state.samples);
    state.m2 += delta * (value - state.mean);
    return state;
}

struct LU_ALIGN16 GpuRenderParams {
    lu_uint width;
    lu_uint height;
    lu_uint spp;
    lu_uint max_depth;
    lu_uint rr_start_depth;
    lu_uint seed;
    lu_uint sampler_kind;
    GpuIntegratorKind integrator_kind;
    lu_uint num_instances;
    lu_uint num_lights;
    lu_uint env_light_idx;
    lu_uint env_width;
    lu_uint env_height;
    float env_integral;
    lu_uint global_medium_idx;
    lu_uint sample_offset; // for progressive / chunked GPU dispatch
    lu_uint sample_batch;  // number of samples in this dispatch
    lu_uint output_aovs;
    float firefly_clamp;
    lu_uint spectral_enabled; // 1 = hero-wavelength spectral sampling enabled
    lu_uint path_filter;      // PathFilter for standalone filtered BDPT passes
    lu_uint adaptive_epoch;
    ForkPolicy fork_policy;
    lu_uint fork_stride;           // Root count per wave; children occupy the next two blocks.
    lu_float4 world_center_radius; // xyz = world bounds centroid, w = bounding sphere radius
    lu_float4 facet_beam_min;      // xyz = union AABB min of all flat-faceted TIR beams
    lu_float4 facet_beam_max;      // xyz = union AABB max of all flat-faceted TIR beams
    lu_uint num_facet_beams;
    lu_uint local_light_cats;       // 0 = disabled, else 2..18 total categories (N<=16 lights, sky split x3)
    lu_uint local_light_cont_slots; // 0..16 continuous ticket slots
    lu_uint num_m06_nodes;
    lu_uint local_light_slot_map[4]; // 16 packed uint8: continuous slot 0..15 per light, 0xFF if delta
    lu_float4 sky_sun_direct;        // xyz = omega * sunlight * exp(-tau * air_mass(sun.y)), w = env_mean_lum
    lu_float4 sky_hemi_means;        // x = sky_mean_upper, y = sky_mean_lower, z = 0, w = 0
    float nested_b_tilde;            // Frozen soft split; never the production bootstrap scale.
    lu_uint sobol_blue_noise;
    lu_uint sobol_use_pages;
    lu_uint _pad_render;
};

#ifndef __METAL_VERSION__
} // namespace lucent
#endif
