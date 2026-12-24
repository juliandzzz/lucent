#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <lucent/metal/metal_backend.hpp>
#include <lucent/scene/mmlt.hpp>
#include <lucent/scene/vis_cache.h>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace lucent {

bool is_metal_available() noexcept {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice() != nil;
    }
}
MetalDeviceInfo get_metal_device_info() {
    MetalDeviceInfo info{};
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return info;
        info.available = true;
        info.supports_raytracing = [dev supportsRaytracing];
        info.has_unified_memory = [dev hasUnifiedMemory];
        info.device_name = [[dev name] UTF8String];
        info.recommended_working_set_mb = [dev recommendedMaxWorkingSetSize] / (1024ull * 1024ull);
    }
    return info;
}

namespace {

using Buffer = id<MTLBuffer>;
using Structure = id<MTLAccelerationStructure>;
using Device = id<MTLDevice>;
using Queue = id<MTLCommandQueue>;

std::unexpected<std::string> failure(std::string context, NSError* error = nil) {
    if (error) context += std::string(": ") + error.localizedDescription.UTF8String;
    return std::unexpected("Metal: " + context);
}

Result<void> submit(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) return failure("command failed", command.error);
    return {};
}

using State = id<MTLComputePipelineState>;

constexpr uint32_t cloud_slots = 8;

// Indices match the function constants in common.metalh.
enum Feature {
    Media,
    ProceduralCloud,
    SSS,
    RealisticLens,
    Hair,
    Spectral,
    CustomShapes,
    Sdf,
    AnalyticCloud,
    VolumeOnly,
    RoughDiffuse,
    Micrograin,
    WaveOptics,
    AlphaMask,
    TangentWork,
    Iridescent,
    Dielectric,
    ExitPupil,
    HasSimple,
    HasComplex,
    ProceduralHair,
    LargeSdf,
    TransmissiveShadow,
    NativeCurves,
    FacetBeams,
    LocalLights,
    Fabric,
    HeterogeneousMedia,
    // The remaining specialization bits are host-only or set by name.
    ShaderFeatureCount,
    MovingMesh = ShaderFeatureCount,
    Sphere,
    MovingRect,
    Sheets,
    BakedCloudOnly,
    ThinGlass,
    FeatureCount
};
using Features = std::bitset<FeatureCount>;

bool is_complex_material(uint32_t type) {
    return type == MAT_DIELECTRIC || type == MAT_ROUGH_DIELECTRIC || type == MAT_IRIDESCENT || type == MAT_SUBSURFACE ||
           type == MAT_FABRIC || type == MAT_MICROGRAIN || type == MAT_WAVE_OPTICS || type == MAT_HAIR ||
           type == MAT_PHASE_HG;
}

// Older Apple GPUs implement round cubic intersections much more slowly than bounded strands.
bool use_native_curves(Device device) {
    if (@available(macOS 14.0, *)) {
        if (const char* override = std::getenv("LUCENT_METAL_HW_CURVES")) {
            if (std::strcmp(override, "1") == 0) return true;
            if (std::strcmp(override, "0") == 0) return false;
        }
        return [device supportsFamily:MTLGPUFamilyApple9];
    }
    return false;
}

Features scene_features(const CompiledScene& s, bool native_curves) {
    Features flags;
    flags[Media] = scene_has_media(s);
    const auto materials = scene_material_features(s);
    flags[SSS] = materials.sss;
    flags[Hair] = materials.hair;
    flags[Fabric] = materials.fabric;
    flags[Micrograin] = materials.micrograin;
    flags[WaveOptics] = materials.wave_optics;
    flags[RealisticLens] = s.camera.type == CAM_REALISTIC_LENS;
    flags[ExitPupil] = flags[RealisticLens];
    for (const auto& m : s.materials) {
        if (m.hair_params.w != 0 || m.type == MAT_HAIR) flags.set(TangentWork);
        if ((m.type == MAT_DIFFUSE || m.type == MAT_PRINCIPLED) &&
            (m.roughness_tex_idx != LU_INVALID_INDEX || m.roughness > 1e-4f))
            flags.set(RoughDiffuse);
        if (m.type == MAT_IRIDESCENT) flags.set(Iridescent);
        if (m.type == MAT_DIELECTRIC || m.type == MAT_ROUGH_DIELECTRIC || m.type == MAT_SUBSURFACE)
            flags.set(Dielectric);
    }
    flags[Spectral] = s.has_spectral_features || flags[WaveOptics];
    for (const auto& inst : s.instances) {
        if (inst.normal_tex_idx != LU_INVALID_INDEX) flags.set(TangentWork);
        if (inst.alpha_tex_idx != LU_INVALID_INDEX) flags.set(AlphaMask);
        if (inst.flags & LU_INSTANCE_THIN_GLASS) flags.set(ThinGlass);
        const bool moving = inst.animated_idx != LU_INVALID_INDEX;
        if (moving && inst.shape_type == SHAPE_TRIANGLE_MESH) flags.set(MovingMesh);
        if (inst.shape_type == SHAPE_SPHERE) flags.set(Sphere);
        if (moving && inst.shape_type == SHAPE_RECTANGLE) flags.set(MovingRect);
        if (inst.shape_type == SHAPE_HAIR_CURVES) {
            if (native_curves && !moving)
                flags.set(NativeCurves);
            else
                flags.set(ProceduralHair);
        }
        if (inst.shape_type == SHAPE_SDF) {
            flags.set(Sdf);
            if (inst.shape_idx < s.sdf_objects.size() && s.sdf_objects[inst.shape_idx].root_node >= 16)
                flags.set(LargeSdf);
        }
        if (inst.flags & 1) continue;
        if (inst.material_idx == LU_INVALID_INDEX) {
            flags.set(HasSimple);
            continue;
        }
        if (s.materials[inst.material_idx].alpha_tex_idx != LU_INVALID_INDEX) flags.set(AlphaMask);
        const auto type = s.materials[inst.material_idx].type;
        if (is_complex_material(type))
            flags.set(HasComplex);
        else
            flags.set(HasSimple);
    }
    flags[CustomShapes] =
        flags[MovingMesh] || flags[Sphere] || flags[MovingRect] || flags[Sdf] || flags[ProceduralHair];
    flags[HeterogeneousMedia] = std::ranges::any_of(
        s.media, [](const auto& m) { return m.type != MEDIUM_NONE && m.type != MEDIUM_HOMOGENEOUS; });
    const auto clouds = std::ranges::count(s.media, MEDIUM_PROCEDURAL_CLOUDSCAPE, &GpuMedium::type);
    flags[ProceduralCloud] = clouds != 0;
    flags[AnalyticCloud] = clouds > cloud_slots;
    // Unmasked medium boundaries need only an oriented geometric normal.
    flags[VolumeOnly] = flags[Media] && std::ranges::all_of(s.instances, [&](const auto& inst) {
                            return (inst.flags & 1) && inst.alpha_tex_idx == LU_INVALID_INDEX &&
                                   (inst.material_idx == LU_INVALID_INDEX ||
                                    s.materials[inst.material_idx].alpha_tex_idx == LU_INVALID_INDEX);
                        });
    // bake_clouds assigns a texture and macro grid to every medium in this specialization.
    flags[BakedCloudOnly] =
        flags[VolumeOnly] && flags[ProceduralCloud] && !flags[AnalyticCloud] && size_t(clouds) == s.media.size();
    return flags;
}

struct CloudKernels {
    State bake, tighten;
};
bool split_intersect(Features flags) {
    return flags[Media] && !flags[VolumeOnly] &&
           (flags[HeterogeneousMedia] || flags[Sdf] || flags[ProceduralHair] || flags[NativeCurves]);
}
bool split_shadow(Features flags) {
    return split_intersect(flags) || (!flags[VolumeOnly] && flags[TransmissiveShadow] && flags[ThinGlass]);
}

enum Kernel {
    Trace,
    Raygen,
    Prepare,
    Intersect,
    IntersectMedia,
    Miss,
    ShadeSimple,
    ShadeComplex,
    VolShade,
    SssStep,
    Shadow,
    ShadowMedia,
    ManifoldRoute,
    ManifoldClassify,
    ManifoldSms,
    ManifoldSmsBernoulli,
    ManifoldRoots,
    ManifoldM06,
    ManifoldM06Serial,
    ManifoldReduce,
    FacetBeamsK,
    ManifoldReplay,
    Accumulate,
    BdptLight,
    BdptEye,
    MmltBootstrap,
    MmltInit,
    MmltMutate,
    MmltFold,
    KernelCount
};
struct KernelState {
    State state;
    std::array<id<MTLFunctionHandle>, SHAPE_HAIR_CURVES + 1> handles;
};
struct Pipeline {
    std::array<KernelState, KernelCount> kernels;
    id<MTLFunction> scene_kernel;
    CloudKernels clouds;
};

namespace fs = std::filesystem;

// Leave system headers and all conditionals to Metal, including the safe-only BDPT/MMLT block.
std::string_view quoted_include(std::string_view line) {
    auto trim = [](std::string_view s) { return s.substr(std::min(s.size(), s.find_first_not_of(" \t"))); };
    line = trim(line);
    if (!line.starts_with('#')) return {};
    line = trim(line.substr(1));
    if (!line.starts_with("include")) return {};
    line = trim(line.substr(7));
    if (!line.starts_with('"')) return {};
    const auto end = line.find('"', 1);
    return end == line.npos ? std::string_view{} : line.substr(1, end - 1);
}

struct ShaderSource {
    std::string code;
    fs::file_time_type latest = fs::file_time_type::min();
    std::map<fs::path, size_t> guards;

    Result<void> expand(const fs::path& path, unsigned depth = 0) {
        if (depth >= 32) return failure("shader include depth exceeded at " + path.string());
        std::error_code ec;
        auto modified = fs::last_write_time(path, ec);
        std::ifstream input(path);
        if (ec || !input) return failure("cannot read shader " + path.string());
        latest = std::max(latest, modified);
        auto line_directive = [&](size_t n) { code += fmt::format("#line {} {:?}\n", n, path.filename().string()); };
        line_directive(1);
        bool guarded = false;
        std::string line;
        size_t number = 0;
        while (std::getline(input, line)) {
            ++number;
            if (line == "#pragma once") {
                // Use real preprocessor guards: the first textual inclusion may be inside a disabled branch.
                const auto id = guards.try_emplace(path, guards.size()).first->second;
                code += fmt::format("#ifndef LU_SHADER_HEADER_{0}\n#define LU_SHADER_HEADER_{0}\n", id);
                guarded = true;
            } else if (auto name = quoted_include(line); !name.empty()) {
                auto child = path.parent_path() / name;
                if (!fs::is_regular_file(child, ec)) child = fs::path(LUCENT_INCLUDE_DIR) / name;
                if (auto ok = expand(child.lexically_normal(), depth + 1); !ok) return ok;
            } else {
                code += line;
                code += '\n';
                continue;
            }
            line_directive(number + 1);
        }
        if (!input.eof()) return failure("cannot read shader " + path.string());
        if (guarded) code += "#endif\n";
        return {};
    }
};

Result<id<MTLLibrary>> compile_library(Device device, const ShaderSource& shader, bool native_curves, bool safe) {
    const auto name = fmt::format("pathtracer_{}_curves{}.metallib", safe ? "safe" : "fast", int(native_curves));
    auto path = fs::path(LUCENT_METAL_LIB_DIR) / name;
    std::error_code ec;
    if (fs::last_write_time(path, ec) >= shader.latest && !ec) {
        NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
        if (auto library = [device newLibraryWithURL:url error:nil]) return library;
    }

    NSError* error = nil;
    NSString* source = [[NSString alloc] initWithBytes:shader.code.data()
                                                length:shader.code.size()
                                              encoding:NSUTF8StringEncoding];
    if (!source) return failure("shader source is not valid UTF-8");
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (@available(macOS 14.0, *))
        options.languageVersion = MTLLanguageVersion3_1;
    else
        options.languageVersion = MTLLanguageVersion3_0;
    // The intersector, function table and all linked callbacks must agree on their MSL tags.
    options.preprocessorMacros = @{@"LU_NATIVE_CURVES" : @(native_curves), @"LU_NESTED_EYE" : @(safe)};
    if (@available(macOS 15.0, *)) options.mathMode = safe ? MTLMathModeSafe : MTLMathModeFast;
#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
    else
        options.fastMathEnabled = !safe;
#endif
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    if (!library) return failure("shader compilation failed", error);
    return library;
}

struct ArchiveContext {
    NSString* dir = nil;
    std::string prefix;

    void init(Device device, const ShaderSource& shader, bool native_curves, bool safe) {
        NSProcessInfo* process = NSProcessInfo.processInfo;
        auto env = process.environment;
        NSString* cache_dir = env[@"LUCENT_METAL_CACHE_DIR"];
        if ([cache_dir isEqualToString:@"0"] || [cache_dir isEqualToString:@"none"]) return;
        if (!cache_dir.length) {
            NSString* home = env[@"HOME"];
            NSString* base = home.length ? [home stringByAppendingPathComponent:@".cache"] : NSTemporaryDirectory();
            cache_dir = [base stringByAppendingPathComponent:@"lucent/metal_pipelines"];
        }
        NSFileManager* files = NSFileManager.defaultManager;
        if (![files createDirectoryAtPath:cache_dir withIntermediateDirectories:YES attributes:nil error:nil]) return;

        NSString* identity = [NSString stringWithFormat:@"%@\n%llu\n%@\n%@\n%@\n", device.name, device.registryID,
                                                        process.operatingSystemVersionString, env[@"MTL_DEBUG_LAYER"],
                                                        env[@"MTL_SHADER_VALIDATION"]];
        CC_SHA256_CTX hash;
        CC_SHA256_Init(&hash);
        CC_SHA256_Update(&hash, identity.UTF8String,
                         (CC_LONG)[identity lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
        CC_SHA256_Update(&hash, shader.code.data(), (CC_LONG)shader.code.size());
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest, &hash);
        auto name = fmt::format("{}_c{}_", safe ? "safe" : "fast", int(native_curves));
        for (size_t i = 0; i < 12; ++i)
            fmt::format_to(std::back_inserter(name), "{:02x}", digest[i]);
        dir = cache_dir;
        prefix = std::move(name);
    }
};

struct PipelineArchive {
    id<MTLBinaryArchive> archive = nil;
    NSURL* url = nil;
    std::atomic<bool> dirty{false};

    void open(Device device, const ArchiveContext& ctx, std::string_view variant) {
        if (!ctx.dir || ctx.prefix.empty()) return;
        auto name = fmt::format("{}_{}.binarchive", ctx.prefix, variant);
        url = [NSURL fileURLWithPath:[ctx.dir stringByAppendingPathComponent:@(name.c_str())]];
        NSFileManager* files = NSFileManager.defaultManager;
        auto desc = [MTLBinaryArchiveDescriptor new];
        if ([files isReadableFileAtPath:url.path]) {
            desc.url = url;
            archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
        }
        if (!archive) {
            desc.url = nil;
            archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
        }
    }

    Result<State> link(MTLComputePipelineDescriptor* desc) {
        Device device = desc.computeFunction.device;
        if (archive) {
            auto lookup = [&] {
                desc.binaryArchives = @[ archive ];
                State cached = [device newComputePipelineStateWithDescriptor:desc
                                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                  reflection:nil
                                                                       error:nil];
                desc.binaryArchives = nil;
                return cached;
            };
            if (auto cached = lookup()) return cached;
            if ([archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
                dirty.store(true, std::memory_order_relaxed);
                // Reuse the freshly compiled pipeline instead of compiling it again on a cold start.
                if (auto cached = lookup()) return cached;
            }
            // Descriptors rejected by the archive (e.g. linked intersections) still link independently.
        }
        NSError* error = nil;
        auto state = [device newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&error];
        if (!state) return failure(std::string("cannot link ") + desc.computeFunction.name.UTF8String, error);
        return state;
    }

    void save() {
        if (!dirty.load(std::memory_order_relaxed)) return;
        NSURL* tmp = [url URLByAppendingPathExtension:NSUUID.UUID.UUIDString];
        if (![archive serializeToURL:tmp error:nil] ||
            std::rename(tmp.fileSystemRepresentation, url.fileSystemRepresentation))
            [NSFileManager.defaultManager removeItemAtURL:tmp error:nil];
        dirty.store(false, std::memory_order_relaxed);
    }
};

enum class PipelineMode : unsigned long { Mega = 0, Wavefront = 1, Bdpt = 2, Mmlt = 3, Hybrid = 4, Nested = 5 };

Result<Pipeline> make_pipeline(Device device, Features flags, PipelineMode mode) {
    struct Cache {
        id<MTLLibrary> library = nil;
        ArchiveContext archive_ctx;
        CloudKernels clouds{};
        std::map<unsigned long, Pipeline> variants;
    };
    static std::mutex mutex;
    static std::map<std::tuple<const void*, bool, bool>, Cache> devices;
    std::lock_guard lock(mutex);
    const bool safe = mode != PipelineMode::Mega && mode != PipelineMode::Wavefront;
    const bool native_curves = flags[NativeCurves];
    auto& cache = devices[{(__bridge const void*)device, safe, native_curves}];
    auto& library = cache.library;
    if (!library) {
        ShaderSource shader;
        auto resolved = shader.expand(fs::path(LUCENT_METAL_SHADER_DIR) / "pathtracer.metal");
        if (!resolved) return std::unexpected(resolved.error());
        auto result = compile_library(device, shader, native_curves, safe);
        if (!result) return std::unexpected(result.error());
        library = *result;
        cache.archive_ctx.init(device, shader, native_curves, safe);
    }
    const auto key = flags.to_ulong() | (static_cast<unsigned long>(mode) << FeatureCount);
    if (auto it = cache.variants.find(key); it != cache.variants.end()) return it->second;

    NSError* error = nil;
    if (flags[ProceduralCloud] && !cache.clouds.tighten) {
        PipelineArchive cloud_archive;
        cloud_archive.open(device, cache.archive_ctx, "clouds");
        auto cloud = [&](NSString* name) -> Result<State> {
            auto desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = [library newFunctionWithName:name];
            if (!desc.computeFunction) return failure(std::string("missing function ") + name.UTF8String);
            return cloud_archive.link(desc);
        };
        auto bake = cloud(@"bake_cloudscape");
        if (!bake) return std::unexpected(bake.error());
        auto tighten = cloud(@"tighten_cloud_macro_grid");
        if (!tighten) return std::unexpected(tighten.error());
        cloud_archive.save();
        cache.clouds = {*bake, *tighten};
    }
    auto make_constants = [](Features f) {
        auto vals = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < ShaderFeatureCount; ++i) {
            const bool enabled = f[i];
            [vals setConstantValue:&enabled type:MTLDataTypeBool atIndex:i];
        }
        const bool baked_only = f[BakedCloudOnly];
        [vals setConstantValue:&baked_only type:MTLDataTypeBool withName:@"kBakedCloudOnly"];
        return vals;
    };
    auto values = make_constants(flags);
    Features simple_flags = flags;
    simple_flags[SSS] = false;
    simple_flags[Hair] = false;
    simple_flags[Fabric] = false;
    simple_flags[Micrograin] = false;
    simple_flags[WaveOptics] = false;
    simple_flags[Iridescent] = false;
    simple_flags[Dielectric] = false;
    auto simple_values = make_constants(simple_flags);
    // GpuShapeType indexes the table. Opaque native geometry bypasses it.
    NSMutableArray<id<MTLFunction>>* functions = [NSMutableArray array];
    static constexpr std::array<Feature, 5> shapes = {MovingMesh, Sphere, MovingRect, Sdf, ProceduralHair};
    if (flags[CustomShapes]) {
        NSArray<NSString*>* names = @[ @"moving_triangle", @"sphere", @"rectangle", @"sdf", @"hair" ];
        for (NSUInteger i = 0; i < std::size(shapes); ++i) {
            if (!flags[shapes[i]]) continue;
            auto name = names[i];
            auto function = i == SHAPE_SDF ? [library newFunctionWithName:name constantValues:values error:&error]
                                           : [library newFunctionWithName:name];
            if (!function) return failure(std::string("missing function ") + name.UTF8String, error);
            [functions addObject:function];
        }
    }
    Pipeline pipeline{};
    pipeline.clouds = cache.clouds;
    PipelineArchive variant_archive;
    variant_archive.open(device, cache.archive_ctx, fmt::format("v{:x}", key));
    struct LinkJob {
        Kernel k;
        NSString* name;
        bool traverse;
        MTLFunctionConstantValues* cv;
    };
    std::vector<LinkJob> jobs;
    auto queue_link = [&](Kernel k, NSString* name, bool traverse, MTLFunctionConstantValues* cv = nil) {
        jobs.push_back({k, name, traverse, cv});
    };
    // The trace kernel is only used for surface diagnostics and standalone MMLT primary AOVs.
    auto queue_diagnostics = [&] {
        auto diagnostics = flags;
        diagnostics.reset(Media);
        queue_link(Trace, @"trace_paths", true, make_constants(diagnostics));
    };
    if (mode == PipelineMode::Wavefront || mode == PipelineMode::Nested) {
        queue_link(Raygen, @"wf_raygen", false);
        queue_link(Prepare, @"wf_prepare_indirect", false);
        auto traversal = [&](Kernel primary, Kernel deferred, NSString* name, bool split) {
            auto specialize = [&](Kernel k, bool fast_split) {
                auto f = flags;
                if (fast_split) f.reset(HeterogeneousMedia).reset(ProceduralCloud).reset(AnalyticCloud);
                auto cv = make_constants(f);
                [cv setConstantValue:&fast_split type:MTLDataTypeBool withName:@"kMediaFastSplit"];
                const bool is_deferred = k == deferred;
                [cv setConstantValue:&is_deferred type:MTLDataTypeBool withName:@"kMediaDeferred"];
                queue_link(k, name, true, cv);
            };
            specialize(primary, split);
            if (split) specialize(deferred, false);
        };
        traversal(Intersect, IntersectMedia, @"wf_intersect", split_intersect(flags));
        traversal(Shadow, ShadowMedia, @"wf_shadow", split_shadow(flags));
        if (!flags[VolumeOnly]) {
            queue_link(Miss, @"wf_miss", false);
            if (flags[HasSimple]) queue_link(ShadeSimple, @"wf_shade", false, simple_values);
            if (flags[HasComplex]) queue_link(ShadeComplex, @"wf_shade", false);
        }
        if (flags[Media]) queue_link(VolShade, @"wf_vol_shade", false);
        if (flags[SSS]) queue_link(SssStep, @"wf_sss_step", true);
        if (flags[TransmissiveShadow]) {
            if (flags[Sheets]) {
                queue_link(ManifoldRoute, @"wf_manifold_route", false);
                queue_link(ManifoldClassify, @"wf_manifold_classify", false);
                queue_link(ManifoldRoots, @"wf_manifold_roots", false);
                queue_link(ManifoldM06, @"wf_manifold_m06", true);
                queue_link(ManifoldM06Serial, @"wf_manifold_m06_serial", true);
            }
            queue_link(ManifoldSms, @"wf_manifold_sms", true);
            queue_link(ManifoldSmsBernoulli, @"wf_manifold_sms_bernoulli", true);
            queue_link(ManifoldReduce, @"wf_manifold_reduce", false);
            queue_link(ManifoldReplay, @"wf_manifold_replay", true);
        }
        if (flags[FacetBeams]) queue_link(FacetBeamsK, @"wf_facet_beams", true);
        queue_link(Accumulate, @"wf_accumulate", false);
    }
    if (mode == PipelineMode::Bdpt || mode == PipelineMode::Hybrid || mode == PipelineMode::Nested) {
        queue_link(BdptLight, @"bdpt_trace_light_pool", true);
        queue_link(BdptEye, @"bdpt_connect_eye_wave", true);
    }
    if (mode == PipelineMode::Mmlt || mode == PipelineMode::Hybrid || mode == PipelineMode::Nested) {
        if (mode == PipelineMode::Mmlt) queue_diagnostics();
        queue_link(MmltBootstrap, @"mmlt_bootstrap", true);
        queue_link(MmltInit, @"mmlt_init_chains", true);
        queue_link(MmltMutate, @"mmlt_mutate_chains", true);
        queue_link(MmltFold, @"mmlt_fold_depth", false);
    } else if (mode == PipelineMode::Mega) {
        queue_diagnostics();
    }
    std::vector<Result<void>> job_results(jobs.size());
    auto* jobs_ptr = jobs.data();
    auto* results_ptr = job_results.data();
    auto* pipeline_ptr = &pipeline;
    auto* archive_ptr = &variant_archive;
    dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
        @autoreleasepool {
            const auto& job = jobs_ptr[j];
            NSError* local_error = nil;
            auto desc = [MTLComputePipelineDescriptor new];
            // Only indirect wavefront kernels always dispatch whole 32- or 128-thread groups.
            if (job.k >= Intersect && job.k <= ManifoldReplay)
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            desc.computeFunction = job.k == MmltFold
                                       ? [library newFunctionWithName:job.name]
                                       : [library newFunctionWithName:job.name
                                                       constantValues:(job.cv ? job.cv : values)error:&local_error];
            if (!desc.computeFunction) {
                results_ptr[j] = failure(std::string("cannot specialize ") + job.name.UTF8String, local_error);
                return;
            }
            if (job.traverse && functions.count) {
                desc.linkedFunctions = [MTLLinkedFunctions new];
                desc.linkedFunctions.functions = functions;
            }
            auto state = archive_ptr->link(desc);
            if (!state) {
                results_ptr[j] = std::unexpected(state.error());
                return;
            }
            auto& kernel = pipeline_ptr->kernels[job.k];
            kernel.state = *state;
            if (job.traverse && functions.count) {
                NSUInteger index = 0;
                for (NSUInteger i = 0; i < std::size(shapes); ++i) {
                    if (!flags[shapes[i]]) continue;
                    kernel.handles[i] = [kernel.state functionHandleWithFunction:functions[index++]];
                    if (!kernel.handles[i]) {
                        results_ptr[j] = failure("missing linked intersection function");
                        return;
                    }
                }
            }
        }
    });
    for (size_t j = 0; j < jobs.size(); ++j) {
        if (!job_results[j]) return std::unexpected(job_results[j].error());
        const Kernel k = jobs[j].k;
        if (k == Trace || k == Raygen || k == BdptEye) {
            pipeline.scene_kernel = [library newFunctionWithName:jobs[j].name
                                                  constantValues:(jobs[j].cv ? jobs[j].cv : values)error:&error];
        }
    }
    variant_archive.save();
    cache.variants.emplace(key, pipeline);
    return pipeline;
}

template <class Range> Buffer upload(Device device, const Range& data) {
    if (data.empty()) return [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    const auto bytes = std::as_bytes(std::span(data));
    if (bytes.size() > device.maxBufferLength) return nil;
    return [device newBufferWithBytes:bytes.data() length:bytes.size() options:MTLResourceStorageModeShared];
}

struct Geometry {
    NSMutableArray<Structure>* bottom = [NSMutableArray array];
    Structure top = nil;
    std::vector<std::array<uint32_t, 2>> offsets; // primitive base and procedural hair split depth
};

Result<Structure> encode_build(Queue queue, id<MTLCommandBuffer> command, MTLAccelerationStructureDescriptor* desc) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) desc.usage = MTLAccelerationStructureUsagePreferFastIntersection;
#endif
    const auto sizes = [queue.device accelerationStructureSizesWithDescriptor:desc];
    auto result = [queue.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    auto scratch = [queue.device newBufferWithLength:std::max<NSUInteger>(16, sizes.buildScratchBufferSize)
                                             options:MTLResourceStorageModePrivate];
    if (!result || !scratch) return failure("cannot allocate acceleration structure or scratch buffer");
    auto encoder = [command accelerationStructureCommandEncoder];
    if (!encoder) return failure("cannot create acceleration structure encoder");
    [encoder buildAccelerationStructure:result descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
    [encoder endEncoding];
    return result;
}

Bounds3f swept_bounds(Bounds3f b, const GpuAnimatedTransform& motion) {
    if (motion.r0.x == motion.r1.x && motion.r0.y == motion.r1.y && motion.r0.z == motion.r1.z &&
        motion.r0.w == motion.r1.w) {
        // All coordinates are linear when the rotation is fixed. Keep these
        // bounds tight even for large animated meshes and long strands.
        const Quat q{motion.r0.x, motion.r0.y, motion.r0.z, motion.r0.w};
        auto endpoint = [&](lu_float4 t, lu_float4 scale) {
            return Transform::from_trs(from_gpu_vec3(t), q, from_gpu_vec3(scale)).apply_bounds(b);
        };
        auto result = endpoint(motion.t0, motion.s0);
        result.extend(endpoint(motion.t1, motion.s1));
        return result;
    }
    // A rotating corner may leave the union of the two endpoint boxes. Enclose
    // the whole slerp arc in a sphere swept along the translation segment.
    Vec3f extent;
    const auto a = from_gpu_vec3(motion.s0), z = from_gpu_vec3(motion.s1);
    for (size_t i = 0; i < 3; ++i) {
        extent[i] = std::max(std::abs(b.min[i]), std::abs(b.max[i])) * std::max(std::abs(a[i]), std::abs(z[i]));
    }
    const auto start = from_gpu_vec3(motion.t0), end = from_gpu_vec3(motion.t1);
    const Vec3f radius(length(extent));
    return {min_vec(start, end) - radius, max_vec(start, end) + radius};
}

// A uniform power-of-two split per set keeps primitive decoding a shift. Tighten long,
// thin strands without allocating dozens of overlapping boxes for short, thick ones.
uint32_t hair_split_depth(std::span<const GpuHairCurve> curves) {
    uint32_t depth = 0;
    for (const auto& c : curves) {
        const auto a = from_gpu_vec3(c.p0_r0), b = from_gpu_vec3(c.p1_v0);
        const auto d = from_gpu_vec3(c.p2_v1), e = from_gpu_vec3(c.p3_r1);
        const float span = length(b - a) + length(d - b) + length(e - d);
        const float radius = std::max(c.p0_r0.w, c.p3_r1.w);
        while (depth < 5 && span > 8 * radius * (1u << depth))
            ++depth;
        if (depth == 5) break;
    }
    return depth;
}

Result<Buffer> bounding_boxes(Device device, const CompiledScene& s, const GpuInstance& inst, uint32_t split_depth) {
    std::vector<MTLAxisAlignedBoundingBox> boxes;
    auto append = [&](Bounds3f b) {
        if (inst.animated_idx != LU_INVALID_INDEX) b = swept_bounds(b, s.animated_transforms[inst.animated_idx]);
        boxes.emplace_back(MTLPackedFloat3(b.min.x, b.min.y, b.min.z), MTLPackedFloat3(b.max.x, b.max.y, b.max.z));
    };
    const auto id = inst.shape_idx;
    switch (inst.shape_type) {
    case SHAPE_SPHERE:
        append({Vec3f(-1), Vec3f(1)});
        break;
    case SHAPE_RECTANGLE:
        append({{-1, -1, -kEpsilon}, {1, 1, kEpsilon}});
        break;
    case SHAPE_SDF: {
        if (id >= s.sdf_objects.size()) return failure("invalid SDF object index");
        const auto& obj = s.sdf_objects[id];
        if (!obj.node_count || obj.node_count > 256 || obj.root_node >= obj.node_count ||
            size_t(obj.node_offset) + obj.node_count > s.sdf_nodes.size())
            return failure("invalid SDF range (1–256 nodes)");
        for (uint32_t i = 0; i <= obj.root_node; ++i) {
            const auto& node = s.sdf_nodes[obj.node_offset + i];
            if (node.op >= SDF_UNION && (uint32_t(node.left_idx) >= i || uint32_t(node.right_idx) >= i))
                return failure("invalid SDF post-order operands");
        }
        append({from_gpu_vec3(obj.bounds_min), from_gpu_vec3(obj.bounds_max)});
        break;
    }
    case SHAPE_HAIR_CURVES: {
        const auto& set = s.hair_sets[id];
        const uint32_t count = 1u << split_depth;
        boxes.reserve(size_t(set.curve_count) * count);
        auto split = [&](auto&& self, Vec3f p, Vec3f q, Vec3f r, Vec3f t, float r0, float r1, uint32_t pieces) -> void {
            if (pieces == 1) {
                Bounds3f b;
                for (auto v : {p, q, r, t})
                    b.extend(v);
                const Vec3f radius(std::max(r0, r1));
                append({b.min - radius, b.max + radius});
                return;
            }
            const Vec3f pq = (p + q) * 0.5f, qr = (q + r) * 0.5f, rt = (r + t) * 0.5f;
            const Vec3f l = (pq + qr) * 0.5f, h = (qr + rt) * 0.5f, m = (l + h) * 0.5f;
            const float rm = (r0 + r1) * 0.5f;
            self(self, p, pq, l, m, r0, rm, pieces / 2);
            self(self, m, h, rt, t, rm, r1, pieces / 2);
        };
        for (size_t i = 0; i < set.curve_count; ++i) {
            const auto& c = s.hair_curves[set.curve_offset + i];
            split(split, from_gpu_vec3(c.p0_r0), from_gpu_vec3(c.p1_v0), from_gpu_vec3(c.p2_v1), from_gpu_vec3(c.p3_r1),
                  c.p0_r0.w, c.p3_r1.w, count);
        }
        break;
    }
    case SHAPE_TRIANGLE_MESH: {
        const auto& mesh = s.meshes[id];
        for (size_t i = 0; i < mesh.tri_count; ++i) {
            const auto& t = s.triangles[mesh.tri_offset + i];
            Bounds3f b;
            for (auto v : {t.i0, t.i1, t.i2})
                b.extend(from_gpu_vec3(s.vertices[v].pos_u));
            append(b);
        }
        break;
    }
    default:
        return failure("invalid shape type");
    }
    if (boxes.empty()) return failure("empty procedural shape");
    auto buffer = upload(device, boxes);
    if (!buffer) return failure("cannot allocate bounding boxes");
    return buffer;
}

Result<MTLAccelerationStructureGeometryDescriptor*> curve_geometry(Device device, std::span<const GpuHairCurve> curves)
    API_AVAILABLE(macos(14.0)) {
    std::vector<MTLPackedFloat3> points;
    std::vector<float> radii;
    std::vector<uint32_t> indices;
    points.reserve(curves.size() * 4);
    radii.reserve(curves.size() * 4);
    indices.reserve(curves.size());
    for (const auto& c : curves) {
        indices.push_back(uint32_t(points.size()));
        for (auto p : {c.p0_r0, c.p1_v0, c.p2_v1, c.p3_r1})
            points.emplace_back(p.x, p.y, p.z);
        const float r0 = c.p0_r0.w, r1 = c.p3_r1.w;
        if (!(r0 >= 0 && r1 >= 0)) return failure("invalid curve radius");
        radii.insert(radii.end(), {r0, std::lerp(r0, r1, 1.f / 3), std::lerp(r0, r1, 2.f / 3), r1});
    }
    auto desc = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
    desc.curveBasis = MTLCurveBasisBezier;
    desc.curveType = MTLCurveTypeRound;
    // CPU intersect_hair_curve closes both endpoints with hemispheres.
    desc.curveEndCaps = MTLCurveEndCapsSphere;
    desc.segmentControlPointCount = 4;
    desc.segmentCount = curves.size();
    desc.controlPointBuffer = upload(device, points);
    desc.controlPointCount = points.size();
    desc.controlPointFormat = MTLAttributeFormatFloat3;
    desc.controlPointStride = sizeof(MTLPackedFloat3);
    desc.radiusBuffer = upload(device, radii);
    desc.radiusFormat = MTLAttributeFormatFloat;
    desc.radiusStride = sizeof(float);
    desc.indexBuffer = upload(device, indices);
    desc.indexType = MTLIndexTypeUInt32;
    desc.opaque = YES;
    if (!desc.controlPointBuffer || !desc.radiusBuffer || !desc.indexBuffer) return failure("cannot allocate curves");
    return desc;
}

Result<Geometry> build_scene(Queue queue, const CompiledScene& s, Buffer vertices, bool native_curves) {
    Geometry geometry;
    auto command = [queue commandBuffer];
    auto add = [&](MTLAccelerationStructureGeometryDescriptor* shape) -> Result<void> {
        auto desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors = @[ shape ];
        auto structure = encode_build(queue, command, desc);
        if (!structure) return std::unexpected(structure.error());
        [geometry.bottom addObject:*structure];
        return {};
    };

    // Metal index buffers have no per-triangle stride; strip the mesh_idx field.
    std::vector<uint32_t> indices;
    indices.reserve(3 * s.triangles.size());
    for (const auto& t : s.triangles) {
        if (std::max({t.i0, t.i1, t.i2}) >= s.vertices.size()) return failure("invalid triangle vertex");
        indices.insert(indices.end(), {t.i0, t.i1, t.i2});
    }
    auto index_buffer = upload(queue.device, indices);
    if (!index_buffer) return failure("cannot allocate mesh indices");
    for (const auto& mesh : s.meshes) {
        if (!mesh.tri_count || size_t(mesh.tri_offset) + mesh.tri_count > s.triangles.size())
            return failure("invalid mesh range");
        auto desc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        desc.vertexBuffer = vertices;
        desc.vertexStride = sizeof(GpuVertex);
        desc.indexBuffer = index_buffer;
        desc.indexBufferOffset = 3 * sizeof(uint32_t) * mesh.tri_offset;
        desc.indexType = MTLIndexTypeUInt32;
        desc.triangleCount = mesh.tri_count;
        desc.opaque = YES;
        if (auto ok = add(desc); !ok) return std::unexpected(ok.error());
    }

    std::map<std::array<uint32_t, 3>, uint32_t> cache;
    std::vector<uint32_t> split_depths(s.hair_sets.size(), LU_INVALID_INDEX);
    uint32_t rect_blas = LU_INVALID_INDEX;
    Buffer rect_verts = nil, rect_indices = nil;
    std::vector<MTLAccelerationStructureInstanceDescriptor> instances;
    // Keep an empty environment render valid without tracing a zero-size TLAS.
    GpuInstance placeholder{};
    placeholder.shape_type = SHAPE_RECTANGLE;
    placeholder.animated_idx = LU_INVALID_INDEX;
    placeholder.to_world = to_gpu_mat4(Mat4f::identity());
    for (size_t i = 0; i < std::max<size_t>(1, s.instances.size()); ++i) {
        const auto& inst = s.instances.empty() ? placeholder : s.instances[i];
        const bool moving = inst.animated_idx != LU_INVALID_INDEX;
        const bool mesh = inst.shape_type == SHAPE_TRIANGLE_MESH;
        const bool rect = inst.shape_type == SHAPE_RECTANGLE;
        const bool hair = inst.shape_type == SHAPE_HAIR_CURVES;
        if ((moving && inst.animated_idx >= s.animated_transforms.size()) ||
            (mesh && inst.shape_idx >= s.meshes.size()) || (hair && inst.shape_idx >= s.hair_sets.size()))
            return failure("invalid geometry or motion index");
        const bool native = hair && !moving && native_curves;
        uint32_t offset = mesh ? s.meshes[inst.shape_idx].tri_offset : 0, split_depth = 0;
        if (hair) {
            const auto& set = s.hair_sets[inst.shape_idx];
            offset = set.curve_offset;
            if (!set.curve_count || size_t(offset) + set.curve_count > s.hair_curves.size())
                return failure("invalid curve range");
            if (!native) {
                auto& depth = split_depths[inst.shape_idx];
                if (depth == LU_INVALID_INDEX)
                    depth = hair_split_depth(std::span(s.hair_curves).subspan(offset, set.curve_count));
                split_depth = depth;
            }
            if (set.curve_count > UINT32_MAX / (native ? 4u : 1u << split_depth)) return failure("too many curves");
        }
        geometry.offsets.push_back({offset, split_depth});
        MTLAccelerationStructureInstanceDescriptor d{};
        d.mask = s.instances.empty() ? 0 : 0xff;
        auto m = moving ? Mat4f::identity() : from_gpu_mat4(inst.to_world);
        for (size_t c = 0; c < 4; ++c)
            d.transformationMatrix.columns[c] = {m(0, c), m(1, c), m(2, c)};
        if (mesh && !moving) {
            d.accelerationStructureIndex = inst.shape_idx;
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
        } else if (rect && !moving) {
            if (rect_blas == LU_INVALID_INDEX) {
                const MTLPackedFloat3 quad_v[4] = {{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}};
                const uint32_t quad_i[6] = {0, 1, 2, 0, 2, 3};
                rect_verts = upload(queue.device, std::span(quad_v));
                rect_indices = upload(queue.device, std::span(quad_i));
                if (!rect_verts || !rect_indices) return failure("cannot allocate rectangle geometry");
                auto desc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                desc.vertexBuffer = rect_verts;
                desc.vertexStride = sizeof(MTLPackedFloat3);
                desc.indexBuffer = rect_indices;
                desc.indexType = MTLIndexTypeUInt32;
                desc.triangleCount = 2;
                desc.opaque = YES;
                rect_blas = uint32_t(geometry.bottom.count);
                if (auto ok = add(desc); !ok) return std::unexpected(ok.error());
            }
            d.accelerationStructureIndex = rect_blas;
            d.options = MTLAccelerationStructureInstanceOptionOpaque;
        } else {
            auto [entry, fresh] = cache.try_emplace({inst.shape_type, inst.shape_idx, inst.animated_idx},
                                                    uint32_t(geometry.bottom.count));
            if (fresh && native) {
                if (@available(macOS 14.0, *)) {
                    const auto& set = s.hair_sets[inst.shape_idx];
                    auto curves = std::span(s.hair_curves).subspan(set.curve_offset, set.curve_count);
                    auto desc = curve_geometry(queue.device, curves);
                    if (!desc) return std::unexpected(desc.error());
                    if (auto ok = add(*desc); !ok) return std::unexpected(ok.error());
                }
            } else if (fresh) {
                auto boxes = bounding_boxes(queue.device, s, inst, split_depth);
                if (!boxes) return std::unexpected(boxes.error());
                auto desc = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                desc.boundingBoxBuffer = *boxes;
                desc.boundingBoxCount = (*boxes).length / sizeof(MTLAxisAlignedBoundingBox);
                desc.boundingBoxStride = sizeof(MTLAxisAlignedBoundingBox);
                desc.opaque = NO;
                if (auto ok = add(desc); !ok) return std::unexpected(ok.error());
            }
            d.accelerationStructureIndex = entry->second;
            if (native)
                d.options = MTLAccelerationStructureInstanceOptionOpaque;
            else
                d.intersectionFunctionTableOffset = inst.shape_type;
        }
        instances.push_back(d);
    }
    auto desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instancedAccelerationStructures = geometry.bottom;
    desc.instanceCount = instances.size();
    desc.instanceDescriptorBuffer = upload(queue.device, instances);
    if (!desc.instanceDescriptorBuffer) return failure("cannot allocate instance descriptors");
    auto top = encode_build(queue, command, desc);
    if (!top) return std::unexpected(top.error());
    geometry.top = *top;
    if (auto ok = submit(command); !ok) return std::unexpected(ok.error());
    return geometry;
}

// Argument buffers carry addresses, not vector lengths. Validate the indirect
// ranges here so empty-slot padding can never be dereferenced by a shader.
Result<void> validate_resources(const CompiledScene& s) {
    const auto& c = s.camera;
    if (c.type == CAM_REALISTIC_LENS &&
        (!c.lens_element_count || size_t(c.lens_element_offset) + c.lens_element_count > s.lens_elements.size() ||
         s.lens_elements[c.lens_element_offset + c.lens_element_count - 1].thickness <= 0))
        return failure("invalid lens stack");
    auto tables = [](size_t w, size_t h, const auto& marginal, const auto& conditional) {
        return !w || !h || (marginal.size() > h && conditional.size() >= h * (w + 1));
    };
    if (!tables(c.bokeh_width, c.bokeh_height, s.bokeh_marginal_cdf, s.bokeh_cond_cdf) ||
        !tables(s.env_dist.width(), s.env_dist.height(), s.env_marginal_cdf, s.env_cond_cdf) ||
        s.env_pdf_table.size() < size_t(s.env_dist.width()) * s.env_dist.height())
        return failure("incomplete 2D sampling distribution");
    auto valid = [](uint32_t index, const auto& values) { return index == LU_INVALID_INDEX || index < values.size(); };
    if (!valid(s.global_medium_idx, s.media) || !valid(s.env_light_idx, s.lights))
        return failure("invalid global medium or environment");
    for (const auto& inst : s.instances) {
        if (inst.light_idx < s.lights.size() &&
            s.lights[inst.light_idx].instance_idx != size_t(&inst - s.instances.data()))
            return failure("inconsistent emissive instance");
        if (!valid(inst.material_idx, s.materials) || !valid(inst.light_idx, s.lights) ||
            !valid(inst.interior_medium_idx, s.media) || !valid(inst.exterior_medium_idx, s.media) ||
            !valid(inst.normal_tex_idx, s.textures) || !valid(inst.alpha_tex_idx, s.textures))
            return failure("invalid instance resource index");
    }
    for (const auto& mat : s.materials) {
        for (auto index :
             {mat.albedo_tex_idx, mat.alpha_tex_idx, mat.metallic_tex_idx, mat.roughness_tex_idx, mat.emission_tex_idx})
            if (!valid(index, s.textures)) return failure("invalid material texture index");
    }
    for (const auto& tex : s.textures) {
        if ((tex.type == TEX_IMAGE || tex.type == TEX_NORMAL) &&
            size_t(tex.width) * tex.height + tex.pixel_offset > s.texture_pixels.size())
            return failure("invalid texture pixel range");
    }
    for (const auto& l : s.lights) {
        if (l.type > LIGHT_PHYSICAL_SKY) return failure("invalid light type");
        if (l.type == LIGHT_POINT || l.type == LIGHT_DIRECTIONAL || l.type == LIGHT_PHYSICAL_SKY) continue;
        if (!valid(l.tex_idx, s.textures)) return failure("invalid emitter texture");
        if (l.type == LIGHT_ENVIRONMENT) continue;
        if (l.instance_idx >= s.instances.size()) return failure("invalid light instance");
        const auto& inst = s.instances[l.instance_idx];
        if (l.type == LIGHT_AREA_MESH &&
            (inst.shape_type != SHAPE_TRIANGLE_MESH || inst.shape_idx >= s.meshes.size() ||
             s.meshes[inst.shape_idx].tri_offset != l.tri_offset || s.meshes[inst.shape_idx].tri_count != l.tri_count))
            return failure("inconsistent emitter mesh");
        if (l.type == LIGHT_AREA_MESH && (!l.tri_count || size_t(l.tri_offset) + l.tri_count > s.triangles.size() ||
                                          size_t(l.cdf_offset) + l.tri_count >= s.mesh_light_cdfs.size()))
            return failure("invalid mesh light range");
    }
    if (s.volume_macro_minorants.size() != s.volume_macro_majorants.size())
        return failure("mismatched volume macro-grid bounds");
    for (const auto& m : s.media) {
        if (m.type > MEDIUM_HOMOGENEOUS && !valid(m.grid_idx, s.volume_grids)) return failure("invalid volume grid");
        if (m.macro_nx &&
            (!m.macro_ny || !m.macro_nz || m.macro_offset > s.volume_macro_majorants.size() ||
             size_t(m.macro_nx) * m.macro_ny > (s.volume_macro_majorants.size() - m.macro_offset) / m.macro_nz))
            return failure("invalid volume macro-grid range");
    }
    for (const auto& g : s.volume_grids) {
        auto fits = [&](size_t offset) {
            return offset <= s.volume_voxels.size() && size_t(g.nx) * g.ny <= (s.volume_voxels.size() - offset) / g.nz;
        };
        if (!g.nx || !g.ny || !g.nz || !fits(g.density_offset) ||
            (g.temperature_offset != LU_INVALID_INDEX && !fits(g.temperature_offset)))
            return failure("invalid volume range");
    }
    return {};
}

// A procedural medium has no volume-grid index. In the uploaded copy only,
// use that field for its density texture slot (invalid means analytic fallback).
Result<void> bake_clouds(Queue queue, CloudKernels kernels, Buffer media, const CompiledScene& s,
                         id<MTLArgumentEncoder> arguments, std::vector<id<MTLResource>>& residents) {
    const size_t count = s.media.size();
    constexpr uint32_t gpu_macro_res = 32;
    constexpr uint32_t gpu_macro_cells = gpu_macro_res * gpu_macro_res * gpu_macro_res;
    auto* uploaded = static_cast<GpuMedium*>(media.contents);
    uint32_t baked_count = 0;
    for (size_t i = 0; i < count; ++i) {
        if (uploaded[i].type == MEDIUM_PROCEDURAL_CLOUDSCAPE && baked_count < cloud_slots) ++baked_count;
    }
    // Append both baked grids at the same offset, leaving all unbaked host ranges intact.
    const uint32_t baked_cells = baked_count * gpu_macro_cells;
    if (s.volume_macro_majorants.size() > LU_INVALID_INDEX - baked_cells) return failure("volume macro-grid too large");
    const auto baked_offset = uint32_t(s.volume_macro_majorants.size());
    auto grid = [&](const std::vector<float>& values) -> Buffer {
        if (!baked_cells) return upload(queue.device, values);
        Buffer buffer = [queue.device newBufferWithLength:(values.size() + baked_cells) * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        if (buffer && !values.empty()) std::memcpy(buffer.contents, values.data(), values.size() * sizeof(float));
        return buffer;
    };
    Buffer majorants = grid(s.volume_macro_majorants), minorants = grid(s.volume_macro_minorants);
    if (!majorants || !minorants) return failure("cannot allocate volume macro-grid bounds");
    [arguments setBuffer:majorants offset:0 atIndex:24];
    [arguments setBuffer:minorants offset:0 atIndex:41];
    residents.push_back(majorants);
    residents.push_back(minorants);
    if (!baked_count) return {};

    auto desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatR16Float;
    desc.width = desc.height = desc.depth = 128;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto command = [queue commandBuffer];
    uint32_t slot = 0;
    for (size_t i = 0; i < count; ++i) {
        auto& m = uploaded[i];
        if (m.type != MEDIUM_PROCEDURAL_CLOUDSCAPE) continue;
        m.grid_idx = LU_INVALID_INDEX;
        if (slot == cloud_slots) continue;
        auto texture = [queue.device newTextureWithDescriptor:desc];
        if (!texture) return failure("cannot allocate cloud texture");
        const uint32_t cur_slot = slot++;
        m.grid_idx = cur_slot;
        m.macro_nx = m.macro_ny = m.macro_nz = gpu_macro_res;
        m.macro_offset = baked_offset + cur_slot * gpu_macro_cells;
        [arguments setTexture:texture atIndex:25 + cur_slot];
        residents.push_back(texture);

        auto bake = [command computeCommandEncoder];
        if (!bake) return failure("cannot encode cloud bake");
        [bake setComputePipelineState:kernels.bake];
        [bake setTexture:texture atIndex:0];
        [bake setBytes:&m length:sizeof(m) atIndex:0];
        [bake dispatchThreads:MTLSizeMake(desc.width, desc.height, desc.depth)
            threadsPerThreadgroup:MTLSizeMake(8, 4, 4)];
        [bake endEncoding];
        auto tighten = [command computeCommandEncoder];
        if (!tighten) return failure("cannot encode cloud macro grid");
        [tighten setComputePipelineState:kernels.tighten];
        [tighten setTexture:texture atIndex:0];
        [tighten setBytes:&m length:sizeof(m) atIndex:0];
        [tighten setBuffer:majorants offset:0 atIndex:1];
        [tighten setBuffer:minorants offset:0 atIndex:2];
        [tighten dispatchThreads:MTLSizeMake(gpu_macro_res, gpu_macro_res, gpu_macro_res)
            threadsPerThreadgroup:MTLSizeMake(8, 4, 4)];
        [tighten endEncoding];
    }
    return submit(command);
}

// Ordered submissions share tracked film buffers. Drain callbacks even on encode errors.
class TileQueue {
public:
    explicit TileQueue(size_t initial, size_t limit = 1u << 21, double target_ms = 300, size_t min_budget = 256)
        : depth_(configured_target_ms(target_ms) <= 60.0 ? 2 : 3), slots_(dispatch_semaphore_create(depth_)),
          budget_(initial), min_budget_(std::min(limit, min_budget)), limit_(limit),
          target_ms_(configured_target_ms(target_ms)) {}
    ~TileQueue() { drain(); }

    size_t budget() {
        std::lock_guard lock(mutex_);
        return budget_;
    }

    Result<void> enqueue(id<MTLCommandBuffer> command, size_t full_budget, double prior_ms = 0) {
        dispatch_semaphore_wait(slots_, DISPATCH_TIME_FOREVER);
        {
            std::lock_guard lock(mutex_);
            if (failed_) {
                dispatch_semaphore_signal(slots_);
                return failure("command failed", error_);
            }
        }
        const auto start = std::chrono::steady_clock::now();
        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            double ms = (done.GPUEndTime - done.GPUStartTime) * 1000;
            if (ms <= 0)
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            ms += prior_ms;
            {
                std::lock_guard lock(mutex_);
                if (done.status != MTLCommandBufferStatusCompleted && !failed_) {
                    failed_ = true;
                    error_ = done.error;
                }
                // Ignore stale completions and short final tiles in both directions.
                if (full_budget == budget_) {
                    if (ms > target_ms_)
                        budget_ = std::min(limit_, std::max(min_budget_, budget_ / 2));
                    else if (ms < target_ms_ * 0.45)
                        budget_ = std::min(limit_, budget_ * 2);
                }
            }
            dispatch_semaphore_signal(slots_);
        }];
        [command commit];
        return {};
    }

    Result<void> finish() {
        drain();
        if (failed_) return failure("command failed", error_);
        return {};
    }

private:
    static double configured_target_ms(double fallback) {
        if (const char* env = std::getenv("LUCENT_METAL_TARGET_MS")) {
            char* end = nullptr;
            const double v = std::strtod(env, &end);
            if (end != env && v >= 5.0 && v <= 2000.0) return v;
        }
        return fallback;
    }
    void drain() {
        if (!slots_) return;
        for (int i = 0; i < depth_; ++i)
            dispatch_semaphore_wait(slots_, DISPATCH_TIME_FOREVER);
        for (int i = 0; i < depth_; ++i)
            dispatch_semaphore_signal(slots_);
        slots_ = nil;
    }
    const int depth_;
    dispatch_semaphore_t slots_;
    std::mutex mutex_;
    size_t budget_;
    const size_t min_budget_;
    const size_t limit_;
    const double target_ms_;
    bool failed_ = false;
    NSError* error_ = nil;
};

using Tables = std::array<id<MTLIntersectionFunctionTable>, KernelCount>;
using Encoder = id<MTLComputeCommandEncoder>;

// Conservative 32-bin radial exit-pupil bounds for CAM_REALISTIC_LENS.
std::vector<lu_float4> compute_exit_pupils(const CompiledScene& s) {
    constexpr int kBins = 32;
    const auto& cam = s.camera;
    if (cam.type != CAM_REALISTIC_LENS || !cam.lens_element_count) return {lu_float4{-1, 1, -1, 1}};
    const GpuLensElement* stack = s.lens_elements.data() + cam.lens_element_offset;
    const int count = int(cam.lens_element_count);
    auto cauchy = [](float nd, float vd, float lam) -> float {
        if (vd <= 1.0f || lam <= 0.0f) return nd;
        constexpr float kInvD2 = 1.0f / (587.56f * 587.56f);
        constexpr float kInvF2 = 1.0f / (486.13f * 486.13f);
        constexpr float kInvC2 = 1.0f / (656.27f * 656.27f);
        constexpr float kInvSpan = 1.0f / (kInvF2 - kInvC2);
        float l = std::clamp(lam, 360.0f, 780.0f);
        return std::max(1.0001f, nd + ((nd - 1.0f) / vd) * (1.0f / (l * l) - kInvD2) * kInvSpan);
    };
    auto lens_idx = [&](const GpuLensElement& e, float lam) {
        return cauchy(e.ior > 0 ? e.ior : 1.0f, e.abbe_vd, lam);
    };
    auto lens_sag = [](const GpuLensElement& e, float x, float y, float& sag, Vec3f& grad) -> bool {
        const float u = x * x + y * y, c = e.curvature_radius != 0 ? 1.0f / e.curvature_radius : 0.0f;
        const float q = 1.0f - (1.0f + e.conic_k) * c * c * u;
        if (!(q > 0.0f)) return false;
        const float rad = std::sqrt(q);
        float slope = c / rad;
        sag = c * u / (1.0f + rad);
        if (e.flags & 2u) {
            const auto& a = e.asph_4_10;
            const auto& b = e.asph_12_16;
            sag += u * u * (a.x + u * (a.y + u * (a.z + u * (a.w + u * (b.x + u * (b.y + u * b.z))))));
            slope +=
                u * (4 * a.x +
                     u * (6 * a.y + u * (8 * a.z + u * (10 * a.w + u * (12 * b.x + u * (14 * b.y + u * 16 * b.z))))));
        }
        grad = {x * slope, y * slope, 1.0f};
        return true;
    };
    // Circumscribed factor so polygonal diaphragm corners are strictly bounded.
    const float poly_scale =
        cam.aperture_blades >= 5 ? 1.0f / (0.9f * std::cos(kPi / float(cam.aperture_blades)) + 0.1f) : 1.0f;
    auto lens_hit = [&](const GpuLensElement& e, float z, Vec3f& p, Vec3f d, Vec3f& n) -> bool {
        const Vec3f off = {p.x, p.y, p.z - z};
        const float r = e.curvature_radius;
        float t = -off.z / d.z;
        if (r != 0.0f) {
            const float b = dot(off, d) + r * d.z, c = dot(off, off) + 2.0f * r * off.z;
            const float det = b * b - c;
            if (det >= 0.0f) {
                const float rad = std::copysign(std::sqrt(det), r * d.z);
                t = b * rad > 0.0f ? -c / (b + rad) : rad - b;
            } else if (!(e.flags & 2u))
                return false;
        }
        if (e.flags & 2u) {
            for (int step = 0; step < 8; ++step) {
                const Vec3f q = off + d * t;
                float sag;
                if (!lens_sag(e, q.x, q.y, sag, n)) return false;
                const float err = q.z + sag;
                if (std::abs(err) < 1e-5f) break;
                const float deriv = dot(n, d);
                if (step == 7 || std::abs(deriv) < 1e-7f) return false;
                t -= err / deriv;
            }
        } else
            n = r == 0.0f ? Vec3f{0, 0, 1} : (off + d * t + Vec3f{0, 0, r}) / r;
        if (t < -1e-4f || !(n.z > 0.0f)) return false;
        p = p + d * t;
        n = normalize(n);
        const float ap = e.aperture_radius * ((e.flags & 1u) ? poly_scale : 1.0f);
        return p.x * p.x + p.y * p.y <= ap * ap;
    };
    auto trace_through = [&](Vec3f o, Vec3f d, float lam) -> bool {
        float z = stack[count - 1].thickness;
        for (int i = count - 1; i >= 0; --i) {
            const auto& e = stack[i];
            if (d.z <= 0.0f) return false;
            Vec3f n;
            if (!lens_hit(e, z, o, d, n)) return false;
            if (!(e.flags & 1u)) {
                const Vec3f facing = -n;
                const float c = -dot(facing, d);
                if (!(c > 0.0f)) return false;
                const float after = lens_idx(e, lam);
                const float before = i > 0 ? lens_idx(stack[i - 1], lam) : 1.0f;
                const float eta = after / before;
                const float t2 = 1.0f - eta * eta * (1.0f - c * c);
                if (t2 <= 0.0f) return false;
                d = normalize(d * eta + facing * (eta * c - std::sqrt(t2)));
            }
            if (i > 0) z += stack[i - 1].thickness;
        }
        return d.z > 0.0f;
    };
    float pupil_z = 0.0f, radius = 0.0f;
    int pupil = count - 1;
    for (; pupil >= 0; --pupil) {
        const auto& e = stack[pupil];
        if (e.flags & 4u) {
            pupil_z += e.thickness / lens_idx(e, 0.0f);
            continue;
        }
        pupil_z += e.thickness;
        radius = e.aperture_radius;
        float sag;
        Vec3f grad;
        if (pupil + 1 < count && lens_sag(e, radius, 0.0f, sag, grad)) pupil_z -= sag;
        break;
    }
    if (pupil < 0) {
        pupil_z = stack[count - 1].thickness;
        radius = stack[count - 1].aperture_radius;
    }
    const float aspect = float(cam.width) / float(cam.height);
    const float max_r = 0.5f * cam.sensor_width * std::sqrt(1.0f + 1.0f / (aspect * aspect));
    const float bound_r = radius * 1.05f;
    constexpr int kCoarse = 32;
    constexpr int kFine = 48;
    const float cstep = 2.0f * bound_r / float(kCoarse);
    const float lambdas_spec[3] = {400.0f, 587.56f, 700.0f};
    const float lambdas_mono[1] = {0.0f};
    const int n_lam = cam.spectral_lens ? 3 : 1;
    const float* lams = cam.spectral_lens ? lambdas_spec : lambdas_mono;
    // Each bin stores a tight conservative enclosing ellipse {center_x, rx, ry, 0} on the apparent pupil plane.
    std::vector<lu_float4> ellipses(kBins);
    auto ray_passes = [&](float rf, float px, float py) -> bool {
        const Vec3f o{rf, 0.0f, 0.0f};
        const Vec3f d = normalize(Vec3f{px - rf, py, pupil_z});
        for (int li = 0; li < n_lam; ++li) {
            if (trace_through(o, d, lams[li])) return true;
        }
        return false;
    };
    for (int b = 0; b < kBins; ++b) {
        const float r0 = (std::max(0.0f, float(b) - 0.5f) / float(kBins - 1)) * max_r;
        const float rm = (float(b) / float(kBins - 1)) * max_r;
        const float r1 = (std::min(float(kBins - 1), float(b) + 0.5f) / float(kBins - 1)) * max_r;
        const float rfs[3] = {r0, rm, r1};
        // Stage 1: coarse scan on upper half-disk (lens is y-symmetric) to bracket the true exit pupil.
        float cmin_x = 1e9f, cmax_x = -1e9f, cmax_y = -1.0f;
        for (float rf : rfs) {
            for (int iy = 0; iy <= kCoarse / 2; ++iy) {
                const float py = float(iy) * cstep;
                for (int ix = 0; ix <= kCoarse; ++ix) {
                    const float px = -bound_r + float(ix) * cstep;
                    if (px * px + py * py > bound_r * bound_r) continue;
                    if (ray_passes(rf, px, py)) {
                        cmin_x = std::min(cmin_x, px);
                        cmax_x = std::max(cmax_x, px);
                        cmax_y = std::max(cmax_y, py);
                    }
                }
            }
        }
        if (cmax_y < 0.0f) {
            ellipses[b] = {0.0f, radius, radius, 0.0f};
            continue;
        }
        // Stage 2: fine scan inside the padded coarse bracket for ~5-10x tighter step and margin.
        const float x_lo = std::max(-bound_r, cmin_x - 1.5f * cstep);
        const float x_hi = std::min(bound_r, cmax_x + 1.5f * cstep);
        const float y_hi = std::min(bound_r, cmax_y + 1.5f * cstep);
        const float step_x = std::max(1e-4f, (x_hi - x_lo) / float(kFine));
        const float step_y = std::max(1e-4f, y_hi / float(kFine / 2));
        float min_x = 1e9f, max_x = -1e9f, max_y = 0.0f;
        std::vector<std::pair<float, float>> hits;
        hits.reserve(kFine * (kFine / 2));
        for (float rf : rfs) {
            for (int iy = 0; iy <= kFine / 2; ++iy) {
                const float py = float(iy) * step_y;
                for (int ix = 0; ix <= kFine; ++ix) {
                    const float px = x_lo + float(ix) * step_x;
                    if (px * px + py * py > bound_r * bound_r) continue;
                    if (ray_passes(rf, px, py)) {
                        min_x = std::min(min_x, px);
                        max_x = std::max(max_x, px);
                        max_y = std::max(max_y, py);
                        hits.emplace_back(px, py);
                    }
                }
            }
        }
        if (hits.empty()) {
            ellipses[b] = {0.0f, radius, radius, 0.0f};
            continue;
        }
        const float cx = 0.5f * (min_x + max_x);
        float rx = std::max(step_x, 0.5f * (max_x - min_x) + 1.25f * step_x);
        float ry = std::max(step_y, max_y + 1.25f * step_y);
        // Scale ellipse so every fine-grid hit + one fine-cell corner lies strictly inside.
        float scale = 1.0f;
        for (const auto& [px, py] : hits) {
            const float dx = (std::abs(px - cx) + step_x) / rx;
            const float dy = (py + step_y) / ry;
            scale = std::max(scale, std::sqrt(dx * dx + dy * dy));
        }
        rx *= scale * 1.02f;
        ry *= scale * 1.02f;
        if (rx * ry >= radius * radius)
            ellipses[b] = {0.0f, radius, radius, 0.0f};
        else
            ellipses[b] = {cx, rx, ry, 0.0f};
    }
    return ellipses;
}

enum Work : uint32_t {
    Active,
    ManifoldQ,
    VolWork,
    MissQ,
    SimpleQ,
    ComplexQ,
    ReplayQ,
    Shadows,
    FacetQ,
    Walk,
    SmsQ,
    M06Q,
    LeafQ,
    SerialM06Q,
    M06CandQ,
    SmsTrialQ,
    MedRayQ,
    MedShadowQ,
    QueueCount
};

struct WaveBuffers {
    Buffer slots, states, rays[2], hits, shadows, walks[2], vol_states, vol_work, shadow_media;
    Buffer shadow_meta, manifold_work, manifold_rad, facet_work, refract_anchors, replay_work, light_q;
    Buffer sms_idx, sms_trials, m06_cand_idx, m06_work, leaves, serial_m06_idx;
    uint32_t leaf_cap = 0;
    Buffer guides, split, forks;
    uint32_t manifold_cap = 0;
    Buffer miss_idx, simple_idx, complex_idx, counters, arguments;
    Buffer media_idx; // The two deferral queues drain serially and share one index per slot.

    bool allocate(Device device, size_t count, Features flags, bool nested, size_t fork_roots) {
        // Up to 3Q manifold events; leaf staging reserves at most its cap plus one failed
        // reservation per event. The largest product is 2 * manifold_cap (before clamping).
        if (count > UINT32_MAX / 6u ||
            (flags[TransmissiveShadow] && count > device.maxBufferLength / 208 / (flags[SSS] ? 3u : 2u)))
            return false;
        auto buffer = [&](size_t bytes) {
            return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        };
        // Corresponding MSL structs have static assertions for these byte strides.
        forks = buffer(std::max<size_t>(1, fork_roots) * sizeof(WfFork));
        slots = buffer(count * 16);
        states = buffer(count * (nested ? 80 : 72));
        for (auto& queue : rays)
            queue = buffer(count * 32);
        hits = buffer(flags[VolumeOnly] ? 32 : count * 20);
        shadows = buffer(count * 48);
        if (flags[SSS]) {
            for (auto& queue : walks)
                queue = buffer(count * 64);
            if (!walks[0] || !walks[1]) return false;
        }
        vol_states = buffer((flags[Media] || flags[TransmissiveShadow] || flags[LocalLights]) ? count * 16 : 32);
        vol_work = buffer(flags[Media] ? count * 32 : 32);
        shadow_media = buffer(flags[Media] ? count * 4 : 32);
        shadow_meta = buffer(flags[TransmissiveShadow] ? count * 80 : 32);
        manifold_cap = flags[TransmissiveShadow] ? uint32_t(count) * (flags[SSS] ? 3u : 2u) : 0u;
        manifold_work = buffer(flags[TransmissiveShadow] ? size_t(manifold_cap) * 208 : 32);
        // At most 88 MiB of leaf scratch; dense queries that exceed it use the serial solver.
        leaf_cap = flags[Sheets] ? std::min(manifold_cap * 2u, 1u << 20) : 0u;
        // Routing emits at most one SMS and one sheet candidate per manifold event.
        sms_idx = buffer(leaf_cap ? size_t(manifold_cap) * 4 : 32);
        m06_cand_idx = buffer(leaf_cap ? size_t(manifold_cap) * 4 : 32);
        serial_m06_idx = buffer(leaf_cap ? size_t(manifold_cap) * 4 : 32);
        sms_trials = buffer(manifold_cap ? size_t(manifold_cap) * 64 : 32);
        leaves = buffer(leaf_cap ? size_t(leaf_cap) * 88 : 32);
        m06_work = buffer(leaf_cap ? size_t(manifold_cap) * 8 : 32);
        manifold_rad = buffer(flags[TransmissiveShadow] ? count * 16 : 32);
        facet_work = buffer(flags[FacetBeams] ? count * 96 : 32);
        refract_anchors = buffer(flags[TransmissiveShadow] ? count * 48 : 32);
        replay_work = buffer(flags[TransmissiveShadow] ? count * 80 : 32);
        light_q = buffer(flags[LocalLights] ? count * 32 : 32);
        miss_idx = buffer(!flags[VolumeOnly] ? count * 4 : 32);
        media_idx = buffer((split_intersect(flags) || split_shadow(flags)) ? count * 4 : 32);
        simple_idx = buffer(!flags[VolumeOnly] && flags[HasSimple] ? count * 4 : 32);
        complex_idx = buffer(!flags[VolumeOnly] && flags[HasComplex] ? count * 4 : 32);
        const bool read_counters = std::getenv("LUCENT_METAL_PROFILE") != nullptr;
        counters =
            [device newBufferWithLength:QueueCount * 8
                                options:read_counters ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
        arguments = buffer(QueueCount * sizeof(MTLDispatchThreadgroupsIndirectArguments));
        return forks && slots && states && rays[0] && rays[1] && hits && shadows && vol_states && vol_work &&
               shadow_media && sms_idx && sms_trials && m06_cand_idx && serial_m06_idx && m06_work && leaves &&
               shadow_meta && manifold_work && manifold_rad && facet_work && refract_anchors && replay_work &&
               light_q && miss_idx && media_idx && simple_idx && complex_idx && counters && arguments;
    }
};

Result<void> encode_wave(Queue queue, id<MTLCommandBuffer> command, TileQueue& pending, const auto& bind, uint32_t base,
                         const Pipeline& pipeline, const Tables& tables, const WaveBuffers& q, const GpuRenderParams& p,
                         Features flags, size_t count, Buffer adaptive_state, Buffer active_pixels) {
    constexpr auto group = MTLSize{128, 1, 1};
    const auto pixels = MTLSizeMake(count, 1, 1);
    const bool profile = !command;
    Result<void> profile_status;
    Encoder encoder = [command computeCommandEncoder];
    if (!profile && !encoder) return failure("cannot create wavefront encoder");
    const bool manifold = p.num_lights && flags[TransmissiveShadow];
    double t_ms[KernelCount]{};
    uint64_t q_items[QueueCount]{};
    auto bind_wave = [&](Encoder enc) {
        bind(enc, base);
        [enc setBuffer:q.guides offset:0 atIndex:7];
        [enc setBuffer:q.slots offset:0 atIndex:8];
        [enc setBuffer:q.states offset:0 atIndex:9];
        [enc setBuffer:q.hits offset:0 atIndex:12];
        [enc setBuffer:q.shadows offset:0 atIndex:13];
        [enc setBuffer:q.counters offset:0 atIndex:16];
        [enc setBuffer:q.arguments offset:0 atIndex:17];
        [enc setBuffer:q.vol_states offset:0 atIndex:21];
        [enc setBuffer:q.vol_work offset:0 atIndex:22];
        [enc setBuffer:q.shadow_media offset:0 atIndex:23];
        [enc setBuffer:q.miss_idx offset:0 atIndex:24];
        [enc setBuffer:q.complex_idx offset:0 atIndex:26];
        [enc setBuffer:q.light_q offset:0 atIndex:27];
    };
    if (!profile) bind_wave(encoder);

    // All consumers in a batch read independent snapshots. Serial dispatch still orders slot writes.
    uint32_t retain = 0;
    auto prepare = [&](Encoder enc, Work first, Work last) {
        const auto size = MTLSizeMake(last - first + 1, 1, 1);
        const uint32_t args[] = {first, retain, uint32_t(group.width)};
        [enc setComputePipelineState:pipeline.kernels[Prepare].state];
        [enc setBytes:args length:sizeof(args) atIndex:18];
        [enc dispatchThreads:size threadsPerThreadgroup:size];
    };
    auto batch = [&](Work first, Work last) {
        if (!profile) prepare(encoder, first, last);
    };
    auto run_step = [&](Kernel k, Work kind, bool indirect, const auto& setup) {
        @autoreleasepool {
            if (!profile_status) return;
            auto cmd = profile ? [queue commandBuffer] : nil;
            auto enc = profile ? [cmd computeCommandEncoder] : encoder;
            if (profile) {
                bind_wave(enc);
                // Reduction reuses the event snapshot; preparing twice would drain it.
                if (indirect && k != ManifoldReduce) prepare(enc, kind, kind);
            }
            setup(enc);
            [enc setComputePipelineState:pipeline.kernels[k].state];
            if (tables[k]) [enc setIntersectionFunctionTable:tables[k] atBufferIndex:2];
            if (indirect) {
                const bool narrow = kind == SmsTrialQ || (kind == ManifoldQ && !p.num_m06_nodes) || kind == M06CandQ ||
                                    kind == SmsQ || kind == M06Q || kind == SerialM06Q || kind == Walk ||
                                    kind == FacetQ || kind == ReplayQ || kind == MedRayQ || kind == MedShadowQ;
                [enc dispatchThreadgroupsWithIndirectBuffer:q.arguments
                                       indirectBufferOffset:kind * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                                      threadsPerThreadgroup:narrow ? MTLSize{32, 1, 1} : group];
            } else {
                [enc dispatchThreads:pixels threadsPerThreadgroup:group];
            }
            if (!profile) return;
            [enc endEncoding];
            profile_status = submit(cmd);
            if (!profile_status) return;
            t_ms[k] += ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0;
            if (indirect && k != ManifoldReduce) {
                const auto* c = static_cast<const uint32_t*>(q.counters.contents);
                q_items[kind] += c[kind * 2 + 1];
            }
        }
    };
    run_step(Raygen, Active, false, [&](Encoder enc) {
        [enc setBuffer:q.forks offset:0 atIndex:25];
        [enc setBuffer:q.rays[0] offset:0 atIndex:10];
        [enc setBuffer:adaptive_state offset:0 atIndex:18];
        [enc setBytes:&base length:sizeof(base) atIndex:28];
        [enc setBuffer:active_pixels offset:0 atIndex:29];
    });
    auto solve = [&] {
        auto sheets = [&](Encoder enc) {
            [enc setBuffer:q.sms_idx offset:0 atIndex:14];
            [enc setBuffer:q.m06_work offset:0 atIndex:15];
            [enc setBuffer:q.leaves offset:0 atIndex:20];
            [enc setBytes:&q.leaf_cap length:sizeof(q.leaf_cap) atIndex:19];
            [enc setBuffer:q.serial_m06_idx offset:0 atIndex:28];
            [enc setBuffer:q.m06_cand_idx offset:0 atIndex:29];
            [enc setBuffer:q.manifold_work offset:0 atIndex:30];
        };
        if (p.num_m06_nodes) {
            run_step(ManifoldRoute, ManifoldQ, true, sheets);
            batch(SmsQ, M06CandQ);
            run_step(ManifoldClassify, M06CandQ, true, sheets);
            batch(M06Q, SerialM06Q);
        }
        run_step(ManifoldSms, p.num_m06_nodes ? SmsQ : ManifoldQ, true, [&](Encoder enc) {
            [enc setBuffer:q.sms_idx offset:0 atIndex:14];
            [enc setBuffer:q.sms_trials offset:0 atIndex:29];
            [enc setBuffer:q.manifold_work offset:0 atIndex:30];
        });
        batch(SmsTrialQ, SmsTrialQ);
        run_step(ManifoldSmsBernoulli, SmsTrialQ, true, [&](Encoder enc) {
            [enc setBuffer:q.sms_trials offset:0 atIndex:14];
            [enc setBuffer:q.manifold_work offset:0 atIndex:30];
        });
        // Serial dispatch: SMS owns the initial value; exactly one sheet kernel can add to each event.
        if (p.num_m06_nodes) {
            run_step(ManifoldRoots, LeafQ, true, sheets);
            run_step(ManifoldM06, M06Q, true, sheets);
            run_step(ManifoldM06Serial, SerialM06Q, true, sheets);
        }
        run_step(ManifoldReduce, ManifoldQ, true, [&](Encoder enc) {
            [enc setBuffer:q.manifold_rad offset:0 atIndex:29];
            [enc setBuffer:q.manifold_work offset:0 atIndex:30];
        });
    };
    // Each slot can enqueue one direct shadow and one additional SSS exit per depth.
    // Flush early only when retaining the queue could overflow on the next bounce.
    if (manifold) retain = q.manifold_cap - lu_slot_count(uint32_t(count), p.fork_stride) * (flags[SSS] ? 2u : 1u);
    for (uint32_t depth = 0; depth < p.max_depth; ++depth) {
        auto common = [&](Encoder enc) {
            [enc setBytes:&depth length:sizeof(depth) atIndex:19];
            [enc setBuffer:q.rays[depth % 2] offset:0 atIndex:10];
            [enc setBuffer:q.rays[1 - depth % 2] offset:0 atIndex:11];
            if (q.walks[0]) [enc setBuffer:q.walks[0] offset:0 atIndex:14];
            [enc setBuffer:q.miss_idx offset:0 atIndex:24];
            [enc setBuffer:q.replay_work offset:0 atIndex:20];
        };
        const bool check_capacity = manifold && depth && depth + 1 < p.max_depth;
        batch(Active, check_capacity ? ManifoldQ : Active);
        if (check_capacity) solve();
        auto trace_step = [&](Kernel k, Work kind) {
            run_step(k, kind, true, [&](Encoder enc) {
                common(enc);
                [enc setBuffer:q.media_idx offset:0 atIndex:15];
                [enc setBuffer:q.simple_idx offset:0 atIndex:25];
            });
        };
        trace_step(Intersect, Active);
        if (split_intersect(flags)) {
            batch(MedRayQ, MedRayQ);
            trace_step(IntersectMedia, MedRayQ);
        }
        batch(VolWork, ComplexQ);
        if (!flags[VolumeOnly]) {
            if (p.env_light_idx < p.num_lights) run_step(Miss, MissQ, true, common);
            auto shade = [&](Kernel kernel, Work kind, Buffer indices) {
                run_step(kernel, kind, true, [&](Encoder enc) {
                    common(enc);
                    [enc setBuffer:q.facet_work offset:0 atIndex:15];
                    [enc setBuffer:adaptive_state offset:0 atIndex:18];
                    [enc setBuffer:indices offset:0 atIndex:24];
                    [enc setBuffer:q.forks offset:0 atIndex:25];
                    [enc setBytes:&kind length:sizeof(kind) atIndex:28];
                    [enc setBuffer:q.shadow_meta offset:0 atIndex:29];
                    [enc setBuffer:q.refract_anchors offset:0 atIndex:30];
                });
            };
            if (flags[HasSimple]) shade(ShadeSimple, SimpleQ, q.simple_idx);
            if (flags[HasComplex]) shade(ShadeComplex, ComplexQ, q.complex_idx);
        }
        const bool last = depth + 1 == p.max_depth;
        if (!last && flags[Media]) {
            run_step(VolShade, VolWork, true, [&](Encoder enc) {
                common(enc);
                [enc setBuffer:q.shadow_meta offset:0 atIndex:29];
            });
        }
        if (!last || flags[TransmissiveShadow]) batch(ReplayQ, last ? ReplayQ : Walk);
        if (flags[TransmissiveShadow]) {
            run_step(ManifoldReplay, ReplayQ, true, [&](Encoder enc) {
                common(enc);
                [enc setBuffer:q.refract_anchors offset:0 atIndex:30];
            });
        }
        if (last) break;
        auto drain = [&] {
            if (p.num_lights) {
                auto shadow_step = [&](Kernel k, Work kind) {
                    run_step(k, kind, true, [&](Encoder enc) {
                        common(enc);
                        [enc setBuffer:q.media_idx offset:0 atIndex:15];
                        [enc setBuffer:q.manifold_rad offset:0 atIndex:28];
                        [enc setBuffer:q.shadow_meta offset:0 atIndex:29];
                        [enc setBuffer:q.manifold_work offset:0 atIndex:30];
                    });
                };
                shadow_step(Shadow, Shadows);
                if (split_shadow(flags)) {
                    batch(MedShadowQ, MedShadowQ);
                    shadow_step(ShadowMedia, MedShadowQ);
                }
            }
            if (flags[FacetBeams]) {
                run_step(FacetBeamsK, FacetQ, true, [&](Encoder enc) {
                    common(enc);
                    [enc setBuffer:q.facet_work offset:0 atIndex:15];
                });
            }
        };
        // Entry NEE shadows must drain while guides[slot].path still classifies the coat hit,
        // before wf_sss_step switches guides[slot].path = guides[slot].sss_path for exit NEE.
        drain();
        if (q.walks[0]) {
            // Four indirect compaction passes drain all walks on GPU with zero host sync.
            constexpr uint32_t sss_batches[] = {64u, 128u, 256u, 0u};
            for (size_t pass = 0; pass < std::size(sss_batches); ++pass) {
                if (pass) batch(Walk, Walk);
                const uint32_t sss_args[] = {pass == 0 ? 1u : 0u, sss_batches[pass]};
                run_step(SssStep, Walk, true, [&](Encoder enc) {
                    common(enc);
                    [enc setBytes:sss_args length:sizeof(sss_args) atIndex:20];
                    [enc setBuffer:q.walks[pass % 2] offset:0 atIndex:14];
                    [enc setBuffer:q.walks[1 - pass % 2] offset:0 atIndex:15];
                    [enc setBuffer:q.shadow_meta offset:0 atIndex:29];
                    [enc setBuffer:q.facet_work offset:0 atIndex:30];
                });
            }
            batch(Shadows, FacetQ);
            drain();
        }
    }
    if (manifold) {
        retain = 0;
        batch(ManifoldQ, ManifoldQ);
        solve();
    }
    run_step(Accumulate, Active, false, [&](Encoder enc) {
        [enc setBuffer:q.forks offset:0 atIndex:25];
        [enc setBuffer:adaptive_state offset:0 atIndex:28];
        [enc setBuffer:q.split offset:0 atIndex:12];
        [enc setBuffer:q.manifold_rad offset:0 atIndex:29];
    });
    if (!profile) {
        [encoder endEncoding];
        return pending.enqueue(command, count);
    }
    if (!profile_status) return profile_status;
    std::fprintf(stderr,
                 "[metal-profile] Intersect=%.1fms(%llu) Simple=%.1fms(%llu) Complex=%.1fms(%llu) Vol=%.1fms(%llu) "
                 "Shadow=%.1fms(%llu) Route=%.1fms(%llu) Classify=%.1fms(%llu) SMS=%.1fms(%llu) Bernoulli=%.1fms(%llu) "
                 "Roots=%.1fms(%llu) M06=%.1fms(%llu) SerialM06=%.1fms(%llu) "
                 "Reduce=%.1fms Facet=%.1fms(%llu) Replay=%.1fms(%llu) SSS=%.1fms(%llu) "
                 "Miss=%.1fms(%llu) MedRay=%.1fms(%llu) MedShadow=%.1fms(%llu)\n",
                 t_ms[Intersect] + t_ms[IntersectMedia], q_items[Active], t_ms[ShadeSimple], q_items[SimpleQ],
                 t_ms[ShadeComplex], q_items[ComplexQ], t_ms[VolShade], q_items[VolWork],
                 t_ms[Shadow] + t_ms[ShadowMedia], q_items[Shadows], t_ms[ManifoldRoute],
                 p.num_m06_nodes ? q_items[ManifoldQ] : 0ull, t_ms[ManifoldClassify], q_items[M06CandQ],
                 t_ms[ManifoldSms], q_items[p.num_m06_nodes ? SmsQ : ManifoldQ], t_ms[ManifoldSmsBernoulli],
                 q_items[SmsTrialQ], t_ms[ManifoldRoots], q_items[LeafQ], t_ms[ManifoldM06], q_items[M06Q],
                 t_ms[ManifoldM06Serial], q_items[SerialM06Q], t_ms[ManifoldReduce], t_ms[FacetBeamsK], q_items[FacetQ],
                 t_ms[ManifoldReplay], q_items[ReplayQ], t_ms[SssStep], q_items[Walk], t_ms[Miss], q_items[MissQ],
                 t_ms[IntersectMedia], q_items[MedRayQ], t_ms[ShadowMedia], q_items[MedShadowQ]);
    return {};
}

static_assert(sizeof(GpuMmltParams) == 32 && sizeof(GpuMmltChain) == 608);

// Only planning estimates survive the hybrid split. Production pools live for one depth.
template <class Bind> struct MetalMmlt {
    Queue queue;
    const Pipeline& pipeline;
    const Tables& tables;
    const CompiledScene& scene;
    const RenderConfig& cfg;
    Buffer beauty, splats;
    const Bind& bind;
    bool heavy_paths = false;
    const size_t pixels = size_t(scene.camera.width) * scene.camera.height;
    const uint32_t depths = std::min(cfg.max_depth, mmlt::max_depths);
    const uint32_t bootstrap = pixels >= 65536 && cfg.mlt_bootstrap == 10000 ? 65536 : std::max(1u, cfg.mlt_bootstrap);
    GpuMmltParams m{};

    Buffer allocate(size_t bytes) const {
        if (bytes > queue.device.maxBufferLength) return nil;
        return [queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }

    void set_depth(uint32_t d) {
        m.depth = d;
        m.strategies = mmlt::strategy_count(scene, d);
    }

    // Bound both threads and mutations: large user-supplied bootstrap/chain counts
    // must not turn a single step into an unbounded ray-tracing command.
    static constexpr uint32_t paths_per_command = 1u << 16;
    uint32_t initial_budget() const { return heavy_paths ? 512u : paths_per_command; }
    Result<void> launch(TileQueue& pending, Kernel k, uint32_t threads, const auto& buffers) const {
        const auto state = pipeline.kernels[k].state;
        for (uint32_t base = 0; base < threads;) {
            const uint32_t budget = uint32_t(std::min<size_t>(pending.budget(), paths_per_command));
            const uint32_t n = std::min(threads - base, std::max(64u, budget));
            @autoreleasepool {
                auto command = [queue commandBuffer];
                auto encoder = [command computeCommandEncoder];
                if (!encoder) return failure("cannot create MMLT encoder");
                [encoder setComputePipelineState:state];
                bind(encoder, base);
                if (tables[k]) [encoder setIntersectionFunctionTable:tables[k] atBufferIndex:2];
                [encoder setBytes:&m length:sizeof(m) atIndex:8];
                buffers(encoder);
                [encoder dispatchThreads:MTLSizeMake(n, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(state.threadExecutionWidth, 1, 1)];
                [encoder endEncoding];
                if (auto ok = pending.enqueue(command, n == budget ? budget : 0); !ok)
                    return std::unexpected(ok.error());
            }
            base += n;
        }
        return {};
    }

    Result<void> sample_pool(Buffer intensities, uint32_t count, uint32_t seed) {
        m.pool_seed = seed;
        TileQueue pending(initial_budget());
        auto ok =
            launch(pending, MmltBootstrap, count, [&](Encoder e) { [e setBuffer:intensities offset:0 atIndex:9]; });
        if (!ok) return ok;
        return pending.finish();
    }

    Result<std::vector<double>> pilot(PathFilter filter, uint32_t limit, std::vector<float>* scores = nullptr) {
        const auto count = mmlt::pilot_count(cfg);
        Buffer intensities = allocate(sizeof(float) * count);
        if (!intensities) return failure("cannot allocate MMLT pilot");
        m.path_filter = uint32_t(filter);
        const auto* samples = static_cast<const float*>(intensities.contents);
        std::vector<double> sums;
        for (uint32_t d = mmlt::first_depth(filter); d < limit; ++d) {
            set_depth(d);
            if (auto ok = sample_pool(intensities, count, mmlt::pilot_seed(cfg)); !ok)
                return std::unexpected(ok.error());
            if (scores) scores->insert(scores->end(), samples, samples + count);
            sums.push_back(std::accumulate(samples, samples + count, 0.0));
        }
        return sums;
    }

    Result<void> render_mmlt() {
        std::memset(beauty.contents, 0, beauty.length);
        auto sums = pilot(cfg.path_filter, depths);
        if (!sums) return std::unexpected(sums.error());
        return accumulate(cfg.spp, cfg.path_filter, *sums);
    }

    Result<AdaptiveStats> render_hybrid_metal(const auto& render_tiles) {
        auto hard = pilot(PathFilter::HardOnly, depths);
        if (!hard) return std::unexpected(hard.error());
        auto energy = [&](const auto& sums) {
            return std::accumulate(sums.begin(), sums.end(), 0.0) / mmlt::pilot_count(cfg);
        };
        const double hard_energy = energy(*hard);
        double smooth = 0;
        if (hard_energy > 0) {
            auto estimate = pilot(PathFilter::SmoothOnly, 3);
            if (!estimate) return std::unexpected(estimate.error());
            smooth = energy(*estimate);
        }
        const auto split = mmlt::hybrid_split(cfg.spp, smooth, hard_energy);
        const auto mode = split.spp_hard ? IntegratorKind::Hybrid : IntegratorKind::BDPT;
        if (auto ok = render_tiles(mode, split.spp_smooth); !ok) return std::unexpected(ok.error());
        if (split.spp_hard) {
            if (auto ok = accumulate(split.spp_hard, PathFilter::HardOnly, *hard); !ok)
                return std::unexpected(ok.error());
        }
        return split;
    }

    Result<void> accumulate(uint32_t spp, PathFilter filter, std::span<const double> sums) {
        if (sums.empty()) return {};
        m.path_filter = uint32_t(filter);
        m.large_step_prob = cfg.mlt_large_step_prob;
        const uint64_t mutations = uint64_t(pixels) * spp;
        const auto budget = mmlt::allocate_mutations(sums, mutations);
        auto chains_for = [&](uint64_t steps) {
            const auto target = std::max(cfg.mlt_chains, steps >= 65536 ? 16384u : 1u);
            return uint32_t(std::min<uint64_t>(target, steps));
        };
        const size_t capacity = chains_for(std::ranges::max(budget));
        if (!capacity) return {};
        Buffer seeds = allocate(capacity * sizeof(uint32_t));
        Buffer chains = allocate(capacity * sizeof(GpuMmltChain));
        Buffer intensities = allocate(sizeof(float) * bootstrap);
        if (!seeds || !chains || !intensities) return failure("cannot allocate MMLT chains or bootstrap");
        std::vector<double> cdf(bootstrap);
        const auto* samples = static_cast<const float*>(intensities.contents);
        for (uint32_t i = 0; i < budget.size(); ++i) {
            const uint64_t steps = budget[i];
            const uint32_t d = mmlt::first_depth(filter) + i;
            set_depth(d);
            if (auto ok = sample_pool(intensities, bootstrap, cfg.seed); !ok) return ok;
            double mass = 0;
            for (uint32_t j = 0; j < bootstrap; ++j)
                cdf[j] = mass += samples[j];
            if (!(mass > 0)) continue; // An empty production pool contributes zero; ownership is frozen.
            const uint32_t n = chains_for(steps);
            mmlt::seed_chains({static_cast<uint32_t*>(seeds.contents), n}, cdf, cfg.seed, d);
            std::memset(splats.contents, 0, splats.length);
            TileQueue pending(initial_budget());
            auto ok = launch(pending, MmltInit, n, [&](Encoder e) {
                [e setBuffer:seeds offset:0 atIndex:9];
                [e setBuffer:chains offset:0 atIndex:10];
            });
            if (!ok) return ok;
            const auto batch = heavy_paths ? std::clamp(2048u / n, 1u, 4u) : std::clamp(paths_per_command / n, 1u, 64u);
            const uint32_t extra = uint32_t(steps % n);
            for (uint64_t rounds = steps / n + (extra != 0); rounds;) {
                m.steps = uint32_t(std::min<uint64_t>(batch, rounds));
                rounds -= m.steps;
                m.extra_chains = rounds ? 0u : extra;
                if (m.extra_chains) --m.steps;
                auto mutated = launch(pending, MmltMutate, n, [&](Encoder e) {
                    [e setBuffer:chains offset:0 atIndex:10];
                    [e setBuffer:splats offset:0 atIndex:13];
                });
                if (!mutated) return mutated;
            }
            if (auto done = pending.finish(); !done) return done;

            m.scale = float(double(pixels) * (mass / bootstrap) / double(steps));
            @autoreleasepool {
                auto command = [queue commandBuffer];
                auto encoder = [command computeCommandEncoder];
                if (!encoder) return failure("cannot create MMLT fold encoder");
                auto state = pipeline.kernels[MmltFold].state;
                [encoder setComputePipelineState:state];
                [encoder setBuffer:beauty offset:0 atIndex:4];
                [encoder setBytes:&m length:sizeof(m) atIndex:8];
                [encoder setBuffer:splats offset:0 atIndex:13];
                [encoder dispatchThreads:MTLSizeMake(pixels, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(state.threadExecutionWidth, 1, 1)];
                [encoder endEncoding];
                if (auto folded = submit(command); !folded) return folded;
            }
        }
        return {};
    }
};

Result<AovBuffers> dispatch(Device device, const CompiledScene& s, const RenderConfig& cfg, AdaptiveStats* stats) {
    const uint32_t w = s.camera.width, h = s.camera.height;
    const size_t count = size_t(w) * h;
    if (!count || count > std::min<size_t>(UINT32_MAX, device.maxBufferLength / sizeof(lu_float4)) || !cfg.spp)
        return failure("invalid resolution or sample count");
    const bool unified = cfg.integrator == IntegratorKind::Adaptive;
    const bool is_mmlt = cfg.integrator == IntegratorKind::MMLT;
    const bool is_hybrid = cfg.integrator == IntegratorKind::Hybrid;
    const bool is_bdpt =
        is_hybrid || cfg.integrator == IntegratorKind::BDPT || cfg.integrator == IntegratorKind::LightTracer;
    if ((is_mmlt || is_bdpt) && !cfg.max_depth) return AovBuffers(w, h, cfg.output_aovs);
    const bool diagnostic = cfg.integrator == IntegratorKind::Normals || cfg.integrator == IntegratorKind::Albedo ||
                            cfg.integrator == IntegratorKind::Depth;
    if (!unified && !is_mmlt && !is_bdpt && !diagnostic)
        return failure("unsupported integrator; use CPU for this mode");
    if (auto ok = validate_resources(s); !ok) return std::unexpected(ok.error());
    auto flags = scene_features(s, use_native_curves(device));
    if (diagnostic) flags[ExitPupil] = false;
    flags[TransmissiveShadow] = unified && (s.has_thin_glass || s.has_refractive_casters);
    flags[FacetBeams] = unified && s.has_facet_beams;
    flags[Sheets] = unified && !s.m06_nodes.empty();
    flags[LocalLights] = unified && scene_has_local_lights(s);
    const bool probe = scene_eligible_for_nested_bidirectional(s, cfg);
    const auto mode = probe       ? PipelineMode::Nested
                      : unified   ? PipelineMode::Wavefront
                      : is_hybrid ? PipelineMode::Hybrid
                      : is_mmlt   ? PipelineMode::Mmlt
                      : is_bdpt   ? PipelineMode::Bdpt
                                  : PipelineMode::Mega;
    auto pipeline = make_pipeline(device, flags, mode);
    if (!pipeline) return std::unexpected(pipeline.error());
    auto queue = [device newCommandQueue];
    auto vertices = upload(device, s.vertices);
    if (!queue || !vertices) return failure("cannot allocate queue or vertex buffer");
    auto geometry = build_scene(queue, s, vertices, flags[NativeCurves]);
    if (!geometry) return std::unexpected(geometry.error());

    // Scene argument buffer order matches Scene in common.metalh. The same
    // binding is visible inside the intersection functions and the kernel.
    Distribution1D selection;
    if (s.light_dist.size() != s.lights.size()) {
        std::vector<float> weights;
        weights.reserve(s.lights.size());
        for (const auto& light : s.lights)
            weights.push_back(light.selection_prob);
        selection.build(weights);
    }
    const auto light_cdf = selection.empty() ? s.light_dist.cdf() : selection.cdf();
    const Buffer resources[] = {
        upload(device, s.instances),
        vertices,
        upload(device, s.triangles),
        upload(device, s.materials),
        upload(device, s.textures),
        upload(device, s.texture_pixels),
        upload(device, s.lights),
        upload(device, s.mesh_light_cdfs),
        upload(device, s.env_marginal_cdf),
        upload(device, s.env_cond_cdf),
        upload(device, s.env_pdf_table),
        upload(device, s.media),
        upload(device, s.volume_grids),
        upload(device, s.volume_voxels),
        upload(device, s.sdf_nodes),
        upload(device, s.sdf_objects),
        upload(device, s.hair_curves),
        upload(device, s.lens_elements),
        upload(device, s.bokeh_marginal_cdf),
        upload(device, s.bokeh_cond_cdf),
        upload(device, s.animated_transforms),
        upload(device, std::span(&s.camera, 1)),
        upload(device, geometry->offsets),
        upload(device, light_cdf),
    };
    // MTLArgumentEncoder and the intersection table both carry scene-local
    // mutable bindings: never share them between concurrent renders.
    auto arguments = [pipeline->scene_kernel newArgumentEncoderWithBufferIndex:0];
    if (!arguments) return failure("cannot allocate scene encoder");
    auto scene = [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
    if (!scene) return failure("cannot allocate scene argument buffer");
    [arguments setArgumentBuffer:scene offset:0];
    for (size_t i = 0; i < std::size(resources); ++i) {
        if (!resources[i]) return failure("scene buffer allocation failed at slot " + std::to_string(i));
        [arguments setBuffer:resources[i] offset:0 atIndex:i];
    }
    std::vector<id<MTLResource>> residents(std::begin(resources), std::end(resources));
    for (Structure b in geometry->bottom)
        residents.push_back(b);
    if (auto ok = bake_clouds(queue, pipeline->clouds, resources[11], s, arguments, residents); !ok)
        return std::unexpected(ok.error());
    const auto exit_pupils = compute_exit_pupils(s);
    Buffer pupil_buf = upload(device, exit_pupils);
    if (!pupil_buf) return failure("cannot allocate exit pupil buffer");
    [arguments setBuffer:pupil_buf offset:0 atIndex:33];
    residents.push_back(pupil_buf);
    Buffer facet_plane_buf = upload(device, s.facet_planes);
    Buffer facet_beam_buf = upload(device, s.facet_beams);
    Buffer facet_grid_off_buf = upload(device, s.facet_grid_offsets);
    Buffer facet_grid_idx_buf = upload(device, s.facet_grid_indices);
    if (!facet_plane_buf || !facet_beam_buf || !facet_grid_off_buf || !facet_grid_idx_buf)
        return failure("cannot allocate facet beam buffers");
    [arguments setBuffer:facet_plane_buf offset:0 atIndex:34];
    [arguments setBuffer:facet_beam_buf offset:0 atIndex:35];
    [arguments setBuffer:facet_grid_off_buf offset:0 atIndex:36];
    [arguments setBuffer:facet_grid_idx_buf offset:0 atIndex:37];
    residents.push_back(facet_plane_buf);
    residents.push_back(facet_beam_buf);
    residents.push_back(facet_grid_off_buf);
    residents.push_back(facet_grid_idx_buf);
    Buffer m06_buf = upload(device, s.m06_nodes);
    if (!m06_buf) return failure("cannot allocate smooth caster hierarchy");
    [arguments setBuffer:m06_buf offset:0 atIndex:38];
    residents.push_back(m06_buf);
    Tables tables{};
    auto bind_tables = [&]() -> Result<void> {
        for (size_t k = 0; k < KernelCount; ++k) {
            const auto& kernel = pipeline->kernels[k];
            if (std::ranges::none_of(kernel.handles, [](auto handle) { return handle != nil; })) continue;
            auto& table = tables[k];
            auto desc = [MTLIntersectionFunctionTableDescriptor new];
            desc.functionCount = kernel.handles.size();
            table = [kernel.state newIntersectionFunctionTableWithDescriptor:desc];
            if (!table) return failure("cannot allocate intersection function table");
            for (NSUInteger i = 0; i < desc.functionCount; ++i)
                if (kernel.handles[i]) [table setFunction:kernel.handles[i] atIndex:i];
            [table setBuffer:scene offset:0 atIndex:0];
        }
        return {};
    };
    if (auto ok = bind_tables(); !ok) return std::unexpected(ok.error());
    Buffer output[3];
    for (size_t i = 0; i < 3; ++i) {
        const auto size = i && unified && !cfg.output_aovs ? std::max(sizeof(WfGuide), sizeof(GpuSplitAov))
                                                           : count * sizeof(lu_float4);
        output[i] = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!output[i]) return failure("cannot allocate output");
    }
    Buffer splats = nil;
    if (is_bdpt || is_mmlt) {
        splats = [device newBufferWithLength:count * 3 * sizeof(float) options:MTLResourceStorageModeShared];
        if (!splats) return failure("cannot allocate transport splat buffer");
        if (is_bdpt) std::memset(splats.contents, 0, splats.length);
    }
    const Vec3f world_center = s.world_bounds.is_empty() ? Vec3f{} : s.world_bounds.centroid();
    const float world_radius =
        s.world_bounds.is_empty() ? 1.0f : std::max(1e-3f, 0.5f * length(s.world_bounds.diagonal()));
    GpuRenderParams params{
        w,
        h,
        cfg.spp,
        cfg.max_depth,
        cfg.rr_start_depth,
        cfg.seed,
        uint32_t(cfg.sampler),
        static_cast<GpuIntegratorKind>(cfg.integrator),
        uint32_t(s.instances.size()),
        uint32_t(s.lights.size()),
        s.env_light_idx,
        s.env_dist.width(),
        s.env_dist.height(),
        s.env_dist.integral(),
        s.global_medium_idx,
        0,
        0,
        cfg.output_aovs,
        cfg.firefly_clamp,
        flags[Spectral] ? 1u : 0u,
        uint32_t(cfg.path_filter),
        LU_UNIFORM,
        ForkPolicy::Disabled,
        0u,
        {world_center.x, world_center.y, world_center.z, world_radius},
        s.has_facet_beams ? to_gpu4(s.facet_beam_bounds.min, 0.0f) : lu_float4{1e20f, 1e20f, 1e20f, 0.0f},
        s.has_facet_beams ? to_gpu4(s.facet_beam_bounds.max, 0.0f) : lu_float4{-1e20f, -1e20f, -1e20f, 0.0f},
        static_cast<uint32_t>(s.facet_beams.size()),
        flags[LocalLights] ? s.local_light_cats : 0u,
        flags[LocalLights] ? s.local_light_cont_slots : 0u,
        static_cast<uint32_t>(s.m06_nodes.size()),
        {uint32_t(s.local_light_slot_map[0]) | (uint32_t(s.local_light_slot_map[1]) << 8) |
             (uint32_t(s.local_light_slot_map[2]) << 16) | (uint32_t(s.local_light_slot_map[3]) << 24),
         uint32_t(s.local_light_slot_map[4]) | (uint32_t(s.local_light_slot_map[5]) << 8) |
             (uint32_t(s.local_light_slot_map[6]) << 16) | (uint32_t(s.local_light_slot_map[7]) << 24),
         uint32_t(s.local_light_slot_map[8]) | (uint32_t(s.local_light_slot_map[9]) << 8) |
             (uint32_t(s.local_light_slot_map[10]) << 16) | (uint32_t(s.local_light_slot_map[11]) << 24),
         uint32_t(s.local_light_slot_map[12]) | (uint32_t(s.local_light_slot_map[13]) << 8) |
             (uint32_t(s.local_light_slot_map[14]) << 16) | (uint32_t(s.local_light_slot_map[15]) << 24)},
        to_gpu4(s.sky_sun_direct, s.env_mean_lum),
        {s.sky_mean_upper, s.sky_mean_lower, 0.0f, 0.0f},
        0.0f,
        cfg.sobol_blue_noise,
        0u,
        0u};

    Buffer vis_cells = nil;
    auto bind = [&](Encoder encoder, uint32_t base) {
        [encoder useResources:residents.data() count:residents.size() usage:MTLResourceUsageRead];
        if (vis_cells) {
            MTLResourceUsage usage = MTLResourceUsageRead;
            if (params.adaptive_epoch == LU_ADAPTIVE_BASE) usage |= MTLResourceUsageWrite;
            [encoder useResource:vis_cells usage:usage];
        }
        [encoder setBuffer:scene offset:0 atIndex:0];
        [encoder setAccelerationStructure:geometry->top atBufferIndex:1];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        for (size_t i = 0; i < 3; ++i)
            [encoder setBuffer:output[i] offset:0 atIndex:4 + i];
        [encoder setBytes:&base length:sizeof(base) atIndex:7];
    };
    auto render_tiles = [&](IntegratorKind mode, uint32_t spp) -> Result<void> {
        const auto original = params;
        params.spp = spp;
        params.integrator_kind = static_cast<GpuIntegratorKind>(mode);
        if (mode == IntegratorKind::Albedo) params.max_depth = 1;
        const bool bidirectional =
            mode == IntegratorKind::BDPT || mode == IntegratorKind::LightTracer || mode == IntegratorKind::Hybrid;
        const Kernel kidx = bidirectional ? BdptEye : Trace;
        auto state = pipeline->kernels[kidx].state;
        auto table = tables[kidx];
        auto group = MTLSizeMake(8, state.maxTotalThreadsPerThreadgroup >= 64 ? 8 : 4, 1);
        size_t tiles = ((w + group.width - 1) / group.width) * ((h + group.height - 1) / group.height);
        Buffer light_pool = nil, lengths = nil;
        constexpr uint32_t max_bdpt_batch = 4;
        constexpr size_t max_light_paths = 32768;
        if (bidirectional) {
            // One linear tile per pixel; small films batch several independent sample planes.
            tiles = count;
            group = MTLSizeMake(32, 1, 1);
            const size_t slots = std::min(max_light_paths, count * std::min(spp, max_bdpt_batch));
            const auto depth = std::min(params.max_depth, mmlt::max_depths);
            light_pool = [device newBufferWithLength:slots * depth * sizeof(GpuBdptLightVertex)
                                             options:MTLResourceStorageModePrivate];
            lengths = [device newBufferWithLength:slots * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            if (!light_pool || !lengths) return failure("cannot allocate BDPT light pool");
        }
        const bool expensive =
            bidirectional || flags[RealisticLens] || flags[Sdf] || flags[Spectral] || flags[Media] || flags[SSS];
        const bool heavy_bdpt = bidirectional && (flags[ProceduralHair] || flags[Media] || flags[RealisticLens]);
        TileQueue pending(heavy_bdpt              ? 256u
                          : flags[ProceduralHair] ? 1u << 13
                          : bidirectional         ? 1u << 14
                          : expensive             ? 1u << 15
                                                  : 1u << 17,
                          bidirectional ? max_light_paths : 1u << 21);
        while (params.sample_offset < params.spp) {
            const auto batch = uint32_t(std::max<size_t>(1, pending.budget() / count));
            params.sample_batch = std::min({heavy_bdpt              ? 1u
                                            : flags[ProceduralHair] ? 2u
                                            : bidirectional         ? max_bdpt_batch
                                                                    : 16u,
                                            params.spp - params.sample_offset, batch});
            const size_t tile_work = (bidirectional ? 1 : group.width * group.height) * params.sample_batch;
            for (size_t start = 0; start < tiles;) {
                const size_t budget = pending.budget();
                const size_t groups = std::min(tiles - start, std::max<size_t>(1, budget / tile_work));
                @autoreleasepool {
                    auto command = [queue commandBuffer];
                    auto encoder = [command computeCommandEncoder];
                    if (!encoder) return failure("cannot create compute encoder");
                    bind(encoder, uint32_t(start));
                    if (bidirectional) {
                        // A serial encoder orders pool writes before the paired eye reads. The same
                        // tracked buffers can be reused by subsequent commands on this queue.
                        [encoder setBuffer:splats offset:0 atIndex:8];
                        [encoder setBuffer:light_pool offset:0 atIndex:9];
                        [encoder setBuffer:lengths offset:0 atIndex:10];
                        [encoder setComputePipelineState:pipeline->kernels[BdptLight].state];
                        if (tables[BdptLight]) [encoder setIntersectionFunctionTable:tables[BdptLight] atBufferIndex:2];
                        [encoder dispatchThreads:MTLSizeMake(groups, params.sample_batch, 1)
                            threadsPerThreadgroup:group];
                    }
                    [encoder setComputePipelineState:state];
                    if (table) [encoder setIntersectionFunctionTable:table atBufferIndex:2];
                    if (bidirectional)
                        [encoder dispatchThreads:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:group];
                    else
                        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:group];
                    [encoder endEncoding];
                    if (bidirectional && std::getenv("LUCENT_METAL_PROFILE")) {
                        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                            if (done.status != MTLCommandBufferStatusCompleted) return;
                            std::fprintf(stderr, "[metal-profile] bdpt-command %.6f ms\n",
                                         (done.GPUEndTime - done.GPUStartTime) * 1000.0);
                        }];
                    }
                    const size_t full_budget = groups == budget / tile_work ? budget : 0;
                    if (auto ok = pending.enqueue(command, full_budget); !ok) return std::unexpected(ok.error());
                }
                start += groups;
            }
            params.sample_offset += params.sample_batch;
        }
        if (auto ok = pending.finish(); !ok) return std::unexpected(ok.error());
        if (bidirectional) {
            // Collapse camera sums and lens splats into a radiance film before
            // the hard sweep reuses the atomic buffer and adds its own radiance.
            const auto* sp = static_cast<const float*>(splats.contents);
            auto* pixels = static_cast<lu_float4*>(output[0].contents);
            const float scale = 1.0f / float(spp);
            for (size_t i = 0; i < count; ++i) {
                const Color3f lens{sp[3 * i], sp[3 * i + 1], sp[3 * i + 2]};
                pixels[i] = to_gpu4((from_gpu_color(pixels[i]) + lens) * scale);
            }
        }
        params = original;
        return {};
    };

    mmlt::NestedPlan plan;
    if (probe) {
        MetalMmlt sweep{queue, *pipeline, tables, s, cfg, output[0], nil, bind};
        std::vector<float> scores;
        if (auto sums = sweep.pilot(PathFilter::NestedMmlt, sweep.depths, &scores); !sums)
            return std::unexpected(sums.error());
        plan = mmlt::nested_plan(cfg, scores);
        if (!plan.active()) {
            // No residual: use the original fast eye ABI, queues and math even after a pilot miss.
            pipeline = make_pipeline(device, flags, PipelineMode::Wavefront);
            if (!pipeline) return std::unexpected(pipeline.error());
            tables = {};
            if (auto ok = bind_tables(); !ok) return std::unexpected(ok.error());
        }
    }
    uint32_t aov_samples = cfg.spp;
    const AdaptiveEpochs epochs(plan.eye(cfg));
    if (cfg.sampler == SamplerKind::Sobol) {
        sobol::Tables data{};
        if (epochs.pages) {
            data.base = epochs.pages->base();
            data.refinement = epochs.pages->refinement();
            params.seed = data.base.seed;
            params.sobol_use_pages = 1;
        }
        if (cfg.sobol_blue_noise) data.mask = sobol::blue_mask();
        Buffer buffer = upload(device, std::span(&data, 1));
        if (!buffer) return failure("cannot allocate Sobol tables");
        [arguments setBuffer:buffer offset:0 atIndex:39];
        residents.push_back(buffer);
    }
    const bool adaptive_sampling = epochs.capacity != 0;
    // The host schedules refinement while the device continues updating eye moments.
    std::vector<uint32_t> refinement_spp(adaptive_sampling ? count : 0);
    Buffer adaptive_state = nil;
    AovBuffers result(w, h, cfg.output_aovs, unified);
    Buffer split = nil;
    auto resolve_split = [&](size_t i, uint32_t samples, float previous_share) {
        const auto& passes = static_cast<const GpuSplitAov*>(split.contents)[i];
        auto store = [&](Image& target, lu_float4 sum) {
            auto& pixel = target.pixels()[i];
            pixel = pixel * previous_share + (from_gpu_color(sum) / float(samples)) * (1 - previous_share);
        };
        for (size_t k = 0; k < LU_AOV_PASS_COUNT; ++k)
            store(result.split[k], passes.passes[k]);
    };
    const auto* beauty_raw = static_cast<const lu_float4*>(output[0].contents);
    if (unified) {
        const EyeForkPlan forks(plan.eye(cfg), s.materials);
        const bool can_fork = forks.glass || forks.film;
        const size_t capacity = mmlt::wavefront_capacity(std::max<size_t>(count, can_fork ? 3 : 1), plan.active());
        const size_t roots = forks.root_capacity(capacity);
        if (adaptive_sampling && flags[LocalLights] && vis::eligible(params.num_lights, params.local_light_cats)) {
            constexpr size_t grid = vis::cell_count * sizeof(GpuVisCell);
            const size_t bytes = grid + capacity * sizeof(uint32_t);
            if (bytes > 6u * 1024 * 1024) return failure("visibility grid and shadow queue exceed 6 MiB");
            vis_cells = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!vis_cells) return failure("cannot allocate visibility grid");
            std::memset(vis_cells.contents, 0, grid);
            [arguments setBuffer:vis_cells offset:0 atIndex:40];
        }
        // The film is shared across submissions. Tracked queue buffers obey the same command ordering.
        WaveBuffers q{};
        if (!q.allocate(device, capacity, flags, plan.active(), can_fork ? roots : 0))
            return failure("cannot allocate wavefront queues");
        // The disabled path binds the small unused auxiliary buffers, not full-frame split storage.
        q.guides = output[1];
        q.split = output[2];
        if (cfg.output_aovs) {
            if (count > device.maxBufferLength / sizeof(GpuSplitAov)) return failure("split AOV film too large");
            q.guides = [device newBufferWithLength:capacity * sizeof(WfGuide) options:MTLResourceStorageModePrivate];
            split = [device newBufferWithLength:count * sizeof(GpuSplitAov) options:MTLResourceStorageModeShared];
            if (!q.guides || !split) return failure("cannot allocate denoising AOVs");
            q.split = split;
        }
        adaptive_state =
            [device newBufferWithLength:(adaptive_sampling || cfg.output_aovs) ? count * sizeof(GpuAdaptiveState) : 16
                                options:MTLResourceStorageModeShared];
        Buffer active_pixels = [device newBufferWithLength:adaptive_sampling ? count * sizeof(uint32_t) : 16
                                                   options:MTLResourceStorageModeShared];
        if (!adaptive_state || !active_pixels) return failure("cannot allocate adaptive buffers");
        size_t active_count = count;
        auto* states = static_cast<GpuAdaptiveState*>(adaptive_state.contents);
        auto* active = static_cast<uint32_t*>(active_pixels.contents);
        const bool profile_gpu = std::getenv("LUCENT_METAL_PROFILE") != nullptr;
        if (profile_gpu) {
            std::fprintf(stderr, "[metal-profile] facet_planes=%zu facet_beams=%zu media=%d sss=%d trans=%d facet=%d\n",
                         s.facet_planes.size(), s.facet_beams.size(), int(flags[Media]), int(flags[SSS]),
                         int(flags[TransmissiveShadow]), int(flags[FacetBeams]));
            const char* knames[] = {"Intersect", "Shadow", "Route",     "Classify",    "SMS",   "Bernoulli",
                                    "Roots",     "M06",    "SerialM06", "FacetBeamsK", "Replay"};
            const Kernel ks[] = {
                Intersect,     Shadow,      ManifoldRoute,     ManifoldClassify, ManifoldSms,   ManifoldSmsBernoulli,
                ManifoldRoots, ManifoldM06, ManifoldM06Serial, FacetBeamsK,      ManifoldReplay};
            for (size_t ki = 0; ki < std::size(ks); ++ki) {
                auto st = pipeline->kernels[ks[ki]].state;
                if (st)
                    std::fprintf(stderr, "[kernel %s] maxThreads=%lu simdWidth=%lu\n", knames[ki],
                                 (unsigned long)st.maxTotalThreadsPerThreadgroup,
                                 (unsigned long)st.threadExecutionWidth);
            }
        }
        auto trace_epoch = [&]() -> Result<void> {
            // Refinement groups expensive pixels first; do not inherit the uniform epoch’s timing budget.
            TileQueue pending(std::min<size_t>(roots, 1u << 15), roots, 350, std::min<size_t>(roots, 1u << 15));
            for (params.sample_offset = 0; params.sample_offset < params.spp; ++params.sample_offset) {
                if (params.adaptive_epoch == LU_ADAPTIVE_REFINEMENT) {
                    while (active_count && refinement_spp[active[active_count - 1]] <= params.sample_offset)
                        --active_count;
                    if (!active_count) break;
                }
                params.fork_policy = forks.policy(params.sample_offset);
                for (size_t base = 0; base < active_count;) {
                    const size_t budget = pending.budget();
                    const size_t pixels = std::min(active_count - base, budget);
                    params.fork_stride = can_fork ? uint32_t(pixels) : 0u;
                    @autoreleasepool {
                        auto command = [queue commandBuffer];
                        auto clear = [command blitCommandEncoder];
                        if (!clear) return failure("cannot reset wavefront counters");
                        [clear fillBuffer:q.counters range:NSMakeRange(0, q.counters.length) value:0];
                        if (flags[TransmissiveShadow])
                            [clear fillBuffer:q.manifold_rad
                                        range:NSMakeRange(0, lu_slot_count(uint32_t(pixels), params.fork_stride) * 16)
                                        value:0];
                        [clear endEncoding];
                        if (profile_gpu && params.sample_offset == 0 && base == 0) {
                            if (auto ok = submit(command); !ok) return ok;
                            command = nil;
                        }
                        if (auto ok = encode_wave(queue, command, pending, bind, uint32_t(base), *pipeline, tables, q,
                                                  params, flags, pixels, adaptive_state, active_pixels);
                            !ok)
                            return ok;
                    }
                    base += pixels;
                }
            }
            return pending.finish();
        };
        params.spp = epochs.base;
        if (adaptive_sampling) params.adaptive_epoch = LU_ADAPTIVE_BASE;
        if (auto ok = trace_epoch(); !ok) return std::unexpected(ok.error());
        if (adaptive_sampling) {
            if (vis_cells) vis::freeze(static_cast<GpuVisCell*>(vis_cells.contents), params.local_light_cats);
            // Freeze every count before restarting the sampler. A descending list lets all
            // refinement waves consume prefixes without further CPU/GPU synchronization.
            const auto* passes = static_cast<const GpuSplitAov*>(split.contents);
            constexpr auto side = AdaptiveEpochs::tile_size;
            size_t start = 0;
            for (uint32_t y = 0; y < h; y += side) {
                for (uint32_t x = 0; x < w; x += side) {
                    std::array<AdaptiveEpochs::Pilot, AdaptiveEpochs::tile_area> tile;
                    size_t size = 0;
                    for (uint32_t dy = 0; dy < std::min(side, h - y); ++dy) {
                        for (uint32_t dx = 0; dx < std::min(side, w - x); ++dx) {
                            const auto i = (y + dy) * w + x + dx;
                            result.beauty.pixels()[i] = from_gpu_color(beauty_raw[i]) / float(epochs.base);
                            if (cfg.output_aovs) resolve_split(i, epochs.base, 0);
                            const float hits = cfg.output_aovs ? passes[i].first_albedo.w : 0;
                            tile[size] = {states[i], result.hard_share(i), hits > 0 && hits < epochs.base};
                            active[start + size++] = i;
                        }
                    }
                    const auto counts = epochs.refinement_tile({tile.data(), size}, cfg.adaptive_threshold);
                    for (size_t j = 0; j < size; ++j)
                        refinement_spp[active[start + j]] = counts[j];
                    start += size;
                }
            }
            std::stable_sort(active, active + count,
                             [&](uint32_t a, uint32_t b) { return refinement_spp[a] > refinement_spp[b]; });
            params.seed = epochs.seed;
            params.spp = epochs.capacity;
            params.adaptive_epoch = LU_ADAPTIVE_REFINEMENT;
            if (auto ok = trace_epoch(); !ok) return std::unexpected(ok.error());
        }
    } else if (is_mmlt || is_hybrid) {
        const bool heavy_paths = flags[Media] || flags[ProceduralHair] || flags[RealisticLens] || flags[Sdf];
        MetalMmlt sweep{queue, *pipeline, tables, s, cfg, output[0], splats, bind, heavy_paths};
        if (is_hybrid) {
            auto split = sweep.render_hybrid_metal(render_tiles);
            if (!split) return std::unexpected(split.error());
            if (stats) *stats = *split;
            aov_samples = split->spp_smooth;
        } else {
            // Only the standalone MMLT pass needs a separate primary-ray AOV pass.
            aov_samples = 1;
            if (cfg.output_aovs) {
                if (auto ok = render_tiles(IntegratorKind::Albedo, 1); !ok) return std::unexpected(ok.error());
            }
            if (auto ok = sweep.render_mmlt(); !ok) return std::unexpected(ok.error());
        }
    } else if (auto ok = render_tiles(cfg.integrator, cfg.spp); !ok) {
        return std::unexpected(ok.error());
    }
    if (unified) {
        const auto* states = static_cast<const GpuAdaptiveState*>(adaptive_state.contents);
        uint64_t total_samples = 0;
        const auto* albedo_raw = static_cast<const lu_float4*>(output[1].contents);
        const auto* normal_raw = static_cast<const lu_float4*>(output[2].contents);
        for (size_t i = 0; i < count; ++i) {
            auto& beauty = result.beauty.pixels()[i];
            const uint32_t refinement = adaptive_sampling ? refinement_spp[i] : 0;
            const float n = float(epochs.base + refinement);
            total_samples += epochs.base + refinement;
            if (adaptive_sampling) {
                const auto fresh = from_gpu_color(beauty_raw[i]) / float(refinement);
                beauty = beauty * epochs.base_share + fresh * (1 - epochs.base_share);
            } else {
                beauty = from_gpu_color(beauty_raw[i]) / n;
            }
            if (cfg.output_aovs) {
                resolve_split(i, adaptive_sampling ? refinement : epochs.base,
                              adaptive_sampling ? epochs.base_share : 0);
                const auto& passes = static_cast<const GpuSplitAov*>(split.contents)[i];
                result.resolve_guides(i, passes.first_albedo.w, from_gpu_color(albedo_raw[i]),
                                      from_gpu_color(normal_raw[i]), from_gpu_color(passes.first_albedo),
                                      from_gpu_color(passes.first_normal),
                                      {passes.passes[LU_AOV_PASS_DIFFUSE].w, passes.passes[LU_AOV_PASS_EMISSION].w},
                                      passes.first_normal.w / n);
                result.rse.pixels()[i] = Color3f(epochs.luminance_rse(states[i], beauty.luminance()));
            }
        }
        if (plan.active()) {
            // The eye epochs are already resolved into result, including per-pixel counts.
            // Reuse the GPU film for normalized global splats; guides and moments stay camera-only.
            splats = [device newBufferWithLength:count * 3 * sizeof(float) options:MTLResourceStorageModeShared];
            if (!splats) return failure("cannot allocate nested transport splats");
            std::memset(splats.contents, 0, splats.length);
            params.sample_offset = 0;
            params.adaptive_epoch = LU_UNIFORM;
            params.sobol_use_pages = 0;
            params.output_aovs = 0;
            params.max_depth = std::min(cfg.max_depth, mmlt::max_depths);
            params.seed = mmlt::bdpt_seed(cfg);
            params.path_filter = uint32_t(PathFilter::NestedBdpt);
            params.nested_b_tilde = plan.split.b_tilde;
            if (auto ok = render_tiles(IntegratorKind::BDPT, plan.split.spp_bdpt); !ok)
                return std::unexpected(ok.error());
            params.seed = cfg.seed;
            MetalMmlt sweep{queue, *pipeline, tables, s, cfg, output[0], splats, bind};
            if (auto ok = sweep.accumulate(plan.split.spp_mmlt, PathFilter::NestedMmlt, plan.masses); !ok)
                return std::unexpected(ok.error());
            for (size_t i = 0; i < count; ++i) {
                const auto residual = from_gpu_color(beauty_raw[i]);
                result.beauty.pixels()[i] += residual;
                if (result.has_split_aovs()) result.caustic().pixels()[i] += residual;
            }
        }
        if (stats) {
            *stats = plan.split;
            stats->total_samples = total_samples;
            stats->avg_spp = double(total_samples) / double(count);
        }
    } else {
        auto resolve = [&](Image& image, Buffer buffer, uint32_t samples, bool use_w, bool normalize_vec) {
            const auto* pixels = static_cast<const std::byte*>(buffer.contents);
            for (size_t i = 0; i < image.pixel_count(); ++i) {
                lu_float4 sum;
                std::memcpy(&sum, pixels + i * sizeof(sum), sizeof(sum));
                const float denom = use_w && sum.w > 0.0f ? sum.w : float(samples);
                if (normalize_vec) {
                    Vec3f nrm = Vec3f{sum.x, sum.y, sum.z} / denom;
                    const float len = length(nrm);
                    if (len > 1e-4f) nrm /= len;
                    image.pixels()[i] = {nrm.x, nrm.y, nrm.z};
                } else {
                    image.pixels()[i] = from_gpu_color(sum) / denom;
                }
            }
        };
        resolve(result.beauty, output[0], is_mmlt || is_bdpt ? 1u : cfg.spp, false, false);
        if (cfg.output_aovs) {
            resolve(result.albedo, output[1], aov_samples, true, false);
            resolve(result.normal, output[2], aov_samples, true, true);
        }
    }
    return result;
}

} // namespace

Result<AovBuffers> render_metal(const CompiledScene& scene, const RenderConfig& config, AdaptiveStats* stats) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device.supportsRaytracing || !device.supportsFunctionPointers)
            return failure("ray tracing and function pointer support required");
        RenderConfig cfg = config;
        if (cfg.integrator == IntegratorKind::Hybrid) {
            cfg.sampler = SamplerKind::Halton;
            cfg.path_filter = PathFilter::All;
            cfg.firefly_clamp = 0;
            if (!mmlt::can_split(scene, cfg.max_depth)) {
                cfg.integrator = IntegratorKind::BDPT;
                if (stats) *stats = {cfg.spp, 0};
            }
        }
        return dispatch(device, scene, cfg, stats);
    }
}

} // namespace lucent
