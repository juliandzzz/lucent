#include <lucent/cuda/cuda_backend.hpp>
#include <lucent/metal/metal_backend.hpp>
#include <lucent/postprocess/postprocess.hpp>
#include <lucent/render/integrator.hpp>
#include <lucent/scene/mmlt.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace lucent;
using Clock = std::chrono::steady_clock;

void print_help() {
    fmt::print(R"(Usage: lucent <scene.json> [options]

  -o, --output <path>       Render to .png, .exr or .hdr (default: render.png)
  --backend <auto|metal|cuda|cpu>  Auto prefers Metal, then CUDA, then CPU
  --integrator <name>       {}
  --no-unified-bdpt         Force eye-only adaptive transport (skip the bidirectional pilot)
  --sampler <name>          halton, sobol, stratified, independent
  --no-sobol-blue-noise     Disable the camera screen mask
  --spp <N>                 Samples per pixel
  --adaptive-threshold <T>  Per-pixel relative error target (0: disabled; --spp is the cap)
  --adaptive-min-spp <N>    Minimum samples in the uniform base epoch (>= 4, default: 32)
  --adaptive-interval <N>   Round base SPP up to this multiple (>= 1, default: 16)
  --depth <N>               Maximum path depth
  --width <W> --height <H>  Override scene resolution
  --seed <S>                Random seed
  --threads <N>             CPU worker count (0: automatic)
  --firefly <F>             Firefly clamp (0: disabled)
  --denoise | --no-denoise  Enable or disable OpenImageDenoise
  --denoise-blend <B>       Base HDR filter strength (0: bypass, 1: full base strength)
  --no-denoise-split        Denoise beauty instead of separate light passes
  --no-denoise-demodulate   Disable diffuse and caustic albedo demodulation
  --no-denoise-firefly-guard  Disable the denoiser firefly guard
  --denoise-specular-blend <B>  Specular blend multiplier (0 to 1, default: 1.0)
  --denoise-caustic-blend <B>   Caustic blend multiplier (0 to 1, default: 1.0)
  --no-denoise-rse-adaptive     Use fixed blend weights for all filtered passes
  --max-memory-mb <N>       OIDN memory budget in MB (0: default)
  --input-scale <S>         OIDN HDR input scale (0: follow exposure)
  --tonemap <name>          aces, reinhard, agx, uncharted2, none
  --exposure <EV>           Exposure in stops
  --bloom                   Enable bloom
  --bloom-threshold <T>     Bloom luminance threshold
  --bloom-intensity <I>     Bloom strength
  --vignette <V>            Corner darkening (0 to 1)
  --ca <C>                  Radial chromatic aberration (fractional shift)
  --save-exr <path>         Save the raw linear HDR render before postprocessing
  --save-aovs <prefix>      Save guides, available split passes and RSE as EXRs
  --info                    Show device information and exit
  -h, --help                Show this help and exit
)",
               fmt::join(integrator_kinds | std::views::keys, ", "));
}

void print_info() {
    const auto gpu = get_metal_device_info();
    fmt::print("Metal: {}\n", gpu.available ? gpu.device_name : "unavailable");
    if (gpu.available) {
        fmt::print("  Ray tracing: {} | Unified memory: {} | Recommended working set: {} MB\n", gpu.supports_raytracing,
                   gpu.has_unified_memory, gpu.recommended_working_set_mb);
    }
    const auto cuda = get_cuda_device_info();
    fmt::print("CUDA: {}\n", cuda.available ? cuda.device_name : "unavailable");
    if (cuda.available) {
        fmt::print("  VRAM: {} MiB | SMs: {} | Compute capability: {}.{}\n", cuda.vram_mb, cuda.sm_count, cuda.major,
                   cuda.minor);
    }
    fmt::print("OIDN: {}\nCPU threads: {}\n", is_oidn_available() ? "enabled" : "unavailable",
               std::max(1u, std::thread::hardware_concurrency()));
}

enum class Backend { Metal, Cuda, Cpu };

std::string_view backend_name(Backend backend) {
    switch (backend) {
    case Backend::Metal:
        return "Metal";
    case Backend::Cuda:
        return "CUDA";
    case Backend::Cpu:
        return "CPU";
    }
    std::unreachable();
}

struct Options {
    RenderConfig render;
    PostProcessConfig post;
    Backend backend = Backend::Cpu;
    std::filesystem::path output = "render.png";
    std::filesystem::path exr;
    std::string aov_prefix;
};

template <std::integral T> bool number(std::string_view text, T& value) {
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool number(const char* text, float& value) {
    char* end = nullptr;
    errno = 0;
    value = std::strtof(text, &end);
    return end != text && *end == 0 && errno != ERANGE && std::isfinite(value);
}

bool blend_value(const char* text, float& value) { return number(text, value) && value >= 0 && value <= 1; }

Result<Options> parse_options(CompiledScene& scene, std::span<char*> args) {
    Options options;
    std::string_view backend = "auto";
    auto& render = options.render;
    auto& post = options.post;
    render.integrator = parse_integrator_kind(scene.default_integrator);
    render.sampler = parse_sampler_kind(scene.default_sampler);
    render.spp = scene.default_spp;
    render.adaptive_threshold = scene.default_adaptive_threshold;
    render.adaptive_min_spp = scene.default_adaptive_min_spp;
    render.adaptive_check_interval = scene.default_adaptive_check_interval;
    render.max_depth = scene.default_max_depth;
    render.firefly_clamp = scene.default_firefly_clamp;
    render.mlt_chains = scene.default_mlt_chains;
    render.mlt_bootstrap = scene.default_mlt_bootstrap;
    render.mlt_large_step_prob = scene.default_mlt_large_step_prob;
    post.tonemap = parse_tonemap_operator(scene.default_tonemap);
    post.exposure = scene.default_exposure;
    post.denoise = scene.default_denoise;
    post.denoise_blend = scene.default_denoise_blend;
    post.denoise_split_aovs = scene.default_denoise_split_aovs;
    post.denoise_demodulate = scene.default_denoise_demodulate;
    post.denoise_firefly_guard = scene.default_denoise_firefly_guard;
    post.denoise_specular_blend = scene.default_denoise_specular_blend;
    post.denoise_caustic_blend = scene.default_denoise_caustic_blend;
    post.denoise_rse_adaptive = scene.default_denoise_rse_adaptive;
    post.max_memory_mb = scene.default_max_memory_mb;
    post.input_scale = scene.default_input_scale;
    post.bloom = scene.default_bloom;
    post.bloom_threshold = scene.default_bloom_threshold;
    post.bloom_intensity = scene.default_bloom_intensity;
    post.vignette = scene.default_vignette;
    post.chromatic_aberration = scene.default_chromatic_aberration;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string_view key = args[i];
        if (key == "--no-sobol-blue-noise") {
            render.sobol_blue_noise = false;
            continue;
        }
        if (key == "--no-unified-bdpt") {
            render.unified_bidirectional = false;
            continue;
        }
        if (key == "--denoise" || key == "--no-denoise") {
            post.denoise = key == "--denoise";
            continue;
        }
        if (key == "--no-denoise-split") {
            post.denoise_split_aovs = false;
            continue;
        }
        if (key == "--no-denoise-demodulate") {
            post.denoise_demodulate = false;
            continue;
        }
        if (key == "--no-denoise-rse-adaptive") {
            post.denoise_rse_adaptive = false;
            continue;
        }
        if (key == "--no-denoise-firefly-guard") {
            post.denoise_firefly_guard = false;
            continue;
        }
        if (key == "--bloom") {
            post.bloom = true;
            continue;
        }
        if (++i == args.size() || !*args[i] || std::string_view(args[i]).starts_with("--")) {
            return std::unexpected(fmt::format("Expected a value for {}", key));
        }
        const char* text = args[i];
        const std::string_view value = text;
        bool valid = true;
        if (key == "-o" || key == "--output")
            options.output = value;
        else if (key == "--save-exr")
            options.exr = value;
        else if (key == "--save-aovs")
            options.aov_prefix = value;
        else if (key == "--backend") {
            valid = value == "auto" || value == "metal" || value == "cuda" || value == "cpu";
            backend = value;
        } else if (key == "--integrator") {
            const auto kind = try_parse_integrator_kind(value);
            valid = kind.has_value();
            if (kind) render.integrator = *kind;
        } else if (key == "--sampler") {
            const auto kind = try_parse_sampler_kind(value);
            valid = kind.has_value();
            if (kind) render.sampler = *kind;
        } else if (key == "--tonemap") {
            post.tonemap = parse_tonemap_operator(value);
            valid = post.tonemap != ToneMapOperator::ACES ||
                    std::ranges::equal(value, std::string_view("aces"),
                                       [](unsigned char a, char b) { return std::tolower(a) == b; });
        } else if (key == "--spp")
            valid = number(text, render.spp) && render.spp > 0;
        else if (key == "--adaptive-threshold")
            valid = number(text, render.adaptive_threshold) && render.adaptive_threshold >= 0;
        else if (key == "--adaptive-min-spp")
            valid = number(text, render.adaptive_min_spp) && render.adaptive_min_spp >= 4;
        else if (key == "--adaptive-interval")
            valid = number(text, render.adaptive_check_interval) && render.adaptive_check_interval >= 1;
        else if (key == "--depth")
            valid = number(text, render.max_depth) && render.max_depth > 0;
        else if (key == "--width")
            valid = number(text, scene.camera.width) && scene.camera.width > 0;
        else if (key == "--height")
            valid = number(text, scene.camera.height) && scene.camera.height > 0;
        else if (key == "--threads")
            valid = number(text, render.num_threads);
        else if (key == "--seed")
            valid = number(text, render.seed);
        else if (key == "--firefly")
            valid = number(text, render.firefly_clamp) && render.firefly_clamp >= 0;
        else if (key == "--exposure")
            valid = number(text, post.exposure) && std::isfinite(std::exp2(post.exposure));
        else if (key == "--denoise-blend")
            valid = blend_value(text, post.denoise_blend);
        else if (key == "--denoise-specular-blend")
            valid = blend_value(text, post.denoise_specular_blend);
        else if (key == "--denoise-caustic-blend")
            valid = blend_value(text, post.denoise_caustic_blend);
        else if (key == "--max-memory-mb")
            valid = number(text, post.max_memory_mb) && post.max_memory_mb >= 0;
        else if (key == "--input-scale")
            valid = number(text, post.input_scale) && post.input_scale >= 0;
        else if (key == "--bloom-threshold")
            valid = number(text, post.bloom_threshold) && post.bloom_threshold >= 0;
        else if (key == "--bloom-intensity")
            valid = number(text, post.bloom_intensity) && post.bloom_intensity >= 0;
        else if (key == "--vignette")
            valid = number(text, post.vignette) && post.vignette >= 0 && post.vignette <= 1;
        else if (key == "--ca")
            valid = number(text, post.chromatic_aberration);
        else
            return std::unexpected(fmt::format("Unknown option: {}", key));
        if (!valid) return std::unexpected(fmt::format("Invalid value for {}: {}", key, value));
    }

    auto extension = options.output.extension().string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return std::tolower(c); });
    if (extension != ".png" && extension != ".exr" && extension != ".hdr") {
        return std::unexpected("Output must be a .png, .exr or .hdr file");
    }
    if (options.exr == options.output) return std::unexpected("Use different paths for --save-exr and --output");
    const auto pixels = uint64_t{scene.camera.width} * scene.camera.height;
    if (!pixels || pixels > std::numeric_limits<int>::max()) return std::unexpected("Invalid image dimensions");

    if (backend == "metal" || (backend == "auto" && is_metal_available()))
        options.backend = Backend::Metal;
    else if (backend == "cuda" || (backend == "auto" && is_cuda_available()))
        options.backend = Backend::Cuda;
    if (options.backend != Backend::Cpu && render.integrator == IntegratorKind::BvhCost) {
        fmt::print(stderr, "Notice: {} is CPU-only; using CPU instead of {}.\n",
                   integrator_kind_name(render.integrator), backend_name(options.backend));
        options.backend = Backend::Cpu;
    }
    render.output_aovs = (post.denoise && post.denoise_blend > 0.0f) || !options.aov_prefix.empty();
    post.oidn_prefer_metal = options.backend == Backend::Metal;
    post.oidn_prefer_cuda = options.backend == Backend::Cuda;
    return options;
}

Result<void> save_linear(const AovBuffers& aovs, const Options& options) {
    if (!options.exr.empty()) {
        if (auto saved = aovs.beauty.save_exr(options.exr); !saved) return saved;
        fmt::print("Linear HDR: {}\n", options.exr.string());
    }
    if (!options.aov_prefix.empty()) {
        if (auto saved = aovs.albedo.save_exr(options.aov_prefix + "_albedo.exr"); !saved) return saved;
        if (auto saved = aovs.normal.save_exr(options.aov_prefix + "_normal.exr"); !saved) return saved;
        fmt::print("AOVs: {0}_albedo.exr, {0}_normal.exr\n", options.aov_prefix);
        if (aovs.has_split_aovs()) {
            struct Pass {
                std::string_view name;
                const Image& image;
            };
            const Pass passes[] = {
                {"first_albedo", aovs.first_albedo},
                {"first_normal", aovs.first_normal},
                {"diffuse", aovs.diffuse},
                {"caustic", aovs.caustic},
                {"transmission", aovs.transmission},
                {"specular", aovs.specular},
                {"volume", aovs.volume},
                {"emission", aovs.emission},
                {"rse", aovs.rse},
            };
            for (const auto& [name, image] : passes) {
                if (image.width() != aovs.beauty.width() || image.height() != aovs.beauty.height()) continue;
                const auto path = fmt::format("{}_{}.exr", options.aov_prefix, name);
                if (auto saved = image.save_exr(path); !saved) return saved;
                fmt::print("AOV: {}\n", path);
            }
        }
    }
    return {};
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string integrator_summary(const CompiledScene& scene, const Options& options, const AdaptiveStats& stats) {
    const auto& config = options.render;
    const auto name = integrator_kind_name(config.integrator);
    if (config.integrator != IntegratorKind::Adaptive) return std::string(name);

    const auto materials = scene_material_features(scene);
    std::vector<std::string_view> active;
    if (options.backend != Backend::Cpu) active.push_back("wavefront");
    const auto transport_tags = active.size();
    if (scene_has_media(scene)) active.push_back("media");
    if (materials.sss) active.push_back("sss");
    if (scene.has_spectral_features || materials.wave_optics) active.push_back("spectral");
    if (scene.has_thin_glass) active.push_back("thin-glass");
    if (scene.has_refractive_casters) active.push_back("sms");
    if (scene.has_facet_beams) active.push_back("facet-beams");
    if (materials.fabric) active.push_back("fabric");
    if (materials.wave_optics) active.push_back("wave-optics");
    if (materials.micrograin) active.push_back("micrograin");
    if (materials.hair) active.push_back("hair");
    if (scene_has_local_lights(scene)) active.push_back("local-lights");
    if (active.size() == transport_tags) active.push_back("surface");
    if (config.adaptive_threshold > 0) active.push_back("per-pixel");
    if (stats.spp_bdpt) active.push_back("nested-bdpt");
    if (stats.spp_mmlt) active.push_back("soft-mmlt");
    return fmt::format("{} [{}]", name, fmt::join(active, ", "));
}

Result<void> run(std::span<char*> args) {
    auto scene = load_scene_file(args.front());
    if (!scene) return std::unexpected(scene.error());
    auto options = parse_options(*scene, args.subspan(1));
    if (!options) return std::unexpected(options.error());
    const auto& config = options->render;
    const auto w = scene->camera.width, h = scene->camera.height;
    fmt::print("Scene: {} instances, {} triangles, {} lights, {} media\n", scene->instances.size(),
               scene->triangles.size(), scene->lights.size(), scene->media.size());
    AdaptiveStats stats{};
    const bool split = config.integrator == IntegratorKind::Hybrid;
    const bool per_pixel = config.integrator == IntegratorKind::Adaptive && config.adaptive_threshold > 0;
    auto* report = split || config.integrator == IntegratorKind::Adaptive ? &stats : nullptr;
    const auto start = Clock::now();
    auto aovs = [&]() -> Result<AovBuffers> {
        switch (options->backend) {
        case Backend::Metal:
            return render_metal(*scene, config, report);
        case Backend::Cuda:
            return render_cuda(*scene, config, report);
        case Backend::Cpu:
            return render_cpu(AccelScene(*scene), config, report);
        }
        std::unreachable();
    }();
    if (!aovs) return std::unexpected(aovs.error());
    const double ms = elapsed_ms(start);
    fmt::print("{} | {} | {}x{} | {} SPP\n", backend_name(options->backend),
               integrator_summary(*scene, *options, stats), w, h, config.spp);
    const auto eye_spp = config.spp - stats.spp_bdpt - stats.spp_mmlt;
    if (stats.spp_bdpt)
        fmt::print("Nested: eye {} SPP, BDPT {} SPP, soft MMLT {} SPP | pilot b_tilde {:.6g}\n", eye_spp,
                   stats.spp_bdpt, stats.spp_mmlt, stats.b_tilde);
    if (split && !stats.spp_hard) {
        fmt::print("Hybrid: {} SPP unfiltered BDPT, 0 SPP hard MMLT\n", stats.spp_smooth);
    } else if (split) {
        fmt::print("Hybrid: smooth {} SPP, hard {} SPP | bootstrap energy: smooth {:.6g}, hard {:.6g}\n",
                   stats.spp_smooth, stats.spp_hard, stats.smooth_energy, stats.hard_energy);
    }
    double samples = double(w) * h * config.spp;
    if (per_pixel && stats.total_samples > 0) {
        samples = double(stats.total_samples) + double(w) * h * (stats.spp_bdpt + stats.spp_mmlt);
        fmt::print("Adaptive sampling: avg {:.1f} / {} SPP ({:.1f}% samples saved)\n", stats.avg_spp, eye_spp,
                   100 * (1 - stats.avg_spp / eye_spp));
    }
    fmt::print("Render: {:.2f} ms ({:.3f} Msamples/sec)\n", ms, ms > 0 ? samples / (ms * 1000) : 0);
    if (auto saved = save_linear(*aovs, *options); !saved) return saved;

    const auto post_start = Clock::now();
    auto output = run_postprocess(*aovs, options->post);
    if (!output) return std::unexpected(output.error());
    fmt::print("Postprocess: {:.2f} ms\n", elapsed_ms(post_start));
    if (auto saved = output->save(options->output); !saved) return saved;
    fmt::print("Output: {}\n", options->output.string());
    return {};
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) {
        print_help();
        return 1;
    }
    std::span args(argv + 1, static_cast<size_t>(argc - 1));
    for (std::string_view arg : args) {
        if (arg == "--help" || arg == "-h") {
            print_help();
            return 0;
        }
        if (arg == "--info") {
            print_info();
            return 0;
        }
    }
    if (auto result = run(args); !result) {
        fmt::print(stderr, "Error: {}\n", result.error());
        return 1;
    }
    return 0;
} catch (const std::exception& e) {
    fmt::print(stderr, "Error: {}\n", e.what());
    return 1;
}
