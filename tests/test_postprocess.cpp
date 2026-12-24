#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/core/sampler.hpp>
#include <lucent/postprocess/postprocess.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

using Catch::Approx;
using namespace lucent;

TEST_CASE("Tonemap names are case-insensitive", "[postprocess]") {
    REQUIRE(parse_tonemap_operator("None") == ToneMapOperator::None);
    REQUIRE(parse_tonemap_operator("REINHARD") == ToneMapOperator::Reinhard);
    REQUIRE(parse_tonemap_operator("ACES") == ToneMapOperator::ACES);
    REQUIRE(parse_tonemap_operator("AgX") == ToneMapOperator::AgX);
    REQUIRE(parse_tonemap_operator("Uncharted2") == ToneMapOperator::Uncharted2);
}

TEST_CASE("Reinhard is per-channel and exposure is in stops", "[postprocess]") {
    Image input(1, 1, {1.0f, 3.0f, -1.0f});
    const auto mapped = apply_tonemap(input, ToneMapOperator::Reinhard);
    REQUIRE(mapped.at(0, 0).r == 0.5f);
    REQUIRE(mapped.at(0, 0).g == 0.75f);
    REQUIRE(mapped.at(0, 0).b == 0.0f);
    const auto exposed = apply_tonemap(input, ToneMapOperator::None, 1.0f);
    REQUIRE(exposed.at(0, 0).r == 2.0f);
    REQUIRE(exposed.at(0, 0).g == 6.0f);
    REQUIRE(exposed.at(0, 0).b == 0.0f);
    const auto combined = apply_tonemap(input, ToneMapOperator::Reinhard, 1.0f);
    REQUIRE(combined.at(0, 0).r == Approx(2.0f / 3.0f));
}

TEST_CASE("Filmic curves compress a neutral HDR ramp monotonically", "[postprocess]") {
    Image ramp(65, 1);
    for (uint32_t x = 1; x < ramp.width(); ++x)
        ramp.at(x, 0) = Color3f(std::exp2(x * 0.5f - 18.0f));
    for (auto op : {ToneMapOperator::ACES, ToneMapOperator::AgX, ToneMapOperator::Uncharted2}) {
        CAPTURE(op);
        const auto mapped = apply_tonemap(ramp, op);
        Color3f previous;
        for (const auto& c : mapped.pixels()) {
            REQUIRE(c.is_finite());
            for (size_t i = 0; i < 3; ++i) {
                REQUIRE(c[i] >= previous[i]);
                REQUIRE(c[i] < 1.01f);
            }
            previous = c;
        }
        REQUIRE(previous.luminance() > 0.95f);
    }
    const auto aces = apply_tonemap(Image(1, 1, Color3f::white()), ToneMapOperator::ACES);
    REQUIRE(aces.at(0, 0).r == Approx(2.54f / 3.16f));
}

TEST_CASE("AgX desaturates clipped primary highlights", "[postprocess]") {
    const auto mapped = apply_tonemap(Image(1, 1, {1024.0f, 0.0f, 0.0f}), ToneMapOperator::AgX);
    const auto c = mapped.at(0, 0);
    REQUIRE(c.r > 0.95f);
    REQUIRE(c.g == Approx(c.r).margin(0.005f));
    REQUIRE(c.b == Approx(c.r).margin(0.005f));
}

TEST_CASE("Empty postprocessing inputs return an error", "[postprocess]") {
    REQUIRE_FALSE(run_postprocess(AovBuffers{}, PostProcessConfig{}));
    REQUIRE_FALSE(denoise_oidn(Image{}));
}

TEST_CASE("Bloom is separable, additive and limited to bright pixels", "[postprocess]") {
    Image input(13, 13, Color3f(0.1f));
    const auto dark = apply_bloom(input, 1.0f, 0.5f, 3);
    for (const auto& c : dark.pixels())
        REQUIRE(c.r == 0.1f);
    input.at(6, 6) = Color3f(10.0f);
    const auto bloom = apply_bloom(input, 1.0f, 0.5f, 3);
    REQUIRE(bloom.at(6, 6).r > 10.0f);
    REQUIRE(bloom.at(6, 7).r > 0.1f);
    REQUIRE(bloom.at(7, 7).r > 0.1f);
    REQUIRE(bloom.at(7, 6).r == Approx(bloom.at(6, 7).r));
    REQUIRE(bloom.at(6, 10).r == 0.1f);
}

TEST_CASE("Lens effects preserve the optical center and shift channels radially", "[postprocess]") {
    Image input(9, 9, Color3f::white());
    const auto vignette = apply_lens_fx(input, 0.8f, 0.0f);
    REQUIRE(vignette.at(4, 4).r == 1.0f);
    REQUIRE(vignette.at(0, 0).r == Approx(0.2f));
    REQUIRE(vignette.at(8, 8).r == vignette.at(0, 0).r);
    for (uint32_t x = 0; x < input.width(); ++x)
        input.at(x, 4) = Color3f(float(x));
    const auto shifted = apply_lens_fx(input, 0.0f, 0.5f);
    REQUIRE(shifted.at(4, 4).r == 4.0f);
    REQUIRE(shifted.at(6, 4).r == Approx(6.125f));
    REQUIRE(shifted.at(6, 4).g == 6.0f);
    REQUIRE(shifted.at(6, 4).b == Approx(5.875f));
}

TEST_CASE("Postprocess adds HDR bloom before tonemapping and vignettes afterwards", "[postprocess]") {
    AovBuffers aovs(9, 9, false);
    aovs.beauty.fill(Color3f(3.0f));
    PostProcessConfig config;
    config.tonemap = ToneMapOperator::Reinhard;
    config.bloom = true;
    config.bloom_intensity = 0.5f;
    config.vignette = 0.5f;
    const auto result = run_postprocess(aovs, config);
    REQUIRE(result.has_value());
    REQUIRE(result->at(4, 4).r == Approx(0.8f));
    REQUIRE(result->at(0, 0).r == Approx(0.4f));
    REQUIRE(aovs.beauty.at(0, 0).r == 3.0f);
}

static void check_oidn_noise(bool prefer_metal) {
    constexpr uint32_t size = 64;
    Image truth(size, size);
    AovBuffers aovs(size, size);
    PCG32 rng(42);
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const float u = float(x) / (size - 1), v = float(y) / (size - 1);
            const Color3f c{0.25f + u, 0.3f + v, 0.4f + 0.5f * (u + v)};
            truth.at(x, y) = c;
            aovs.beauty.at(x, y) =
                c + Color3f{rng.next_float(), rng.next_float(), rng.next_float()} * 0.4f - Color3f(0.2f);
            aovs.albedo.at(x, y) = c * 0.5f;
            aovs.normal.at(x, y) = {0.0f, 0.0f, 1.0f};
        }
    }
    if (!is_oidn_available()) {
        REQUIRE_FALSE(denoise_oidn(aovs.beauty));
        return;
    }
    auto mse = [&](const Image& image) {
        double error = 0;
        for (size_t i = 0; i < truth.pixel_count(); ++i) {
            const auto delta = truth.pixels()[i] - image.pixels()[i];
            error += (delta * delta).average();
        }
        return error / truth.pixel_count();
    };
    const double noisy_error = mse(aovs.beauty);
    for (bool use_aux : {true, false}) {
        CAPTURE(use_aux);
        PostProcessConfig config;
        config.denoise = true;
        config.denoise_use_aux = use_aux;
        config.oidn_prefer_metal = prefer_metal;
        config.tonemap = ToneMapOperator::None;
        const auto filtered = run_postprocess(aovs, config);
        if (!filtered) FAIL(filtered.error());
        REQUIRE(filtered->width() == size);
        REQUIRE(filtered->height() == size);
        REQUIRE(mse(*filtered) < noisy_error);
        if (use_aux) {
            PostProcessConfig half = config;
            half.denoise_blend = 0.5f;
            const auto blended = run_postprocess(aovs, half);
            REQUIRE(blended);
            for (size_t i = 0; i < blended->pixel_count(); ++i) {
                const Color3f expected = aovs.beauty.pixels()[i] * 0.5f + filtered->pixels()[i] * 0.5f;
                REQUIRE(blended->pixels()[i].r == Approx(expected.r).margin(1e-5f));
                REQUIRE(blended->pixels()[i].g == Approx(expected.g).margin(1e-5f));
                REQUIRE(blended->pixels()[i].b == Approx(expected.b).margin(1e-5f));
            }
            PostProcessConfig raw_only = config;
            raw_only.denoise_blend = 0.0f;
            const auto unblended = run_postprocess(aovs, raw_only);
            REQUIRE(unblended);
            REQUIRE(unblended->at(0, 0).r == Approx(aovs.beauty.at(0, 0).r));
        }
    }
}

TEST_CASE("OIDN reduces synthetic HDR noise with and without guides", "[postprocess][oidn]") {
    check_oidn_noise(false);
}

#if LUCENT_WITH_METAL
TEST_CASE("Metal-preferred OIDN reduces synthetic HDR noise with and without guides", "[postprocess][oidn][metal]") {
    check_oidn_noise(true);
}
#endif

TEST_CASE("Split OIDN retains one-pixel albedo contrast better than beauty filtering", "[postprocess][oidn]") {
    constexpr uint32_t size = 64;
    AovBuffers aovs(size, size, true, true);
    PCG32 rng(42);
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const Color3f a((x + y) % 2 ? 0.9f : 0.1f);
            aovs.albedo.at(x, y) = a;
            aovs.normal.at(x, y) = {0.0f, 0.0f, 1.0f};
            aovs.diffuse().at(x, y) = a * (0.8f + 0.4f * rng.next_float());
            aovs.beauty.at(x, y) = aovs.diffuse().at(x, y);
        }
    }
    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    config.denoise = true;
    config.denoise_demodulate = true;
    config.tonemap = ToneMapOperator::None;
    if (!is_oidn_available()) {
        REQUIRE_FALSE(denoise_oidn_pipeline(aovs, config));
        REQUIRE_FALSE(run_postprocess(aovs, config));
        config.denoise_blend = 0.0f;
        REQUIRE(run_postprocess(aovs, config));
        return;
    }
    const auto naive = denoise_oidn(aovs.beauty, nullptr, nullptr, false);
    if (!naive) FAIL(naive.error());
    const auto split = run_postprocess(aovs, config);
    if (!split) FAIL(split.error());
    auto contrast = [](const Image& image) {
        double sum = 0.0;
        for (uint32_t y = 8; y < size - 8; ++y) {
            for (uint32_t x = 8; x < size - 8; ++x)
                sum += ((x + y) % 2 ? 1.0 : -1.0) * image.at(x, y).luminance();
        }
        return 2.0 * sum / ((size - 16) * (size - 16));
    };
    REQUIRE(contrast(*split) > 0.6);
    REQUIRE(contrast(*split) > contrast(*naive) + 0.1);

    aovs.caustic() = aovs.diffuse();
    aovs.diffuse().fill(Color3f::black());
    config.denoise_caustic_blend = 1;
    const auto textured = denoise_oidn_pipeline(aovs, config);
    REQUIRE(textured);
    REQUIRE(contrast(*textured) > 0.6);
    std::fill(aovs.demod_weight.begin(), aovs.demod_weight.end(), 0.f);
    const auto unmodulated = denoise_oidn_pipeline(aovs, config);
    REQUIRE(unmodulated);
    REQUIRE(contrast(*unmodulated) == Approx(contrast(*naive)).margin(1e-5));
}

TEST_CASE("Split OIDN preserves isolated HDR emission exactly", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    AovBuffers aovs(32, 32, true, true);
    aovs.emission().at(16, 16) = {65536.0f, 32.0f, 0.125f};
    aovs.beauty = aovs.emission();
    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    const auto result = denoise_oidn_pipeline(aovs, config);
    if (!result) FAIL(result.error());
    for (size_t i = 0; i < result->pixel_count(); ++i) {
        for (size_t k = 0; k < 3; ++k)
            REQUIRE(result->pixels()[i][k] == aovs.emission().pixels()[i][k]);
    }
}

TEST_CASE("OIDN sanitizes guides, lobes and emission without changing raw samples", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    AovBuffers aovs(32, 32, true, true);
    aovs.albedo.fill({-1.0f, 0.5f, 2.0f});
    aovs.normal.fill({-3.0f, 4.0f, 0.0f});
    aovs.diffuse().fill({0.0f, 0.25f, 0.5f});
    aovs.specular().fill(Color3f(0.25f));
    aovs.albedo.at(1, 1) = {nan, inf, -inf};
    aovs.normal.at(2, 2) = {inf, nan, 0.0f};
    aovs.diffuse().at(3, 3) = {nan, -inf, -5.0f};
    aovs.specular().at(4, 4) = {inf, -1.0f, nan};
    aovs.emission().at(5, 5) = {-inf, nan, -2.0f};
    for (size_t i = 0; i < aovs.beauty.pixel_count(); ++i)
        aovs.beauty.pixels()[i] =
            aovs.diffuse().pixels()[i] + aovs.specular().pixels()[i] + aovs.emission().pixels()[i];

    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    config.denoise_blend = 0.5f;
    config.max_memory_mb = 512;
    config.input_scale = 1.0f;
    for (bool split : {false, true}) {
        CAPTURE(split);
        config.denoise_split_aovs = split;
        const auto result = denoise_oidn_pipeline(aovs, config);
        if (!result) FAIL(result.error());
        for (const auto& c : result->pixels()) {
            REQUIRE(c.is_finite());
            REQUIRE(std::min({c.r, c.g, c.b}) >= 0.0f);
        }
        REQUIRE(result->at(16, 16).luminance() > 0.25f);
    }
    REQUIRE(std::isnan(aovs.albedo.at(1, 1).r));
    REQUIRE(std::isinf(aovs.normal.at(2, 2).r));
    REQUIRE(std::isnan(aovs.diffuse().at(3, 3).r));
    REQUIRE(std::isinf(aovs.specular().at(4, 4).r));
}

TEST_CASE("Only diffuse and unsplit beauty guard isolated HDR spikes before blending", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    AovBuffers aovs(64, 64, true, true);
    aovs.diffuse().fill(Color3f(0.25f));
    aovs.diffuse().at(16, 16) = Color3f(100000.0f);
    aovs.diffuse().at(48, 48) = aovs.diffuse().at(49, 48) = Color3f(64.0f);
    aovs.beauty = aovs.diffuse();
    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    config.denoise_use_aux = false;
    config.denoise_demodulate = false;
    config.denoise_blend = 0.5f;
    for (bool split : {false, true}) {
        CAPTURE(split);
        config.denoise_split_aovs = split;
        const auto guarded = denoise_oidn_pipeline(aovs, config);
        if (!guarded) FAIL(guarded.error());
        for (uint32_t y = 15; y <= 17; ++y) {
            for (uint32_t x = 15; x <= 17; ++x)
                REQUIRE(guarded->at(x, y).luminance() < 2.0f);
        }
        REQUIRE(guarded->at(48, 48).r >= 32.0f);
        REQUIRE(guarded->at(49, 48).r >= 32.0f);
    }
    REQUIRE(aovs.diffuse().at(16, 16).r == 100000.0f);
    config.denoise_firefly_guard = false;
    const auto unguarded = denoise_oidn_pipeline(aovs, config);
    if (!unguarded) FAIL(unguarded.error());
    REQUIRE(unguarded->at(16, 16).r >= 50000.0f);
}

TEST_CASE("Split OIDN preserves sharp glints and caustics that diffuse guarding would reject", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    AovBuffers aovs(64, 64, true, true);
    aovs.albedo.fill(Color3f(1.0f));
    aovs.normal.fill({0.0f, 0.0f, 1.0f});
    aovs.first_albedo.fill(Color3f(0.5f));
    aovs.first_normal.fill({1.0f, 0.0f, 0.0f});
    aovs.diffuse().fill(Color3f(0.25f));
    aovs.specular().at(16, 16) = Color3f(128.0f);
    aovs.caustic().at(32, 32) = Color3f(128.0f);
    aovs.transmission().at(48, 48) = Color3f(128.0f);
    for (size_t i = 0; i < aovs.beauty.pixel_count(); ++i)
        aovs.beauty.pixels()[i] = aovs.diffuse().pixels()[i] + aovs.specular().pixels()[i] +
                                  aovs.caustic().pixels()[i] + aovs.transmission().pixels()[i];

    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    config.denoise_blend = 0.75f;
    config.denoise_specular_blend = 0.5f;
    config.denoise_caustic_blend = 0.25f;
    const auto split = denoise_oidn_pipeline(aovs, config);
    if (!split) FAIL(split.error());
    REQUIRE(split->at(16, 16).r >= 80.0f);
    REQUIRE(split->at(16, 16).r > 16.0f * split->at(17, 16).r);
    REQUIRE(split->at(32, 32).r >= 104.0f);
    REQUIRE(split->at(48, 48).r >= 32.0f);

    aovs.diffuse().at(32, 32) += aovs.caustic().at(32, 32);
    aovs.caustic().fill(Color3f::black());
    const auto mixed = denoise_oidn_pipeline(aovs, config);
    if (!mixed) FAIL(mixed.error());
    REQUIRE(split->at(32, 32).r > 16.0f * mixed->at(32, 32).r);

    config.denoise_blend = 0.0f;
    const auto raw = denoise_oidn_pipeline(aovs, config);
    if (!raw) FAIL(raw.error());
    REQUIRE(raw->at(32, 32).r == 128.25f);
}

TEST_CASE("Split OIDN adapts all filtered passes to valid per-pixel RSE", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    constexpr uint32_t size = 32;
    AovBuffers aovs(size, size, true, true);
    PCG32 rng(42);
    for (auto& pixel : aovs.beauty.pixels())
        pixel = Color3f(rng.next_float());
    const auto filtered = denoise_oidn(aovs.beauty, nullptr, nullptr, false);
    if (!filtered) FAIL(filtered.error());

    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    config.denoise_use_aux = false;
    config.denoise_blend = 0.8f;
    config.denoise_specular_blend = 0.6f;
    config.denoise_caustic_blend = 0.4f;
    config.denoise_subsurface_blend = 0.5f;
    config.denoise_demodulate = false;
    auto check_pass = [&](Image& pass, float multiplier, float intermediate) {
        CAPTURE(multiplier, intermediate);
        pass = aovs.beauty;
        const float weight = config.denoise_blend * multiplier;
        const float errors[] = {0.001f, intermediate, 0.3f, -1.0f, std::numeric_limits<float>::quiet_NaN()};
        constexpr float factors[] = {0.0f, 0.15625f, 1.0f, 1.0f, 1.0f};
        for (size_t i = 0; i < aovs.rse.pixel_count(); ++i)
            aovs.rse.pixels()[i].r = errors[i % 5];
        for (bool adaptive : {true, false}) {
            CAPTURE(adaptive);
            config.denoise_rse_adaptive = adaptive;
            const auto result = denoise_oidn_pipeline(aovs, config);
            if (!result) FAIL(result.error());
            for (size_t i = 0; i < result->pixel_count(); ++i) {
                const float factor = adaptive ? factors[i % 5] : 1.0f;
                const auto expected = lerp(aovs.beauty.pixels()[i], filtered->pixels()[i], weight * factor);
                REQUIRE(result->pixels()[i].r == Approx(expected.r).margin(1e-5f));
            }
        }
        pass.fill(Color3f::black());
    };
    check_pass(aovs.specular(), config.denoise_specular_blend, 0.085f);
    check_pass(aovs.caustic(), config.denoise_caustic_blend, 0.085f);
    check_pass(aovs.diffuse(), 1, 0.021f);
    check_pass(aovs.transmission(), 1, 0.021f);
    check_pass(aovs.subsurface(), config.denoise_subsurface_blend, 0.021f);
    check_pass(aovs.volume(), 1, 0.021f);
}

TEST_CASE("Split OIDN binds each pass to its own geometry or color only", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    AovBuffers aovs(32, 32, true, true);
    PCG32 rng(42);
    for (auto& pixel : aovs.beauty.pixels())
        pixel = Color3f(rng.next_float());
    aovs.albedo.fill(Color3f(0.5f));
    aovs.normal.fill({1.0f, 0.0f, 0.0f});
    for (uint32_t y = 0; y < 32; ++y) {
        for (uint32_t x = 0; x < 32; ++x) {
            aovs.first_albedo.at(x, y) = Color3f(x < 16 ? 0.1f : 0.9f);
            aovs.first_normal.at(x, y) = {0, y < 16 ? -1.f : 1.f, 0};
        }
    }
    aovs.rse = Image(1, 1, Color3f(0.0f)); // A malformed RSE image cannot disable filtering.
    PostProcessConfig config;
    config.oidn_prefer_metal = false;
    config.denoise_specular_blend = config.denoise_caustic_blend = 1;
    config.denoise_subsurface_blend = 1;
    config.denoise_demodulate = false;
    auto check_pass = [&](Image& pass, const Image* a, const Image* n) {
        pass = aovs.beauty;
        const auto result = denoise_oidn_pipeline(aovs, config);
        if (!result) FAIL(result.error());
        const auto expected = denoise_oidn(aovs.beauty, a, n, false);
        if (!expected) FAIL(expected.error());
        for (size_t i = 0; i < result->pixel_count(); ++i)
            REQUIRE(result->pixels()[i].r == Approx(expected->pixels()[i].r).margin(1e-5f));
        pass.fill(Color3f::black());
    };
    check_pass(aovs.specular(), &aovs.first_albedo, &aovs.first_normal);
    check_pass(aovs.transmission(), &aovs.albedo, &aovs.normal);
    check_pass(aovs.caustic(), nullptr, nullptr);
    check_pass(aovs.subsurface(), nullptr, nullptr);
    check_pass(aovs.volume(), nullptr, nullptr);
    aovs.first_albedo = Image{};
    check_pass(aovs.specular(), nullptr, nullptr);
}

TEST_CASE("OIDN follows exposure unless an explicit HDR scale is supplied", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    AovBuffers film(32, 32, false);
    PCG32 rng(42);
    for (auto& c : film.beauty.pixels())
        c = Color3f(rng.next_float() * 0.05f);
    PostProcessConfig cfg;
    cfg.oidn_prefer_metal = false;
    for (float ev : {2.85f, -16.0f, 16.0f}) {
        CAPTURE(ev);
        cfg.exposure = ev;
        cfg.input_scale = 0;
        const auto automatic = denoise_oidn_pipeline(film, cfg);
        REQUIRE(automatic);
        cfg.input_scale = std::exp2(std::clamp(ev, -12.0f, 12.0f));
        cfg.exposure = -1;
        const auto explicit_scale = denoise_oidn_pipeline(film, cfg);
        REQUIRE(explicit_scale);
        for (size_t i = 0; i < film.beauty.pixel_count(); ++i)
            REQUIRE(automatic->pixels()[i].r == Approx(explicit_scale->pixels()[i].r).margin(1e-6f));
    }
}

TEST_CASE("Diffuse demodulation interpolates the divisor once before filtering", "[postprocess][oidn]") {
    if (!is_oidn_available()) SKIP("OpenImageDenoise disabled");
    AovBuffers film(32, 32, true, true);
    Image signal(32, 32);
    PCG32 rng(42);
    film.albedo.fill(Color3f(0.2f));
    for (size_t i = 0; i < signal.pixel_count(); ++i) {
        signal.pixels()[i] = Color3f(rng.next_float());
        film.demod_weight[i] = 0.5f * float(i % 3);
        film.diffuse().pixels()[i] = signal.pixels()[i] * (1 - 0.8f * film.demod_weight[i]);
    }
    film.beauty = film.diffuse();
    PostProcessConfig cfg;
    cfg.oidn_prefer_metal = cfg.denoise_use_aux = false;
    cfg.denoise_demodulate = true;
    const auto result = denoise_oidn_pipeline(film, cfg);
    const auto reference = denoise_oidn(signal, nullptr, nullptr, false);
    REQUIRE(result);
    REQUIRE(reference);
    for (size_t i = 0; i < signal.pixel_count(); ++i) {
        const float expected = reference->pixels()[i].r * (1 - 0.8f * film.demod_weight[i]);
        REQUIRE(result->pixels()[i].r == Approx(expected).margin(1e-5f));
    }
}
