#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/render/bsdf.hpp>
#include <lucent/render/camera.hpp>
#include <lucent/render/integrator.hpp>
#include <lucent/scene/hwss.h>

#include <cmath>
#include <utility>

using Catch::Approx;
using namespace lucent;

namespace {

constexpr float nd = 2.417f, abbe = 55.3f;

Vec3f inside(float critical_nm) {
    const float s = 1 / cauchy_ior(nd, abbe, critical_nm);
    return {s, 0, -std::sqrt(1 - s * s)};
}

// Independent internal-incidence power reflectance in double precision.
double reflection(Vec3f wo, float wavelength) {
    const double n = cauchy_ior(nd, abbe, wavelength);
    const double c = -wo.z, sin2 = n * n * (1 - c * c);
    if (sin2 >= 1) return 1;
    const double z = std::sqrt(1 - sin2);
    const double s = (n * c - z) / (n * c + z), p = (c - n * z) / (c + n * z);
    return (s * s + p * p) / 2;
}

TEST_CASE("A common near-critical reflection keeps the full prefix until dispersive transmission", "[wave5-hwss]") {
    const Vec3f a = inside(488), b = inside(420);
    const HwssPacket initial{{0.85f, 4.f, 0.9f, 0.03f}, {1.2f, 0.3f, 0.5f, 1.9f}, true};
    constexpr Color3f tint{0.25f, 0.5f, 0.75f};
    const auto reflect = [&](float u, float v) { return hwss_delta::sample(initial, 400, a, tint, nd, abbe, u, v); };
    const auto first = reflect(0.5f, 0);
    REQUIRE_FALSE(first.transmitted);
    REQUIRE_FALSE(first.packet.collapsed());
    CHECK(first.lambda_nm == 400);
    CHECK(first.wi == Vec3f{-a.x, 0, a.z});
    CHECK(first.weight.r == 1);

    double r = 0, t = 0, total = 0;
    double score[4]{};
    Color3f reference;
    for (unsigned k = 0; k < 4; ++k) {
        const float nm = hwss_lambda(400, k);
        const double f = reflection(a, nm), tau = 1 - reflection(b, nm);
        const auto rgb = wavelength_to_rgb(nm);
        r += initial.pdf[k] * f;
        t += initial.pdf[k] * f * tau;
        score[k] = initial.w[k] * f * tau * rgb.luminance();
        total += score[k];
        const double n = cauchy_ior(nd, abbe, nm);
        reference += tint * rgb * float(initial.w[k] * f * tau * n * n / initial.sum_pdf());
    }
    REQUIRE(score[0] == 0); // The original hero is totally internally reflected at both interfaces.
    const auto exit = [&](float u, float v) {
        return hwss_delta::sample(first.packet, first.lambda_nm, b, tint, nd, abbe, u, v);
    };
    constexpr int count = 32768;
    int reflected = 0, transmitted = 0;
    for (int i = 0; i < count; ++i) {
        const float u = (i + 0.5f) / count;
        reflected += !reflect(u, 0).transmitted;
        transmitted += exit(u, 0).transmitted;
    }
    CHECK(double(reflected) / count == Approx(r / initial.sum_pdf()).margin(0.00005));
    CHECK(double(transmitted) / count == Approx(t / r).margin(0.00005));

    Color3f estimate;
    double cdf = 0, hero_cdf = 0;
    for (unsigned k = 0; k < 4; ++k) {
        const float nm = hwss_lambda(400, k);
        const double f = reflection(a, nm);
        const double hero_mass = initial.pdf[k] * f / r;
        CHECK(first.packet.pdf[k] / first.packet.sum_pdf() == Approx(hero_mass).epsilon(0.00005));
        CHECK(first.packet.w[k] / first.packet.sum_pdf() == Approx(initial.w[k] * f / r).epsilon(0.00005));
        const auto rotated = reflect(0.5f, float(hero_cdf + hero_mass / 2));
        CHECK(rotated.lambda_nm == nm);
        for (int c = 0; c < 3; ++c)
            CHECK(rotated.packet.rgb(nm)[c] == Approx(first.packet.rgb(400)[c]).margin(1e-5));
        hero_cdf += hero_mass;
        if (!score[k]) continue;
        const double pi = score[k] / total;
        const auto s = exit(0, float(cdf + pi / 2));
        REQUIRE(s.transmitted);
        REQUIRE(s.lambda_nm == nm);
        REQUIRE(s.packet.collapsed());
        CHECK(s.packet.pdf[0] == 1);
        CHECK(s.eta == Approx(1 / cauchy_ior(nd, abbe, nm)));
        CHECK(s.wi.x == Approx(-b.x / s.eta));
        CHECK(s.wi.z > 0);
        CHECK(length(s.wi) == Approx(1));
        CHECK(s.weight.g == Approx(tint.g / sqr(s.eta)));
        const double wt = initial.w[k] * f * (1 - reflection(b, nm));
        CHECK(s.packet.w[0] == Approx(wt / (t * pi)).epsilon(0.0001));
        estimate += first.weight * s.weight * s.packet.rgb(nm) * float(t * pi / initial.sum_pdf());
        cdf += pi;
    }
    for (int c = 0; c < 3; ++c)
        CHECK(estimate[c] == Approx(reference[c]).epsilon(0.0001));
}

TEST_CASE("TIR, zero numerator and disabled lanes have no posterior transmission support", "[wave5-hwss]") {
    const HwssPacket prefix{{1, 0.4f, 0, 100}, {1, 1, 1, 0}, true};
    for (float v : {0.f, 0.5f, kOneMinusEpsilon}) {
        const auto s = hwss_delta::sample(prefix, 400, inside(420), Color3f::white(), nd, abbe, 0, v);
        REQUIRE(s.transmitted);
        CHECK(s.lambda_nm == 492.5f);
        const double t1 = 1 - reflection(inside(420), 492.5f), t2 = 1 - reflection(inside(420), 585);
        CHECK(s.packet.w[0] == Approx(0.4 * t1 / (t1 + t2)).epsilon(0.0001));
        const auto tir = hwss_delta::sample(prefix, 400, inside(740), Color3f::white(), nd, abbe, v, v);
        CHECK_FALSE(tir.transmitted);
        CHECK_FALSE(tir.packet.collapsed());
        CHECK(tir.weight.r == 1);
    }
}

TEST_CASE("The Wave 5 diamond slit has lower variance than stochastic hero collapse", "[wave5-hwss]") {
    const Vec3f a = inside(488), b = inside(420);
    const auto slit = [](float nm) { return nm >= 550 && nm <= 576 ? std::exp(-0.5 * sqr((nm - 561) / 45)) : 0.; };
    // Midpoint quadrature over unordered packets and lane CDF. Include the zero outcomes of both
    // Bernoulli trials in both second moments (unlike the analytical-T pilot in the research draft).
    constexpr int packets = 1850, strata = 512;
    double mean = 0, second = 0, old_mean = 0, old_second = 0;
    for (int i = 0; i < packets; ++i) {
        const float base = 380 + (i + 0.5f) * (92.5f / packets);
        double r = 0, rt = 0;
        for (unsigned k = 0; k < 4; ++k) {
            const float nm = hwss_lambda(base, k);
            const double p = reflection(a, nm), joint = p * (1 - reflection(b, nm));
            const double hit = slit(nm) * sqr(cauchy_ior(nd, abbe, nm));
            old_mean += joint * hit / (4 * packets);
            old_second += joint * hit * hit / (4 * packets);
            r += p;
            rt += joint;
        }
        const auto first = hwss_delta::sample({.active = true}, base, a, Color3f::white(), nd, abbe, 0.5f, 0);
        const float branch = rt < r / 2 ? 0.f : 0.5f;
        for (int j = 0; j < strata; ++j) {
            const auto s = hwss_delta::sample(first.packet, first.lambda_nm, b, Color3f::white(), nd, abbe, branch,
                                              (j + 0.5f) / strata);
            if (!s.transmitted) FAIL("unexpected reflection in conditional T quadrature");
            const double hit = slit(s.lambda_nm) * s.weight.r * s.packet.w[0];
            mean += rt * hit / (4 * packets * strata);
            second += rt * hit * hit / (4 * packets * strata);
        }
    }
    const double variance_ratio = (old_second - old_mean * old_mean) / (second - mean * mean);
    CAPTURE(old_mean, mean, variance_ratio);
    CHECK(old_mean == Approx(0.12726454).margin(0.00001));
    CHECK(mean == Approx(old_mean).margin(0.0001));
    CHECK(variance_ratio > 3);
}

TEST_CASE("CPU eye paths distinguish scalar and packet continuations after TIR", "[wave5-hwss]") {
    // The first pane is seen from inside above every critical angle. Only transmission at the
    // second pane reaches the environment within three vertices.
    const auto json = parse_json(R"({
        "render":{"width":3,"height":3},
        "camera":{"eye":[0,0,0],"target":[2,0,1],"fov":5},
        "materials":{"diamond":{"type":"dielectric","ior":2.417,"abbe_vd":55.3},
                     "pane":{"type":"dielectric","ior":1.5,"albedo":[1,1,1],"abbe_vd":1}},
        "objects":[{"type":"rectangle","material":"diamond","transform":{"translate":[0,0,1],"scale":20}},
                   {"type":"rectangle","material":"pane","transform":{"translate":[0,0,-1],"scale":20}}],
        "environment":{"type":"constant","color":[1,1,1]}
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.unified_bidirectional = false;
    cfg.max_depth = 3;
    auto& pane = scene->materials[scene->instances[1].material_idx];
    SECTION("Abbe threshold gives exactly the ordinary dielectric bounce") {
        cfg.spp = 256;
        const auto actual = render_cpu(AccelScene(*scene), cfg);
        pane.sss_dispersion.w = 0;
        const auto scalar = render_cpu(AccelScene(*scene), cfg);
        const auto wo = normalize(Vec3f{-2, 0, 1});
        REQUIRE(reflection(-wo, 400) == 1);
        SurfaceHit hit;
        hit.material_idx = scene->instances[1].material_idx;
        double reference = 0;
        for (int i = 0; i < 4096; ++i) {
            const auto s = sample_bsdf(*scene, hit, wo, {}, (i + 0.5f) / 4096);
            if (s.is_transmission) reference += s.weight.r / 4096;
        }
        for (size_t i = 0; i < actual.beauty.pixel_count(); ++i) {
            for (int c = 0; c < 3; ++c) {
                CHECK(actual.beauty.pixels()[i][c] == scalar.beauty.pixels()[i][c]);
                CHECK(actual.beauty.pixels()[i][c] == Approx(reference).margin(0.04));
            }
        }
    }
    SECTION("A spectral pinhole pins the hero; a dormant pinhole can use the full packet") {
        // Same pinhole and per-pixel draws. The single-lane camera is the scalar R -> T baseline.
        pane.sss_dispersion.w = abbe;
        scene->camera.width = scene->camera.height = 96;
        cfg.spp = 1;
        cfg.sampler = SamplerKind::Independent;
        const auto moments = [&](bool pin) {
            scene->camera.spectral_lens = pin;
            const auto image = render_cpu(AccelScene(*scene), cfg);
            double mean = 0, second = 0;
            for (const auto& c : image.beauty.pixels()) {
                const double y = c.luminance();
                mean += y;
                second += y * y;
            }
            mean /= image.beauty.pixel_count();
            return std::pair{mean, second / image.beauty.pixel_count() - mean * mean};
        };
        const auto [hero, hero_var] = moments(true);
        const auto [packet, packet_var] = moments(false);
        CAPTURE(hero, packet, hero_var, packet_var);
        CHECK(packet == Approx(hero).margin(0.02));
        CHECK(hero_var > 3 * packet_var);
    }
}

TEST_CASE("Dispersive sphere conserves the unclamped white furnace", "[wave5-hwss][furnace]") {
    const auto json = parse_json(R"({
        "render":{"width":6,"height":6},
        "camera":{"eye":[0,0,3],"target":[0,0,0],"fov":20},
        "materials":{"diamond":{"type":"dielectric","ior":2.417,"abbe_vd":55.3,"albedo":[1,1,1]}},
        "objects":[{"type":"sphere","material":"diamond"}],
        "environment":{"type":"constant","color":[1,1,1]}
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->has_spectral_features);
    RenderConfig cfg;
    cfg.unified_bidirectional = false;
    cfg.spp = 4096;
    cfg.max_depth = 16;
    cfg.rr_start_depth = 4;
    cfg.sampler = SamplerKind::Independent;
    cfg.firefly_clamp = 0;
    cfg.adaptive_threshold = 0;
    const auto image = render_cpu(AccelScene(*scene), cfg);
    Color3f mean;
    for (const auto& pixel : image.beauty.pixels()) {
        REQUIRE(pixel.is_finite());
        mean += pixel;
    }
    mean /= float(image.beauty.pixel_count());
    CAPTURE(mean.r, mean.g, mean.b);
    for (int c = 0; c < 3; ++c) {
        CHECK(mean[c] >= 0.80f);
        CHECK(mean[c] == Approx(1).margin(0.04));
    }
}

TEST_CASE("Realistic lens rr_scale undoes pupil attenuation without boosting ghosts", "[wave5-hwss][camera]") {
    const auto json = parse_json(R"({
        "render":{"width":16,"height":16},
        "camera":{"type":"realistic","preset":"nikkor_z_85_f12","eye":[0,0,0.9],"target":[0,0,0],
                  "sensor_width":19.6,"focus_distance":0.9,"f_number":4.5,"ghost_intensity":0.15},
        "materials":{"m":{"type":"diffuse","albedo":[1,1,1]}},
        "objects":[{"type":"sphere","material":"m"}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    int ordinary = 0;
    for (int i = 0; i < 64; ++i) {
        const Vec2f u_lens{0.5f + 0.04f * std::cos(float(i)), 0.5f + 0.04f * std::sin(float(i))};
        const auto ord = generate_camera_ray(*scene, {8.0f, 8.0f}, u_lens, 0.5f, 0.0f, 0.5f);
        if (ord.valid) {
            ++ordinary;
            CHECK(ord.rr_scale > 0.0f);
            CHECK(ord.weight.r * ord.rr_scale == Approx(1.0f / 0.96f).margin(1e-4f));
        }
        const auto gh = generate_camera_ray(*scene, {8.0f, 8.0f}, u_lens, 0.5f, 0.0f, 0.001f + 0.0005f * i);
        if (gh.valid) CHECK(gh.weight.r * gh.rr_scale < 0.25f);
    }
    CHECK(ordinary > 0);
}

TEST_CASE("Clamped dispersive diamond stays chromatically neutral under low-throughput RR", "[wave5-hwss][furnace]") {
    // Low throughput before RR + firefly_clamp catches chromatic RR bias: using peak(beta*w)
    // gives green ~10x lower survival than violet, boosting green into firefly_clamp and
    // turning neutral white into neon violet.
    const auto json = parse_json(R"({
        "render":{"width":6,"height":6},
        "camera":{"eye":[0,0,3],"target":[0,0,0],"fov":20},
        "materials":{"diamond":{"type":"dielectric","ior":2.417,"abbe_vd":55.3,"albedo":[0.25,0.25,0.25]}},
        "objects":[{"type":"sphere","material":"diamond"}],
        "environment":{"type":"constant","color":[120,120,120]}
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.unified_bidirectional = false;
    cfg.spp = 1024;
    cfg.max_depth = 16;
    cfg.rr_start_depth = 2;
    cfg.sampler = SamplerKind::Sobol;
    cfg.firefly_clamp = 6.5f;
    cfg.adaptive_threshold = 0;
    const auto image = render_cpu(AccelScene(*scene), cfg);
    Color3f mean;
    for (const auto& pixel : image.beauty.pixels()) {
        REQUIRE(pixel.is_finite());
        mean += pixel;
    }
    mean /= float(image.beauty.pixel_count());
    REQUIRE(mean.g > 0.5f);
    const float rg = mean.r / mean.g;
    const float bg = mean.b / mean.g;
    CAPTURE(mean.r, mean.g, mean.b, rg, bg);
    CHECK(rg == Approx(1.0f).margin(0.06f));
    CHECK(bg == Approx(1.0f).margin(0.06f));
}

} // namespace
