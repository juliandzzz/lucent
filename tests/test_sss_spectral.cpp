#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/metal/metal_backend.hpp>
#include <lucent/render/bsdf.hpp>
#include <lucent/render/integrator.hpp>

#include <cmath>

using Catch::Approx;
using namespace lucent;

TEST_CASE("Uniform hero wavelengths reproduce a white spectrum", "[spectral]") {
    Color3f sum;
    constexpr int n = 3700;
    for (int i = 0; i < n; ++i)
        sum += wavelength_to_rgb(380.f + (i + 0.5f) * 370.f / n);
    for (int i = 0; i < 3; ++i)
        CHECK(sum[i] / n == Approx(1).margin(0.02));

    auto json = parse_json(R"({
        "render":{"width":1,"height":1},
        "materials":{"glass":{"type":"dielectric","abbe_vd":35}},
        "environment":{"type":"constant","color":[1,1,1]}
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->has_spectral_features);
    RenderConfig config;
    config.spp = 1;
    // Non-dispersive rays defer spectral collapse and reproduce white without chromatic noise.
    const auto bg = render_cpu(AccelScene(*scene), config).beauty.at(0, 0);
    for (int i = 0; i < 3; ++i)
        CHECK(bg[i] == Approx(1).margin(1e-4));

    // Hitting a dispersive dielectric collapses to the sampled hero wavelength and integrates to white.
    auto disp_json = parse_json(R"({
        "render":{"width":1,"height":1},
        "camera":{"eye":[0,0,0],"target":[0,0,-2],"fov":45},
        "materials":{"glass":{"type":"dielectric","abbe_vd":35,"ior":1.5}},
        "objects":[{"type":"sphere","material":"glass","transform":{"translate":[0,0,-2],"scale":0.8}}],
        "environment":{"type":"constant","color":[1,1,1]}
    })");
    REQUIRE(disp_json);
    const auto disp_scene = load_scene_from_json(*disp_json, {});
    REQUIRE(disp_scene);
    const auto single = render_cpu(AccelScene(*disp_scene), config).beauty.at(0, 0);
    CHECK(single.max_component() > 2 * std::min({single.r, single.g, single.b}));
    config.spp = 4096;
    const auto white = render_cpu(AccelScene(*disp_scene), config).beauty.at(0, 0);
    for (int i = 0; i < 3; ++i)
        CHECK(white[i] == Approx(1).margin(0.03));
}
TEST_CASE("Cauchy dispersion preserves the d-line IOR and Abbe number", "[spectral]") {
    constexpr float index_d = 1.5168f, abbe = 64.17f;
    const auto n = [=](float nm) { return cauchy_ior(index_d, abbe, nm); };
    CHECK(n(587.56f) == Approx(index_d).margin(1e-6));
    CHECK((index_d - 1) / (n(486.13f) - n(656.27f)) == Approx(abbe).epsilon(2e-5));
    for (int nm = 380; nm < 750; nm += 10)
        CHECK(n(nm) > n(nm + 10));
    CHECK(n(0) == index_d);
    CHECK(cauchy_ior(index_d, 0, 450) == index_d);
}

TEST_CASE("Blue light refracts more strongly at smooth and rough dispersive interfaces", "[spectral]") {
    CompiledScene scene;
    auto& glass = scene.materials.emplace_back();
    glass.eta.x = 1.6f;
    glass.sss_dispersion.w = 25;
    glass.roughness = 0.2f;
    glass.albedo_const = {1, 1, 1, 0};
    SurfaceHit hit;
    hit.material_idx = 0;
    const Vec3f wo{0.6f, 0, 0.8f};
    for (auto type : {MAT_DIELECTRIC, MAT_ROUGH_DIELECTRIC}) {
        glass.type = type;
        const auto refract = [&](float nm) {
            return sample_bsdf(scene, hit, wo, {0.25f, 0.5f}, 0.9f, TransportMode::Radiance, nm);
        };
        const auto blue = refract(450), red = refract(650);
        REQUIRE(blue.is_transmission);
        REQUIRE(red.is_transmission);
        CHECK(blue.eta > red.eta);
        CHECK(blue.wi.z < red.wi.z);
        CHECK(refract(0).eta == glass.eta.x);
        if (type == MAT_DIELECTRIC) {
            CHECK(-blue.wi.x * blue.eta == Approx(wo.x));
        } else {
            const auto e = eval_bsdf(scene, hit, wo, blue.wi, TransportMode::Radiance, 450);
            CHECK(e.pdf == Approx(blue.pdf));
            CHECK(e.value.r == Approx(blue.pdf * blue.weight.r));
        }
    }
}

TEST_CASE("HG + Draine phase is normalized and samples the fitted distribution", "[spectral][cloud]") {
    CHECK(eval_mie_cloud_phase(0, 10) == Approx(0.0017521694).epsilon(1e-5));
    CHECK(eval_mie_cloud_phase(1, 10) == Approx(824.0247).epsilon(2e-5));
    CHECK(eval_mie_cloud_phase(-1, 1) == eval_mie_cloud_phase(-1, 5));
    CHECK(eval_mie_cloud_phase(1, 60) == eval_mie_cloud_phase(1, 50));
    constexpr int count = 32768;
    for (float d : {5.f, 10.f, 20.f, 40.f}) {
        CAPTURE(d);
        double mass = 0, mean = 0, back = 0, sampled_mean = 0;
        int sampled_back = 0;
        const Vec3f wo{0, 0, -1};
        for (int i = 0; i < count; ++i) {
            // Concentrate quadrature nodes near the narrow forward peak via cos(theta) = 1 - 2t^4.
            const double t = (i + 0.5) / count;
            const double c = 1 - 2 * t * t * t * t;
            const double p = eval_mie_cloud_phase(float(c), d) * kTwoPi * 8 * t * t * t / count;
            mass += p;
            mean += c * p;
            if (c < 0) back += p;

            float pdf;
            const auto wi = sample_mie_cloud_phase(wo, d, {float(t), 0.37f}, pdf);
            const float cosine = dot(-wo, wi);
            if (!(pdf > 0 && pdf == eval_mie_cloud_phase(cosine, d) && std::abs(length(wi) - 1) < 1e-6f))
                FAIL("invalid direction or inconsistent mixture PDF");
            sampled_mean += cosine;
            sampled_back += cosine < 0;
        }
        CHECK(mass == Approx(1).margin(3e-4));
        CHECK(sampled_mean / count == Approx(mean).margin(3e-4));
        CHECK(double(sampled_back) / count == Approx(back).margin(2e-4));
    }
}

TEST_CASE("A subsurface boundary separates glossy reflection from the inward walk", "[sss]") {
    CompiledScene scene;
    auto& m = scene.materials.emplace_back();
    m.type = MAT_SUBSURFACE;
    m.eta.x = 1.5f;
    m.roughness = 0.3f;
    m.albedo_const = {0.9f, 0.5f, 0.2f, 0};
    SurfaceHit hit;
    hit.material_idx = 0;
    const Vec3f wo{0, 0, 1};
    const auto reflection = sample_bsdf(scene, hit, wo, {}, 0.039f);
    REQUIRE(reflection.is_valid());
    CHECK_FALSE(reflection.is_transmission);
    const auto e = eval_bsdf(scene, hit, wo, reflection.wi);
    CHECK(e.pdf == Approx(reflection.pdf));
    CHECK(e.value.r == Approx(reflection.weight.r * reflection.pdf));
    const auto inward = sample_bsdf(scene, hit, wo, {}, 0.041f);
    REQUIRE(inward.is_valid());
    CHECK(inward.is_transmission);
    CHECK(inward.wi.z < 0);
    for (int i = 0; i < 3; ++i)
        CHECK(inward.weight[i] == 1);
    CHECK_FALSE(eval_bsdf(scene, hit, wo, inward.wi).is_valid());
}

TEST_CASE("A random-walk sphere conserves energy and scatters backlighting through the volume", "[sss]") {
    auto json = parse_json(R"({
        "render":{"width":3,"height":3},
        "camera":{"eye":[0,0,3],"target":[0,0,0],"fov":10},
        "materials":{"wax":{"type":"subsurface","ior":1.35,"roughness":0.3,"g":0.25,
                            "albedo":[0.85,0.55,0.2],"mfp":[0.5,0.35,0.25]}},
        "objects":[{"type":"sphere","material":"wax"}]
    })");
    REQUIRE(json);
    auto root = json->as_object();
    SECTION("uniform white furnace") {
        const auto env = parse_json(R"({"type":"constant","color":[1,1,1]})");
        REQUIRE(env);
        root["environment"] = *env;
    }
    SECTION("only a delta light on the far side, requiring exit-point NEE") {
        const auto lights = parse_json(R"([{"type":"directional","direction":[0,0,-1],"radiance":[1,1,1]}])");
        REQUIRE(lights);
        root["lights"] = *lights;
    }
    const auto scene = load_scene_from_json(root, {});
    REQUIRE(scene);
    RenderConfig config;
    config.spp = 2048;
    config.max_depth = 2;
    config.sampler = SamplerKind::Independent;
    const auto image = render_cpu(AccelScene(*scene), config);
    Color3f mean;
    for (const auto& pixel : image.beauty.pixels()) {
        REQUIRE(pixel.is_finite());
        mean += pixel;
    }
    mean /= float(image.beauty.pixel_count());
    CAPTURE(mean.r, mean.g, mean.b);
    CHECK(mean.max_component() <= 1.02f);
    CHECK(mean.r > mean.g);
    CHECK(mean.g > mean.b);
    CHECK(mean.r > (scene->env_light_idx == LU_INVALID_INDEX ? 0.01f : 0.4f));
}

TEST_CASE("Spectral MMLT propagates hero wavelengths through dispersive glass", "[spectral]") {
    auto json = parse_json(R"({
        "render":{"width":8,"height":8},
        "camera":{"eye":[0,0,3],"target":[0,0,0],"fov":30},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"flint":{"type":"dielectric","ior":1.7,"abbe_vd":15}},
        "objects":[{"type":"sphere","material":"flint","radius":0.8}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->has_spectral_features);
    RenderConfig config;
    config.spp = 64;
    config.max_depth = 6;
    config.mlt_bootstrap = 2048;
    config.mlt_chains = 16;
    const auto image = render_mmlt_cpu(AccelScene(*scene), config);
    Color3f mean;
    for (const auto& px : image.beauty.pixels()) {
        REQUIRE(px.is_finite());
        mean += px;
    }
    mean /= float(image.beauty.pixel_count());
    CHECK(mean.r == Approx(1.0f).margin(0.15f));
    CHECK(mean.g == Approx(1.0f).margin(0.15f));
    CHECK(mean.b == Approx(1.0f).margin(0.15f));
}

#if LUCENT_WITH_METAL
TEST_CASE("Metal MMLT refracts the blue band of a white emitter through flint", "[metal][mlt][spectral]") {
    // At 45 degrees the central ray reaches x = 1.05 + tan(asin(sin(45 deg) / n)).
    // The lamp ends at x=1.492: blue (460 nm, x=1.482) hits, the d-line (x=1.507) misses.
    auto json = parse_json(R"({
        "render":{"width":8,"height":8},
        "camera":{"eye":[0,0,1],"target":[1,0,0],"fov":0.1},
        "materials":{
            "flint":{"type":"dielectric","ior":1.7,"abbe_vd":8},
            "lamp":{"type":"emissive","emission":[1,1,1]}
        },
        "objects":[
            {"type":"rectangle","material":"flint","transform":{"scale":[2,2,1]}},
            {"type":"rectangle","material":"flint","transform":{"translate":[0,0,-1],
                "rotate_deg":[0,180,0],"scale":[2,2,1]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[1.442,0,-1.05],"scale":[0.05,1,1]}}
        ]
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->has_spectral_features);
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::MMLT;
    cfg.max_depth = 3;
    cfg.spp = 128;
    cfg.mlt_bootstrap = 16384;
    cfg.mlt_chains = 128;
    cfg.output_aovs = false;
    auto image = render_metal(*scene, cfg);
    if (!image) FAIL(image.error());
    REQUIRE(image->beauty.pixel_count() == 64);
    Color3f mean;
    for (auto c : image->beauty.pixels()) {
        REQUIRE(c.is_finite());
        mean += c;
    }
    mean /= float(image->beauty.pixel_count());
    CAPTURE(mean.r, mean.g, mean.b);
    REQUIRE(mean.b > 0.4f);
    CHECK(mean.b > 4 * mean.r);
    CHECK(mean.b > 4 * mean.g);
}
#endif

TEST_CASE("Spectral firefly clamping preserves neutral white balance through dispersive glass", "[spectral]") {
    auto json = parse_json(R"({
        "render":{"width":16,"height":16,"spp":256,"max_depth":4,"firefly_clamp":50},
        "camera":{"eye":[0,0,2],"target":[0,0,0],"fov":30},
        "materials":{
            "glass":{"type":"dielectric","ior":1.5,"abbe_vd":20},
            "lamp":{"type":"emissive","emission":[120,120,120]}
        },
        "objects":[
            {"type":"rectangle","material":"glass","transform":{"translate":[0,0,0.5],"scale":[2,2,1]}},
            {"type":"rectangle","material":"glass","transform":{"translate":[0,0,0.4],"rotate_deg":[0,180,0],"scale":[2,2,1]}},
            {"type":"rectangle","material":"lamp","transform":{"translate":[0,0,-1],"scale":[4,4,1]}}
        ]
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->has_spectral_features);
    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.max_depth = 4;
    cfg.spp = 256;
    cfg.firefly_clamp = 50.0f;
    cfg.output_aovs = false;
    auto check_neutral = [](const Image& img) {
        Color3f mean;
        for (auto c : img.pixels())
            mean += c;
        mean /= float(img.pixel_count());
        CAPTURE(mean.r, mean.g, mean.b);
        REQUIRE(mean.g > 20.0f);
        CHECK(mean.r / mean.g == Approx(1.0f).margin(0.12f));
        CHECK(mean.b / mean.g == Approx(1.0f).margin(0.12f));
    };
    AccelScene accel(*scene);
    check_neutral(render_cpu(accel, cfg).beauty);
#ifdef LUCENT_HAS_METAL
    if (is_metal_available()) {
        auto metal = render_metal(*scene, cfg);
        REQUIRE(metal);
        check_neutral(metal->beauty);
    }
#endif
}
