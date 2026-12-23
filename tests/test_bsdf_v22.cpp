#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/core/sampler.hpp>
#include <lucent/core/warp.hpp>
#include <lucent/render/bsdf.hpp>
#include <lucent/metal/metal_backend.hpp>
#include <lucent/render/integrator.hpp>
#include <complex>
#include <string>

using Catch::Approx;
using namespace lucent;

namespace {

constexpr Vec3f normal{0, 0, 1};

struct Material {
    CompiledScene scene;
    SurfaceHit hit;
    GpuMaterial& m = scene.materials.emplace_back();

    explicit Material(GpuMaterialType type) {
        hit.material_idx = 0;
        m.type = type;
        m.albedo_tex_idx = m.roughness_tex_idx = m.metallic_tex_idx = LU_INVALID_INDEX;
        m.albedo_const = {1, 1, 1, 0.4f};
        m.roughness = 0.65f;
        if (type == MAT_MICROGRAIN) {
            m.eta = {1, 1, 1, 0.22f};
            m.k_extra = {0, 1.5f, 1.45f, 1.2f};
        } else if (type == MAT_WAVE_OPTICS) {
            m.eta = {1.5f, 0, 0, 6};
            m.k_extra = {0.35f, 0.12f, 0.65f, 0.015f};
        }
    }

    BsdfEval eval(Vec3f wo, Vec3f wi, float nm = 0) const {
        return eval_bsdf(scene, hit, wo, wi, TransportMode::Radiance, nm);
    }

    void reciprocal(Vec3f wo, Vec3f wi) const {
        const auto f = eval(wo, wi).value / std::abs(wi.z), g = eval(wi, wo).value / std::abs(wo.z);
        REQUIRE_FALSE(f.is_black());
        for (int j = 0; j < 3; ++j)
            CHECK(f[j] == Approx(g[j]).epsilon(3e-5));
    }

    double furnace(Vec3f wo, float nm = 0) const {
        PCG32 rng(2384);
        constexpr int count = 100000;
        double energy = 0;
        float worst = 0;
        for (int i = 0; i < count; ++i) {
            const Vec2f u{rng.next_float(), rng.next_float()};
            const auto s = sample_bsdf(scene, hit, wo, u, rng.next_float(), TransportMode::Radiance, nm);
            if (!s.weight.is_finite() || s.is_delta) FAIL("non-finite or delta event");
            if (s.pdf == 0) continue;
            const auto e = eval(wo, s.wi, nm);
            if (!(e.pdf > 0) || !e.value.is_finite() || s.is_transmission == Frame::same_hemisphere(wo, s.wi))
                FAIL("invalid event or hemisphere");
            worst = std::max(worst, std::abs(s.pdf / e.pdf - 1));
            for (int j = 0; j < 3; ++j)
                worst = std::max(worst, std::abs(s.weight[j] * s.pdf - e.value[j]) / (1 + e.value[j]));
            energy += s.weight.average();
        }
        CHECK(worst < 2e-5f);
        return energy / count;
    }
};

} // namespace

TEST_CASE("EON Lambert limit is bit-exact on both sides", "[bsdf][v22]") {
    Material a(MAT_DIFFUSE);
    a.m.albedo_const = {0.1f, 0.4f, 0.95f, 0};
    for (float r : {0.f, 1e-4f}) {
        a.m.roughness = r;
        for (float side : {1.f, -1.f}) {
            const Vec2f u{0.25f, 0.85f};
            const auto wi = warp::square_to_cosine_hemisphere(u) * side;
            const auto sample = sample_bsdf(a.scene, a.hit, normal * side, u, 0.75f);
            const auto e = a.eval(normal * side, wi);
            CHECK(sample.wi == wi);
            CHECK(sample.pdf == std::abs(wi.z) * kInvPi);
            CHECK(e.pdf == sample.pdf);
            for (int i = 0; i < 3; ++i) {
                CHECK(sample.weight[i] == from_gpu_color(a.m.albedo_const)[i]);
                CHECK(e.value[i] == sample.weight[i] * sample.pdf);
            }
        }
    }
}

TEST_CASE("EON is reciprocal and returns the white furnace at all roughnesses", "[bsdf][v22]") {
    Material a(MAT_DIFFUSE);
    for (float r : {0.f, 0.3f, 0.7f, 1.f}) {
        a.m.roughness = r;
        for (float mu : {1.f, 0.5f, 0.08f}) {
            CAPTURE(r, mu);
            const Vec3f wo{safe_sqrt(1 - mu * mu), 0, mu};
            for (float x : {-0.9f, 0.2f, 0.95f})
                a.reciprocal(wo, {x, 0, safe_sqrt(1 - x * x)});
            const double energy = a.furnace(wo);
            CHECK(energy >= 0.97);
            CHECK(energy <= 1.01);
        }
    }
}

TEST_CASE("Micrograin projection reveals the substrate head-on and dust at grazing", "[bsdf][v22]") {
    Material a(MAT_MICROGRAIN);
    a.m.albedo_const = {1, 0, 0, 0.2f};
    a.m.eta = {0, 0, 1, 0.65f};
    a.m.k_extra = {0, 1.5f, 1.5f, 1};
    const auto face = a.eval(normal, normal).value;
    CHECK(face.b > face.r);
    const Vec3f wo{safe_sqrt(0.99f), 0, 0.1f}, wi{0, wo.x, wo.z};
    const auto edge = a.eval(wo, wi).value;
    CHECK(edge.r > edge.b);
    a.reciprocal(wo, normal);
    a.reciprocal(-wo, -wi);
    CHECK_FALSE(a.eval(wo, -wi).is_valid());
}

TEST_CASE("Micrograin reciprocal visibility bounds mixed metallic and dielectric energy", "[bsdf][v22]") {
    Material a(MAT_MICROGRAIN);
    for (float coverage : {0.f, 0.4f, 1.f}) {
        a.m.albedo_const.w = coverage;
        for (float metal : {0.f, 1.f}) {
            CAPTURE(coverage, metal);
            a.m.metallic = metal;
            a.m.k_extra.x = 1 - metal;
            const Vec3f wo{0.8f, 0, 0.6f};
            a.reciprocal(wo, normal);
            const double energy = a.furnace(wo);
            CHECK(energy > 0.4);
            CHECK(energy <= 1.02);
        }
    }
}

TEST_CASE("Percus-Yevick structure factor has the compressibility limit and a correlation peak", "[bsdf][v22]") {
    Material a(MAT_WAVE_OPTICS);
    a.m.albedo_const.w = 0;
    a.m.eta.w = 50;
    a.m.k_extra = {0.35f, 0, 1, 0.015f};
    // Divide out the independently integrated Airy factor and fix the common plane
    // normalization at u = pi, where sin(u) = 0 and cos(u) = -1.
    const auto profile = [&](double u) {
        const float x = float(u / (2 * kTwoPi * a.m.eta.w / 0.5f));
        const Vec3f wi{x, 0, safe_sqrt(1 - x * x)};
        double j1 = 0;
        constexpr int steps = 2048;
        for (int i = 0; i < steps; ++i) {
            const double t = (i + 0.5) * std::numbers::pi / steps;
            j1 += std::cos(t - u * 0.5 * std::sin(t)) / steps;
        }
        const double jinc = u == 0 ? 1 : 4 * j1 / u;
        return a.eval(normal, wi, 500).value.r / (wi.z * jinc * jinc);
    };
    for (float e : {0.01f, 0.25f, 0.35f, 0.55f}) {
        CAPTURE(e);
        a.m.k_extra.x = e;
        const double d = std::pow(1.0 - e, 4), z = std::numbers::pi * std::numbers::pi;
        const double b1 = std::pow(1 + 2.0 * e, 2) / d, b2 = -6 * e * std::pow(1 + 0.5 * e, 2) / d;
        const double b3 = 0.5 * e * b1;
        const double g = b1 / z + b2 * (z - 4) / (z * z) + b3 * (z * z - 12 * z + 48) / (z * z * z);
        const double scale = profile(std::numbers::pi) * (1 + 24 * e * g);
        CHECK(profile(0) / scale == Approx(1 / b1).margin(1e-4));
        CHECK(profile(0.001) / scale == Approx(1 / b1).margin(1e-4));
        CHECK(profile(1000) / scale == Approx(1).margin(0.002));
        if (e == 0.35f) CHECK(profile(2 * std::numbers::pi) / scale > 1.6);
    }
}

TEST_CASE("Wave-optics corona scales with wavelength in reflection and transmission", "[bsdf][v22]") {
    Material a(MAT_WAVE_OPTICS);
    a.m.k_extra = {0.35f, 0, 1, 0.015f};
    const auto peak = [&](float nm, float side) {
        float best = 0, angle = 0;
        for (int i = 0; i <= 800; ++i) {
            const float theta = i * 0.0001f;
            const Vec3f wi{std::sin(theta), 0, side * std::cos(theta)};
            const float value = a.eval(normal, wi, nm).value.r / std::abs(wi.z);
            if (value > best) {
                best = value;
                angle = theta;
            }
        }
        REQUIRE(angle > 0.02f);
        return angle;
    };
    for (float side : {-1.f, 1.f})
        CHECK(peak(650, side) / peak(450, side) == Approx(650.0 / 450).epsilon(0.01));
}

TEST_CASE("Wave-optics thin pane is reciprocal and does not amplify the white furnace", "[bsdf][v22]") {
    Material a(MAT_WAVE_OPTICS);
    const Vec3f wo{0.6f, 0, 0.8f}, wi = normalize(Vec3f{-0.57f, 0.01f, 0.82f});
    for (float haze : {0.f, 0.65f, 1.f}) {
        a.m.k_extra.z = haze;
        a.reciprocal(wo, wi);
        a.reciprocal(wo, {wi.x, wi.y, -wi.z});
        for (float t : {0.f, 0.8f, 1.f}) {
            CAPTURE(haze, t);
            a.m.albedo_const.w = t;
            const double energy = a.furnace(wo, 650);
            CHECK(energy > 0.9);
            CHECK(energy <= 1.02);
        }
        a.m.albedo_const.w = 0.4f;
    }
}

TEST_CASE("Coated wave optics obeys the Airy power split for each wavelength and RGB channel", "[bsdf][coating]") {
    Material a(MAT_WAVE_OPTICS);
    a.m.eta = {1.58f, 1.38f, 360, 9};
    a.m.sss_dispersion.w = 48;
    a.m.k_extra.z = 0;
    Material mirror(MAT_WAVE_OPTICS);
    mirror.m.k_extra.z = 0;
    mirror.m.albedo_const.w = 0; // Uncoated, unit-power GGX kernel.
    for (float c : {0.001f, 0.1f, 0.35f, 0.57f, 0.7f, 0.85f, 1.f}) {
        const Vec3f wo{safe_sqrt(1 - c * c), 0, c}, wi{-wo.x, 0, c};
        const auto kernel = mirror.eval(wo, wi);
        for (float nm : {0.f, 380.f, 450.f, 510.f, 550.f, 650.f, 750.f}) {
            Color3f expected;
            if (nm > 0) {
                // Independent complex-amplitude Airy sum, using optical admittances for s and p.
                const double n = a.m.eta.y, g = cauchy_ior(a.m.eta.x, a.m.sss_dispersion.w, nm);
                const double sin2 = 1 - double(c) * c;
                const double cf = std::sqrt(1 - sin2 / (n * n)), cg = std::sqrt(1 - sin2 / (g * g));
                const auto phase = std::polar(1., 4 * std::numbers::pi * n * cf * a.m.eta.z / nm);
                const auto power = [&](double air, double film, double glass) {
                    const double r = (air - film) / (air + film), s = (film - glass) / (film + glass);
                    return std::norm((r + s * phase) / (1. + r * s * phase));
                };
                expected = Color3f{float(0.5 * (power(c, n * cf, g * cg) + power(1. / c, n / cf, g / cg)))};
            } else {
                expected = eval_thin_film_fresnel(c, 1, a.m.eta.y, a.m.eta.z, Color3f{a.m.eta.x}, {}, false);
            }
            for (float trans : {0.f, 0.4f, 0.97f, 1.f}) {
                CAPTURE(c, nm, trans);
                a.m.albedo_const.w = trans;
                const auto r = a.eval(wo, wi, nm), t = a.eval(wo, -wo, nm);
                CHECK((r.pdf + t.pdf) / kernel.pdf == Approx(1).margin(2e-6));
                for (int j = 0; j < 3; ++j) {
                    const float R = r.value[j] / kernel.value[j], T = t.value[j] / kernel.value[j];
                    CHECK(R == Approx(expected[j]).margin(1e-6));
                    CHECK(T == Approx(trans * (1 - expected[j])).margin(1e-6));
                    CHECK(R + T <= 1.0000002f);
                }
            }
        }
    }
}

TEST_CASE("Coated GGX and diffraction samples reproduce independent sphere integrals", "[bsdf][coating]") {
    Material a(MAT_WAVE_OPTICS);
    a.m.eta = {1.58f, 1.38f, 360, 0.75f};
    a.m.albedo_const.w = 0.72f;
    a.m.k_extra = {0.23f, 0.14f, 0.22f, 0.42f}; // Broad enough for uniform sphere quadrature.
    const Vec3f wo{0.6f, 0, -0.8f};
    a.reciprocal(wo, normal);
    a.reciprocal(wo, -normal);
    for (float nm : {0.f, 460.f, 620.f}) {
        CAPTURE(nm);
        PCG32 rng(719);
        constexpr int count = 131072;
        double integral[3]{}, sampled[3]{}, mass[2]{}, hits[2]{};
        float worst = 0;
        for (int i = 0; i < count; ++i) {
            const Vec2f uv{(i + 0.5f) / count, float(std::fmod(0.618033988749895 * i, 1.0))};
            const auto wi = warp::square_to_uniform_sphere(uv);
            const auto q = a.eval(wo, wi, nm);
            mass[wo.z * wi.z < 0] += q.pdf * kFourPi;
            for (int j = 0; j < 3; ++j)
                integral[j] += q.value[j] * kFourPi;
            const Vec2f u{rng.next_float(), rng.next_float()};
            const auto s = sample_bsdf(a.scene, a.hit, wo, u, rng.next_float(), TransportMode::Radiance, nm);
            if (!s.pdf) continue;
            const auto e = a.eval(wo, s.wi, nm);
            if (!s.weight.is_finite() || !(e.pdf > 0)) FAIL("Invalid coated sample");
            hits[s.is_transmission]++;
            worst = std::max(worst, std::abs(e.pdf - s.pdf));
            for (int j = 0; j < 3; ++j) {
                sampled[j] += s.weight[j];
                worst = std::max(worst, std::abs(s.weight[j] - e.value[j] / e.pdf));
            }
        }
        CHECK(worst < 1e-5f);
        for (int side : {0, 1})
            CHECK(hits[side] / count == Approx(mass[side] / count).margin(0.004));
        for (int j = 0; j < 3; ++j) {
            CHECK(integral[j] / count <= 1);
            CHECK(sampled[j] == Approx(integral[j]).epsilon(0.01));
        }
    }
}

TEST_CASE("Wave coatings load and keep RGB hue in spectral guides", "[bsdf][coating][aov]") {
    const auto json = parse_json(R"({"materials":{"loupe":{"type":"wave_optics","ior":1.58,"particle_radius_um":9,
        "film_ior":1.38,"film_thickness_nm":360,"albedo":[0.955,0.99,1],"transmission":0.97}}})");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->materials.size() == 1);
    const auto& m = scene->materials[0];
    CHECK(m.eta.x == 1.58f);
    CHECK(m.eta.y == 1.38f);
    CHECK(m.eta.z == 360);
    CHECK(m.eta.w == 9);
    SurfaceHit hit;
    hit.material_idx = 0;
    hit.shading_frame = Frame::from_normal(normal);
    for (float c : {1.f, 0.57f}) {
        const auto r = eval_thin_film_fresnel(c, 1, 1.38f, 360, Color3f{1.58f}, {}, false);
        if (c == 1)
            CHECK(r.g > 10 * r.r);
        else
            CHECK(std::min(r.r, r.b) > 2 * r.g);
        for (bool transmit : {false, true}) {
            BsdfSample event;
            event.is_transmission = transmit;
            const auto guide = eval_denoising_guide(*scene, hit, {safe_sqrt(1 - c * c), 0, c}, event, 520);
            CHECK(guide.continue_guide_chain == transmit);
            const Color3f color{0.955f, 0.99f, 1};
            for (int j = 0; j < 3; ++j) {
                CHECK(guide.albedo[j] == Approx(color[j] * (transmit ? 0.97f * (1 - r[j]) : r[j])));
                CHECK(guide.branch_tint[j] == Approx(transmit ? 1 - r[j] : r[j]));
            }
        }
    }
}

TEST_CASE("Zero thickness leaves wave optics bit-identical", "[bsdf][coating]") {
    const auto json = parse_json(R"({"materials":{"bare":{"type":"wave_optics"}}})");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    REQUIRE(scene->materials.size() == 1);
    CHECK(scene->materials[0].eta.y == 0);
    CHECK(scene->materials[0].eta.z == 0);
    Material bare(MAT_WAVE_OPTICS), disabled(MAT_WAVE_OPTICS);
    disabled.m.eta.y = 1.38f;
    const Vec3f wo{0.6f, 0, 0.8f};
    for (float nm : {0.f, 520.f}) {
        for (float choice : {0.1f, 0.4f, 0.66f, 0.99f}) {
            const auto sample = [&](const Material& a) {
                return sample_bsdf(a.scene, a.hit, wo, {0.35f, 0.6f}, choice, TransportMode::Radiance, nm);
            };
            const auto a = sample(bare), b = sample(disabled);
            REQUIRE(a.is_valid());
            CHECK(a.wi == b.wi);
            CHECK(a.pdf == b.pdf);
            for (int j = 0; j < 3; ++j)
                CHECK(a.weight[j] == b.weight[j]);
        }
    }
}

TEST_CASE("Continuous mixture PDFs predict sample mass and directional moments", "[bsdf][v22]") {
    for (auto type : {MAT_MICROGRAIN, MAT_WAVE_OPTICS}) {
        Material a(type);
        CAPTURE(type);
        // Broaden the lobes so independent sphere quadrature resolves them.
        if (type == MAT_WAVE_OPTICS) {
            a.m.eta.w = 0.8f;
            a.m.k_extra = {0.5f, 0.3f, 0.7f, 0.35f};
        } else {
            a.m.eta.w = 0.5f;
            a.m.k_extra.x = 0.65f;
        }
        const Vec3f wo{0.8f, 0, -0.6f};
        PCG32 rng(721);
        constexpr int count = 100000;
        double mass = 0, moment = 0, sampled = 0;
        int accepted = 0;
        for (int i = 0; i < count; ++i) {
            const Vec2f uv{(i + 0.5f) / count, float(std::fmod(0.618033988749895 * i, 1.0))};
            const auto wi = warp::square_to_uniform_sphere(uv);
            const double pdf = a.eval(wo, wi).pdf;
            mass += pdf * kFourPi / count;
            moment += wi.z * pdf * kFourPi / count;
            const Vec2f u{rng.next_float(), rng.next_float()};
            const auto event = sample_bsdf(a.scene, a.hit, wo, u, rng.next_float());
            if (event.pdf == 0) continue;
            ++accepted;
            sampled += event.wi.z / count;
        }
        CHECK(mass == Approx(double(accepted) / count).margin(0.006));
        CHECK(moment == Approx(sampled).margin(0.006));
    }
}

TEST_CASE("Fabric white furnace and sampled energy match independent quadrature", "[bsdf_v22][fabric]") {
    Material a(MAT_FABRIC);
    a.m.roughness = 0.75f;
    a.m.hair_params = {0.72f, 0.65f, 0, 1};
    SECTION("linen") {
        a.m.eta = {1, 1, 1, 0.35f};
        a.m.k_extra = {0.45f, 0, 0.25f, 0.48f};
    }
    SECTION("velvet") {
        a.m.eta = {1, 1, 1, 1};
        a.m.k_extra = {0.88f, 0, 0, 0.38f};
    }
    SECTION("translucent flax") {
        a.m.eta = {1, 1, 1, 0.4f};
        a.m.k_extra = {0.3f, 0.55f, 0.28f, 0.58f};
    }
    for (float mu : {0.05f, 0.19f, 0.22f, 0.25f, 0.5f, 1.f}) {
        CAPTURE(mu);
        const Vec3f wo{safe_sqrt(1 - mu * mu), 0, mu};
        constexpr int count = 65536;
        double energy = 0;
        for (int i = 0; i < count; ++i) {
            const Vec2f uv{(i + 0.5f) / count, float(std::fmod(0.618033988749895 * i, 1.0))};
            energy += a.eval(wo, warp::square_to_uniform_sphere(uv)).value.average() * kFourPi / count;
        }
        CHECK(energy >= 0.70);
        CHECK(energy <= 1.005);
        CHECK(a.furnace(-wo) == Approx(energy).margin(0.005));
    }
}

TEST_CASE("Fabric sheen conserves energy between directional-albedo knots", "[bsdf_v22][fabric]") {
    Material a(MAT_FABRIC);
    a.m.roughness = 0;
    a.m.eta = {1, 1, 1, 1};
    constexpr int count = 16384;
    for (float alpha : {0.04f, 0.08f, 0.45f, 0.75f, 0.88f, 0.9409f, 1.f}) {
        a.m.k_extra = {alpha, 0, 0, 0.38f};
        for (float mu : {0.16f, 0.19f, 0.22f, 0.25f, 0.3f}) {
            CAPTURE(alpha, mu);
            const Vec3f wo{safe_sqrt(1 - mu * mu), 0, mu};
            double energy = 0;
            for (int i = 0; i < count; ++i) {
                const Vec2f uv{(i + 0.5f) / count, float(std::fmod(0.618033988749895 * i, 1.0))};
                energy += a.eval(wo, warp::square_to_uniform_hemisphere(uv)).value.average() * kTwoPi / count;
            }
            CHECK(energy <= 1.005);
        }
    }
}

TEST_CASE("Fabric reflection and backlighting are reciprocal on both sides", "[bsdf_v22][fabric]") {
    Material a(MAT_FABRIC);
    a.m.albedo_const = {0.8f, 0.4f, 0.2f, 0};
    a.m.eta = {1, 0.5f, 0.2f, 0.8f};
    a.m.k_extra = {0.45f, 0.6f, 0.3f, 0.38f};
    a.m.hair_params = {0.75f, 0.8f, 0, 1};
    const Vec3f wo{0.8f, 0, 0.6f}, wi{0, 0.6f, 0.8f};
    for (float side : {1.f, -1.f}) {
        a.reciprocal(wo * side, wi * side);
        a.reciprocal(wo * side, -wi * side);
        CHECK(a.eval(wo * side, -normal * side).value.r > 0);
    }
    a.m.k_extra.y = 0;
    CHECK_FALSE(a.eval(wo, -wi).is_valid());
    CHECK(a.eval(wo, -wi).pdf == 0);
    a.m.albedo_const = {};
    a.m.k_extra.z = 0;
    const Vec3f grazing{safe_sqrt(1 - 0.04f), 0, 0.2f};
    CHECK(a.eval(grazing, grazing).value.r > a.eval(normal, normal).value.r);
    a.m.eta.w = 0;
    a.m.k_extra.z = 0.35f;
    a.m.hair_params.x = 1;
    const Vec3f x{0.2f, 0, grazing.x}, y{0, 0.2f, grazing.x};
    CHECK(a.eval(normal, y).value.r > a.eval(normal, x).value.r);
    a.m.hair_params.x = 0;
    CHECK(a.eval(normal, y).value.r < a.eval(normal, x).value.r);
}

TEST_CASE("Fabric loads clamped parameters and requests tangents for yarn only", "[bsdf_v22][fabric]") {
    static_assert(sizeof(GpuMaterial) == 128 && alignof(GpuMaterial) == 16);
    auto load = [](const std::string& fields) {
        auto json = parse_json(
            R"({"textures":{"weave":{"type":"constant","value":0.6}},"materials":{"cloth":{"type":"fabric")" + fields +
            "}}}");
        REQUIRE(json);
        auto scene = load_scene_from_json(*json, {});
        REQUIRE(scene);
        REQUIRE(scene->materials.size() == 1);
        return scene->materials.front();
    };
    auto check = [](lu_float4 actual, lu_float4 expected) {
        CHECK(actual.x == Approx(expected.x));
        CHECK(actual.y == Approx(expected.y));
        CHECK(actual.z == Approx(expected.z));
        CHECK(actual.w == Approx(expected.w));
    };
    const auto defaults = load("");
    CHECK(defaults.type == MAT_FABRIC);
    CHECK(defaults.roughness == Approx(0.75f));
    check(defaults.eta, {1, 1, 1, 0.35f});
    check(defaults.k_extra, {0.45f, 0, 0, 0.38f});
    check(defaults.hair_params, {0.5f, 0.65f, 0, 0});
    const auto textured = load(R"(,"albedo":"weave","roughness":"weave")");
    CHECK(textured.albedo_tex_idx == 0u);
    CHECK(textured.roughness_tex_idx == 0u);
    const auto high = load(R"(,"albedo":[2,0.5,-1],"roughness":2,"sheen_color":[-1,0.25,2],"sheen_weight":2,
        "sheen_roughness":2,"translucency":2,"yarn_specular":2,"yarn_roughness":2,"warp_fraction":2,"yarn_aniso":2)");
    CHECK(high.albedo_const.x == 1);
    CHECK(high.albedo_const.y == 0.5f);
    CHECK(high.albedo_const.z == 0);
    CHECK(high.roughness == 1);
    check(high.eta, {0, 0.25f, 1, 1});
    check(high.k_extra, {1, 0.8f, 0.35f, 0.95f});
    check(high.hair_params, {1, 0.95f, 0, 1});
    const auto low = load(R"(,"roughness":-1,"sheen_weight":-1,"sheen_roughness":0,"translucency":-1,
        "yarn_specular":-1,"yarn_roughness":0,"warp_fraction":-1,"yarn_aniso":-1)");
    CHECK(low.roughness == 0);
    check(low.eta, {1, 1, 1, 0});
    check(low.k_extra, {0.04f, 0, 0, 0.06f});
    check(low.hair_params, {});
}

#if LUCENT_WITH_METAL
TEST_CASE("Metal matches CPU fabric backlighting, sheen and anisotropic yarn reflection", "[metal][fabric]") {
    if (!is_metal_available()) SKIP("Metal unavailable");
    auto json = parse_json(R"({
        "render":{"width":40,"height":28},
        "camera":{"eye":[0,0,0],"target":[0,0,1],"fov":45},
        "materials":{
            "cloth":{"type":"fabric","albedo":[0.72,0.32,0.22],"roughness":0.78,
                     "sheen_color":[1,0.82,0.68],"sheen_weight":0.55,"sheen_roughness":0.38,
                     "translucency":0.6,"yarn_specular":0.24,"yarn_roughness":0.34,
                     "warp_fraction":0.5,"yarn_aniso":0.78},
            "lamp":{"type":"emissive","emission":[12,9,7]}
        },
        "objects":[
            {"type":"rectangle","material":"cloth",
             "transform":{"translate":[0,0,2.4],"rotate_deg":[0,180,0],"scale":[1.7,1.2,1]}},
            {"type":"sphere","material":"cloth",
             "transform":{"translate":[-0.55,0.12,1.55],"scale":[0.48,0.48,0.48]}},
            {"type":"sphere","material":"lamp",
             "transform":{"translate":[0.05,0,4.2],"scale":[0.75,0.75,0.75]}}
        ],
        "lights":[{"type":"directional","direction":[-0.45,0.5,-0.75],"radiance":[4.5,4.1,3.6]}],
        "environment":{"type":"constant","color":[0.12,0.15,0.19]}
    })");
    REQUIRE(json);
    auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    bool has_fabric = false;
    for (const auto& m : scene->materials) {
        if (m.type != MAT_FABRIC) continue;
        has_fabric = true;
        CHECK(m.k_extra.y > 0);
        CHECK(m.k_extra.z > 0);
        CHECK(m.hair_params.y > 0);
        CHECK(m.hair_params.w != 0);
    }
    REQUIRE(has_fabric);

    RenderConfig cfg;
    cfg.integrator = IntegratorKind::Adaptive;
    cfg.sampler = SamplerKind::Independent;
    cfg.spp = 128;
    cfg.max_depth = 8;
    auto cpu = render_cpu(AccelScene(*scene), cfg);
    auto gpu = render_metal(*scene, cfg);
    if (!gpu) FAIL(gpu.error());
    const size_t n = cpu.beauty.pixel_count();
    REQUIRE(n == gpu->beauty.pixel_count());
    double error = 0, energy = 0, cpu_lum = 0, gpu_lum = 0;
    for (size_t i = 0; i < n; ++i) {
        const Color3f& c = cpu.beauty.pixels()[i];
        const Color3f& g = gpu->beauty.pixels()[i];
        REQUIRE(c.is_finite());
        REQUIRE(g.is_finite());
        cpu_lum += c.luminance();
        gpu_lum += g.luminance();
        const Color3f d = c - g;
        energy += c.r + c.g + c.b;
        error += std::abs(d.r) + std::abs(d.g) + std::abs(d.b);
    }
    const double cpu_mean = cpu_lum / double(n), gpu_mean = gpu_lum / double(n);
    CAPTURE(cpu_mean, gpu_mean, error, energy);
    REQUIRE(cpu_mean > 0.02);
    REQUIRE(gpu_mean == Approx(cpu_mean).epsilon(0.02));
    REQUIRE(error / energy < 0.003);
}
#endif
