#include "denoising_fixture.hpp"

#include <lucent/render/bsdf.hpp>
#include <lucent/scene/mmlt.hpp>

#include <array>
#include <cmath>
#include <vector>

using Catch::Approx;
using namespace lucent;

namespace {

struct Moments {
    double mean = 0, m2 = 0;
    uint32_t n = 0;

    void add(double x) {
        const auto d = x - mean;
        mean += d / ++n;
        m2 += d * (x - mean);
    }
    double variance() const { return m2 / (n - 1); }
    double se() const { return std::sqrt(variance() / n); }
};

RenderConfig raw(uint32_t spp, uint32_t depth) {
    RenderConfig cfg;
    cfg.unified_bidirectional = false;
    cfg.sampler = SamplerKind::Independent;
    cfg.spp = spp;
    cfg.max_depth = cfg.rr_start_depth = depth;
    cfg.firefly_clamp = cfg.adaptive_threshold = 0;
    return cfg;
}

// One paired observation per pixel. The small field of view isolates the chosen angular regime.
struct Comparison {
    Moments old, split, difference;
    Color3f mean_rgb;
    double gain() const { return old.variance() / split.variance(); }
};

Comparison compare(const CompiledScene& scene, RenderConfig cfg) {
    const AccelScene accel(scene);
    const auto split = render_cpu(accel, cfg);
    cfg.primary_splitting = false;
    const auto old = render_cpu(accel, cfg);
    Comparison c;
    if (scene.camera.width <= 8) test::check_split_energy(split);
    for (size_t i = 0; i < old.beauty.pixel_count(); ++i) {
        const auto a = old.beauty.pixels()[i].luminance(), b = split.beauty.pixels()[i].luminance();
        c.mean_rgb += split.beauty.pixels()[i];
        c.old.add(a);
        c.split.add(b);
        c.difference.add(b - a);
    }
    c.mean_rgb /= float(split.beauty.pixel_count());
    CAPTURE(c.old.mean, c.split.mean, c.difference.se(), c.gain());
    REQUIRE(c.split.mean > 0);
    CHECK(std::abs(c.difference.mean) < 4 * c.difference.se() + 1e-7);
    return c;
}

CompiledScene pane() {
    return test::aov_scene(R"({
        "camera":{"width":128,"height":128,"eye":[0,0,1],"target":[0,0,0],"fov":0.1},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"glass":{"type":"dielectric","ior":1.6},
                     "lamp":{"type":"emissive","emission":[8,8,8]}},
        "objects":[{"type":"rectangle","material":"glass"},
                   {"type":"rectangle","material":"lamp","transform":{"translate":[0,0,2],"rotate_deg":[0,180,0]}}]
    })");
}

TEST_CASE("Primary glass splits at the incident Fresnel gate and updates Welford once", "[wave5-split]") {
    auto scene = pane();
    auto noisy = raw(1, 2);
    noisy.rr_start_depth = 1; // Both suffixes keep their original, unweighted roulette probability.
    const auto c = compare(scene, noisy);
    const double r = std::pow(0.6 / 2.6, 2);
    const double truth = 8 * r + (1 - r) / 2.56;
    CAPTURE(c.gain());
    CHECK(std::abs(c.split.mean - truth) < 4 * c.split.se());
    CHECK(c.gain() > 5);

    scene.camera.width = scene.camera.height = 4;
    RenderConfig cfg = raw(32, 2);
    cfg.adaptive_threshold = 0.1f;
    cfg.adaptive_min_spp = cfg.adaptive_check_interval = 8;
    cfg.adaptive_floor_spp = 2;
    AdaptiveStats stats;
    const auto film = render_cpu(AccelScene(scene), cfg, &stats);
    test::check_split_energy(film);
    CHECK(stats.total_samples == 16 * (8 + 2));
    CHECK(film.rse.at(0, 0).r < 1e-5);
    CHECK(film.specular().at(0, 0).r == Approx(truth).margin(2e-6));
    CHECK(film.transmission().at(0, 0).is_black());
}

TEST_CASE("An indirect off-axis lamp behind a mirror isolates the mist tail", "[wave5-split]") {
    // The film sees the dark back of the lamp. The specular return from z=-1 sees its
    // emitting side at 45 mrad, with no competing direct-light proposal at the mirror.
    const auto scene = test::aov_scene(R"({
        "camera":{"width":128,"height":128,"eye":[0,0,1],"target":[0,0,0],"fov":0.05},
        "materials":{
            "mist":{"type":"wave_optics","ior":1.333,"transmission":0.999,"particle_radius_um":6.3,
                    "packing_fraction":0.27,"polydispersity":0.07,"haze":0.021,"roughness":0.006},
            "mirror":{"type":"conductor","albedo":[1,1,1]},
            "lamp":{"type":"emissive","emission":[1000,1000,1000]}},
        "objects":[{"type":"rectangle","material":"mist"},
                   {"type":"rectangle","material":"mirror","transform":{"translate":[0,0,-1]}},
                   {"type":"rectangle","material":"lamp","transform":{"translate":[0,0.0855,-0.1],
                    "rotate_deg":[0,180,0],"scale":[0.0285,0.0285,1]}}]
    })");
    const auto c = compare(scene, raw(16, 3));
    CAPTURE(c.gain());
    CHECK(c.gain() > 5);
}

TEST_CASE("A coated film under a finite sun keeps the original NEE competitor", "[wave5-split]") {
    const auto scene = test::aov_scene(R"({
        "camera":{"width":96,"height":96,"eye":[0,0,1],"target":[0,0.2,0],"fov":0.1},
        "environment":{"type":"physical_sky","sun_direction":[0,0.2,-1],"sun_angular_radius_deg":2,
                       "sun_radiance":[100,100,100],"turbidity":2},
        "materials":{"mist":{"type":"wave_optics","ior":1.52,"transmission":0.96,"haze":0.08,
                            "film_ior":1.38,"film_thickness_nm":100,"roughness":0.11}},
        "objects":[{"type":"rectangle","material":"mist"}]
    })");
    REQUIRE(scene.env_light_idx < scene.lights.size());
    const auto& sky = scene.lights[scene.env_light_idx];
    REQUIRE(sky.type == LIGHT_PHYSICAL_SKY);
    REQUIRE(length(from_gpu_vec3(sky.dir_power) - normalize(Vec3f{0, 0.2f, -1})) < 1e-6f);
    REQUIRE(sky.dir_power.w == Approx(deg_to_rad(2)));
    REQUIRE(lu_wave_coated(scene.materials[scene.instances[0].material_idx].eta));
    const auto c = compare(scene, raw(8, 2));
    CHECK(c.split.mean > 10);
}

TEST_CASE("A hero-dependent suffix rejects packet-marginal fork weights", "[wave5-split]") {
    auto scene = test::aov_scene(R"({
        "materials":{"mist":{"type":"wave_optics","ior":1.58,"transmission":0.9,"haze":0.3,
                      "film_ior":1.38,"film_thickness_nm":360,"roughness":0.06}},
        "objects":[{"type":"rectangle","material":"mist"}]
    })");
    SurfaceHit hit;
    hit.material_idx = scene.instances[0].material_idx;
    const Vec3f wo{0, 0, 1};
    PCG32 rng(7703);
    Moments difference, wrong;
    double max_error = 0;
    for (unsigned i = 0; i < 65536; ++i) {
        const float hero = hwss_lambda(410, i % 4);
        double estimate = 0, packet_estimate = 0;
        for (auto event : {ForkEvent::Ordinary, ForkEvent::Ballistic, ForkEvent::Haze}) {
            const Vec2f u{rng.next_float(), rng.next_float()};
            const float choice = rng.next_float();
            float weight = 1;
            const auto bs = event == ForkEvent::Ordinary
                                ? sample_bsdf(scene, hit, wo, u, choice, TransportMode::Radiance, hero)
                                : sample_fork_bsdf(scene, hit, wo, u, choice, hero, event, weight);
            if (!bs.is_valid()) continue;
            HwssPacket packet{.active = true};
            for (unsigned k = 0; k < 4; ++k) {
                const auto e = eval_bsdf(scene, hit, wo, bs.wi, TransportMode::Radiance, hwss_lambda(hero, k));
                packet.pdf[k] = e.pdf;
                packet.w[k] = e.value.r;
            }
            const double marginal = packet.sum_pdf() / 4;
            // A continuation that accepts only heroes favoured over the packet mean.
            const double suffix = bs.pdf > 1.15 * marginal ? packet.rgb(hero).luminance() : 0;
            if (event == ForkEvent::Ordinary) {
                estimate -= suffix;
                packet_estimate -= suffix;
                continue;
            }
            auto& haze = scene.materials[hit.material_idx].k_extra.z;
            const auto original = haze;
            haze = 0;
            const auto b = eval_bsdf(scene, hit, wo, bs.wi, TransportMode::Radiance, hero).pdf;
            haze = 1;
            const auto a = eval_bsdf(scene, hit, wo, bs.wi, TransportMode::Radiance, hero).pdf;
            haze = original;
            max_error = std::max(max_error, std::abs(double(weight) * (a + b) / packet.pdf[0] - 1));
            estimate += weight * suffix;
            packet_estimate += marginal / (a + b) * suffix;
        }
        difference.add(estimate);
        wrong.add(packet_estimate);
    }
    CAPTURE(difference.mean, difference.se(), wrong.mean, wrong.se());
    CHECK(max_error < 2e-6);
    CHECK(std::abs(difference.mean) < 4 * difference.se());
    CHECK(wrong.mean < -8 * wrong.se());
}

TEST_CASE("Unclamped sphere and mist furnace conserve six-pass energy", "[wave5-split][furnace]") {
    for (const auto& scene : {test::aov_scene(R"({
             "camera":{"width":8,"height":8,"eye":[0,0,3],"target":[0,0,0],"fov":18},
             "environment":{"type":"constant","color":[1,1,1]},
             "materials":{"glass":{"type":"dielectric","ior":1.52}},
             "objects":[{"type":"sphere","material":"glass"}]} )"),
                              test::aov_scene(R"({
             "camera":{"width":8,"height":8,"eye":[0,0,1],"target":[0,0,0],"fov":18},
             "environment":{"type":"constant","color":[1,1,1]},
             "materials":{"mist":{"type":"wave_optics","transmission":1,"haze":0.021,"roughness":0.006}},
             "objects":[{"type":"rectangle","material":"mist"}]} )")}) {
        auto cfg = raw(1024, 12);
        cfg.rr_start_depth = 4;
        const auto c = compare(scene, cfg);
        for (int k = 0; k < 3; ++k) {
            CHECK(c.mean_rgb[k] >= 0.80f);
            CHECK(c.mean_rgb[k] == Approx(1).margin(0.04));
        }
    }
    const auto scene = test::denoising_scene();
    const auto film = render_cpu(AccelScene(scene), raw(128, 8));
    test::check_split_energy(film);
    CHECK(film.transmission().at(7, 7).r > 0);
    CHECK(film.specular().at(7, 7).r > 0);
}

TEST_CASE("One fork precommits glass or film and has disjoint bounded slots", "[wave5-split]") {
    auto cfg = raw(8, 6);
    std::array<GpuMaterial, 2> materials{};
    materials[0].type = MAT_DIELECTRIC;
    materials[1].type = MAT_WAVE_OPTICS;
    materials[1].k_extra.z = 0.021f;
    const EyeForkPlan plan(cfg, materials);
    CHECK(plan.policy(0) == ForkPolicy::FirstEligible);
    CHECK(plan.policy(1) == ForkPolicy::ReserveFilm);
    CHECK(lu_split_glass(plan.policy(0), 0, MAT_DIELECTRIC, 1));
    CHECK_FALSE(lu_split_glass(plan.policy(1), 0, MAT_DIELECTRIC, 1));
    CHECK_FALSE(lu_split_glass(plan.policy(0), 0, MAT_DIELECTRIC, 1.01f));
    CHECK_FALSE(lu_split_glass(plan.policy(0), 1, MAT_DIELECTRIC, 0));
    CHECK_FALSE(lu_split_glass(plan.policy(0), 0, MAT_ROUGH_DIELECTRIC, 0));
    CHECK(lu_fork_event(0.039f, false, 0) == ForkEvent::Ordinary);
    CHECK(lu_fork_event(0.04f, false, 0) == ForkEvent::Reflect);
    CHECK(lu_fork_event(0.961f, false, 0) == ForkEvent::Ordinary);
    CHECK(lu_fork_event(1, false, 0) == ForkEvent::Ordinary);
    CHECK_FALSE(lu_split_film(MAT_WAVE_OPTICS, 0));
    CHECK_FALSE(lu_split_film(MAT_WAVE_OPTICS, 1));
    cfg.firefly_clamp = 1;
    CHECK(EyeForkPlan(cfg, materials).policy(0) == ForkPolicy::Disabled);
    for (uint32_t capacity : {3u, 4u, 5u, 63u, 64u, 262144u, 1048576u}) {
        const uint32_t roots = uint32_t(plan.root_capacity(capacity));
        const uint32_t used = lu_slot_count(roots, roots);
        REQUIRE(used <= capacity);
        std::vector<uint8_t> slots(capacity + 1);
        for (uint32_t r = 0; r < roots; ++r) {
            ++slots[r];
            for (uint32_t j = 0; j < 2; ++j)
                ++slots.at(lu_child_slot(r, roots, j));
        }
        CHECK(std::count(slots.begin(), slots.end(), 1) == used);
        CHECK(slots.back() == 0);
        for (uint32_t shadows : {1u, 2u}) {
            const auto events = (1 + shadows) * capacity;
            const auto retain = events - shadows * used;
            CHECK(uint64_t(retain) + uint64_t(shadows) * used <= events);
        }
    }
}

TEST_CASE("Child shifts and PCG tails replay only their own Sobol epoch", "[wave5-split]") {
    PCG32 tape(6582);
    auto words = [&] { return tape.next_uint(); };
    const auto pages = SobolPages::draw(words);
    auto run = [](const sobol::Page& p) {
        Sampler parent(p);
        parent.start_pixel_sample({11, 8}, 19);
        parent.start_auxiliary();
        auto child = parent.fork();
        auto d = sobol::bounce(2, sobol::Coin);
        CHECK(child.at_1d(d) != parent.at_1d(d));
        CHECK(child.at_1d(d) == sobol::sample(19, d, p.child_seed, sobol::child_pixel(11 * 73856093u ^ 8 * 19349663u),
                                              0, &p, nullptr, true));
        return std::array{child.at_1d(d), child.at_1d(sobol::bounce(16, sobol::Scatter))};
    };
    const auto a = run(pages.base()), b = run(pages.refinement());
    CHECK(a == run(pages.base()));
    CHECK(a[0] != b[0]);
    CHECK(a[1] != b[1]);
}

} // namespace
