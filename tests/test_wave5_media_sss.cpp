#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../src/render/subsurface.hpp"

namespace {
using namespace lucent;
using Catch::Approx;

struct Moments {
    double sum = 0, sum2 = 0;
    int n = 0;

    void record(double x) {
        sum += x;
        sum2 += x * x;
        ++n;
    }
    double mean() const { return sum / n; }
    double variance() const { return (sum2 - sum * mean()) / (n - 1); }
    double se() const { return std::sqrt(variance() / n); }
};

constexpr uint32_t res = 128, cells = 32;
constexpr float width = 12.f / cells;

CompiledScene cloud() {
    CompiledScene scene;
    auto& m = scene.media.emplace_back();
    m.type = MEDIUM_HETEROGENEOUS_CLOUD;
    m.bounds_max = {12, 12, 12, 0};
    m.sigma_a = {0.25f, 0.5f, 1, 1};
    m.sigma_s = {5.554f, 2, 0, 5.804f * 0.65f};
    m.grid_idx = 0;
    scene.volume_grids.push_back({res, res, res, 0, LU_INVALID_INDEX, 0.65f, 0, 0});
    scene.volume_voxels.resize(res * res * res);
    for (size_t i = 0; i < scene.volume_voxels.size(); ++i)
        scene.volume_voxels[i] = i % res < 62 ? 0.55f : 0.65f;
    return scene;
}

TEST_CASE("Macro bounds cover trilinear support, including vacuum and the exterior", "[wave5-media-sss][cloud]") {
    auto scene = cloud();
    // Texel 59 lies just outside cell 15, but contributes at its low face (59.53125).
    scene.volume_voxels[(61 * res + 61) * res + 59] = 0;
    scene.media[0].sigma_a.w = 1.5f;
    build_medium_macro_grid(scene, 0, cells, cells, cells);
    REQUIRE(scene.volume_macro_majorants.size() == cells * cells * cells);
    REQUIRE(scene.volume_macro_minorants.size() == scene.volume_macro_majorants.size());
    CHECK(scene.volume_macro_minorants[(15 * cells + 15) * cells + 15] == 0);
    CHECK(scene.volume_macro_minorants[(15 * cells + 15) * cells + 16] > 0);

    float worst = 0, max_border = 0;
    for (uint32_t i = 0; i < cells * cells * cells; ++i) {
        const auto x = i % cells, y = i / cells % cells, z = i / (cells * cells);
        const float lo = scene.volume_macro_minorants[i], hi = scene.volume_macro_majorants[i];
        if (!x || !y || !z || x + 1 == cells || y + 1 == cells || z + 1 == cells)
            max_border = std::max(max_border, std::abs(lo));
        for (int j = 0; j < 27; ++j) {
            Vec3f p{x + (j % 3) * .5f, y + (j / 3 % 3) * .5f, z + (j / 9) * .5f};
            const auto v = eval_medium_point(scene, 0, p * width);
            const float rate = (v.sigma_a + v.sigma_s).max_component();
            worst = std::max({worst, -lo, lo - rate, rate - hi});
        }
    }
    CHECK(max_border == 0);
    CHECK(worst == 0);
}

TEST_CASE("Residual shadow tracking preserves chromatic Beer transmittance with fewer density queries",
          "[wave5-media-sss][volume]") {
    auto scene = cloud();
    build_medium_macro_grid(scene, 0, cells, cells, cells);
    const AccelScene accel(scene);
    const Ray ray{{15 * width, 15.5f * width, 15.5f * width}, {2, 0, 0}, 0, width / 2};
    constexpr int n = 100000, bins = 4096;
    double tau[3]{};
    for (int j = 0; j < bins; ++j) {
        const auto v = eval_medium_point(scene, 0, ray.at((j + .5f) * ray.t_max / bins));
        for (int c = 0; c < 3; ++c)
            tau[c] += (v.sigma_a[c] + v.sigma_s[c]) * double(width) / bins;
    }
    struct Estimate {
        Moments tr[3];
        double queries;
    };
    auto estimate = [&] {
        Sampler rng;
        rng.seed_raw(9154);
        Estimate result{};
        for (int i = 0; i < n; ++i) {
            const auto tr = accel.transmittance(ray, 0, rng);
            for (int c = 0; c < 3; ++c)
                result.tr[c].record(tr[c]);
        }
        // No surfaces or RR: one exponential per density query and one overshoot per ray.
        result.queries = double(rng.dimension() - n) / n;
        return result;
    };
    const auto residual = estimate();
    scene.volume_macro_minorants[(15 * cells + 15) * cells + 15] = 0;
    const auto ordinary = estimate();
    for (int c = 0; c < 3; ++c) {
        const double target = std::exp(-tau[c]);
        CAPTURE(c, target, residual.tr[c].mean(), ordinary.tr[c].mean());
        CHECK(std::abs(residual.tr[c].mean() - target) < 4 * residual.tr[c].se());
        CHECK(std::abs(ordinary.tr[c].mean() - target) < 4 * ordinary.tr[c].se());
    }
    CAPTURE(ordinary.queries, residual.queries, ordinary.tr[0].variance(), residual.tr[0].variance());
    CHECK(ordinary.tr[0].variance() > 5 * residual.tr[0].variance());
    CHECK(ordinary.queries > 3 * residual.queries);
}

TEST_CASE("A zero residual rate still pays Beer once per crossed cell", "[wave5-media-sss][volume]") {
    auto scene = cloud();
    std::ranges::fill(scene.volume_voxels, 0.5f);
    build_medium_macro_grid(scene, 0, cells, cells, cells);
    // Supply exact flat-cell bounds instead of the usual interpolation safety margins.
    for (uint32_t x = 14; x < 18; ++x) {
        const auto i = (15 * cells + 15) * cells + x;
        scene.volume_macro_minorants[i] = scene.volume_macro_majorants[i] = 5.804f / 2;
    }
    const Ray ray{{18 * width, 15.5f * width, 15.5f * width}, {-2, 0, 0}, 0, 2 * width};
    Sampler rng;
    const auto tr = AccelScene(scene).transmittance(ray, 0, rng);
    CHECK(rng.dimension() == 0);
    CHECK(tr.r == Approx(std::exp(-5.804f * 2 * width)));
    CHECK(tr.g == Approx(std::exp(-2.5f * 2 * width)));
    CHECK(tr.b == Approx(std::exp(-2 * width)));
}

TEST_CASE("Uncapped SSS recovers a white furnace and an exact absorbing-sphere solution", "[wave5-media-sss][sss]") {
    const auto json = parse_json(R"({
        "materials":{"wax":{"type":"subsurface","albedo":0.99}},
        "objects":[{"type":"sphere","radius":10,"material":"wax"}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);
    for (float alpha : {1.f, .99f}) {
        // Isotropic transport in optical units has exact outgoing boundary data
        // L(x,w) = exp(k*x)/(1-k*w.x) when alpha*atanh(k) = k. Its value at
        // our entry is one, with k=0 giving the ordinary white furnace.
        const double k = alpha == 1 ? 0 : 0.17251098837834086;
        REQUIRE(alpha * std::atanh(k) == Approx(k));
        const detail::WalkMedium medium{Color3f::white(), Color3f(alpha), 0};
        Sampler rng;
        rng.seed_raw(783);
        Moments flux;
        double tail = 0;
        for (int i = 0; i < 100000; ++i) {
            Ray ray{{0, 0, 10}, {0, 0, -1}};
            auto beta = Color3f::white();
            const auto start = rng.dimension();
            const auto hit = detail::subsurface_walk(accel, rng, 0, medium, ray, beta);
            double score = hit.valid() ? beta.r * std::exp(k * hit.position.x) / (1 - k * ray.dir.x) : 0;
            flux.record(score);
            // Each collision draws a channel, distance, direction pair and (after two) RR.
            // A successful escape adds two more draws, so 64 collisions cost 320 draws.
            if (rng.dimension() - start >= 64 * 5) tail += score;
        }
        CAPTURE(alpha, flux.mean(), flux.se(), tail / flux.n);
        CHECK(std::abs(flux.mean() - 1) < 4 * flux.se());
        CHECK(flux.mean() >= .99);
        CHECK(tail / flux.n > .01);
    }
}

} // namespace
