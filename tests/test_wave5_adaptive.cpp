#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/render/integrator.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>

using Catch::Approx;
using namespace lucent;

TEST_CASE("Raised floor precommits the minimax share, including tiny and saturated budgets",
          "[adaptive][wave5-adaptive]") {
    RenderConfig cfg;
    cfg.adaptive_threshold = 0.05f;
    cfg.adaptive_min_spp = 4;
    cfg.adaptive_check_interval = 1;
    for (const uint32_t spp : {1u, 4u, 5u, 6u, 12u, 13u, 36u, 100u}) {
        cfg.spp = spp;
        const AdaptiveEpochs e(cfg);
        CAPTURE(spp, e.base, e.floor_spp, e.capacity);
        if (spp <= 4) {
            CHECK(e.base == spp);
            CHECK(e.capacity == 0);
            CHECK(e.floor_spp == 0);
            CHECK(e.base_share == 1);
            continue;
        }
        REQUIRE(e.base == 4);
        REQUIRE(e.capacity == spp - 4);
        REQUIRE(e.floor_spp == std::min(e.capacity, 8u));
        const double b = e.base, f = e.floor_spp, c = e.capacity, a = e.base_share;
        const double d = b + std::sqrt(f * c);
        CHECK(a == Approx(b / d).margin(1e-7));
        auto inflation = [b](double n, double share) {
            return (b + n) * (share * share / b + (1 - share) * (1 - share) / n);
        };
        const double worst = (b + f) * (b + c) / (d * d);
        CHECK(inflation(f, a) == Approx(worst).margin(1e-6));
        CHECK(inflation(c, a) == Approx(worst).margin(1e-6));
        CHECK(inflation(f, a - 0.01) > worst);
        CHECK(inflation(c, a + 0.01) > worst);
        for (auto n = e.floor_spp; n <= e.capacity; ++n)
            CHECK(inflation(n, a) <= worst + 1e-6);
        CHECK(e.refinement(0, 0, cfg.adaptive_threshold, 0) == e.floor_spp);
        CHECK(e.refinement(0, 1, cfg.adaptive_threshold, 1) == e.capacity);
    }
    cfg.spp = 64;
    cfg.adaptive_min_spp = 32;
    CHECK(AdaptiveEpochs(cfg).base_share == Approx(2. / 3));
    cfg.adaptive_floor_spp = 28;
    CHECK(AdaptiveEpochs(cfg).floor_spp == 28);
    cfg.adaptive_floor_spp = 100000;
    cfg.spp = 100032;
    CHECK(AdaptiveEpochs(cfg).base_share == Approx(32. / 100032));
    cfg.adaptive_floor_spp = 0;
    CHECK(AdaptiveEpochs(cfg).floor_spp == 1);
}

TEST_CASE("Tagged pilot shrinkage preserves budgets and cannot transfer variance across a boundary",
          "[adaptive][wave5-adaptive]") {
    RenderConfig cfg;
    cfg.adaptive_threshold = 0.05f;
    const AdaptiveEpochs e(cfg);
    std::array<AdaptiveEpochs::Pilot, 64> tile{};
    const uint32_t tag = lu_adaptive_tag(3, 0, 1, 0, 4);
    for (auto& p : tile)
        p.state = {1, 0, e.base, tag};
    tile[0].state.m2 = 100;
    tile[1].state.tag = lu_adaptive_tag(4, 0, 1, 0, 4);
    tile[2].state.tag = lu_adaptive_tag(3, 0, -1, 0, 4);
    tile[3].state.tag = lu_adaptive_tag(3, 0, 1, 0, 8);
    tile[4].partial_coverage = true;
    tile[5].state.m2 = 100;
    const auto full = e.refinement_tile(tile, cfg.adaptive_threshold);
    CHECK(std::accumulate(full.begin(), full.end(), 0u) == 2 * e.capacity + 62 * e.floor_spp);
    for (size_t j = 0; j < tile.size(); ++j) {
        REQUIRE(full[j] >= e.floor_spp);
        REQUIRE(full[j] <= e.capacity);
    }
    for (size_t j = 1; j <= 4; ++j)
        CHECK(full[j] == e.floor_spp);

    // A clipped edge tile has only three matching members and one missed glint.
    const auto edge = e.refinement_tile({tile.data(), 7}, cfg.adaptive_threshold);
    CHECK(edge[6] > e.floor_spp);
    CHECK(edge[0] + edge[5] + edge[6] == 2 * e.capacity + e.floor_spp);
    CHECK(edge[0] >= edge[6]);
    CHECK(tile[6].state.m2 == 0);
    const auto singleton = e.refinement_tile({tile.data(), 5}, cfg.adaptive_threshold);
    CHECK(singleton[0] == e.capacity);
}

TEST_CASE("No single sample exchange improves the pooled score at the frozen tag budget",
          "[adaptive][wave5-adaptive]") {
    RenderConfig cfg;
    cfg.adaptive_threshold = 0.1f;
    constexpr std::array m2{0.f, 1.f, 4.f, 50.f, 1e10f, 1e10f, 1e10f, 1e10f, 1e10f};
    const double mean = std::accumulate(m2.begin(), m2.end(), 0.0) / m2.size();
    for (const uint32_t cap : {1u, 2u, 8u, 10u, 32u, 96u, 1000000000u}) {
        cfg.spp = cfg.adaptive_min_spp + cap;
        const AdaptiveEpochs e(cfg);
        std::array<AdaptiveEpochs::Pilot, m2.size()> tile{};
        uint64_t requested = 0;
        for (size_t j = 0; j < tile.size(); ++j) {
            tile[j].state = {1, m2[j], e.base, 0};
            tile[j].hard_share = j % 3 == 0 ? 1.f : 0.f;
            requested += e.refinement(1, m2[j], cfg.adaptive_threshold, tile[j].hard_share);
        }
        const auto counts = e.refinement_tile(tile, cfg.adaptive_threshold);
        CAPTURE(cap, requested);
        CHECK(std::accumulate(counts.begin(), counts.end(), uint64_t{0}) == requested);
        double gain = 0, cost = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < tile.size(); ++j) {
            const double n = counts[j];
            REQUIRE(n >= e.floor_spp);
            REQUIRE(n <= cap);
            const double score = (0.25 * m2[j] + 0.75 * mean) * (1 + 3 * tile[j].hard_share);
            if (n < cap) gain = std::max(gain, score / (n * (n + 1)));
            if (n > e.floor_spp) cost = std::min(cost, score / (n * (n - 1)));
        }
        CHECK(gain <= cost * (1 + 1e-12));
    }
}

TEST_CASE("Enumerating two Bernoulli pilots and their fresh histories verifies W14 at equal spend",
          "[adaptive][wave5-adaptive][unbiased]") {
    RenderConfig cfg;
    cfg.adaptive_min_spp = 4;
    cfg.adaptive_check_interval = 1;
    cfg.adaptive_floor_spp = 2;
    cfg.spp = 12;
    cfg.adaptive_threshold = 0.1f;
    const AdaptiveEpochs e(cfg);
    const double a = e.base_share;
    constexpr double p = 0.1;
    auto mass = [](uint32_t n, uint32_t k) {
        double choose = 1;
        for (uint32_t j = 1; j <= k; ++j)
            choose *= double(n - j + 1) / j;
        return choose * std::pow(p, k) * std::pow(1 - p, n - k);
    };
    auto pilot = [&](uint32_t hits) {
        AdaptiveEpochs::Pilot pixel;
        for (uint32_t i = 0; i < e.base; ++i)
            pixel.state = lu_update_luminance(pixel.state, i < hits ? 1.f : 0.f);
        return pixel;
    };
    std::array<double, 2> mean{}, wrong{};
    double variance = 0, raw_variance = 0;
    for (uint32_t x = 0; x <= e.base; ++x) {
        for (uint32_t y = 0; y <= e.base; ++y) {
            const double history = mass(e.base, x) * mass(e.base, y);
            const std::array tile{pilot(x), pilot(y)};
            const auto counts = e.refinement_tile(tile, cfg.adaptive_threshold);
            uint32_t budget = 0;
            for (size_t i = 0; i < tile.size(); ++i) {
                const auto& s = tile[i].state;
                // The film averages the actual sum, not the rounded Welford mean used for scheduling.
                const double base_hits = i == 0 ? x : y;
                const auto n = counts[i];
                const auto raw = e.refinement(s.mean, s.m2, cfg.adaptive_threshold, 0);
                budget += raw;
                // The other fresh pixel marginalizes to one, so only enumerate this sum.
                for (uint32_t k = 0; k <= n; ++k) {
                    const double weight = history * mass(n, k);
                    const double estimate = a * base_hits / e.base + (1 - a) * k / n;
                    mean[i] += weight * estimate;
                    wrong[i] += weight * (base_hits + k) / (e.base + n);
                    variance += weight * (estimate - p) * (estimate - p);
                }
                raw_variance += history * p * (1 - p) * (a * a / e.base + (1 - a) * (1 - a) / raw);
            }
            REQUIRE(counts[0] + counts[1] == budget);
        }
    }
    for (size_t i = 0; i < mean.size(); ++i) {
        CHECK(std::abs(mean[i] - p) < 1e-13);
        CHECK(std::abs(wrong[i] - p) > 0.005);
    }
    CAPTURE(variance, raw_variance);
    CHECK(variance < 0.95 * raw_variance);
}

TEST_CASE("CPU freezes each clipped tile before tracing any independent refinement prefixes",
          "[adaptive][wave5-adaptive]") {
    // A unit emitter halfway to focus: all lamp hits share a material, normal and depth bin.
    const auto json = parse_json(R"({
        "camera":{"type":"thinlens","width":9,"height":9,"eye":[0,0,2.2],"target":[0,0,0],
                  "fov":1,"aperture_radius":0.1,"focus_distance":2.2},
        "materials":{"lamp":{"type":"emissive","emission":[1,1,1]}},
        "objects":[{"type":"rectangle","material":"lamp","transform":{"translate":[0,0,1.1],
                    "scale":[0.016,0.016,1]}}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);
    RenderConfig cfg;
    cfg.num_threads = 2;
    cfg.sampler = SamplerKind::Independent;
    cfg.max_depth = 1;
    cfg.output_aovs = false;
    cfg.spp = 12;
    cfg.adaptive_min_spp = 4;
    cfg.adaptive_floor_spp = 2;
    cfg.adaptive_check_interval = 1;
    cfg.adaptive_threshold = 0.1f;
    const AdaptiveEpochs e(cfg);
    AdaptiveStats stats;
    const auto film = render_cpu(accel, cfg, &stats);
    auto uniform = [&](uint32_t spp, uint32_t seed) {
        auto ref = cfg;
        ref.adaptive_threshold = 0;
        ref.spp = spp;
        ref.seed = seed;
        return render_cpu(accel, ref).beauty;
    };
    const auto first = uniform(1, cfg.seed), base = uniform(e.base, cfg.seed);
    std::array<Image, 9> fresh;
    for (uint32_t n = e.floor_spp; n <= e.capacity; ++n)
        fresh[n] = uniform(n, e.seed);
    uint64_t expected_samples = 0;
    bool redistributed = false;
    for (uint32_t y = 0; y < 9; y += 8) {
        for (uint32_t x = 0; x < 9; x += 8) {
            std::array<AdaptiveEpochs::Pilot, 64> tile{};
            const auto width = std::min(8u, 9 - x), size = width * std::min(8u, 9 - y);
            for (uint32_t j = 0; j < size; ++j) {
                const uint32_t u = x + j % width, v = y + j / width;
                const float p = base.at(u, v).r;
                tile[j].state = {p, e.base * p * (1 - p), e.base, uint32_t(first.at(u, v).r > 0)};
            }
            const auto counts = e.refinement_tile({tile.data(), size}, cfg.adaptive_threshold);
            for (uint32_t j = 0; j < size; ++j) {
                const uint32_t u = x + j % width, v = y + j / width, n = counts[j];
                const auto& s = tile[j].state;
                redistributed |= n != e.refinement(s.mean, s.m2, cfg.adaptive_threshold, 0);
                const float expected = s.mean * e.base_share + fresh[n].at(u, v).r * (1 - e.base_share);
                CHECK(film.beauty.at(u, v).r == Approx(expected).margin(1e-6));
                expected_samples += e.base + n;
            }
        }
    }
    CHECK(redistributed);
    CHECK(stats.total_samples == expected_samples);
}
