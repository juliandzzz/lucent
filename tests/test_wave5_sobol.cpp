#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lucent/render/integrator.hpp>

#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <numbers>

using Catch::Approx;
using namespace lucent;

TEST_CASE("Sobol CPU/Metal reference words cover camera, first bounce and last pair", "[wave5-sobol][sampler]") {
    STATIC_REQUIRE(sizeof(sobol::Tables) <= 40 * 1024);
    constexpr uint32_t dimensions[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 126, 127};
    auto check = [&](Vec2i pixel, uint32_t index, uint32_t seed, std::array<uint32_t, 16> expected) {
        Sampler s(SamplerKind::Sobol, seed);
        s.start_pixel_sample(pixel, index);
        for (size_t i = 0; i < expected.size(); ++i) {
            CAPTURE(index, dimensions[i]);
            CHECK(s.at_1d(dimensions[i]) == float(expected[i]) * 0x1p-24f);
        }
    };
    // Reference uses v ^= v >> 1 on every column, independently of the butterfly.
    check({0, 0}, 0, 1337,
          {15196183, 10787993, 9690519, 10426204, 16233327, 2279544, 12007802, 9858956, 1453891, 12357153, 454730,
           8174029, 6191916, 12263594, 3856848, 3461421});
    check({71, 129}, 17, 1337,
          {6441722, 14822470, 11546701, 12656649, 1070967, 6429776, 1420876, 14349029, 6048317, 15714497, 3493910,
           3590434, 13272538, 2006553, 681584, 1183484});
    check({310, 25}, 0xfffffffeu, 0x9fe593a1u,
          {4070241, 14556190, 12847743, 2318265, 5250131, 10312376, 4330557, 9441409, 2957318, 11515748, 3430733,
           12428021, 4404178, 12728394, 4405329, 14128253});
}

TEST_CASE("Every aligned Sobol block covers every dyadic rectangle shape", "[wave5-sobol][sampler]") {
    for (bool blue : {false, true}) {
        Sampler s(SamplerKind::Sobol, 41, 128, blue);
        for (uint32_t n : {16u, 64u, 128u}) {
            const int m = std::bit_width(n) - 1;
            for (uint32_t first : {0u, 3 * n}) {
                for (uint32_t d = 0; d < sobol::Dimensions; d += 2) {
                    std::array<std::bitset<128>, 8> cells{};
                    for (uint32_t i = first; i < first + n; ++i) {
                        s.start_pixel_sample({137, 12}, i);
                        const auto u = s.at_2d(d);
                        for (int a = 0; a <= m; ++a) {
                            const uint32_t columns = 1u << a, rows = n / columns;
                            cells[a].set(uint32_t(u.y * rows) * columns + uint32_t(u.x * columns));
                        }
                    }
                    CAPTURE(d, n, first, blue);
                    for (int a = 0; a <= m; ++a)
                        CHECK(cells[a].count() == n);
                }
            }
        }
    }
}

TEST_CASE("Odd cursor aligns pairs; variable work cannot steal a Sobol bounce", "[wave5-sobol][sampler]") {
    Sampler s(SamplerKind::Sobol, 31), pcg(SamplerKind::Independent, 31);
    s.start_pixel_sample({11, 12}, 123);
    pcg.start_pixel_sample({11, 12}, 123);
    CHECK(s.next_1d() == s.at_1d(0));
    const auto lens = s.next_2d();
    CHECK(lens.x == s.at_1d(2));
    CHECK(lens.y == s.at_1d(3));
    const auto d = sobol::bounce(2, sobol::Scatter);
    const auto before = s.at_2d(d);
    s.start_auxiliary();
    for (int i = 0; i < 17; ++i)
        CHECK(s.next_1d() == pcg.next_1d());
    CHECK(before.x == s.at_2d(d).x);
    CHECK(before.y == s.at_2d(d).y);
    CHECK(s.at_1d(sobol::bounce(16, sobol::Ticket)) == pcg.next_1d());
    CHECK(s.at_1d(sobol::bounce(0xffffffffu, sobol::Ticket)) == pcg.next_1d());
}

TEST_CASE("Fixed-pixel Sobol marginals and film/lens joint projection", "[wave5-sobol][sampler]") {
    constexpr int reps = 32768;
    for (bool blue : {false, true}) {
        double sum = 0, sum2 = 0, joint = 0;
        for (int i = 0; i < reps; ++i) {
            Sampler s(SamplerKind::Sobol, hash_u32(i), 512, blue);
            s.start_pixel_sample({39, 81}, 7);
            const double x = s.next_1d();
            sum += x;
            sum2 += x * x;
            if (i >= 512) continue;
            double hits = 0;
            for (uint32_t j = 0; j < 512; ++j) {
                s.start_pixel_sample({39, 81}, j);
                hits += s.at_1d(0) < .5f && s.at_1d(2) < .5f;
            }
            joint += std::pow(hits / 512 - .25, 2);
        }
        CHECK(sum / reps == Approx(.5).margin(.008));
        CHECK((sum2 / reps - std::pow(sum / reps, 2)) == Approx(1.0 / 12).margin(.002));
        CHECK(std::sqrt(joint / 512) < .03);
    }
}

TEST_CASE("W14 uses independent pages even for a one-point refinement", "[wave5-sobol][sampler]") {
    RenderConfig cfg;
    cfg.sampler = SamplerKind::Sobol;
    cfg.spp = 96;
    cfg.adaptive_threshold = .1f;
    const AdaptiveEpochs automatic(cfg);
    REQUIRE(automatic.pages);
    const auto& a = automatic.pages->base();
    const auto& b = automatic.pages->refinement();
    CHECK(a.seed != automatic.seed);
    CHECK(b.seed == automatic.seed);
    for (uint32_t d = 0; d < sobol::Dimensions; ++d) {
        CHECK(a.index[d / 2] != b.index[d / 2]);
        CHECK(a.owen[d] != b.owen[d]);
        CHECK(a.shift[d] != b.shift[d]);
    }

    // A hit in the base prefix asks for N=64; a miss asks for N=1. Check both
    // conditional means, not just a small unconditional sample correlation.
    PCG32 tape(5153);
    auto word = [&] { return tape.next_uint(); };
    constexpr int reps = 65536;
    int large = 0;
    double small_sum = 0, large_sum = 0, weighted = 0;
    for (int i = 0; i < reps; ++i) {
        const auto pages = SobolPages::draw(word);
        cfg.sobol_pages = &pages;
        const AdaptiveEpochs e(cfg);
        auto hits = [](const sobol::Page& p, uint32_t n) {
            Sampler s(p);
            double count = 0;
            for (uint32_t j = 0; j < n; ++j) {
                s.start_pixel_sample({4, 9}, j);
                count += s.next_1d() < .01f;
            }
            return count / n;
        };
        const double x = hits(e.pages->base(), e.base);
        const double y = hits(e.pages->refinement(), x > 0 ? e.capacity : 1);
        if (x > 0) {
            ++large;
            large_sum += y;
        } else {
            small_sum += y;
        }
        weighted += e.base_share * x + (1 - e.base_share) * y;
    }
    CHECK(large_sum / large == Approx(.01).margin(.0004));
    CHECK(small_sum / (reps - large) == Approx(.01).margin(.002));
    CHECK(weighted / reps == Approx(.01).margin(.0005));
}

TEST_CASE("Adaptive render replays the chosen page at local index zero", "[wave5-sobol]") {
    // The rectangle covers the lower half of a single pixel; only the upper
    // half sees the unit sky. Every 32-point base therefore contributes 0.5.
    const auto json = parse_json(R"({
        "camera":{"width":1,"height":1,"eye":[0,0,2],"target":[0,0,0],"fov":10},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"black":{"type":"diffuse","albedo":[0,0,0]}},
        "objects":[{"type":"rectangle","material":"black","transform":{"translate":[0,-1,0]}}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    const AccelScene accel(*scene);
    PCG32 tape(5154);
    auto word = [&] { return tape.next_uint(); };
    auto visible = [](const sobol::Page& page) {
        Sampler s(page);
        s.start_pixel_sample({0, 0}, 0);
        return s.next_2d().y < .5f ? 1.f : 0.f;
    };
    for (int i = 0; i < 8; ++i) {
        const auto pages = SobolPages::draw(word);
        RenderConfig cfg;
        cfg.sampler = SamplerKind::Sobol;
        cfg.sobol_pages = &pages;
        cfg.max_depth = 1;
        cfg.output_aovs = false;
        cfg.spp = 1;
        CHECK(render_cpu(accel, cfg).beauty.at(0, 0).r == visible(pages.base()));
        cfg.spp = 96;
        cfg.adaptive_threshold = 1;
        cfg.adaptive_floor_spp = 1;
        AdaptiveStats stats;
        const auto film = render_cpu(accel, cfg, &stats);
        CHECK(stats.total_samples == 33);
        CHECK(film.beauty.at(0, 0).r == Approx(.8 * .5 + .2 * visible(pages.refinement())));
    }
}

TEST_CASE("Sobol reduces 128-spp pupil and high-prime glossy MSE versus Halton", "[wave5-sobol][sampler]") {
    constexpr double sigma = .084, pi = std::numbers::pi;
    const double pupil = pi * .44 * .44;
    const double gloss = 2 * pi * sigma * sigma * std::pow(std::erf(.5 / (std::sqrt(2.) * sigma)), 2);
    auto mse = [&](SamplerKind kind) {
        std::array<double, 2> error{};
        for (int i = 0; i < 768; ++i) {
            Sampler s(kind, hash_u32(i + 5151), 128);
            double a = 0, b = 0;
            for (uint32_t j = 0; j < 128; ++j) {
                s.start_pixel_sample({0, 0}, j);
                (void)s.next_2d();
                const auto lens = s.next_2d();
                double x = lens.x - .5, y = lens.y - .5;
                if (x * x + y * y < .44 * .44) a += 1 + .6 * x + .4 * y;
                for (int d = 4; d < 10; ++d)
                    (void)s.next_1d();
                const auto u = s.next_2d();
                x = u.x - .5;
                y = u.y - .5;
                b += std::exp(-(x * x + y * y) / (2 * sigma * sigma));
            }
            error[0] += std::pow(a / 128 - pupil, 2) / 768;
            error[1] += std::pow(b / 128 - gloss, 2) / 768;
        }
        return error;
    };
    const auto q = mse(SamplerKind::Sobol), h = mse(SamplerKind::Halton);
    CAPTURE(h, q);
    CHECK(h[0] / q[0] > 1.25);
    CHECK(h[1] / q[1] > 32);
}

TEST_CASE("Blue mask attenuates low-frequency film error across tile seams", "[wave5-sobol][sampler]") {
    // Power after an 8x8 box low-pass, offset so blocks straddle tile boundaries.
    auto power = [](bool blue) {
        std::array<double, 3> energy{};
        for (uint32_t seed = 0; seed < 16; ++seed) {
            Sampler s(SamplerKind::Sobol, hash_u32(seed), 16, blue);
            for (int by = 4; by < 68; by += 8) {
                for (int bx = 4; bx < 68; bx += 8) {
                    std::array<double, 3> block{};
                    for (int y = by; y < by + 8; ++y) {
                        for (int x = bx; x < bx + 8; ++x) {
                            double sum = 0;
                            for (uint32_t j = 0; j < 16; ++j) {
                                s.start_pixel_sample({x, y}, j);
                                sum += s.next_1d() - .5;
                                if (j == 0) block[0] += sum;
                                if (j == 3) block[1] += sum;
                                if (j == 15) block[2] += sum;
                            }
                        }
                    }
                    for (int k = 0; k < 3; ++k)
                        energy[k] += block[k] * block[k];
                }
            }
        }
        return energy;
    };
    const auto white = power(false), blue = power(true);
    for (int k = 0; k < 3; ++k)
        CHECK(white[k] / blue[k] > 1.4);
}

TEST_CASE("Sobol conserves a raw 0.80 diffuse white furnace", "[wave5-sobol][furnace]") {
    const auto json = parse_json(R"({
        "render":{"sampler":"sobol"},
        "camera":{"width":16,"height":16,"eye":[0,0,2],"target":[0,0,0],"fov":10},
        "environment":{"type":"constant","color":[1,1,1]},
        "materials":{"floor":{"type":"diffuse","albedo":[0.8,0.8,0.8]}},
        "objects":[{"type":"rectangle","material":"floor","transform":{"scale":[4,4,1]}}]
    })");
    REQUIRE(json);
    const auto scene = load_scene_from_json(*json, {});
    REQUIRE(scene);
    RenderConfig cfg;
    cfg.sampler = parse_sampler_kind(scene->default_sampler);
    REQUIRE(cfg.sampler == SamplerKind::Sobol);
    cfg.spp = 128;
    cfg.unified_bidirectional = false;
    cfg.output_aovs = false;
    const auto image = render_cpu(AccelScene(*scene), cfg);
    double sum = 0;
    for (auto v : image.beauty.pixels())
        sum += v.luminance();
    CHECK(sum / image.beauty.pixel_count() == Approx(.8).margin(.01));
}
