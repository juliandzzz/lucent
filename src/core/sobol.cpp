#include <lucent/core/sampler.hpp>

#include <algorithm>
#include <array>
#include <random>

namespace lucent {

SobolPages SobolPages::fresh() {
    std::random_device entropy;
    return draw(entropy);
}

const sobol::Mask& sobol::blue_mask() {
    // Rank a toroidal discrete Laplacian of white noise at its median. Break ties
    // by pixel ID so every bitplane is balanced and reproducible across hosts.
    static const Mask mask = [] {
        Mask result{};
        constexpr Word count = Side * Side;
        std::array<Word, count> rank;
        for (Word plane = 0; plane < Camera * 8; ++plane) {
            auto white = [plane](Word x, Word y) {
                return int(hash(plane * count + (y % Side) * Side + x % Side) >> 16);
            };
            for (Word i = 0; i < count; ++i) {
                const Word x = i % Side, y = i / Side;
                const int laplacian =
                    4 * white(x, y) - white(x + 1, y) - white(x - 1, y) - white(x, y + 1) - white(x, y - 1);
                rank[i] = Word(laplacian + 4 * 65536) * count + i;
            }
            std::nth_element(rank.begin(), rank.begin() + count / 2, rank.end());
            for (Word i = count / 2; i < count; ++i)
                result.tile[plane / 8][rank[i] % count] |= 1u << (plane % 8);
        }
        return result;
    }();
    return mask;
}

} // namespace lucent
