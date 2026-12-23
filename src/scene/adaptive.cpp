#include <lucent/scene/render_config.hpp>

#include <bit>
#include <cassert>

namespace lucent {
namespace {

struct Member {
    size_t index;
    double score, priority;
};

// Spend the raw threshold budget within its tag. A sample after n draws saves
// score / (n * (n + 1)); search the reciprocal price, then break ties in raster order.
void apportion(std::span<Member> group, uint64_t budget, const AdaptiveEpochs& epochs,
               std::array<uint32_t, AdaptiveEpochs::tile_area>& counts) {
    const auto floor = epochs.floor_spp, cap = epochs.capacity;
    if (group.size() == 1 || budget == floor * group.size() || budget == cap * group.size()) return;

    double total = 0;
    for (const auto& m : group) {
        if (!std::isfinite(m.priority)) return;
        total += m.score;
    }
    if (!(total > 0) || !std::isfinite(total)) return;
    // Same B for every pixel: the common variance denominator B-1 cancels.
    const double prior = 0.75 * total / group.size();
    for (auto& m : group)
        m.score = (0.25 * m.score + prior) * m.priority;

    auto demand = [&](double price, const Member& m) {
        const double n = 0.5 + std::sqrt(0.25 + m.score * price);
        return uint32_t(std::clamp(n, double(floor), double(cap)));
    };
    double lo = 0, hi = double(cap) * cap / prior;
    // The prior bounds max(score)/prior by 4 * (1 + 64/3). Bisect until at most
    // one marginal per member is unresolved (including exact ties).
    for (int step = 0; step < 2 * std::bit_width(cap) + 7; ++step) {
        const double mid = (lo + hi) / 2;
        uint64_t sum = 0;
        for (const auto& m : group)
            sum += demand(mid, m);
        if (sum <= budget)
            lo = mid;
        else
            hi = mid;
        if (sum == budget) break;
    }
    for (const auto& m : group) {
        const auto n = demand(lo, m);
        counts[m.index] = n;
        budget -= n;
    }
    while (budget > 0) {
        double best = -1;
        size_t next = 0;
        for (const auto& m : group) {
            const double n = counts[m.index];
            if (n == cap) continue;
            const double gain = m.score / (n * (n + 1));
            if (gain > best) {
                best = gain;
                next = m.index;
            }
        }
        ++counts[next];
        --budget;
    }
}

} // namespace

std::array<uint32_t, AdaptiveEpochs::tile_area> AdaptiveEpochs::refinement_tile(std::span<const Pilot> tile,
                                                                                float threshold) const {
    assert(tile.size() <= tile_area);
    std::array<uint32_t, tile_area> counts{};
    std::array<Member, tile_area> members;
    for (size_t i = 0; i < tile.size(); ++i) {
        if (counts[i]) continue;
        uint64_t budget = 0;
        size_t size = 0;
        for (size_t j = i; j < tile.size(); ++j) {
            const auto& p = tile[j];
            if (p.state.tag != tile[i].state.tag || p.partial_coverage != tile[i].partial_coverage) continue;
            const auto& state = p.state;
            counts[j] = refinement(state.mean, state.m2, threshold, p.hard_share);
            budget += counts[j];
            members[size++] = {j, std::max(state.m2, 0.0f), priority(p.hard_share)};
        }
        apportion({members.data(), size}, budget, *this, counts);
    }
    return counts;
}

} // namespace lucent
