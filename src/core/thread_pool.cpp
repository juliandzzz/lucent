#include <lucent/core/thread_pool.hpp>

#include <algorithm>

namespace lucent {

void parallel_for(uint32_t count, const std::function<void(uint32_t index, uint32_t thread_id)>& fn,
                  uint32_t num_threads) {
    if (count == 0) return;
    uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    uint32_t workers = num_threads == 0 ? hw : num_threads;
    workers = std::min(workers, count);
    if (workers <= 1) {
        for (uint32_t i = 0; i < count; ++i)
            fn(i, 0u);
        return;
    }
    std::atomic<uint32_t> next_idx{0};
    std::vector<std::jthread> threads;
    threads.reserve(workers);
    for (uint32_t tid = 0; tid < workers; ++tid) {
        threads.emplace_back([&, tid]() {
            while (true) {
                uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= count) break;
                fn(idx, tid);
            }
        });
    }
}

void parallel_for_tiles(
    uint32_t width, uint32_t height, uint32_t tile_size,
    const std::function<void(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t thread_id)>& fn,
    uint32_t num_threads) {
    if (width == 0 || height == 0) return;
    tile_size = std::max(1u, tile_size);
    uint32_t nx = (width + tile_size - 1u) / tile_size;
    uint32_t ny = (height + tile_size - 1u) / tile_size;
    parallel_for(
        nx * ny,
        [&](uint32_t tile_idx, uint32_t tid) {
            uint32_t tx = tile_idx % nx;
            uint32_t ty = tile_idx / nx;
            uint32_t x0 = tx * tile_size;
            uint32_t y0 = ty * tile_size;
            uint32_t x1 = std::min(width, x0 + tile_size);
            uint32_t y1 = std::min(height, y0 + tile_size);
            fn(x0, y0, x1, y1, tid);
        },
        num_threads);
}

} // namespace lucent
