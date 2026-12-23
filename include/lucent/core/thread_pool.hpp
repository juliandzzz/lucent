#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace lucent {

// Correct lock-free atomic float add using C++20 std::atomic<float>::compare_exchange_weak
inline void atomic_add_float(std::atomic<float>& target, float delta) noexcept {
    float old_val = target.load(std::memory_order_relaxed);
    while (
        !target.compare_exchange_weak(old_val, old_val + delta, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
}

// Zero-contention work-claiming parallel execution helpers
void parallel_for(uint32_t count, const std::function<void(uint32_t index, uint32_t thread_id)>& fn,
                  uint32_t num_threads = 0);

void parallel_for_tiles(
    uint32_t width, uint32_t height, uint32_t tile_size,
    const std::function<void(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t thread_id)>& fn,
    uint32_t num_threads = 0);

} // namespace lucent
