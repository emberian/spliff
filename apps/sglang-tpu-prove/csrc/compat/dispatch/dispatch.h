// Minimal stand-in for the one libdispatch entry point the shared headers
// use, for hosts without it. Found only through the non-Apple include path.
#pragma once
#include <cstddef>
#include <thread>
#include <vector>

using dispatch_queue_t = void *;
constexpr int QOS_CLASS_USER_INITIATED = 0x19;
inline dispatch_queue_t dispatch_get_global_queue(long, unsigned long) { return nullptr; }

// Runs work(context, i) for i in [0, iterations) and returns when all have finished.
inline void dispatch_apply_f(size_t iterations, dispatch_queue_t, void *context,
                             void (*work)(void *, size_t)) {
    std::vector<std::thread> pool;
    pool.reserve(iterations ? iterations - 1 : 0);
    for (size_t i = 1; i < iterations; ++i)
        pool.emplace_back(work, context, i);
    if (iterations)
        work(context, 0);
    for (auto &t : pool)
        t.join();
}
