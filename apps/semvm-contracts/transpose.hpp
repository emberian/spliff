#pragma once
#ifdef __APPLE__
#include "../../prover/apple-metal/bit_planes.hpp"
#else
#include <cstdint>

namespace bit_planes {
// Exchange successively larger off-diagonal squares in place. All shifts
// are compile-time constants so the compiler can vectorize adjacent rows.
template<int N = 1> inline void transpose64(uint64_t *p) {
    constexpr uint64_t low = UINT64_MAX / ((uint64_t(1) << N) + 1);
    for (int tile = 0; tile < 64; tile += N * 2) {
        auto a = p + tile, b = a + N;
        for (int j = 0; j < N; ++j) {
            auto swap = ((a[j] >> N) ^ b[j]) & low;
            a[j] ^= swap << N;
            b[j] ^= swap;
        }
    }
    if constexpr (N < 32) transpose64<N * 2>(p);
}
} // namespace bit_planes
#endif
