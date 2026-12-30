#pragma once
#include "q36_imma.cuh"

// Each qProduct accumulator covers 1024 rings. Add the two halves in
// R36 before the inverse transform. The shared forward and inverse
// butterflies omit the inverse scale, so divide by eight exactly once.
ENTRY qDigits(const U *parts, int *dst) {
    constexpr int half = 256 * 20 * 64;
    int b = IDX / (half / 2), lane = IDX % 32;
    int r = IDX / 32, k = r % 20, col = r / 20 % 256;
    auto p = parts + b * (2 * half) + (col * 20 + k) * 64 + lane;
    U a = reduceQ(p[0] + p[half]), c = reduceQ(p[32] + p[half + 32]);
    partialQ<true>(a, c);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        U x = productQ(i ? c : a, Q - (Q - 1) / 8);
        S y = S(x) - (x > Q / 2 ? S(Q) : 0);
        int lo = int((y + 131072) & 262143) - 131072;
        int j = ((b * 20 + k) * 512 + col) * 64 + lane + 32 * i;
        dst[j] = lo;
        dst[j + 16384] = int((y - lo) / 262144);
    }
}
