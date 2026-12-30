#pragma once
#include <immintrin.h>

// Each byte selects the signed sum of eight columns. Each of the
// eighteen totals fits an i16 even if all 256 weights have the same sign.
static void fold(Shared<u32> &w, int n, const Alpha &a, Shared<i16> &z) {
    using Sum = array<i16, T>;
    vector<Sum> lut(32 * 256);
    for (int j = 0; j < 32; ++j)
        for (unsigned b = 1; b < 256; ++b)
            for (int k = 0; k < T; ++k)
                lut[256 * j + b][k] = lut[256 * j + (b & (b - 1))][k] +
                                      a[(8 * j + std::countr_zero(b)) * T + k];
    par(n / 1024, [&](int task) {
        for (int offset = task * 1024; offset < (task + 1) * 1024; offset += 64) {
            u64 plane[4][64];
            for (int g = 0; g < 4; ++g) {
                for (int k = 0; k < 64; ++k)
                    memcpy(&plane[g][k], w.p + (g * 64 + k) * (n / 32) + offset / 32, 8);
                transpose(plane[g]);
            }
            for (int bit = 0; bit < 64; ++bit) {
                Sum sum{};
                for (int j = 0; j < 32; ++j) {
                    auto &row = lut[j * 256 + u8(plane[j / 8][bit] >> (8 * (j % 8)))];
                    for (int k = 0; k < T; ++k)
                        sum[k] += row[k];
                }
                memcpy(z.p + size_t(offset + bit) * T, sum.data(), sizeof(sum));
            }
        }
    });
}
static u32 intersection(const u32 *a, const u32 *b, int words) {
#ifdef __AVX512VPOPCNTDQ__
    auto sum = _mm512_setzero_si512();
    for (int i = 0; i < words; i += 16) {
        auto x = _mm512_and_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
        sum = _mm512_add_epi32(sum, _mm512_popcnt_epi32(x));
    }
    return _mm512_reduce_add_epi32(sum);
#else
    u32 sum = 0;
    for (int i = 0; i < words; i += 2) {
        u64 x, y;
        memcpy(&x, a + i, 8);
        memcpy(&y, b + i, 8);
        sum += std::popcount(x & y);
    }
    return sum;
#endif
}
static void gram(Shared<u32> &v, int n, Shared<u32> &g) {
    require(n % 1024 == 0, "Gram pitch");
    // Pair a short and a long triangular row per worker.
    par(K / 2, [&](int worker) {
        for (int i : {worker, K - 1 - worker})
            for (int j = 0; j <= i; ++j) {
                int words = n / 32;
                auto value = intersection(v.p + size_t(i) * words, v.p + size_t(j) * words, words);
                g[i * K + j] = g[j * K + i] = value;
            }
    });
}
