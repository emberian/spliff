#pragma once
#include "common.hpp"
#ifdef __AVX512BW__
#include <immintrin.h>
#endif
// Multiply a signed byte row by 18 transposed i16 columns. With 4096
// terms, each SIMD i32 lane holds at most 256 products of size 128*32512.
static inline void cpuDot18(const i8 *a, const i16 *z, i64 *out) {
    for (int b = 0; b < L; b += 4096) {
#ifdef __AVX512BW__
        __m512i acc[T] = {};
        for (int k = b; k < b + 4096; k += 32) {
            auto x = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(a + k)));
#pragma GCC unroll 18
            for (int t = 0; t < T; t++)
                acc[t] = _mm512_add_epi32(acc[t],
                                          _mm512_madd_epi16(x, _mm512_loadu_si512(z + k * T + t * 32)));
        }
        for (int t = 0; t < T; t++) {
            alignas(64) i32 v[16];
            _mm512_store_si512(v, acc[t]);
            for (auto x : v)
                out[t] += x;
        }
#else
        for (int t = 0; t < T; t++)
            for (int k = b; k < b + 4096; k++)
                out[t] += i64(a[k]) * z[t * L + k];
#endif
    }
}
static void transposeZ(const i16 *z, i16 *out) {
#ifdef __AVX512BW__
    for (int k = 0; k < L; k++)
        for (int t = 0; t < T; t++)
            out[(k / 32 * T + t) * 32 + k % 32] = z[k * T + t];
#else
    for (int k = 0; k < L; k++)
        for (int t = 0; t < T; t++)
            out[t * L + k] = z[k * T + t];
#endif
}
static void expandSigns(const Shared<u32> &x, i8 *dst) {
    par(x.n / 2, [&](int i) {
        for (int l = 0; l < 32; l++)
            dst[32 * i + l] = int((x[2 * i] >> l) & 1) - int((x[2 * i + 1] >> l) & 1);
    });
}
