#pragma once
#include "cpu_dot.hpp"
#include "ntt.hpp"
#include "leaf.hpp"
#ifdef __AVX512BW__
// Independent eight-stage forward transform of sixteen signed folded
// columns in parallel. No bit LUT or device key layout is used here.
static inline __m512i vRed(__m512i x, __m512i p) {
    return _mm512_min_epu32(x, _mm512_sub_epi32(x, p));
}
static inline __m512i vMul(__m512i x, Shoup a, __m512i p) {
    auto s = _mm512_set1_epi32(a.s), w = _mm512_set1_epi32(a.w);
    auto even = _mm512_srli_epi64(_mm512_mul_epu32(x, s), 32);
    auto odd = _mm512_mul_epu32(_mm512_srli_epi64(x, 32), s);
    auto q = _mm512_mask_blend_epi32(0xaaaa, even, odd);
    return vRed(_mm512_sub_epi32(_mm512_mullo_epi32(x, w), _mm512_mullo_epi32(q, p)), p);
}
static bool check16(const Key &key, const Proof &p, const Fold &fold, int i) {
    u32 mod = P[i];
    auto vmod = _mm512_set1_epi32(mod);
    __m512i acc[PrimeWidth] = {};
    for (u32 b = 0; b < key.rings; b++) {
        __m512i w[256];
        for (int j = 0; j < 256; j++) {
            auto x =
                _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(p.z.p + (b * 256 + j) * T)));
            w[j] = _mm512_mask_add_epi32(x, _mm512_movepi32_mask(x), x, vmod);
        }
        int k = 1;
        for (int d = 128; d; d /= 2)
            for (int z = 0; z < 256; z += 2 * d) {
                Shoup c = key.n[i].z[k++];
                for (int j = z; j < z + d; j++) {
                    auto x = w[j], y = vMul(w[j + d], c, vmod);
                    w[j] = vRed(_mm512_add_epi32(x, y), vmod);
                    w[j + d] = vRed(_mm512_sub_epi32(_mm512_add_epi32(x, vmod), y), vmod);
                }
            }
        auto a = key.freq.data() + (i * key.rings + b) * PrimeWidth;
        for (int j = 0; j < PrimeWidth; j++) {
            auto prod = vMul(w[j % 256], shoup(a[j], mod), vmod);
            acc[j] = vRed(_mm512_add_epi32(acc[j], prod), vmod);
        }
    }
    for (int j = 0; j < PrimeWidth; j++) {
        alignas(64) u32 lhs[16];
        _mm512_store_si512(lhs, acc[j]);
        i64 rhs[16] = {};
        for (int c = 0; c < K; c++)
            for (int t = 0; t < 16; t++)
                rhs[t] += i64(p.c[c * CommitWidth + i * PrimeWidth + j]) * fold.alpha[c * T + t];
        for (int t = 0; t < 16; t++)
            if (lhs[t] != (rhs[t] % mod + mod) % mod)
                return false;
    }
    return true;
}
#endif
