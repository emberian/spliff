#pragma once
#include "partial.hpp"

#if defined(__AVX512IFMA__) && !defined(VERIFIER_ONLY) && !defined(VULKAN)
namespace pcs {
// Process four columns with each key load. A tile holds the transforms
// of at most 256 rings per column, grouped by degree-eight factor.
struct FourImages {
    static constexpr int rows = 256;
    using V = __m512i;
    alignas(64) u64 x[slots][rows][4][degree];
    V lo[rank * slots][4], hi[rank * slots][4];

    // lo + 2^52 hi < 2^85. After folding at bit 36, the first
    // product uses at most 49 high bits. Two folds give a value < 2q.
    template <bool Single> static V reduce(V lo, V hi) {
        V mask = _mm512_set1_epi64((1ull << 36) - 1);
        V c = _mm512_set1_epi64(303), q = _mm512_set1_epi64(Q36);
        V high = _mm512_srli_epi64(lo, 36) + _mm512_slli_epi64(hi, 16);
        // For a single 36 x 36 product, high * 303 fits 52 bits.
        // A full column needs all 58 bits of the first product.
        V v = Single ? _mm512_madd52lo_epu64(lo & mask, high, c)
                     : (lo & mask) + _mm512_mullo_epi64(high, c);
        v = _mm512_madd52lo_epu64(v & mask, _mm512_srli_epi64(v, 36), c);
        return _mm512_min_epu64(v, v - q);
    }
    static void forward(const i32 *src, V *v) {
        V q = _mm512_set1_epi64(Q36);
        for (int s = 0; s < slots; ++s) {
            V a = _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(src + s * degree)));
            v[s] = a + (_mm512_srai_epi64(a, 63) & q);
        }
        constexpr int powers[] = {4, 2, 6, 1, 5, 3, 7};
        int index = 0;
#pragma GCC unroll 3
        for (int half = 4; half; half /= 2)
            for (int i = 0; i < slots; i += 2 * half) {
                V w = _mm512_set1_epi64(roots[powers[index++]]);
                for (int j = i; j < i + half; ++j) {
                    V a = v[j], b = v[j + half];
                    b = reduce<true>(_mm512_madd52lo_epu64(V{}, w, b), _mm512_madd52hi_epu64(V{}, w, b));
                    v[j] = _mm512_min_epu64(a + b, a + b - q);
                    v[j + half] = _mm512_min_epu64(a - b, a - b + q);
                }
            }
    }
    void apply(const i32 *src, int n, const u64 *freq, Image *out) {
        CHECK(n % D == 0 && n <= 1024 * D);
        int rings = n / D;
        for (int base = 0; base < rings; base += rows) {
            int count = std::min(rows, rings - base);
            for (int r = 0; r < count; ++r)
                for (int col = 0; col < 4; ++col) {
                    V v[slots];
                    forward(src + col * n + (base + r) * D, v);
                    for (int s = 0; s < slots; ++s)
                        _mm512_store_si512(x[s][r][col], v[s]);
                }
            for (int job = 0; job < rank * slots; ++job) {
                V l[4]{}, h[4]{};
                if (base)
                    for (int col = 0; col < 4; ++col) {
                        l[col] = lo[job][col];
                        h[col] = hi[job][col];
                    }
                auto key = freq + (job * rings + base) * 16 + 8;
                for (int r = 0; r < count; ++r) {
#pragma GCC unroll 8
                    for (int j = 0; j < degree; ++j) {
                        V w = _mm512_loadu_si512(key + r * 16 - j);
#pragma GCC unroll 4
                        for (int col = 0; col < 4; ++col) {
                            V v = _mm512_set1_epi64(x[job % slots][r][col][j]);
                            l[col] = _mm512_madd52lo_epu64(l[col], v, w);
                            h[col] = _mm512_madd52hi_epu64(h[col], v, w);
                        }
                    }
                }
                // At most 8 * 256 low products between normalizations.
                for (int col = 0; col < 4; ++col) {
                    lo[job][col] = l[col] & _mm512_set1_epi64((1ull << 52) - 1);
                    hi[job][col] = h[col] + _mm512_srli_epi64(l[col], 52);
                }
            }
        }
        for (int col = 0; col < 4; ++col) {
            for (int j = 0; j < rank * slots; ++j)
                _mm512_storeu_si512(&out[col][j * degree], reduce<false>(lo[j][col], hi[j][col]));
            for (int k = 0; k < width; k += D)
                transform(&out[col][k], true);
        }
    }
};
} // namespace pcs
#endif
