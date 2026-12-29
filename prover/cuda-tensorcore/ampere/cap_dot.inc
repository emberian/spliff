// A projection reuses each challenge against many public rows. Pre-twist
// the wrapped coefficients by omega so the dot product has no branches.
#if defined(__AVX2__) && defined(CAP_EMBEDDED)
struct Multiplier {
    u64 lo[16], hi[16], folded[16];
    void set(const K &a) {
        for (int i = 0; i < 16; ++i) {
            u64 v = i < 8 ? q36_mul(OMEGA36, a.c[i]) : a.c[i - 8];
            lo[i] = v & 262143;
            hi[i] = v >> 18;
            folded[i] = hi[i] * 303;
        }
    }
};
struct ReaderDot {
    // B = 2^18, B^2 = 303 (mod Q36). With at most 6*8 products,
    // lo < 2^50 and mid < 2^43, so the recombination fits in 64 bits.
    __m256i lo[2]{}, mid[2]{};
    void add(const Multiplier &a, const u64 *b) {
        for (int j = 0; j < 8; ++j) {
            auto x = _mm256_set1_epi64x(b[j] & 262143);
            auto y = _mm256_set1_epi64x(b[j] >> 18);
            for (int h = 0; h < 2; ++h) {
                int k = 8 + 4 * h - j;
                auto l = _mm256_loadu_si256((const __m256i *)(a.lo + k));
                auto u = _mm256_loadu_si256((const __m256i *)(a.hi + k));
                auto f = _mm256_loadu_si256((const __m256i *)(a.folded + k));
                lo[h] += _mm256_mul_epu32(x, l) + _mm256_mul_epu32(y, f);
                mid[h] += _mm256_mul_epu32(x, u) + _mm256_mul_epu32(y, l);
            }
        }
    }
    K value() const {
        K result;
        auto mask = _mm256_set1_epi64x((1ull << 36) - 1);
        for (int h = 0; h < 2; ++h) {
            auto v = lo[h] + _mm256_slli_epi64(mid[h], 18);
            for (int i = 0; i < 2; ++i)
                v = (v & mask) + _mm256_mul_epu32(_mm256_srli_epi64(v, 36), _mm256_set1_epi64x(303));
            v -= _mm256_cmpgt_epi64(v, _mm256_set1_epi64x(Q36 - 1)) & _mm256_set1_epi64x(Q36);
            _mm256_storeu_si256((__m256i *)(result.c.data() + h * 4), v);
        }
        return result;
    }
};
#else
struct Multiplier {
    K k;
    void set(const K &a) { k = a; }
};
struct ReaderDot : Dot {
    void add(const Multiplier &a, const u64 *b) { Dot::add(a.k, b); }
};
#endif
