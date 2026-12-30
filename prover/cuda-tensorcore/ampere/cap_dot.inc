// A projection reuses each challenge against many public rows. Pre-twist
// the wrapped coefficients by omega so the dot product has no branches.
#if defined(__AVX512IFMA__) && defined(CAP_EMBEDDED)
// IFMA returns the two halves in radix 2^52. Even for a partial row
// of 128*8 products the low sum is below 2^62 and the high below 2^30.
// 2^52 = 303 * 2^16 mod Q36. Two more folds leave at most one Q.
inline __m512i reduceSlots(__m512i lo, __m512i hi) {
    auto mask = _mm512_set1_epi64((1ull << 36) - 1);
    auto v = lo + _mm512_mul_epu32(hi, _mm512_set1_epi64(303 << 16));
    for (int i = 0; i < 2; ++i)
        v = (v & mask) + _mm512_mul_epu32(_mm512_srli_epi64(v, 36), _mm512_set1_epi64(303));
    return _mm512_min_epu64(v, v - _mm512_set1_epi64(Q36));
}
struct Multiplier {
    u64 a[16];
    void set(const K &x) {
        for (int i = 0; i < 8; ++i) {
            a[i] = q36_mul(OMEGA36, x.c[i]);
            a[i + 8] = x.c[i];
        }
    }
};
struct ReaderDot {
    __m512i lo{}, hi{};
    void add(const Multiplier &a, const u64 *b) {
        for (int j = 0; j < 8; ++j) {
            auto x = _mm512_loadu_si512(a.a + 8 - j);
            auto y = _mm512_set1_epi64(b[j]);
            lo = _mm512_madd52lo_epu64(lo, x, y);
            hi = _mm512_madd52hi_epu64(hi, x, y);
        }
    }
    K value() const {
        K result;
        _mm512_storeu_si512(result.c.data(), reduceSlots(lo, hi));
        return result;
    }
};
// Reuse the row multipliers across all columns and slots of this hop.
struct RowDot {
    vector<Multiplier> row;
    explicit RowDot(const Vec &x) : row(x.size()) {
        for (size_t i = 0; i < x.size(); ++i)
            row[i].set(x[i]);
    }
    K operator()(const Vec &q, int start, int n, const Vec &slots) const {
        K v{};
        for (int s = 0; s < 8; ++s) {
            K sum{};
            for (int base = 0; base < n; base += 128) {
                ReaderDot dot;
                for (int i = base; i < std::min(base + 128, n); ++i)
                    dot.add(row[i], q[(start + i) * 8 + s].c.data());
                sum = sum + dot.value();
            }
            v = v + sum * slots[s];
        }
        return v;
    }
};
#elif (defined(__AVX2__) || defined(__ARM_NEON)) && defined(CAP_EMBEDDED)
struct Multiplier {
#ifdef __AVX2__
    u64 lo[16], hi[16], folded[16];
#else
    u32 lo[16], hi[16], folded[16];
#endif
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
#ifdef __AVX2__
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
#else
    uint64x2_t lo[4]{}, mid[4]{};
    void add(const Multiplier &a, const u64 *b) {
        for (int j = 0; j < 8; ++j) {
            u32 x = b[j] & 262143, y = b[j] >> 18;
            for (int h = 0; h < 4; ++h) {
                int k = 8 + 2 * h - j;
                auto l = vld1_u32(a.lo + k);
                auto u = vld1_u32(a.hi + k);
                auto f = vld1_u32(a.folded + k);
                lo[h] = vmlal_n_u32(vmlal_n_u32(lo[h], l, x), f, y);
                mid[h] = vmlal_n_u32(vmlal_n_u32(mid[h], u, x), l, y);
            }
        }
    }
    K value() const {
        K result;
        for (int h = 0; h < 4; ++h) {
            auto v = vaddq_u64(lo[h], vshlq_n_u64(mid[h], 18));
            for (int i = 0; i < 2; ++i)
                v = vmlal_n_u32(vandq_u64(v, vdupq_n_u64((1ull << 36) - 1)),
                                vmovn_u64(vshrq_n_u64(v, 36)), 303);
            vst1q_u64(result.c.data() + h * 2, vmin_u64_pair(v));
        }
        return result;
    }
    static uint64x2_t vmin_u64_pair(uint64x2_t v) {
        auto q = vdupq_n_u64(Q36);
        return vsubq_u64(v, vandq_u64(vcgeq_u64(v, q), q));
    }
#endif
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
