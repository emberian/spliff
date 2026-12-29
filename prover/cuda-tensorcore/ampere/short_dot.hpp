// The same 32 cubic weights are reused for every short ring. Split them
// once into signed low words and their carry-adjusted high words. Even
// 32 * 8 * 2^31 fits in each signed 64-bit accumulator.
struct RingDot {
#ifdef __AVX2__
    __m256i packed[D];
    explicit RingDot(const F *f) {
        for (int i = 0; i < D; i++) {
            auto encode = [](u64 x) { return x + ((x >> 31 & 1) << 32); };
            packed[i] = _mm256_setr_epi64x(encode(f[i].a), encode(f[i].b), encode(f[i].c), 0);
        }
    }
    F operator()(const Ring &r) const {
        __m256i lo = {}, hi = {};
        for (int i = 0; i < D; i++) {
            auto x = _mm256_set1_epi32(r[i]);
            lo = _mm256_add_epi64(lo, _mm256_mul_epi32(x, packed[i]));
            hi = _mm256_add_epi64(hi, _mm256_mul_epi32(x, _mm256_srli_epi64(packed[i], 32)));
        }
        alignas(32) i64 l[4], h[4];
        _mm256_store_si256((__m256i *)l, lo);
        _mm256_store_si256((__m256i *)h, hi);
        auto value = [&](int k) { return fromSigned(i128(h[k]) * (1ull << 32) + l[k]); };
        return {value(0), value(1), value(2)};
    }
#else
    const F *f;
    explicit RingDot(const F *f) : f(f) {}
    F operator()(const Ring &r) const { return ShortDot::apply(f, r); }
#endif
};
