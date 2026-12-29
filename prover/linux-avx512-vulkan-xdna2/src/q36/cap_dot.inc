// Accumulate an eight-by-eight convolution in two sets of eight lanes.
// The first holds degrees 0..7, the second 8..14. Normalize the low
// 52-bit limbs every 256 additions, before 8*256 contributions per lane.
struct Dot {
    __m512i low[2]{}, high[2]{};
    unsigned count = 0;
    template<int I> inline void product(const K &a, __m512i b) {
        auto x = _mm512_set1_epi64(a.c[I]);
        auto y = _mm512_alignr_epi64(b, b, 8 - I);
        constexpr __mmask8 wrap = (1 << I) - 1;
        low[0] = _mm512_mask_madd52lo_epu64(low[0], ~wrap, x, y);
        high[0] = _mm512_mask_madd52hi_epu64(high[0], ~wrap, x, y);
        if constexpr (I > 0) {
            low[1] = _mm512_mask_madd52lo_epu64(low[1], wrap, x, y);
            high[1] = _mm512_mask_madd52hi_epu64(high[1], wrap, x, y);
        }
    }
    inline void add(const K &a, const u64 *b) {
        auto y = _mm512_loadu_si512(b);
        product<0>(a, y);
        product<1>(a, y);
        product<2>(a, y);
        product<3>(a, y);
        product<4>(a, y);
        product<5>(a, y);
        product<6>(a, y);
        product<7>(a, y);
        if (!(++count & 255))
            for (int i = 0; i < 2; i++) {
                high[i] = _mm512_add_epi64(high[i], _mm512_srli_epi64(low[i], 52));
                low[i] = _mm512_and_si512(low[i], _mm512_set1_epi64((1ull << 52) - 1));
            }
    }
    K value() const {
        alignas(64) u64 lo[16], hi[16];
        for (int i = 0; i < 2; i++) {
            _mm512_store_si512(lo + i * 8, low[i]);
            _mm512_store_si512(hi + i * 8, high[i]);
        }
        auto limb = [&](int j) { return (u128(hi[j]) << 52) + lo[j]; };
        K x{};
        for (int j = 0; j < 8; j++)
            x.c[j] = q36_reduce(limb(j) + u128(OMEGA36) * q36_reduce(limb(j + 8)));
        return x;
    }
};
