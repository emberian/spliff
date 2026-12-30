#pragma once
// Direct evaluation of the Kronecker-factored projection. The 8x64
// bit transpose converts sixteen pairs of 32-bit mask words into table
// indices without constructing a column of field elements.
#ifdef __AVX2__
namespace pcs {
inline Eval projectAVX(const Projection &j, const vector<F> &y, const vector<F> &point,
                       const std::function<void()> &reverse = {}) {
    auto low = eq(point.data(), 6), high = eq(point.data() + 6, 4);
    struct alignas(32) Entry {
        u64 x[4];
    };
    vector<Entry> table(8 * 256);
    for (int b = 0; b < 8; b++)
        for (unsigned m = 1; m < 256; m++) {
            auto &prev = table[b * 256 + (m & (m - 1))];
            F v = F{prev.x[0], prev.x[1], prev.x[2]} + low[b * 8 + std::countr_zero(m)];
            table[b * 256 + m] = {{v.a, v.b, v.c, 0}};
        }
    vector<Eval> parts(R);
    par(R + int(bool(reverse)), [&](int index) {
        if (reverse && index == 0) {
            reverse();
            return;
        }
        int g = index - int(bool(reverse));
        Eval s{};
#ifdef VERIFIER_ONLY
        alignas(32) u32 masks[4096];
        j.key.get(masks, sizeof(masks), size_t(g) * sizeof(masks));
#else
        auto masks=j.raw.p+g*4096;
#endif
        const auto order = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4,
                                            8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const auto modulus = _mm256_set1_epi64x(prime);
        for (int r = 0; r < 16; r++) {
            __m256i sums[2][64] = {};
            for (int z = 0; z < 2; z++)
                for (int i = 0; i < 8; i++) {
                    auto p = masks + z * 2048 + r * 128 + i * 16;
                    for (int half = 0; half < 2; ++half) {
                        auto ix = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
                        auto bits = _mm256_i32gather_epi32((const int *)p + half, ix, 4);
                        bits = _mm256_shuffle_epi8(bits, order);
                        auto t = table.data() + i * 256;
                        for (int k = 7; k >= 0; k--) {
                            unsigned x = _mm256_movemask_epi8(bits);
                            bits = _mm256_add_epi8(bits, bits);
                            for (int a = 0; a < 4; a++) {
                                unsigned ix = ((x >> (4 * a)) & 15) | ((x >> (12 + 4 * a)) & 240);
                                auto &v = sums[z][32 * half + k + 8 * a];
                                v = _mm256_add_epi64(v, _mm256_load_si256((const __m256i *)&t[ix]));
                            }
                        }
                    }
                }
            // Each unsigned accumulator contains eight residues and fits
            // in 64 bits. Fold once before subtracting the negative plane.
            for (int k = 0; k < D; k++) {
                auto fold = [&](__m256i x) {
                    return _mm256_add_epi64(_mm256_and_si256(x, modulus), _mm256_srli_epi64(x, 61));
                };
                auto d = _mm256_sub_epi64(
                    _mm256_add_epi64(fold(sums[0][k]), _mm256_add_epi64(modulus, modulus)),
                    fold(sums[1][k]));
                Entry e;
                _mm256_store_si256((__m256i *)&e, fold(d));
                s[k] = s[k] + high[r] * F{canonical(e.x[0]), canonical(e.x[1]), canonical(e.x[2])};
            }
        }
        for (int k = 0; k < D; k++)
            parts[g][k] = s[k] * y[g];
    });
    Eval out{};
    for (auto &t : parts)
        for (int i = 0; i < D; i++)
            out[i] = out[i] + t[i];
    return out;
}
} // namespace pcs
#endif
#if defined(__AVX2__)
namespace pcs {
// Evaluate one 32-byte public record with four batches of eight unsigned
// additions. The 61-bit coordinates fit before each Mersenne reduction.
class PublicLookup {
    struct alignas(32) Entry {
        u64 x[4];
    };
    vector<Entry> t;

  public:
    explicit PublicLookup(const vector<F> &lut) : t(lut.size()) {
        par(lut.size() / 256, [&](int i) {
            for (int k = i * 256; k < (i + 1) * 256; k++)
                t[k] = {{lut[k].a, lut[k].b, lut[k].c, 0}};
        });
    }
    F value(const u8 *p) const {
        auto mask = _mm256_set1_epi64x(prime);
        auto total = _mm256_setzero_si256();
        for (int i = 0; i < int(t.size() / 256); i += 8) {
            auto sum = _mm256_setzero_si256();
            for (int k = i; k < i + 8; k++)
                sum = _mm256_add_epi64(sum, _mm256_load_si256((const __m256i *)&t[k * 256 + p[k]]));
            total = _mm256_add_epi64(
                total, _mm256_add_epi64(_mm256_and_si256(sum, mask), _mm256_srli_epi64(sum, 61)));
        }
        Entry e;
        _mm256_store_si256((__m256i *)&e, total);
        auto fold = [](u64 a) { return canonical((a & prime) + (a >> 61)); };
        return {fold(e.x[0]), fold(e.x[1]), fold(e.x[2])};
    }
};
} // namespace pcs
#endif
