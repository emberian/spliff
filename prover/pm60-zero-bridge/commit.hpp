#pragma once
#include "base.hpp"
using Image = array<Ring, RANK>;
using Key = vector<Ring>;
inline Key block_key() {
    Key key(RANK * L);
    Coins coins("block-key", {});
    for (auto &r : key)
        for (u64 &a : r.a)
            a = coins.field();
    return key;
}

// Reference action, also used to check the homomorphic fold on every run.
// Bounds are 65536 terms of at most 60 by 31 bits per coefficient.
template <class T> inline Image action(const Key &key, const T *z) {
    Image out;
    par(RANK * 8, [&](int job) {
        int i = job / 8;
        i128 acc[8] = {};
        int off = job % 8 * 8;
        for (int r = 0; r < L; r++) {
            const u64 *a = key[i * L + r].a;
            for (int j = 0; j < 64; j++) {
                i64 v = z[64 * r + j];
                for (int k = 0; k < 8; k++) {
                    int u = off + k - j;
                    acc[k] += i128(u < 0 ? -v : v) * a[u & 63];
                }
            }
        }
        for (int k = 0; k < 8; k++)
            out[i].a[off + k] = signed60(acc[k]);
    });
    return out;
}

// Multiply 8-coefficient slots by evaluating degree-14 products at 15
// distinct small points, then interpolate directly modulo X^8-omega.
struct CpuCommit {
    static constexpr int F = 8 * 15;
    u64 inverse[8][8][15]{}, subset[256][8]{};
    vector<u64> a;
    static void eval(Ring &x, u64 *dst, int stride) {
        for (int s = 0; s < 8; s++)
            for (int k = -7; k <= 7; k++) {
                i128 v = x.a[8 * s + 7];
                for (int j = 6; j >= 0; j--)
                    v = v * k + x.a[8 * s + j];
                dst[(15 * s + k + 7) * stride] = signed60(v);
            }
    }
    explicit CpuCommit(const Key &key) : a(F * RANK * L) {
        for (int i = 0; i < 256; i++) {
            Ring r{};
            for (int j = 0; j < 8; j++)
                r.a[8 * j] = i >> j & 1;
            transform(&r, 0);
            for (int s = 0; s < 8; s++)
                subset[i][s] = r.a[s * 8];
        }
        for (int k = 0; k < 15; k++) {
            u64 p[15] = {1}, den = 1;
            int deg = 0;
            for (int j = 0; j < 15; j++)
                if (k != j) {
                    for (int l = ++deg; l >= 0; l--)
                        p[l] = subp(l ? p[l - 1] : 0, mulp(p[l], residue(j - 7)));
                    den = mulp(den, residue(k - j));
                }
            u64 scale = powp(den, P60 - 2);
            for (int s = 0; s < 8; s++)
                for (int j = 0; j < 8; j++) {
                    auto c = j == 7 ? 0 : mulp(subset[2][s], p[j + 8]);
                    inverse[s][j][k] = mulp(addp(p[j], c), scale);
                }
        }
        par(RANK * L, [&](int i) {
            Ring r = key[i];
            transform(&r, 0);
            eval(r, a.data() + i, RANK * L);
        });
    }
    static inline u64 dot(const u64 *x, const u64 *y) {
#if defined(__AVX512IFMA__) && !defined(PM60_SCALAR_DOT)
        // Multiply (x0 + 2^52 x1)(y0 + 2^52 y1). There are only
        // 128 products per lane. Each low/middle accumulator stays
        // below 3*128*2^52. The high limbs are at most eight bits.
        __m512i lo = {}, mid = {}, hi = {};
        for (int i = 0; i < L; i += 8) {
            auto a = _mm512_loadu_si512(x + i), b = _mm512_loadu_si512(y + i);
            auto ax = _mm512_srli_epi64(a, 52), bx = _mm512_srli_epi64(b, 52);
            lo = _mm512_madd52lo_epu64(lo, a, b);
            mid = _mm512_madd52hi_epu64(mid, a, b);
            mid = _mm512_madd52lo_epu64(mid, a, bx);
            mid = _mm512_madd52lo_epu64(mid, ax, b);
            hi = _mm512_madd52hi_epu64(hi, a, bx);
            hi = _mm512_madd52hi_epu64(hi, ax, b);
            hi = _mm512_madd52lo_epu64(hi, ax, bx);
        }
        u64 l = u64(_mm512_reduce_add_epi64(lo));
        u64 m = u64(_mm512_reduce_add_epi64(mid));
        u64 h = u64(_mm512_reduce_add_epi64(hi));
        // Fold the 104-bit weight before combining all eight lanes.
        return reduce60(l + (u128(m) << 52) + (u128(h) * 399 << 44));
#else
        u128 total = 0;
        for (int i = 0; i < L; i += 128) {
            u128 sum = 0;
            for (int j = 0; j < 128; j++)
                sum += u128(x[i + j]) * y[i + j];
            total += reduce60(sum);
        }
        return reduce60(total);
#endif
    }
    void commit(const u64 *w, Image *out) const {
        // Batch 16 columns so the expanded witness stays bounded.
        vector<u64> packed(16 * F * L), products(16 * F * RANK);
        for (int c = 0; c < PANEL; c += 16) {
            par(16 * L / 16, [&](int block) {
                for (int r = block * 16; r < (block + 1) * 16; r++) {
                    u64 bits = w[c * L + r];
                    Ring x;
                    for (int j = 0; j < 8; j++) {
                        unsigned b = _pext_u64(bits >> j, 0x0101010101010101ULL);
                        for (int s = 0; s < 8; s++)
                            x.a[8 * s + j] = subset[b][s];
                    }
                    eval(x, packed.data() + r, 16 * L);
                }
            });
            par(F * RANK, [&](int i) {
                for (int j = 0; j < 16; j++)
                    products[i * 16 + j] = dot(&a[i * L], &packed[((i / RANK) * 16 + j) * L]);
            });
            par(16 * RANK, [&](int job) {
                int j = job / RANK, i = job % RANK;
                Ring &z = out[c + j][i];
                for (int s = 0; s < 8; s++)
                    for (int l = 0; l < 8; l++) {
                        u128 acc = 0;
                        for (int k = 0; k < 15; k++)
                            acc += u128(inverse[s][l][k]) * products[((15 * s + k) * RANK + i) * 16 + j];
                        z.a[8 * s + l] = reduce60(acc);
                    }
                transform(&z, 1);
            });
        }
    }
};
struct Backend {
    virtual ~Backend() = default;
    virtual void commit(const u64 *w, Image *out) = 0;
    virtual void counts(const u64 *left, int n, const u64 *right, int m, u32 *out, bool gram);
};
struct Host : Backend {
    CpuCommit cpu;
    explicit Host(const Key &key) : cpu(key) {}
    void commit(const u64 *w, Image *out) override { cpu.commit(w, out); }
};
inline void Backend::counts(const u64 *left, int n, const u64 *right, int m, u32 *out, bool gram) {
    par(n, [&](int i) {
        for (int j = gram ? i : 0; j < m; j++) {
            const auto *x = left + i * L, *y = right + j * L;
            unsigned count = 0;
#ifdef __AVX512VPOPCNTDQ__
            __m512i acc = _mm512_setzero_si512();
            for (int l = 0; l < L; l += 8)
                acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_loadu_si512(x + l),
                                                                                 _mm512_loadu_si512(y + l))));
            count = _mm512_reduce_add_epi64(acc);
#else
            for(int l=0;l<L;l++)count+=std::popcount(x[l]&y[l]);
#endif
            out[i * m + j] = count;
            if (gram)
                out[j * m + i] = count;
        }
    });
}
#ifdef USE_GPU
Backend *make_gpu(const Key &);
#endif
