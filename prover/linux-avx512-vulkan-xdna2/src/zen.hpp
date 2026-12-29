#pragma once
#include "ntt.hpp"
#include "passes.hpp"

#if defined(__AVX512VNNI__) && defined(__AVX512VPOPCNTDQ__)
#define ZEN 1
using Z = __m512i;
static inline Z splat(u32 x) {
    return _mm512_set1_epi32(x);
}
static inline Z load512(const void *p) {
    return _mm512_loadu_si512(p);
}
static inline Z plus32(Z x, Z y) {
    return _mm512_add_epi32(x, y);
}
static inline Z minus32(Z x, Z y) {
    return _mm512_sub_epi32(x, y);
}
static inline Z red(Z x, Z p) {
    return _mm512_min_epu32(x, minus32(x, p));
}
static inline Z mulShoup(Z x, Shoup a, Z p) {
    Z s = splat(a.s);
    Z even = _mm512_srli_epi64(_mm512_mul_epu32(x, s), 32);
    Z odd = _mm512_mul_epu32(_mm512_srli_epi64(x, 32), s);
    Z hi = _mm512_mask_blend_epi32(0xaaaa, even, odd);
    return red(minus32(_mm512_mullo_epi32(x, splat(a.w)), _mm512_mullo_epi32(hi, p)), p);
}
static inline void butterfly(Z &a, Z &b, Shoup w, Z p) {
    Z x = red(a, p), y = mulShoup(b, w, p);
    a = plus32(x, y);
    b = minus32(plus32(x, p), y);
}
// One subtree owns its 4 KiB LUT. Each 8-ring key stripe (2 KiB) serves
// all 16 column vectors. A 16-column partial occupies 2 KiB.
struct ZenCommit {
    const Key &k;
    Shared<u32> wt;
    explicit ZenCommit(const Key &k) : k(k), wt(k.rings * 8 * K) {}
    void run(const u32 *w, u32 *c) {
        const int R = k.rings;
        par(R / 32, [&](int t) {
            for (int col = 0; col < K; col++)
                for (int r = t * 32; r < (t + 1) * 32; r++) {
                    const u32 *a = w + (col * R + r) * 8;
                    for (int s = 0; s < 8; s++) {
                        u32 x = 0;
                        for (int j = 0; j < 8; j++)
                            x |= ((a[j] >> s) & 0x01010101u) << j;
                        wt[(r * 8 + s) * K + col] = x;
                    }
                }
        });
        par(64, [&](int tile) {
            int i = tile / 32, f = tile % 32;
            Z p = splat(P[i]);
            const auto tab = k.lut.p + tile * 1024;
            const auto tw = k.n[i].z;
            alignas(64) Z acc[16][8][4] = {};
            for (int r0 = 0; r0 < R; r0 += 8)
                for (int col = 0; col < 16; col++) {
                    for (int r = r0; r < r0 + 8; r++) {
                        Z v[8];
#pragma GCC unroll 8
                        for (int a = 0; a < 8; a++) {
                            Z x = load512(wt.p + (r * 8 + a) * K + col * 16);
                            auto get = [&](int b) {
                                return _mm512_i32gather_epi32(
                                    _mm512_and_si512(_mm512_srli_epi32(x, b * 8), splat(255)),
                                    tab + 256 * b, 4);
                            };
                            v[a] =
                                plus32(red(plus32(get(0), get(1)), p), red(plus32(get(2), get(3)), p));
                        }
#pragma GCC unroll 4
                        for (int j = 0; j < 4; j++)
                            butterfly(v[j], v[j + 4], tw[32 + f], p);
#pragma GCC unroll 2
                        for (int j = 0; j < 2; j++) {
                            butterfly(v[j], v[j + 2], tw[64 + 2 * f], p);
                            butterfly(v[j + 4], v[j + 6], tw[65 + 2 * f], p);
                        }
#pragma GCC unroll 4
                        for (int j = 0; j < 4; j++)
                            butterfly(v[2 * j], v[2 * j + 1], tw[128 + 4 * f + j], p);
                        const auto key = k.key.p + (tile * R + r) * 32;
#pragma GCC unroll 8
                        for (int a = 0; a < 8; a++) {
#pragma GCC unroll 4
                            for (int h = 0; h < 4; h++) {
                                auto &d = acc[col][a][h];
                                d = red(plus32(d, mulShoup(v[a], key[a * 4 + h], p)), p);
                            }
                        }
                    }
                }
            for (int col = 0; col < 16; col++)
                for (int a = 0; a < 8; a++)
                    for (int h = 0; h < 4; h++) {
                        alignas(64) u32 out[16];
                        _mm512_store_si512(out, acc[col][a][h]);
                        for (int l = 0; l < 16; l++)
                            c[(col * 16 + l) * 2048 + i * 1024 + h * 256 + f * 8 + a] = out[l];
                    }
        });
    }
};
static void gram512(int m, const u32 *v, u32 *g) {
    constexpr int tiles = K / 4;
    par(tiles * tiles, [&](int id) {
        int a = id / tiles * 4, b = id % tiles * 4;
        if (a > b)
            return;
        int len = m / 32;
        Z acc[4][4] = {};
        for (int k = 0; k < len; k += 16) {
            Z x[4], y[4];
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
                x[i] = load512(v + (a + i) * len + k);
                y[i] = load512(v + (b + i) * len + k);
            }
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++) {
                    Z pc = _mm512_popcnt_epi64(_mm512_and_si512(x[i], y[j]));
                    acc[i][j] = _mm512_add_epi64(acc[i][j], pc);
                }
            }
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                g[(a + i) * K + b + j] = g[(b + j) * K + a + i] = _mm512_reduce_add_epi64(acc[i][j]);
    });
}
// Compute 4 blocks by 4 rows. XOR with the minus mask converts negative
// terms to complemented bits. Subtract their fixed population at the end.
static void firstPop(Projection &p, const u32 *w) {
    par(K * p.blocks / 4, [&](int t) {
        for (int r = 0; r < K; r += 4) {
            Z acc[4][4] = {};
            for (int k = 0; k < 128; k += 16) {
                Z x[4];
                for (int i = 0; i < 4; i++)
                    x[i] = load512(w + (4 * t + i) * 128 + k);
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++) {
                    Z n = load512(p.nz.p + (r + j) * 128 + k), m = load512(p.neg.p + (r + j) * 128 + k);
#pragma GCC unroll 4
                    for (int i = 0; i < 4; i++) {
                        auto y = _mm512_xor_si512(_mm512_and_si512(n, x[i]), m);
                        acc[i][j] = _mm512_add_epi64(acc[i][j], _mm512_popcnt_epi64(y));
                    }
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    p.u[(t * 4 + i) * K + r + j] =
                        int(_mm512_reduce_add_epi64(acc[i][j])) - p.base[r + j];
        }
    });
}
// Matrix B is [N/16][D/4][16][4]. A is unpacked binary or two byte
// planes of U+4096. For the latter, remove the per-row bias only once.
struct Dense {
    int n, d;
    Shared<i8> b;
    vector<i32> bias;
    Dense(int n, int d) : n(n), d(d), b(size_t(n) * d), bias(n) { CHECK(n % 32 == 0 && d % 512 == 0); }
    i8 &at(int r, int k) { return b[size_t(r / 16) * d * 16 + (k / 4) * 64 + (r % 16) * 4 + k % 4]; }
    void masks(const u32 *raw) {
        par(n, [&](int r) {
            int sum = 0;
            for (int k = 0; k < d; k += 32) {
                const auto src = raw + (r * d + k) / 16;
                for (int j = 0; j < 32; j++) {
                    int x = int((src[0] >> j) & 1) - int((src[1] >> j) & 1);
                    at(r, k + j) = x;
                    sum += x;
                }
            }
            bias[r] = sum * 4096;
        });
    }
    template <bool wide, class Out> void multiply(int rows, const void *a, Out *out) const {
        constexpr int M = wide ? 6 : 12;
        CHECK(rows % 4 == 0);
        par((rows + M - 1) / M * (n / 32), [&](int task) {
            int row = (task / (n / 32)) * M, r = (task % (n / 32)) * 32;
            Z sum[M][2] = {}, hi[M][2] = {};
            for (int k = 0; k < d; k += 4) {
                Z y = load512(b.p + size_t(r) * d + k * 16),
                  z = load512(b.p + size_t(r + 16) * d + k * 16);
#pragma GCC unroll 12
                for (int i = 0; i < M; i++) {
                    int s = std::min(row + i, rows - 1);
                    Z x;
                    if constexpr (wide) {
                        auto v = _mm_loadl_epi64((const __m128i *)((const i16 *)a + s * d + k));
                        v = _mm_add_epi16(v, _mm_set1_epi16(4096));
                        auto bytes = _mm_shuffle_epi8(
                            v, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1));
                        x = splat(_mm_cvtsi128_si32(bytes));
                        Z h = splat(_mm_extract_epi32(bytes, 1));
                        hi[i][0] = _mm512_dpbusd_epi32(hi[i][0], h, y);
                        hi[i][1] = _mm512_dpbusd_epi32(hi[i][1], h, z);
                    } else {
                        u32 word;
                        memcpy(&word, (const u8 *)a + size_t(s) * d + k, 4);
                        x = splat(word);
                    }
                    sum[i][0] = _mm512_dpbusd_epi32(sum[i][0], x, y);
                    sum[i][1] = _mm512_dpbusd_epi32(sum[i][1], x, z);
                }
            }
            for (int i = 0; i < std::min(M, rows - row); i++)
                for (int h = 0; h < 2; h++) {
                    Z v = sum[i][h];
                    if constexpr (wide)
                        v = minus32(plus32(v, _mm512_slli_epi32(hi[i][h], 8)),
                                    load512(bias.data() + r + 16 * h));
                    Out *dst = out + size_t(row + i) * n + r + h * 16;
                    if constexpr (sizeof(Out) == 2)
                        _mm256_storeu_si256((__m256i *)dst, _mm512_cvtepi32_epi16(v));
                    else
                        _mm512_storeu_si512(dst, v);
                }
        });
    }
};
static void unpack(const u32 *w, u8 *x, size_t n) {
    par(n / 4096, [&](int h) {
        for (int i = h * 4096; i < (h + 1) * 4096; i += 64) {
            u64 v;
            memcpy(&v, w + i / 32, 8);
            _mm512_storeu_si512(x + i, _mm512_maskz_set1_epi8(v, 1));
        }
    });
}
static void firstVnni(Projection &p, const u32 *w, i16 *res) {
    Dense mat(K, 4096);
    mat.masks(p.raw.p);
    Shared<u8> a(size_t(K) * p.m);
    unpack(w, a.p, a.n);
    mat.multiply<false>(K * p.blocks, a.p, res);
}
static void secondVnni(Projection &p, i32 *y) {
    Dense mat(K, p.len);
    mat.masks(p.j2.p);
    mat.multiply<true>(K, p.u.p, y);
}
static void plain(int d, const u32 *w, int runs);
#endif

void Fold::cpu(const u32 *w, i16 *z, int rows) const {
#ifdef ZEN
    alignas(64) u32 coeff[K / 4][T] = {};
    for (int c = 0; c < K; c++)
        for (int h = 0; h < T; h++)
            coeff[c / 4][h] |= u32(u8(alpha[c * T + h])) << (8 * (c % 4));
    par(rows / 512, [&](int task) {
        for (int b = task * 512; b < (task + 1) * 512; b += 16) {
            Z sums[T] = {};
            Z shifts = plus32(splat(b % 32),
                              _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
            for (int c = 0; c < K; c += 4) {
                Z bits = {};
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++) {
                    Z x = _mm512_srlv_epi32(splat(w[(c + j) * (rows / 32) + b / 32]), shifts);
                    bits =
                        _mm512_or_si512(bits, _mm512_slli_epi32(_mm512_and_si512(x, splat(1)), 8 * j));
                }
#pragma GCC unroll 18
                for (int h = 0; h < T; h++)
                    sums[h] = _mm512_dpbusd_epi32(sums[h], bits, splat(coeff[c / 4][h]));
            }
            alignas(64) i32 tmp[T][16];
            for (int h = 0; h < T; h++)
                _mm512_store_si512(tmp[h], sums[h]);
            for (int j = 0; j < 16; j++)
                for (int h = 0; h < T; h++)
                    z[(b + j) * T + h] = tmp[h][j];
        }
    });
#else
    par(rows / 32, [&](int q) {
        for (int b = 32 * q; b < 32 * q + 32; b++) {
            i16 sum[T] = {};
            for (int j = 0; j < K; j++)
                if ((w[j * (rows / 32) + q] >> (b % 32)) & 1)
                    for (int t = 0; t < T; t++)
                        sum[t] += alpha[j * T + t];
            std::copy_n(sum, T, z + b * T);
        }
    });
#endif
}
