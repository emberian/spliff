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
#if defined(SPLIFF_Q36) && defined(ARITY)
#include "b4_vnni.hpp"
#endif
// Each panel holds 16 columns of 32 rings. Transpose the two rings in
// each cache line once. An octant then contains 32 bits spaced eight
// apart, in coefficient order. The first five NTT levels are eight
// four-bit subset sums selected by register permutes.
struct ZenCommit {
    const Key &k;
    int columns;
    alignas(64) u32 table[64][8][16]{};
    explicit ZenCommit(const Key &k, int blocks = 1) : k(k), columns(K * blocks) {
        for (int tile = 0; tile < 64; ++tile) {
            auto tab = k.lut.p + tile * 1024;
            for (int j = 0; j < 8; ++j)
                for (unsigned m = 1; m < 16; ++m) {
                    int h = 4 * j + std::countr_zero(m);
                    auto v = tab[h % 4 * 256 + (1 << (h / 4))];
                    auto t = table[tile][j][m & (m - 1)] + v;
                    table[tile][j][m] = std::min(t, t - P[tile / 32]);
                }
        }
    }
    static Z transpose(Z x) {
#if defined(__GFNI__) && defined(__AVX512VBMI__)
        // GFNI numbers matrix rows from the high byte downwards.
        alignas(64) static constexpr auto order = [] {
            array<u8, 64> v{};
            for (int i = 0; i < 64; ++i)
                v[i] = (i & 32) + (i % 4) * 8 + (i % 32) / 4;
            return v;
        }();
        auto reversed = _mm512_shuffle_epi8(x, _mm512_set1_epi64(0x0001020304050607ull) |
                                                  _mm512_maskz_set1_epi64(0xaa, 0x0808080808080808ull));
        auto bits = _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(0x8040201008040201ull), reversed, 0);
        return _mm512_permutexvar_epi8(load512(order.data()), bits);
#else
        alignas(64) u8 bytes[64];
        alignas(64) u32 out[16]{};
        _mm512_store_si512(bytes, x);
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 8; ++j)
                out[(i / 32) * 8 + j] |= u32((bytes[i] >> j) & 1) << (i % 32);
        return load512(out);
#endif
    }
    void run(const u32 *w, u32 *c) {
        constexpr int rings = 32;
        // A worker owns every frequency of its columns. Keep the 16 KiB
        // witness panel in L1 while traversing both moduli and all ranks.
        par(columns / 16, [&](int panel) {
            alignas(64) Z acc[64][8][Rank]{};
            for (int r0 = 0; r0 < int(k.rings); r0 += rings) {
                alignas(64) u32 oct[rings][8][16];
                u32 active = 0;
                for (int col = 0; col < 16; ++col) {
                    auto src = w + (size_t(16 * panel + col) * k.rings + r0) * 8;
                    for (int r = 0; r < rings; r += 2) {
                        Z x = load512(src + 8 * r);
                        auto mask = _mm512_test_epi64_mask(x, x);
                        active |= u32(bool(mask & 15) + 2 * bool(mask & 240)) << r;
                        alignas(64) u32 bits[16];
                        _mm512_store_si512(bits, mask ? transpose(x) : _mm512_setzero_si512());
                        for (int j = 0; j < 16; ++j)
                            oct[r + j / 8][j % 8][col] = bits[j];
                    }
                }
                for (int tile = 0; tile < 64; ++tile) {
                    int i = tile / 32, f = tile % 32;
                    auto tw = k.n[i].z;
                    Z p = splat(P[i]);
                    for (u32 bits = active; bits; bits &= bits - 1) {
                        int r = std::countr_zero(bits);
                        Z v[8];
                        for (int j = 0; j < 8; ++j) {
                            Z x = load512(oct[r][j]);
                            auto pick = [&](int h) {
                                return _mm512_permutexvar_epi32(_mm512_srli_epi32(x, 4 * h),
                                                                 load512(table[tile][h]));
                            };
                            auto pair = [&](int h) { return red(plus32(pick(h), pick(h + 1)), p); };
                            v[j] = plus32(red(plus32(pair(0), pair(2)), p),
                                          red(plus32(pair(4), pair(6)), p));
                        }
                        for (int j = 0; j < 4; ++j)
                            butterfly(v[j], v[j + 4], tw[32 + f], p);
                        for (int j = 0; j < 2; ++j) {
                            butterfly(v[j], v[j + 2], tw[64 + 2 * f], p);
                            butterfly(v[j + 4], v[j + 6], tw[65 + 2 * f], p);
                        }
                        for (int j = 0; j < 4; ++j)
                            butterfly(v[2 * j], v[2 * j + 1], tw[128 + 4 * f + j], p);
                        auto key = k.key.p + (size_t(tile) * k.rings + r0 + r) * (8 * Rank);
                        for (int j = 0; j < 8; ++j)
                            for (int h = 0; h < Rank; ++h) {
                                auto &d = acc[tile][j][h];
                                d = red(plus32(d, mulShoup(v[j], key[j * Rank + h], p)), p);
                            }
                    }
                }
            }
            for (int t = 0; t < 64; ++t)
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < Rank; ++h) {
                        alignas(64) u32 out[16];
                        _mm512_store_si512(out, acc[t][j][h]);
                        for (int i = 0; i < 16; ++i)
                            c[(panel * 16 + i) * CW + (t / 32) * Row + 256 * h + (t % 32) * 8 + j] = out[i];
                    }
        });
    }
};
// Keep six rows live and stream one column at a time. The same 24
// accumulators handle Gram and both Bin1 layouts. Selecting plus for a
// one and minus for a zero counts minus + x*(plus-minus) in one popcount.
enum class Population { gram, raw, bin };
template <Population op, int M, class Put>
static inline void countTile(const u32 *x, size_t dx, const u32 *y, size_t dy,
                             const u32 *minus, int words, Put put) {
    Z acc[M][4] = {};
    for (int k = 0; k < words; k += 16) {
        Z a[M];
#pragma GCC unroll 6
        for (int i = 0; i < M; i++)
            a[i] = load512(x + i * dx + k);
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            Z b = load512(y + j * dy + k), c{};
            if constexpr (op != Population::gram)
                c = load512(minus + j * dy + k);
#pragma GCC unroll 6
            for (int i = 0; i < M; i++) {
                Z mask;
                if constexpr (op == Population::gram)
                    mask = _mm512_and_si512(a[i], b);
                else if constexpr (op == Population::raw)
                    mask = _mm512_ternarylogic_epi32(a[i], b, c, 0x6a);
                else
                    mask = _mm512_ternarylogic_epi32(a[i], b, c, 0xca);
                acc[i][j] = _mm512_add_epi64(acc[i][j], _mm512_popcnt_epi64(mask));
            }
        }
    }
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < 4; ++j)
            put(i, j, u32(_mm512_reduce_add_epi64(acc[i][j])));
}
// Each work item owns a rectangle of the upper triangle for all depths.
// 64 columns + 24 rows of 4 KiB fit even with two workers sharing L2.
static void blockedGram(int n, size_t stride, const u32 *v, u32 *g) {
    constexpr int A = 24, B = 64, depth = 1024;
    CHECK((n == 256 || n == 1024) && stride % 16 == 0);
    par(((n + A - 1) / A) * (n / B), [&](int id) {
        int first = id / (n / B) * A, col = id % (n / B) * B;
        if (first >= col + B)
            return;
        alignas(64) u32 sums[A][B]{};
        for (size_t k = 0; k < stride; k += depth) {
            int len = std::min<size_t>(depth, stride - k);
            for (int a = first; a < std::min(n, first + A); a += 6) {
                auto tile = [&]<int M>() {
                    for (int b = std::max(col, a & ~3); b < col + B; b += 4)
                        countTile<Population::gram, M>(v + a * stride + k, stride,
                            v + b * stride + k, stride, nullptr, len,
                            [&](int i, int j, u32 t) { sums[a - first + i][b - col + j] += t; });
                };
                if (a + 6 <= n)
                    tile.template operator()<6>();
                else
                    tile.template operator()<4>(); // 256 and 1024 both leave four rows
            }
        }
        for (int a = first; a < std::min(n, first + A); ++a)
            for (int b = std::max(col, a); b < col + B; ++b)
                g[a * n + b] = g[b * n + a] = sums[a - first][b - col];
    });
}
template <Population op, int len, class Out>
static void blockedBin(int rows, const u32 *w, const u32 *plus, const u32 *minus,
                       const i32 *bias, Out *dst) {
    constexpr int dy = op == Population::bin ? 2 * len : len;
    constexpr int strip = len == 128 ? R : 16;
    par(((rows + 23) / 24) * (R / strip), [&](int id) {
        int first = id / (R / strip) * 24, start = id % (R / strip) * strip;
        for (int a = first; a < std::min(rows, first + 24); a += 6) {
            auto tile = [&]<int M>() {
                auto x = w + size_t(a) * len;
                Z any{};
                for (int k = 0; k < M * len; k += 16)
                    any = _mm512_or_si512(any, load512(x + k));
                if (!_mm512_test_epi64_mask(any, any)) {
                    for (int i = 0; i < M; i++)
                        std::fill_n(dst + size_t(a + i) * R + start, strip, 0);
                    return;
                }
                for (int r = start; r < start + strip; r += 4)
                    countTile<op, M>(x, len, plus + r * dy, dy, minus + r * dy, len,
                        [&](int i, int j, u32 t) {
                            dst[size_t(a + i) * R + r + j] = int(t) - bias[r + j];
                        });
            };
            if (a + 6 <= rows)
                tile.template operator()<6>();
            else if (rows - a == 4)
                tile.template operator()<4>();
            else
                tile.template operator()<2>();
        }
    });
}
#ifndef ARITY
static void gram512(int m, const u32 *v, u32 *g) {
    CHECK(m % 32 == 0);
    if (m % 512 == 0)
        return blockedGram(K, m / 32, v, g);
    // A non-vector-aligned raw column must not read into its neighbour.
    size_t words = m / 32, stride = (words + 15) & ~size_t(15);
    Shared<u32> padded(K * stride);
    par(K, [&](int j) {
        auto dst = padded.p + j * stride;
        std::copy_n(v + j * words, words, dst);
        std::fill(dst + words, dst + stride, 0);
    });
    blockedGram(K, stride, padded.p, g);
}
static void firstPop(Projection &p, const u32 *w) {
    blockedBin<Population::raw, 128>(K * p.blocks, w, p.nz.p, p.neg.p, p.base.p, p.u.p);
}
// Matrix B is [N/16][D/4][16][4]. A is unpacked binary or two byte
// planes of U+4096. For the latter, remove the per-row bias only once.
struct Dense {
    int n, d;
    Shared<i8> b;
    vector<i32> bias;
    Dense(int n, int d) : n(n), d(d), b(size_t(n) * d), bias(n) { CHECK(n % 32 == 0 && d % 512 == 0); }
    i8 &at(int r, int k) {
        return b[size_t(r / 16) * d * 16 + size_t(k / 4) * 64 + (r % 16) * 4 + k % 4];
    }
    void masks(const u32 *raw) {
        par(n, [&](int r) {
            int sum = 0;
            for (int k = 0; k < d; k += 32) {
                const auto src = raw + (size_t(r) * d + k) / 16;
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
                Z y = load512(b.p + size_t(r) * d + size_t(k) * 16),
                  z = load512(b.p + size_t(r + 16) * d + size_t(k) * 16);
#pragma GCC unroll 12
                for (int i = 0; i < M; i++) {
                    int s = std::min(row + i, rows - 1);
                    Z x;
                    if constexpr (wide) {
                        auto v = _mm_loadl_epi64((const __m128i *)((const i16 *)a + size_t(s) * d + k));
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
    par((n + 4095) / 4096, [&](size_t h) {
        for (size_t i = h * 4096; i < std::min(n, (h + 1) * 4096); i += 64) {
            u64 v = 0;
            size_t span = std::min<size_t>(64, n - i);
            memcpy(&v, w + i / 32, (span + 7) / 8);
            _mm512_mask_storeu_epi8(x + i, UINT64_MAX >> (64 - span), _mm512_maskz_set1_epi8(v, 1));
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
#endif

// Packed columns may have padding at the end of each column, never between rows.
inline void Fold::cpu(const u32 *w, Folded *z, size_t rows, size_t stride) const {
    if (!stride)
        stride = (rows + 31) / 32;
    CHECK(stride >= (rows + 31) / 32);
    alignas(64) u32 coeff[K / 4][T] = {};
    for (int c = 0; c < K; c++)
        for (int t = 0; t < T; t++)
            coeff[c / 4][t] |= u32(u8(alpha[c * T + t])) << (8 * (c % 4));
    par((rows + 511) / 512, [&](size_t task) {
        size_t last = std::min(rows, (task + 1) * 512), b = task * 512;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        for (; b + 16 <= last; b += 16) {
            __m512i acc[T] = {};
            for (int c = 0; c < K; c += 4) {
                auto mask = [&](int j) {
                    return __mmask16(w[(c + j) * stride + b / 32] >> (b % 32));
                };
                auto bits = _mm512_maskz_set1_epi32(mask(0), 1);
                bits = _mm512_mask_or_epi32(bits, mask(1), bits, _mm512_set1_epi32(1 << 8));
                bits = _mm512_mask_or_epi32(bits, mask(2), bits, _mm512_set1_epi32(1 << 16));
                bits = _mm512_mask_or_epi32(bits, mask(3), bits, _mm512_set1_epi32(1 << 24));
                for (int t = 0; t < T; t++)
                    acc[t] = _mm512_dpbusd_epi32(acc[t], bits, _mm512_set1_epi32(coeff[c / 4][t]));
            }
            alignas(64) i32 tmp[T][16];
            for (int t = 0; t < T; t++)
                _mm512_store_si512(tmp[t], acc[t]);
            for (int j = 0; j < 16; j++)
                for (int t = 0; t < T; t++)
                    z[(b + j) * T + t] = tmp[t][j];
        }
#elif defined(__AVXVNNI__)
        for(;b+8<=last;b+=8){
            __m256i acc[T]={};
            auto shifts=_mm256_add_epi32(_mm256_set1_epi32(b%32),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
            for(int c=0;c<K;c+=4){
                __m256i bits={};
                for(int j=0;j<4;++j){
                    auto x=_mm256_srlv_epi32(_mm256_set1_epi32(w[(c+j)*stride+b/32]),shifts);
                    bits=_mm256_or_si256(bits,_mm256_slli_epi32(_mm256_and_si256(x,_mm256_set1_epi32(1)),8*j));
                }
                for(int t=0;t<T;t++)acc[t]=_mm256_dpbusd_avx_epi32(acc[t],bits,_mm256_set1_epi32(coeff[c/4][t]));
            }
            alignas(32) i32 tmp[T][8];
            for(int t=0;t<T;t++)_mm256_store_si256((__m256i*)tmp[t],acc[t]);
            for(int j=0;j<8;j++)for(int t=0;t<T;t++)z[(b+j)*T+t]=tmp[t][j];
        }
#endif
        for (; b < last; b++) {
            i32 sum[T] = {};
            for (int j = 0; j < K; ++j)
                if ((w[j * stride + b / 32] >> (b % 32)) & 1)
                    for (int t = 0; t < T; t++)
                        sum[t] += alpha[j * T + t];
            std::copy_n(sum, T, z + b * T);
        }
    });
}

#ifdef ARITY
// The verifier uses ordinary negacyclic transforms instead of the GPU LUT.
// Four products plus one reduced residue fit in uint64_t for both primes.
template <u32 mod, class Read>
static void blockImage(const Key &k, int i, int rings, Read read, u32 *dst) {
    alignas(64) u64 acc[Row] = {};
    for (int b = 0; b < rings; b++) {
        alignas(64) u32 w[256];
        for (int j = 0; j < 256; j++) {
            i32 x = read(b * 256 + j);
            w[j] = x < 0 ? x + mod : u32(x);
        }
        int z = 1;
        for (int d = 128; d; d >>= 1)
            for (int off = 0; off < 256; off += 2 * d) {
                auto tw = k.n[i].z[z++];
                for (int j = off; j < off + d; j++) {
                    u32 x = w[j], y = w[j + d];
                    u32 t = y * tw.w - u32((u64(y) * tw.s) >> 32) * mod;
                    t = std::min(t, t - mod);
                    w[j] = std::min(x + t, x + t - mod);
                    w[j + d] = std::min(x - t, x + mod - t);
                }
            }
        auto a = k.freq.data() + (i * k.rings + b) * Row;
        for (int j = 0; j < Row; j++)
            acc[j] += u64(a[j]) * w[j % 256];
        if (b % 4 == 3)
            for (auto &x : acc)
                x %= mod;
    }
    for (int j = 0; j < Row; j++) {
        acc[j] %= mod;
        dst[j] = acc[j];
    }
}
template <class Read> static void imageBoth(const Key &k, int rings, Read read, u32 *dst) {
    blockImage<P[0]>(k, 0, rings, read, dst);
    blockImage<P[1]>(k, 1, rings, read, dst + Row);
}
static void commitCPU(const Key &k, const u32 *w, u32 *c, int blocks) {
    par(blocks * K, [&](size_t b) {
        auto col = w + b * (H / 32);
        imageBoth(k, L, [&](int j) { return int((col[j / 32] >> (j % 32)) & 1); }, c + b * CW);
    });
}
static void projectCPU(const Projection &j, const u32 *w, i32 *y, int blocks) {
#ifdef ZEN
    i32 bias[R];
    par(R, [&](int r) {
        Z acc{};
        for (int k = 0; k < H / 32; k += 16)
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(
                load512(j.raw.p + (2 * r + 1) * (H / 32) + k)));
        bias[r] = _mm512_reduce_add_epi64(acc);
    });
    blockedBin<Population::bin, H / 32>(K * blocks, w, j.raw.p, j.raw.p + H / 32, bias, y);
#else
    par(blocks * K, [&](size_t b) {
        auto x = (const u64 *)(w + b * (H / 32));
        for (int r = 0; r < R; r++) {
            auto plus = (const u64 *)j.raw.p + r * 2 * (H / 64), minus = plus + H / 64;
            int a = 0, bias = 0;
            for (int q = 0; q < H / 64; q++) {
                a += std::popcount(x[q] & plus[q]);
                bias += std::popcount(x[q] & minus[q]);
            }
            y[b * R + r] = a - bias;
        }
    });
#endif
}
static void gramCPU(int cols, size_t stride, const u32 *v, u32 *g) {
#ifdef ZEN
    if ((cols == 256 || cols == 1024) && stride % 16 == 0)
        return blockedGram(cols, stride, v, g);
#endif
    CHECK(stride % 2 == 0);
    par(cols, [&](int i) {
        auto x = (const u64 *)(v + i * stride);
        for (int j = i; j < cols; j++) {
            auto y = (const u64 *)(v + j * stride);
            u32 total = 0;
            size_t p = 0;
#ifdef __AVX512VPOPCNTDQ__
            __m512i acc = {};
            for (; p + 8 <= stride / 2; p += 8)
                acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_and_si512(
                                                _mm512_loadu_si512(x + p), _mm512_loadu_si512(y + p))));
            total = _mm512_reduce_add_epi64(acc);
#endif
            for (; p < stride / 2; p++)
                total += std::popcount(x[p] & y[p]);
            g[i * cols + j] = g[j * cols + i] = total;
        }
    });
}
#endif
