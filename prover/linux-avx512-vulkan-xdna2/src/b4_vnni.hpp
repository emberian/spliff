#pragma once
// Evaluate 16 consecutive frequencies of a binary ring. A residue
// s+4h (mod 16) is a 16-bit subtree in the coset-major witness.
// Four permutes replace the first four levels of the NTT.
struct BinaryCommit {
    const Key &key;
    alignas(64) u32 subset[32][4][16]{};
    Shared<u32> packed{size_t(2) * H * Rank};
    explicit BinaryCommit(const Key &k) : key(k) {
        CHECK(k.rings == L);
        par(32, [&](int g) {
            u32 p = P[g / 16];
            for (int i = 0; i < 4; ++i) {
                auto table = subset[g][i];
                for (unsigned mask = 1; mask < 16; ++mask) {
                    int h = i * 4 + std::countr_zero(mask);
                    auto v = k.lut[(2 * g) * 1024 + (2 * h % 4) * 256 + (1 << (h / 2))];
                    u32 sum = v + table[mask & (mask - 1)];
                    table[mask] = std::min(sum, sum - p);
                }
            }
            for (int f = g * 16; f < g * 16 + 16; ++f)
                for (int r = 0; r < L; r += 4)
                    for (int a = 0; a < Rank; ++a) {
                        auto dst = packed.p + (f * L + r) * Rank + 4 * a;
                        for (int t = 0; t < 4; ++t) {
                            u32 x = k.key[((f / 8 * L + r + t) * 8 + f % 8) * Rank + a].w;
                            // Center first so the signed top byte always fits.
                            x = ((x - (x > p / 2 ? p : 0)) + 0x80808080u) ^ 0x80808080u;
                            for (int b = 0; b < 4; ++b)
                                reinterpret_cast<u8 *>(dst + b)[t] = x >> (8 * b);
                        }
                    }
        });
    }
    using Panel = u16[L][16][16];
    static void pack(const u64 *w, Panel &a) {
        for (int col = 0; col < 16; ++col)
            for (int r = 0; r < L; ++r)
                for (int s = 0; s < 4; ++s) {
                    u64 v = w[(col * L + r) * 4 + s];
                    for (int h = 0; h < 4; ++h)
                        a[r][s + h * 4][col] = _pext_u64(v >> h, 0x1111111111111111ull);
                }
    }
    static void transpose(Z *x) {
        // Interleave at byte then halfword granularity inside 128-bit quarters.
        Z a = _mm512_unpacklo_epi8(x[0], x[1]), b = _mm512_unpackhi_epi8(x[0], x[1]);
        Z c = _mm512_unpacklo_epi8(x[2], x[3]), d = _mm512_unpackhi_epi8(x[2], x[3]);
        Z u = _mm512_unpacklo_epi16(a, c), v = _mm512_unpackhi_epi16(a, c);
        Z w = _mm512_unpacklo_epi16(b, d), y = _mm512_unpackhi_epi16(b, d);
        a = _mm512_unpacklo_epi32(u, v);
        b = _mm512_unpackhi_epi32(u, v);
        c = _mm512_unpacklo_epi32(w, y);
        d = _mm512_unpackhi_epi32(w, y);
        x[0] = _mm512_unpacklo_epi64(a, c);
        x[1] = _mm512_unpackhi_epi64(a, c);
        x[2] = _mm512_unpacklo_epi64(b, d);
        x[3] = _mm512_unpackhi_epi64(b, d);
    }
    template <int N> void multiply(const Z *x, int f, int rank, u32 *out) const {
        Z acc[N][7]{};
        auto k = packed.p + f * L * Rank + rank * 4;
        for (int r = 0; r < L; r += 4) {
#pragma GCC unroll 4
            for (int h = 0; h < N; ++h)
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    Z y = splat(k[r * Rank + h * 4 + j]);
#pragma GCC unroll 4
                    for (int i = 0; i < 4; ++i)
                        acc[h][i + j] = _mm512_dpbusd_epi32(acc[h][i + j], x[r + i], y);
                }
        }
        // At most 4 * 256 byte products per diagonal. The two signed
        // halves fit i64. Fold 2^32 to twice the prime's complement.
        for (int h = 0; h < N; ++h) {
            i64 p = P[f / 256], m = (1ll << 31) - p;
            for (int j = 0; j < 16; ++j) {
                auto d = [&](int i) -> i64 { return ((__v16si)acc[h][i])[j]; };
                i64 lo = d(0) + 256 * d(1) + 65536 * d(2) + 16777216 * d(3);
                i64 hi = d(4) + 256 * d(5) + 65536 * d(6) + (lo >> 32);
                i64 z = u32(lo) + hi * (2 * m);
                z = (z & 0x7fffffff) + (z >> 31) * m;
                z = (z & 0x7fffffff) + (z >> 31) * m;
                out[j * CW + f / 256 * Row + (rank + h) * 256 + f % 256] = z < 0    ? z + p
                                                                           : z >= p ? z - p
                                                                                    : z;
            }
        }
    }
    void run(const u64 *w, int count, u32 *out) const {
        CHECK(count % 16 == 0);
        par(count / 16, [&](int panel) {
            alignas(64) Panel a;
            pack(w + size_t(panel) * 16 * H / 64, a);
            alignas(64) Z x[16][L + 4];
            auto dst = out + size_t(panel) * 16 * CW;
            for (int g = 0; g < 32; ++g) {
                auto tw = key.n[g / 16].z;
                auto p = splat(P[g / 16]);
                for (int r = 0; r < L; ++r) {
                    Z v[16];
                    for (int i = 0; i < 16; ++i) {
                        Z z = _mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)a[r][i]));
                        auto pick = [&](int j) {
                            return _mm512_permutexvar_epi32(_mm512_srli_epi32(z, 4 * j),
                                                            load512(subset[g][j]));
                        };
                        v[i] =
                            plus32(red(plus32(pick(0), pick(1)), p), red(plus32(pick(2), pick(3)), p));
                    }
#pragma GCC unroll 4
                    for (int len = 8; len; len >>= 1)
#pragma GCC unroll 8
                        for (int j = 0; j < 8; ++j) {
                            int i = j + (j / len) * len;
                            butterfly(v[i], v[i + len], tw[(128 + 8 * (g % 16) + j) / len], p);
                        }
                    for (int i = 0; i < 16; i++)
                        x[i][r] = v[i];
                }
                for (int i = 0; i < 16; i++) {
                    for (int j = 0; j < L; j += 4)
                        transpose(x[i] + j);
                    multiply<4>(x[i], 16 * g + i, 0, dst);
                    multiply<Rank - 4>(x[i], 16 * g + i, 4, dst);
                }
            }
        });
    }
};
