#pragma once
#include "ring.hpp"

namespace pcs {
// After folding, A*z - C*c = q*d as an integer vector. Split A and
// q in radix 4096. The three rows check
//   A_i*z + carry_i - q_i*d - [i=0] C*c = 4096*carry_(i+1)
// with both endpoint carries zero. Bind d and the two interior carries
// in the same child table as z before sampling the three sets of weights.
inline int liftLength(int step) {
    return height[step - 1] * planes(step) + imageWidth(step - 1) * limbs * liftDigits(step);
}
inline void lift(const KeyMap &key, const vector<i64> &z, const vector<i64> &sum, Table &v,
                 Device *gpu = nullptr) {
    int next = key.step + 1, digits = liftDigits(next), cols = key.cols;
    int at = v.size();
    v.resize(liftLength(next));
    CHECK(at == key.n * planes(next) && int(sum.size()) == cols);
    auto partial = gpu ? gpu->liftProducts(key.step, z) : vector<i64>{};
    par(cols / D, [&](int poly) {
        i128 row[limbs][D]{};
        // Signed 32-bit halves keep the accumulations in 64 bits
        // even for a full B4 digit column.
        i64 lo[limbs][D]{}, hi[limbs][D]{};
        if (gpu) {
            for (int i = 0; i < limbs; ++i) {
                std::copy_n(&partial[2 * i * cols + poly * D], D, lo[i]);
                std::copy_n(&partial[(2 * i + 1) * cols + poly * D], D, hi[i]);
            }
        } else {
            for (int t = 0; t < key.n / D; ++t) {
                auto a = key.a.data() + t * cols + poly * D;
                for (int h = 0; h < limbs; h++) {
                    i32 ext[2 * D];
                    for (int j = 0; j < D; j++) {
                        ext[D + j] = limb(a[j], h);
                        ext[j] = -ext[D + j];
                    }
                    for (int j = 0; j < D; j++) {
                        i64 x = z[t * D + j];
                        i32 l = x, r = (x - l) >> 32;
                        for (int k = 0; k < D; k++) {
                            lo[h][k] += i64(l) * ext[D - j + k];
                            hi[h][k] += i64(r) * ext[D - j + k];
                        }
                    }
                }
            }
        }
        for (int i = 0; i < limbs; i++)
            for (int j = 0; j < D; j++)
                row[i][j] = lo[i][j] + i128(hi[i][j]) * (1ll << 32);
        for (int j = 0; j < D; ++j) {
            int k = poly * D + j;
            i64 q = modulus(key.step, k);
            row[0][j] -= sum[k];
            i128 s = 0;
            for (int i = limbs; i-- > 0;)
                s = s * radix + row[i][j];
            CHECK(s % q == 0 && s / q >= INT64_MIN && s / q <= INT64_MAX);
            i64 d = s / q;
            auto dst = v.data() + at + k * limbs * digits;
            split(d, bits(next), digits, dst);
            i128 carry = 0;
            for (int i = 0; i < limbs; ++i) {
                carry += row[i][j] - i128(limb(q, i)) * d;
                CHECK(carry % radix == 0);
                carry /= radix;
                CHECK(carry >= INT64_MIN && carry <= INT64_MAX);
                if (i + 1 < limbs)
                    split(i64(carry), bits(next), digits, dst + (i + 1) * digits);
            }
            CHECK(carry == 0);
        }
    });
}
inline F carryWeight(const KeyMap &key, const vector<F> &w, int k, int i) {
    if (i)
        return w[i * key.cols + k] - w[(i - 1) * key.cols + k].times(radix);
    F f{};
    for (int j = 0; j < limbs; ++j)
        f = f - w[j * key.cols + k].times(limb(modulus(key.step, k), j));
    return f;
}
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
// Each 13-bit slice of a weight is dotted with 12-bit signed key
// limbs. Widen between polynomials, before any 32-bit sum can wrap.
inline vector<F> packedTranspose(const KeyMap &key, const vector<F> &w) {
    static_assert(D * 4095LL * 8191 <= INT32_MAX);
    using Slices = array<array<i32, 5>, D / 2>;
    vector<Slices> weights(w.size() / D * 3);
    for (int j = 0; j < int(w.size()); ++j) {
        int c = 0;
        for (u64 x : {w[j].a, w[j].b, w[j].c}) {
            auto &a = weights[3 * (j / D) + c++][(j % D) / 2];
            for (int i = 0; i < 5; i++, x >>= 13)
                a[i] |= i32(x & 8191) << (16 * (j & 1));
        }
    }
    vector<F> a(key.n);
    par(key.n / D, [&](int t) {
        auto src = &key.a[t * key.cols];
        alignas(32) i64 total[3][5][D]{};
        for (int off = 0; off < key.cols; off += D) {
            for (int l = 0; l < limbs; l++) {
                i16 rev[2 * D];
                for (int k = 0; k < D; k++) {
                    int b = limb(src[off + k], l);
                    rev[D - 1 - k] = b;
                    rev[2 * D - 1 - k] = -b;
                }
                i16 pairs[2 * D][2];
                for (int k = 1; k < 2 * D; ++k) {
                    pairs[k][0] = rev[k];
                    pairs[k][1] = rev[k - 1];
                }
                for (int k = 0; k < D; k += 8) {
                    for (int c = 0; c < 3; c++) {
                        auto &p = weights[3 * ((l * key.cols + off) / D) + c];
                        __m256i acc[5]{};
                        for (int j = 0; j < D / 2; j++) {
                            auto x = _mm256_loadu_si256((const __m256i *)pairs[D - 1 - 2*j + k]);
                            for (int r = 0; r < 5; ++r) {
                                auto y = _mm256_set1_epi32(p[j][r]);
#ifdef __AVXVNNI__
                                acc[r] = _mm256_dpwssd_avx_epi32(acc[r], x, y);
#else
                                acc[r] = _mm256_dpwssd_epi32(acc[r], x, y);
#endif
                            }
                        }
                        for (int r = 0; r < 5; ++r) {
                            auto dst = (__m256i *)(total[c][r] + k);
                            auto v = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc[r]));
                            auto u = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc[r], 1));
                            dst[0] = _mm256_add_epi64(dst[0], v);
                            dst[1] = _mm256_add_epi64(dst[1], u);
                        }
                    }
                }
            }
        }
        for (int k = 0; k < D; k++) {
            auto join = [&](int c) {
                i128 x = 0;
                for (int r = 5; r-- > 0;)
                    x = x * 8192 + total[c][r][k];
                return fromSigned(x);
            };
            a[t * D + k] = {join(0), join(1), join(2)};
        }
    });
    return a;
}
#endif
// Same transposed ring action as z, but the three short key limbs
// have independent random weights.
inline vector<F> transpose(const KeyMap &key, const vector<F> &w) {
#if defined(VERIFIER_ONLY) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
    if (key.step == last - 1)
        return packedTranspose(key, w);
#endif
    vector<F> a(key.n);
    par(key.n / D, [&](int t) {
        auto src = &key.a[t * key.cols];
        i64 result[6][D]{};
        for (int off = 0; off < key.cols; off += D) {
            for (int l = 0; l < limbs; l++) {
                i32 ext[2 * D];
                for (int k = 0; k < D; k++) {
                    int b = limb(src[off + k], l);
                    ext[D - 1 - k] = b;
                    ext[2 * D - 1 - k] = -b;
                }
                for (int j = 0; j < D; j++) {
                    F f = w[l * key.cols + off + j];
                    int h = 0;
                    for (u64 x : {f.a, f.b, f.c}) {
                        i32 low = x & 0x7fffffff, high = x >> 31;
                        for (int k = 0; k < D; k++) {
                            i32 e = ext[D - 1 - j + k];
                            result[h][k] += i64(e) * low;
                            result[h + 1][k] += i64(e) * high;
                        }
                        h += 2;
                    }
                }
            }
        }
        for (int k = 0; k < D; k++) {
            auto limbSum = [&](int i) {
                return fromSigned(result[i][k] + i128(result[i + 1][k]) * (1ll << 31));
            };
            a[t * D + k] = {limbSum(0), limbSum(2), limbSum(4)};
        }
    });
    return a;
}
} // namespace pcs
