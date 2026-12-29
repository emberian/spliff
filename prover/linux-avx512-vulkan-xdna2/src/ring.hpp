#pragma once
// The separate CUDA staging script still consumes the v4 headers.
#ifdef SPLIFF_Q36
#include "q36/ring.hpp"
#else
#include "reduction.hpp"
#include <span>
#include <functional>

// All outer equations are over the base field of the leaf. This avoids
// integer quotients between unrelated CRT and sumcheck moduli.
namespace pcs {
constexpr int D = 32, rank = 4, width = D * rank;
constexpr int last = 4;
constexpr int height[] = {H, H, 16384, 8192, 6144};
constexpr int pad = 32 * D, blind = 36 * D, terms = 18;
constexpr int active = height[last] + pad, responseN = active + 2 * terms * D + blind;
constexpr i64 variance = i64(Sigma) * Sigma * (512 * 512 + 1);
// Four base-field image rings and two cubic-field evaluations.
// The blind-only suffix has an eight-ring margin even counting all limbs.
constexpr int equationRings = rank + 2 * 3;
static_assert(blind / D >= equationRings + 8);
using Ring = array<i8, D>;
using Image = array<u64, width>;
using Eval = array<F, D>;
using Table = vector<i32>;
inline int stride(int i) { return i == last ? responseN : height[i]; }
inline int bits(int i) { return i == last ? 8 : 16; }
inline int digits(int i) { return 64 / bits(i); }
inline int ceildiv(int n, int d) { return (n + d - 1) / d; }
inline int lg(int n) { return std::bit_width(unsigned(n - 1)); }
inline vector<Ring> draw(Hash h, int n) {
    h.put(0x434f4c34u);
    vector<Ring> out(n);
    par(ceildiv(n, 1024), [&](int tile) {
        int count = std::min(1024, n - tile * 1024);
        auto p = &out[1024 * tile];
        h.get(p, count * D, tile * 1024 * D);
        for (int j = 0; j < count; ++j)
            for (auto &x : p[j])
                x = (u8(x) & 15) - 8;
    });
    return out;
}
inline void split(i64 x, int b, int n, i32 *dst) {
    const int m = 1 << (b - 1);
    for (int j = 0; j < n; ++j) {
        dst[j] = ((x + m) & (2 * m - 1)) - m;
        x = (x - dst[j]) >> b;
    }
    CHECK(x == 0);
}
inline void encode(F x, int b, i32 *dst) {
    for (u64 a : {x.a, x.b, x.c}) {
        split(a, b, 64 / b, dst);
        dst += 64 / b;
    }
}
inline F mulbase(F f, u64 a) {
    return {reduce(u128(f.a) * a), reduce(u128(f.b) * a), reduce(u128(f.c) * a)};
}
// Negacyclic convolution, transposed when pulling a linear form back.
template <class U, class V> inline void shift(const Ring &c, const U *x, V *out) {
#ifdef __AVX2__
    // Vectorize across output coefficients. The anti-periodic extension
    // handles the wrap without short tails or horizontal reductions.
    if constexpr (sizeof(U) == 4 && sizeof(V) == 8) {
        i32 ext[2 * D];
        for (int i = 0; i < D; ++i) {
            ext[i] = -x[i];
            ext[i + D] = x[i];
        }
#ifdef __AVX512F__
        for (int k = 0; k < D; k += 8) {
            auto v = _mm512_loadu_si512(out + k);
            for (int j = 0; j < D; ++j) {
                auto f = _mm256_loadu_si256((const __m256i *)(ext + D + k - j));
                v = _mm512_add_epi64(v, _mm512_mul_epi32(_mm512_cvtepi32_epi64(f),
                                                          _mm512_set1_epi32(c[j])));
            }
            _mm512_storeu_si512(out + k, v);
        }
#else
        for (int k = 0; k < D; k += 4) {
            auto v = _mm256_loadu_si256((const __m256i *)(out + k));
            for (int j = 0; j < D; ++j) {
                auto f = _mm_loadu_si128((const __m128i *)(ext + D + k - j));
                v = _mm256_add_epi64(v, _mm256_mul_epi32(_mm256_cvtepi32_epi64(f),
                                                          _mm256_set1_epi32(c[j])));
            }
            _mm256_storeu_si256((__m256i *)(out + k), v);
        }
#endif
        return;
    }
#endif
    for (int a = 0; a < D; ++a) {
        for (int j = 0; j < D - a; ++j)
            out[a + j] += i64(c[a]) * x[j];
        for (int j = D - a; j < D; ++j)
            out[a + j - D] -= i64(c[a]) * x[j];
    }
}
inline Eval act(const Ring &c, const F *x, bool transpose) {
    Eval out;
    for (int j = 0; j < D; ++j) {
        Dot v;
        for (int k = 0; k < D; ++k) {
            int a = transpose ? k - j : j - k;
            v.add(x[k], a < 0 ? -c[a + D] : c[a]);
        }
        out[j] = v.sum();
    }
    return out;
}
#ifdef VERIFIER_ONLY
extern "C" const u64 public_parameters[];
#endif
struct KeyMap {
    int n;
#ifdef VERIFIER_ONLY
    std::span<const u64> a;
    explicit KeyMap(int step) : n(stride(step)) {
        size_t off = 16;
        for (int i = 0; i < step; ++i)
            off += stride(i) * rank;
        a = {public_parameters + off, size_t(n) * rank};
    }
#else
    vector<u64> a;
    explicit KeyMap(int step) : n(stride(step)), a(size_t(n) * rank) {
        Hash h("spliff/private/negacyclic/p61/v4");
        h.put(step);
        h.put(n);
        h.put(width);
        h.expand(a.data(), a.size() * 8);
        for (auto &x : a)
            x = canonical(x & prime);
    }
#endif
    // Direct reference MAC. Summing at most n signed 32-bit multiples
    // of centered 61-bit coefficients fits in a signed 128-bit limb.
    template <class Read> Image apply(Read get) const {
        i128 acc[width] = {};
        for (int i = 0; i < n; i += D) {
            auto row = a.data() + i * rank;
            for (int j = 0; j < D; ++j) {
                i64 v = get(i + j);
                if (!v)
                    continue;
                for (int k = 0; k < width; k += D) {
                    for (int t = 0; t < D - j; t++)
                        acc[k + t + j] += i128(v) * row[k + t];
                    for (int t = D - j; t < D; t++)
                        acc[k + t + j - D] -= i128(v) * row[k + t];
                }
            }
        }
        Image u;
        for (int j = 0; j < width; ++j)
            u[j] = fromSigned(acc[j]);
        return u;
    }
    vector<F> transpose(const vector<F> &w) const {
        vector<F> out(n);
        par(n / D, [&](int r) {
            const u64 *row = &a[r * width];
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            // Each lane is one shift. At most 128 products per lane,
            // so the middle limb remains below 384 * 2^52.
            alignas(64) u64 reversed[rank][D * 2];
            for (int i = 0; i < rank; ++i)
                for (int j = 0; j < D; ++j) {
                    auto x = row[i * D + j];
                    reversed[i][D - 1 - j] = x;
                    reversed[i][2 * D - 1 - j] = prime - x;
                }
            for (int j = 0; j < D; j += 8) {
                fp8::Product x, y, z;
                for (int k = 0; k < width; ++k) {
                    auto v = _mm512_loadu_si512(reversed[k / D] + D - 1 - k % D + j);
                    x.mac(v, fp8::broadcast(w[k].a));
                    y.mac(v, fp8::broadcast(w[k].b));
                    z.mac(v, fp8::broadcast(w[k].c));
                }
                fp8::Cubic s{x.value(), y.value(), z.value()};
                for (int i = 0; i < 8; ++i)
                    out[r * D + j + i] = s.lane(i);
            }
#else
            for (int j = 0; j < D; ++j) {
                Dot s;
                for (int k = 0; k < width; k += D)
                    for (int l = 0; l < D; ++l) {
                        int t = l - j;
                        s.add(w[k + l], t < 0 ? -i64(row[t + D + k]) : i64(row[t + k]));
                    }
                out[r * D + j] = s.sum();
            }
#endif
        });
        return out;
    }
};
inline vector<F> randoms(Sample &sm, int n) {
    vector<F> v(n);
    for (auto &x : v)
        x = sm.field();
    return v;
}
inline F dot(const F *x, const F *y, int n) {
    F v{};
    for (int j = 0; j < n; ++j)
        v = v + x[j] * y[j];
    return v;
}
inline Eval evaluate(const i32 *x, const vector<F> &wt, int n) {
    Dot s[D];
    for (int i = 0; i < n / D; ++i)
        for (int j = 0; j < D; ++j)
            s[j].add(wt[i], x[i * D + j]);
    Eval out;
    for (int j = 0; j < D; ++j)
        out[j] = s[j].sum();
    return out;
}
// Independent per-column commitments are reduced to a small number of
// terminal images by committing their balanced digits in the next layer.
struct Matrix {
    int count;
    Table x;
    vector<Image> cm;
};
// Only short terminal tables return to the host. Earlier tables are
// addressed by (step, coefficient offset), including each aligned tail.
struct Carry;
struct Device {
    virtual void images(int step, int off, int n, int dst, const i32 *packed) = 0;
    virtual vector<Image> terminal(int off, int n, const Table &x) = 0;
    virtual void terminalValues(Table &out) = 0;
    virtual void auxiliary(int dst, int ng, const Table &tail) = 0;
    virtual void bridge(const vector<F> &wj, const vector<F> &block, const vector<F> &lane,
                        const F *gate, const vector<F> &col, bool fast) = 0;
    virtual void sideWeights(int dst, const vector<F> &wt, int ng, F expected) = 0;
    virtual void openRows(int step, int cols, int dst, const vector<F> &row) = 0;
    virtual void combine(int step, int dst, const vector<Ring> &c) = 0;
    virtual void equations(int step, int cols, const Carry &prev, const vector<F> &w,
                           const vector<F> &y, F scale, const vector<int> &counts,
                           std::span<const F> bank) = 0;
    virtual vector<Pair> linear(int len, int rounds, const std::function<F(Round)> &consume) = 0;
    virtual ~Device() = default;
};
struct Engine {
    Device *device = nullptr;
    vector<KeyMap> keys;
    Engine() {
        for (int i = 0; i <= last; i++)
            keys.emplace_back(i);
    }
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
    // One byte table suffices for all four rotations. The first 24
    // entries of each row are the negative, wrapped suffix. Four residues
    // and the running sum fit in 64 bits before the Mersenne fold.
    static void binaryImages(const KeyMap &key, const i32 *x, vector<Image> &cm) {
        constexpr int tile = 2048, rows = H / D;
        CHECK(key.n == H);
        int n = cm.size();
        Shared<u32> words(size_t(n) * rows);
        par(ceildiv(n, 32), [&](int t) {
            for (int r = 0; r < rows; r += 16)
                for (int j = t * 32; j < std::min(n, t * 32 + 32); ++j)
                    for (int a = 0; a < 16; ++a)
                        words[(r + a) * n + j] = x[j * rows + r + a];
        });
        // Split the ring index so even small batches occupy the team.
        constexpr int parts = 4;
        Shared<Image> partial(size_t(n) * parts);
        par(ceildiv(n, tile) * rank * parts, [&](int job) {
            int first = job / (rank * parts) * tile, end = std::min(n, first + tile);
            int poly = job % rank, part = job / rank % parts;
            alignas(64) u64 acc[tile][D]{};
            alignas(64) u64 tab[256][56];
            const auto p = _mm512_set1_epi64(prime);
            std::fill_n(tab[0], 56, 0);
            for (int r = part * (rows / parts); r < (part + 1) * (rows / parts); ++r) {
                auto a = key.a.data() + r * width + poly * D;
                u64 ext[2 * D];
                for (int j = 0; j < D; ++j) {
                    ext[j] = prime - a[j];
                    ext[j + D] = a[j];
                }
                for (int bit = 0; bit < 8; ++bit) {
                    __m512i add[4];
                    for (int j = 0; j < 4; ++j)
                        add[j] = _mm512_loadu_si512(ext + D - bit + 8 * j);
                    for (int i = 0; i < (1 << bit); ++i) {
                        auto dst = tab[i + (1 << bit)];
#pragma GCC unroll 4
                        for (int j = 0; j < 4; ++j) {
                            auto v = _mm512_add_epi64(_mm512_load_si512(tab[i] + 24 + j * 8), add[j]);
                            v = _mm512_min_epu64(v, _mm512_sub_epi64(v, p));
                            _mm512_store_si512(dst + 24 + j * 8, v);
                            if (j)
                                _mm512_store_si512(dst + (j - 1) * 8, _mm512_sub_epi64(p, v));
                        }
                    }
                }
                for (int i = first; i < end; ++i) {
                    u32 word = words[r * n + i];
                    if (!word)
                        continue;
#pragma GCC unroll 4
                    for (int j = 0; j < D; j += 8) {
                        auto load = [&](int k) {
                            return _mm512_load_si512(tab[(word >> (k * 8)) & 255] + 24 - 8 * k + j);
                        };
                        auto u = _mm512_add_epi64(load(0), load(1));
                        auto v = _mm512_add_epi64(load(2), load(3));
                        auto z = acc[i - first] + j;
                        auto t = _mm512_add_epi64(_mm512_load_si512(z), _mm512_add_epi64(u, v));
                        _mm512_store_si512(z, _mm512_add_epi64(_mm512_and_si512(t, p),
                                                                _mm512_srli_epi64(t, 61)));
                    }
                }
            }
            for (int i = first; i < end; ++i)
                std::copy_n(acc[i - first], D, partial[part * n + i].data() + poly * D);
        });
        par(n, [&](int i) {
            for (int j = 0; j < width; ++j) {
                u64 sum = 0;
                for (int k = 0; k < parts; ++k)
                    sum += canonical(partial[k * n + i][j]);
                cm[i][j] = canonical((sum & prime) + (sum >> 61));
            }
        });
    }
    // Rotate the short operand, with an unsigned bias on BOTH halves
    // of its anti-periodic extension. The bias contribution is constant
    // across output coordinates. Each product fits below 2^48 and a
    // whole column of at most 65536 terms fits in a 64-bit lane.
    static void shortImages(const KeyMap &key, const i32 *x, vector<Image> &cm) {
        constexpr int bias = H;
        constexpr u64 mask = (1u << 31) - 1;
        int n = cm.size();
        u64 correction[rank]{};
        for (int k = 0; k < rank; ++k) {
            u128 sum = 0;
            for (int i = 0; i < key.n; i += D)
                for (int a = 0; a < D; ++a)
                    sum += key.a[i * rank + k * D + a];
            correction[k] = reduce(sum * bias);
        }
        par(n * rank, [&](int task) {
            int j = task / rank, k = task % rank;
            auto src = x + size_t(j) * key.n;
            __m512i lo[4]{}, hi[4]{};
            for (int i = 0; i < key.n; i += D) {
                auto a = &key.a[i * rank + k * D];
                alignas(64) u64 ext[2 * D];
                for (int b = 0; b < D; ++b) {
                    ext[b] = bias - i64(src[i + b]);
                    ext[D + b] = bias + i64(src[i + b]);
                }
                for (int b = 0; b < D; ++b) {
                    auto l = _mm512_set1_epi64(a[b] & mask), h = _mm512_set1_epi64(a[b] >> 31);
#pragma GCC unroll 4
                    for (int t = 0; t < 4; ++t) {
                        auto v = _mm512_loadu_si512(ext + D - b + 8 * t);
                        lo[t] = _mm512_madd52lo_epu64(lo[t], v, l);
                        hi[t] = _mm512_madd52lo_epu64(hi[t], v, h);
                    }
                }
            }
            for (int b = 0; b < D; ++b) {
                u128 v = u64(lo[b / 8][b % 8]) + (u128(u64(hi[b / 8][b % 8])) << 31);
                cm[j][k * D + b] = canonical(reduce(v) + prime - correction[k]);
            }
        });
    }
#endif
    vector<Image> commit(int level, const i32 *x, int n, bool binary = false) {
        auto &key = keys[level];
        vector<Image> cm(n);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
        if (binary && level == 0) {
            binaryImages(key, x, cm);
            return cm;
        }
        if (!binary && std::all_of(x, x + size_t(n) * key.n,
                                  [](i32 t) { return -H <= t && t <= H; })) {
            shortImages(key, x, cm);
            return cm;
        }
#endif
#ifdef __AVX2__
        // Reuse the sixteen 4-bit subset sums for each negacyclic row
        // across a tile of packed columns. Residues fit in 61 bits.
        if (binary) {
            constexpr int tile = 512;
            par(ceildiv(n, tile) * rank, [&](int job) {
                const int first = job / rank * tile, end = std::min(n, first + tile), k = job % rank;
                alignas(64) u64 acc[tile][D] = {};
                for (int row = 0; row < key.n / D; row++) {
                    auto a = &key.a[row * width + k * D];
                    alignas(64) u64 table[8][16][D] = {};
                    for (int chunk = 0; chunk < 8; chunk++)
                        for (int m = 1; m < 16; ++m) {
                            int s = chunk * 4 + std::countr_zero(unsigned(m));
                            for (int j = 0; j < D; j++) {
                                u64 t = j < s ? prime - a[j + D - s] : a[j - s];
                                table[chunk][m][j] = canonical(table[chunk][m & (m - 1)][j] + t);
                            }
                        }
                    for (int i = first; i < end; i++) {
                        u32 w = x[i * key.n / D + row];
                        auto z = acc[i - first];
                        for (int j = 0; j < D; j++) {
                            u64 t = z[j];
                            for (int m = 0; m < 8; m++) {
                                t += table[m][(w >> (4 * m)) & 15][j];
                                if ((m & 3) == 3)
                                    t = (t & prime) + (t >> 61);
                            }
                            z[j] = t;
                        }
                    }
                }
                for (int i = first; i < end; ++i)
                    for (int j = 0; j < D; j++)
                        cm[i][k * D + j] = canonical(acc[i - first][j]);
            });
            return cm;
        }
#endif
        par(n, [&](int j) {
            cm[j] = key.apply([&](int i) {
                size_t pos = size_t(j) * key.n + i;
                return binary ? int((u32(x[pos / 32]) >> (pos % 32)) & 1) : x[pos];
            });
        });
        return cm;
    }
    Table reset(const i64 *x, int n, int b, int planes) {
        Table out(n * planes);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        // Bias all digits with one addition so carries propagate before
        // extracting the signed bytes or words. Keep split's range check.
        if (n % 8 == 0 && ((b == 16 && (planes == 3 || planes == 4)) ||
                           (b == 8 && (planes == 5 || planes == 8)))) {
            u64 top = ~0ull >> (64 - b * planes);
            u64 offset = top / ((1u << b) - 1) << (b - 1);
            auto bias = _mm512_set1_epi64(offset);
            par(ceildiv(n, 512), [&](int h) {
                for (int i = h * 512; i < std::min(n, (h + 1) * 512); i += 8) {
                    auto v = _mm512_loadu_si512(x + i);
                    auto t = _mm512_add_epi64(v, bias);
                    if (top == ~0ull)
                        CHECK(!_mm512_cmpgt_epi64_mask(v, _mm512_set1_epi64(top - offset)));
                    else
                        CHECK(!_mm512_cmpgt_epu64_mask(t, _mm512_set1_epi64(top)));
                    auto packed = _mm512_xor_si512(t, bias);
                    for (int j = 0; j < 2; ++j) {
                        auto half = j ? _mm512_extracti64x4_epi64(packed, 1)
                                      : _mm512_castsi512_si256(packed);
                        auto dst = &out[(i + 4 * j) * planes];
                        if (b == 16) {
                            auto wide = _mm512_cvtepi16_epi32(half);
                            _mm512_mask_compressstoreu_epi32(dst, planes == 3 ? 0x7777 : 0xffff, wide);
                        } else {
                            auto mask = planes == 5 ? 0x1f1f : 0xffff;
                            _mm512_mask_compressstoreu_epi32(dst, mask,
                                _mm512_cvtepi8_epi32(_mm256_castsi256_si128(half)));
                            _mm512_mask_compressstoreu_epi32(dst + 2 * planes, mask,
                                _mm512_cvtepi8_epi32(_mm256_extracti128_si256(half, 1)));
                        }
                    }
                }
            });
            return out;
        }
#endif
        par(ceildiv(n, 512), [&](int h) {
            for (int i = h * 512; i < std::min(n, (h + 1) * 512); ++i)
                split(x[i], b, planes, &out[i * planes]);
        });
        return out;
    }
};
} // namespace pcs
#endif
