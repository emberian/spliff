#pragma once
#include "reduction.hpp"
#include <span>
#include <functional>

#include "partial.hpp"
#include "ifma.hpp"
#include "ntt.hpp"

namespace pcs {
// Staged consumers using only SPLIFF_Q36 retain the v5 transcript.
#ifdef SPLIFF_Q36_V6
constexpr bool compactWire = true;
#else
constexpr bool compactWire = false;
#endif
constexpr int last = 5;
constexpr int height[] = {H, H, H, 32768, 16384, 16384};
constexpr int pad = 32 * D, blind = 36 * D, terms = 21;
constexpr int active = height[last] + pad, responseN = active + 2 * terms * D + blind;
constexpr int sampleScale = 8192, shiftRatio = 12, tail = 14, freeRings = 10;
constexpr i64 variance = i64(Sigma) * Sigma * (sampleScale * sampleScale + 1);
constexpr i64 shiftLimit = variance / (shiftRatio * shiftRatio);
constexpr i64 coordinateLimit2 = tail * tail * variance;
constexpr i128 responseLimit2 = 4 * i128(variance) * responseN / 3;
static_assert(4 * i128(coordinateLimit2) < i128(Q36) * Q36);
static_assert(4 * responseLimit2 < i128(Q36) * Q36);
// The terminal combines Q36 images and two cubic evaluations.
// The blind-only suffix has an independent margin even counting all limbs.
constexpr int equationRings = rank + 2 * 3;
static_assert(blind / D >= equationRings + freeRings);
static_assert([] {
    for (int n : height)
        if (n % D || n / D > 2048)
            return false;
    return responseN % D == 0 && responseN / D <= 2048;
}());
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
template <class C, class U, class V> inline void shift(const C &c, const U *x, V *out) {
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
                v = _mm512_add_epi64(
                    v, _mm512_mul_epi32(_mm512_cvtepi32_epi64(f), _mm512_set1_epi32(c[j])));
            }
            _mm512_storeu_si512(out + k, v);
        }
#else
        for (int k = 0; k < D; k += 4) {
            auto v = _mm256_loadu_si256((const __m256i *)(out + k));
            for (int j = 0; j < D; ++j) {
                auto f = _mm_loadu_si128((const __m128i *)(ext + D + k - j));
                v = _mm256_add_epi64(
                    v, _mm256_mul_epi32(_mm256_cvtepi32_epi64(f), _mm256_set1_epi32(c[j])));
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
// Store the B4 map in the basis X^s (X^4)^j, s=0..3. This makes a
// degree-64 challenge act on each coset without changing either prime.
inline int imageWidth(int step) { return step ? width : CW; }
inline int imageDigits(int step) { return step == 1 ? 1 : step == last ? (compactWire ? 4 : 5) : 3; }
inline int imageBits(int step) { return step == last && compactWire ? 9 : bits(step); }
// At most 20 short columns feed the final integer fold for either arity.
// 20 * 64 * 8 * 32768 < 2^29, leaving room for balanced byte carries.
inline int planes(int step) { return step == last ? (compactWire ? 4 : 5) : step == 2 ? 4 : 3; }
inline int liftDigits(int step) { return step == last ? 6 : 4; }
constexpr int limbs = 3, radix = 4096;
inline u64 modulus(int step, int k) { return step ? Q36 : P[k / Row]; }
inline int limb(u64 a, int i) { return (a >> (12 * i)) & (radix - 1); }
// Number of u64 words in the embedded key. Both B4 primes fit in
// 31 bits, so the verifier can load two coefficients per word.
inline size_t keySize(int step) {
    size_t n = size_t(stride(step)) / D * imageWidth(step);
    return !step ? n / 2 : step == last ? 2 * n : n;
}
struct KeyMap {
    int step, n, cols;
#ifdef VERIFIER_ONLY
    std::span<const u64> a;
    explicit KeyMap(int step) : step(step), n(stride(step)), cols(imageWidth(step)) {
        size_t off = 16;
        for (int i = 0; i < step; ++i)
            off += keySize(i);
        a = {public_parameters + off, keySize(step)};
    }
#else
    vector<u64> a, freq;
    std::unique_ptr<Key> b4;
#if defined(ZEN) && !defined(VULKAN)
    std::unique_ptr<BinaryCommit> binary;
#endif
    explicit KeyMap(int step)
        : step(step), n(stride(step)), cols(imageWidth(step)), a(size_t(n) / D * cols) {
        if (!step) {
            b4 = std::make_unique<Key>(H);
#if defined(ZEN) && !defined(VULKAN)
            binary = std::make_unique<BinaryCommit>(*b4);
#endif
            par(H / D, [&](int t) {
                for (int k = 0; k < CW; ++k) {
                    int r = 4 * (k % D) + (k / D) % 4 - t % 4;
                    const auto *p = b4->coeff.data() + (k / Row * L + t / 4) * Row + k % Row / 256 * 256;
                    u32 x = p[r & 255];
                    a[t * CW + k] = r < 0 && x ? P[k / Row] - x : x;
                }
            });
            return;
        }
        Hash h("spliff/private/q36/key/v5");
        h.put(step);
        h.put(n);
        h.put(width);
        h.expand(a.data(), a.size() * 8);
        for (size_t j = 0; j < a.size(); ++j) {
            auto &x = a[j];
            x &= (1ull << 36) - 1;
            if (x >= Q36) {
                Hash retry = h;
                retry.put(j);
                for (u64 offset = 0; x >= Q36; offset += 8) {
                    retry.get(&x, 8, offset);
                    x &= (1ull << 36) - 1;
                }
            }
        }
        freq.resize(2 * a.size());
        par(rank, [&](int poly) {
            for (int r = 0; r < n / D; r++) {
                u64 t[D];
                std::copy_n(&a[r * width + poly * D], D, t);
                transform(t);
                for (int s = 0; s < slots; s++) {
                    auto ext = &freq[((poly * slots + s) * (n / D) + r) * 16];
                    for (int j = 0; j < 8; j++) {
                        ext[j + 8] = t[s * 8 + j];
                        ext[j] = qmul(twist(s), ext[j + 8]);
                    }
                }
            }
        });
    }
#endif
    // Compute an entire column, retaining the low and high limbs of
    // the dot products until the final reduction. Rows are independent.
    Image apply(const i32 *src) const {
        CHECK(step > 0);
        Image out;
        vector<u64> x(n);
        par(n / D, [&](int r) {
            u64 f[D];
            for (int k = 0; k < D; k++)
                f[k] = src[r * D + k] < 0 ? Q36 + src[r * D + k] : u64(src[r * D + k]);
            transform(f);
            for (int s = 0; s < slots; s++)
                std::copy_n(f + s * 8, 8, &x[(s * (n / D) + r) * 8]);
        });
        par(rank * slots, [&](int job) {
            int s = job % slots;
            u128 v[degree]{};
#ifdef VERIFIER_ONLY
            auto key = a.data();
#else
            auto key=freq.data();
#endif
            for (int start = 0; start < n / D; start += 256) {
#if defined(__AVX512IFMA__)
                __m512i lo{}, hi{};
#endif
                for (int t = start; t < std::min(n / D, start + 256); t++) {
                    auto ext = key + (job * (n / D) + t) * 16;
                    auto p = &x[(s * (n / D) + t) * 8];
#pragma GCC unroll 8
                    for (int j = 0; j < 8; j++) {
#if defined(__AVX512IFMA__)
                        auto u = _mm512_loadu_si512(ext + 8 - j);
                        auto b = _mm512_set1_epi64(p[j]);
                        lo = _mm512_madd52lo_epu64(lo, u, b);
                        hi = _mm512_madd52hi_epu64(hi, u, b);
#else
                        for (int k=0;k<8;k++) v[k]+=u128(p[j])*ext[8+k-j];
#endif
                    }
                }
#if defined(__AVX512IFMA__)
                for (int k = 0; k < 8; k++)
                    v[k] += u64(lo[k]) + (u128(u64(hi[k])) << 52);
#endif
            }
            for (int j = 0; j < 8; j++)
                out[job * 8 + j] = modq(v[j]);
        });
        for (int k = 0; k < width; k += D)
            transform(&out[k], true);
        return out;
    }
};
inline vector<F> randoms(Sample &sm, int n) {
    vector<F> v(n);
    for (auto &x : v)
        x = sm.field();
    return v;
}
// Split the equation weights into independent, domain-separated
// streams. Each stream uses the same exact base-field rejection draw.
inline vector<F> equationWeights(const Hash &prefix, int count) {
    vector<F> weights(count);
    constexpr int chunk = 256;
    par(ceildiv(count, chunk), [&](int i) {
        Hash h = prefix;
        h.put(0x57475436u);
        h.put(i);
        Sample sample(h);
        for (int j = chunk * i; j < std::min(count, chunk * (i + 1)); ++j)
            weights[j] = sample.field();
    });
    return weights;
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
// Keep bulk tables on the device. Return images and folded columns for
// the integer carries, and the final short tables for the response.
struct Carry;
struct Device {
    virtual void images(int step, int off, int n, int dst, vector<Image> &raw) = 0;
    virtual vector<i64> liftProducts(int step, const vector<i64> &z) = 0;
    virtual vector<F> transposeProducts(int step, const vector<F> &w) = 0;
    virtual vector<i64> b4Sum(const vector<i32> &c) = 0;
    virtual void uploadDigits(int step, int off, const Table &x) = 0;
#ifdef SPLIFF_Q36_V6
    virtual vector<Image> terminal(int off, int n, const Table &x, int used) = 0;
#else
    virtual vector<Image> terminal(int off, int n, const Table &x) = 0;
#endif
    virtual void terminalValues(Table &out) = 0;
    virtual void auxiliary(int dst, int ng, const Table &tail) = 0;
    virtual void bridge(const vector<F> &wj, const vector<F> &block, const vector<F> &lane,
                        const F *gate, const vector<F> &col, bool fast) = 0;
    virtual void sideWeights(int dst, const vector<F> &wt, int ng, F expected) = 0;
    virtual void openRows(int step, int cols, int dst, const vector<F> &row) = 0;
    virtual void combine(int step, vector<i64> &out, const vector<Ring> &c) = 0;
    virtual void equations(int step, int cols, const Carry &prev, const vector<F> &w, const vector<F> &y,
                           F scale, const vector<int> &counts,
#ifdef SPLIFF_Q36_V6
                           int bankOffset,
#endif
                           std::span<const F> bank, const vector<F> &weights) = 0;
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
#ifndef VERIFIER_ONLY
    Table b4Images(const i32 *packed, int count) {
        auto &k = *keys[0].b4;
        Table v(size_t(count) * CW);
#if defined(ZEN) && !defined(VULKAN)
        keys[0].binary->run(reinterpret_cast<const u64 *>(packed), count, (u32 *)v.data());
#else
        Shared<u32> permuted(size_t(count) * (H / 32));
        par(count, [&](int j) {
            auto x = (const u64 *)packed + size_t(j) * H / 64;
            auto y = (u64 *)permuted.p + size_t(j) * H / 64;
            for (int r = 0; r < H / 64; r += 4)
                for (int i = 0; i < 4; i++) {
                    u64 a = 0;
                    for (int b = 0; b < 4; b++)
                        a |= _pdep_u64(x[r + b] >> (16 * i), 0x1111111111111111ull << b);
                    y[r + i] = a;
                }
        });
        commitCPU(k, permuted.p, (u32 *)v.data(), count / K);
#endif
        par(count, [&](int j) {
            for (int i = 0; i < CW; i += 256) {
                auto poly = &v[j * CW + i];
                u32 a[256];
                memcpy(a, poly, sizeof(a));
                auto &ntt = k.n[i / Row];
                ntt.inverse(a);
                for (int t = 0; t < 256; t++) {
                    u32 u = a[t % 64 * 4 + t / 64];
                    poly[t] = i32(u) - (u > ntt.p / 2 ? i32(ntt.p) : 0);
                }
            }
        });
        return v;
    }
#endif
    vector<Image> commit(int level, const i32 *x, int n) {
        auto &key = keys[level];
        vector<Image> cm(n);
        int first = 0;
#if defined(__AVX512IFMA__) && !defined(VERIFIER_ONLY) && !defined(VULKAN)
        if (n >= 4 * omp_get_max_threads()) {
            first = n / 4 * 4;
            par(first / 4, [&](int t) {
                FourImages tile;
                tile.apply(x + size_t(t) * 4 * key.n, key.n, key.freq.data(), &cm[t * 4]);
            });
        }
#endif
        par(n - first, [&](int i) {
            int j = first + i;
            cm[j] = key.apply(x + size_t(j) * key.n);
        });
        return cm;
    }
    static Table reset(const i64 *x, int n, int b, int planes) {
        Table out(n * planes);
        // Keep the integer representative for the carry identity. Three
        // balanced low digits leave an unsigned top digit in [0,512].
        if (b == 9) {
            CHECK(planes == 4 && n % D == 0);
            par(n / D, [&](int r) {
                for (int i = r * D; i < (r + 1) * D; ++i) {
                    i64 v = x[i];
                    CHECK(v >= 0 && u64(v) < Q36);
                    for (int j = 0; j < 3; j++) {
                        int digit = ((v + 256) & 511) - 256;
                        out[4 * i + j] = digit;
                        v = (v - digit) >> 9;
                    }
                    out[4 * i + 3] = v;
                }
            });
            return out;
        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
        // Bias all digits with one addition so carries propagate before
        // extracting the signed bytes or words. Keep split's range check.
        if (n % 8 == 0 &&
            ((b == 16 && (planes == 3 || planes == 4)) || (b == 8 && (planes == 5 || planes == 8)))) {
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
                        auto half =
                            j ? _mm512_extracti64x4_epi64(packed, 1) : _mm512_castsi512_si256(packed);
                        auto dst = &out[(i + 4 * j) * planes];
                        if (b == 16) {
                            auto wide = _mm512_cvtepi16_epi32(half);
                            _mm512_mask_compressstoreu_epi32(dst, planes == 3 ? 0x7777 : 0xffff, wide);
                        } else {
                            auto mask = planes == 5 ? 0x1f1f : 0xffff;
                            _mm512_mask_compressstoreu_epi32(
                                dst, mask, _mm512_cvtepi8_epi32(_mm256_castsi256_si128(half)));
                            _mm512_mask_compressstoreu_epi32(
                                dst + 2 * planes, mask,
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
