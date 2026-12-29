#pragma once
#include "common.hpp"
// F_p[X]/(X^3-5), p=2^61-1. 5^((p-1)/3) != 1.
// Multiplication uses at most 11*(p-1)^2 per 128-bit accumulator.
constexpr u64 prime = (1ull << 61) - 1;
inline u64 canonical(u64 x) {
    return x >= prime ? x - prime : x;
}
inline u64 reduce(u128 x) {
    u128 y = (x & prime) + (x >> 61);
    u64 z = u64(y & prime) + u64(y >> 61);
    return canonical((z & prime) + (z >> 61));
}
inline u64 fromSigned(i128 x) {
    return reduce(u128(x + (i128(prime) << 61) - prime));
}
struct F {
    u64 a, b, c;
    bool valid() const { return a < prime && b < prime && c < prime; }
    static F from(i64 v) { return F{fromSigned(v), 0, 0}; }
    bool operator==(const F &) const = default;
    F operator+(F y) const { return {canonical(a + y.a), canonical(b + y.b), canonical(c + y.c)}; }
    F operator-(F y) const {
        return {canonical(a + prime - y.a), canonical(b + prime - y.b), canonical(c + prime - y.c)};
    }
    F operator*(F y) const {
        u128 u = a, v = b, w = c;
        return {reduce(u * y.a + 5 * (v * y.c + w * y.b)), reduce(u * y.b + v * y.a + 5 * w * y.c),
                reduce(u * y.c + v * y.b + w * y.a)};
    }
    F times(int i) const {
        auto x = *this;
        if (i < 0) {
            x = F{} - x;
            i = -i;
        }
        if (i > 1)
            x = x + x;
        if (i > 2)
            x = x + x;
        return x;
    }
};
static_assert(sizeof(F) == 24);
constexpr F ONE{1, 0, 0};
using Factors = array<F, T>;
struct Dot {
    i128 a = 0, b = 0, c = 0;
    void add(F f, i64 x) {
        a += i128(f.a) * x;
        b += i128(f.b) * x;
        c += i128(f.c) * x;
    }
    F sum() const { return {fromSigned(a), fromSigned(b), fromSigned(c)}; }
};
struct Pair {
    F x, y;
    Pair operator+(Pair p) const { return {x + p.x, y + p.y}; }
    Pair operator-(Pair p) const { return {x - p.x, y - p.y}; }
    Pair operator*(F s) const { return {x * s, y * s}; }
    F prod() const { return x * y; }
    bool operator==(const Pair &) const = default;
};
static_assert(sizeof(Pair) == 48);
struct Mixer {
    Factors a, d;
#ifdef __AVX512IFMA__
    // The six output limbs fit in one vector. Split coefficients at 52
    // bits and shift signed inputs to [0,65535] before unsigned IFMA.
    __m512i lo[T], hi[T], correction;
    void prepare() {
        alignas(64) u64 bias[8] = {};
        for (int i = 0; i < T; i++) {
            alignas(64) u64 v[8] = {a[i].a, a[i].b, a[i].c, d[i].a, d[i].b, d[i].c};
            lo[i] = _mm512_load_si512(v);
            hi[i] = _mm512_srli_epi64(lo[i], 52);
            for (int j = 0; j < 6; j++)
                bias[j] = reduce(u128(bias[j]) + u128(v[j]) * 32768);
        }
        correction = _mm512_sub_epi64(_mm512_set1_epi64(prime), _mm512_load_si512(bias));
    }
    Pair dot(const i16 *v) const {
        __m512i l = correction, h = {};
#pragma GCC unroll 18
        for (int i = 0; i < T; i++) {
            auto x = _mm512_set1_epi64(int(v[i]) + 32768);
            l = _mm512_madd52lo_epu64(l, x, lo[i]);
            h = _mm512_madd52hi_epu64(h, x, lo[i]);
            h = _mm512_madd52lo_epu64(h, x, hi[i]);
        }
        auto p = _mm512_set1_epi64(prime);
        l = _mm512_add_epi64(l, _mm512_srli_epi64(h, 9));
        l = _mm512_add_epi64(l, _mm512_and_si512(p, _mm512_slli_epi64(h, 52)));
        l = _mm512_add_epi64(_mm512_and_si512(l, p), _mm512_srli_epi64(l, 61));
        l = _mm512_min_epu64(l, _mm512_sub_epi64(l, p));
        Pair val;
        _mm512_mask_storeu_epi64(&val, 63, l);
        return val;
    }
#endif
    template <class U> Pair dot(const U *v) const {
        Dot x, y;
        for (int i = 0; i < T; i++) {
            x.add(a[i], v[i]);
            y.add(d[i], v[i]);
        }
        return {x.sum(), y.sum()};
    }
};
struct Sample {
    Hash h;
    u64 buf[128];
    int j = 128;
    u64 off = 0;
    explicit Sample(const Hash &hash) : h(hash) {}
    u64 limb() {
        for (;;) {
            if (j == 128) {
                h.get(buf, sizeof(buf), off);
                j = 0;
                off += sizeof(buf);
            }
            auto x = buf[j++] & prime;
            if (x != prime)
                return x;
        }
    }
    F field() { return {limb(), limb(), limb()}; }
    Mixer mixer() {
        Mixer m;
        for (auto &x : m.a)
            x = field();
        for (auto &x : m.d)
            x = field();
#ifdef __AVX512IFMA__
        m.prepare();
#endif
        return m;
    }
};
static vector<F> eq(const F *r, int bits) {
    vector<F> w(1 << bits);
    w[0] = ONE;
    for (int k = 0; k < bits; k++)
        for (int i = 0; i < (1 << k); i++) {
            F t = w[i] * r[k];
            w[i + (1 << k)] = t;
            w[i] = w[i] - t;
        }
    return w;
}
