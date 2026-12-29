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
#ifdef __AVX512F__
    // y < 2^67 + 2^61, so z <= p + 64. One subtraction suffices.
    return canonical(z);
#else
    return canonical((z & prime) + (z >> 61));
#endif
}
inline u64 fromSigned(i128 x) {
    if (x >= 0)
        return reduce(u128(x));
    u64 v = reduce(u128(-(x + 1)) + 1);
    return v ? prime - v : 0;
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
    F times(i64 n) const {
        if (n == 0)
            return {};
        if (n == -4) {
            auto t = *this + *this;
            return F{} - (t + t);
        }
        if (n == 1)
            return *this;
        if (n == -1)
            return F{} - *this;
        if (n == -2)
            return F{} - (*this + *this);
        u64 k = fromSigned(n);
        return {reduce(u128(k) * a), reduce(u128(k) * b), reduce(u128(k) * c)};
    }
};
static_assert(sizeof(F) == 24);
constexpr F ONE{1, 0, 0};
using Factors = array<F, T>;
struct Dot {
    u128 a = 0, b = 0, c = 0;
    void add(F f, i64 x) {
        // Negate in the field before multiplying by the unsigned magnitude.
        // At most (p-1)*2^63 < 2^124 per limb, even for INT64_MIN.
        if (x < 0)
            f = F{} - f;
        u64 k = x < 0 ? 0 - u64(x) : u64(x);
        if ((a | b | c) >> 124) {
            a = reduce(a);
            b = reduce(b);
            c = reduce(c);
        }
        a += u128(f.a) * k;
        b += u128(f.b) * k;
        c += u128(f.c) * k;
    }
    F sum() const { return {reduce(a), reduce(b), reduce(c)}; }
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
#if defined(__AVX512F__) && defined(__AVX512IFMA__) && defined(ARITY)
// Each lane is independent. IFMA sees only 52 bits of each operand.
// Keep the carries in separate accumulators until reducing modulo 2^61-1.
namespace fp8 {
using V = __m512i;
inline V broadcast(u64 x) { return _mm512_set1_epi64(x); }
inline V add(V x, V y) { return _mm512_add_epi64(x, y); }
inline V sub(V x, V y) { return _mm512_sub_epi64(x, y); }
inline V canon(V x) { return _mm512_min_epu64(x, sub(x, broadcast(prime))); }
inline V fold(V x) { return canon(add(x & broadcast(prime), _mm512_srli_epi64(x, 61))); }
inline V low(V l, V h) {
    return fold(add(l, add(_mm512_srli_epi64(h, 9), _mm512_slli_epi64(h, 52) & broadcast(prime))));
}
struct Cubic {
    V a, b, c;
    static Cubic splat(F f) { return {broadcast(f.a), broadcast(f.b), broadcast(f.c)}; }
    Cubic operator-(Cubic y) const {
        auto diff = [](V x, V y) { return canon(add(sub(x, y), broadcast(prime))); };
        return {diff(a, y.a), diff(b, y.b), diff(c, y.c)};
    }
    Cubic operator+(Cubic y) const {
        return {canon(add(a, y.a)), canon(add(b, y.b)), canon(add(c, y.c))};
    }
    F sum() const {
        auto total = [](V v) { return reduce(u64(_mm512_reduce_add_epi64(v))); };
        return {total(a), total(b), total(c)};
    }
    F lane(int j) const { return {u64(a[j]), u64(b[j]), u64(c[j])}; }
    void put(int j, F f) { a[j] = f.a; b[j] = f.b; c[j] = f.c; }
};
// Product = lo + mid*2^52 + hi*2^104. A sum of three products
// has hi < 3*2^18. Reduce 2^104 to 2^43 before the final fold.
struct Product {
    V lo{}, mid{}, hi{};
    void mac(V x, V y) {
        auto a = _mm512_srli_epi64(x, 52), b = _mm512_srli_epi64(y, 52);
        lo = _mm512_madd52lo_epu64(lo, x, y);
        mid = _mm512_madd52hi_epu64(mid, x, y);
        mid = _mm512_madd52lo_epu64(mid, a, y);
        mid = _mm512_madd52lo_epu64(mid, x, b);
        hi = _mm512_madd52hi_epu64(hi, a, y);
        hi = _mm512_madd52hi_epu64(hi, x, b);
        hi = _mm512_madd52lo_epu64(hi, a, b);
    }
    V value() const {
        auto u = add(_mm512_slli_epi64(hi, 43) & broadcast(prime), _mm512_srli_epi64(hi, 18));
        return low(add(lo, u), mid);
    }
};
[[gnu::always_inline]] inline Cubic operator*(const Cubic &x, const Cubic &y) {
    auto times5 = [](V v) { return fold(add(v, _mm512_slli_epi64(v, 2))); };
    V b = times5(y.b), c = times5(y.c);
    Product u, v, w;
    u.mac(x.a, y.a); u.mac(x.b, c); u.mac(x.c, b);
    v.mac(x.a, y.b); v.mac(x.b, y.a); v.mac(x.c, c);
    w.mac(x.a, y.c); w.mac(x.b, y.b); w.mac(x.c, y.a);
    return {u.value(), v.value(), w.value()};
}
// Up to 2048 short coefficients, biased into [0,2^18). Products
// fit in 52 bits and all partial sums fit below 2^60.
struct ShortDot {
    Cubic l{}, h{};
    static constexpr int bias = 1 << 17;
    void mac(F f, V x) {
        auto part = [&](V &lo, V &hi, u64 a) {
            lo = _mm512_madd52lo_epu64(lo, x, broadcast(a & ((1u << 31) - 1)));
            hi = _mm512_madd52lo_epu64(hi, x, broadcast(a >> 31));
        };
        part(l.a, h.a, f.a); part(l.b, h.b, f.b); part(l.c, h.c, f.c);
    }
    Cubic value(F correction) const {
        auto merge = [](V x, V y) {
            return fold(add(x, add(_mm512_srli_epi64(y, 30), _mm512_slli_epi64(y, 31) & broadcast(prime))));
        };
        return Cubic{merge(l.a, h.a), merge(l.b, h.b), merge(l.c, h.c)} - Cubic::splat(correction);
    }
};
// Accumulate up to 2048 selected 61-bit residues in 52+9 bit limbs.
struct BitDot {
    Cubic l{}, h{};
    void mac(F f, __mmask8 mask) {
        auto part = [&](V &lo, V &hi, u64 a) {
            lo = _mm512_mask_add_epi64(lo, mask, lo, broadcast(a & ((1ull << 52) - 1)));
            hi = _mm512_mask_add_epi64(hi, mask, hi, broadcast(a >> 52));
        };
        part(l.a, h.a, f.a); part(l.b, h.b, f.b); part(l.c, h.c, f.c);
    }
    Cubic value() const { return {low(l.a, h.a), low(l.b, h.b), low(l.c, h.c)}; }
};
} // namespace fp8
#endif
struct Mixer {
    const Factors a, d;
    const F gamma;
    Mixer(Factors a, Factors d, F gamma) : a(a), d(d), gamma(gamma) {
#ifdef __AVX512IFMA__
        prepare();
#endif
    }
    F value(Pair p) const { return p.x * (p.y - gamma); }
#ifdef __AVX512IFMA__
    // The six output limbs fit in one vector. Split coefficients at 52
    // bits and bias each signed input into the unsigned IFMA range.
  private:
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

  public:
    // The wider fold can reach +/-130048. Two extra bias bits
    // still leave ample headroom in both IFMA accumulators.
    Pair dot(const i32 *v) const {
        for (int j = 0; j < T; ++j)
            if (v[j] < -131072 || v[j] >= 131072)
                return dot<i32>(v);
        return shortDot<131072>(v);
    }
    Pair dot(const i16 *v) const { return shortDot<32768>(v); }
    template <int bias, class U> Pair shortDot(const U *v) const {
        __m512i l = bias == 32768 ? correction : _mm512_slli_epi64(correction, 2), h = {};
#pragma GCC unroll 18
        for (int i = 0; i < T; i++) {
            auto x = _mm512_set1_epi64(int(v[i]) + bias);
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
        Factors a, d;
        for (auto &x : a)
            x = field();
        for (auto &x : d)
            x = field();
#ifdef RAW_WIRE_V1
        return Mixer(a, d, {});
#else
        return Mixer(a, d, field());
#endif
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
