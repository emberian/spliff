#pragma once
#include "common.hpp"
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
// F_p[X]/(X^3-5), p=2^61-1. 5^((p-1)/3) != 1.
// Multiplication uses at most 11*(p-1)^2 per 128-bit accumulator.
constexpr u64 prime = (1ull << 61) - 1;
HD inline u64 canonical(u64 x) {
    return x >= prime ? x - prime : x;
}
HD inline u64 reduce(u128 x) {
    u128 y = (x & prime) + (x >> 61);
    u64 z = u64(y & prime) + u64(y >> 61);
    return canonical((z & prime) + (z >> 61));
}
HD inline u64 fromSigned(i128 x) {
    // Unsigned subtraction also handles the most negative signed i128.
    if (x >= 0)
        return reduce(u128(x));
    return canonical(prime - reduce(u128(0) - u128(x)));
}
struct F {
    u64 a, b, c;
    bool valid() const { return a < prime && b < prime && c < prime; }
    static F from(i64 v) { return F{fromSigned(v), 0, 0}; }
    bool operator==(F z) const { return a == z.a && b == z.b && c == z.c; }
    bool operator!=(F z) const { return !(*this == z); }
    HD F operator+(F y) const { return {canonical(a + y.a), canonical(b + y.b), canonical(c + y.c)}; }
    HD F operator-(F y) const {
        return {canonical(a + prime - y.a), canonical(b + prime - y.b), canonical(c + prime - y.c)};
    }
    HD F operator*(F y) const {
        u128 u = a, v = b, w = c;
        return {reduce(u * y.a + 5 * (v * y.c + w * y.b)), reduce(u * y.b + v * y.a + 5 * w * y.c),
                reduce(u * y.c + v * y.b + w * y.a)};
    }
    HD F times(int i) const {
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
    HD void add(F f, i64 x) {
        a += i128(f.a) * x;
        b += i128(f.b) * x;
        c += i128(f.c) * x;
    }
    HD F sum() const { return {fromSigned(a), fromSigned(b), fromSigned(c)}; }
};
struct Pair {
    F x, y;
    HD Pair operator+(Pair p) const { return {x + p.x, y + p.y}; }
    HD Pair operator-(Pair p) const { return {x - p.x, y - p.y}; }
    HD Pair operator*(F s) const { return {x * s, y * s}; }
    HD F prod() const { return x * y; }
    bool operator==(Pair z) const { return x == z.x && y == z.y; }
};
static_assert(sizeof(Pair) == 48);
struct Mixer {
    Factors a, d;
    F gamma;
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
        m.gamma = field();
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
