#pragma once
#include "common.hpp"

// Cubic extension F_p[X]/(X^3 - 5) over Mersenne prime p = 2^61 - 1.
// |F| = (2^61 - 1)^3 ≈ 2^183 => Schwartz-Zippel soundness < 2^-175.
constexpr u64 prime = (1ull << 61) - 1;

inline u64 canonical(u64 x) { return x >= prime ? x - prime : x; }

inline u64 reduce(u128 x) {
    u128 y = (x & prime) + (x >> 61);
    u64 z = u64(y & prime) + u64(y >> 61);
    return canonical((z & prime) + (z >> 61));
}

inline u64 fromSigned(i128 x) {
    return reduce(u128(x + (i128(prime) << 61) - prime));
}

struct F {
    u64 a = 0, b = 0, c = 0;
    bool valid() const { return a < prime && b < prime && c < prime; }
    static F from(i64 v) { return F{fromSigned(v), 0, 0}; }
    bool operator==(const F &) const = default;
    F operator+(F y) const {
        return {canonical(a + y.a), canonical(b + y.b), canonical(c + y.c)};
    }
    F operator-(F y) const {
        return {canonical(a + prime - y.a), canonical(b + prime - y.b),
                canonical(c + prime - y.c)};
    }
    F operator*(F y) const {
        u128 u = a, v = b, w = c;
        return {reduce(u * y.a + 5 * (v * y.c + w * y.b)),
                reduce(u * y.b + v * y.a + 5 * w * y.c),
                reduce(u * y.c + v * y.b + w * y.a)};
    }
    F times(int k) const {
        if (k == 0)
            return F{};
        if (k == 1)
            return *this;
        if (k == -1)
            return F{} - *this;
        if (k == 2)
            return *this + *this;
        if (k == -2) {
            F t = *this + *this;
            return F{} - t;
        }
        if (k == 4) {
            F t = *this + *this;
            return t + t;
        }
        if (k == -4) {
            F t = *this + *this;
            t = t + t;
            return F{} - t;
        }
        F acc = {};
        F base = k < 0 ? (F{} - *this) : *this;
        int e = std::abs(k);
        while (e > 0) {
            if (e & 1)
                acc = acc + base;
            base = base + base;
            e >>= 1;
        }
        return acc;
    }
};
static_assert(sizeof(F) == 24);
constexpr F ONE{1, 0, 0};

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

struct Round {
    F at0, at1, leading;
    F eval(F r) const { return at0 + r * (at1 - at0 + (r - ONE) * leading); }
    bool valid() const {
        return at0.valid() && at1.valid() && leading.valid();
    }
};
static_assert(sizeof(Round) == 72);

// Pre-split 61-bit limbs into lo32 and hi29 so GPU Metal 4 computes exact
// signed i16 * F_p^3 inner products in native 64-bit integer registers.
struct GpuLimbSplit {
    u32 lo, hi;
};
struct GpuMixerTable {
    // [2 (a,d)][3 (limb a,b,c)][18 (max T)]
    GpuLimbSplit limbs[2][3][18];
};

struct Mixer {
    int T = 18;
    array<F, 18> a{}, d{};
    explicit Mixer(int t = 18) : T(t) {}
    template <class U> Pair dot(const U *v) const {
        Dot x, y;
        for (int i = 0; i < T; i++) {
            x.add(a[i], v[i]);
            y.add(d[i], v[i]);
        }
        return {x.sum(), y.sum()};
    }
    GpuMixerTable toGpuTable() const {
        GpuMixerTable tbl{};
        for (int i = 0; i < T; i++) {
            u64 la[3] = {a[i].a, a[i].b, a[i].c};
            u64 ld[3] = {d[i].a, d[i].b, d[i].c};
            for (int c = 0; c < 3; c++) {
                tbl.limbs[0][c][i] = {u32(la[c] & 0xffffffffull),
                                      u32(la[c] >> 32)};
                tbl.limbs[1][c][i] = {u32(ld[c] & 0xffffffffull),
                                      u32(ld[c] >> 32)};
            }
        }
        return tbl;
    }
};

struct Sample {
    Hash h;
    u64 buf[128]{};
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
    Mixer mixer(int T) {
        Mixer m(T);
        for (int i = 0; i < T; i++)
            m.a[i] = field();
        for (int i = 0; i < T; i++)
            m.d[i] = field();
        return m;
    }
};

static inline vector<F> eq(const F *r, int bits) {
    vector<F> w(size_t(1) << bits);
    w[0] = ONE;
    for (int k = 0; k < bits; k++) {
        size_t half = size_t(1) << k;
        for (size_t i = 0; i < half; i++) {
            F t = w[i] * r[k];
            w[i + half] = t;
            w[i] = w[i] - t;
        }
    }
    return w;
}
