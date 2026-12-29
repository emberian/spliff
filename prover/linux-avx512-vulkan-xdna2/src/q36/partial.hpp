#pragma once
#include "common.hpp"

namespace pcs {
constexpr int D = 64, rank = 20, width = D * rank;
constexpr u64 Q36 = (1ull << 36) - 303, omega = 56092626265ull;
constexpr int slots = 8, degree = D / slots;
using Image = array<u64, width>;
using Ring = array<i8, D>;
// Each product is below 2^72. At most 8 * 1024 such products enter
// the accumulator before reduction, so three folds and a subtraction suffice.
constexpr u64 modq(u128 x) {
    constexpr u64 mask = (1ull << 36) - 1;
    x = (x & mask) + 303 * (x >> 36);
    x = (x & mask) + 303 * (x >> 36);
    u64 v = u64(x & mask) + 303 * u64(x >> 36);
    return v >= Q36 ? v - Q36 : v;
}
constexpr auto roots = [] {
    array<u64, 16> p{1};
    for (int i = 1; i < 16; i++)
        p[i] = modq(u128(p[i - 1]) * omega);
    return p;
}();
static_assert(roots[8] == Q36 - 1 && (Q36 - 1) % 32 == 16);
constexpr u64 qadd(u64 x, u64 y) { return x + y < Q36 ? x + y : x + y - Q36; }
constexpr u64 qsub(u64 x, u64 y) { return x >= y ? x - y : x + Q36 - y; }
constexpr u64 qmul(u64 x, u64 y) { return modq(u128(x) * y); }
constexpr u64 qfrom(i64 x) {
    i64 r = x % i64(Q36);
    return r < 0 ? r + Q36 : r;
}
// The eight factors are X^8 - omega^(2s+1). Each slot holds the
// coefficients of a degree-seven polynomial, in increasing order.
inline void transform(u64 *p, bool inverse = false) {
    for (int level = 0; level < 3; level++) {
        int half = 32 >> (inverse ? 2 - level : level);
        for (int off = 0; off < D; off += 2 * half) {
            int exponent =
                (1 + 2 * (rev8(off / (2 * half)) >> (8 - std::countr_zero(32u / half)))) * (half / 8);
            u64 w = roots[inverse ? 16 - exponent : exponent];
            for (int j = off; j < off + half; j++) {
                u64 a = p[j], b = p[j + half];
                if (!inverse)
                    b = qmul(w, b);
                p[j] = qadd(a, b);
                p[j + half] = qsub(a, b);
                if (inverse)
                    p[j + half] = qmul(w, p[j + half]);
            }
        }
    }
    if (inverse)
        for (int j = 0; j < D; j++)
            p[j] = qmul(p[j], Q36 - (Q36 - 1) / 8);
}
inline u64 twist(int s) { return roots[1 + 2 * (rev8(s) >> 5)]; }
struct Slot {
    u64 c[degree]{};
    bool operator==(const Slot &) const = default;
    Slot operator-(const Slot &v) const {
        Slot r;
        for (int i = 0; i < degree; i++)
            r.c[i] = qsub(c[i], v.c[i]);
        return r;
    }
    Slot mul(const Slot &v, int s) const {
        u128 t[15]{};
        for (int i = 0; i < degree; i++)
            for (int j = 0; j < degree; j++)
                t[i + j] += u128(c[i]) * v.c[j];
        Slot r;
        for (int i = 0; i < degree; i++)
            r.c[i] = modq(t[i] + (i == 7 ? 0 : u128(twist(s)) * modq(t[i + 8])));
        return r;
    }
};
inline bool unit(const Ring &c) {
    u64 a[D];
    for (int i = 0; i < D; i++)
        a[i] = qfrom(c[i]);
    transform(a);
    for (int i = 0; i < D; i += degree)
        if (std::all_of(a + i, a + i + degree, [](u64 x) { return !x; }))
            return false;
    return true;
}
} // namespace pcs
