#pragma once
#include <stdint.h>
#include <stddef.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t i64;
typedef __uint128_t u128;
typedef __int128_t i128;

#define P60 UINT64_C(1152921504606846577)
#define ZETA16 UINT64_C(155081206635847819)
#define LOW60 ((UINT64_C(1) << 60) - 1)
enum { D = 64, RANK = 20, H = 65536, L = H / D, PANEL = 256 };

static inline u64 addp(u64 x, u64 y) {
    u64 s = x + y;
    return s >= P60 ? s - P60 : s;
}
static inline u64 subp(u64 x, u64 y) {
    return x < y ? x + P60 - y : x - y;
}
static inline u64 residue(i64 x) {
    return x < 0 ? P60 + (u64)x : (u64)x;
}
// First fold can still occupy 77 bits. The second fits 61, the third
// leaves at most P+797, including the full-width accumulator endpoint.
static inline u64 reduce60(u128 x) {
    x = (x & LOW60) + 399 * (x >> 60);
    u64 t = (u64)(x & LOW60) + 399 * (u64)(x >> 60);
    t = (t & LOW60) + 399 * (t >> 60);
    return t >= P60 ? t - P60 : t;
}
static inline u64 signed60(i128 x) {
    u64 r = reduce60(x < 0 ? -(u128)x : (u128)x);
    return x < 0 && r ? P60 - r : r;
}
static inline u64 mulp(u64 x, u64 y) {
    return reduce60((u128)x * y);
}
static inline u64 powp(u64 x, u64 e) {
    u64 a = 1;
    for (; e; e >>= 1, x = mulp(x, x))
        if (e & 1)
            a = mulp(a, x);
    return a;
}
typedef struct {
    u64 a[64];
} Ring;
typedef struct {
    u64 a[8];
} Slot;
static inline Slot plus8(Slot a, Slot b) {
    for (int j = 0; j < 8; j++)
        a.a[j] = addp(a.a[j], b.a[j]);
    return a;
}
static inline Slot minus8(Slot a, Slot b) {
    for (int j = 0; j < 8; j++)
        a.a[j] = subp(a.a[j], b.a[j]);
    return a;
}
static inline Slot product8(Slot a, Slot b) {
    u128 t[15] = {0};
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            t[i + j] += (u128)a.a[i] * b.a[j];
    for (int i = 0; i < 7; i++)
        t[i] += (u128)ZETA16 * reduce60(t[i + 8]);
    for (int i = 0; i < 8; i++)
        a.a[i] = reduce60(t[i]);
    return a;
}
// Split X^64+1 by recursively taking both square roots of each
// binomial's constant. Slot order is odd exponents 1,9,5,13,3,11,7,15.
static inline void transform(Ring *x, int inverse) {
    static const int powers[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    for (int level = 0; level < 3; ++level) {
        int n = inverse ? 4 >> level : 1 << level, half = 32 / n;
        for (int i = 0; i < n; i++) {
            int e = powers[n + i];
            u64 w = powp(ZETA16, inverse ? 16 - e : e);
            for (int j = 2 * i * half; j < (2 * i + 1) * half; j++) {
                u64 a = x->a[j], b = x->a[j + half];
                if (!inverse)
                    b = mulp(b, w);
                x->a[j] = addp(a, b);
                x->a[j + half] = inverse ? mulp(subp(a, b), w) : subp(a, b);
            }
        }
    }
    if (inverse)
        for (int i = 0; i < 64; i++)
            x->a[i] = mulp(x->a[i], P60 - (P60 - 1) / 8);
}
