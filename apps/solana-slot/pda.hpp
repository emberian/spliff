#pragma once
#include "tables.hpp"
extern "C" int pda_witness(const u8 *, int, u8 (*)[32]);
// A field element is 17 base-2^15 digits. Multiplication by R^17 = 19
// folds all large product terms and wraps the last carry to digit zero.
struct Radix15 {
    u64 v[17]{};
    explicit Radix15(const u8 *d) {
        for (unsigned i = 0; i < 255; i++)
            v[i / 15] |= u64((d[i / 8] >> (i % 8)) & 1) << (i % 15);
    }
};
static void edProduct(Tables &t, Radix15 x, Radix15 y, Radix15 z) {
    u64 carry = 0;
    for (int pass = 0; pass < 4; pass++) {
        u64 start = carry;
        for (int i = 0; i < 17; i++) {
            u64 acc = carry;
            for (int j = 0; j < 17; j++) {
                const bool high = j > i;
                u64 a = x.v[j], b = y.v[i - j + 17 * high];
                u64 next = acc + a * b * (high ? 19 : 1);
                if (pass == 3)
                    t.add(EdLimb, {a, b, high, acc, next});
                acc = next;
            }
            if (pass == 3)
                require((acc & 32767) == z.v[i], "PDA field product");
            carry = (acc >> 15) * (i == 16 ? 19 : 1);
        }
        if (pass == 3)
            require(carry == start, "PDA carry cycle");
    }
}
static void edCheck(Tables &t, const Digest &digest, int off) {
    u8 w[8][32];
    int canonical = pda_witness(digest.data(), off, w);
    require(canonical >= 0, "PDA encoding");
    if (!canonical)
        return;
    auto p = [&](int a, int b, int c) { edProduct(t, Radix15(w[a]), Radix15(w[b]), Radix15(w[c])); };
    p(0, 0, 1); // y^2
    p(2, 1, 3); // d y^2
    p(5, 5, 6); // x^2
    p(4, 6, 7); // (1+d y^2) x^2 = (1+off) (y^2-1)
}
