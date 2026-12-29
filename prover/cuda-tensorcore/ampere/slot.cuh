#pragma once
constexpr U Q = (1ull << 36) - 303, maskQ = (1ull << 36) - 1;
constexpr W maskHalf = (1u << 18) - 1;
extern "C" {
__constant__ U qRoots[16];
}
FN U reduceQ(U x) {
    x = (x & maskQ) + 303 * (x >> 36);
    x = (x & maskQ) + 303 * (x >> 36);
    return min(x, x - Q);
}
// Each of the three 18-bit products is accumulated separately. At most
// 8*1024 terms, so the combined unreduced sum fits in a uint64.
struct QDot {
    U lo, mid, hi;
    FN void mac(U a, U b) {
        W x = W(a) & maskHalf, y = a >> 18, z = W(b) & maskHalf, w = b >> 18;
        lo += U(x) * z;
        mid += U(x) * w + U(y) * z;
        hi += U(y) * w;
    }
    FN U sum() const { return reduceQ(lo + ((mid & maskHalf) << 18) + 303 * (hi + (mid >> 18))); }
};
FN U productQ(U a, U b) {
    QDot t{};
    t.mac(a, b);
    return t.sum();
}
// Each warp owns a degree-64 polynomial. Its lanes first pair coefficients
// spaced by 32, then perform the two remaining levels with warp shuffles.
template <bool Inverse> FN void partialQ(U &a, U &b) {
    int k = threadIdx.x % 32;
#pragma unroll
    for (int level = 0; level < 3; ++level) {
        int d = 32 >> (Inverse ? 2 - level : level);
        if (d < 32) {
            U other = __shfl_xor_sync(~0u, k & d ? a : b, d);
            if (k & d)
                a = other;
            else
                b = other;
        }
        int e = d == 32 ? 4 : d == 16 ? 2 + (k >> 4) * 4 : 1 + (k >> 3) * 2;
        if (!Inverse)
            b = productQ(b, qRoots[e]);
        U s = min(a + b, a + b - Q), t = min(a - b, a + Q - b);
        a = s;
        b = Inverse ? productQ(t, qRoots[16 - e]) : t;
        if (d < 32) {
            U other = __shfl_xor_sync(~0u, k & d ? a : b, d);
            if (k & d)
                a = other;
            else
                b = other;
        }
    }
}
