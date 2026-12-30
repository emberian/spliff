// Standalone cubin. Keep the protocol and its 128-bit host arithmetic out
// of the MSVC translation unit. The host loads exactly one arity at a time.
#include <cuda_runtime.h>
using U = unsigned long long;
using S = long long;
using W = unsigned;
constexpr U P = (1ull << 61) - 1;
constexpr int K = ARITY, T = K == 256 ? 18 : 19, H = 65536;
#define FN __device__ __forceinline__
#define ENTRY extern "C" __global__ void
#define IDX int(blockIdx.x * blockDim.x + threadIdx.x)
struct F {
    U a, b, c;
};
struct Pair {
    F x, y;
};
struct Round {
    F a, b, c;
};
static_assert(sizeof(Round) == 72 && sizeof(Pair) == 48);

FN U canon(U a) { return min(a, a - P); }
FN U norm(U a) { return canon((a & P) + (a >> 61)); }
FN U residue(S a) { return norm((U(a) & P) + U((a >> 61) + S(P))); }
FN U mul(U a, U b) {
    U lo = a * b;
    return canon((lo & P) + ((lo >> 61) | (__umul64hi(a, b) << 3)));
}
FN F operator+(F a, F b) { return {canon(a.a + b.a), canon(a.b + b.b), canon(a.c + b.c)}; }
FN F operator-(F a, F b) {
    return {canon(a.a + P - b.a), canon(a.b + P - b.b), canon(a.c + P - b.c)};
}
FN F operator*(F a, U v) { return {mul(a.a, v), mul(a.b, v), mul(a.c, v)}; }
FN F operator*(F a, F b) {
    return {norm(mul(a.a, b.a) + 5 * canon(mul(a.b, b.c) + mul(a.c, b.b))),
            norm(mul(a.a, b.b) + mul(a.b, b.a) + 5 * mul(a.c, b.c)),
            norm(mul(a.a, b.c) + mul(a.b, b.b) + mul(a.c, b.a))};
}
FN F rotate(F a) { return {norm(5 * a.c), a.a, a.b}; }
FN U radix(U a, int b) { return ((a << b) & P) | (a >> (61 - b)); }
FN void weights(F *out, F f, int count) {
    int b = count >= 5 ? 8 : 16;
    for (int i = 0; i < count; ++i) {
        out[i] = f;
        f = {radix(f.a, b), radix(f.b, b), radix(f.c, b)};
    }
}
// Separate 32-bit limbs keep all signed dots below 2^63, including
// the longest row (2048 * 130048) and the K-entry Gram contraction.
struct Limb {
    S lo, hi;
    FN void mac(U a, int b) {
        lo += S(W(a)) * b;
        hi += S(a >> 32) * b;
    }
    FN U sum() const { return canon(residue(lo) + radix(residue(hi), 32)); }
};
struct Dot {
    Limb a, b, c;
    FN void mac(F f, int x) {
        a.mac(f.a, x);
        b.mac(f.b, x);
        c.mac(f.c, x);
    }
    FN F sum() const { return {a.sum(), b.sum(), c.sum()}; }
};
FN int warpSum(int x) {
#pragma unroll
    for (int i = 16; i; i /= 2)
        x += __shfl_down_sync(~0u, x, i);
    return x;
}
FN U warpSum(U x) {
    // Three independent 26-bit summands, reduced once per warp.
    W a = __reduce_add_sync(~0u, W(x) & 0x3ffffffu);
    W b = __reduce_add_sync(~0u, W(x >> 26) & 0x3ffffffu);
    W c = __reduce_add_sync(~0u, W(x >> 52));
    return norm(U(a) + (U(b) << 26) + (U(c & 511) << 52) + (c >> 9));
}
FN F warpSum(F x) { return {warpSum(x.a), warpSum(x.b), warpSum(x.c)}; }
FN Round operator+(Round x, Round y) { return {x.a + y.a, x.b + y.b, x.c + y.c}; }
FN Round warpSum(Round x) { return {warpSum(x.a), warpSum(x.b), warpSum(x.c)}; }
#include "projection.cuh"
#include "leaf.cuh"
#include "cascade.cuh"
#include "shared_b4.cuh"
#include "q36.cuh"
#include "b4_imma.cuh"
#include "image_weights.cuh"
#include "trace.cuh"
