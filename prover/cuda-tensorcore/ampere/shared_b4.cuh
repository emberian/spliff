#pragma once
// Separate dual-CRT diagnostic. One CTA owns two columns and retains
// their 256 packed rings in shared memory across both primes.
constexpr int Rank = K == 256 ? 7 : 8;
struct Shoup {
    W w, s;
};
extern "C" {
__constant__ Shoup tw[512];
}
FN W red(W v, W p) { return min(v, v - p); }
FN W shoup(W v, Shoup a, W p) { return red(v * a.w - __umulhi(v, a.s) * p, p); }
ENTRY b4Image(const W *w, const W *compressed, W *out) {
    constexpr int cols = 2;
    __shared__ W bits[cols][2048];
    int f = threadIdx.x, lane = f % 32, group = f / 32;
    int col = blockIdx.x * cols;
#pragma unroll
    for (int j = 0; j < cols; ++j)
#pragma unroll
        for (int r = 0; r < 2048; r += 256)
            bits[j][r + f] = w[(col + j) * 2048 + r + f];
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < 2; ++q) {
        W p = q ? 2147478017u : 2147483137u;
        // The first three splits evaluate the eight binary coefficients
        // spaced 32 apart at root^(32 * (1 + 2 * bitreverse3(group))).
        // Multiplication by a bit is a select. All lanes share these powers.
        W power[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            W e = j * (1 + 2 * (__brev(group) >> 29));
            W z = tw[256 * q + (__brev(e & 7) >> 29)].w;
            power[j] = (e & 8) ? p - z : z;
        }
        Shoup factors[5];
#pragma unroll
        for (int j = 0; j < 5; ++j)
            factors[j] = tw[256 * q + ((256 + f) >> (5 - j))];
        W acc[cols][Rank] = {};
#pragma unroll 1
        for (int r = 0; r < 256; ++r) {
            W x[cols] = {};
#pragma unroll
            for (int j = 0; j < cols; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    W v = (bits[j][8 * r + i] >> lane) & 1;
                    x[j] = red(x[j] + (v ? power[i] : 0), p);
                }
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    int d = 16 >> i;
                    W y = __shfl_xor_sync(~0u, x[j], d);
                    W a = (lane & d) ? y : x[j];
                    W b = shoup((lane & d) ? x[j] : y, factors[i], p);
                    x[j] = red(a + ((lane & d) ? p - b : b), p);
                }
            }
#pragma unroll
            for (int h = 0; h < Rank; ++h) {
                W s = compressed[((q * 256 + r) * Rank + h) * 256 + f];
                Shoup k{__umulhi(s, p) + W(s != 0), s};
#pragma unroll
                for (int j = 0; j < cols; ++j)
                    acc[j][h] = red(acc[j][h] + shoup(x[j], k, p), p);
            }
        }
#pragma unroll
        for (int j = 0; j < cols; ++j)
#pragma unroll
            for (int h = 0; h < Rank; ++h)
                out[((col + j) * 2 * Rank + q * Rank + h) * 256 + f] = acc[j][h];
    }
}
