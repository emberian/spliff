#pragma once
// In an execution tile the coefficient of wire (r,i) is h[r]*lo[i]
// in Fp3. Sum W[r,i]*h[r] over rings before applying any rotations.
// Convert the 3 x 61-bit scalars to bitplanes. Each BMMA output counts
// at most the total number of live rings, so no partial sum wraps.
namespace weighted_bits {
ENTRY factors(const F *gates, const F *high, F *dst, int stride, int count) {
    if (IDX < count)
        dst[IDX] = gates[IDX / stride] * high[IDX % stride];
}

// Transpose warp-sized strips. Eight warps stage a 256 x 64 tile and
// cooperate on coalesced stores. Zero the final incomplete strip.
FN void transpose(U x, W *dst, int pitch) {
    __shared__ W tile[64][8];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        W bits = __ballot_sync(~0u, (x >> i) & 1);
        if (lane == i % 32)
            tile[i][warp] = bits;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int r = threadIdx.x / 8 + 32 * k, j = threadIdx.x % 8;
        dst[r * pitch + blockIdx.x * 8 + j] = tile[r][j];
    }
}
ENTRY planes(const F *h, W *dst, int n, int pitch, int step) {
    F a = IDX < n ? h[IDX * step] : F{};
    int j = blockIdx.y;
    transpose(j == 0 ? a.a : j == 1 ? a.b : j == 2 ? a.c : 0, dst + j * 64 * pitch, pitch);
}
ENTRY bits(const U *w, W *dst, int n, int pitch, int stride, int step) {
    int j = blockIdx.y;
    transpose(IDX < n ? w[j * stride + IDX * step] : 0, dst + j * 64 * pitch, pitch);
}
ENTRY count(const W *x, const W *h, W *dots, int pitch) {
    binary_tiles::product<true, false, true>(x, h, dots, pitch, 256);
}
// One thread per (column,lane). The three sums are coefficients in
// Fp3, so the last correlation uses the full extension product.
ENTRY finish(const W *dots, const F *low, U *out, int accumulate) {
    __shared__ F a[64];
    int i = threadIdx.x, col = blockIdx.x;
    auto p = dots + (col * 64 + i) * 256;
    F v{};
    for (int bit = 60; bit >= 0; --bit)
        v = v + v + F{p[bit], p[64 + bit], p[128 + bit]};
    a[i] = v;
    __syncthreads();
    F x{};
    for (int j = 0; j < 64; ++j) {
        F t = a[(j + i) & 63] * low[j];
        x = j + i < 64 ? x + t : x - t;
    }
    out += col * 192 + i;
    if (accumulate)
        x = x + F{out[0], out[64], out[128]};
    out[0] = x.a;
    out[64] = x.b;
    out[128] = x.c;
}
} // namespace weighted_bits
