#pragma once
// B4 consumes 256-coefficient rings. Interleave four consecutive degree-64
// rings into the four cosets of X^4, without changing the trace layout.
ENTRY interleaveB4(const U *src, U *dst) {
    int j = IDX & 3;
    U out = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        U a = (src[(IDX & ~3) + k] >> (16 * j)) & 0xffff;
        a = (a | a << 24) & 0x000000ff000000ffull;
        a = (a | a << 12) & 0x000f000f000f000full;
        a = (a | a << 6) & 0x0303030303030303ull;
        a = (a | a << 3) & 0x1111111111111111ull;
        out |= a << k;
    }
    dst[IDX] = out;
}
ENTRY inverseB4(const W *src, const Shoup *inv, int *dst) {
    __shared__ W buf[256];
    int t = threadIdx.x, base = blockIdx.x * 256;
    int i = blockIdx.x / Rank % 2;
    W p = i ? 2147478017u : 2147483137u;
    inv += i * 256;
    buf[t] = src[base + t];
    buf[t + 128] = src[base + t + 128];
    for (int d = 1; d < 256; d *= 2) {
        __syncthreads();
        int j = 2 * (t & -d) + t % d;
        W a = buf[j], b = buf[j + d];
        buf[j] = red(a + b, p);
        buf[j + d] = shoup(a + p - b, inv[(128 + t) / d], p);
    }
    __syncthreads();
    for (int j = t; j < 256; j += 128) {
        W a = shoup(buf[4 * (j % 64) + j / 64], inv[0], p);
        dst[base + j] = int(a) - (a > p / 2 ? int(p) : 0);
    }
}

#include "slot.cuh"
#include "q36_imma.cuh"
#include "compact36.cuh"
ENTRY qForward(const int *src, U *dst) {
    int j = IDX + (IDX & -32);
    int x = src[j], y = src[j + 32];
    U a = x < 0 ? Q + x : x, b = y < 0 ? Q + y : y;
    partialQ<false>(a, b);
    dst[j] = a;
    dst[j + 32] = b;
}
ENTRY qMac(const U *src, const U *key, U *partial, int rings, int count) {
    // Reuse the same public key across four consecutive columns.
    // Each group of ten blocks covers the 1280 image coordinates.
    int col = IDX / 1280 * 4, i = IDX % 1280;
    QDot d[4]{};
    for (int r = blockIdx.y; r < rings; r += gridDim.y) {
        auto f = key + (i / 8 * rings + r) * 16 + 8 + i % 8;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            U k = f[-j];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if ((col + c) * 1280 < count)
                    d[c].mac(src[((col + c) * rings + r) * 64 + (i & 56) + j], k);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        if ((col + c) * 1280 < count)
            partial[blockIdx.y * count + (col + c) * 1280 + i] = d[c].sum();
}
ENTRY qInverse(const U *src, U *out, int count, int chunks) {
    int j = IDX + (IDX & -32);
    U a = 0, b = 0;
    for (int k = 0; k < chunks; k++) {
        a += src[j + k * count];
        b += src[j + 32 + k * count];
    }
    a = reduceQ(a);
    b = reduceQ(b);
    partialQ<true>(a, b);
    out[j] = productQ(a, Q - (Q - 1) / 8);
    out[j + 32] = productQ(b, Q - (Q - 1) / 8);
}

// The lift is over the integers. Keep two signed 32-bit halves of z
// and three 12-bit limbs of each key entry. The largest partial sum is
// bounded by 65536 * 2^31 * 4095 < 2^59. The host checks the reconstructed
// 128-bit identity and both boundary carries exactly as in the CPU path.
ENTRY liftParts(const U *key, const S *z, S *out, int rows, int cols) {
    int k = IDX;
    S total[6] = {};
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        auto p = key + r * cols + (k & ~63);
#pragma unroll 4
        for (int j = 0; j < 64; j++) {
            S a = z[64 * r + j];
            int lo = int(a), hi = int((a - lo) >> 32);
            U u = p[(k - j) & 63];
#pragma unroll
            for (int h = 0; h < 3; h++, u >>= 12) {
                int v = int(u & 4095);
                if (j > (k & 63))
                    v = -v;
                total[2 * h] += S(v) * lo;
                total[2 * h + 1] += S(v) * hi;
            }
        }
    }
    for (int j = 0; j < 6; j++)
        out[(blockIdx.y * 6 + j) * cols + k] = total[j];
}
ENTRY liftMerge(const S *parts, S *out, int cols, int chunks) {
    S v = 0;
    for (int j = 0; j < chunks; ++j)
        v += parts[j * 6 * cols + IDX];
    out[IDX] = v;
}
// Transposed negacyclic action on the three independent limb weights.
// Each lane processes at most 3*4096/32 twelve-bit products per limb.
ENTRY liftTranspose(const U *key, const F *weights, F *out, int cols) {
    int i = IDX / 32, lane = threadIdx.x % 32;
    auto p = key + i / 64 * cols;
    Dot d{};
    for (int j = lane; j < cols; j += 32) {
        U a = p[(j & ~63) + ((j - i) & 63)];
#pragma unroll
        for (int h = 0; h < 3; h++, a >>= 12) {
            int b = int(a & 4095);
            d.mac(weights[h * cols + j], (i & 63) > (j & 63) ? -b : b);
        }
    }
    auto v = warpSum(d.sum());
    if (!lane)
        out[i] = v;
}
