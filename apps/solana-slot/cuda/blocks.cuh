#pragma once
#include "shared_b4.cuh"

// Add A_blind r + e in the same NTT order as b4Image. The input mask
// holds 14 secret rings followed by seven error rings for each block.
ENTRY mask_ntt(const signed char *mask, const uint2 *roots, W *dst, int h) {
    int x = mask[IDX];
    W p = prime(h);
    dst[IDX] = forward31(x < 0 ? p + x : x, roots + 256 * h, p);
}
ENTRY mask_image(const W *src, const Shoup *key, W *dst, int h) {
    int f = threadIdx.x, j = blockIdx.x / 7, k = blockIdx.x % 7;
    int at = (j * 14 + h * 7 + k) * 256 + f;
    W p = prime(h), x = red(dst[at] + src[(j * 21 + 14 + k) * 256 + f], p);
#pragma unroll
    for (int r = 0; r < 14; r++)
        x = red(x + shoup(src[(j * 21 + r) * 256 + f], key[((h * 14 + r) * 7 + k) * 256 + f], p), p);
    dst[at] = x;
}

// The 20 output rings reuse one transform of each input. Four columns
// share a public key load. Keep partial sums within a single 2048-ring
// block, even when the last block is short.
ENTRY block36(const U *__restrict__ w, const W *__restrict__ key, const W *__restrict__ lut, W *out, int n,
              int start) {
    constexpr int cols = 4;
    int f = threadIdx.x % 64, col = blockIdx.x % 32 * 8 + threadIdx.x / 64 * cols;
    int block = blockIdx.x / 32, first = (block + start) * 2048;
    int h = blockIdx.y % 2, part = blockIdx.y / 2, parts = gridDim.y / 2;
    W p = prime(h), sum[cols][20] = {};
    int end = min(n - first, 2048 * (part + 1) / parts);
#pragma unroll 1
    for (int r = 2048 * part / parts; r < end; r++) {
        U words[cols], any = 0;
#pragma unroll
        for (int c = 0; c < cols; c++)
            any |= (words[c] = w[(col + c) * n + first + r]);
        if (!any)
            continue;
        W x[cols];
#pragma unroll
        for (int c = 0; c < cols; c++) {
            W v = 0;
#pragma unroll
            for (int i = 0; i < 8; i++)
                v = red(v + lut[((h * 8 + i) * 256 + int((words[c] >> (8 * i)) & 255)) * 64 + f], p);
            x[c] = v;
        }
#pragma unroll
        for (int k = 0; k < 20; k++) {
            W s = key[((h * 2048 + r) * 20 + k) * 64 + f];
            W a = __umulhi(s, p) + W(s != 0);
#pragma unroll
            for (int c = 0; c < cols; c++) {
                W v = x[c] * a - __umulhi(x[c], s) * p;
                W y = sum[c][k] + v;
                sum[c][k] = y + (y < v ? W(0) - 2 * p : 0);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 20; k++)
#pragma unroll
        for (int c = 0; c < cols; c++)
            out[(((((block * 20 + k) * 2 + h) * 256 + col + c) * parts + part) * 64) + f] =
                red(red(sum[c][k], p), p);
}

ENTRY inverse36(const W *src, const uint2 *inv, W *dst, int parts) {
    int h = IDX / 16384 % 2, f = threadIdx.x % 64;
    W p = prime(h), v = 0;
    inv += h * 64;
    for (int i = 0; i < parts; i++)
        v = red(v + src[(IDX / 64 * parts + i) * 64 + f], p);
    __shared__ W tmp[256];
#pragma unroll
    for (int d = 1; d < 64; d *= 2) {
        W u;
        if (d < 32)
            u = __shfl_xor_sync(~0u, v, d);
        else {
            tmp[threadIdx.x] = v;
            __syncthreads();
            u = tmp[threadIdx.x ^ 32];
        }
        v = (f & d) ? multiply31(u + p - v, inv[(64 + f) / (2 * d)], p) : red(v + u, p);
    }
    dst[IDX] = multiply31(v, inv[0], p);
}

// Reconstruct the signed integer convolution before reducing to R36.
ENTRY digits36(const W *src, int *dst, W scale) {
    constexpr U p = 2147483137ull, q = 2147478017ull;
    int j = IDX / 16384 * 32768 + IDX % 16384;
    U u = src[j], v = src[j + 16384], a = u + p * (((v + 2 * q - u) * scale) % q);
    S x = (S(a) - (a > p * q / 2 ? S(p * q) : 0)) % S(Q);
    if (x > S(Q / 2))
        x -= Q;
    if (x < -S(Q / 2))
        x += Q;
    int lo = int((x + 131072) & 262143) - 131072;
    dst[j] = lo;
    dst[j + 16384] = (x - lo) / 262144;
}
