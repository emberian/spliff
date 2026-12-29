#pragma once
#include "binary_tiles.cuh"
// A warp reuses four 64-bit loads across four Bin1 rows.
ENTRY bin1(const U *w, const U *j, int *y) {
    int r = blockIdx.x * 4, b = blockIdx.y * 4, l = threadIdx.x;
    int acc[4][4] = {};
    for (int k = l; k < 1024; k += 32) {
        U x[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            x[i] = w[(b + i) * 1024 + k];
#pragma unroll
        for (int h = 0; h < 4; h++) {
            U p = j[(r + h) * 2048 + k], n = j[(r + h) * 2048 + k + 1024];
#pragma unroll
            for (int i = 0; i < 4; i++)
                acc[i][h] += __popcll(p & x[i]) - __popcll(n & x[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 16; i++) {
        int s = warpSum(acc[i / 4][i % 4]);
        if (!l)
            y[(b + i / 4) * 256 + r + i % 4] = s;
    }
}
ENTRY checkNorm(const int *y, W *bad) {
    U sq = 0;
    for (int j = 0; j < 256; j++) {
        S v = y[IDX * 256 + j];
        sq += v * v;
    }
    if (sq > 1296ull * H)
        atomicOr(bad, 1u);
}
ENTRY sliceBits(const uint4 *v, uint4 *dst, int strips) {
    int i = IDX;
    dst[((i / 2 % 256) * strips + i / 512) * 2 + i % 2] = v[i];
}
ENTRY symmetrize(W *g, int n) {
    int i = IDX / n, j = IDX % n;
    if (i > j)
        g[IDX] = g[j * n + i];
}
// Transpose 32 columns of packed bits in shared memory. Each warp
// expands four words to signed INT8 A fragments for 128 rows by 24
// outputs. The final 5/6 alpha columns are zero. Store column-major Z
// directly in the layout consumed by the bridge and ring opening.
ENTRY foldBits(const W *w, const W *alpha, int *z, int stride) {
    __shared__ W tile[32][33];
    int lane = threadIdx.x % 32, group = lane / 4, t = lane % 4, warp = threadIdx.x / 32;
    int acc[8][3][4] = {};
    for (int base = 0; base < K; base += 32) {
        __syncthreads();
#pragma unroll
        for (int i = warp; i < 32; i += 8)
            tile[i][lane] = w[(base + i) * stride + blockIdx.x * 32 + lane];
        __syncthreads();
        W b[3][2];
#pragma unroll
        for (int j = 0; j < 3; j++)
#pragma unroll
            for (int k = 0; k < 2; k++)
                b[j][k] = alpha[(base / 4 + t + 4 * k) * 24 + j * 8 + group];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            W x[2][4];
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    x[h][j] = tile[16 * h + 4 * t + j][warp * 4 + i];
#pragma unroll
            for (int half = 0; half < 2; half++) {
                W a[4] = {};
#pragma unroll
                for (int h = 0; h < 4; h++)
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        a[h] |= ((x[h / 2][j] >> (half * 16 + (h % 2) * 8 + group)) & 1u)
                                << (8 * j);
#pragma unroll
                for (int j = 0; j < 3; j++) {
                    int *c = acc[2 * i + half][j];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[j][0]),
                                   "r"(b[j][1]));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 3; j++)
#pragma unroll
            for (int h = 0; h < 4; h++) {
                int col = j * 8 + 2 * t + h % 2;
                int row = blockIdx.x * 1024 + 128 * warp + 16 * i + group + 8 * (h / 2);
                if (col < T)
                    z[col * stride * 32 + row] = acc[i][j][h];
            }
}
ENTRY mixLeaf(const int *v, const F *m, Pair *a, int rows, int pitch) {
    int i = IDX;
    Dot x{}, y{};
    if (i < rows) {
#pragma unroll
        for (int j = 0; j < T; j++) {
            int s = v[j * pitch + i];
            x.mac(m[j], s);
            y.mac(m[T + j], s);
        }
    }
    a[i] = {x.sum(), y.sum() - m[2 * T]};
}
// G contributes the quadratic term and the explicit (V6) linear
// diagonal. The independent side equation below binds both terms.
ENTRY gramTarget(const W *g, const Pair *w, F gamma, F *out) {
    int i = IDX;
    Dot d{};
    for (int j = 0; j < K; j++)
        d.mac(w[j].y, int(g[i * K + j]));
    out[i] = w[i].x * (d.sum() - gamma * U(g[i * K + i]));
}
FN F binaryDot(const W *bits, const F *lut, int pitch, int i, int n) {
    F sum{};
    for (int k = 0; k < n; k += 8) {
        W ix = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            ix |= ((bits[(k + j) * pitch + i / 32] >> (i % 32)) & 1u) << j;
        sum = sum + lut[k * 32 + ix];
    }
    return sum;
}
ENTRY hamming(const W *bits, const F *lut, Pair *a, int rows, int pitch, int padded) {
    int r = IDX % padded;
    F x = r < rows ? binaryDot(bits, lut, pitch, (IDX / padded) * rows + r, 256) : F{};
    a[IDX] = {x, x - F{1, 0, 0}};
}
