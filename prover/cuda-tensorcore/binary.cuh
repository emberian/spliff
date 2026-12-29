#pragma once
#include "gram.cuh"
// Each J1 element is X-Y for independent binary masks. With Hamming
// distance D, 2 J1 W = |X|-|Y| + D(Y,W)-D(X,W) independently per tile.
__global__ void diffWeights(const uint2 *a, i32 *base) {
    int x = 0;
    for (int i = threadIdx.x; i < L / 32; i += 256) {
        uint2 p = a[blockIdx.x * L / 32 + i];
        x += __popc(p.x) - __popc(p.y);
    }
    x = warpSum(x);
    if (threadIdx.x % 32 == 0)
        atomicAdd(base + blockIdx.x, x);
}
__device__ __forceinline__ void bdot(int *c, u32 a, u32 b) {
    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a), "r"(b));
}
__global__ void binaryJ(const uint2 *__restrict__ a, const i32 *base, const u32 *__restrict__ w, i32 *u,
                        int words) {
    int lane = threadIdx.x % 32, group = lane / 4, k = lane % 4;
    int r = blockIdx.x * 32, c = blockIdx.y * 128 + (threadIdx.x / 32) * 32, b = blockIdx.z;
    int pos[4][4][2] = {}, neg[4][4][2] = {};
#pragma unroll 2
    for (int i = k; i < L / 32; i += 4) {
        u32 x[4];
        uint2 y[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = w[(c + 8 * j + group) * words + b * (L / 32) + i];
            y[j] = a[(r + 8 * j + group) * (L / 32) + i];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
                bdot(pos[j][l], x[j], y[l].x);
                bdot(neg[j][l], x[j], y[l].y);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int l = 0; l < 4; l++) {
#pragma unroll
            for (int t = 0; t < 2; t++) {
                int row = r + l * 8 + k * 2 + t;
                u[(b * K + c + 8 * j + group) * K + row] = (base[row] + neg[j][l][t] - pos[j][l][t]) / 2;
            }
        }
    }
}
