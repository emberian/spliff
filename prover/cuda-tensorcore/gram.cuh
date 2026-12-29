#pragma once
#include "cuda_common.cuh"
#include "striped.cuh"
__device__ __forceinline__ unsigned warpSum(unsigned x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x += __shfl_down_sync(~0u, x, i);
    return x;
}
// Thread block operates on one upper triangle tile. Each lane keeps
// all 64 independent 128-bit dot products in registers.
__global__ void popGram(const uint4 *__restrict__ v, u32 *g, int pitch) {
    int a = blockIdx.x * 8, b = blockIdx.y * 8;
    if (a > b)
        return;
    u32 acc[8][8] = {};
    for (int i = blockIdx.z * 128 + threadIdx.x; i < pitch; i += 128 * gridDim.z) {
        uint4 x[8], y[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            x[j] = v[(a + j) * pitch + i];
            y[j] = v[(b + j) * pitch + i];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                u64 lo = (u64(x[j].y & y[k].y) << 32) | (x[j].x & y[k].x);
                u64 hi = (u64(x[j].w & y[k].w) << 32) | (x[j].z & y[k].z);
                acc[j][k] += __popcll(lo) + __popcll(hi);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            u32 x = warpSum(acc[j][k]);
            if (threadIdx.x % 32 == 0)
                atomicAdd(g + (a + j) * 256 + b + k, x);
        }
    }
}
__device__ __forceinline__ void imad(int *c, u32 a, u32 b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a), "r"(b));
}
// Each group of 4 lanes covers 128 input bits. Across 8 IMMA
// instructions the reduction order is permuted identically on both sides.
template <bool Binary, int R> __global__ void mmaGram(const u32 *__restrict__ v, u32 *g, int words) {
    int a = blockIdx.x * 8 * R, b = blockIdx.y * 8 * R;
    if (a > b)
        return;
    int lane = threadIdx.x % 32, group = lane / 4, k = lane % 4;
    int acc[R][R][2] = {};
    // Every lane must participate in MMA, including the final four-word group.
    for (int base = blockIdx.z * 16 + (threadIdx.x / 32) * 4; base < words; base += 16 * gridDim.z) {
        int w = base + k;
        u32 x[R], y[R];
#pragma unroll
        for (int j = 0; j < R; j++) {
            x[j] = w < words ? v[(a + 8 * j + group) * words + w] : 0;
            y[j] = w < words ? v[(b + 8 * j + group) * words + w] : 0;
        }
#pragma unroll
        for (int h = 0; h < (Binary ? 1 : 8); h++) {
#pragma unroll
            for (int j = 0; j < R; j++) {
#pragma unroll
                for (int l = 0; l < R; l++) {
                    auto c = acc[j][l];
                    if constexpr (Binary) {
                        asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1}, "
                                     "{%2}, {%3}, {%0,%1};"
                                     : "+r"(c[0]), "+r"(c[1])
                                     : "r"(x[j]), "r"(y[l]));
                    } else
                        imad(c, (x[j] >> h) & 0x01010101u, (y[l] >> h) & 0x01010101u);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < R; j++) {
#pragma unroll
        for (int l = 0; l < R; l++) {
            auto p = g + (a + 8 * j + group) * 256 + b + 8 * l + 2 * k;
            atomicAdd(p, acc[j][l][0]);
            atomicAdd(p + 1, acc[j][l][1]);
        }
    }
}
__global__ void weights(const u32 *v, int words, u32 *d) {
    u32 sum = 0;
    for (int i = threadIdx.x + blockIdx.y * blockDim.x; i < words; i += blockDim.x * gridDim.y)
        sum += __popc(v[blockIdx.x * words + i]);
    sum = warpSum(sum);
    if (threadIdx.x % 32 == 0)
        atomicAdd(d + blockIdx.x, sum);
}
__global__ void reflect(u32 *g, const u32 *d) {
    int a = blockIdx.x, b = threadIdx.x;
    if (a > b)
        return;
    u32 x = g[a * K + b];
    if (d)
        x = (d[a] + d[b] - x) / 2;
    g[a * K + b] = x;
    g[b * K + a] = x;
}
struct Gram {
    Dev<u32> g{K * K}, d{K};
    int words, choice = 0;
    explicit Gram(int m) : words(m / 32) { CHECK(m > 0 && m % 32 == 0); }
    void run(const u32 *v, int mode) {
        g.clear();
        if (mode == 0 && words % 4)
            mmaGram<false, 4><<<dim3(8, 8, 32), 128>>>(v, g.p, words);
        else if (mode == 0)
            popGram<<<dim3(32, 32, 8), 128>>>((const uint4 *)v, g.p, words / 4);
        if (mode == 1)
            mmaGram<false, 4><<<dim3(8, 8, 32), 128>>>(v, g.p, words);
        if (mode >= 2) {
            d.clear();
            weights<<<dim3(256, 8), 256>>>(v, words, d.p);
            if (mode == 3 && words % 4 == 0)
                stripedGram<512><<<dim3(8, 8, (words + 2047) / 2048), 128>>>((const uint4 *)v, g.p, words / 4);
            else if (mode == 4 && words % 4 == 0)
                stripedGram<256><<<dim3(8, 8, (words + 1023) / 1024), 128>>>((const uint4 *)v, g.p, words / 4);
            else
                mmaGram<true, 4><<<dim3(8, 8, 32), 128>>>(v, g.p, words);
        }
        reflect<<<K, K>>>(g.p, mode >= 2 ? d.p : nullptr);
    }
    void tune(const char *name, const u32 *v) {
        vector<u32> ref(K * K), got(K * K);
        const char *names[] = {"pop64", "imma", "bmma", "vec2048", "vec1024"};
#ifdef REFERENCE_IO
        constexpr int variants = 3;
#else
        constexpr int variants = 5;
#endif
        double best = 1e9;
        for (int m = 0; m < variants; m++) {
            double t = timeCase(name, names[m], [&] { run(v, m); });
            g.get(got.data());
            if (!m)
                ref = got;
            CHECK(got == ref);
            if (t < best) {
                choice = m;
                best = t;
            }
        }
        printf("GRAM %s %s matched %d entries\n", name, names[choice], K * K);
    }
};
