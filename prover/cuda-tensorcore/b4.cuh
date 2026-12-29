#pragma once
#include "cuda_common.cuh"
__constant__ Shoup twiddles[512];
// Load 32x32 column-by-word tiles, transpose and group every eighth bit.
__global__ void swizzle(const u32 *__restrict__ w, u32 *__restrict__ wt, int rings) {
    __shared__ u32 a[32][33];
    int i = threadIdx.x % 32, j = threadIdx.x / 32, c = blockIdx.y * 32, b = blockIdx.x * 32;
#pragma unroll
    for (int k = 0; k < 32; k += 8)
        a[j + k][i] = w[(c + j + k) * rings * 8 + b + i];
    __syncthreads();
    int start = j / 2 * 8, s = 4 * (j % 2);
    u32 out[4] = {};
#pragma unroll
    for (int r = 0; r < 8; r++) {
        u32 x = a[i][start + r] >> s;
#pragma unroll
        for (int h = 0; h < 4; h++)
            out[h] |= ((x >> h) & 0x01010101u) << r;
    }
#pragma unroll
    for (int h = 0; h < 4; h++)
        wt[(b + start + s + h) * 256 + c + i] = out[h];
}
__device__ __forceinline__ u32 red(u32 x, u32 p) {
    return min(x, x - p);
}
__device__ __forceinline__ u32 mulShoup(u32 x, Shoup a, u32 p) {
    return red(x * a.w - __umulhi(x, a.s) * p, p);
}
template <int Tile>
__global__ void compact8(const u32 *__restrict__ wt, const u32 *__restrict__ quotient,
                         const u32 *__restrict__ lut, u32 *__restrict__ part, int rings) {
    int t = threadIdx.x, f = blockIdx.x % 32, q = blockIdx.x / 32, beg = blockIdx.y * Tile;
    u32 p = q ? 2147478017u : 2147483137u;
    __shared__ Shoup key[64 * Rank];
    __shared__ u32 tab[1024];
    u32 acc[8][Rank] = {};
#pragma unroll
    for (int i = 0; i < 1024; i += 256)
        tab[i + t] = lut[blockIdx.x * 1024 + i + t];
    for (int b = beg; b < min(beg + Tile, rings); b += 8) {
        __syncthreads();
        for (int k = t; k < 64 * Rank; k += 256) {
            u32 s = quotient[(blockIdx.x * rings + b) * (8 * Rank) + k];
            key[k] = {__umulhi(s, p) + u32(s != 0), s};
        }
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < 8; j++) {
            u32 v[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                u32 x = wt[((b + j) * 8 + i) * K + t];
                v[i] = red(tab[x & 255] + tab[256 + ((x >> 8) & 255)], p) +
                       red(tab[512 + ((x >> 16) & 255)] + tab[768 + (x >> 24)], p);
            }
#pragma unroll
            for (int len = 4; len; len >>= 1) {
#pragma unroll
                for (int i = 0; i < 8; i += 2 * len) {
                    Shoup z = twiddles[q * 256 + (256 + 8 * f + i) / (2 * len)];
#pragma unroll
                    for (int k = i; k < i + len; k++) {
                        u32 x = red(v[k], p), y = mulShoup(v[k + len], z, p);
                        v[k] = x + y;
                        v[k + len] = x + p - y;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int h = 0; h < Rank; h++)
                    acc[i][h] = red(acc[i][h] + mulShoup(v[i], key[(j * 8 + i) * Rank + h], p), p);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int h = 0; h < Rank; h++)
            part[((blockIdx.y * CommitWidth + q * PrimeWidth + h * 256 + f * 8 + i) * K) + t] = acc[i][h];
    }
}
__global__ void combine(const u32 *part, u32 *c, int tiles) {
    int i = blockIdx.x, t = threadIdx.x;
    u32 p = i < PrimeWidth ? 2147483137u : 2147478017u, x = 0;
    for (int k = 0; k < tiles; k++)
        x = red(x + part[(k * CommitWidth + i) * K + t], p);
    c[t * CommitWidth + i] = x;
}
// Independent coefficient-domain schoolbook: signed rotations, no LUT,
// Shoup constants, device twiddles or frequency-domain key.
__global__ void school(const u32 *w, const u32 *key, u32 *coeff, int rings) {
    int j = blockIdx.x % 256, h = blockIdx.x / 256, q = h / Rank, c = threadIdx.x;
    u32 p = q ? 2147478017u : 2147483137u;
    __shared__ i32 rot[256];
    i64 a = 0;
    for (int r = 0; r < rings; r++) {
        int pos = j - c;
        i32 x = key[((q * rings + r) * Rank + h % Rank) * 256 + (pos & 255)];
        __syncthreads();
        rot[c] = pos < 0 ? -x : x;
        __syncthreads();
#pragma unroll 1
        for (int k = 0; k < 8; k++) {
            u32 b = w[(c * rings + r) * 8 + k];
#pragma unroll
            for (int l = 0; l < 32; l++)
                a += rot[k * 32 + l] & -int((b >> l) & 1);
        }
    }
    coeff[blockIdx.x * K + c] = (a % p + p) % p;
}
__global__ void horner(const u32 *coeff, const u32 *roots, u32 *c) {
    int h = blockIdx.x / 256, q = h / Rank, t = threadIdx.x;
    u32 p = q ? 2147478017u : 2147483137u;
    u64 x = roots[q * 256 + blockIdx.x % 256], v = 0;
    for (int j = 255; j >= 0; j--)
        v = (x * v + coeff[(h * 256 + j) * K + t]) % p;
    c[t * CommitWidth + blockIdx.x] = v;
}
struct B4 {
    Key key;
    Dev<u32> quotient, lut{65536}, wt, partial;
    int rings;
    explicit B4(int m)
        : key(m), quotient(2 * Rank * m), wt(m * 8), partial(((m / 256 + 63) / 64) * CommitWidth * K), rings(m / 256) {
        quotient.put(key.compressed.p);
        lut.put(key.lut.p);
        CU(cudaMemcpyToSymbol(twiddles, key.tw.p, key.tw.size()));
    }
    template <int Tile> void run(const u32 *w, u32 *c) {
        int tiles = (rings + Tile - 1) / Tile;
        swizzle<<<dim3(rings / 4, 8), 256>>>(w, wt.p, rings);
        compact8<Tile><<<dim3(64, tiles), 256>>>(wt.p, quotient.p, lut.p, partial.p, rings);
        combine<<<CommitWidth, K>>>(partial.p, c, tiles);
    }
    void test(const char *name, const u32 *w, Dev<u32> &c) {
        Dev<u32> coeff(CommitWidth * K), ref(CommitWidth * K), a(key.coeff.size()), roots(512);
        u32 x[512];
        for (int i = 0; i < 512; i++)
            x[i] = power(key.n[i / 256].root, 1 + 2 * rev8(i % 256), P[i / 256]);
        roots.put(x);
        a.put(key.coeff.data());
        double start = ms();
        school<<<CommitWidth, 256>>>(w, a.p, coeff.p, rings);
        horner<<<CommitWidth, 256>>>(coeff.p, roots.p, ref.p);
        vector<u32> expected(CommitWidth * K), got(CommitWidth * K);
        ref.get(expected.data());
        c.get(got.data(), got.size());
        CHECK(got == expected);
        printf("SCHOOL %s %d %zu %.3f\n", name, rings, got.size(), ms() - start);
    }
};
