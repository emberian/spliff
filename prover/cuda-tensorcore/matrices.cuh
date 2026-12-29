#pragma once
#include "binary.cuh"
// Strided batch of (A^T B) column-major integer products. When J1 is
// shared across tiles, A has zero stride. Each output gets its own stride.
struct Gemm {
    cublasLtHandle_t h;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
    int m, n, k, batch;
    bool share;
    Gemm(int m, int n, int k, int batch = 1, bool share = false)
        : m(m), n(n), k(k), batch(batch), share(share) {
        BL(cublasLtCreate(&h));
        BL(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
        auto tr = CUBLAS_OP_T;
        BL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)));
        auto layout = [&](cublasLtMatrixLayout_t &l, cudaDataType_t type, int r, int c, bool shared) {
            BL(cublasLtMatrixLayoutCreate(&l, type, r, c, r));
            if (batch > 1) {
                int64_t stride = shared ? 0 : int64_t(r) * c;
                BL(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                                                    sizeof(batch)));
                BL(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                    &stride, sizeof(stride)));
            }
        };
        layout(a, CUDA_R_8I, k, m, share);
        layout(b, CUDA_R_8I, k, n, false);
        layout(c, CUDA_R_32I, m, n, false);
        cublasLtMatmulPreference_t pref;
        BL(cublasLtMatmulPreferenceCreate(&pref));
        cublasLtMatmulHeuristicResult_t result;
        int got = 0;
        BL(cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 1, &result, &got));
        CHECK(got == 1);
        algo = result.algo;
        BL(cublasLtMatmulPreferenceDestroy(pref));
    }
    void run(const i8 *x, const i8 *y, i32 *z, int scale = 1, int add = 0) {
        BL(cublasLtMatmul(h, op, &scale, x, a, y, b, &add, z, c, z, c, &algo, nullptr, 0, nullptr));
    }
    ~Gemm() {
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(c);
        cublasLtMatmulDescDestroy(op);
        cublasLtDestroy(h);
    }
};
// Expand 4 adjacent bits into four byte lanes via multiplication.
// x < 16 so the four shifted bit ranges are disjoint.
__device__ __forceinline__ u32 spread(u32 x) {
    return ((x & 15u) * 0x204081u) & 0x01010101u;
}
__global__ void unpack(const u32 *__restrict__ w, i8 *__restrict__ out, int words, int blk) {
    int t = blockIdx.x * 256 + threadIdx.x;
    int i = t % (L / 32), idx = t / (L / 32), col = idx % K, b = idx / K;
    u32 x = w[col * words + (b + blk) * (L / 32) + i];
    auto p = (uint4 *)out + 2 * t;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        p[j] = make_uint4(spread(x), spread(x >> 4), spread(x >> 8), spread(x >> 12));
        x >>= 16;
    }
}
__global__ void unpackJ(const uint2 *bits, i8 *out) {
    int t = blockIdx.x * 256 + threadIdx.x;
    uint2 a = bits[t];
    auto p = (u32 *)out + t * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 x = spread(a.x >> (4 * i)), y = spread(a.y >> (4 * i));
        p[i] = __vsub4(x, y);
    }
}
__global__ void sumTiles(const i32 *parts, u32 *c, int blocks) {
    int t = blockIdx.x * 256 + threadIdx.x;
    int sum = 0;
    for (int j = 0; j < blocks; j++)
        sum += parts[t + j * AROWS * K];
    c[t] = u32(sum);
}
__global__ void splitU(const i32 *u, i8 *lo, i8 *hi, int len) {
    int t = blockIdx.x * 256 + threadIdx.x;
    int dest = ((t >> 8) % K) * len + (t >> 16) * K + t % K;
    int x = u[t];
    i8 l = i8(x);
    lo[dest] = l;
    hi[dest] = i8((x - int(l)) / 256);
}
constexpr int BatchSize = 4;
struct Plain {
    int m, blocks;
    Dev<i8> key;
    Dev<i32> parts;
    Gemm mm{AROWS, K, L, BatchSize};
    explicit Plain(int m) : m(m), blocks(m / L), key(size_t(m) * AROWS), parts(blocks * K * AROWS) {
        CHECK(blocks % BatchSize == 0);
        size_t chunk = size_t(L) * AROWS * BatchSize;
        Hash h = plainKey();
        vector<i8> buf(chunk);
        for (size_t off = 0; off < key.n; off += chunk) {
            par(chunk / 65536, [&](int i) { h.get(buf.data() + 65536 * i, 65536, off + 65536 * i); });
            key.put(buf.data(), chunk, off);
        }
    }
    void run(const u32 *w, i8 *scratch, u32 *c) {
        for (int b = 0; b < blocks; b += BatchSize) {
            unpack<<<BatchSize * K * L / 32 / 256, 256>>>(w, scratch, m / 32, b);
            mm.run(key.p + size_t(b) * L * AROWS, scratch, parts.p + b * K * AROWS);
        }
        sumTiles<<<AROWS, 256>>>(parts.p, c, blocks);
    }
};
struct Project {
    Projection j;
    Dev<u32> raw, mask;
    Dev<i32> base{K};
    bool binary = false;
    Dev<i8> j1{K * L}, j2, lo, hi;
    Dev<i32> u, y{K * K};
    Gemm first{K, K, L, BatchSize, true}, second;
    explicit Project(int m)
        : j(m), raw(j.j2.n), mask(j.raw.n), j2(j.len * K), lo(j.len * K), hi(j.len * K), u(j.len * K),
          second(K, K, j.len) {
        CHECK(j.blocks % BatchSize == 0);
    }
    void expand(const Hash &h) {
        j.expand(h);
        mask.put(j.raw.p, j.raw.n);
        if (!binary)
            unpackJ<<<j.raw.n / 512, 256>>>((const uint2 *)mask.p, j1.p);
        raw.put(j.j2.p, j.j2.n);
        unpackJ<<<j.j2.n / 512, 256>>>((const uint2 *)raw.p, j2.p);
    }
    void one(const u32 *w, i8 *scratch) {
        if (binary) {
            base.clear();
            diffWeights<<<K, 256>>>((const uint2 *)mask.p, base.p);
            binaryJ<<<dim3(8, 2, j.blocks), 128>>>((const uint2 *)mask.p, base.p, w, u.p, j.m / 32);
            return;
        }
        for (int b = 0; b < j.blocks; b += BatchSize) {
            unpack<<<BatchSize * K * L / 32 / 256, 256>>>(w, scratch, j.m / 32, b);
            first.run(j1.p, scratch, u.p + b * K * K);
        }
    }
    void tune(const char *name, const u32 *w, i8 *scratch) {
        binary = false;
        expand(Hash(PC_WIRE_PREFIX "/tune"));
        double t = timeCase(name, "J1_imma", [&] { one(w, scratch); });
        vector<i32> ref(u.n), got(u.n);
        u.get(ref.data());
        binary = true;
        double b = timeCase(name, "J1_bmma", [&] { one(w, scratch); });
        u.get(got.data());
        CHECK(ref == got);
        binary = b < t;
        printf("PROJECTION %s %s matched %zu intermediate values\n", name, binary ? "bmma" : "imma",
               u.n);
    }
    void two() {
        splitU<<<u.n / 256, 256>>>(u.p, lo.p, hi.p, j.len);
        second.run(j2.p, hi.p, y.p);
        second.run(j2.p, lo.p, y.p, 1, 256);
    }
};
// Fused register bit expansion into m8n8k16 fragments. Each warp
// consumes one [32,256] binary panel and writes only the 18 live columns.
__global__ void foldIMMA(const u32 *w, const u32 *at, i16 *z, int words) {
    __shared__ u32 tile[8][260];
    int t = threadIdx.x, warp = t / 32, lane = t % 32, g = lane / 4, k = lane % 4;
#pragma unroll
    for (int j = 0; j < 8; j++)
        tile[t % 8][j * 32 + t / 8] = w[(j * 32 + t / 8) * words + blockIdx.x * 8 + t % 8];
    __syncthreads();
    int acc[4][3][2] = {};
#pragma unroll 4
    for (int b = 0; b < 16; b++) {
        int off = 16 * b + 4 * k;
        u32 a = tile[warp][off], y = tile[warp][off + 1], c = tile[warp][off + 2],
            d = tile[warp][off + 3];
        u32 ar[4];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            u32 x0 = __byte_perm(a, y, j ? 0x7362 : 0x5140), x1 = __byte_perm(c, d, j ? 0x7362 : 0x5140);
            ar[2 * j] = (__byte_perm(x0, x1, 0x5410) >> g) & 0x01010101;
            ar[2 * j + 1] = (__byte_perm(x0, x1, 0x7632) >> g) & 0x01010101;
        }
#pragma unroll
        for (int h = 0; h < 3; h++) {
            u32 coef = at[(8 * h + g) * 64 + 4 * b + k];
#pragma unroll
            for (int r = 0; r < 4; r++)
                imad(acc[r][h], ar[r], coef);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int h = 0; h < 3; h++)
            if (h < 2 || k == 0) {
                int row = blockIdx.x * 256 + warp * 32 + r * 8 + g;
                ((short2 *)z)[row * 9 + 4 * h + k] = make_short2(acc[r][h][0], acc[r][h][1]);
            }
    }
}
struct Folds {
    Dev<i8> at{K * 24};
    void load(const Fold &f) {
        i8 x[24][K] = {};
        for (int i = 0; i < K; i++)
            for (int t = 0; t < T; t++)
                x[t][i] = f.alpha[i * T + t];
        at.put(x[0]);
    }
    void run(const u32 *w, i16 *z, int m) {
        foldIMMA<<<m / 256, 256>>>(w, (const u32 *)at.p, z, m / 32);
    }
};
