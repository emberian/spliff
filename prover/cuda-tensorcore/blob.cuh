#pragma once
#include "cuda_common.cuh"
// BLAKE3 of complete 64 KiB stripes. Each lane hashes one 1024-byte
// chunk, followed by the six parent levels in the same CTA.
__device__ __forceinline__ void g3(u32 &a, u32 &b, u32 &c, u32 &d, u32 x, u32 y) {
    a += b + x;
    d ^= a;
    d = __funnelshift_r(d, d, 16);
    c += d;
    b ^= c;
    b = __funnelshift_r(b, b, 12);
    a += b + y;
    d ^= a;
    d = __funnelshift_r(d, d, 8);
    c += d;
    b ^= c;
    b = __funnelshift_r(b, b, 7);
}
__device__ __forceinline__ void cv3(u32 *cv, u32 *m, u32 counter, u32 flags) {
    u32 s[16] = {cv[0],      cv[1],      cv[2],      cv[3],      cv[4],   cv[5], cv[6], cv[7],
                 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, counter, 0,     64,    flags};
    int perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
#pragma unroll
    for (int i = 0; i < 7; i++) {
        g3(s[0], s[4], s[8], s[12], m[0], m[1]);
        g3(s[1], s[5], s[9], s[13], m[2], m[3]);
        g3(s[2], s[6], s[10], s[14], m[4], m[5]);
        g3(s[3], s[7], s[11], s[15], m[6], m[7]);
        g3(s[0], s[5], s[10], s[15], m[8], m[9]);
        g3(s[1], s[6], s[11], s[12], m[10], m[11]);
        g3(s[2], s[7], s[8], s[13], m[12], m[13]);
        g3(s[3], s[4], s[9], s[14], m[14], m[15]);
        u32 tmp[16];
#pragma unroll
        for (int j = 0; j < 16; j++)
            tmp[j] = m[perm[j]];
#pragma unroll
        for (int j = 0; j < 16; j++)
            m[j] = tmp[j];
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
        cv[j] = s[j] ^ s[j + 8];
}
__global__ void stripe3(const uint4 *src, u32 *out) {
    int t = threadIdx.x;
    __shared__ u32 sharedCV[64][9];
    u32 iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    u32 cv[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        cv[j] = iv[j];
#pragma unroll 1
    for (int i = 0; i < 16; i++) {
        u32 m[16];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint4 a = src[(blockIdx.x * 64 + t) * 64 + 4 * i + j];
            m[4 * j] = a.x;
            m[4 * j + 1] = a.y;
            m[4 * j + 2] = a.z;
            m[4 * j + 3] = a.w;
        }
        cv3(cv, m, t, (i == 0 ? 1 : 0) | (i == 15 ? 2 : 0));
    }
#pragma unroll 1
    for (int n = 32; n > 0; n /= 2) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; j++)
            sharedCV[t][j] = cv[j];
        __syncthreads();
        if (t < n) {
            u32 m[16];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                m[j] = sharedCV[t * 2][j];
                m[8 + j] = sharedCV[t * 2 + 1][j];
                cv[j] = iv[j];
            }
            cv3(cv, m, 0, n == 1 ? 12 : 4);
        }
    }
    if (!t)
        for (int j = 0; j < 8; j++)
            out[blockIdx.x * 8 + j] = cv[j];
}
struct GPUBlob {
    Response<u32> dig;
    vector<u32> host;
    cudaStream_t copy;
    cudaEvent_t ready;
    explicit GPUBlob(size_t len) : dig(len / 65536 * 8), host(dig.n) {
        CHECK(len % 65536 == 0);
        CU(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }
    void start(const Dev<i16> &z, Proof &p) {
        CU(cudaEventRecord(ready));
        CU(cudaStreamWaitEvent(copy, ready));
        CU(cudaMemcpyAsync(p.z.p, z.p, z.size(), cudaMemcpyDeviceToHost, copy));
        stripe3<<<dig.n / 8, 64>>>((const uint4 *)z.p, dig.p);
    }
    Mixer bind(Transcript &tr, Proof &p) {
        dig.get(host.data());
        return tr.bindDigests(p, host.data());
    }
    void wait() { CU(cudaStreamSynchronize(copy)); }
    ~GPUBlob() {
        cudaStreamDestroy(copy);
        cudaEventDestroy(ready);
    }
};
