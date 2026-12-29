#pragma once
#include "cuda_common.cuh"
#include "compact.hpp"

namespace compact {
// Each warp handles one block projection or one upper triangular entry.
// Both widths use the private circuit's geometry, independent of raw K.
__global__ void projectBits(const u64 *w, const u64 *j, i32 *out) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int sum = 0;
    w += (row / 256) * (Height / 64);
    j += (row % 256) * (Height / 32);
    for (int i = lane; i < Height / 64; i += 32)
        sum += __popcll(w[i] & j[i * 2]) - __popcll(w[i] & j[i * 2 + 1]);
    for (int n = 16; n; n /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, n);
    if (!lane)
        out[row] = sum;
}
__global__ void gramBits(const u64 *v, int pitch, u32 *out) {
    int a = blockIdx.x / Arity, b = blockIdx.x % Arity;
    if (a > b)
        return;
    u32 sum = 0;
    for (int j = threadIdx.x; j < pitch; j += 256)
        sum += __popcll(v[a * pitch + j] & v[b * pitch + j]);
    __shared__ u32 partial[8];
    for (int n = 16; n; n /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, n);
    if (threadIdx.x % 32 == 0)
        partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        u32 total = 0;
        for (int i = 0; i < 8; i++)
            total += partial[i];
        out[a * Arity + b] = out[b * Arity + a] = total;
    }
}
inline void deviceTables(const Public &s, const Witness &w, const Bin1 &j, vector<u32> &g,
                         vector<i32> &y) {
    Dev<u64> bits(w.w.size()), key(j.bits.size());
    Dev<i32> projections(y.size());
    Dev<u32> gram(g.size());
    bits.put(w.w.data());
    key.put(j.bits.data());
    projectBits<<<y.size() / 8, 256>>>(bits.p, key.p, projections.p);
    projections.get(y.data());
    bits.put(w.v.data());
    gramBits<<<g.size(), 256>>>(bits.p, s.m() / 64, gram.p);
    gram.get(g.data());
    syncGPU();
}
} // namespace compact
