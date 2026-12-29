#pragma once
// Each warp consumes four 128-bit slices from the same cache line group.
// Vectorized loads permute the reduction bits identically on both sides.
// Keep each reduction slice short enough to share data across the 8x8 grid.
template<int Span> __global__ void stripedGram(const uint4 *__restrict__ v, u32 *g, int pitch) {
    int a = blockIdx.x * 32, b = blockIdx.y * 32;
    if (a > b)
        return;
    int lane = threadIdx.x % 32, group = lane / 4, k = lane % 4;
    int acc[4][4][2] = {};
    int begin = blockIdx.z * Span, end = min(begin + Span, pitch);
    // Keep the loop warp-uniform. Mask individual vector loads at the tail.
    for (int base = begin + (threadIdx.x / 32) * 4; base < end; base += 16) {
        int i = base + k;
        uint4 x[4], y[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = i < end ? v[(a + 8 * j + group) * pitch + i] : uint4{};
            y[j] = i < end ? v[(b + 8 * j + group) * pitch + i] : uint4{};
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int h = 0; h < 4; h++) {
                auto c = acc[j][h];
#define DIST(f)                                                                                         \
    asm volatile(                                                                                       \
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1}, {%2}, {%3}, {%0,%1};"        \
        : "+r"(c[0]), "+r"(c[1])                                                                        \
        : "r"(x[j].f), "r"(y[h].f))
                DIST(x);
                DIST(y);
                DIST(z);
                DIST(w);
#undef DIST
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int l = 0; l < 4; l++) {
            auto p = g + (a + 8 * j + group) * 256 + b + 8 * l + 2 * k;
            atomicAdd(p, acc[j][l][0]);
            atomicAdd(p + 1, acc[j][l][1]);
        }
    }
}
