#pragma once
// For each of the eight slots, form a 16 x 8 product of sixteen
// columns by the eight coefficients of a public image row. A reduction
// tile covers four consecutive rings. The key includes the wrapped
// coefficients, already multiplied by the slot's twist.
namespace qtile {
FN void mac(int *c, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
FN W pack(uint4 x, int i) {
    W select = 0x40 + i * 17;
    return __byte_perm(__byte_perm(x.x, x.y, select), __byte_perm(x.z, x.w, select), 0x5410);
}
// Transpose the forward transform directly into the four registers of
// the A fragment. Each warp produces one column, with no global 64-bit
// intermediate. The shared memory stride separates adjacent columns.
ENTRY qTiles(const int *src, uint4 *dst, int count) {
    __shared__ W low[16][4][65];
    __shared__ unsigned char high[16][4][68];
    int t = threadIdx.x, row = t / 32, lane = t % 32;
    int col = blockIdx.x * 16 + row;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = (col * 1024 + blockIdx.y * 4 + r) * 64 + lane;
        int x = col < count ? src[i] : 0, y = col < count ? src[i + 32] : 0;
        U a = x < 0 ? Q + x : x, b = y < 0 ? Q + y : y;
        partialQ<false>(a, b);
        low[row][r][lane] = W(a);
        low[row][r][lane + 32] = W(b);
        high[row][r][lane] = a >> 32;
        high[row][r][lane + 32] = b >> 32;
    }
    __syncthreads();
    int slot = row / 2, r = lane % 4 / 2 + row % 2 * 2;
    int j = 8 * slot + 4 * (lane % 2);
    W bytes[5][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        int c = lane / 4 + 8 * h;
        auto p = &low[c][r][j];
        uint4 v = make_uint4(p[0], p[1], p[2], p[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            bytes[i][h] = pack(v, i);
        bytes[4][h] = *reinterpret_cast<W *>(&high[c][r][j]);
    }
    auto base = reinterpret_cast<uint2 *>(dst + ((slot * gridDim.x + blockIdx.x) * 256 + blockIdx.y) * 160);
#pragma unroll
    for (int i = 0; i < 5; ++i)
        base[(i * 32 + lane) * 2 + row % 2] = make_uint2(bytes[i][0], bytes[i][1]);
}
// The largest diagonal has four full bytes per term. Even for all
// 8192 terms, 4*255*255*8192 < INT_MAX. The fifth byte is at most 15.
// Split the nine diagonals at bit 32 and fold 2^36 = 303 mod Q.
FN U finish(const int d[9][4], int k) {
    U lo = d[0][k] + (U(d[1][k]) << 8) + (U(d[2][k]) << 16) + (U(d[3][k]) << 24);
    U hi = d[4][k] + (U(d[5][k]) << 8) + (U(d[6][k]) << 16) + (U(d[7][k]) << 24) +
           (U(d[8][k]) << 32);
    return reduceQ(lo + ((hi & 15) << 32) + 303 * (hi >> 4));
}
ENTRY qProduct(const uint4 *src, const uint2 *key, U *dst, int count) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int tile = blockIdx.x * 2 + warp / 4, slot = blockIdx.y, row = blockIdx.z * 4 + warp % 4;
    if (tile * 16 >= count)
        return;
    auto x = src + (slot * ((count + 15) / 16) + tile) * 256 * 160 + lane;
    auto y = key + (slot * 20 + row) * 256 * 160 + lane;
    int d[9][4]{};
#pragma unroll 1
    for (int t = 0; t < 256; ++t) {
        uint4 a[5];
        uint2 b[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            a[i] = x[t * 160 + i * 32];
            b[i] = y[t * 160 + i * 32];
        }
#pragma unroll
        for (int i = 0; i < 5; ++i)
#pragma unroll
            for (int j = 0; j < 5; ++j)
                mac(d[i + j], a[i], b[j]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        int col = tile * 16 + lane / 4 + 8 * h;
        if (col < count) {
            int i = (col * 20 + row) * 64 + 8 * slot + 2 * (lane % 4);
            reinterpret_cast<ulonglong2 *>(dst + i)[0] =
                make_ulonglong2(finish(d, 2 * h), finish(d, 2 * h + 1));
        }
    }
}
} // namespace qtile
