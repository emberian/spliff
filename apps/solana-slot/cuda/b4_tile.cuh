#pragma once
// Adapted from the Ampere B4 tile for the native 256-bit ring layout.
// One uint2 stores four groups of sixteen coefficients, grouped by
// exponent mod 16. The slot columns need no coset interleaving.
ENTRY b4Pack(const uint4 *src, uint2 *out) {
    int k = IDX % 4, r = IDX / 4;
    auto a = src[2 * r], b = src[2 * r + 1];
    W x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    W lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        W v = (x[j] >> k) & 0x11111111u;
        lo |= ((v & 1) | ((v >> 15) & 2)) << (2 * j);
        lo |= (((v >> 4) & 1) | ((v >> 19) & 2)) << (16 + 2 * j);
        hi |= (((v >> 8) & 1) | ((v >> 23) & 2)) << (2 * j);
        hi |= (((v >> 12) & 1) | ((v >> 27) & 2)) << (16 + 2 * j);
    }
    out[(r / 256 * 4 + k) * 256 + r % 256] = make_uint2(lo, hi);
}
namespace b4tile {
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

FN uint4 transpose(uint4 a, uint4 b, uint4 c, uint4 d, int i) {
    return make_uint4(pack(a, i), pack(b, i), pack(c, i), pack(d, i));
}
FN W finish(const int d[7][4], int k, W p) {
    // Each diagonal fits in a signed 32-bit accumulator in both tiles.
    // Split at bit 32 and use 2^31 = 511 or 5631 in the two fields.
    U lo = d[0][k] + (U(d[1][k]) << 8) + (U(d[2][k]) << 16) + (U(d[3][k]) << 24);
    U hi = d[4][k] + (U(d[5][k]) << 8) + (U(d[6][k]) << 16) + (lo >> 32);
    W m = 0x80000000u - p;
    U x = W(lo) + hi * (2 * m);
    x = (x & 0x7fffffffu) + (x >> 31) * m;
    return red(W(x & 0x7fffffffu) + W(x >> 31) * m, p);
}
// A CTA evaluates 16 columns at 16 frequencies. Warp i writes column i,
// then reads frequency i for the tensor product. The entire frequency
// table lives in shared memory and is recycled after each 32-ring strip.
ENTRY __launch_bounds__(512) b4Product(const uint2 *w, const uint2 *key, const W *table, W *out) {
    __shared__ W lut[512];
    __shared__ uint4 tile[16][16][8];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int q = blockIdx.z, group = blockIdx.y, col = blockIdx.x * 16;
    W p = q ? 2147478017u : 2147483137u;
    lut[tid] = table[(16 * q + group) * 512 + tid];
    key += ((q * 256 + 16 * group + warp) * 8 * 4 * 32) + lane;
    w += (col + warp) * 1024 + lane;
    int d[7][4]{};
#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        uint2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = w[256 * j + 32 * r];
        __syncthreads();
        // A warp transforms 32 rings of one column. Keep all CTA
        // barriers unconditional even when this strip is empty.
        W any = 0;
#pragma unroll
        for (auto a : v)
            any |= a.x | a.y;
        W x[16]{};
        if (__any_sync(~0u, any != 0)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint2 u = v[j % 4];
                W b = (j < 8 ? u.x : u.y) >> ((j / 4 % 2) * 16);
                x[j] = red(lut[b & 255] + lut[256 + ((b >> 8) & 255)], p);
            }
#pragma unroll
            for (int s = 8; s; s /= 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int j = (i / s) * (2 * s) + i % s;
                    Shoup z = tw[q * 256 + ((128 + 8 * group + i) / s)];
                    W a = x[j], b = shoup(x[j + s], z, p);
                    x[j] = red(a + b, p);
                    x[j + s] = red(a + p - b, p);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            reinterpret_cast<W *>(tile[i][warp])[lane ^ ((warp % 8) * 4)] = x[i];
        __syncthreads();
        int g = lane / 4, t = lane % 4;
        uint4 a = tile[warp][g][t ^ g], b = tile[warp][g + 8][t ^ g];
        uint4 c = tile[warp][g][(t + 4) ^ g], e = tile[warp][g + 8][(t + 4) ^ g];
        uint2 k[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            k[j] = key[(4 * r + j) * 32];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 y = transpose(a, b, c, e, i);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                mac(d[i + j], y, k[j]);
        }
    }
    __syncthreads();
    W *result = reinterpret_cast<W *>(tile);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane / 4 + i / 2 * 8, h = (lane % 4) * 2 + i % 2;
        result[(c * 8 + h) * 17 + warp] = finish(d, i, p);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int j = i * 512 + tid, c = j / 128, h = j / 16 % 8;
        if (h < Rank)
            out[(((col + c) * 2 + q) * Rank + h) * 256 + group * 16 + j % 16] =
                result[(c * 8 + h) * 17 + j % 16];
    }
}
} // namespace b4tile
