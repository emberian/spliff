#pragma once
// X^s (X^4)^j -> X^(s+4j). Separate the four residue classes
// of j mod 4 so one half-word encodes a complete length-16 subtree.
ENTRY b4Pack(const U *w, W *out) {
    U v = w[IDX];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        U a = (v >> h) & 0x1111111111111111ull;
        a = (a | (a >> 3)) & 0x0303030303030303ull;
        a = (a | (a >> 6)) & 0x000f000f000f000full;
        a = (a | (a >> 12)) & 0x000000ff000000ffull;
        W b = W(a | (a >> 24)) & 65535;
        int i = (IDX / 1024) * 2048 + (IDX % 4) * 512 + (IDX / 4 % 256) * 2;
        if (!(h & 1))
            out[i + h / 2] = b;
        else
            out[i + h / 2] |= b << 16;
    }
}
namespace b4tile {
FN uint4 transpose(uint4 a, uint4 b, uint4 c, uint4 d, int i) {
    return make_uint4(qtile::pack(a, i), qtile::pack(b, i), qtile::pack(c, i), qtile::pack(d, i));
}
FN W finish(const int d[7][4], int k, W p) {
    // Diagonal i contains <= 4 * 256 unsigned byte products.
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
        W x[16];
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
                qtile::mac(d[i + j], y, k[j]);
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
