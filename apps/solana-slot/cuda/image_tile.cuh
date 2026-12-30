#pragma once
// The R36 key has 64 frequencies, 20 outputs and 2048 input rings.
// The three 8-wide Tensor Core tiles have four zero columns at the end.
namespace image_tile {
using namespace b4tile;
ENTRY pack36(const W *shoup_key, uint2 *packed) {
    int h = blockIdx.y, lane = IDX % 32;
    int f = IDX / (3 * 64 * 32), k = IDX / (64 * 32) % 3 * 8 + lane / 4;
    int r = IDX / 32 % 64 * 32 + lane % 4 * 4;
    W p = prime(h);
    uint4 v[2]{};
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int at = ((h * 2048 + r + i * 16 + j) * 20 + k) * 64 + f;
            W s = k < 20 ? shoup_key[at] : 0;
            reinterpret_cast<W *>(&v[i])[j] = __umulhi(s, p) + W(s != 0);
        }
#pragma unroll
    for (int j = 0; j < 4; j++)
        packed[((h * 64 * 3 * 64 + IDX / 32) * 4 + j) * 32 + lane] =
            make_uint2(pack(v[0], j), pack(v[1], j));
}
FN U transpose8(U x) {
    U t = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaull;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000cccc0000ccccull;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ull;
    return x ^ t ^ (t << 28);
}
ENTRY __launch_bounds__(512)
    tensor36(const U *src, const uint2 *key, const W *lut, const Shoup *roots, W *dst, int n, int start) {
    __shared__ uint4 tile[8][16][8];
    __shared__ W table[256];
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int h = blockIdx.y / 8, group = blockIdx.y % 8, f = group * 8 + warp % 8;
    int b = blockIdx.x / 16, col = blockIdx.x % 16 * 16, first = (start + b) * 2048;
    int part = blockIdx.z, parts = gridDim.z;
    W p = prime(h);
    // Each byte of the transposed ring comprises powers 8 positions apart.
    if (t < 256) {
        W v = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (t & (1 << j))
                v = red(v + lut[((h * 8 + j) * 256 + 1) * 64 + group * 8], p);
        table[t] = v;
    }
    int d[2][7][4]{};
    for (int r = 64 * part / parts; r < 64 * (part + 1) / parts; r++) {
        int i = first + r * 32 + lane;
        U bits = i < n ? src[(col + warp) * n + i] : 0;
        __syncthreads();
        W x[8]{};
        if (__any_sync(~0u, bits != 0)) {
            bits = transpose8(bits);
#pragma unroll
            for (int j = 0; j < 8; j++)
                x[j] = table[(bits >> (j * 8)) & 255];
#pragma unroll
            for (int s = 4; s; s /= 2) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int l = (j / s) * (2 * s) + j % s;
                    W a = x[l], v = shoup(x[l + s], roots[h * 256 + (32 + 4 * group + j) / s], p);
                    x[l] = red(a + v, p);
                    x[l + s] = red(a + p - v, p);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            reinterpret_cast<W *>(tile[j][warp])[lane ^ ((warp % 8) * 4)] = x[j];
        __syncthreads();
        auto row = tile[warp % 8];
        int g = lane / 4, u = lane % 4;
        uint4 a = row[g][u ^ g], c = row[g + 8][u ^ g];
        uint4 e = row[g][(u + 4) ^ g], l = row[g + 8][(u + 4) ^ g];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int rank = warp / 8 + 2 * k;
            if (rank < 3) {
                auto y = key + (((h * 64 + f) * 3 + rank) * 64 + r) * 128 + lane;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    auto packed = transpose(a, c, e, l, j);
#pragma unroll
                    for (int v = 0; v < 4; v++)
                        mac(d[k][j + v], packed, y[v * 32]);
                }
            }
        }
    }
    // Each diagonal is bounded by 4 * 2048 * 255^2, well below 2^31.
#pragma unroll
    for (int k = 0; k < 2; k++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int c = col + lane / 4 + i / 2 * 8;
            int rank = (warp / 8 + 2 * k) * 8 + lane % 4 * 2 + i % 2;
            if (rank < 20)
                dst[((((b * 20 + rank) * 2 + h) * 256 + c) * parts + part) * 64 + f] = finish(d[k], i, p);
        }
}
} // namespace image_tile
