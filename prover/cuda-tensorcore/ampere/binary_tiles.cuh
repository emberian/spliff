#pragma once
// One CTA computes 128 x 128 binary dots. For Bin1, adjacent columns
// are the positive and negative planes of one projected coordinate.
// Every 512-bit strip is shared by the four 64 x 64 warp tiles.
namespace binary_tiles {
struct Tile {
    W data[2][128][16];

    FN void stage(int side, const W *src, int pitch, int start) {
        int quad = threadIdx.x % 4;
#pragma unroll
        for (int i = 0; i < 128; i += 32) {
            int row = i + threadIdx.x / 4;
            // For a fixed quad, the eight groups of a warp read
            // disjoint sets of four shared-memory banks.
            auto dst = &data[side][row][4 * (quad ^ ((row / 2) % 4))];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                             unsigned(__cvta_generic_to_shared(dst))),
                         "l"(src + row * pitch + start + 4 * quad)
                         : "memory");
        }
    }
    FN W at(int side, int row, int quad) {
        return data[side][row][4 * (quad ^ ((row / 2) % 4)) + threadIdx.x % 4];
    }
};
template <bool Gram> __device__ void product(const W *a, const W *b, W *out, int pitch, int n) {
    int row = blockIdx.x * 128, col = blockIdx.y * 128;
    if (Gram && row > col)
        return;
    __shared__ Tile tile[2];
    int warp = threadIdx.x / 32, g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    int x = (warp / 2) * 64 + g, y = (warp % 2) * 64;
    int acc[8][8][2] = {};
    auto load = [&](int buf, int start) {
        tile[buf].stage(0, a + row * pitch, pitch, start);
        tile[buf].stage(1, b + col * pitch, pitch, start);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int first = blockIdx.z * 16, stride = gridDim.z * 16;
    load(0, first);
    int buf = 0;
#pragma unroll 1
    for (int k = first; k < pitch; k += stride) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k + stride < pitch)
            load(buf ^ 1, k + stride);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            W u[8], v[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                u[i] = tile[buf].at(0, x + 8 * i, q);
                v[i] = tile[buf].at(1, y + g + 8 * i, q);
            }
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int *s = acc[i][j];
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                                 : "+r"(s[0]), "+r"(s[1])
                                 : "r"(u[i]), "r"(v[j]));
                }
        }
        buf ^= 1;
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int *s = acc[i][j];
            int r = row + x + 8 * i, c = col + y + 8 * j + 2 * t;
            if (Gram) {
                atomicAdd(out + r * n + c, s[0]);
                atomicAdd(out + r * n + c + 1, s[1]);
            } else
                reinterpret_cast<int *>(out)[r * 256 + c / 2] = s[0] - s[1];
        }
}
} // namespace binary_tiles

ENTRY tensorGram(const W *v, W *g, int pitch, int n) {
    binary_tiles::product<true>(v, v, g, pitch, n);
}
ENTRY tensorBin(const W *w, const W *j, W *y) { binary_tiles::product<false>(w, j, y, 2048, 256); }
