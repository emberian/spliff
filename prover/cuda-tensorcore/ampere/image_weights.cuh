#pragma once
// The adjoint of the first commitment applies the same 64 translations
// to every challenge polynomial. Build the signed byte matrices once
// for the current transcript. Their layout is [output,strip,limb,lane].
ENTRY adjointKey(const F *weights, uint2 *out) {
    int lane = IDX % 32, strip = IDX / 32 % 2, i = IDX / 64;
    int shift = (lane / 4) * 8;
    uint2 bytes[3]{};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int z = strip * 32 + 16 * h + (lane % 4) * 4 + j;
            F w = weights[(i & ~63) + ((i + z) & 63)];
            U a[] = {w.a, w.b, w.c};
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                U x = z + i % 64 < 64 ? -a[k] : a[k];
                U bias = 0x8080808080808080ull;
                W b = W(((x + bias) ^ bias) >> shift) & 255;
                (h ? bytes[k].y : bytes[k].x) |= b << (8 * j);
            }
        }
#pragma unroll
    for (int k = 0; k < 3; ++k)
        out[(IDX / 32 * 3 + k) * 32 + lane] = bytes[k];
}
FN void adjointMma(int *c, const W *a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
// The largest alpha pullback is 19*127*8. Signed low and high bytes
// therefore suffice. Each signed dot is bounded by 64*128*128.
ENTRY adjointB4(const uint4 *poly, const uint2 *key, F *q, int width) {
    __shared__ F tile[16][9];
    int t = threadIdx.x, lane = t % 32, i = blockIdx.y * 8 + t / 32;
    int g = lane / 4, b = lane % 4;
    int acc[3][2][4]{};
#pragma unroll
    for (int strip = 0; strip < 2; ++strip) {
        W a[2][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 v = poly[(blockIdx.x * 16 + g + (j % 2) * 8) * 16 + strip * 8 + j / 2 * 4 + b];
            a[0][j] = qtile::pack(v, 0);
            v.x += 128;
            v.y += 128;
            v.z += 128;
            v.w += 128;
            a[1][j] = qtile::pack(v, 1);
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            auto y = key[((i * 2 + strip) * 3 + k) * 32 + lane];
            adjointMma(acc[k][0], a[0], y);
            adjointMma(acc[k][1], a[1], y);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        U v[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            auto lo = acc[k][0] + 2 * h, hi = acc[k][1] + 2 * h;
            S x = S(lo[0]) + S(256) * (hi[0] + lo[1] + 256 * hi[1]);
            U y = radix(residue(x), b * 16);
            y += __shfl_xor_sync(~0u, y, 1);
            y += __shfl_xor_sync(~0u, y, 2);
            v[k] = norm(y);
        }
        if (b == 0)
            tile[g + 8 * h][t / 32] = {v[0], v[1], v[2]};
    }
    __syncthreads();
    if (t < 128)
        q[(blockIdx.x * 16 + t / 8) * width + blockIdx.y * 8 + t % 8] = tile[t / 8][t % 8];
}
