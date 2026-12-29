#pragma once
// For a ternary split the third masked population is exactly the
// sum of the other two. Pack four independent ring evaluations per word.
FN W populations(uint4 x, W m) {
    W lo = __byte_perm(__popc(x.x & m), __popc(x.y & m), 0x1140);
    W hi = __byte_perm(__popc(x.z & m), __popc(x.w & m), 0x1140);
    return __byte_perm(lo, hi, 0x5410);
}
FN void imageMma(int *c, const W *a, W lo, W hi) {
    // At most 2048 * 32 * 255 per accumulator.
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi));
}
FN U mergeBytes(int a, int b, int t) {
    U v = U(a) + (U(b) << 8);
    v = radix(v, t * 16);
    v += __shfl_xor_sync(~0u, v, 1);
    v += __shfl_xor_sync(~0u, v, 2);
    return norm(v);
}
// One CTA processes 32 columns for one low-bit split. Nine warps share
// each input strip, each computing three of the 27 high-bit products.
// Reuse the leaf workspace for nine degree-seven intermediates.
ENTRY __launch_bounds__(288) binaryImage(const uint4 *w, const W *key, U *out) {
    __shared__ uint4 tile[2][32][9];
    __shared__ U terms[27][128];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    int col = blockIdx.x * 32;
    auto prefetch = [&](int r) {
        if (tid < 256) {
            auto dst = &tile[(r / 32) % 2][tid / 8][tid % 8];
            auto src = w + (col + tid / 8) * 512 + r / 4 + tid % 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                             unsigned(__cvta_generic_to_shared(dst))),
                         "l"(src)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int group = blockIdx.y;
    int first = group * 27 + warp * 3;
    W masks[] = {key[128 + first], key[129 + first]};
    int acc[2][3][4][4] = {};
    prefetch(0);
#pragma unroll 1
    for (int r = 0; r < 2048; r += 32) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (r + 32 < 2048)
            prefetch(r + 32);
        uint4 b[3][2];
#pragma unroll
        for (int h = 0; h < 3; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto p = key + 512 + (first + h) * 16384 + r * 8 + j * 128;
                b[h][j] = reinterpret_cast<const uint4 *>(p)[lane];
            }
        W a[2][3][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 x = tile[r / 32 % 2][i * 16 + g + (j % 2) * 8][t + j / 2 * 4];
                a[i][0][j] = populations(x, masks[0]);
                a[i][1][j] = populations(x, masks[1]);
                a[i][2][j] = a[i][0][j] + a[i][1][j];
            }
#pragma unroll
        for (int h = 0; h < 3; ++h)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 u = b[h][j];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    imageMma(acc[i][h][2 * j], a[i][h], u.x, u.y);
                    imageMma(acc[i][h][2 * j + 1], a[i][h], u.z, u.w);
                }
            }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 3; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    auto c = &acc[i][h][j][2 * k];
                    U v = mergeBytes(c[0], c[1], t);
                    if (t == 0)
                        terms[warp * 3 + h][j * 32 + i * 16 + 8 * k + g] = v;
                }
    __syncthreads();
    if (warp < 8) {
        W positive = key[2 * warp], negative = key[2 * warp + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            U value = 0;
            for (W m = positive; m; m &= m - 1)
                value = canon(value + terms[__ffs(m) - 1][j * 32 + lane]);
            for (W m = negative; m; m &= m - 1)
                value = canon(value + P - terms[__ffs(m) - 1][j * 32 + lane]);
            out[((blockIdx.x * 9 + blockIdx.y) * 32 + j * 8 + warp) * 32 + lane] = value;
        }
    }
}
// Interpolate the low two bits as a product of two cubics. Coefficients
// 4..6 carry into the next Z = X^4 slot, with a sign change at Z^8.
// Store the four balanced digits of each coefficient directly in layer 1.
FN int4 imageDigits(U x) {
    int a = short(x);
    x = (x - a) >> 16;
    int b = short(x);
    x = (x - b) >> 16;
    int c = short(x);
    return make_int4(a, b, c, int((x - c) >> 16));
}
ENTRY imageFinish(const U *in, int4 *out) {
    __shared__ U tile[7][8][33];
    int lane = threadIdx.x % 32, t = threadIdx.x / 32;
    int rank = blockIdx.y, base = blockIdx.x * 32;
    U v[9];
#pragma unroll
    for (int i = 0; i < 9; ++i)
        v[i] = in[((blockIdx.x * 9 + i) * 32 + rank * 8 + t) * 32 + lane];
    U a = norm(v[2] + 2 * P - v[0] - v[1]);
    U b = norm(v[5] + 2 * P - v[3] - v[4]);
    U c = norm(v[8] + 2 * P - v[6] - v[7]);
    tile[0][t][lane] = v[0];
    tile[1][t][lane] = a;
    tile[2][t][lane] = norm(v[1] + v[6] + 2 * P - v[0] - v[3]);
    tile[3][t][lane] = norm(c + 2 * P - a - b);
    tile[4][t][lane] = norm(v[3] + v[7] + 2 * P - v[1] - v[4]);
    tile[5][t][lane] = b;
    tile[6][t][lane] = v[4];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = 4 * t + i, z = lane / 4, k = lane % 4;
        U x = tile[k][z][row];
        if (k < 3) {
            U carry = tile[4 + k][(z + 7) % 8][row];
            x = canon(x + (z ? carry : P - carry));
        }
        out[(base + row) * 128 + rank * 32 + lane] = imageDigits(x);
    }
}
