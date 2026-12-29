#pragma once
#include "native_image.cuh"
// Share each rotated key across four full columns. Small terminal
// tables use the single-column path to keep enough CTAs in flight.
template <int C> FN void signedColumns(const int *x, const U *key, U *out, int rings) {
    int l = threadIdx.x, j = l % 32, col = blockIdx.x * C;
    Limb dot[C] = {};
    for (int i = blockIdx.y; i < rings; i += gridDim.y) {
        int a[C], any = 0;
#pragma unroll
        for (int h = 0; h < C; ++h) {
            a[h] = x[((col + h) * rings + i) * 32 + j];
            any |= a[h];
        }
        if (!__any_sync(~0u, any != 0))
            continue;
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            U u = key[i * 128 + (l & 96) + ((j - k) & 31)];
#pragma unroll
            for (int h = 0; h < C; ++h) {
                int t = __shfl_sync(~0u, a[h], k);
                dot[h].mac(u, k <= j ? t : -t);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < C; ++h)
        out[((col + h) * gridDim.y + blockIdx.y) * 128 + l] = dot[h].sum();
}
ENTRY signedImage(const int *x, const U *key, U *out, int rings) {
    signedColumns<1>(x, key, out, rings);
}
ENTRY signedTile(const int *x, const U *key, U *out, int rings) {
    signedColumns<4>(x, key, out, rings);
}
ENTRY merge(const U *parts, U *out, int chunks) {
    U s = 0;
    for (int k = 0; k < chunks; k++)
        s = canon(s + parts[(blockIdx.x * chunks + k) * 128 + threadIdx.x]);
    out[IDX] = s;
}
ENTRY digits(const S *in, int *out, int n, int planes, int bits) {
    if (IDX >= n)
        return;
    S v = in[IDX];
    int half = 1 << (bits - 1);
    for (int k = 0; k < planes; k++) {
        int d = int((W(v) + half) & (2 * half - 1)) - half;
        int j = IDX * planes + k;
        if (bits == 8)
            j = (j / 6144) * 9472 + j % 6144;
        out[j] = d;
        v = (v - d) >> bits;
    }
}
ENTRY auxGram(const W *g, int *out) {
    int v = int(g[IDX]), lo = short(v);
    out[2 * IDX] = lo;
    out[2 * IDX + 1] = (v - lo) >> 16;
}
ENTRY signs(const W *j, const F *wj, F *s) {
    F f{};
    for (int k = 0; k < 256; k++) {
        int at = k * 4096 + IDX / 32;
        int x = (j[at] >> (IDX % 32)) & 1, y = (j[at + 2048] >> (IDX % 32)) & 1;
        if (x != y)
            f = x ? f + wj[k] : f - wj[k];
    }
    s[IDX] = f;
}
// Transpose 16 complete rings. Each half warp emits a consecutive run
// of ring indices. Size stays below the static shared-memory limit.
FN void saveTile(Pair *tile, Pair *out, int height) {
    __syncthreads();
    int start = blockIdx.x * 512;
    for (int j = threadIdx.x; j < 512; j += 128)
        out[(start / height) * height + (j / 16) * (height / 32) + (start % height) / 32 + j % 16] =
            tile[(j % 16) * 33 + j / 16];
}
ENTRY bridgePairs(const W *bits, const int *z, const F *s, const F *wt, const F *lut, Pair *out,
                  int m, int pitch, int lanes, int fast) {
    __shared__ Pair tile[16 * 33];
    int b = pitch / H;
    for (int j = threadIdx.x; j < 512; j += 128) {
        int i = blockIdx.x * 512 + j;
        F f = wt[i / H] * s[i % H];
        if (i < m)
            f = f + wt[b + i % lanes] * wt[b + lanes + i / lanes];
        F x{};
        if (fast)
            x = binaryDot(bits, lut, pitch / 32, i, K);
        else {
            Dot d{};
#pragma unroll
            for (int t = 0; t < T; t++)
                d.mac(wt[b + lanes + m / lanes + t], z[t * pitch + i]);
            x = d.sum();
        }
        tile[j + j / 32] = {x, f};
    }
    saveTile(tile, out, H);
}
ENTRY side(const F *w, F *q, int b, int ng) {
    int i = IDX, ny = b * K * 256, at = K + b + 256, u = at + 2 * K;
    if (i < ny)
        q[i] = w[i / 256 / b] * w[K + i / 256 % b] * w[K + b + i % 256];
    else if (i < ny + ng) {
        int g = i - ny, a = g / K, c = g % K;
        F f = w[at + a] * w[at + K + c];
        if (a == c)
            f = f - w[u + 1] * w[at + a];
        weights(q + ny + 2 * g, f * w[u], 2);
    }
}
ENTRY checkSide(const int *x, const F *q, F *part, int n) {
    Dot d{};
    for (int j = IDX; j < n; j += gridDim.x * 128)
        d.mac(q[j], x[j]);
    auto v = warpSum(d.sum());
    if (threadIdx.x % 32 == 0)
        part[IDX / 32] = v;
}
// Split the long row dot over grid.y for short signed tables.
ENTRY openRows(const int *x, const F *row, F *v, int rows, int cols, int binary) {
    int i = IDX, col = i / 32;
    if (col >= cols)
        return;
    F f{};
    if (binary) {
        for (int j = blockIdx.y; j < rows; j += gridDim.y)
            if ((W(x[col * rows + j]) >> (i % 32)) & 1)
                f = f + row[j];
    } else {
        Dot d{};
        for (int j = blockIdx.y; j < rows; j += gridDim.y)
            d.mac(row[j], x[(col * rows + j) * 32 + i % 32]);
        f = d.sum();
    }
    v[blockIdx.y * cols * 32 + i] = f;
}
ENTRY mergeRows(const F *parts, F *v, int n, int chunks) {
    if (IDX >= n)
        return;
    F f{};
    for (int j = 0; j < chunks; j++)
        f = f + parts[j * n + IDX];
    v[IDX] = f;
}
ENTRY combineZ(const int *x, const signed char *c, int *v, int cols, int h) {
    int i = IDX, j = i % 32;
    int s = 0;
    // At most 32 columns per partial: 32*32*8*130048 < 2^31.
    for (int t = blockIdx.y; t < cols; t += gridDim.y) {
        int a = x[t * h + i];
        if (!__any_sync(~0u, a != 0))
            continue;
#pragma unroll
        for (int k = 0; k < 32; k++) {
            int d = c[t * 32 + ((j - k) & 31)];
            s += (k <= j ? d : -d) * __shfl_sync(~0u, a, k);
        }
    }
    v[blockIdx.y * h + i] = s;
}
ENTRY poly(const signed char *c, const W *alpha, int *out, int blocks) {
    int i = IDX / 32, col = i / blocks, s = 0;
#pragma unroll
    for (int j = 0; j < T; j += 4) {
        W a = 0, b = 0;
#pragma unroll
        for (int k = 0; k < 4; k++)
            if (j + k < T) {
                a |= ((alpha[(col / 4) * 24 + j + k] >> (8 * (col % 4))) & 255) << (8 * k);
                b |= W((unsigned char)c[((j + k) * blocks + i % blocks) * 32 + IDX % 32])
                     << (8 * k);
            }
        s = __dp4a(int(a), int(b), s);
    }
    out[IDX] = s;
}
ENTRY imageWeights(const signed char *c, const int *polys, const F *w, F *q, int digits) {
    int l = threadIdx.x;
    Dot d{};
#pragma unroll
    for (int k = 0; k < 32; k++) {
        int i = blockIdx.x * 32 + ((k - l) & 31);
        int v = polys ? polys[i] : int(c[i]);
        d.mac(w[(l & 96) + k], k < l % 32 ? v : -v);
    }
    weights(q + IDX * digits, d.sum(), digits);
}
ENTRY evaluationWeights(const signed char *c, const F *y, const F *coef, const F *columns, F scale,
                        F *q, int n, int span, int digits) {
    int i = IDX;
    if (i >= n)
        return;
    Dot d{};
#pragma unroll
    for (int k = 0; k < 32; k++) {
        int v = c[(i & ~31) + ((k - i) & 31)];
        d.mac(y[k], k < i % 32 ? -v : v);
    }
    F f = scale * (span ? coef[i % span] * columns[i / span] : coef[i]) - d.sum();
    for (int j = 0; j < 3; j++, f = rotate(f))
        weights(q + (3 * i + j) * digits, f, digits);
}
ENTRY resetWeights(const U *key, const F *w, const F *y, const F *row, F *q, int planes) {
    int i = IDX;
    F f = row[i / 32] * y[i % 32];
    for (int k = 0; k < 128; k++) {
        auto v = w[k] * key[(i / 32) * 128 + (k & 96) + ((k - i) & 31)];
        f = k % 32 < i % 32 ? f - v : f + v;
    }
    weights(q + i * planes, f, planes);
}
ENTRY bankWeights(const F *w, F *q, int n) {
    if (IDX >= n)
        return;
    F f = w[IDX];
    for (int j = 0; j < 3; j++, f = rotate(f))
        weights(q + (IDX * 3 + j) * 8, f, 8);
}
ENTRY packPairs(const int *x, const F *q, Pair *out, int padded, int pitch, int rows, int h) {
    __shared__ Pair tile[16 * 33];
    for (int j = threadIdx.x; j < 512; j += 128) {
        int i = blockIdx.x * 512 + j, col = i / padded, k = i % padded;
        int v = k < rows ? x[col * pitch + k] : 0;
        tile[j + j / 32] = {{residue(v), 0, 0}, k < h ? q[col * h + k] : F{}};
    }
    saveTile(tile, out, padded);
}
FN void blockSum(Round r, Round *out) {
    __shared__ Round scratch[4];
    auto v = warpSum(r);
    if (threadIdx.x % 32 == 0)
        scratch[threadIdx.x / 32] = v;
    __syncthreads();
    if (!threadIdx.x)
        out[blockIdx.x] = (scratch[0] + scratch[1]) + (scratch[2] + scratch[3]);
}
// For a full layer the first row bit selects adjacent rings. Compute
// the first message from the native signed digits and the weights. This
// avoids writing and reading a full table of extension-field pairs.
ENTRY digitRound(const int *x, const F *q, Round *out, int len) {
    Dot left{}, right{}, slope{};
    for (int j = IDX; j < len / 2; j += gridDim.x * 128) {
        int i = j / 32 * 64 + j % 32;
        int a = x[i], b = x[i + 32];
        F u = q[i], v = q[i + 32];
        left.mac(u, a);
        right.mac(v, b);
        slope.mac(u - v, a - b);
    }
    blockSum({left.sum(), right.sum(), slope.sum()}, out);
}
ENTRY digitInterpolate(const int *x, const F *q, Pair *out, F r, int height) {
    __shared__ Pair tile[16 * 33];
    for (int j = threadIdx.x; j < 512; j += 128) {
        int i = blockIdx.x * 1024 + j / 32 * 64 + j % 32;
        int a = x[i], b = x[i + 32];
        F u = q[i], v = q[i + 32];
        Dot d{};
        d.mac(r, b - a);
        tile[j + j / 32] = {F{residue(a), 0, 0} + d.sum(), u + (v - u) * r};
    }
    saveTile(tile, out, height / 2);
}
ENTRY reducePairs(const Pair *a, Round *out, int len) {
    Round sum{};
    for (int i = IDX * 2; i < len; i += gridDim.x * 256) {
        Pair x = a[i], y = i + 1 < len ? a[i + 1] : Pair{};
        sum = sum + Round{x.x * x.y, y.x * y.y, (x.x - y.x) * (x.y - y.y)};
    }
    blockSum(sum, out);
}
ENTRY aggregate(const Round *a, Round *out, int n) {
    Round sum{};
    for (int i = IDX; i < n; i += gridDim.x * 128)
        sum = sum + a[i];
    blockSum(sum, out);
}
ENTRY interpolate(const Pair *a, Pair *out, F r, int len) {
    int i = IDX * 2;
    if (i >= len)
        return;
    Pair x = a[i], y = i + 1 < len ? a[i + 1] : Pair{};
    out[IDX] = {x.x + (y.x - x.x) * r, x.y + (y.y - x.y) * r};
}
// Expand the signed anti-periodic rotations once for all 2048 rows.
// Each column becomes the 32x32 B operand of an integer matrix product.
ENTRY rotations(const signed char *c, W *out, int cols) {
    int i = IDX, col = i / 256, j = i % 32, k = i / 32 % 8 * 4;
    if (col >= cols)
        return;
    W word = 0;
#pragma unroll
    for (int h = 0; h < 4; h++) {
        int v = c[col * 32 + ((j - k - h) & 31)];
        word |= W((j < k + h ? -v : v) & 255) << (h * 8);
    }
    out[i] = word;
}
FN W unpack(W x, int bit) { return ((x >> bit) & 15) * 0x00204081u & 0x01010101u; }
ENTRY binaryFold(const W *x, const W *rot, int *part, int cols) {
    int l = threadIdx.x % 32, t = l % 4, g = l / 4, base = blockIdx.x * 64 + threadIdx.x / 32 * 16;
    int s[4][4] = {};
    for (int i = blockIdx.y; i < cols; i += gridDim.y) {
        W u = x[i * 2048 + base + g], v = x[i * 2048 + base + 8 + g];
        if (!__any_sync(~0u, (u | v) != 0))
            continue;
        W a = unpack(u, t * 4), b = unpack(v, t * 4), d = unpack(u, 16 + t * 4),
          e = unpack(v, 16 + t * 4);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            auto p = rot + i * 256 + t * 32 + j * 8 + g;
            int *r = s[j];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3])
                         : "r"(a), "r"(b), "r"(d), "r"(e), "r"(p[0]), "r"(p[128]));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int k = 0; k < 4; k++)
            part[blockIdx.y * H + (base + g + 8 * (k / 2)) * 32 + 8 * j + 2 * t + k % 2] = s[j][k];
}
ENTRY foldFinish(const int *part, S *v, int height, int chunks) {
    S s = 0;
    for (int i = 0; i < chunks; i++)
        s += part[i * height + IDX];
    v[IDX] = s;
}
ENTRY rowTable(const F *row, F *lut) {
    int i = IDX;
    F f{};
#pragma unroll
    for (int j = 0; j < 8; j++)
        if (i & (1 << j))
            f = f + row[i / 256 * 8 + j];
    lut[i] = f;
}
ENTRY binaryRows(const W *x, const F *lut, F *out) {
    int i = IDX;
    out[i] = binaryDot(x, lut, 1, (i / 32) * 65536 + i % 32, 2048);
}
