#pragma once
ENTRY digits(const S *in, int *out, int n, int planes, int bits, int height, int stride) {
    if (IDX >= n)
        return;
    S v = in[IDX];
    int half = 1 << (bits - 1);
    for (int k = 0; k < planes; k++) {
        int d = int((W(v) + half) & (2 * half - 1)) - half;
        int j = IDX * planes + k;
        j = (j / height) * stride + j % height;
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
// Transpose eight complete rings. Each half warp emits a consecutive run
// of ring indices. Size stays below the static shared-memory limit.
FN void saveTile(Pair *tile, Pair *out, int height) {
    __syncthreads();
    int start = blockIdx.x * 512;
    for (int j = threadIdx.x; j < 512; j += 128)
        out[(start / height) * height + (j / 8) * (height / 64) + (start % height) / 64 + j % 8] =
            tile[(j % 8) * 65 + j / 8];
}
ENTRY bridgePairs(const W *bits, const int *z, const F *s, const F *wt, const F *lut, Pair *out, int m,
                  int pitch, int lanes, int fast) {
    __shared__ Pair tile[8 * 65];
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
        tile[j + j / 64] = {x, f};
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
ENTRY openRows(const int *x, const F *row, F *v, int rows, int cols, int wide) {
    int i = IDX, col = i / 64;
    if (col >= cols)
        return;
    F f{};
    Dot d{};
    for (int j = blockIdx.y; j < rows; j += gridDim.y) {
        int a = x[(col * rows + j) * 64 + i % 64];
        if (wide)
            f = f + row[j] * residue(a);
        else
            d.mac(row[j], a);
    }
    v[blockIdx.y * cols * 64 + i] = wide ? f : d.sum();
}
ENTRY mergeRows(const F *parts, F *v, int n, int chunks) {
    if (IDX >= n)
        return;
    F f{};
    for (int j = 0; j < chunks; j++)
        f = f + parts[j * n + IDX];
    v[IDX] = f;
}
// A 64-lane tile consumes one ring. Keep the fold in signed 64-bit
// arithmetic, including the centered B4 residues and alpha products.
template <class C, bool Packed>
__device__ void foldColumns(const int *x, const C *c, S *v, int cols, int h) {
    int i = IDX, j = i % 64;
    S s = 0;
    for (int t = blockIdx.y; t < cols; t += gridDim.y) {
        int a = Packed ? 0 : x[t * h + i];
        U word = Packed ? reinterpret_cast<const U *>(x)[(t * h + i) / 64] : 0;
        int b = Packed ? 0 : x[t * h + (i ^ 32)];
#pragma unroll
        for (int k = 0; k < 64; ++k) {
            int d = int(c[t * 64 + ((j - k) & 63)]);
            int value = Packed ? int((word >> k) & 1) : __shfl_sync(~0u, (j ^ k) & 32 ? b : a, k % 32);
            s += S(k <= j ? d : -d) * value;
        }
    }
    v[blockIdx.y * h + i] = s;
}
ENTRY combineZ(const int *x, const signed char *c, S *v, int cols, int h, int packed) {
    if (packed)
        foldColumns<signed char, true>(x, c, v, cols, h);
    else
        foldColumns<signed char, false>(x, c, v, cols, h);
}
ENTRY combineB4(const int *x, const int *c, S *v, int cols, int h) {
    foldColumns<int, false>(x, c, v, cols, h);
}
ENTRY imageWeights(const signed char *c, const int *polys, const F *w, F *q, int digits, int width) {
    int i = IDX / width, l = IDX % width;
    Dot d{};
#pragma unroll
    for (int k = 0; k < 64; k++) {
        int j = i * 64 + ((k - l) & 63);
        int v = polys ? polys[j] : int(c[j]);
        d.mac(w[(l & ~63) + k], k < l % 64 ? v : -v);
    }
    weights(q + IDX * digits, d.sum(), digits);
}
ENTRY evaluationWeights(const signed char *c, const F *y, const F *coef, const F *columns, F scale, F *q,
                        int n, int span, int digits) {
    int i = IDX;
    if (i >= n)
        return;
    Dot d{};
#pragma unroll
    for (int k = 0; k < 64; k++) {
        int v = c[(i & ~63) + ((k - i) & 63)];
        d.mac(y[k], k < i % 64 ? -v : v);
    }
    F f = scale * (span ? coef[i % span] * columns[i / span] : coef[i]) - d.sum();
    for (int j = 0; j < 3; j++, f = rotate(f))
        weights(q + (3 * i + j) * digits, f, digits);
}
ENTRY bankWeights(const F *w, F *q, int n) {
    if (IDX >= n)
        return;
    F f = w[IDX];
    for (int j = 0; j < 3; j++, f = rotate(f))
        weights(q + (IDX * 3 + j) * 8, f, 8);
}
ENTRY packPairs(const int *x, const F *q, Pair *out, int padded, int pitch, int rows, int h) {
    __shared__ Pair tile[8 * 65];
    for (int j = threadIdx.x; j < 512; j += 128) {
        int i = blockIdx.x * 512 + j, col = i / padded, k = i % padded;
        int v = k < rows ? x[col * pitch + k] : 0;
        tile[j + j / 64] = {{residue(v), 0, 0}, k < h ? q[col * h + k] : F{}};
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
    Round sum{};
    for (int j = IDX; j < len / 2; j += gridDim.x * 128) {
        int i = j / 64 * 128 + j % 64;
        int a = x[i], b = x[i + 64];
        F u = q[i], v = q[i + 64];
        sum = sum + Round{u * residue(a), v * residue(b), (u - v) * residue(S(a) - b)};
    }
    blockSum(sum, out);
}
// During the first two folds the weight table itself holds both fields.
// Each thread owns all the entries it overwrites. The original digits
// remain live for the subsequent row and column openings.
// Use each interpolated pair twice while it is in registers. The
// challenge r belongs to the preceding message. The two child rings
// are disjoint across threads, so the writeback needs no second buffer.
template<bool First>
__device__ void foldedRound(const int *x, F *q, F r, Round *out, int len) {
    Round sum{};
    constexpr int stride = First ? 64 : 128;
    for (int j = IDX; j < len / 2; j += gridDim.x * 128) {
        int i = j / 64 * (4 * stride) + j % 64;
        Pair v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int t = i + k * (2 * stride);
            if (First) {
                int a = x[t], b = x[t + 64];
                v[k] = {F{residue(a), 0, 0} + r * residue(S(b) - a),
                        q[t] + (q[t + 64] - q[t]) * r};
            } else {
                v[k] = {q[t] + (q[t + 128] - q[t]) * r,
                        q[t + 64] + (q[t + 192] - q[t + 64]) * r};
            }
            q[t] = v[k].x;
            q[t + 64] = v[k].y;
        }
        sum = sum + Round{v[0].x * v[0].y, v[1].x * v[1].y,
                          (v[0].x - v[1].x) * (v[0].y - v[1].y)};
    }
    blockSum(sum, out);
}
ENTRY secondRound(const int *x, F *q, F r, Round *out, int len) {
    foldedRound<true>(x, q, r, out, len);
}
ENTRY thirdRound(F *q, F r, Round *out, int len) {
    foldedRound<false>(nullptr, q, r, out, len);
}
// After three ring bits, transpose the remaining pairs into the small
// buffer. All subsequent rounds use the ordinary contiguous layout.
ENTRY ringTranspose(const F *q, Pair *out, F r, int height) {
    __shared__ Pair tile[8 * 65];
    for (int j = threadIdx.x; j < 512; j += 128) {
        int i = blockIdx.x * 4096 + j / 64 * 512 + j % 64;
        F x = q[i], y = q[i + 64];
        tile[j + j / 64] = {x + (q[i + 256] - x) * r, y + (q[i + 320] - y) * r};
    }
    saveTile(tile, out, height / 8);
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
ENTRY foldFinish(const S *part, S *v, int height, int chunks) {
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
    out[i] = binaryDot(x, lut, 2, (i / 64) * 65536 + i % 64, 1024);
}

// For output coordinate j, coefficient i contributes c[j-i] until the
// wrap at i=j+1 and -c[j-i+64] thereafter. Represent the signed value
// plus eight in five bit planes. One warp constructs both halves of each
// plane. The same masks are reused by all 1024 rings in a binary column.
ENTRY binaryMasks(const signed char *c, U *mask) {
    int t = IDX / 32, j = t % 64, lane = IDX % 32;
    c += (t / 64) * 64;
    int lo = 8 + (lane <= j ? c[j - lane] : -c[j - lane + 64]);
    int hi = 8 + (lane + 32 <= j ? c[j - lane - 32] : -c[j - lane + 32]);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        W a = __ballot_sync(~0u, lo & (1 << k));
        W b = __ballot_sync(~0u, hi & (1 << k));
        if (!lane)
            mask[(t / 64 * 5 + k) * 64 + j] = a | (U(b) << 32);
    }
}
ENTRY combineBinary(const U *x, const U *mask, S *v, int cols) {
    int total = 0;
    for (int t = blockIdx.y; t < cols; t += gridDim.y) {
        U word = x[t * 1024 + IDX / 64];
        total -= 8 * __popcll(word);
#pragma unroll
        for (int k = 0; k < 5; ++k)
            total += __popcll(word & mask[(t * 5 + k) * 64 + IDX % 64]) << k;
    }
    v[blockIdx.y * H + IDX] = total;
}

// The recursive Q36 commitment already computed the canonical images.
// Retain those rows until their column challenge is available.
ENTRY combineQ(const S *x, const signed char *c, S *v, int cols) {
    int j = IDX % 64;
    S s = 0;
    for (int t = blockIdx.y; t < cols; t += gridDim.y) {
        S a = x[t * 1280 + IDX], b = x[t * 1280 + (IDX ^ 32)];
#pragma unroll
        for (int k = 0; k < 64; ++k) {
            int d = int(c[t * 64 + ((j - k) & 63)]);
            S value = __shfl_sync(~0u, (j ^ k) & 32 ? b : a, k % 32);
            s += (k <= j ? d : -d) * value;
        }
    }
    v[blockIdx.y * 1280 + IDX] = s;
}
