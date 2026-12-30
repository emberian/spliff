#pragma once
// Both applications use the same extension representation at the cap.
// A warp converts 64 signed coefficients to eight slots. Each slot is
// expressed in the common basis Y^8 = omega, including the twist.
namespace capgpu {
ENTRY capForward(const S *data, U *dst, int rings) {
    int r = IDX / 32, lane = IDX % 32;
    if (r >= rings)
        return;
    int j = r * 64 + lane;
    S x = data[j], y = data[j + 32];
    U a = x < 0 ? Q + x : x, b = y < 0 ? Q + y : y;
    partialQ<false>(a, b);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int s = lane / 8 + 4 * h;
        int e = (lane % 8) * (1 + 2 * (__brev(s) >> 29));
        dst[r * 64 + 8 * s + (e & 7)] = productQ(h ? b : a, qRoots[e >> 3]);
    }
}
// Dot products in the extension field. Reduce the low and high halves
// of the polynomial convolution separately, then multiply by omega.
struct Acc {
    U lo, hi;
    FN void mac(U a, U b) {
        U z = a * b;
        lo += z;
        hi += __umul64hi(a, b) + (lo < z);
    }
    FN U value() const { return reduceQ((lo & maskQ) + 303 * ((lo >> 36) | (hi << 28))); }
};
FN U join(Acc lo, Acc hi) {
    U a = lo.value() + productQ(hi.value(), qRoots[1]);
    return min(a, a - Q);
}
ENTRY capMac(const U *data, const U *key, U *out, int n, int rank, int chunks, int pitch) {
    int job = blockIdx.x / chunks;
    int i = threadIdx.x % 64, k = job % rank, col = job / rank;
    Acc lo{}, hi{};
    for (int r = 4 * (blockIdx.x % chunks) + threadIdx.x / 64; r < n; r += 4 * chunks) {
        auto x = data + (col * n + r) * 64 + (i & 56);
        auto y = key + (k * pitch + r) * 64 + (i & 56);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            U a = x[j], b = y[(i - j) & 7];
            if (j <= (i & 7))
                lo.mac(a, b);
            else
                hi.mac(a, b);
        }
    }
    __shared__ U tmp[256];
    tmp[threadIdx.x] = join(lo, hi);
    __syncthreads();
    if (threadIdx.x < 64)
        out[blockIdx.x * 64 + i] = reduceQ(tmp[i] + tmp[64 + i] + tmp[128 + i] + tmp[192 + i]);
}

// A prefix may contain thousands of rings but only six output rows.
// Give each stripe a block, then reduce canonical residues in one pass.
ENTRY capSum(const U *parts, U *out, int chunks, int count) {
    if (IDX >= count)
        return;
    U sum = 0;
    for (int j = 0; j < chunks; ++j)
        sum += parts[((IDX / 64) * chunks + j) * 64 + IDX % 64];
    out[IDX] = reduceQ(sum);
}

// Short polynomial convolution over the integers, with the sign
// change at X^64 = -1. The cap validates each ring norm separately.
ENTRY capFold(const S *w, const signed char *c, S *z, int n, int m) {
    int i = IDX, j = i % 64;
    if (i >= n * 64)
        return;
    S y = 0;
    for (int col = 0; col < m; col++) {
        auto x = w + col * n * 64;
        S a = x[i], b = x[i ^ 32];
#pragma unroll
        for (int k = 0; k < 64; k++) {
            S v = __shfl_sync(~0u, (j ^ k) & 32 ? b : a, k & 31);
            int d = c[col * 64 + ((j - k) & 63)];
            y += v * (j < k ? -d : d);
        }
    }
    z[i] = y;
}
} // namespace capgpu

namespace capgpu {
FN U plusQ(U a, U b) { return min(a + b, a + b - Q); }
FN U minusQ(U a, U b) { return min(a - b, a + Q - b); }
FN void mac(Acc &lo, Acc &hi, const U *a, const U *b, int lane) {
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (k <= lane)
            lo.mac(a[k], b[lane - k]);
        else
            hi.mac(a[k], b[8 + lane - k]);
    }
}
ENTRY capProject(const U *keys, const U *alpha, U *out, int n, int rank, int pitch) {
    int i = IDX;
    if (i >= 64 * n)
        return;
    Acc lo{}, hi{};
    for (int k = 0; k < rank; k++)
        mac(lo, hi, keys + k * pitch * 64 + (i & ~7), alpha + k * 64 + (i & 56), i % 8);
    out[i] = join(lo, hi);
}
// Each group of eight lanes owns a K0 element. The dual transform is
// the transposed inverse NTT followed by the inverse basis scaling.
ENTRY capDual(const U *weights, const U *params, U *dual, int digits, int rings) {
    int r = IDX / 32, k = IDX % 32;
    if (r >= rings)
        return;
    U sums[5][2] = {};
    if (r * 64 < digits) {
#pragma unroll
        for (int j = 0; j < 2; j++)
            for (int c = 0; c < 3; c++) {
                U a = weights[3 * (r * 64 + k + 32 * j) + c];
                for (int h = 0; h < 11; h++, a >>= 6)
#pragma unroll
                    for (int rep = 0; rep < 5; rep++)
                        sums[rep][j] += (a & 63) * params[33 * rep + c * 11 + h];
            }
    } else {
        for (int rep = 0; rep < 5; rep++)
            for (int j = 0; j < 2; j++)
                sums[rep][j] = params[165 + rep * 192 + r * 64 - digits + k + j * 32];
    }
    for (int rep = 0; rep < 5; rep++) {
        U a = reduceQ(sums[rep][0]), b = reduceQ(sums[rep][1]);
#pragma unroll
        for (int d = 32; d >= 8; d /= 2) {
            if (d < 32) {
                U u = __shfl_xor_sync(~0u, k & d ? a : b, d);
                if (k & d)
                    a = u;
                else
                    b = u;
            }
            int e = d == 32 ? 4 : d == 16 ? 2 + (k >> 4) * 4 : 1 + (k >> 3) * 2;
            b = productQ(b, qRoots[16 - e]);
            U t = minusQ(a, b);
            a = plusQ(a, b);
            b = t;
            if (d < 32) {
                U u = __shfl_xor_sync(~0u, k & d ? a : b, d);
                if (k & d)
                    a = u;
                else
                    b = u;
            }
        }
        for (int h = 0; h < 2; h++) {
            int s = k / 8 + 4 * h;
            int e = (k % 8) * (1 + 2 * (__brev(s) >> 29));
            U factor = productQ(Q - (Q - 1) / 8, qRoots[(16 - (e + 7) / 8) & 15]);
            dual[(rep * rings + r) * 64 + s * 8 + ((-e) & 7)] = productQ(h ? b : a, factor);
        }
    }
}
// Each thread returns one coefficient of a partial sum. Accumulate
// at most 32 slots before reducing the 128-bit products.
FN U groupSum(U v, U *sm) {
    int i = threadIdx.x;
    sm[i] = v;
    __syncthreads();
    U a = 0;
    if (i < 8) {
#pragma unroll
        for (int j = 0; j < 256; j += 8)
            a += sm[i + j];
    }
    __syncthreads();
    return reduceQ(a);
}
ENTRY capLiftDot(const U *dual, const U *row, U *out, int rings) {
    __shared__ U sm[256];
    int i = IDX, t = threadIdx.x;
    for (int j = 0; j < 5; j++) {
        Acc lo{}, hi{};
        if (i < rings * 64)
            mac(lo, hi, dual + j * rings * 64 + (i & ~7), row + (i & ~7), i % 8);
        U x = groupSum(join(lo, hi), sm);
        if (t < 8)
            out[blockIdx.x * 40 + j * 8 + t] = x;
    }
}
ENTRY capMerge(const U *dual, const U *mu, const U *q, U *out, int rings) {
    int i = IDX;
    if (i >= rings * 64)
        return;
    Acc lo{}, hi{};
    for (int j = 0; j < 5; j++)
        mac(lo, hi, dual + j * rings * 64 + (i & ~7), mu + 8 * j, i % 8);
    out[i] = plusQ(q[i], join(lo, hi));
}
ENTRY capRound(const U *p, const U *q, U *out, int len) {
    __shared__ U sm[256];
    int i = IDX / 8 * 16, k = IDX % 8;
    Acc x{}, y{}, a{}, b{};
    for (; i < 8 * len; i += gridDim.x * 512) {
        mac(x, y, p + i, q + i, k);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int l = (k - j) & 7;
            U v = minusQ(p[i + 8 + j], p[i + j]), w = minusQ(q[i + 8 + l], q[i + l]);
            if (j <= k)
                a.mac(v, w);
            else
                b.mac(v, w);
        }
    }
    U at = groupSum(join(x, y), sm), lead = groupSum(join(a, b), sm);
    if (threadIdx.x < 8) {
        out[blockIdx.x * 16 + k] = at;
        out[blockIdx.x * 16 + 8 + k] = lead;
    }
}
struct Ext {
    U c[8];
};
ENTRY capInterpolate(const U *p, const U *q, U *pp, U *qq, Ext r, int len) {
    int i = IDX / 8 * 16, k = IDX % 8;
    if (i >= len * 8)
        return;
#pragma unroll
    for (int z = 0; z < 2; z++) {
        auto src = (z ? q : p) + i;
        Acc lo{}, hi{};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            U d = minusQ(src[8 + j], src[j]);
            if (j <= k)
                lo.mac(d, r.c[k - j]);
            else
                hi.mac(d, r.c[8 + k - j]);
        }
        (z ? qq : pp)[IDX] = plusQ(src[k], join(lo, hi));
    }
}
} // namespace capgpu

namespace capgpu {
// Convert the two slot-major tables to the padded row-first order of
// sumcheck. Each thread copies one K0 element, including zero columns.
ENTRY capPack(const Ext *x, const Ext *y, Ext *p, Ext *q, int width, int height,
              int h, int n, int m, int rings) {
    int i = IDX;
    if (i >= width)
        return;
    int col = i / (8 * height), slot = i / height % 8, r = i % height;
    int a = (col * n + r) * 8 + slot, b = (col * h + r) * 8 + slot;
    p[i] = col < m && r < h ? x[a] : Ext{};
    q[i] = r < h && col * h + r < rings ? y[b] : Ext{};
}
} // namespace capgpu

namespace capgpu {
// Expand the p61 coefficients only once. The high bit of a descriptor
// signals a blind ring. Other rings select two or three base-85 digits.
// One block reduces 256 terms, each bounded by 42*63 in magnitude.
ENTRY capWeights(const U *src, const int4 *layout, const S *x, U *w, int *parts, int digits) {
    __shared__ int partial[8][33];
    int t = threadIdx.x, i = IDX;
    int4 desc = i < digits ? layout[i / 64] : make_int4(-1, 0, 0, 0);
    bool live = desc.x >= 0;
    int index = desc.y + (i & 63);
    int j = desc.x + (desc.z == 2 ? index / 2 : index / 3);
    int d = index - (j - desc.x) * desc.z;
    int digit = live ? int(x[i]) : 0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        U a = live ? mul(src[3 * j + c], d == 0 ? 1 : d == 1 ? 85 : 7225) : 0;
        if (i < digits)
            w[3 * i + c] = a;
#pragma unroll
        for (int k = 0; k < 11; ++k, a >>= 6) {
            int v = __reduce_add_sync(~0u, int(a & 63) * digit);
            if (t % 32 == 0)
                partial[t / 32][11 * c + k] = v;
        }
    }
    __syncthreads();
    if (t < 33) {
        int v = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            v += partial[k][t];
        parts[blockIdx.x * 33 + t] = v;
    }
}
// Split a signed dot into low + high * 2^61 by carrying up the eleven
// radix-64 limbs. Since 2^61 = P+1, low+high is the remaining dividend.
// Match truncation toward zero even for an inconsistent witness.
ENTRY capTotals(const int *parts, S *aux, int blocks, F target, W *error) {
    __shared__ S sums[33];
    int t = threadIdx.x;
    if (t < 192)
        aux[t] = 0;
    if (t < 33) {
        S sum = 0;
        for (int j = 0; j < blocks; ++j)
            sum += parts[33 * j + t];
        sums[t] = sum;
    }
    __syncthreads();
    if (t >= 3)
        return;
    U goal = t == 0 ? target.a : t == 1 ? target.b : target.c;
    S high = 0, low = 0;
    for (int i = 0; i < 11; ++i) {
        high += sums[11 * t + i] - S((goal >> (6 * i)) & 63);
        low |= (high & (i == 10 ? 1 : 63)) << (6 * i);
        high >>= i == 10 ? 1 : 6;
    }
    S rem = low + high;
    S quotient = high + (rem >= S(P)) - (rem < 0);
    if (quotient < 0 && rem != 0 && rem != S(P))
        ++quotient;
    S carry = 0;
    for (int i = 0; i < 11; ++i) {
        S z = i ? carry : quotient;
        auto dst = aux + 5 * (t * 11 + i);
        dst[4] = z / 4000000;
        z %= 4000000;
        for (int k = 0; k < 4; ++k) {
            S d = ((z % 85 + 127) % 85) - 42;
            dst[k] = d;
            z = (z - d) / 85;
        }
        if (z || dst[4] < -42 || dst[4] > 42)
            atomicOr(error, 1u);
        carry = (sums[11 * t + i] - S((goal >> (6 * i)) & 63) -
                 S((P >> (6 * i)) & 63) * quotient + carry) / 64;
    }
}
// Pitched signed bytes in the tensor prover, dense shorts in the VM.
// The tensor grid stores each signed byte in an int.
ENTRY capDigits(const void *grid, S *dst, int count, int planes, int height, int pitch, W *error) {
    int i = IDX;
    if (i >= count)
        return;
    int a = planes == 3 ? int(static_cast<const short *>(grid)[i])
                        : static_cast<const int *>(grid)[i / height * pitch + i % height];
    for (int k = 0; k < planes; ++k) {
        int d = ((a % 85 + 127) % 85) - 42;
        dst[planes * i + k] = d;
        a = (a - d) / 85;
    }
    if (a)
        atomicOr(error, 1u);
}
// The first hop appends a blind ring to every column. Its input
// digits and carries are already on the device in unpadded order.
ENTRY capPad(const S *source, const S *tail, S *dst, int digits, int n, int size) {
    int i = IDX;
    if (i >= size)
        return;
    int j = i / (n * 64), k = i % (n * 64);
    int r = i - 64 * j;
    dst[i] = k >= (n - 1) * 64 ? tail[5 * 64 + 64 * j + i % 64]
           : r < digits ? source[r] : r < digits + 5 * 64 ? tail[r - digits] : 0;
}
ENTRY capLiftSum(const U *parts, U *out, int groups) {
    if (threadIdx.x >= 40)
        return;
    U sum = 0;
    for (int j = 0; j < groups; ++j)
        sum += parts[j * 40 + threadIdx.x];
    out[threadIdx.x] = reduceQ(sum);
}
} // namespace capgpu
