// Packed bit columns, 256 coefficients per ring. One block processes 64
// consecutive rings in one column. The key is already in the NTT basis.
using Word = unsigned long long;
constexpr Word mask = (1ull << 61) - 1, c = 49663, p = (1ull << 61) - c;

__device__ __forceinline__ Word reduce(Word a) {
    return a >= p ? a - p : a;
}

__device__ __forceinline__ Word mul(Word a, Word b) {
    // a*b < 2^122. Split the first fold's product before adding the
    // low 61 bits so no carry is lost in the two-word sum.
    const Word lo = a * b;
    const Word top = (__umul64hi(a, b) << 3) | (lo >> 61);
    const Word y = (lo & mask) + ((top * c) & mask);
    const Word z = (__umul64hi(top, c) << 3) | ((top * c) >> 61);
    const Word v = y + z * c;
    return reduce((v & mask) + (v >> 61) * c);
}

__device__ void transform(const Word *twiddles, Word *a) {
    const int t = threadIdx.x;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int d = 128 >> k, j = t / d, i = t + j * d;
        const Word u = a[i], v = mul(a[i + d], twiddles[(1 << k) + j]);
        a[i] = reduce(u + v);
        a[i + d] = reduce(u + p - v);
        __syncthreads();
    }
}

__device__ void transform_bits(const unsigned *w, const Word *twiddles, Word *a) {
    const int t = threadIdx.x;
    a[t] = (w[t / 32] >> (t % 32)) & 1;
    a[t + 128] = (w[t / 32 + 4] >> (t % 32)) & 1;
    transform(twiddles, a);
}

// Accumulate the same sparse ring fold as the host, in the NTT basis.
// Each block owns a complete output ring throughout the column batch.
extern "C" __global__ void fold_columns(const unsigned *bits, const Word *challenges,
        const Word *twiddles, int columns, Word *out) {
    __shared__ Word a[256];
    const int r = blockIdx.x, t = threadIdx.x;
    Word x = out[256 * r + t], y = out[256 * r + t + 128];
    for (int col = 0; col < columns; col++) {
        transform_bits(bits + (col * gridDim.x + r) * 8, twiddles, a);
        x = reduce(x + mul(a[t], challenges[col * 256 + t]));
        y = reduce(y + mul(a[t + 128], challenges[col * 256 + t + 128]));
    }
    out[256 * r + t] = x;
    out[256 * r + t + 128] = y;
}

// The outer commitment uses the same transform on balanced signed digits.
extern "C" __global__ void partial_commit(const unsigned *bits, const Word *key,
                                          const Word *twiddles, int digits, Word *partial) {
    __shared__ Word a[256];
    const int t = threadIdx.x;
    const int col = blockIdx.x;
    const int rings = gridDim.y * 64;
    Word sum[2][7] = {};
    for (int r = blockIdx.y * 64; r < (blockIdx.y + 1) * 64; r++) {
        if (digits) {
            const short *w = reinterpret_cast<const short *>(bits) + (col * rings + r) * 256;
            a[t] = reduce(p + w[t]);
            a[t + 128] = reduce(p + w[t + 128]);
            transform(twiddles, a);
        } else {
            transform_bits(bits + (col * rings + r) * 8, twiddles, a);
        }
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const int i = t + half * 128;
            const Word v = a[i];
            #pragma unroll
            for (int j = 0; j < 7; j++) {
                const Word x = key[(r * 7 + j) * 256 + i];
                sum[half][j] = reduce(sum[half][j] + mul(x, v));
            }
        }
        // Each thread reloads exactly its own two coefficients next round.
    }
    for (int half = 0; half < 2; half++)
        for (int j = 0; j < 7; j++)
            partial[((col * gridDim.y + blockIdx.y) * 7 + j) * 256 + t + 128 * half] = sum[half][j];
}

extern "C" __global__ void combine_commit(const Word *partial, int tiles, Word *out) {
    const int col = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    Word sum = 0;
    for (int b = 0; b < tiles; b++)
        sum = reduce(sum + partial[(col * tiles + b) * 1792 + i]);
    out[col * 1792 + i] = sum;
}

// Cubic extension used by the masked bitness sumcheck, X^3 = 5.
struct Cubic {
    Word a, b, d;

    __device__ Cubic operator+(Cubic x) const {
        return {reduce(a + x.a), reduce(b + x.b), reduce(d + x.d)};
    }

    __device__ Cubic operator*(Cubic x) const {
        return {
            reduce(mul(a, x.a) + mul(5, reduce(mul(b, x.d) + mul(d, x.b)))),
            reduce(reduce(mul(a, x.b) + mul(b, x.a)) + mul(5, mul(d, x.d))),
            reduce(reduce(mul(a, x.d) + mul(b, x.b)) + mul(d, x.a))
        };
    }

    __device__ Cubic lane(int i) const {
        return {__shfl_sync(~0u, a, i, 16), __shfl_sync(~0u, b, i, 16),
                __shfl_sync(~0u, d, i, 16)};
    }
};

struct Factors {
    Cubic left, right;
};

// Retain the carry of every 64-bit addition. At most 2^34 values
// enter any bin, so the carry times 2^64 mod p fits in one word.
__device__ void accumulate(Word *dst, Word x) {
    if (atomicAdd(dst, x) > ~x) atomicAdd(dst + 1, 1ull);
}

extern "C" __global__ void histogram16(const unsigned short *bits, const Cubic *lo,
        const Cubic *hi, int split, Word start, int n, Word *histogram) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Word j = start + i;
    const Cubic z = lo[j & ((1 << split) - 1)] * hi[j >> split];
    Word *dst = histogram + 6 * bits[i];
    accumulate(dst, z.a);
    accumulate(dst + 2, z.b);
    accumulate(dst + 4, z.d);
}

extern "C" __global__ void histogram_end(const Word *histogram, Word *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Word x = histogram[2 * i];
    out[i] = reduce(reduce((x & mask) + (x >> 61) * c) + histogram[2 * i + 1] * (8 * c));
}

// Each row has 2^s bits. All lanes of a row use the same table of
// subset sums for the low variables, indexed by little-endian nibbles.
__device__ Factors folded(const unsigned char *row, int width, const Factors *table,
                          int lane, int lanes) {
    Factors sum = {};
    for (int t = lane; t < width; t += lanes) {
        unsigned b = row[t];
        Factors x = table[t * 32 + (b & 15)], y = table[t * 32 + 16 + (b >> 4)];
        sum.left = sum.left + x.left + y.left;
        sum.right = sum.right + x.right + y.right;
    }
    return sum;
}

extern "C" __global__ void cross4(const unsigned char *bits, const Cubic *lo, const Cubic *hi,
        int split, const Factors *table, int width, Word start, int groups, Cubic *out) {
    // Sixteen lanes per group, four lanes per row. Broadcast the left
    // and right factors to form all sixteen products, including off-diagonal.
    const int lane = threadIdx.x % 16;
    const int i = lane / 4, j = lane % 4;
    Cubic sum = {};
    for (int g = blockIdx.x * 16 + threadIdx.x / 16; g < ((groups + 1) & ~1); g += gridDim.x * 16) {
        // Keep the whole warp active for shuffles on the last odd group.
        const int index = 4 * (g < groups ? g : 0) + i;
        Factors v = folded(bits + index * width, width, table, j, 4);
        for (int step = 1; step <= 2; step *= 2) {
            v.left = v.left + v.left.lane(lane ^ step);
            v.right = v.right + v.right.lane(lane ^ step);
        }
        if (j == 0) {
            Word k = start + index;
            v.left = v.left * (lo[k & ((1 << split) - 1)] * hi[k >> split]);
        }
        Cubic x = v.left.lane(4 * i);
        Cubic y = v.right.lane(4 * j);
        y.a = reduce(y.a + p - 1);
        if (g < groups) sum = sum + x * y;
    }
    __shared__ Cubic totals[256];
    totals[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x < 16) {
        for (int k = 16; k < 256; k += 16) sum = sum + totals[k + lane];
        out[16 * blockIdx.x + lane] = sum;
    }
}

extern "C" __global__ void combine_cross(const Cubic *partial, int blocks, Cubic *out) {
    const int i = threadIdx.x;
    Cubic sum = {};
    for (int k = 0; k < blocks; k++) sum = sum + partial[16 * k + i];
    out[i] = sum;
}

extern "C" __global__ void bitness_tail(const unsigned char *bits, const Cubic *lo, const Cubic *hi,
        int split, const Factors *table, Word start, Factors *out) {
    __shared__ Factors v[256];
    const int t = threadIdx.x;
    v[t] = folded(bits + blockIdx.x * 8192, 8192, table, t, 256);
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) {
            v[t].left = v[t].left + v[t + stride].left;
            v[t].right = v[t].right + v[t + stride].right;
        }
        __syncthreads();
    }
    if (!t) {
        Word k = start + blockIdx.x;
        v[0].left = v[0].left * (lo[k & ((1 << split) - 1)] * hi[k >> split]);
        v[0].right.a = reduce(v[0].right.a + p - 1);
        out[blockIdx.x] = v[0];
    }
}
