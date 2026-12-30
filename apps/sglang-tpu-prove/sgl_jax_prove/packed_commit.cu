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

extern "C" __global__ void partial_commit(const unsigned *bits, const Word *key,
                                          const Word *twiddles, Word *partial) {
    __shared__ Word a[256];
    const int t = threadIdx.x;
    const int col = blockIdx.x;
    const int rings = gridDim.y * 64;
    Word sum[2][7] = {};
    for (int r = blockIdx.y * 64; r < (blockIdx.y + 1) * 64; r++) {
        const unsigned *w = bits + (col * rings + r) * 8;
        a[t] = (w[t / 32] >> (t % 32)) & 1;
        a[t + 128] = (w[t / 32 + 4] >> (t % 32)) & 1;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int d = 128 >> k, j = t / d, i = t + j * d;
            const Word u = a[i], v = mul(a[i + d], twiddles[(1 << k) + j]);
            a[i] = reduce(u + v);
            a[i + d] = reduce(u + p - v);
            __syncthreads();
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
