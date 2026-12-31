// i16 by i32, accumulated exactly. At most 8192 products, each <= 2^46.
extern "C" __global__ void q4_matvec(const short *w, const int *x, long long *out,
                                    U width, U rows) {
    U row = 8 * blockIdx.x + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    long long v = 0;
    for (U j = lane; j < width; j += 32)
        v += (long long)w[row * width + j] * x[j];
#pragma unroll
    for (U j = 16; j; j >>= 1) v += __shfl_down_sync(FULL, v, j);
    if (!lane) out[row] = v;
}

// Flipping the sign bit orders signed logits as unsigned keys. The
// complemented token ID makes a tie go to the lowest index.
extern "C" __global__ void q4_argmax(const U *scores, L *out, U n) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    L key = i < n ? (L(scores[i] ^ 0x80000000u) << 32) | ~i : 0;
#pragma unroll
    for (U j = 16; j; j >>= 1) key = max(key, __shfl_down_sync(FULL, key, j));
    if (!(threadIdx.x & 31)) atomicMax(out, key);
}

extern "C" __global__ void q4_margins(const long long *raw, const unsigned char *shifts,
                                      L *margins, U *invalid, U winner, int score, U n) {
    U j = blockIdx.x * blockDim.x + threadIdx.x;
    U v = j + (j >= winner);
    U shift = v < n ? shifts[v] : 0;
    long long d = 1ll << min(shift, 24u);
    long long limit = (long long)score - (v < winner);
    long long bound = limit * d + (d >> 1) - (d > 1 && limit >= 0);
    // A modular subtraction lets us reject either sign or range overflow.
    L margin = v < n ? L(bound) - L(raw[v]) : 0;
    U bad = __ballot_sync(FULL, shift > 24 || margin >> 63);
    if (bad && !(threadIdx.x & 31)) atomicOr(invalid, bad);
    if (v < n) margins[j] = margin;
}

// Each warp multiplies 16 columns of W by the 32 little-endian byte
// columns of R. The two digit products are unsigned x unsigned and
// signed x unsigned. A split of <= 2048 rows keeps |digit| below 2^27,
// and a reconstructed 32-bit half of a limb strictly below 2^58.
extern "C" __global__ void q4_rw(const short *w, const U *r, L *v, U width,
                                 U rows, U split) {
    __shared__ short tile[32][66];
    __shared__ U challenge[32][9];
    U tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    U first = blockIdx.x * 64, base = 16 * (tid / 32);
    U hi[4][4] = {}, lo[4][4] = {};
    U end = min(rows, (blockIdx.y + 1) * split);
    for (U k = blockIdx.y * split; k < end; k += 32) {
#pragma unroll
        for (U i = 0; i < 16; ++i) {
            U row = tid / 64 + 2 * i, c = tid % 64;
            tile[row][c] = k + row < end && first + c < width
                ? w[(k + row) * width + first + c] : 0;
        }
#pragma unroll
        for (U i = 0; i < 2; ++i) {
            U row = tid / 8 + 16 * i, c = tid % 8;
            challenge[row][c] = k + row < end ? r[(k + row) * 8 + c] : 0;
        }
        __syncthreads();
        U a[2][4] = {};
#pragma unroll
        for (U j = 0; j < 4; ++j) {
#pragma unroll
            for (U b = 0; b < 4; ++b) {
                U x = (unsigned short)tile[t * 4 + (j / 2) * 16 + b][base + g + 8 * (j % 2)];
                a[0][j] |= (x & 255) << (8 * b);
                a[1][j] |= (x >> 8) << (8 * b);
            }
        }
#pragma unroll
        for (U l = 0; l < 4; ++l) {
            U b[2] = {};
#pragma unroll
            for (U j = 0; j < 2; ++j)
#pragma unroll
                for (U h = 0; h < 4; ++h) {
                    U x = challenge[t * 4 + j * 16 + h][2 * l + g / 4];
                    b[j] |= ((x >> (8 * (g % 4))) & 255) << (8 * h);
                }
            imma(lo[l], a[0][0], a[0][1], a[0][2], a[0][3], b[0], b[1]);
            U *d = hi[l];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
                : "r"(a[1][0]),"r"(a[1][1]),"r"(a[1][2]),"r"(a[1][3]),"r"(b[0]),"r"(b[1]));
        }
        __syncthreads();
    }
#pragma unroll
    for (U l = 0; l < 4; ++l)
#pragma unroll
        for (U j = 0; j < 2; ++j) {
            long long a = 0;
#pragma unroll
            for (U b = 0; b < 2; ++b) {
                U i = 2 * j + b;
                long long digit = lo[l][i] + 256ll * int(hi[l][i]);
                a += digit * (1ll << (16 * (t % 2) + 8 * b));
            }
            a += __shfl_down_sync(FULL, a, 1);
            long long upper = __shfl_down_sync(FULL, a, 2);
            U c = first + base + g + 8 * j;
            if (!t && c < width)
                v[(blockIdx.y * width + c) * 4 + l] = signed_dot60(a, upper);
        }
}

extern "C" __global__ void q4_merge(const L *parts, L *out, U width, U splits) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * 4) return;
    L v = out[i];
    for (U p = 0; p < splits; p++) v = splf_reduce(v + parts[p * width * 4 + i]);
    out[i] = v;
}

// Split every product before summing. Even a whole context of signed
// i32 products fits in the two partial sums. Normalize the low half
// before rounding once, including ties below zero.
D int q4_round(long long low, long long high) {
    high += low >> 32;
    long long x = high * 4096 + (((long long)U(low) + 524288 - (high < 0)) >> 20);
    return int(min(2147483647ll, max(-2147483648ll, x)));
}

extern "C" __global__ void q4_scores(const int *data, int *coeff, U n, U delta) {
    U h = blockIdx.y, t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (t >= n) return;
    U d = delta ? 128 : 256;
    U q = delta ? h % 16 : h, k = delta ? q : h / 8;
    U stride = delta ? 6176 : 1024;
    const int *row = data + (delta ? 2048 : 4096) + t * stride;
    long long lo = 0, hi = 0;
    for (U i = lane; i < d; i += 32) {
        long long p = (long long)data[q*d+i] * row[k*d+i];
        lo += U(p);
        hi += p >> 32;
    }
#pragma unroll
    for (U j = 16; j; j >>= 1) {
        lo += __shfl_down_sync(FULL, lo, j);
        hi += __shfl_down_sync(FULL, hi, j);
    }
    if (lane) return;
    int score = q4_round(lo, hi);
    if (delta) {
        long long p = (long long)score * row[6144+h];
        coeff[h*n+t] = q4_round(U(p), p >> 32);
    } else {
        coeff[h*n+t] = int(((long long)score + 8 - (score < 0)) >> 4);
    }
}

// One block per GQA head. Use the graph's exact Exp samples and the
// same integer interpolation, then divide by the unrounded sum.
extern "C" __global__ void q4_softmax(int *scores, U n, const U *lut) {
    __shared__ int peak;
    __shared__ L sum;
    U tid = threadIdx.x;
    int *a = scores + blockIdx.x * n;
    if (!tid) { peak = a[0]; sum = 0; }
    __syncthreads();
    int v = a[0];
    for (U i = tid; i < n; i += blockDim.x) v = max(v,a[i]);
    atomicMax(&peak,v);
    __syncthreads();
    L s = 0;
    for (U i = tid; i < n; i += blockDim.x) {
        U x = U(peak) - U(a[i]), j = x >> 14, f = x & 16383;
        U e = j < 1024 ? U((L(16384-f)*lut[j] + L(f)*lut[j+1] + 8192) >> 14) : 0;
        a[i] = int(e);
        s += e;
    }
    atomicAdd(&sum,s);
    __syncthreads();
    for (U i = tid; i < n; i += blockDim.x) a[i] = int(((L(a[i]) << 20) + sum/2) / sum);
}

extern "C" __global__ void q4_context(const int *data, const int *coeff,
                                      int *out, U n, U delta) {
    U h = blockIdx.x, i = threadIdx.x;
    U stride = delta ? 6176 : 1024;
    U offset = delta ? 4096 + h * 128 : 4608 + (h / 8) * 256;
    long long lo = 0, hi = 0;
    for (U j = 0; j < n; ++j) {
        long long p = (long long)coeff[h*n+j] * data[offset + j*stride + i];
        lo += U(p);
        hi += p >> 32;
    }
    out[h*blockDim.x+i] = q4_round(lo,hi);
}

// Prepend the constant and live wires. The padded destination has a
// multiple of 256 bits per row, even when no hint padding was supplied.
extern "C" __global__ void wide_unpack(const U *src, U *out, U live, U wires, U stride) {
    U id = blockIdx.x * blockDim.x + threadIdx.x;
    U row = id / stride, word = id % stride;
    U pitch = 2 * ((wires - 2 + 63) / 64);
    U x = 0;
    if (row < live && word * 32 < wires) {
        const U *a = src + row * pitch;
        x = (word ? a[word-1] >> 30 : 2u) | (word < pitch ? a[word] << 2 : 0);
        if (wires - word * 32 < 32) x &= (1u << (wires % 32)) - 1;
    }
    out[index32(row,word,stride)] = x;
}

extern "C" __global__ void wide_selectors(const L *w, const U *checks, U *invalid,
                                          U wr, U count, U entries) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    const L *row = w + (i/count) * wr;
    const U *desc = checks + (i%count)*3;
    U first = desc[0], end = first+desc[1], limit = first+desc[2];
    U n = 0, good = 0;
    for (U pos = first; pos < end;) {
        U width = min(end-pos,64-pos%64);
        L x = (row[pos/64] >> (pos%64)) & (~0ull >> (64-width));
        n += __popcll(x);
        if (pos < limit) good += __popcll(x & (~0ull >> (64-min(width,limit-pos))));
        pos += width;
    }
    if (n != 1 || good != 1) atomicOr(invalid,1u);
}
