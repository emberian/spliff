// All ranges are private. The driver supplies validated section lengths.
// A page is either raw or an independent LZ4 block.
using W = unsigned;
using U = unsigned long long;
using Byte = unsigned char;
#define ENTRY extern "C" __global__ void
#define FN __device__ __forceinline__
#define IDX int(blockIdx.x * blockDim.x + threadIdx.x)
#include "binary_tiles.cuh"
#include "constants.cuh"

ENTRY inflate(const Byte *src, Byte *dst, const uint4 *pages, W *bad) {
    uint4 page = pages[blockIdx.x];
    const Byte *s = src + page.x, *end = s + page.y;
    Byte *d = dst + page.z;
    W lane = threadIdx.x;
    if (page.y == page.w) {
        for (W i = lane; i < page.w; i += 32)
            d[i] = s[i];
        return;
    }
    W n = 0;
    while (s < end) {
        W token = *s++, len = token >> 4;
        if (len == 15) {
            W extra;
            do {
                if (s >= end)
                    goto fail;
                extra = *s++;
                len += extra;
            } while (extra == 255);
        }
        if (len > page.w - n || len > end - s)
            goto fail;
        for (W j = lane; j < len; j += 32)
            d[n + j] = s[j];
        __syncwarp();
        n += len;
        s += len;
        if (s == end && n == page.w)
            return;
        if (end - s < 2)
            goto fail;
        W offset = s[0] + 256 * s[1];
        s += 2;
        if (!offset || offset > n)
            goto fail;
        len = (token & 15) + 4;
        if (len == 19) {
            W extra;
            do {
                if (s >= end)
                    goto fail;
                extra = *s++;
                len += extra;
            } while (extra == 255);
        }
        if (len > page.w - n)
            goto fail;
        for (W j = lane; j < len; j += 32)
            d[n + j] = d[n - offset + (j < offset ? j : j % offset)];
        __syncwarp();
        n += len;
    }
fail:
    atomicOr(bad, 1u);
}

FN W rot(W x, int b) { return __funnelshift_r(x, x, b); }
FN W majority3(W x, W y, W z) {
    W t;
    asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(t) : "r"(x), "r"(y), "r"(z));
    return t;
}
// Each warp writes 32 adjacent words in one operation. Addition stores the high bit and the virtual low bit
// of x + y + carry_in. XOR uses the same gate with carry_in zero.
struct Planes {
    W *w, *v;
    FN void put(W x, W y) {
        *w = x;
        *v = y;
        w += 32;
        v += 32;
    }
    FN void input(W x) { put(x, x); }
    FN W add(W a, W b) {
        W z = a + b;
        put(majority3(a, b, ~z), z);
        return z;
    }
    FN W xr(W a, W b) {
        put(a & b, a ^ b);
        return a ^ b;
    }
};
FN Planes tile(W *w, W *v, int width, int i) {
    int base = (i & ~31) * width + (i & 31);
    return {w + base, v + base};
}

__device__ __constant__ W iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
// Within a warp lane b stores bit b of all 32 words. A five-step
// generate/propagate scan computes every carry in parallel. Rotation
// permutes warp lanes and never exchanges bits between records.
FN W transpose32(W x) {
    int t = threadIdx.x & 31;
#pragma unroll
    for (int j = 1; j <= 16; j *= 2) {
        W v = __shfl_xor_sync(~0u, x, j);
        W mask = ~0u / ((1u << j) + 1);
        x = (t & j) ? ((x & ~mask) | ((v >> j) & mask)) : ((x & mask) | ((v & mask) << j));
    }
    return x;
}
FN W slice_add(Planes &p, W a, W b) {
    int lane = threadIdx.x & 31;
    W lo = a ^ b, g = a & b, prop = lo;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        W prev = __shfl_up_sync(~0u, g, delta);
        W below = __shfl_up_sync(~0u, prop, delta);
        if (lane >= delta) {
            g |= prop & prev;
            prop &= below;
        }
    }
    W carry = __shfl_up_sync(~0u, g, 1);
    if (!lane)
        carry = 0;
    W sum = lo ^ carry;
    p.put(majority3(a, b, carry), sum);
    return sum;
}
FN W slice_rot(W x, int bits) { return __shfl_sync(~0u, x, (threadIdx.x + bits) & 31); }
template <bool trace> FN void blake(W *s, const W *msg, Planes p) {
#pragma unroll 1
    for (int r = 0; r < 7; r++) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            int j = k & 3, t = k / 4;
            W &a = s[j], &b = s[4 + ((j + t) & 3)], &c = s[8 + ((j + 2 * t) & 3)],
              &d = s[12 + ((j + 3 * t) & 3)];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                W x = msg[schedule[r][2 * k + h] * (trace ? 128 : 1)];
                if (trace) {
                    a = slice_add(p, slice_add(p, a, b), x);
                    d = slice_rot(p.xr(d, a), h ? 8 : 16);
                    c = slice_add(p, c, d);
                    b = slice_rot(p.xr(b, c), h ? 7 : 12);
                } else {
                    a += b + x;
                    d = rot(d ^ a, h ? 8 : 16);
                    c += d;
                    b = rot(b ^ c, h ? 7 : 12);
                }
            }
        }
    }
}
FN void init(W *s, W ctrl) {
#pragma unroll
    for (int j = 0; j < 4; j++)
        s[8 + j] = iv[j];
    s[12] = ctrl & 0xfffff;
    s[13] = 0;
    s[14] = (ctrl >> 20) & 127;
    s[15] = ctrl >> 27;
}
// At most 16 consecutive CV-dependent calls per thread. This prepass
// supplies the private CVs without transferring them over PCIe.
ENTRY chains(const W *msg, const W *ctrl, const W *jobs, W *cv, int n, int records, W *bad) {
    int i = IDX;
    if (i >= n)
        return;
    const W *q = jobs + 10 * i;
    if (!q[1] || q[1] > 16 || q[0] > records - q[1]) {
        atomicOr(bad, 2u);
        return;
    }
    W s[16], any = 0;
    for (int k = 0; k < 8; k++)
        any |= q[k + 2];
    for (int k = 0; k < 8; k++)
        s[k] = any ? q[k + 2] : iv[k];
    for (int j = 0; j < q[1]; j++) {
        int pos = q[0] + j;
        for (int k = 0; k < 8; k++)
            cv[pos * 8 + k] = s[k];
        if (j + 1 == q[1])
            break;
        init(s, ctrl[pos]);
        blake<false>(s, msg + 16 * pos, {});
        for (int k = 0; k < 8; k++)
            s[k] ^= s[k + 8];
    }
}
ENTRY b3trace(const W *msg, const W *ctrl, const W *cv, W *out, W *w, W *v, int base, int n) {
    int i = IDX, r = i + base;
    if ((i & ~31) >= n)
        return;
    __shared__ W messages[16 * 128];
    auto p = tile(w, v, 592, i);
    W s[16];
    for (int k = 0; k < 8; k++)
        s[k] = i < n ? cv[r * 8 + k] : 0;
    init(s, i < n ? ctrl[r] : 0);
#pragma unroll
    for (int k = 0; k < 16; k++) {
        s[k] = transpose32(i < n ? s[k] : 0);
        p.input(s[k]);
    }
#pragma unroll
    for (int k = 0; k < 16; k++) {
        W x = transpose32(i < n ? msg[r * 16 + k] : 0);
        messages[128 * k + threadIdx.x] = x;
        p.input(x);
    }
    blake<true>(s, messages + threadIdx.x, p);
#pragma unroll
    for (int k = 0; k < 16; k++) {
        W x = transpose32(s[k]);
        if (i < n)
            out[16 * r + k] = x;
    }
}
ENTRY shatrace(const W *in, W *out, W *w, W *v, int base, int n) {
    int i = IDX, r = i + base;
    if (i >= n)
        return;
    const W *q = in + 24 * r;
    auto p = tile(w, v, 672, i);
    W a[16], s[8];
    for (int k = 0; k < 24; k++)
        p.input(q[k]);
    for (int k = 0; k < 8; k++)
        s[k] = q[k];
    for (int k = 0; k < 16; k++)
        a[k] = q[8 + k];
#pragma unroll 1
    for (int j = 0; j < 64; j++) {
        W x = s[0], b = s[1], c = s[2], e = s[4], f = s[5], g = s[6];
        if (j >= 16) {
            W l = a[(j + 1) & 15], h = a[(j + 14) & 15];
            a[j & 15] += a[(j + 9) & 15] + (rot(l, 7) ^ rot(l, 18) ^ (l >> 3)) +
                         (rot(h, 17) ^ rot(h, 19) ^ (h >> 10));
        }
        W t1 = p.add(s[7], rot(e, 6) ^ rot(e, 11) ^ rot(e, 25));
        t1 = p.add(t1, (e & f) ^ (~e & g));
        t1 = p.add(t1, sha_k[j]);
        t1 = p.add(t1, a[j & 15]);
        W t2 = p.add(rot(x, 2) ^ rot(x, 13) ^ rot(x, 22), majority3(x, b, c));
        for (int k = 7; k > 0; k--)
            s[k] = s[k - 1];
        s[4] = p.add(s[4], t1);
        s[0] = p.add(t1, t2);
        p.input(a[j & 15]);
        p.input(s[0]);
        p.input(s[4]);
    }
    for (int k = 0; k < 8; k++)
        out[8 * r + k] = p.add(s[k], q[k]);
}

FN W unplane(const Byte *q, int n, int row, int off) {
    W v = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        v |= W(q[(off + j) * n + row]) << (8 * j);
    return v;
}
ENTRY runtrace(const Byte *in, int count, W *w, W *v, int base, int n, W *bad, U *steps) {
    int i = IDX;
    if (i >= n)
        return;
    auto p = tile(w, v, 6, i);
    W r[5];
    for (int k = 0; k < 5; k++) {
        r[k] = unplane(in, count, base + i, k * 4);
        p.input(r[k]);
    }
    W len = r[0] >> 21, pc = r[1], next = r[2], meter = r[3] & 0x1fffff, op = r[4] & 255;
    W start = r[0] & 0x1fffff;
    W fall = pc + 1 + (op == 0x18);
    bool jump = (op & 7) == 5 || (op & 7) == 6;
    if (!len || pc + 1 < start + len || pc + 1 > start + 2 * len || pc > 0x1fffff || next > 0x1fffff ||
        r[3] >> 22 || r[4] >> 24 || meter + len > 0x1fffff ||
        (!(r[3] >> 21) && op != 0x85 && op != 0x8d && op != 0x95 && !(op != 5 && next == fall) &&
         !(jump && next == fall + short(r[4] >> 8))))
        atomicOr(bad, 4u);
    p.input((pc + 1 - start - len) | (W(next != fall) << 16));
    atomicAdd(steps, U(len));
}
ENTRY memtrace(const Byte *in, int count, W *w, W *v, int base, int n, W *bad, U *events, uint4 *decoded) {
    int first = IDX * 256;
    if (first >= n)
        return;
    W last[5] = {}, words = 0;
    for (int i = first; i < min(first + 256, n); i++) {
        W row = i + base;
        auto p = tile(w, v, 4, i);
        W d = unplane(in, count, row, 0), tag = unplane(in, count, row, 4);
        W region = tag & 255, op = tag >> 8;
        if (region > 4 || op > 255 || (op && region <= 1 && (op & 7) != 1)) {
            atomicOr(bad, 8u);
            return;
        }
        W addr = last[region] += d;
        if (op) {
            int len = (0x8124u >> (4 * ((op >> 3) & 3))) & 15;
            words += 1 + ((addr & 7) + len > 8);
        } else
            addr = 0;
        p.input(addr);
        p.input(tag);
        W low = unplane(in, count, row, 8), high = unplane(in, count, row, 12);
        p.input(low);
        p.input(high);
        decoded[row] = make_uint4(addr, tag, low, high);
    }
    atomicAdd(events, U(words));
}

__device__ __constant__ U modulus[6] = {0xb9feffffffffaaabull, 0x1eabfffeb153ffffull,
                                        0x6730d2a0f6b0f624ull, 0x64774b84f38512bfull,
                                        0x4b1ba7b6434bacd7ull, 0x1a0111ea397fe69aull};
FN int limb(const U *x, int k) { return (x[k / 4] >> (16 * (k & 3))) & 65535; }
ENTRY multrace(const U *src, W *w, W *v, int base, int n, W *bad) {
    int i = IDX;
    if (i >= n)
        return;
    auto p = tile(w, v, 96, i);
    auto q = src + 24 * (base + i);
    for (int k = 0; k < 24; k++) {
        p.input(W(q[k]));
        p.input(W(q[k] >> 32));
    }
    long long carry = 0;
    bool ok = true;
    for (int k = 0; k < 47; k++) {
        long long a = carry - (k < 24 ? limb(q + 18, k) : 0);
        for (int j = max(0, k - 23); j <= min(k, 23); j++)
            a += 1ll * limb(q, j) * limb(q + 6, k - j) - 1ll * limb(q + 12, j) * limb(modulus, k - j);
        carry = a >> 16;
        ok &= !(a & 65535) && carry >= -(1 << 21) && carry < (1 << 21);
        p.input(W(carry + (1 << 21)));
    }
    int cmp = 0;
    for (int j = 5; j >= 0 && !cmp; j--)
        cmp = (q[j + 18] > modulus[j]) - (q[j + 18] < modulus[j]);
    p.input(W(cmp < 0));
    if (!ok || carry || cmp >= 0)
        atomicOr(bad, 16u);
}

// Reconstruct all 32 XOF outputs of each nonempty account side.
ENTRY lattice(const W *roots, const W *states, const W *cv, W *w, W *v, int base, int n, int count, W *bad,
              int *delta) {
    int i = IDX;
    if (i >= n)
        return;
    auto p = tile(w, v, 2, i);
    W r = base + i, k = r % 512, word = k % 16;
    for (int side = 0; side < 2; side++) {
        W j = roots[(r / 512) * 2 + side], x = 0;
        if (j != ~0u) {
            if (j > count - 32) {
                atomicOr(bad, 32u);
                return;
            }
            j += k / 16;
            x = states[j * 16 + word] ^ (word < 8 ? states[j * 16 + word + 8] : cv[j * 8 + word - 8]);
        }
        p.input(x);
        int sign = side ? 1 : -1;
        atomicAdd(delta + 2 * k, sign * int(x & 65535));
        atomicAdd(delta + 2 * k + 1, sign * int(x >> 16));
    }
}
ENTRY records(const W *src, W *w, W *v, int base, int n, int kind, int width, W *bad) {
    int i = IDX;
    if (i >= n)
        return;
    auto p = tile(w, v, width, i);
    if (kind == 13) {
        W x = ((const Byte *)src)[i + base];
        if (((x & 8) && !(x & 4)) || ((x & 32) && !(x & 16)))
            atomicOr(bad, 64u);
        p.input(x);
        return;
    }
    auto q = src + (base + i) * width;
    for (int j = 0; j < width; j++)
        p.input(q[j]);
    if (kind == 10) {
        for (int j = 0; j < 10; j++)
            if (q[j] != src[((base + i) ^ 1) * width + j])
                atomicOr(bad, 128u);
    } else if (kind == 11) {
        if (U(q[0]) + q[1] != q[2])
            atomicOr(bad, 256u);
    } else if (kind == 9) {
        auto f = (const U *)q;
        if ((f[3] & 4) ? (f[1] > f[0] || f[0] - f[1] != f[2]) : ((f[3] & 1) && f[0] != f[2]))
            atomicOr(bad, 512u);
    }
}

constexpr int words = 256 * 2048;
ENTRY grambatch(const W *v, W *g, int panels) {
    int b = blockIdx.x / 2;
    // The included implementation takes blockIdx.x as the row tile.
    // Stage.py supplies a panel-local row index and z interleaving.
    binary_tiles::product<true>(v + b * words, v + b * words, g + b * 65536, 2048, 256);
}
ENTRY binbatch(const W *w, const W *j, int *y) {
    int b = blockIdx.x / 2;
    binary_tiles::product<false>(w + b * words, j, (W *)(y + b * 65536), 2048, 256);
}
// Each panel has 120 positive and 120 negative signs, so every coefficient
// fits signed INT8. Each warp transposes 32 columns of 32 bits at a time.
ENTRY foldbatch(const W *w, const int *alpha, signed char *z) {
    // Coalesced loads across consecutive words. Pad the transpose by
    // one bank so the column reads also have no bank conflicts.
    __shared__ W block[32][33];
    int b = blockIdx.y, t = threadIdx.x & 31, u = threadIdx.x / 32, word = blockIdx.x * 32;
    int total[4] = {};
    for (int k = 0; k < 256; k += 32) {
        int a = alpha[b * 256 + k + t];
        W pos = __ballot_sync(~0u, a > 0), neg = __ballot_sync(~0u, a < 0);
#pragma unroll
        for (int r = u; r < 32; r += 8)
            block[r][t] = w[b * words + (k + r) * 2048 + word + t];
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 4; h++) {
            W x = transpose32(block[t][u + 8 * h]);
            total[h] += __popc(x & pos) - __popc(x & neg);
        }
        __syncthreads();
    }
    for (int h = 0; h < 4; h++)
        z[b * 65536 + (word + u + 8 * h) * 32 + t] = total[h];
}
// Compare the actual folded norm to alpha^T G alpha. Also check the
// Bin1 adjoint against the corresponding projection of the signed fold.
ENTRY checks(const W *g, int *y, const int *alpha, const signed char *z, W *bad, U *norms) {
    int b = blockIdx.x, t = threadIdx.x;
    __shared__ long long a[256], d[256];
    long long row = 0, direct = 0;
    for (int k = 0; k < 256; k++) {
        int ix = t / 128 > k / 128 ? k * 256 + t : t * 256 + k;
        row += int(g[b * 65536 + ix]) * alpha[b * 256 + k];
        int h = z[b * 65536 + t + 256 * k];
        direct += h * h;
    }
    a[t] = row * alpha[b * 256 + t];
    d[t] = direct;
    __syncthreads();
    for (int j = 128; j; j /= 2) {
        if (t < j) {
            a[t] += a[t + j];
            d[t] += d[t + j];
        }
        __syncthreads();
    }
    if (!t) {
        if (a[0] != d[0])
            atomicOr(bad, 1024u);
        norms[b] = d[0];
    }
    if (!y)
        return;
    int target = 0;
    for (int k = 0; k < 256; k++)
        target += y[b * 65536 + 256 * k + t] * alpha[b * 256 + k];
    // All projections are checked in a separate kernel to keep the CTA small.
    y[b * 65536 + 256 * 255 + t] = target;
}
// Check every Bin1 output against the signed panel fold. A warp
// covers sixteen panels and eight projections, splitting K into
// 128 independent groups. Both operands are signed INT8.
FN W unpack4(W x) { return ((x & 15) * 0x00204081u) & 0x01010101u; }
FN W signs4(W a, W b) {
    W p = unpack4(a), n = unpack4(b);
    return (p & ~n) | ((n & ~p) * 255u);
}
ENTRY bin_partial(const W *z, const W *proj, int *out, int m) {
    int g = (threadIdx.x % 32) / 4, t = threadIdx.x % 4;
    int b = blockIdx.x * 16 + g, j = blockIdx.y * 8;
    int offset = (blockIdx.z * 4 + threadIdx.x / 32) * 16;
    int c[4] = {};
#pragma unroll
    for (int k = 0; k < 16; k++) {
        int base = (offset + k) * 8 + t;
        W a0 = b < m ? z[b * 16384 + base] : 0;
        W a1 = b + 8 < m ? z[(b + 8) * 16384 + base] : 0;
        W a2 = b < m ? z[b * 16384 + base + 4] : 0;
        W a3 = b + 8 < m ? z[(b + 8) * 16384 + base + 4] : 0;
        const W *q = proj + (j + g) * 4096 + offset + k;
        W p = q[0] >> (4 * t), n = q[2048] >> (4 * t);
        W left = signs4(p, n), right = signs4(p >> 16, n >> 16);
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(left), "r"(right));
    }
    for (int i = 0; i < 4; i++)
        if (b + 8 * (i / 2) < m)
            atomicAdd(out + (b + 8 * (i / 2)) * 256 + j + 2 * t + i % 2, c[i]);
}
ENTRY bincheck(const int *y, const int *out, W *bad) {
    if (y[blockIdx.x * 65536 + 255 * 256 + threadIdx.x] != out[IDX])
        atomicOr(bad, 2048u);
}

// C = A * Z in coefficient order. The column values are signed
// bytes. A uses eight unsigned byte planes, interleaved in groups of 4.
// Reverse the ring coefficients once before all 64 negacyclic rotations.
ENTRY rotations(const signed char *z, signed char *dst) {
    int i = IDX, r = i / 64, t = i & 63;
    int x = z[r * 64 + 63 - t];
    dst[r * 128 + t] = x;
    dst[r * 128 + 64 + t] = -x;
}
ENTRY image(const signed char *z, const W *key, int *out) {
    int g = (threadIdx.x % 32) / 4, t = threadIdx.x % 4, rank = blockIdx.z * 4;
    int col = blockIdx.x * 16 + g, d = blockIdx.y * 4 + threadIdx.x / 32;
    int acc[4][4] = {};
    for (int r = 0; r < 1024; r++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            W a[4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int k = 63 - d + h * 32 + i * 16 + 4 * t;
                for (int l = 0; l < 2; l++) {
                    auto q = z + ((col + 8 * l) * 1024 + r) * 128 + k;
                    a[2 * i + l] = W(Byte(q[0])) | (W(Byte(q[1])) << 8) | (W(Byte(q[2])) << 16) |
                                   (W(Byte(q[3])) << 24);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto b = key + (((rank + j) * 1024 + r) * 8 + g) * 16 + h * 8 + t;
                auto c = acc[j];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[4]));
            }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++)
            out[(((col + 8 * (i >> 1)) * 20 + rank + j) * 64 + d) * 8 + 2 * t + (i & 1)] = acc[j][i];
}

// Signed negacyclic action for the last panel fold. Expand the 64 small
// coefficients into 64 rotations once, shared by all 1,024 input rings.
ENTRY coefficients(const signed char *c, int *rotated) {
    int t = IDX & 63, i = IDX / 64;
    for (int k = 0; k < 16; k++) {
        W word = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int offset = t - 4 * k - j;
            int x = c[i * 64 + (offset & 63)];
            word |= W(Byte(offset < 0 ? -x : x)) << (8 * j);
        }
        rotated[(i * 16 + k) * 64 + t] = int(word);
    }
}
ENTRY combine(const int *src, const int *rotated, int n, int *out) {
    int t = IDX & 63, r = IDX / 64, total = 0;
    for (int i = blockIdx.y; i < n; i += gridDim.y) {
#pragma unroll
        for (int k = 0; k < 16; k++)
            total = __dp4a(src[(i * 1024 + r) * 16 + k], rotated[(i * 16 + k) * 64 + t], total);
    }
    atomicAdd(out + IDX, total);
}

#include "logup.cuh"
