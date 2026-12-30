#include "slot.cuh"
#include "compact36.cuh"

FN W prime(int h) { return h ? 2147478017u : 2147483137u; }
FN W multiply31(W x, uint2 a, W p) {
    W u = x * a.x - __umulhi(x, a.y) * p;
    return min(u, u - p);
}
FN W forward31(W x, const uint2 *tw, W p) {
    __shared__ W a[256];
    int t = threadIdx.x;
#pragma unroll
    for (int d = 128; d; d >>= 1) {
        a[t] = x;
        __syncthreads();
        W other = a[t ^ d];
        __syncthreads();
        W b = multiply31((t & d) ? x : other, tw[(256 + t) / (2 * d)], p);
        x = (t & d) ? other + p - b : x + b;
        x = min(x, x - p);
    }
    return x;
}
#include "blocks.cuh"
FN int message_word(int r, int i) {
    constexpr unsigned char schedule[7][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
        {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
        {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
        {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
        {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
        {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
    };
    return schedule[r][i];
}

FN W ror32(W x, int n) { return __funnelshift_r(x, x, n); }
FN void mix32(W &a, W &b, W &c, W &d, W x, W y) {
    a += b + x;
    d = ror32(d ^ a, 16);
    c += d;
    b = ror32(b ^ c, 12);
    a += b + y;
    d = ror32(d ^ a, 8);
    c += d;
    b = ror32(b ^ c, 7);
}
#include "blob.cuh"
ENTRY slot_noise(const W *seed, const ulonglong2 *cdf, signed char *out, int cuts, int count) {
    int i = IDX;
    if (3 * i >= count)
        return;
    W iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    W s[16], m[16] = {};
    for (int j = 0; j < 8; j++) {
        s[j] = iv[j];
        m[j] = seed[j];
    }
    for (int j = 0; j < 4; j++)
        s[j + 8] = iv[j];
    s[12] = i;
    s[13] = 0;
    s[14] = 32;
    s[15] = 11;
#pragma unroll
    for (int r = 0; r < 7; r++)
#pragma unroll
        for (int h = 0; h < 8; h++) {
            int j = h % 4, v = h / 4;
            mix32(s[j], s[4 + (j + v) % 4], s[8 + (j + 2 * v) % 4], s[12 + (j + 3 * v) % 4],
                  m[message_word(r, 2 * h)], m[message_word(r, 2 * h + 1)]);
        }
    for (int j = 0; j < 8; j++) {
        s[j] ^= s[j + 8];
        s[j + 8] ^= iv[j];
    }
    int mag[3] = {};
    for (int j = 0; j < cuts; j++) {
        auto c = cdf[j];
#pragma unroll
        for (int k = 0; k < 3; k++) {
            U lo = U(s[4 * k]) | (U(s[4 * k + 1]) << 32), hi = U(s[4 * k + 2]) | (U(s[4 * k + 3]) << 32);
            mag[k] += int((hi > c.y) | ((hi == c.y) & (lo >= c.x)));
        }
    }
    for (int k = 0; k < 3; k++)
        out[3 * i + k] = (s[12] & (1u << k)) ? -mag[k] : mag[k];
}
ENTRY evaluate(const W *w, const F *e, F *out, int n) {
    int j = blockIdx.x;
    F v{};
    for (int i = blockIdx.y * 128 + threadIdx.x; i < n; i += 128 * gridDim.y)
        v = v + e[i] * U(w[j * n + i]);
    v = warpSum(v);
    if (threadIdx.x % 32 == 0)
        out[(blockIdx.y * 4 + threadIdx.x / 32) * 256 + j] = v;
}
ENTRY folded_eval(const int *z, const F *e, F *out, int n) {
    int j = blockIdx.x;
    F v[3]{};
    for (int i = blockIdx.y * 128 + threadIdx.x; i < n; i += 128 * gridDim.y) {
        S x = 0;
        for (int k = 31; k >= 0; k--)
            x = 2 * x + z[(j * n + i) * 32 + k];
        for (int k = 0; k < 3; k++)
            v[k] = v[k] + e[k * n + i] * residue(x);
    }
    for (int k = 0; k < 3; k++) {
        auto a = warpSum(v[k]);
        if (threadIdx.x % 32 == 0)
            out[((blockIdx.y * 4 + threadIdx.x / 32) * T + j) * 3 + k] = a;
    }
}
// Fold all masks and transform the complete folded columns. The folded
// commitment is checked at every frequency for each prime and rank.
ENTRY folded_ntt(const int *z, const signed char *noise, const signed char *alpha, const uint2 *tw, W *tmp,
                 int n, int h) {
    int f = threadIdx.x, r = blockIdx.x % 277, j = blockIdx.x / 277;
    int t = j / n, b = j % n;
    int v = 0;
    if (r < 256)
        v = z[j * 65536 + r * 256 + f];
    else
        for (int i = 0; i < 256; i++)
            v += int(noise[(i * n + b) * 5376 + (r - 256) * 256 + f]) * alpha[i * T + t];
    W p = prime(h);
    tmp[IDX] = forward31(v < 0 ? p + v : v, tw + h * 256, p);
}
ENTRY check_image(const W *tmp, const W *key, const W *c, const signed char *alpha, W *bad, int n, int h) {
    int f = threadIdx.x, k = blockIdx.x % 7, j = blockIdx.x / 7, t = j / n, b = j % n;
    W p = prime(h);
    S lhs = tmp[(j * 277 + 270 + k) * 256 + f], rhs = 0;
    for (int r = 0; r < 270; r++) {
        U a = tmp[(j * 277 + r) * 256 + f];
        lhs += a * key[((h * 270 + r) * 7 + k) * 256 + f] % p;
    }
    for (int i = 0; i < 256; i++)
        rhs += S(c[((i * n + b) * 14 + h * 7 + k) * 256 + f]) * alpha[i * T + t];
    if ((lhs - rhs) % S(p))
        atomicOr(bad, 1u);
}

ENTRY row_pairs(const W *bits, const Pair *lut, Pair *out, F gamma, int rows) {
    int r = IDX;
    Pair a{};
    if (r < rows) {
        for (int k = 0; k < 256; k += 8) {
            W ix = 0;
#pragma unroll
            for (int j = 0; j < 8; j++)
                ix |= ((bits[(k + j) * (rows / 32) + r / 32] >> (r % 32)) & 1) << j;
            Pair b = lut[32 * k + ix];
            a.x = a.x + b.x;
            a.y = a.y + b.y;
        }
    }
    out[IDX] = {a.x, a.y - gamma};
}
ENTRY linear_first(const F *q, const int *x, Round *out, int n) {
    int i = IDX * 2;
    Round z{};
    if (i < n)
        z = {q[i] * residue(x[i]), q[i + 1] * residue(x[i + 1]),
             (q[i + 1] - q[i]) * residue(S(x[i + 1]) - x[i])};
    reduce(z, out + blockIdx.x);
}
ENTRY linear_second(Pair *q, const int *x, F r, Round *parts, int n) {
    int i = IDX * 4;
    Pair a[2] = {};
    for (int j = 0; j < 2; j++, i += 2)
        if (i < n) {
            Pair p = q[i / 2];
            q[i / 2] =
                a[j] = {p.x + (p.y - p.x) * r, F{residue(x[i]), 0, 0} + r * residue(S(x[i + 1]) - x[i])};
        }
    reduce(term(a[0], a[1]), parts + blockIdx.x);
}
ENTRY slope(const Pair *v, const F *weights, Pair *parts, F rho, int n) {
    int i = IDX;
    F d{}, q{};
    if (i < n) {
        auto p = v + 4 * i;
        Pair a{p[2].x - p[0].x, p[2].y - p[0].y}, b{p[3].x - p[1].x, p[3].y - p[1].y};
        d = (gate(p[2], p[3], rho) - gate(p[0], p[1], rho)) * weights[i];
        q = gate(a, b, rho) * weights[i];
    }
    d = warpSum(d);
    q = warpSum(q);
    if (!(i % 32))
        parts[i / 32] = {d, q};
}
ENTRY fold_pairs(const Pair *v, Pair *out, F r, int n) {
    int i = IDX;
    if (i < 2 * n) {
        auto p = v + 2 * (i & ~1) + i % 2;
        out[i] = interp(p[0], p[2], r);
    }
}

// Accumulate at most 32 complex products before folding modulo 2^61-1.
// Each component is a sum of 64 products of two values bounded by P,
// so even an all-ones input fits below 2^128.
struct PackedSum {
    U lo, hi;
    FN void mac(U a, U b) {
        U x = a * b;
        lo += x;
        hi += __umul64hi(a, b) + U(lo < x);
    }
    FN U value() const { return norm((lo & P) + (lo >> 61) + ((hi << 3) & P) + (hi >> 58)); }
};

// Reuse one FFT across a slice of up to ten public matrix rows.
template <int R, bool bits>
__device__ void matmul(const int *x, const Z *key, const Z *tw, const Z *lut, Z *out, int n, int pitch,
                       int start, int h) {
    int col = blockIdx.x, part = blockIdx.y, t = threadIdx.x, lane = t % 32;
    Z a[R] = {};
    // Neighboring blocks work on the same contiguous key range.
    // Keep its three spectra hot across all 256 packed columns.
    if constexpr (bits) {
        static_assert(R == 3);
        int start_i = n * part / gridDim.y, end_i = n * (part + 1) / gridDim.y;
        auto src = reinterpret_cast<const U *>(x) + col * pitch + start;
        for (int first = start_i + t / 32; first < end_i; first += 128) {
            PackedSum sx[R]{}, sy[R]{};
            int last = min(first + 128, end_i);
#pragma unroll 1
            for (int i = first; i < last; i += 4) {
                U w = src[i];
                if (!w)
                    continue;
                Z v = unpack(w, lut, lane);
#pragma unroll
                for (int k = 0; k < R; k++) {
                    auto u = key[(k * n + i) * 32 + lane];
                    sx[k].mac(v.x, u.x);
                    sx[k].mac(P - v.y, u.y);
                    sy[k].mac(v.x, u.y);
                    sy[k].mac(v.y, u.x);
                }
            }
#pragma unroll
            for (int k = 0; k < R; k++)
                a[k] = add(a[k], {sx[k].value(), sy[k].value()});
        }
    } else {
        for (int i = 4 * part + t / 32; i < n; i += 4 * gridDim.y) {
            auto p = x + (col * n + i) * 64 + lane;
            auto v = fft<false>({residue(p[0]), residue(p[32])}, tw, lane);
#pragma unroll
            for (int k = 0; k < R; k++) {
                int j = blockIdx.z * R + k;
                if (j < h)
                    a[k] = add(a[k], times(v, key[(j * n + i) * 32 + lane]));
            }
        }
    }
    __shared__ Z tmp[R * 128];
    for (int j = 0; j < R; j++)
        tmp[j * 128 + t] = a[j];
    __syncthreads();
    for (int i = t; i < 32 * R; i += 128) {
        int k = i / 32 * 128 + lane, j = blockIdx.z * R + i / 32;
        Z z = add(add(tmp[k], tmp[k + 32]), add(tmp[k + 64], tmp[k + 96]));
        if (j < h)
            out[((col * h + j) * gridDim.y + part) * 32 + lane] = z;
    }
}
#define MAT(name, r, b)                                                                                    \
    ENTRY name(const int *x, const Z *key, const Z *tw, const Z *lut, Z *out, int n, int pitch, int start, \
               int h) {                                                                                    \
        matmul<r, b>(x, key, tw, lut, out, n, pitch, start, h);                                            \
    }
MAT(mat_bits, 3, true)
MAT(mat_wide, 10, false)
MAT(mat_short, 3, false)
MAT(mat_one, 1, false)
ENTRY mat_finish(const Z *tmp, const Z *tw, U *out, int parts, int m) {
    int i = IDX / 32, l = IDX % 32;
    if (i >= m)
        return;
    Z a{};
    for (int j = 0; j < parts; j++)
        a = add(a, tmp[(i * parts + j) * 32 + l]);
    a = fft<true>(a, tw, l);
    out[64 * i + l] = a.x;
    out[64 * i + l + 32] = a.y;
}
ENTRY rotate_bin(const ulonglong2 *src, U *dst, int n, int start) {
    int r = IDX / 1024, k = r % 64, i = start + blockIdx.y * 1024 + IDX % 1024;
    dst += blockIdx.y * 512 * 1024;
    auto a = src[r / 64 * n + i];
    U x = __brevll(a.x), y = __brevll(a.y);
    x = (x << ((k + 1) % 64)) | (x >> (63 - k));
    y = (y << ((k + 1) % 64)) | (y >> (63 - k));
    U flip = (x ^ y) & ~(~0ull >> (63 - k));
    dst[r * 2048 + IDX % 1024] = x ^ flip;
    dst[r * 2048 + 1024 + IDX % 1024] = y ^ flip;
}
ENTRY transpose_bits(const U *w, U *out, int n) {
    __shared__ U tile[32][33];
    int x = threadIdx.x % 32, y = threadIdx.x / 32;
    int i = blockIdx.x * 32, j = blockIdx.y * 32;
#pragma unroll
    for (int k = 0; k < 32; k += 8)
        tile[y + k][x] = w[(j + y + k) * n + i + x];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 8)
        out[(i + y + k) * 256 + j + x] = tile[x][y + k];
}
ENTRY reset_bin(const W *w, const W *planes, W *dots) {
    binary_tiles::product<false>(w, planes, dots, 512, 128);
}
ENTRY reset_combine(const int *dots, int *dst) {
    int r = IDX / 64 * 128 + IDX % 64;
    dst[IDX] = dots[r] + 2 * dots[r + 64];
}
ENTRY reset_x(const int *x, const int *c, int *dst, int rows, int cols, int planes, int base) {
    int i = base + IDX, k = i % 64;
    S z = 0;
    for (int j = 0; j < cols; j++) {
        int a = 0;
        for (int h = 0; h < 64; h++) {
            int v = c[j * 64 + ((k - h) & 63)];
            a += x[j * rows + (i & ~63) + h] * (h > k ? -v : v);
        }
        z += a;
    }
    for (int d = 0; d < planes; d++) {
        int a = int((z + 32768) & 65535) - 32768;
        dst[planes * (i & ~63) + k + 64 * d] = a;
        z = (z - a) >> 16;
    }
}
ENTRY project_bin(const W *w, const W *planes, W *out, int pitch, int start) {
    binary_tiles::product<false, true>(w + start + blockIdx.z * 2048, planes + blockIdx.z * 512 * 2048, out,
                                       2048, 256, pitch);
}

ENTRY fraction_cubic(const Pair *v, const F *eq, F *out, F rho, int n) {
    F s[4]{};
    if (IDX < n) {
        auto p = v + IDX * 4;
        Pair a{p[2].x - p[0].x, p[2].y - p[0].y}, b{p[3].x - p[1].x, p[3].y - p[1].y};
        F u = gate(p[0], p[1], rho), d = gate(a, p[1], rho) + gate(p[0], b, rho), q = gate(a, b, rho);
        F x = eq[2 * IDX], dx = eq[2 * IDX + 1] - x;
        s[0] = u * x;
        s[1] = d * x + u * dx;
        s[2] = q * x + d * dx;
        s[3] = q * dx;
    }
    for (int k = 0; k < 4; k++) {
        auto z = warpSum(s[k]);
        if (!(IDX % 32))
            out[IDX / 32 * 4 + k] = z;
    }
}

// The fold kernel writes one column per challenge. Hash the same
// interleaved signed coefficients as the Mac implementation.
ENTRY interleave_folds(const int *src, int *dst, int n) {
    __shared__ int x[256][T + 1];
    int t = threadIdx.x;
#pragma unroll
    for (int i = 0; i < T; i++)
        x[t][i] = src[i * n + IDX];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T; i++) {
        int j = i * 256 + t;
        dst[blockIdx.x * 256 * T + j] = x[j / T][j % T];
    }
}

// The large interval subcube is already packed in 12 words per group.
// Only two small subcubes at the end come from separate column ranges.
ENTRY interval_leaves(const W *words, Pair *out, const F *coeff, F beta, int pitch, int active) {
    int j = IDX, g = j / 256;
    auto m = words + j % 256 * pitch + g * 12;
    U key = (m[0] | (U(m[1]) << 32)) & ((1ull << 52) - 1);
    F base = beta + coeff[0] * key;
    out[2 * j] = {{1, 0, 0},
                  base + coeff[1] * U(m[6] & 0xffffff) + coeff[2] * U(m[2]) + coeff[3] * U(m[3])};
    out[2 * j + 1] = {{P - 1, 0, 0},
                      base + coeff[1] * U(g < active ? j + 1 : 0) + coeff[2] * U(m[4]) +
                          coeff[3] * U(m[5])};
}
ENTRY account_leaves(const W *words, Pair *out, const F *coeff, F beta, F mix, int live, int count,
                     int pitch, int unit_padding) {
    int i = IDX, j = i / 2;
    if (i >= count || (unit_padding && i >= live)) {
        out[i] = {{}, {1, 0, 0}};
        return;
    }
    auto m = words + j % 256 * pitch + j / 256 * 20 + (i % 2) * 10;
    F den = beta;
    for (int k = 0; k < 10; k++)
        den = den + coeff[k] * U(m[k]);
    out[i] = {i >= live ? F{} : i % 2 ? F{} - mix : mix, den};
}
ENTRY byte_leaves(const W *words, Pair *out, const U *table, F beta, F key, F value, F mix, int pitch) {
    int i = IDX;
    auto m = words + i % 256 * pitch + i / 256 * 3;
    F den = beta + key * U(i) + value * table[i];
    out[2 * i] = {mix * (U(m[0]) + m[1]), den};
    out[2 * i + 1] = {F{} - mix * U(m[2]), den};
}
// Each lane sums one coefficient across at most 256 K0 messages.
ENTRY cap_total(U *sums, int groups) {
    int k = threadIdx.x;
    if (k < 24) {
        U total = 0;
        for (int i = 0; i < groups; i++)
            total += sums[24 * i + k];
        sums[k] = total % Q;
    }
}

struct EqualityPoint {
    F r[30];
};
ENTRY equality_factors(F *out, EqualityPoint point, int bits, int split) {
    int i = IDX, low = 1 << split;
    bool upper = i >= low;
    int first = upper ? split : 0, last = upper ? bits : split;
    int word = upper ? i - low : i;
    if ((upper && split == bits) || word >= (1 << (last - first)))
        return;
    F value{1, 0, 0};
    for (int j = first; j < last; j++, word >>= 1) {
        F t = value * point.r[j];
        value = (word & 1) ? t : value - t;
    }
    out[i] = value;
}

ENTRY fraction_sum(const F *src, F *out, int count, int fields) {
    int j = blockIdx.y;
    F v{};
    for (int i = IDX; i < count; i += gridDim.x * 128)
        v = v + src[fields * i + j];
    v = warpSum(v);
    __shared__ F part[4];
    if (!(threadIdx.x % 32))
        part[threadIdx.x / 32] = v;
    __syncthreads();
    if (!threadIdx.x)
        out[blockIdx.x * fields + j] = part[0] + part[1] + part[2] + part[3];
}
#include "page_fold.cuh"
#include "adjoint.cuh"
#include "image_tile.cuh"
