#include <metal_stdlib>
using namespace metal;
#define PARAM constant uint4 &cfg [[buffer(10)]]
#define IDS uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]
// Group the bits at s+8*l+32*j for a length-8 transform after 5 stages.
// The four table indices at position s are in one word.
kernel void swizzle(device const uint *w [[buffer(0)]], device uint *wt [[buffer(1)]], PARAM, IDS) {
    uint c = g.y * 8 + t / 32, r = g.x * 32 + t % 32;
    uint a[8];
    for (uint j = 0; j < 8; j++)
        a[j] = w[(c * cfg.x + r) * 8 + j];
    for (uint s = 0; s < 8; s++) {
        uint x = 0;
        for (uint j = 0; j < 8; j++)
            x |= ((a[j] >> s) & 0x01010101u) << j;
        wt[(r * 8 + s) * 256 + c] = x;
    }
}
inline uint red(uint x, uint p) {
    return min(x, x - p);
}
inline uint mulp(uint x, uint2 a, uint p) {
    return red(x * a.x - mulhi(x, a.y) * p, p);
}
// One threadgroup per [RNS prime, frequency subtree, ring tile].
// One column per thread. Optional cache of 1024 lookup entries.
// Lazy butterfly outputs stay below 2p. Shoup accepts any x below 2^32.
template <bool stage, bool lazy, bool compact>
inline void commit_tile(device const uint *wt, device const uint *key, device const uint *table,
                        constant uint2 *tw, device uint *partials, uint4 cfg, uint t, uint3 g,
                        threadgroup uint2 *a, threadgroup uint *l1) {
    uint prime = g.y, f = g.x, tile = g.z;
    uint p = prime == 0 ? 2147483137u : 2147478017u;

    uint acc[8][4] = {};
    uint beg = tile * cfg.y, end = min(beg + cfg.y, cfg.x);

    if (lazy)
        for (uint j = t; j < 1024; j += 256)
            l1[j] = table[(prime * 32 + f) * 1024 + j];
    if (!stage)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = beg; b < end; b += 8) {
        if (stage) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (compact) {
                // s = floor(2^32 w / p), so ceil(s p / 2^32) = w.
                uint s = key[((prime * 32 + f) * cfg.x + b) * 32 + t];
                a[t] = uint2(mulhi(s, p) + uint(s != 0), s);
            } else
                a[t] = ((device const uint2 *)key)[((prime * 32 + f) * cfg.x + b) * 32 + t];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = 0; j < 8; j++) {
            uint v[8];
#pragma unroll
            for (uint i = 0; i < 8; i++) {
                uint ix = wt[((b + j) * 8 + i) * 256 + t];
                if (lazy) {
                    uint x = l1[(ix & 255)], y = l1[256 + ((ix >> 8) & 255)];
                    uint z = l1[512 + ((ix >> 16) & 255)], h = l1[768 + (ix >> 24)];
                    v[i] = red(x + y, p) + red(z + h, p);
                } else {
                    uint lut = (prime * 32 + f) * 1024;
                    uint x = table[lut + (ix & 255)], y = table[lut + 256 + ((ix >> 8) & 255)];
                    uint z = table[lut + 512 + ((ix >> 16) & 255)], h = table[lut + 768 + (ix >> 24)];
                    v[i] = red(red(x + y, p) + red(z + h, p), p);
                }
            }
#pragma unroll
            for (uint len = 4; len; len >>= 1) {
#pragma unroll
                for (uint i = 0; i < 8; i += 2 * len) {
                    uint2 z = tw[prime * 256 + (256 + f * 8 + i) / (2 * len)];
#pragma unroll
                    for (uint s = i; s < i + len; s++) {
                        uint x = lazy ? red(v[s], p) : v[s], y = mulp(v[s + len], z, p);
                        v[s] = lazy ? x + y : red(x + y, p);
                        v[s + len] = lazy ? x + p - y : red(x + p - y, p);
                    }
                }
            }
#pragma unroll
            for (uint i = 0; i < 8; i++) {
#pragma unroll
                for (uint h = 0; h < 4; h++) {
                    uint2 factor = stage
                                       ? a[j * 32 + i * 4 + h]
                                       : ((device const uint2 *)
                                              key)[((prime * 32 + f) * cfg.x + b + j) * 32 + i * 4 + h];
                    acc[i][h] = red(acc[i][h] + mulp(v[i], factor, p), p);
                }
            }
        }
    }
    for (uint i = 0; i < 8; i++)
        for (uint h = 0; h < 4; h++)
            partials[((tile * 2048 + prime * 1024 + h * 256 + f * 8 + i) * 256) + t] = acc[i][h];
}
kernel void compact8(device const uint *wt [[buffer(0)]], device const uint *key [[buffer(1)]],
                     device const uint *table [[buffer(2)]], constant uint2 *tw [[buffer(3)]],
                     device uint *partials [[buffer(4)]], PARAM, IDS) {
    threadgroup uint2 a[256];
    threadgroup uint l1[1024];
    commit_tile<true, true, true>(wt, key, table, tw, partials, cfg, t, g, a, l1);
}
kernel void combine(device const uint *partials [[buffer(0)]], device uint *c [[buffer(1)]], PARAM,
                    IDS) {
    uint p = g.x < 1024 ? 2147483137u : 2147478017u;
    uint x = 0;
    for (uint k = 0; k < cfg.z; k++)
        x = red(x + partials[(k * 2048 + g.x) * 256 + t], p);
    c[t * 2048 + g.x] = x;
}
// Each SIMD group covers 4x4 entries of U. The 128-bit strips are coalesced.
kernel void project1(device const uint4 *w [[buffer(0)]], device const uint4 *nz [[buffer(1)]],
                     device const uint4 *neg [[buffer(2)]], constant int *base [[buffer(3)]],
                     device float *u [[buffer(4)]], PARAM, IDS) {
    uint lane = t % 32, row = (g.x * 4 + t / 32) * 4, blk = g.y * 4;
    uint4 v[4], m[4], n[4];
    for (uint i = 0; i < 4; i++) {
        v[i] = w[(blk + i) * 32 + lane];
        m[i] = nz[(row + i) * 32 + lane];
        n[i] = neg[(row + i) * 32 + lane];
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) {
            uint4 x = popcount((v[i] & m[j]) ^ n[j]);
            int s = simd_sum(int(x.x + x.y + x.z + x.w));
            if (!lane)
                u[(blk + i) * 256 + row + j] = float(s - base[row + j]);
        }
}
kernel void project_sum(device const float *partial [[buffer(0)]], device int *y [[buffer(1)]], PARAM,
                        uint t [[thread_position_in_grid]]) {
    int z = 0;
    for (uint i = 0; i < cfg.y; i++)
        z += int(partial[i * 65536 + t]);
    y[t] = z;
}
kernel void gram(device const uint4 *v [[buffer(0)]], device atomic_uint *z [[buffer(1)]], PARAM, IDS) {
    uint bi = 0, bj = g.x;
    while (bj >= 32 - bi) {
        bj -= 32 - bi;
        bi++;
    }
    bj += bi;
    uint s[8][8] = {};
    for (uint i = g.y * 128 + t; i < cfg.x; i += 128 * cfg.y) {
        uint4 a[8], b[8];
        for (uint j = 0; j < 8; j++) {
            a[j] = v[(bi * 8 + j) * cfg.x + i];
            b[j] = v[(bj * 8 + j) * cfg.x + i];
        }
        for (uint j = 0; j < 8; j++)
            for (uint k = 0; k < 8; k++) {
                uint4 q = popcount(a[j] & b[k]);
                s[j][k] += q.x + q.y + q.z + q.w;
            }
    }
    for (uint j = 0; j < 8; j++)
        for (uint k = 0; k < 8; k++) {
            uint sum = simd_sum(s[j][k]);
            if (simd_is_first())
                atomic_fetch_add_explicit(z + ((bi * 8 + j) * 256 + bj * 8 + k), sum,
                                          memory_order_relaxed);
        }
}
// Pack two independent sums into uint. Bias each 8-column group by 1016.
kernel void fold_lut(device const char *alpha [[buffer(0)]], device uint *lut [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    uint group = t / 256, mask = t % 256;
    for (uint j = 0; j < 9; j++) {
        int a = 1016, b = 1016;
        for (uint k = 0; k < 8; k++)
            if (mask & (1u << k)) {
                uint s = (group * 8 + k) * 18 + 2 * j;
                a += int(alpha[s]);
                b += int(alpha[s + 1]);
            }
        lut[group * 2304 + (j == 8 ? 2048 + mask : mask * 8 + j)] = uint(a) + (uint(b) << 16);
    }
}
kernel void fold(device const uint *w [[buffer(0)]], device const uint4 *lut [[buffer(1)]],
                 device short *out [[buffer(2)]], PARAM, uint t [[thread_position_in_grid]]) {
    uint4 l = 0, r = 0;
    uint tail = 0;
    for (uint i = 0; i < 32; i++) {
        uint ix = 0;
        for (uint j = 0; j < 8; j++)
            ix |= ((w[(i * 8 + j) * cfg.x + (t >> 5)] >> (t & 31)) & 1) << j;
        l += lut[i * 576 + ix * 2];
        r += lut[i * 576 + ix * 2 + 1];
        tail += ((device const uint *)lut)[i * 2304 + 2048 + ix];
    }
    uint s[9] = {l.x, l.y, l.z, l.w, r.x, r.y, r.z, r.w, tail};
    for (uint j = 0; j < 9; j++) {
        out[t * 18 + j * 2] = short((s[j] & 65535) - 32512);
        out[t * 18 + j * 2 + 1] = short((s[j] >> 16) - 32512);
    }
}
// Retile into [stripe of 32 consecutive terms][column][term].
kernel void stripe(device const float *u [[buffer(0)]], device const uint2 *j2 [[buffer(1)]],
                   device float *a [[buffer(2)]], device float *b [[buffer(3)]], PARAM,
                   uint t [[thread_position_in_grid]]) {
    uint col = t / cfg.x, pos = t % cfg.x;
    uint dest = ((pos / 32) * 256 + col) * 32 + pos % 32;
    uint2 x = (j2[t / 32] >> (t & 31)) & 1;
    a[dest] = u[t];
    b[dest] = float(int(x.x) - int(x.y));
}
kernel void j2small(device const float *u [[buffer(0)]], device const float *j2 [[buffer(1)]],
                    device float *partials [[buffer(2)]], PARAM, IDS) {
    uint x = g.x * 16, y = g.y * 16, k0 = g.z * 4096;
    simdgroup_float8x8 sums[2][2];
#pragma unroll
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            sums[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = k0; k < min(k0 + 4096, cfg.x); k += 8) {
        simdgroup_float8x8 a[2], b[2];
        uint off = (k / 32) * 8192 + k % 32;
#pragma unroll
        for (uint i = 0; i < 2; i++) {
            simdgroup_load(a[i], u + (y + 8 * i) * 32 + off, 32);
            simdgroup_load(b[i], j2 + (x + 8 * i) * 32 + off, 32, ulong2(0), true);
        }
#pragma unroll
        for (uint i = 0; i < 2; i++)
            for (uint j = 0; j < 2; j++)
                simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
    }
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(sums[i][j], partials + g.z * 65536 + (y + i * 8) * 256 + x + j * 8, 256);
}

// Extension-field kernels. Structs use packed arrays of 64-bit scalars,
// never ulong3 (whose stride would be 32). Canonical inputs and outputs.
constant ulong Q61 = (1ul << 61) - 1ul;
struct Ext {
    ulong a, b, c;
};
struct Poly {
    Ext x, y, z;
};
inline ulong norm61(ulong x) {
    x = (x & Q61) + (x >> 61);
    return min(x, x - Q61);
}
inline ulong prod61(ulong x, ulong y) {
    // 2^64 = 8 and 2^32*2^29 = 1 (mod 2^61-1).
    uint a = uint(x), b = uint(x >> 32), c = uint(y), d = uint(y >> 32);
    ulong mid = ulong(a) * d + ulong(b) * c;
    ulong lo = ulong(a) * c;
    return norm61((lo & Q61) + (lo >> 61) + (ulong(b) * d << 3) + ((mid & 0x1ffffffful) << 32) +
                  (mid >> 29));
}
inline ulong plus61(ulong x, ulong y) {
    return min(x + y, x + y - Q61);
}
inline ulong sub61(ulong x, ulong y) {
    return min(x - y, x + Q61 - y);
}
inline Ext addf(Ext x, Ext y) {
    return {plus61(x.a, y.a), plus61(x.b, y.b), plus61(x.c, y.c)};
}
inline Ext subf(Ext x, Ext y) {
    return {sub61(x.a, y.a), sub61(x.b, y.b), sub61(x.c, y.c)};
}
inline Ext mulf(Ext x, Ext y) {
    ulong a = prod61(x.a, y.a) + 5ul * plus61(prod61(x.b, y.c), prod61(x.c, y.b));
    ulong b = prod61(x.a, y.b) + prod61(x.b, y.a) + 5ul * prod61(x.c, y.c);
    ulong c = prod61(x.a, y.c) + prod61(x.b, y.b) + prod61(x.c, y.a);
    return {norm61(a), norm61(b), norm61(c)};
}
inline Ext sqf(Ext x) {
    ulong ab = prod61(x.a, x.b), ac = prod61(x.a, x.c), bc = prod61(x.b, x.c);
    return {norm61(prod61(x.a, x.a) + 5ul * plus61(bc, bc)), norm61(2ul * ab + 5ul * prod61(x.c, x.c)),
            norm61(2ul * ac + prod61(x.b, x.b))};
}
inline Poly poly(Ext x, Ext y) {
    return {subf(sqf(x), x), subf(sqf(y), y), sqf(subf(x, y))};
}
inline Poly addp(Poly p, Poly q) {
    return {addf(p.x, q.x), addf(p.y, q.y), addf(p.z, q.z)};
}
inline Poly mulp3(Poly p, Ext y) {
    return {mulf(p.x, y), mulf(p.y, y), mulf(p.z, y)};
}
// 32 lanes, digits of 26,26,9 bits. Split off the top carry before
// shifting the third sum to avoid any overflow.
inline ulong sum61(ulong x) {
    uint a = simd_sum(uint(x) & 0x3ffffffu), b = simd_sum(uint(x >> 26) & 0x3ffffffu);
    uint c = simd_sum(uint(x >> 52));
    return norm61(ulong(a) + (ulong(b) << 26) + (ulong(c & 511u) << 52) + (c >> 9));
}
inline Ext sumf(Ext x) {
    return {sum61(x.a), sum61(x.b), sum61(x.c)};
}
inline Poly sump(Poly x) {
    return {sumf(x.x), sumf(x.y), sumf(x.z)};
}
inline void finishp(Poly s, threadgroup Poly *tmp, device Poly *out, uint t) {
    Poly p = sump(s);
    if (simd_is_first())
        tmp[t / 32] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0)
        *out = addp(addp(tmp[0], tmp[1]), addp(tmp[2], tmp[3]));
}
kernel void direct_bytes(device const uchar *v [[buffer(0)]], device const Poly *lut [[buffer(1)]],
                         device const Ext *w [[buffer(2)]], device Poly *out [[buffer(3)]], PARAM, IDS) {
    threadgroup Poly tmp[4];
    Poly acc = {};
    uint c = g.y, lane = t % 32;
    for (uint j = g.x * 32 + t / 32; j < (g.x + 1) * 32; j += 4) {
        Poly p = {};
        if (j < cfg.x)
            p = lut[256 + 256 * lane + v[(c * cfg.x + j) * 32 + lane]];
        Poly q = sump(p);
        if (lane == 0 && j < cfg.x)
            acc = addp(acc, mulp3(q, w[j]));
    }
    finishp(acc, tmp, out + c * ((cfg.x + 31) / 32) + g.x, t);
}
kernel void reduce_pairs(device const ushort *v [[buffer(0)]], device const Poly *table [[buffer(1)]],
                         device const Ext *lut [[buffer(2)]], device const Ext *src [[buffer(3)]],
                         device const Ext *w [[buffer(4)]], device Poly *out [[buffer(5)]], PARAM, IDS) {
    threadgroup Poly tmp[4];
    uint n = cfg.x, pairs = (n + 1) / 2;
    Poly acc = {};
    for (uint j = g.x * 256 + t; j < min(pairs, (g.x + 1) * 256); j += 128) {
        uint k = g.y * n + j * 2;
        Poly p;
        if (cfg.y == 0)
            p = table[v[g.y * pairs + j]];
        else if (cfg.y == 1)
            p = poly(lut[v[k]], lut[v[k + 1]]);
        else {
            Ext y = {};
            if (2 * j + 1 < n)
                y = src[k + 1];
            p = poly(src[k], y);
        }
        if (cfg.y != 3)
            p = mulp3(p, w[j]);
        acc = addp(acc, p);
    }
    finishp(acc, tmp, out + g.y * ((pairs + 255) / 256) + g.x, t);
}
kernel void fold_pairs(device const ushort *v [[buffer(0)]], device const Ext *lut [[buffer(1)]],
                       device const Ext *src [[buffer(2)]], device Ext *dst [[buffer(3)]],
                       constant Ext &r [[buffer(4)]], PARAM, IDS) {
    uint j = g.x * 128 + t, n = cfg.x;
    if (2 * j >= n)
        return;
    uint k = g.y * n + 2 * j;
    Ext x = cfg.y ? lut[v[k]] : src[k], y = {};
    if (2 * j + 1 < n)
        y = cfg.y ? lut[v[k + 1]] : src[k + 1];
    dst[g.y * ((n + 1) / 2) + j] = addf(x, mulf(subf(y, x), r));
}
kernel void slice_rows(device const uint *v [[buffer(0)]], device uint *dst [[buffer(1)]], PARAM,
                       uint t [[thread_position_in_grid]]) {
    uint j = t / 2048, i = (t / 8) % 256;
    dst[(i * cfg.x + j) * 8 + t % 8] = v[t];
}
kernel void hamming_fold(device const uint *v [[buffer(0)]], device const Ext *lut [[buffer(1)]],
                         device Ext *dst [[buffer(2)]], IDS) {
    Ext x = {};
    for (uint i = 0; i < 32; ++i) {
        uint ix = 0;
        for (uint k = 0; k < 8; ++k)
            ix |= ((v[(g.x * 256 + i * 8 + k) * 8 + t / 32] >> (t % 32)) & 1u) << k;
        x = addf(x, lut[i * 256 + ix]);
    }
    dst[g.x * 256 + t] = x;
}
