#include <metal_stdlib>
using namespace metal;

#ifndef K_COLS
#define K_COLS 256
#endif
#ifndef KAPPA
#define KAPPA 5
#endif
#ifndef TAU
#define TAU 18
#endif

#define PARAM constant uint4 &cfg [[buffer(10)]]
#define IDS uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]

// Group bits at s + 8*l + 32*j for a length-8 butterfly after 5 LUT stages.
kernel void swizzle(device const uint *w [[buffer(0)]],
                    device uint *wt [[buffer(1)]], PARAM, IDS) {
    uint c = g.y * 8 + t / 32, r = g.x * 32 + t % 32;
    uint a[8];
    for (uint j = 0; j < 8; j++)
        a[j] = w[(c * cfg.x + r) * 8 + j];
    for (uint s = 0; s < 8; s++) {
        uint x = 0;
        for (uint j = 0; j < 8; j++)
            x |= ((a[j] >> s) & 0x01010101u) << j;
        wt[(r * 8 + s) * K_COLS + c] = x;
    }
}

inline uint red(uint x, uint p) { return min(x, x - p); }

inline uint mulp(uint x, uint2 a, uint p) {
    return red(x * a.x - mulhi(x, a.y) * p, p);
}

// One threadgroup per [RNS prime (2), frequency subtree (32), ring tile].
// Thread t in 0..K_COLS-1 owns column t across all rings in [beg, end).
kernel void compact8(device const uint *wt [[buffer(0)]],
                     device const uint *key [[buffer(1)]],
                     device const uint *table [[buffer(2)]],
                     constant uint2 *tw [[buffer(3)]],
                     device uint *partials [[buffer(4)]], PARAM, IDS) {
    threadgroup uint2 a[64 * KAPPA];
    threadgroup uint l1[1024];

    uint prime_idx = g.y, f = g.x, tile = g.z;
    uint p = prime_idx == 0 ? 2147483137u : 2147478017u;

    uint acc[8][KAPPA] = {};
    uint beg = tile * cfg.y, end = min(beg + cfg.y, cfg.x);

    for (uint j = t; j < 1024; j += K_COLS)
        l1[j] = table[(prime_idx * 32 + f) * 1024 + j];

    for (uint b = beg; b < end; b += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base_key = ((prime_idx * 32 + f) * cfg.x + b) * (8 * KAPPA);
        for (uint idx = t; idx < 64 * KAPPA; idx += K_COLS) {
            uint s = key[base_key + idx];
            a[idx] = uint2(mulhi(s, p) + uint(s != 0), s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < 8; j++) {
            uint v[8];
#pragma unroll
            for (uint i = 0; i < 8; i++) {
                uint ix = wt[((b + j) * 8 + i) * K_COLS + t];
                uint x = l1[(ix & 255)];
                uint y = l1[256 + ((ix >> 8) & 255)];
                uint z = l1[512 + ((ix >> 16) & 255)];
                uint h = l1[768 + (ix >> 24)];
                v[i] = red(x + y, p) + red(z + h, p);
            }
#pragma unroll
            for (uint len = 4; len; len >>= 1) {
#pragma unroll
                for (uint i = 0; i < 8; i += 2 * len) {
                    uint2 z = tw[prime_idx * 256 + (256 + f * 8 + i) / (2 * len)];
#pragma unroll
                    for (uint s = i; s < i + len; s++) {
                        uint x = red(v[s], p), y = mulp(v[s + len], z, p);
                        v[s] = x + y;
                        v[s + len] = x + p - y;
                    }
                }
            }
#pragma unroll
            for (uint i = 0; i < 8; i++) {
#pragma unroll
                for (uint h = 0; h < KAPPA; h++) {
                    uint2 factor = a[j * (8 * KAPPA) + i * KAPPA + h];
                    acc[i][h] = red(acc[i][h] + mulp(v[i], factor, p), p);
                }
            }
        }
    }
    constexpr uint WORDS_PRIME = 256 * KAPPA;
    constexpr uint WORDS_COL = 2 * WORDS_PRIME;
    for (uint i = 0; i < 8; i++)
        for (uint h = 0; h < KAPPA; h++)
            partials[((tile * WORDS_COL + prime_idx * WORDS_PRIME + h * 256 +
                       f * 8 + i) *
                      K_COLS) +
                     t] = acc[i][h];
}

kernel void combine(device const uint *partials [[buffer(0)]],
                    device uint *c [[buffer(1)]], PARAM, IDS) {
    constexpr uint WORDS_PRIME = 256 * KAPPA;
    constexpr uint WORDS_COL = 2 * WORDS_PRIME;
    uint p = g.x < WORDS_PRIME ? 2147483137u : 2147478017u;
    uint x = 0;
    for (uint k = 0; k < cfg.z; k++)
        x = red(x + partials[(k * WORDS_COL + g.x) * K_COLS + t], p);
    c[t * WORDS_COL + g.x] = x;
}

// First Bin1 projection (4096 -> 256 per block).
kernel void project1(device const uint4 *w [[buffer(0)]],
                     device const uint4 *nz [[buffer(1)]],
                     device const uint4 *neg [[buffer(2)]],
                     constant int *base [[buffer(3)]],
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

kernel void stripe_u(device const float *u [[buffer(0)]],
                     device float *a [[buffer(1)]], PARAM,
                     uint t [[thread_position_in_grid]]) {
    uint col = t / cfg.x, pos = t % cfg.x;
    uint dest = ((pos / 32) * K_COLS + col) * 32 + (pos % 32);
    a[dest] = u[t];
}

kernel void stripe_j2(device const uint2 *j2 [[buffer(0)]],
                      device float *b [[buffer(1)]], PARAM,
                      uint t [[thread_position_in_grid]]) {
    uint prow = t / cfg.x, pos = t % cfg.x;
    uint dest = ((pos / 32) * 256 + prow) * 32 + (pos % 32);
    uint2 x = (j2[t / 32] >> (t & 31)) & 1;
    b[dest] = float(int(x.x) - int(x.y));
}

kernel void j2small(device const float *u [[buffer(0)]],
                    device const float *j2 [[buffer(1)]],
                    device float *partials [[buffer(2)]], PARAM, IDS) {
    uint x = g.x * 16, y = g.y * 16, k0 = g.z * 4096;
    simdgroup_float8x8 sums[2][2];
#pragma unroll
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            sums[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = k0; k < min(k0 + 4096, cfg.x); k += 8) {
        simdgroup_float8x8 a[2], b[2];
        uint off_u = (k / 32) * (K_COLS * 32) + (k % 32);
        uint off_j = (k / 32) * (256 * 32) + (k % 32);
#pragma unroll
        for (uint i = 0; i < 2; i++) {
            simdgroup_load(a[i], u + (y + 8 * i) * 32 + off_u, 32);
            simdgroup_load(b[i], j2 + (x + 8 * i) * 32 + off_j, 32, ulong2(0),
                           true);
        }
#pragma unroll
        for (uint i = 0; i < 2; i++)
            for (uint j = 0; j < 2; j++)
                simdgroup_multiply_accumulate(sums[i][j], a[i], b[j],
                                              sums[i][j]);
    }
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(sums[i][j],
                            partials + g.z * (K_COLS * 256) +
                                (y + i * 8) * 256 + x + j * 8,
                            256);
}

kernel void project_sum(device const float *partial [[buffer(0)]],
                        device int *y [[buffer(1)]], PARAM,
                        uint t [[thread_position_in_grid]]) {
    int z = 0;
    for (uint i = 0; i < cfg.y; i++)
        z += int(partial[i * (K_COLS * 256) + t]);
    y[t] = z;
}

kernel void gram(device const uint4 *v [[buffer(0)]],
                 device atomic_uint *z [[buffer(1)]], PARAM, IDS) {
    constexpr uint NB = K_COLS / 8;
    uint bi = 0, bj = g.x;
    while (bj >= NB - bi) {
        bj -= NB - bi;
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
                atomic_fetch_add_explicit(
                    z + ((bi * 8 + j) * K_COLS + bj * 8 + k), sum,
                    memory_order_relaxed);
        }
}

// Pack two independent sums into uint. Bias each 8-column group by 1016.
kernel void fold_lut(device const char *alpha [[buffer(0)]],
                     device uint *lut [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    uint group = t / 256, mask = t % 256;
    for (uint j = 0; j < 9; j++) {
        int a = 1016, b = 1016;
        for (uint k = 0; k < 8; k++)
            if (mask & (1u << k)) {
                uint s = (group * 8 + k) * TAU + 2 * j;
                a += int(alpha[s]);
                if (2 * j + 1 < uint(TAU))
                    b += int(alpha[s + 1]);
            }
        lut[group * 2304 + (j == 8 ? 2048 + mask : mask * 8 + j)] =
            uint(a) + (uint(b) << 16);
    }
}

kernel void fold(device const uint *w [[buffer(0)]],
                 device const uint4 *lut [[buffer(1)]],
                 device short *out [[buffer(2)]], PARAM,
                 uint t [[thread_position_in_grid]]) {
    constexpr uint NG = K_COLS / 8;
    constexpr int BIAS = int(NG) * 1016;
    uint4 l = 0, r = 0;
    uint tail = 0;
    for (uint i = 0; i < NG; i++) {
        uint ix = 0;
        for (uint j = 0; j < 8; j++)
            ix |= ((w[(i * 8 + j) * cfg.x + (t >> 5)] >> (t & 31)) & 1) << j;
        l += lut[i * 576 + ix * 2];
        r += lut[i * 576 + ix * 2 + 1];
        tail += ((device const uint *)lut)[i * 2304 + 2048 + ix];
    }
    uint s[9] = {l.x, l.y, l.z, l.w, r.x, r.y, r.z, r.w, tail};
    for (uint j = 0; j < 9; j++) {
        out[t * TAU + j * 2] = short(int(s[j] & 65535u) - BIAS);
        if (j * 2 + 1 < uint(TAU))
            out[t * TAU + j * 2 + 1] = short(int(s[j] >> 16) - BIAS);
    }
}

// ============================================================================
// Metal 4 Cubic-Extension (F_p[X]/(X^3 - 5), p = 2^61 - 1) Fused Round-0
// Sumcheck Kernels (zero a[1 << bits] allocation; pure 64-bit arithmetic).
// ============================================================================
constant ulong M61 = (1ul << 61) - 1ul;

struct F3 {
    ulong a, b, c;
};
struct Pair3 {
    F3 x, y;
};
struct Round3 {
    F3 at0, at1, leading;
};
struct Split32 {
    uint lo, hi;
};
struct MixerTbl {
    Split32 limbs[2][3][18];
};

inline ulong canon61(ulong x) {
    ulong y = (x & M61) + (x >> 61);
    y = (y & M61) + (y >> 61);
    return y >= M61 ? y - M61 : y;
}

inline F3 f3_add(F3 u, F3 v) {
    ulong a = u.a + v.a, b = u.b + v.b, c = u.c + v.c;
    return {a >= M61 ? a - M61 : a, b >= M61 ? b - M61 : b,
            c >= M61 ? c - M61 : c};
}

inline F3 f3_sub(F3 u, F3 v) {
    ulong a = u.a + M61 - v.a, b = u.b + M61 - v.b, c = u.c + M61 - v.c;
    return {a >= M61 ? a - M61 : a, b >= M61 ? b - M61 : b,
            c >= M61 ? c - M61 : c};
}

inline ulong mul61(ulong a, ulong b) {
    ulong lo = a * b;
    ulong hi = mulhi(a, b);
    return canon61((hi << 3) + (lo >> 61) + (lo & M61));
}

inline F3 f3_mul(F3 x, F3 y) {
    ulong aa = mul61(x.a, y.a);
    ulong bb = mul61(x.b, y.b);
    ulong cc = mul61(x.c, y.c);
    ulong bc = canon61(mul61(x.b, y.c) + mul61(x.c, y.b));
    ulong ab = canon61(mul61(x.a, y.b) + mul61(x.b, y.a));
    ulong ac = canon61(mul61(x.a, y.c) + mul61(x.c, y.a));
    return {canon61(aa + canon61(5ul * bc)),
            canon61(ab + canon61(5ul * cc)),
            canon61(ac + bb)};
}

inline Pair3 dot_vf_row(device const short *vf_row, constant MixerTbl &tbl) {
    short vals[TAU];
#pragma unroll
    for (uint i = 0; i < TAU; i++)
        vals[i] = vf_row[i];

    ulong out[2][3];
#pragma unroll
    for (uint side = 0; side < 2; side++) {
#pragma unroll
        for (uint limb = 0; limb < 3; limb++) {
            long slo = 0, shi = 0;
#pragma unroll
            for (uint i = 0; i < TAU; i++) {
                Split32 sp = tbl.limbs[side][limb][i];
                long v = long(vals[i]);
                slo += long(sp.lo) * v;
                shi += long(sp.hi) * v;
            }
            ulong ulo = slo < 0 ? ulong(slo + long(M61)) : ulong(slo);
            ulong uhi = shi < 0 ? ulong(shi + long(M61)) : ulong(shi);
            ulong z = ulo + ((uhi & 0x1ffffffful) << 32) + (uhi >> 29);
            out[side][limb] = canon61(z);
        }
    }
    return {{out[0][0], out[0][1], out[0][2]},
            {out[1][0], out[1][1], out[1][2]}};
}

// Computes Round 0 quadratic message (at0, at1, leading) directly from vf
// without materializing Pair a[1 << bits] in DRAM.
kernel void sumcheck_r0_msg(device const short *vf [[buffer(0)]],
                            constant MixerTbl &tbl [[buffer(1)]],
                            device Round3 *partials [[buffer(2)]], PARAM,
                            uint tid [[thread_index_in_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]]) {
    // cfg.x = m (actual height), cfg.y = half_len = 1 << (bits - 1)
    threadgroup Round3 scratch[256];
    uint j = tgid * 256 + tid;
    Round3 local = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    if (j < cfg.y) {
        uint idx0 = 2 * j, idx1 = 2 * j + 1;
        Pair3 x = idx0 < cfg.x ? dot_vf_row(vf + ulong(idx0) * TAU, tbl)
                               : Pair3{{0, 0, 0}, {0, 0, 0}};
        Pair3 y = idx1 < cfg.x ? dot_vf_row(vf + ulong(idx1) * TAU, tbl)
                               : Pair3{{0, 0, 0}, {0, 0, 0}};
        F3 dx = f3_sub(y.x, x.x), dy = f3_sub(y.y, x.y);
        local.at0 = f3_mul(x.x, x.y);
        local.at1 = f3_mul(y.x, y.y);
        local.leading = f3_mul(dx, dy);
    }
    scratch[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid].at0 = f3_add(scratch[tid].at0, scratch[tid + stride].at0);
            scratch[tid].at1 = f3_add(scratch[tid].at1, scratch[tid + stride].at1);
            scratch[tid].leading =
                f3_add(scratch[tid].leading, scratch[tid + stride].leading);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0)
        partials[tgid] = scratch[0];
}

// Folds Round 0 directly from vf into out_b[half_len] using challenge r0.
kernel void sumcheck_r0_fold(device const short *vf [[buffer(0)]],
                             constant MixerTbl &tbl [[buffer(1)]],
                             constant F3 &r0 [[buffer(2)]],
                             device Pair3 *out_b [[buffer(3)]], PARAM,
                             uint j [[thread_position_in_grid]]) {
    if (j >= cfg.y)
        return;
    uint idx0 = 2 * j, idx1 = 2 * j + 1;
    Pair3 x = idx0 < cfg.x ? dot_vf_row(vf + ulong(idx0) * TAU, tbl)
                           : Pair3{{0, 0, 0}, {0, 0, 0}};
    Pair3 y = idx1 < cfg.x ? dot_vf_row(vf + ulong(idx1) * TAU, tbl)
                           : Pair3{{0, 0, 0}, {0, 0, 0}};
    F3 nx = f3_add(x.x, f3_mul(f3_sub(y.x, x.x), r0));
    F3 ny = f3_add(x.y, f3_mul(f3_sub(y.y, x.y), r0));
    out_b[j] = {nx, ny};
}
