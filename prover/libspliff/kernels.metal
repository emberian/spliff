#include <metal_stdlib>
using namespace metal;

#define PARAM constant uint4 &cfg [[buffer(10)]]
#define IDS uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]

// ============================================================================
// 1. Shared-Block Profile B4-Strict Ajtai Commitment (`A = I_B (x) A_blk`)
//    `cfg.x = rings_blk` (256 rings = 65,536 bits), `cfg.y = B_blks * K` (`tot_cols`),
//    `cfg.z = rank` (7 or 8).
//    Notice: `A_blk` (`compressed` key) is ONLY `3.5-4.0 MiB` (`100%` GPU L2/SLC resident)!
// ============================================================================
kernel void swizzle_blk(device const uint *w [[buffer(0)]], device uint *wt [[buffer(1)]],
                        PARAM, IDS) {
    // w layout: [col < K][blk < B_blks][ring < 256][word < 8] -> flat_col = col * B_blks + blk!
    uint flat_col = g.y * 8 + t / 32;
    uint r = g.x * 32 + t % 32;
    uint tot_cols = cfg.y;
    if (flat_col >= tot_cols || r >= cfg.x)
        return;
    uint a[8];
    for (uint j = 0; j < 8; ++j)
        a[j] = w[(flat_col * cfg.x + r) * 8 + j];
    for (uint s = 0; s < 8; ++s) {
        uint x = 0;
        for (uint j = 0; j < 8; ++j)
            x |= ((a[j] >> s) & 0x01010101u) << j;
        wt[(r * 8 + s) * tot_cols + flat_col] = x;
    }
}

inline uint red31(uint x, uint p) { return min(x, x - p); }
inline uint mulp31(uint x, uint2 a, uint p) { return red31(x * a.x - mulhi(x, a.y) * p, p); }

// A threadgroup owns one column. Each thread reads a single binary ring,
// transposes it into eight sets of 32 coefficients, and publishes it once.
// Both primes consume the same tile. Each lane then owns a frequency for
// all rank rows. The radix-32 lookup covers the first five NTT stages and
// the remaining three butterflies stay within one SIMD group.
kernel void b4_column(device const uint4 *w [[buffer(0)]], device const uint *key [[buffer(1)]],
                      device const uint *table [[buffer(2)]], constant uint2 *tw [[buffer(3)]],
                      device uint *out [[buffer(4)]], PARAM, IDS) {
    threadgroup uint packed[256][8];
    threadgroup uint live[256];
    uint col = g.x, rank = cfg.z;
    uint4 a = w[(col * 256 + t) * 2], b = w[(col * 256 + t) * 2 + 1];
    uint4 bits = a | b;
    live[t] = bits.x | bits.y | bits.z | bits.w;
    if (live[t]) {
        uint v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (uint d = 4; d; d >>= 1) {
            uint mask = 0xffffffffu / ((1u << d) + 1);
#pragma unroll
            for (uint i = 0; i < 8; i++) {
                if (i & d) continue;
                uint diff = ((v[i] >> d) ^ v[i + d]) & mask;
                v[i] ^= diff << d;
                v[i + d] ^= diff;
            }
        }
#pragma unroll
        for (uint i = 0; i < 8; ++i) packed[t][i] = v[i];
    }
    // A zero ring skips all arithmetic. All threads must reach the barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint prime = 0; prime < 2; ++prime) {
        uint p = prime ? 2147478017u : 2147483137u;
        device const uint *lut = table + (prime * 32 + t / 8) * 1024;
        uint acc[8] = {};
        for (uint r = 0; r < 256; ++r) {
            if (!live[r]) continue;
            uint ix = packed[r][t & 7];
            uint x = red31(lut[ix & 255] + lut[256 + ((ix >> 8) & 255)], p) +
                     red31(lut[512 + ((ix >> 16) & 255)] + lut[768 + (ix >> 24)], p);
#pragma unroll
            for (uint d = 4; d; d >>= 1) {
                uint y = simd_shuffle_xor(x, ushort(d));
                uint2 z = tw[prime * 256 + (256 + t) / (2 * d)];
                uint lo = red31(t & d ? y : x, p), hi = mulp31(t & d ? x : y, z, p);
                x = lo + (t & d ? p - hi : hi);
            }
#pragma unroll
            for (uint h = 0; h < 8; ++h) {
                if (h >= rank) break;
                uint s = key[((prime * 256 + r) * rank + h) * 256 + t];
                acc[h] = red31(acc[h] + mulp31(x, uint2(mulhi(s, p) + uint(s != 0), s), p), p);
            }
        }
        for (uint h = 0; h < rank; ++h)
            out[((col * 2 + prime) * rank + h) * 256 + t] = acc[h];
    }
}

// One threadgroup per [prime in 0..1, freq_subtree f in 0..31, col_tile].
// Because `rings_blk = 256`, ONE single pass covers all 256 rings in registers with ZERO atomic/tile combine!
kernel void compact8_blk(device const uint *wt [[buffer(0)]], device const uint *key [[buffer(1)]],
                         device const uint *table [[buffer(2)]], constant uint2 *tw [[buffer(3)]],
                         device uint *c_out [[buffer(4)]], PARAM, IDS) {
    uint rings_blk = cfg.x, tot_cols = cfg.y, rank = cfg.z;
    uint prime = g.y, f = g.x % 32, flat_col = (g.x / 32) * 128 + t;
    uint p = (prime == 0) ? 2147483137u : 2147478017u;

    threadgroup uint2 a_sh[64 * 8]; // max rank <= 8
    threadgroup uint l1[1024];

    for (uint j = t; j < 1024; j += 128)
        l1[j] = table[(prime * 32 + f) * 1024 + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint acc[8][8] = {};
    for (uint b = 0; b < rings_blk; b += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = t; k < 64 * rank; k += 128) {
            uint s = key[((prime * 32 + f) * rings_blk + b) * (8 * rank) + k];
            a_sh[k] = uint2(mulhi(s, p) + uint(s != 0), s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (flat_col < tot_cols) {
            for (uint j = 0; j < 8; ++j) {
                // Both threadgroup barriers are outside this loop. All lanes
                // still cooperate on loading the next shared key tile.
                uint word[8], bits = 0;
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    word[i] = wt[((b + j) * 8 + i) * tot_cols + flat_col];
                    bits |= word[i];
                }
                if (!simd_any(bits != 0)) continue;
                uint v[8];
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    uint ix = word[i];
                    uint x = l1[ix & 255u], y = l1[256u + ((ix >> 8) & 255u)];
                    uint z = l1[512u + ((ix >> 16) & 255u)], h = l1[768u + (ix >> 24)];
                    v[i] = red31(x + y, p) + red31(z + h, p);
                }
#pragma unroll
                for (uint len = 4; len; len >>= 1) {
#pragma unroll
                    for (uint i = 0; i < 8; i += 2 * len) {
                        uint2 z = tw[prime * 256 + (256 + f * 8 + i) / (2 * len)];
#pragma unroll
                        for (uint s = i; s < i + len; ++s) {
                            uint x = red31(v[s], p), y = mulp31(v[s + len], z, p);
                            v[s] = x + y;
                            v[s + len] = x + p - y;
                        }
                    }
                }
                for (uint i = 0; i < 8; ++i) {
                    for (uint h = 0; h < rank; ++h) {
                        uint2 factor = a_sh[(j * 8 + i) * rank + h];
                        acc[i][h] = red31(acc[i][h] + mulp31(v[i], factor, p), p);
                    }
                }
            }
        }
    }

    if (flat_col < tot_cols) {
        uint cw = 512u * rank;
        uint row_sz = 256u * rank;
        for (uint i = 0; i < 8; ++i)
            for (uint h = 0; h < rank; ++h)
                c_out[flat_col * cw + prime * row_sz + h * 256u + f * 8u + i] = acc[i][h];
    }
}

// ============================================================================
// 2. Exact Integer Shared-Block Dense `Bin1` Projection (`J = I_B (x) J_blk`)
//    `J_blk = X - D in {-1, 0, +1}^{256 x 65,536}` (`4.0 MiB` total, 100% cache-resident!).
//    Uses exact integer `popcount` + `simd_sum` (ZERO FP32 `cblas_sgemm`!).
//    `cfg.x = 512` (`uint4` words per 65,536-bit block = 65536 / 128), `cfg.y = tot_cols`.
// ============================================================================
kernel void bin1_blk(device const uint4 *w [[buffer(0)]], device const uint4 *raw [[buffer(1)]],
                     device const int *bias [[buffer(2)]], device int *y_out [[buffer(3)]],
                     PARAM, IDS) {
    // 128 threads = 4 SIMD groups of 32 lanes. Each SIMD group computes 1 projection row `r` across 4 columns!
    uint r = g.x * 4u + (t / 32u);
    uint lane = t % 32u;
    uint col_base = g.y * 4u;
    uint tot_cols = cfg.y;
    if (r >= 256u)
        return;

    int acc[4] = {0, 0, 0, 0};
    device const uint4 *xr = raw + (2u * r) * 512u;
    device const uint4 *dr = raw + (2u * r + 1u) * 512u;

    for (uint i = lane; i < 512u; i += 32u) {
        // Count X & W minus D & W directly. In the XOR formulation
        // zero words still contributed to the bias correction.
        for (uint j = 0; j < 4u; ++j) {
            uint col = col_base + j;
            if (col < tot_cols) {
                uint4 v = w[col * 512u + i];
                if ((v.x | v.y | v.z | v.w) == 0) continue;
                int4 diff = int4(popcount(xr[i] & v)) - int4(popcount(dr[i] & v));
                acc[j] += diff.x + diff.y + diff.z + diff.w;
            }
        }
    }
    for (uint j = 0; j < 4u; ++j) {
        int s = simd_sum(acc[j]);
        uint col = col_base + j;
        if (lane == 0u && col < tot_cols)
            y_out[col * 256u + r] = s;
    }
}

// ============================================================================
// 3. Bit-Sliced Popcount Gram Matrix `G = V^T V` (`K x K`)
//    `cfg.x = u4_per_col` (`m_padded / 128`), `cfg.y = y_splits` (12), `cfg.z = K`.
// ============================================================================
kernel void gram_popcnt(device const uint4 *v [[buffer(0)]], device atomic_uint *g_out [[buffer(1)]],
                        PARAM, IDS) {
    uint K = cfg.z;
    uint tiles = K / 8u;
    uint bi = 0, bj = g.x;
    while (bj >= tiles - bi) {
        bj -= tiles - bi;
        ++bi;
    }
    bj += bi;
    uint s[8][8] = {};
    for (uint i = g.y * 128u + t; i < cfg.x; i += 128u * cfg.y) {
        uint4 a[8], b[8];
        for (uint j = 0; j < 8u; ++j) {
            a[j] = v[(bi * 8u + j) * cfg.x + i];
            b[j] = v[(bj * 8u + j) * cfg.x + i];
        }
        for (uint j = 0; j < 8u; ++j)
            for (uint k = 0; k < 8u; ++k) {
                uint4 q = popcount(a[j] & b[k]);
                s[j][k] += q.x + q.y + q.z + q.w;
            }
    }
    for (uint j = 0; j < 8u; ++j)
        for (uint k = 0; k < 8u; ++k) {
            uint sum = simd_sum(s[j][k]);
            if (simd_is_first())
                atomic_fetch_add_explicit(g_out + ((bi * 8u + j) * K + bj * 8u + k), sum,
                                          memory_order_relaxed);
        }
}

// ============================================================================
// 4. Byte-LUT INT8 Matrix Fold `Z = W * Alpha` (`cfg.x = words32_per_col`, `cfg.y = K`, `cfg.z = T`)
// ============================================================================
kernel void fold_lut_gen(device const char *alpha [[buffer(0)]], device short *lut [[buffer(1)]],
                         PARAM, uint idx [[thread_position_in_grid]]) {
    uint K = cfg.y, T = cfg.z;
    if (idx >= (K / 8u) * 256u)
        return;
    uint grp = idx / 256u, mask = idx % 256u;
    for (uint h = 0; h < T; ++h) {
        short x = 0;
        for (uint k = 0; k < 8u; ++k)
            if (mask & (1u << k))
                x += short(alpha[(grp * 8u + k) * T + h]);
        lut[idx * T + h] = x;
    }
}

kernel void fold_int8_i32(device const uint *w [[buffer(0)]], device const short *lut [[buffer(1)]],
                          device int *out [[buffer(2)]], PARAM, uint row [[thread_position_in_grid]]) {
    uint words32 = cfg.x, K = cfg.y, T = cfg.z;
    if (row >= words32 * 32u)
        return;
    int sums[20] = {};
    uint w_idx = row / 32u, bit = row % 32u;
    for (uint grp = 0; grp < K / 8u; ++grp) {
        uint ix = 0;
        for (uint i = 0; i < 8u; ++i)
            ix |= ((w[(grp * 8u + i) * words32 + w_idx] >> bit) & 1u) << i;
        for (uint h = 0; h < T; ++h)
            sums[h] += int(lut[(grp * 256u + ix) * T + h]);
    }
    for (uint h = 0; h < T; ++h)
        out[row * T + h] = sums[h];
}

// ============================================================================
// 5. Combined V6 + V7 + Linear Zero-Row Degree-2 `Fp3` Sumcheck on Metal 4
//    Proves `sum_{j=0}^{m-1} (<a, V'_j> * (<d, V'_j> - gamma) + eq_lin_j) == target`!
// ============================================================================
constant ulong Q61 = (1ul << 61) - 1ul;
struct Ext61 { ulong a, b, c; };
struct Poly61 { Ext61 x, y, z; };
struct Dual61 { Ext61 x, y; };

inline ulong norm61(ulong x) {
    x = (x & Q61) + (x >> 61);
    return min(x, x - Q61);
}
inline ulong prod61(ulong x, ulong y) {
    uint a = uint(x), b = uint(x >> 32), c = uint(y), d = uint(y >> 32);
    ulong mid = ulong(a) * d + ulong(b) * c;
    ulong lo = ulong(a) * c;
    return norm61((lo & Q61) + (lo >> 61) + (ulong(b) * d << 3) + ((mid & 0x1ffffffful) << 32) +
                  (mid >> 29));
}
inline ulong plus61(ulong x, ulong y) { return min(x + y, x + y - Q61); }
inline ulong sub61(ulong x, ulong y) { return min(x - y, x + Q61 - y); }
inline Ext61 addf(Ext61 x, Ext61 y) { return {plus61(x.a, y.a), plus61(x.b, y.b), plus61(x.c, y.c)}; }
inline Ext61 subf(Ext61 x, Ext61 y) { return {sub61(x.a, y.a), sub61(x.b, y.b), sub61(x.c, y.c)}; }

// One SIMD group reads one word per input column. The first byte's
// subset table includes the constant -gamma exactly once.
kernel void leaf_from_bits(device const uint *v [[buffer(0)]],
                           device const Dual61 *lut [[buffer(1)]],
                           device Dual61 *out [[buffer(2)]], PARAM,
                           uint row [[thread_position_in_grid]]) {
    uint stride = cfg.x, word = row / 32, bit = row % 32;
    Dual61 sum = {};
    for (uint g = 0; g < cfg.y; ++g) {
        uint ix = 0;
        for (uint i = 0; i < 8; ++i)
            ix |= ((v[(8 * g + i) * stride + word] >> bit) & 1u) << i;
        Dual61 pair = lut[g * 256 + ix];
        sum.x = addf(sum.x, pair.x);
        sum.y = addf(sum.y, pair.y);
    }
    out[row] = sum;
}

inline Ext61 mulf(Ext61 x, Ext61 y) {
    ulong a = prod61(x.a, y.a) + 5ul * plus61(prod61(x.b, y.c), prod61(x.c, y.b));
    ulong b = prod61(x.a, y.b) + prod61(x.b, y.a) + 5ul * prod61(x.c, y.c);
    ulong c = prod61(x.a, y.c) + prod61(x.b, y.b) + prod61(x.c, y.a);
    return {norm61(a), norm61(b), norm61(c)};
}
inline Poly61 addp(Poly61 p, Poly61 q) { return {addf(p.x, q.x), addf(p.y, q.y), addf(p.z, q.z)}; }
inline ulong sum61(ulong x) {
    uint a = simd_sum(uint(x) & 0x3ffffffu), b = simd_sum(uint(x >> 26) & 0x3ffffffu);
    uint c = simd_sum(uint(x >> 52));
    return norm61(ulong(a) + (ulong(b) << 26) + (ulong(c & 511u) << 52) + (c >> 9));
}
inline Poly61 sump(Poly61 p) {
    return {{sum61(p.x.a), sum61(p.x.b), sum61(p.x.c)},
            {sum61(p.y.a), sum61(p.y.b), sum61(p.y.c)},
            {sum61(p.z.a), sum61(p.z.b), sum61(p.z.c)}};
}
inline ulong squash61(ulong lo, ulong hi) {
    return norm61(lo + ((hi & 0x1ffffffful) << 32) + (hi >> 29));
}

// Contracts `V'[j, 0..T-1]` (`i32`) into `Dual61 { <a, V'_j>, <d, V'_j> - gamma }` for `j < m` (`0` for `j >= m`)!
// `cfg.x = m`, `cfg.y = T`, `cfg.z = z_bias` (`127 * K + 64`).
kernel void leaf_contract_v6v7(device const int *vf [[buffer(0)]], constant ulong *coeff [[buffer(1)]],
                               constant Dual61 &bias [[buffer(2)]], constant Ext61 &gamma [[buffer(3)]],
                               device Dual61 *dst [[buffer(4)]], PARAM,
                               uint j [[thread_position_in_grid]]) {
    uint m = cfg.x, T = cfg.y, z_bias = cfg.z;
    Dual61 out = {};
    if (j < m) {
        ulong lo[6] = {}, hi[6] = {};
        for (uint t = 0; t < T; ++t) {
            uint z = uint(vf[j * T + t] + int(z_bias));
            for (uint k = 0; k < 6u; ++k) {
                ulong x = coeff[(k / 3u * T + t) * 3u + (k % 3u)];
                lo[k] += ulong(uint(x)) * z;
                hi[k] += (x >> 32) * z;
            }
        }
        Ext61 ax = subf({squash61(lo[0], hi[0]), squash61(lo[1], hi[1]), squash61(lo[2], hi[2])}, bias.x);
        Ext61 dy = subf({squash61(lo[3], hi[3]), squash61(lo[4], hi[4]), squash61(lo[5], hi[5])}, bias.y);
        out.x = ax;
        out.y = subf(dy, gamma); // <-- Enforces BOTH V7 (<a,V'><d,V'>) AND V6 (-gamma <a,V'>)!!
    }
    dst[j] = out;
}

kernel void leaf_reduce(device const Dual61 *a [[buffer(0)]], device Poly61 *partial [[buffer(1)]],
                        PARAM, IDS) {
    threadgroup Poly61 tmp[4];
    Poly61 p = {};
    for (uint j = g.x * 512u + t; j < min(cfg.x, (g.x + 1u) * 512u); j += 128u) {
        Dual61 x = a[2u * j], y = a[2u * j + 1u];
        p = addp(p, Poly61{mulf(x.x, x.y), mulf(y.x, y.y),
                           mulf(subf(y.x, x.x), subf(y.y, x.y))});
    }
    Poly61 s = sump(p);
    if (simd_is_first())
        tmp[t / 32u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u)
        partial[g.x] = addp(addp(tmp[0], tmp[1]), addp(tmp[2], tmp[3]));
}

kernel void leaf_fold(device const Dual61 *a [[buffer(0)]], device Dual61 *b [[buffer(1)]],
                      constant Ext61 &r [[buffer(2)]], PARAM, uint j [[thread_position_in_grid]]) {
    if (j >= cfg.x)
        return;
    Dual61 x = a[2u * j], y = a[2u * j + 1u];
    b[j] = {addf(x.x, mulf(subf(y.x, x.x), r)), addf(x.y, mulf(subf(y.y, x.y), r))};
}

// Accumulate `mat[i * k_grp + j] += sum_{c < chunks} rows[c * k_grp + i].x * rows[c * k_grp + j].y`
// for `k_grp in {8, 16, 32, 64, 128, 256}` (`cfg.x = live_rows`, `cfg.y = k_grp`, `cfg.z = pitch`, `cfg.w = lanes`).
kernel void leaf_gram_tile(device const Dual61 *rows [[buffer(0)]], device Ext61 *mat [[buffer(1)]],
                           PARAM, IDS) {
    uint live = cfg.x, k_grp = cfg.y, pitch = cfg.z, lanes = cfg.w;
    uint i = g.x, j = t;
    if (i >= k_grp || j >= k_grp)
        return;
    Ext61 acc = {0ul, 0ul, 0ul};
    if (pitch == lanes) {
        uint total_slots = ((live + k_grp - 1u) / k_grp) * k_grp;
        for (uint base = 0; base < total_slots; base += k_grp) {
            uint ri = base + i, rj = base + j;
            if (ri >= live || rj >= live)
                continue;
            acc = addf(acc, mulf(rows[ri].x, rows[rj].y));
        }
    } else {
        uint live_gates = live / lanes;
        uint total_vslots = live_gates * pitch;
        uint groups = (total_vslots + k_grp - 1u) / k_grp;
        for (uint c = 0; c < groups; ++c) {
            uint si = c * k_grp + i, sj = c * k_grp + j;
            uint gi = si / pitch, li = si % pitch;
            uint gj = sj / pitch, lj = sj % pitch;
            if (gi >= live_gates || gj >= live_gates || li >= lanes || lj >= lanes)
                continue;
            acc = addf(acc, mulf(rows[gi * lanes + li].x, rows[gj * lanes + lj].y));
        }
    }
    uint idx = i * k_grp + j;
    mat[idx] = addf(mat[idx], acc);
}

// ============================================================================
// 6. FastBool ZeroCheck (`eq(tau, x) * V(x) * (V(x) - 1) == 0`, [P1-3 FIX]!)
// ============================================================================
kernel void fastbool_lut_init(device const uchar *v_bytes [[buffer(0)]],
                              constant Ext61 *byte_lut [[buffer(1)]],
                              device const Ext61 *eq_hi [[buffer(2)]],
                              constant Ext61 &eq_lo_eval [[buffer(3)]],
                              device Dual61 *dst [[buffer(4)]], PARAM,
                              uint idx [[thread_position_in_grid]]) {
    // cfg.x = total_bytes (K << (sh_bits - 3)), cfg.y = active_bytes_per_col (m >> 3),
    // cfg.z = padded_bytes_per_col (m_padded >> 3), cfg.w = (sh_bits - 3)
    if (idx >= cfg.x)
        return;
    uint col = idx >> cfg.w;
    uint b_in_col = idx & ((1u << cfg.w) - 1u);
    uchar bv = (b_in_col < cfg.y) ? v_bytes[col * cfg.z + b_in_col] : uchar(0);
    dst[idx] = {byte_lut[uint(bv)], mulf(eq_lo_eval, eq_hi[idx])};
}

kernel void fastbool_zc_reduce(device const Dual61 *a [[buffer(0)]], device Poly61 *partial [[buffer(1)]],
                               PARAM, IDS) {
    // Dual61 { x = V_tilde, y = eq_tau_tilde }; degree-3 poly `e(t) * v(t) * (v(t) - 1)`!
    // Stores `(f(0), f(2), f(3))` in `Poly61 { x = at0, y = at2, z = at3 }` (`f(1)` is elided via `claim - f(0)` + Libra!).
    threadgroup Poly61 tmp[4];
    Poly61 p = {};
    Ext61 one = {1ul, 0ul, 0ul};
    for (uint j = g.x * 512u + t; j < min(cfg.x, (g.x + 1u) * 512u); j += 128u) {
        Dual61 p0 = a[2u * j], p1 = a[2u * j + 1u];
        Ext61 v0 = p0.x, e0 = p0.y;
        Ext61 dv = subf(p1.x, v0), de = subf(p1.y, e0);
        Ext61 v2 = addf(p1.x, dv), e2 = addf(p1.y, de);
        Ext61 v3 = addf(v2, dv),   e3 = addf(e2, de);
        Ext61 f0 = mulf(e0, mulf(v0, subf(v0, one)));
        Ext61 f2 = mulf(e2, mulf(v2, subf(v2, one)));
        Ext61 f3 = mulf(e3, mulf(v3, subf(v3, one)));
        p = addp(p, Poly61{f0, f2, f3});
    }
    Poly61 s = sump(p);
    if (simd_is_first())
        tmp[t / 32u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u)
        partial[g.x] = addp(addp(tmp[0], tmp[1]), addp(tmp[2], tmp[3]));
}

kernel void fastbool_zc_fold(device const Dual61 *a [[buffer(0)]], device Dual61 *b [[buffer(1)]],
                             constant Ext61 &r [[buffer(2)]], PARAM, uint j [[thread_position_in_grid]]) {
    if (j >= cfg.x)
        return;
    Dual61 x = a[2u * j], y = a[2u * j + 1u];
    b[j] = {addf(x.x, mulf(subf(y.x, x.x), r)), addf(x.y, mulf(subf(y.y, x.y), r))};
}

// One SIMD group contracts one column, key row and segment of R_36.
// The 8 x 64 key and 64 x 8 signed rotations yield all 64 coefficients.
// Each FP32 accumulator is restarted after 64 products. Convert to int
// before adding across rings, then combine the three limbs in 64 bits.
kernel void commit_r36(device const char *w [[buffer(0)]],
                       device const float *limbs [[buffer(1)]],
                       device long *parts [[buffer(2)]], PARAM, IDS) {
    threadgroup float b[64 * 8], c[3 * 64];
    uint col = g.x, k = g.y, cols = cfg.y, kb = cfg.z;
    uint first = g.z * cfg.w, last = min(first + cfg.w, cfg.x);
    int2 sums[3] = {};
    for (uint r = first; r < last; ++r) {
        device const char *src = w + (r * cols + col) * 64;
        for (uint i = t; i < 512; i += 32) {
            uint j = (i >> 3) + 8 * (i & 7);
            float v = float(src[j & 63]);
            b[i] = j < 64 ? v : -v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc[3];
#pragma unroll
        for (uint l = 0; l < 3; ++l)
            acc[l] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float *a = limbs + (r * kb + k) * (3 * 8 * 64);
#pragma unroll
        for (uint j = 0; j < 64; j += 8) {
            simdgroup_float8x8 rhs;
            simdgroup_load(rhs, b + j * 8, 8);
#pragma unroll
            for (uint l = 0; l < 3; ++l) {
                simdgroup_float8x8 lhs;
                simdgroup_load(lhs, a + l * 512 + j, 64);
                simdgroup_multiply_accumulate(acc[l], lhs, rhs, acc[l]);
            }
        }
#pragma unroll
        for (uint l = 0; l < 3; ++l)
            simdgroup_store(acc[l], c + l * 64, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0; l < 3; ++l)
            sums[l] += int2(c[l * 64 + t], c[l * 64 + t + 32]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        uint d = (t >> 3) + i * 4, h = t & 7;
        parts[(((g.z * kb + k) * 8 + d) * cols + col) * 8 + h] =
            long(sums[0][i]) + long(sums[1][i]) * 4096L + long(sums[2][i]) * 16777216L;
    }
}
