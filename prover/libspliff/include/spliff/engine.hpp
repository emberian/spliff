#pragma once
#include "libspliff.hpp"
#include <optional>

namespace spliff {

// ============================================================================
// Full-Codeword `NTT256^T` Adjoint Contraction ([P0-4 FIX]!)
//
// Contracts ALL `Rank * 256` NTT coordinates of prime `p_i` under random weights
// `cw_w[eq][0 .. Rank*256 - 1] in [1, 65535]` (`eq = 0..11`, 6 per prime ->
// `(1/65535)^6 = 2^{-96}` per prime, `2^{-192}` joint across both B4 primes!).
// ============================================================================
inline void ntt256_transpose_inplace(const NTT256 &nt, u32 *vec256) {
    u32 p = nt.p;
    int k = 255;
    for (int d = 1; d <= 128; d <<= 1) {
        for (int b = 256 - 2 * d; b >= 0; b -= 2 * d) {
            u64 w = nt.z[k--].w;
            for (int j = b; j < b + d; ++j) {
                u64 y0 = vec256[j], y1 = vec256[j + d];
                vec256[j] = u32((y0 + y1) % p);
                u64 diff = (y0 >= y1) ? (y0 - y1) : (y0 + p - y1);
                vec256[j + d] = u32((w * diff) % p);
            }
        }
    }
}

// Transpose of NTT256::inverse: satisfies `<w, INTT(y)> == <INTT^T(w), y> (mod p)`.
inline void ntt256_inv_transpose_inplace(const NTT256 &nt, u32 *vec256) {
    u32 p = nt.p;
    for (int j = 0; j < 256; ++j)
        vec256[j] = u32(u64(vec256[j]) * nt.inv_n % p);
    int k = 1;
    for (int d = 128; d; d >>= 1) {
        for (int b = 0; b < 256; b += 2 * d) {
            u64 wi = nt.z_inv[k++].w;
            for (int j = b; j < b + d; ++j) {
                u64 a = vec256[j], t = (wi * vec256[j + d]) % p;
                vec256[j] = u32((a + t) >= p ? (a + t - p) : (a + t));
                vec256[j + d] = u32(a >= t ? (a - t) : (a + p - t));
            }
        }
    }
}

struct FullCodewordV4Adjoints {
    static constexpr int N_EQS = V4FullRlcChallenges::N_EQS; // 12
    array<vector<u32>, N_EQS> a_adj; // [12][65536] in `[0, P_B4[eq & 1])`
    array<vector<u32>, N_EQS> b_adj; // [12][2 * Rank * 256] in `[0, P_B4[eq & 1])`
    array<vector<u64>, 5> j_adj;     // [5][65536] in `[0, Q36)`

    FullCodewordV4Adjoints(int Rank, const SharedBlockB4Key &b4_key,
                           const V4FullRlcChallenges &v4_rlc, bool coeff_domain_c = false,
                           bool parallel = true) {
        int row_elems = 256 * Rank;
        int blind_rings = b4_key.blind_rings;
        auto body = [&](int eq) {
            int pi = eq & 1;
            u32 p = P_B4[pi];
            vector<u32> w_cw(row_elems);
            for (int j = 0; j < row_elems; ++j) {
                i32 x = v4_rlc.cw_w[eq][j];
                w_cw[j] = x < 0 ? p - u32(-x) : u32(x);
            }
            if (coeff_domain_c) {
                for (int h = 0; h < Rank; ++h)
                    ntt256_inv_transpose_inplace(b4_key.ntt[pi], w_cw.data() + h * 256);
            }
            a_adj[eq].resize(65536);
            for (int r = 0; r < 256; ++r) {
                const u32 *af = &b4_key.freq[size_t(pi * 256 + r) * row_elems];
                u32 f_sum[256] = {};
                for (int h = 0; h < Rank; ++h) {
                    const u32 *af_h = af + h * 256;
                    const u32 *wh = w_cw.data() + h * 256;
                    for (int f = 0; f < 256; ++f)
                        f_sum[f] = u32((u64(f_sum[f]) + u64(af_h[f]) * wh[f]) % p);
                }
                ntt256_transpose_inplace(b4_key.ntt[pi], f_sum);
                std::copy_n(f_sum, 256, &a_adj[eq][r * 256]);
            }

            b_adj[eq].resize(size_t(blind_rings) * 256);
            for (int r = 0; r < blind_rings; ++r) {
                const u32 *bf = &b4_key.blind_freq[size_t(pi * blind_rings + r) * row_elems];
                u32 f_sum[256] = {};
                for (int h = 0; h < Rank; ++h) {
                    const u32 *bf_h = bf + h * 256;
                    const u32 *wh = w_cw.data() + h * 256;
                    for (int f = 0; f < 256; ++f)
                        f_sum[f] = u32((u64(f_sum[f]) + u64(bf_h[f]) * wh[f]) % p);
                }
                ntt256_transpose_inplace(b4_key.ntt[pi], f_sum);
                std::copy_n(f_sum, 256, &b_adj[eq][r * 256]);
            }
        };
        if (parallel)
            par_for(N_EQS, body);
        else
            for (int eq = 0; eq < N_EQS; ++eq)
                body(eq);
    }

    void init_bin1_adjoints(const SharedBlockBin1 &bin1_key, const ScalarBridgeChallenges &sc) {
        // Transpose one tile at a time. Decode each set bit once for
        // all five repetitions. A signed sum of 256 residues fits i64.
        for (auto &v : j_adj) v.resize(65536);
        constexpr int tile = 256;
        par_for(65536 / tile, [&](int group) {
            i64 acc[tile][5]{};
            for (int r = 0; r < 256; ++r) {
                const u32 *x = bin1_key.raw.p + size_t(r) * 4096 + group * (tile / 32);
                const u32 *d = x + 2048;
                i64 w[5];
                for (int rep = 0; rep < 5; ++rep) w[rep] = sc.v5_r[rep][r];
                for (int j = 0; j < tile / 32; ++j) {
                    for (u32 mask = x[j] & ~d[j]; mask; mask &= mask - 1) {
                        auto &row = acc[j * 32 + std::countr_zero(mask)];
                        for (int rep = 0; rep < 5; ++rep) row[rep] += w[rep];
                    }
                    for (u32 mask = d[j] & ~x[j]; mask; mask &= mask - 1) {
                        auto &row = acc[j * 32 + std::countr_zero(mask)];
                        for (int rep = 0; rep < 5; ++rep) row[rep] -= w[rep];
                    }
                }
            }
            for (int j = 0; j < tile; ++j)
                for (int rep = 0; rep < 5; ++rep)
                    j_adj[rep][group * tile + j] = q36_from_signed(acc[j][rep]);
        });
    }
};

// The sum over i in [0, n) of what `fn(i, acc)` adds to `acc`, on all threads.
// Field addition is exact, so the split does not change the result.
template <class Fn> inline K0_36 par_sum_k0(int n, Fn fn) {
    int nt = n >= 256 ? std::max(1, std::min(12, g_max_threads)) : 1;
    vector<K0_36> parts(nt);
    par_for(nt, [&](int tid) {
        K0_36 acc{};
        for (int i = int(i64(n) * tid / nt); i < int(i64(n) * (tid + 1) / nt); ++i)
            fn(i, acc);
        parts[tid] = acc;
    });
    K0_36 total{};
    for (const auto &part : parts)
        total = total + part;
    return total;
}

// Helper: build power table `[1, g, g^2, ..., g^{n-1}]` mod `Q36`:
inline void fill_pow_table_q36(u64 g, int n, vector<u64> &out) {
    out.resize(std::max(1, n));
    out[0] = 1ULL;
    for (int i = 1; i < n; ++i)
        out[i] = q36_mul(out[i - 1], g);
}

// Large block profiles have tens of millions of entries per power
// table. Factor g^i into two lookups at the same exponent, without
// retaining a dense array for every bridge challenge.
struct BlockPowers36 {
    static constexpr int stride = 16384;
    vector<u64> low, high;
    size_t length = 0;
    size_t size() const { return length; }
    u64 operator[](size_t i) const {
        return high.empty() ? low[i] : q36_mul(high[i / stride], low[i % stride]);
    }
};
inline void fill_pow_table_q36(u64 g, int n, BlockPowers36 &out) {
    out.length = n;
    out.high.clear();
    fill_pow_table_q36(g, std::min(n, BlockPowers36::stride), out.low);
    if (n > BlockPowers36::stride)
        fill_pow_table_q36(q36_mul(out.low.back(), g), (n - 1) / BlockPowers36::stride + 1, out.high);
}

// Helper: accumulate signed `coeff * val_5planes` (where `val_5planes` is at `(ring0, flat_idx)` across 5 base-85 planes)
// into a 60-limb radix-4 accumulator:
inline void accum_signed_5planes_prover(
    int base_ring0, int flat_idx, i128 signed_coeff, const auto &w0_planar, i128 *limbs60) {
    if (signed_coeff == 0)
        return;
    const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    bool neg = (signed_coeff < 0);
    u128 c_abs = neg ? u128(-signed_coeff) : u128(signed_coeff);
    int r0 = base_ring0 + (flat_idx / 64) * 5, e = flat_idx % 64;
    for (int l = 0; l < 5; ++l) {
        i64 d = w0_planar[size_t(r0 + l) * 64 + e];
        accumulate_radix4_limbs(limbs60, c_abs * p85[l], neg ? -d : d);
    }
}

template <class AddSingleFn>
inline void emit_signed_5planes_radix4(
    int base_ring0, int flat_idx, i128 signed_coeff,
    const array<Radix4ByteLut, 5> &luts5, AddSingleFn &&add_single) {
    if (signed_coeff == 0)
        return;
    const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    bool neg = (signed_coeff < 0);
    u128 c_abs = neg ? u128(-signed_coeff) : u128(signed_coeff);
    int r0 = base_ring0 + (flat_idx / 64) * 5, e = flat_idx % 64;
    for (int l = 0; l < 5; ++l) {
        u128 cp = c_abs * p85[l];
        for (int rep = 0; rep < 5; ++rep) {
            u64 w = luts5[rep].eval12(cp);
            if (neg && w != 0) w = Q36 - w;
            add_single(rep, r0 + l, e, w);
        }
    }
}

inline void accum_fp3_6limbs_prover(
    int base_ring0, int flat_off, Fp3 coeff, const auto &w0_planar,
    array<array<i128, 60>, 3> &out_limbs3) {

    const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    Fp3 two31_f = Fp3::from(1LL << 31);
    Fp3 c_hi = coeff * two31_f;
    Fp3 b_lo[3] = {coeff, {fp61_reduce(u128(5) * coeff.c), coeff.a, coeff.b},
                   {fp61_reduce(u128(5) * coeff.b), fp61_reduce(u128(5) * coeff.c), coeff.a}};
    Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                   {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};

    for (int coord = 0; coord < 3; ++coord) {
        int f0 = flat_off + 2 * coord + 0, f1 = flat_off + 2 * coord + 1;
        u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
        u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
        for (int l = 0; l < 5; ++l) {
            i64 d0 = w0_planar[size_t(base_ring0 + (f0 / 64) * 5 + l) * 64 + (f0 % 64)];
            i64 d1 = w0_planar[size_t(base_ring0 + (f1 / 64) * 5 + l) * 64 + (f1 % 64)];
            for (int c = 0; c < 3; ++c) {
                accumulate_radix4_limbs(out_limbs3[c].data(), u128(blo3[c]) * p85[l], d0);
                accumulate_radix4_limbs(out_limbs3[c].data(), u128(bhi3[c]) * p85[l], d1);
            }
        }
    }
}

template <class AddSingleFn>
inline void emit_fp3_6limbs_radix4(
    int base_ring0, int flat_off, Fp3 coeff, int eq_idx0,
    const ScalarBridgeChallenges &sc, AddSingleFn &&add_single) {

    const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    Fp3 two31_f = Fp3::from(1LL << 31);
    Fp3 c_hi = coeff * two31_f;
    Fp3 b_lo[3] = {coeff, {fp61_reduce(u128(5) * coeff.c), coeff.a, coeff.b},
                   {fp61_reduce(u128(5) * coeff.b), fp61_reduce(u128(5) * coeff.c), coeff.a}};
    Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                   {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};

    for (int coord = 0; coord < 3; ++coord) {
        int f0 = flat_off + 2 * coord + 0, f1 = flat_off + 2 * coord + 1;
        u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
        u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
        for (int l = 0; l < 5; ++l) {
            int r0 = base_ring0 + (f0 / 64) * 5 + l, e0 = f0 % 64;
            int r1 = base_ring0 + (f1 / 64) * 5 + l, e1 = f1 % 64;
            for (int rep = 0; rep < 5; ++rep) {
                u64 w0 = 0ULL, w1 = 0ULL;
                for (int c = 0; c < 3; ++c) {
                    w0 = q36_add(w0, radix4_term_weight_q36(u128(blo3[c]) * p85[l],
                                                            sc.p61_limb_w[rep][eq_idx0 + c]));
                    w1 = q36_add(w1, radix4_term_weight_q36(u128(bhi3[c]) * p85[l],
                                                            sc.p61_limb_w[rep][eq_idx0 + c]));
                }
                add_single(rep, r0, e0, w0);
                add_single(rep, r1, e1, w1);
            }
        }
    }
}

// ============================================================================
// Post-`u_3` Exact Block Dot-Products (`D_C, D_Z_v4, D_R_v4`) + 12 Full-Codeword `V4` Carries!
//   Every block dot-product has `|sum| <= 5.64e9 < (Q36 - 1) / 2 = 34.36e9` OVER `Z`!
// ============================================================================
inline void pack_v4_full_carries_prover(
    int K, int T, int B, int Rank, const PlanarHop0Layout &h0,
    const FullCodewordV4Adjoints &v4_adj, const V4FullRlcChallenges &v4_rlc,
    const Int8Folder &folder, auto &w0_planar) {

    constexpr int N_EQS = V4FullRlcChallenges::N_EQS; // 12
    const i128 p85[6] = {1LL, 85LL, 7225LL, 614125LL, 52200625LL, 4437053125LL};
    const int cw = h0.cw, cw64 = cw / 64, row_elems = 256 * Rank;
    const int n_cg = row_elems / 64;
    const int blind_rings = 2 * Rank;
    const int rf_rings_per_bt = (blind_rings * 256 / 64) * 6;
    const int rings_per_col = (B * 65536) / 64;

    // 1. Compute `D_C[eq < 12, b < B, a < K, l < 5] = sum_{j < row_elems} cw_w[eq][j] * C_{b,a,l}[pi, j]` (`<= 5.64e9`!):
    // K is a multiple of 64. A tile therefore owns exactly five
    // complete rings per equation, even across block boundaries.
    SPLIFF_CHECK(K % 64 == 0);
    par_for(B * K / 64, [&](int tile) {
        i64 dc[N_EQS][5 * 64];
        vector<i8> c_buf;
        for (int i = 0; i < 64; ++i) {
            int c_blk_ring0 = (tile * 64 + i) * cw64 * 5;
            auto image = planar_range(w0_planar, c_blk_ring0, cw64 * 5, c_buf);
            for (int eq = 0; eq < N_EQS; ++eq) {
                int pi = eq & 1;
                int cg0 = (pi * row_elems) / 64;
                const auto *cw_w = v4_rlc.cw_w[eq].data();
                i64 s_l[5] = {};
                for (int cg = 0; cg < n_cg; ++cg) {
                    int r0 = (cg0 + cg) * 5;
                    const auto *w64 = cw_w + cg * 64;
                    for (int l = 0; l < 5; ++l) {
                        const i8 *cp = image + size_t(r0 + l) * 64;
                        i64 acc = 0;
                        for (int e = 0; e < 64; ++e)
                            acc += i64(w64[e]) * i64(cp[e]);
                        s_l[l] += acc;
                    }
                }
                std::copy_n(s_l, 5, &dc[eq][i * 5]);
            }
        }
        for (int eq = 0; eq < N_EQS; ++eq)
            for (int j = 0; j < 5; ++j) {
                int gb = (eq * (B * K / 64) + tile) * 5 + j;
                pack_ring_planar_i64(&dc[eq][j * 64], 5, &w0_planar[size_t(h0.r_dc_start + gb * 5) * 64]);
            }
    });

    // 2. Compute `D_Z_v4[eq < 16, bt < B*T, l < 3, m < 4]` & `D_R_v4[eq < 16, bt < B*T, l < 6, m < 4]` (`9`-bit limbs `<= 1.406e9 < (85^5-1)/2`!):
    int n_dz_pad = (h0.r_dz4 / 5) * 64;
    int n_dr_pad = (h0.r_dr4 / 5) * 64;
    vector<i64> dz_flat(n_dz_pad, 0LL), dr_flat(n_dr_pad, 0LL);
    par_for(B * T, [&](int bt) {
        int b = bt / T, t = bt % T;
        int z_base = h0.r_z_start + (t * rings_per_col + b * 1024) * 3;
        vector<i8> z_buf;
        auto digits = planar_range(w0_planar, z_base, 3 * 1024, z_buf);
        int rf_base = h0.r_rfold_start + bt * rf_rings_per_bt;
        for (int eq = 0; eq < N_EQS; ++eq) {
            const u32 *aa = v4_adj.a_adj[eq].data();
            i64 sz[3][4] = {};
            for (int rb = 0; rb < 1024; ++rb) {
                const i8 *z0 = digits + rb * 3 * 64;
                const i8 *z1 = z0 + 64;
                const i8 *z2 = z1 + 64;
                const u32 *a64 = aa + rb * 64;
                for (int e = 0; e < 64; ++e) {
                    u32 v = a64[e];
                    i64 m0 = v & 511u, m1 = (v >> 9) & 511u, m2 = (v >> 18) & 511u, m3 = (v >> 27);
                    i64 d0 = z0[e], d1 = z1[e], d2 = z2[e];
                    sz[0][0] += m0 * d0; sz[0][1] += m1 * d0; sz[0][2] += m2 * d0; sz[0][3] += m3 * d0;
                    sz[1][0] += m0 * d1; sz[1][1] += m1 * d1; sz[1][2] += m2 * d1; sz[1][3] += m3 * d1;
                    sz[2][0] += m0 * d2; sz[2][1] += m1 * d2; sz[2][2] += m2 * d2; sz[2][3] += m3 * d2;
                }
            }
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 4; ++m)
                    dz_flat[(eq * (B * T) + bt) * 12 + l * 4 + m] = sz[l][m];

            const u32 *ba = v4_adj.b_adj[eq].data();
            i64 sr[6][4] = {};
            for (int rg = 0; rg < blind_rings * 4; ++rg) {
                const u32 *b64 = ba + rg * 64;
                for (int l = 0; l < 6; ++l) {
                    const i8 *rp = &w0_planar[size_t(rf_base + rg * 6 + l) * 64];
                    for (int e = 0; e < 64; ++e) {
                        u32 v = b64[e];
                        i64 d = rp[e];
                        sr[l][0] += i64(v & 511u) * d;
                        sr[l][1] += i64((v >> 9) & 511u) * d;
                        sr[l][2] += i64((v >> 18) & 511u) * d;
                        sr[l][3] += i64(v >> 27) * d;
                    }
                }
            }
            for (int l = 0; l < 6; ++l)
                for (int m = 0; m < 4; ++m)
                    dr_flat[(eq * (B * T) + bt) * 24 + l * 4 + m] = sr[l][m];
        }
    });
    for (int gb = 0; gb < h0.r_dz4 / 5; ++gb)
        pack_ring_planar_i64(&dz_flat[gb * 64], 5, &w0_planar[size_t(h0.r_dz4_start + gb * 5) * 64]);
    for (int gb = 0; gb < h0.r_dr4 / 5; ++gb)
        pack_ring_planar_i64(&dr_flat[gb * 64], 5, &w0_planar[size_t(h0.r_dr4_start + gb * 5) * 64]);

    // 3. Pack the 16 `60`-limb radix-4 carry chains over `(D_Z_v4, D_R_v4, D_C)`:
    par_for(N_EQS, [&](int eq) {
        u32 p = P_B4[eq & 1];
        array<i128, 60> limbs = {};
        for (int bt = 0; bt < B * T; ++bt) {
            i128 w_bt = i128(v4_rlc.bt_w[eq][bt]);
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 4; ++m) {
                    i128 coeff = w_bt * p85[l] * (i128(1) << (9 * m));
                    accum_signed_5planes_prover(h0.r_dz4_start, (eq * (B * T) + bt) * 12 + l * 4 + m,
                                                coeff, w0_planar, limbs.data());
                }
            for (int l = 0; l < 6; ++l)
                for (int m = 0; m < 4; ++m) {
                    i128 coeff = w_bt * p85[l] * (i128(1) << (9 * m));
                    accum_signed_5planes_prover(h0.r_dr4_start, (eq * (B * T) + bt) * 24 + l * 4 + m,
                                                coeff, w0_planar, limbs.data());
                }
        }
        for (int b = 0; b < B; ++b)
            for (int a = 0; a < K; ++a) {
                i128 asum = 0;
                for (int t = 0; t < T; ++t)
                    asum -= i128(v4_rlc.bt_w[eq][b * T + t]) * i128(folder.alpha[a * T + t]);
                int bk = b * K + a;
                for (int l = 0; l < 5; ++l)
                    accum_signed_5planes_prover(h0.r_dc_start, (eq * (B * K) + bk) * 5 + l,
                                                asum * p85[l], w0_planar, limbs.data());
            }
        pack_exact_radix4_carries(limbs, p, 0ULL,
                                  &w0_planar[size_t(h0.r_v4_carries_start + eq * 5) * 64]);
    });
}

// For streamed V8 let u_i = (1-r_top) eq_lane[i] adj_w[i]. Store
//   D[c,b,t,l,m] = sum_{i in b} digit_512(u_i[c],m) digit_85(Z_it,l).
// One D is bounded by 65536*511*42 = 1,406,533,632. Reconstruct in Fp3
// with the two weights mix[t] X^c 85^l 512^m. Each coordinate is reduced
// modulo p61 BEFORE multiplying by the five base-85 planes of D, so the
// radix-4 LUT inputs fit in 87 bits. This changes the integer carries.
// Both endpoints still use the original independent mixers.
struct SharedV8 {
    using Coeff = array<u64, 6>;
    using Weights = array<array<u64, 5>, 5>; // [D plane][repetition]
    int width;
    vector<Coeff> coeff;
    vector<Weights> weights;

    SharedV8(std::span<const Fp3> a, std::span<const Fp3> d)
        : width(int(a.size()) * 21), coeff(3 * width) {
        SPLIFF_CHECK(a.size() == d.size());
        for (int c = 0; c < 3; ++c)
            for (int t = 0; t < int(a.size()); ++t)
                for (int lm = 0; lm < 21; ++lm) {
                    static constexpr i64 powers[] = {1, 85, 7225};
                    u64 basis[3]{};
                    basis[c] = fp61_reduce(u128(powers[lm / 7]) << (9 * (lm % 7)));
                    Fp3 f{basis[0], basis[1], basis[2]};
                    auto x = a[t] * f, y = d[t] * f;
                    coeff[c * width + t * 21 + lm] = {x.a, x.b, x.c, y.a, y.b, y.c};
                }
    }

    // The public weights repeat for every block within each coordinate.
    void prepare(const auto &luts) {
        weights.resize(coeff.size());
        for (int i = 0; i < int(coeff.size()); ++i) {
            u64 pow = 1;
            for (int l = 0; l < 5; ++l, pow *= 85)
                for (int rep = 0; rep < 5; ++rep) {
                    u64 w = 0;
                    for (int j = 0; j < 6; ++j)
                        w += luts[j][rep].eval12(u128(coeff[i][j]) * pow);
                    weights[i][l][rep] = q36_reduce(w);
                }
        }
    }
    const Weights &at(int i, int blocks) const {
        return weights[(i / (blocks * width)) * width + i % width];
    }

    void pack(const WorkloadShape &sh, const PlanarHop0Layout &h0, const KroneckerAdjointWeights &kw,
              Fp3 scale, const auto &w0, vector<i64> &out) const {
        vector<Fp3> lane(sh.lanes);
        for (int k = 0; k < sh.lanes; ++k) lane[k] = scale * kw.eq_lane[k];
        // Traverse all columns together. Each task owns an entire block
        // of D and decomposes each active row once, including partial lanes.
        par_for(sh.B_blks, [&](int b) {
            vector<i32> sums(3 * width);
            vector<i8> digits(size_t(sh.T) * 3 * 64);
            int base = b * sh.H_blk, end = std::min(sh.m, base + sh.H_blk);
            int gate = base / sh.lanes, k = base % sh.lanes;
            for (int i = base; i < end; ++i) {
                if (i % 64 == 0) {
                    for (int t = 0; t < sh.T; ++t) {
                        int start = h0.r_z_start + (t * (sh.m_padded / 64) + i / 64) * 3;
                        for (int l = 0; l < 3; ++l) {
                            auto dst = digits.data() + (3 * t + l) * 64;
                            auto src = planar_ring(w0, start + l, dst);
                            if (src != dst) std::copy_n(src, 64, dst);
                        }
                    }
                }
                auto u = kw.adj_w[gate] * lane[k];
                if (++k == sh.lanes) { k = 0; ++gate; }
                if (u == Fp3{}) continue;
                u64 coords[] = {u.a, u.b, u.c};
                i32 limbs[3][7];
                for (int c = 0; c < 3; ++c)
                    for (int m = 0; m < 7; ++m)
                        limbs[c][m] = (coords[c] >> (m * 9)) & 511;
                for (int t = 0; t < sh.T; ++t)
                    for (int l = 0; l < 3; ++l) {
                        int z = digits[(3 * t + l) * 64 + i % 64];
                        for (int c = 0; c < 3; ++c)
                            for (int m = 0; m < 7; ++m)
                                sums[c * width + t * 21 + l * 7 + m] += z * limbs[c][m];
                    }
            }
            for (int c = 0; c < 3; ++c)
                std::copy_n(sums.data() + c * width, width, out.data() + (c * sh.B_blks + b) * width);
        });
    }

    void accumulate(int blocks, int base, const auto &w0, auto &x, auto &y) const {
        // Sum each *plane* across blocks. Summing reconstructed D's before
        // radix decomposition would change the individual carry equations.
        for (int i = 0; i < 3 * width; ++i) {
            i64 digits[5]{};
            for (int b = 0; b < blocks; ++b) {
                int j = ((i / width) * blocks + b) * width + i % width;
                for (int p = 0; p < 5; ++p)
                    digits[p] += w0[size_t(base + (j / 64) * 5 + p) * 64 + j % 64];
            }
            u64 pow = 1;
            for (int p = 0; p < 5; ++p, pow *= 85)
                for (int c = 0; c < 6; ++c)
                    accumulate_radix4_limbs((c < 3 ? x[c] : y[c-3]).data(), u128(coeff[i][c]) * pow, digits[p]);
        }
    }
};

// Single-circuit prime61 carries, committed in u3 before the V4 draw.
inline void pack_single_p61_carries_prover(
    const WorkloadShape &sh, u8 arm_mode, const PlanarHop0Layout &h0,
    const Int8Folder &folder, const KroneckerAdjointWeights &kw,
    std::span<const Fp3> mix_a, std::span<const Fp3> mix_d, Fp3 gamma_v6,
    Fp3 r_top_zk, Fp3 coeff_mp, Fp3 coeff_mq,
    const vector<Fp3> &r_fastbool_col, Fp3 eq_tau_at_r_fb,
    const SuccinctProofWire &proof, auto &w0_planar) {

    const u128 p85_u[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    const i128 p85_s[3] = {1LL, 85LL, 7225LL};
    const int K = sh.K, T = sh.T, B = sh.B_blks, rings_per_col = sh.m_padded / 64;
    const int masks_ring0 = h0.r_u1_c;
    const int g_ring0 = h0.r_u2_start + h0.r_u2_y;
    const int c_ring0 = h0.r_p61_carries_start;
    Fp3 scale_data = Fp3::one() - r_top_zk;

    int n_v8_coords = (arm_mode == 0) ? 6 : 3;
    int n_dv8_pad = (h0.r_dv8 / 5) * 64;
    vector<i64> dv8_flat(n_dv8_pad, 0LL);

    // 1. Compute exact 9-bit block sums `D_Z_v8[c < n_v8_coords, bt < B*T, l < 3, m < 7]` (`<= 1.406e9 < (85^5-1)/2`!):
    vector<Fp3> p_ka(size_t(sh.lanes) * T), p_kd(size_t(sh.lanes) * T);
    for (int k = 0; k < sh.lanes; ++k)
        for (int t = 0; t < T; ++t) {
            p_ka[k * T + t] = (arm_mode == 0 ? scale_data : Fp3::one()) * kw.eq_lane[k] * mix_a[t];
            if (arm_mode == 0)
                p_kd[k * T + t] = scale_data * kw.eq_lane[k] * mix_d[t];
        }

    if (h0.shared_v8) {
        SPLIFF_CHECK(arm_mode == 0);
        SharedV8(mix_a, mix_d).pack(sh, h0, kw, scale_data, w0_planar, dv8_flat);
    } else par_for(B * T, [&](int bt) {
        int b = bt / T, t = bt % T;
        int row_start = b * 65536, row_end = std::min(sh.m, (b + 1) * 65536);
        if (row_start >= row_end)
            return;
        int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
        i64 acc[6][3][7] = {}; // [c < 6][l < 3][m < 7]
        for (int row = row_start; row < row_end; ++row) {
            int j = row / sh.lanes, k = row % sh.lanes;
            Fp3 aw = kw.adj_w[j];
            if (aw == Fp3::zero()) continue;
            int rb = row >> 6, e = row & 63;
            i64 d0 = w0_planar[size_t(z_col_ring0 + rb * 3 + 0) * 64 + e];
            i64 d1 = w0_planar[size_t(z_col_ring0 + rb * 3 + 1) * 64 + e];
            i64 d2 = w0_planar[size_t(z_col_ring0 + rb * 3 + 2) * 64 + e];
            Fp3 fa = aw * p_ka[k * T + t];
            u64 f6[6] = {fa.a, fa.b, fa.c, 0, 0, 0};
            if (arm_mode == 0) {
                Fp3 fd = aw * p_kd[k * T + t];
                f6[3] = fd.a; f6[4] = fd.b; f6[5] = fd.c;
            }
            for (int c = 0; c < n_v8_coords; ++c) {
                u64 v = f6[c];
                for (int m = 0; m < 7 && v != 0; ++m, v >>= 9) {
                    i64 wm = i64(v & 511ULL);
                    acc[c][0][m] += wm * d0;
                    acc[c][1][m] += wm * d1;
                    acc[c][2][m] += wm * d2;
                }
            }
        }
        for (int c = 0; c < n_v8_coords; ++c)
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 7; ++m)
                    dv8_flat[(c * (B * T) + bt) * 21 + l * 7 + m] = acc[c][l][m];
    });
    for (int gb = 0; gb < h0.r_dv8 / 5; ++gb)
        pack_ring_planar_i64(&dv8_flat[gb * 64], 5, &w0_planar[size_t(h0.r_dv8_start + gb * 5) * 64]);

    // 2. Pack `60`-limb radix-4 carries over `D_Z_v8` (`O(B * T)` instead of `O(m * T)`!):
    if (arm_mode == 0) {
        array<array<i128, 60>, 3> lx = {}, ly = {};
        if (h0.shared_v8)
            SharedV8(mix_a, mix_d).accumulate(B, h0.r_dv8_start, w0_planar, lx, ly);
        else for (int bt = 0; bt < B * T; ++bt)
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 7; ++m) {
                    i128 coeff = p85_s[l] * (i128(1) << (9 * m));
                    for (int c = 0; c < 3; ++c) {
                        accum_signed_5planes_prover(h0.r_dv8_start, (c * (B * T) + bt) * 21 + l * 7 + m,
                                                    coeff, w0_planar, lx[c].data());
                        accum_signed_5planes_prover(h0.r_dv8_start, ((3 + c) * (B * T) + bt) * 21 + l * 7 + m,
                                                    coeff, w0_planar, ly[c].data());
                    }
                }
        accum_fp3_6limbs_prover(masks_ring0, 6, coeff_mp, w0_planar, lx);
        accum_fp3_6limbs_prover(masks_ring0, 12, coeff_mq, w0_planar, ly);

        Fp3 rhs_x = proof.stage1_end.x - scale_data * (kw.pub_in_term_a - kw.expected_out_a);
        Fp3 rhs_y = proof.stage1_end.y -
                    scale_data * (kw.pub_in_term_d - kw.expected_out_d - gamma_v6 * kw.active_gate_sum);
        u64 rx3[3] = {rhs_x.a, rhs_x.b, rhs_x.c}, ry3[3] = {rhs_y.a, rhs_y.b, rhs_y.c};
        for (int c = 0; c < 3; ++c) {
            pack_exact_radix4_carries(lx[c], PRIME61, rx3[c], &w0_planar[size_t(c_ring0 + c * 5) * 64]);
            pack_exact_radix4_carries(ly[c], PRIME61, ry3[c], &w0_planar[size_t(c_ring0 + (3 + c) * 5) * 64]);
        }

        array<array<i128, 60>, 3> lcl = {};
        accum_fp3_6limbs_prover(masks_ring0, 0, Fp3::one(), w0_planar, lcl);
        vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
        for (int a = 0; a < K; ++a)
            for (int t = 0; t < T; ++t) {
                Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
                A_ma[a] = A_ma[a] + fal * mix_a[t];
                A_md[a] = A_md[a] + fal * mix_d[t];
                A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
            }
        for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) {
                Fp3 wg = A_ma[a] * A_md[b];
                if (a == b) wg = wg + A_mg[a];
                u64 g3[3] = {wg.a, wg.b, wg.c};
                int flat = a * K + b;
                for (int l = 0; l < 5; ++l) {
                    i64 d = w0_planar[size_t(g_ring0 + (flat / 64) * 5 + l) * 64 + (flat % 64)];
                    for (int c = 0; c < 3; ++c)
                        accumulate_radix4_limbs(lcl[c].data(), u128(g3[c]) * p85_u[l], d);
                }
            }
        u64 rcl3[3] = {proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(lcl[c], PRIME61, rcl3[c], &w0_planar[size_t(c_ring0 + (6 + c) * 5) * 64]);
    } else {
        auto eq_col_fb = build_eq_fp3(r_fastbool_col);

        array<array<i128, 60>, 3> lx = {};
        accum_fp3_6limbs_prover(masks_ring0, 6, coeff_mp, w0_planar, lx);
        for (int a = 0; a < K; ++a)
            accum_fp3_6limbs_prover(g_ring0, a * 6, scale_data * eq_col_fb[a], w0_planar, lx);
        u64 rx3[3] = {proof.stage1_end.x.a, proof.stage1_end.x.b, proof.stage1_end.x.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(lx[c], PRIME61, rx3[c], &w0_planar[size_t(c_ring0 + c * 5) * 64]);

        array<array<i128, 60>, 3> ly = {};
        accum_fp3_6limbs_prover(masks_ring0, 12, coeff_mq, w0_planar, ly);
        for (int a = 0; a < K; ++a)
            accum_fp3_6limbs_prover(g_ring0, a * 6, scale_data * eq_col_fb[a], w0_planar, ly);
        Fp3 rhs_y_fb = proof.stage1_end.y - scale_data * eq_tau_at_r_fb;
        u64 ry3[3] = {rhs_y_fb.a, rhs_y_fb.b, rhs_y_fb.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(ly[c], PRIME61, ry3[c], &w0_planar[size_t(c_ring0 + (3 + c) * 5) * 64]);

        array<array<i128, 60>, 3> lzv = {};
        for (int bt = 0; bt < B * T; ++bt)
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 7; ++m) {
                    i128 coeff = p85_s[l] * (i128(1) << (9 * m));
                    for (int c = 0; c < 3; ++c)
                        accum_signed_5planes_prover(h0.r_dv8_start, (c * (B * T) + bt) * 21 + l * 7 + m,
                                                    coeff, w0_planar, lzv[c].data());
                }
        for (int a = 0; a < K; ++a) {
            Fp3 neg_am = Fp3::zero();
            for (int t = 0; t < T; ++t)
                neg_am = neg_am - Fp3::from(folder.alpha[a * T + t]) * mix_a[t];
            accum_fp3_6limbs_prover(g_ring0, a * 6, neg_am, w0_planar, lzv);
        }
        Fp3 rhs_zv = kw.expected_out_a - kw.pub_in_term_a;
        u64 rzv3[3] = {rhs_zv.a, rhs_zv.b, rhs_zv.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(lzv[c], PRIME61, rzv3[c], &w0_planar[size_t(c_ring0 + (6 + c) * 5) * 64]);

        array<array<i128, 60>, 3> lcl = {};
        accum_fp3_6limbs_prover(masks_ring0, 0, Fp3::one(), w0_planar, lcl);
        u64 rcl3[3] = {proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(lcl[c], PRIME61, rcl3[c], &w0_planar[size_t(c_ring0 + (9 + c) * 5) * 64]);
    }
}

inline array<u64, 5> compute_single_hop0_rhs(
    u8 arm_mode, const KroneckerAdjointWeights &kw, Fp3 gamma_v6, Fp3 r_top_zk,
    Fp3 eq_tau_at_r_fb, const SuccinctProofWire &proof, const ScalarBridgeChallenges &sc) {

    array<u64, 5> rhs = {};
    Fp3 scale_data = Fp3::one() - r_top_zk;
    if (arm_mode == 0) {
        Fp3 rhs_x = proof.stage1_end.x - scale_data * (kw.pub_in_term_a - kw.expected_out_a);
        Fp3 rhs_y = proof.stage1_end.y -
                    scale_data * (kw.pub_in_term_d - kw.expected_out_d - gamma_v6 * kw.active_gate_sum);
        u64 eq_rhs[9] = {
            rhs_x.a, rhs_x.b, rhs_x.c,
            rhs_y.a, rhs_y.b, rhs_y.c,
            proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c,
        };
        for (int rep = 0; rep < 5; ++rep)
            for (int eq = 0; eq < 9; ++eq)
                rhs[rep] = q36_add(rhs[rep], radix4_term_weight_q36(eq_rhs[eq], sc.p61_limb_w[rep][eq]));
    } else {
        Fp3 rhs_y_fb = proof.stage1_end.y - scale_data * eq_tau_at_r_fb;
        Fp3 rhs_zv = kw.expected_out_a - kw.pub_in_term_a;
        u64 eq_rhs[12] = {
            proof.stage1_end.x.a, proof.stage1_end.x.b, proof.stage1_end.x.c,
            rhs_y_fb.a, rhs_y_fb.b, rhs_y_fb.c,
            rhs_zv.a, rhs_zv.b, rhs_zv.c,
            proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c,
        };
        for (int rep = 0; rep < 5; ++rep)
            for (int eq = 0; eq < 12; ++eq)
                rhs[rep] = q36_add(rhs[rep], radix4_term_weight_q36(eq_rhs[eq], sc.p61_limb_w[rep][eq]));
    }
    return rhs;
}

// ============================================================================
// Kronecker-Factored Prover Bridge Population (`< 8 ms`, ZERO `Radix4` on `C` or `Z`!)
// ============================================================================
// Both single-cone and DAG layouts start with the same block-major C
// table. Use one implementation of the signed codeword weights on each
// side, including all N_EQS / 2 equations for the corresponding prime.
inline void add_dc_prover_weights(int blocks, const PlanarHop0Layout &h0,
                                  const V4FullRlcChallenges &v4_rlc,
                                  const auto &pw_dc, ProverHop0BridgeBuf &out) {
    constexpr int N_EQS = V4FullRlcChallenges::N_EQS;
    const int cw64 = h0.cw / 64, row_elems = h0.cw / 2, n_cg = row_elems / 64, per_block = cw64 * 5;
    // Only the blocks whose rings the buffer holds.
    int first = out.u1_lo / per_block, last = std::min(blocks, (out.u1_hi + per_block - 1) / per_block);
    out.each(first, last, [&](int bk) {
        int c_blk_ring0 = bk * per_block;
        for (int pi = 0; pi < 2; ++pi) {
            int cg0 = (pi * row_elems) / 64;
            u64 g_sum[5][5][N_EQS / 2] = {}; // [rep][l][m < N_EQS / 2]
            for (int rep = 0; rep < 5; ++rep)
                for (int l = 0; l < 5; ++l)
                    for (int m = 0; m < N_EQS / 2; ++m)
                        g_sum[rep][l][m] = pw_dc[rep][((pi + 2 * m) * (blocks) + bk) * 5 + l];

            for (int cg = 0; cg < n_cg; ++cg) {
                int r0 = c_blk_ring0 + (cg0 + cg) * 5;
                u64 *dst[5][5] = {}; // [l][rep]
                bool any = false;
                for (int l = 0; l < 5; ++l)
                    if (out.has(r0 + l)) {
                        any = true;
                        for (int rep = 0; rep < 5; ++rep)
                            dst[l][rep] = out.at(rep, r0 + l);
                    }
                if (!any)
                    continue;
                for (int e = 0; e < 64; ++e) {
                    u64 coords[N_EQS / 2];
                    for (int m = 0; m < N_EQS / 2; ++m)
                        coords[m] = q36_from_signed(v4_rlc.cw_w[pi + 2 * m][cg * 64 + e]);
                    for (int l = 0; l < 5; ++l) {
                        if (!dst[l][0])
                            continue;
                        for (int rep = 0; rep < 5; ++rep) {
                            u128 ws = 0;
                            for (int m = 0; m < N_EQS / 2; ++m)
                                ws += u128(g_sum[rep][l][m]) * coords[m];
                            dst[l][rep][e] = q36_reduce(u128(dst[l][rep][e]) + ws);
                        }
                    }
                }
            }
        }
    });
}

template<class RingWeight>
inline K0_36 contract_dc_verifier(int blocks, const PlanarHop0Layout &h0,
                                  const V4FullRlcChallenges &v4_rlc,
                                  const auto &pw_dc,
                                  const array<array<K0_36, 64>, 5> &eq_c64, RingWeight ring_wt,
                                  const RepeatedRingWeights *repeated = nullptr) {
    constexpr int N_EQS = V4FullRlcChallenges::N_EQS;
    const int cw64 = h0.cw / 64, row_elems = h0.cw / 2, n_cg = row_elems / 64;
    K0_36 total{};
    // `Kc_cg[rep][pi][cg]` (`rep < 5, pi < 2, cg < n_cg`):
    array<array<vector<K0_36>, 2>, 5> Kc_cg;
    for (int rep = 0; rep < 5; ++rep) {
        u64 g_step2 = pw_dc[rep].size() > size_t(10 * blocks)
                          ? pw_dc[rep][10 * blocks]
                          : q36_mul(pw_dc[rep][5 * blocks], pw_dc[rep][5 * blocks]);
        u64 g_m[N_EQS / 2];
        g_m[0] = 1ULL;
        for (int m = 1; m < N_EQS / 2; ++m) g_m[m] = q36_mul(g_m[m - 1], g_step2);
        u64 g_pi1 = pw_dc[rep][5 * blocks];

        for (int pi = 0; pi < 2; ++pi) {
            u64 p_mult = (pi == 0) ? 1ULL : g_pi1;
            Kc_cg[rep][pi].assign(n_cg, K0_36::zero());
            for (int cg = 0; cg < n_cg; ++cg) {
                u128 acc8[8] = {};
                for (int e = 0; e < 64; ++e) {
                    u128 ws = 0;
                    for (int m = 0; m < N_EQS / 2; ++m)
                        ws += u128(g_m[m]) * q36_from_signed(v4_rlc.cw_w[pi + 2 * m][cg * 64 + e]);
                    u64 wt = q36_mul(p_mult, q36_reduce(ws));
                    const u64 *ec = eq_c64[rep][e].c.data();
                    for (int d = 0; d < 8; ++d) acc8[d] += u128(ec[d]) * wt;
                }
                for (int d = 0; d < 8; ++d) Kc_cg[rep][pi][cg].c[d] = q36_reduce(acc8[d]);
            }
        }
    }

    // Accumulate `sum_{bk < B*K} (g_dc^5)^bk * sum_{l < 5} g_dc^l * ring_wt(r0 + l)` per `(rep, pi, cg)`:
    if (repeated) {
        array<K0_36, 5> partial{};
        par_for(5, [&](int rep) {
            auto w = repeated->fold([&](int bk) { return pw_dc[rep][5 * bk]; });
            for (int cg = 0; cg < cw64; ++cg) {
                K0_36 f{};
                for (int l = 0; l < 5; ++l)
                    f = f + w[5 * cg + l].scale(pw_dc[rep][l]);
                partial[rep] = partial[rep] + f * Kc_cg[rep][cg / n_cg][cg % n_cg];
            }
        });
        for (auto x : partial) total = total + x;
        return total;
    }
    for (int pi = 0; pi < 2; ++pi) {
        int cg0 = (pi * row_elems) / 64;
        vector<array<K0_36, 5>> sum_cg_rep(n_cg);
        for (auto &a5 : sum_cg_rep) a5.fill(K0_36::zero());
        int nt = blocks >= 64 ? std::max(1, std::min(12, g_max_threads)) : 1;
        vector<vector<array<K0_36, 5>>> parts(nt, sum_cg_rep);
        par_for(nt, [&](int tid) {
            auto &mine = parts[tid];
            for (int bk = int(i64(blocks) * tid / nt); bk < int(i64(blocks) * (tid + 1) / nt); ++bk) {
                int c_blk_ring0 = bk * cw64 * 5;
                u64 pw[5][5];
                for (int rep = 0; rep < 5; ++rep)
                    for (int l = 0; l < 5; ++l)
                        pw[rep][l] = pw_dc[rep][bk * 5 + l];
                for (int cg = 0; cg < n_cg; ++cg) {
                    int r0 = c_blk_ring0 + (cg0 + cg) * 5;
                    K0_36 rw5[5] = {ring_wt(r0 + 0), ring_wt(r0 + 1), ring_wt(r0 + 2),
                                    ring_wt(r0 + 3), ring_wt(r0 + 4)};
                    for (int rep = 0; rep < 5; ++rep) {
                        K0_36 loc = K0_36::zero();
                        for (int l = 0; l < 5; ++l)
                            loc = loc + rw5[l].scale(pw[rep][l]);
                        mine[cg][rep] = mine[cg][rep] + loc;
                    }
                }
            }
        });
        for (const auto &part : parts)
            for (int cg = 0; cg < n_cg; ++cg)
                for (int rep = 0; rep < 5; ++rep)
                    sum_cg_rep[cg][rep] = sum_cg_rep[cg][rep] + part[cg][rep];
        for (int cg = 0; cg < n_cg; ++cg)
            for (int rep = 0; rep < 5; ++rep)
                total = total + sum_cg_rep[cg][rep] * Kc_cg[rep][pi][cg];
    }
    return total;
}

// The scalar bridge weights of a single circuit. Everything that depends
// only on the challenges is computed once. `fill` then adds the weights of
// the rings a buffer holds, so the same code serves a buffer of every ring
// and a tile of a few thousand.
struct SingleProverBridge {
    static constexpr int N_EQS = V4FullRlcChallenges::N_EQS; // 12
    static constexpr u64 p85_6[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};
    static constexpr u128 p85_u128[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    static constexpr i128 p85_s[6] = {1LL, 85LL, 7225LL, 614125LL, 52200625LL, 4437053125LL};

    const WorkloadShape &sh;
    const u8 arm_mode;
    const PlanarHop0Layout &h0;
    const V4FullRlcChallenges &v4_rlc;
    const Int8Folder &folder;
    const KroneckerAdjointWeights &kw;
    const ScalarBridgeChallenges &sc;
    const Fp3 coeff_mp, coeff_mq, scale_data;
    const int n_p61_eqs, n_v8_coords, v8_eq_base;
    FullCodewordV4Adjoints adj;
    vector<array<Radix4ByteLut, 5>> v4_luts, p61_luts;
    array<array<array<u64, 60>, 5>, N_EQS> v4_lw;
    array<array<array<u64, 60>, 5>, 12> p61_lw;
    u64 p61_rhs_vals[12] = {};
    array<BlockPowers36, 5> pw_dc, pw_dz4, pw_dr4, pw_dv8;
    std::optional<SharedV8> shared;
    array<vector<u64>, 5> A_star, B_star;
    vector<Fp3> p_ka, p_kd, A_ma, A_md, A_mg, eq_col_fb, neg_am;
    array<u64, 5> rhs = {};

    SingleProverBridge(
        const WorkloadShape &shape, u8 arm, const PlanarHop0Layout &layout,
        const FullCodewordV4Adjoints &v4_adj_in, const V4FullRlcChallenges &rlc,
        const SharedBlockBin1 &bin1_key, const Int8Folder &fold,
        const KroneckerAdjointWeights &weights, std::span<const Fp3> mix_a, std::span<const Fp3> mix_d,
        Fp3 gamma_v6, Fp3 r_top_zk, Fp3 mp, Fp3 mq,
        const vector<Fp3> &r_fastbool_col, Fp3 eq_tau_at_r_fb,
        const SuccinctProofWire &proof, const ScalarBridgeChallenges &chal)
        : sh(shape), arm_mode(arm), h0(layout), v4_rlc(rlc), folder(fold), kw(weights), sc(chal),
          coeff_mp(mp), coeff_mq(mq), scale_data(Fp3::one() - r_top_zk),
          n_p61_eqs(arm == 0 ? 9 : 12), n_v8_coords(arm == 0 && !layout.shared_v8 ? 6 : 3), v8_eq_base(arm == 0 ? 0 : 6),
          adj(v4_adj_in), v4_luts(N_EQS), p61_luts(12) {
        const int K = sh.K, T = sh.T, B = sh.B_blks, blind_rings = 2 * sh.Rank;
        adj.init_bin1_adjoints(bin1_key, sc);

        for (int eq = 0; eq < N_EQS; ++eq)
            for (int rep = 0; rep < 5; ++rep) {
                v4_lw[eq][rep] = sc.v4_limb_w[rep][eq];
                v4_luts[eq][rep].init(sc.v4_limb_w[rep][eq]);
            }

        if (arm_mode == 0) {
            Fp3 rx = proof.stage1_end.x - scale_data * (kw.pub_in_term_a - kw.expected_out_a);
            Fp3 ry = proof.stage1_end.y -
                     scale_data * (kw.pub_in_term_d - kw.expected_out_d - gamma_v6 * kw.active_gate_sum);
            p61_rhs_vals[0] = rx.a; p61_rhs_vals[1] = rx.b; p61_rhs_vals[2] = rx.c;
            p61_rhs_vals[3] = ry.a; p61_rhs_vals[4] = ry.b; p61_rhs_vals[5] = ry.c;
            p61_rhs_vals[6] = proof.stage1_masked_claim.a;
            p61_rhs_vals[7] = proof.stage1_masked_claim.b;
            p61_rhs_vals[8] = proof.stage1_masked_claim.c;
        } else {
            Fp3 ry = proof.stage1_end.y - scale_data * eq_tau_at_r_fb;
            Fp3 rzv = kw.expected_out_a - kw.pub_in_term_a;
            p61_rhs_vals[0] = proof.stage1_end.x.a; p61_rhs_vals[1] = proof.stage1_end.x.b; p61_rhs_vals[2] = proof.stage1_end.x.c;
            p61_rhs_vals[3] = ry.a; p61_rhs_vals[4] = ry.b; p61_rhs_vals[5] = ry.c;
            p61_rhs_vals[6] = rzv.a; p61_rhs_vals[7] = rzv.b; p61_rhs_vals[8] = rzv.c;
            p61_rhs_vals[9] = proof.stage1_masked_claim.a;
            p61_rhs_vals[10] = proof.stage1_masked_claim.b;
            p61_rhs_vals[11] = proof.stage1_masked_claim.c;
        }
        for (int eq = 0; eq < n_p61_eqs; ++eq) {
            for (int rep = 0; rep < 5; ++rep) {
                p61_lw[eq][rep] = sc.p61_limb_w[rep][eq];
                p61_luts[eq][rep].init(sc.p61_limb_w[rep][eq]);
            }
            // The right-hand sides do not depend on which rings a buffer holds.
            emit_radix4_carry_ring_weights(h0.r_p61_carries_start + eq * 5, PRIME61, p61_rhs_vals[eq],
                                           p61_lw[eq], p85_6, rhs, [](int, int, int, u64) {});
        }

        for (int rep = 0; rep < 5; ++rep) {
            fill_pow_table_q36(sc.g_dc[rep], N_EQS * B * K * 5, pw_dc[rep]);
            fill_pow_table_q36(sc.g_dz4[rep], N_EQS * B * T * 12, pw_dz4[rep]);
            fill_pow_table_q36(sc.g_dr4[rep], N_EQS * B * T * 24, pw_dr4[rep]);
            fill_pow_table_q36(sc.g_dv8[rep], n_v8_coords * B * T * 21, pw_dv8[rep]);
        }

        if (h0.shared_v8) {
            shared.emplace(mix_a, mix_d);
            shared->prepare(p61_luts);
        }
        p_ka.resize(size_t(sh.lanes) * T);
        p_kd.resize(size_t(sh.lanes) * T);
        for (int k = 0; k < sh.lanes; ++k)
            for (int t = 0; t < T; ++t) {
                p_ka[k * T + t] = (arm_mode == 0 ? scale_data : Fp3::one()) * kw.eq_lane[k];
                if (!shared) p_ka[k * T + t] = p_ka[k * T + t] * mix_a[t];
                if (n_v8_coords == 6)
                    p_kd[k * T + t] = scale_data * kw.eq_lane[k] * mix_d[t];
            }

        // A block has three Z planes and six R planes with four
        // 9-bit limbs each. The prime61 terms have seven limbs per plane.
        for (int rep = 0; rep < 5; ++rep) {
            u64 g = sc.g_dz4[rep], g2 = q36_mul(g, g), g3 = q36_mul(g2, g);
            u64 g_eq_step = pw_dz4[rep].size() > size_t(12 * B * T) ? pw_dz4[rep][12 * B * T]
                                                                   : q36_mul(pw_dz4[rep][12 * B * T - 1], g);
            u64 g_eq[N_EQS];
            g_eq[0] = 1ULL;
            for (int eq = 1; eq < N_EQS; ++eq) g_eq[eq] = q36_mul(g_eq[eq - 1], g_eq_step);

            A_star[rep].assign(65536, 0ULL);
            for (int idx = 0; idx < 65536; ++idx) {
                u128 sum = 0;
                for (int eq = 0; eq < N_EQS; ++eq) {
                    u32 v = adj.a_adj[eq][idx];
                    u64 am = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * g + u128((v >> 18) & 511u) * g2 + u128(v >> 27) * g3);
                    sum += u128(g_eq[eq]) * am;
                }
                A_star[rep][idx] = q36_reduce(sum);
            }

            u64 gr = sc.g_dr4[rep], gr2 = q36_mul(gr, gr), gr3 = q36_mul(gr2, gr);
            u64 gr_eq_step = (N_EQS > 1) ? pw_dr4[rep][24 * B * T] : 1ULL;
            u64 gr_eq[N_EQS];
            gr_eq[0] = 1ULL;
            for (int eq = 1; eq < N_EQS; ++eq) gr_eq[eq] = q36_mul(gr_eq[eq - 1], gr_eq_step);

            B_star[rep].assign(size_t(blind_rings) * 256, 0ULL);
            for (int idx = 0; idx < blind_rings * 256; ++idx) {
                u128 sum = 0;
                for (int eq = 0; eq < N_EQS; ++eq) {
                    u32 v = adj.b_adj[eq][idx];
                    u64 bm = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * gr + u128((v >> 18) & 511u) * gr2 + u128(v >> 27) * gr3);
                    sum += u128(gr_eq[eq]) * bm;
                }
                B_star[rep][idx] = q36_reduce(sum);
            }
        }

        if (arm_mode == 0) {
            A_ma.assign(K, Fp3::zero());
            A_md.assign(K, Fp3::zero());
            A_mg.assign(K, Fp3::zero());
            for (int a = 0; a < K; ++a)
                for (int t = 0; t < T; ++t) {
                    Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
                    A_ma[a] = A_ma[a] + fal * mix_a[t];
                    A_md[a] = A_md[a] + fal * mix_d[t];
                    A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
                }
        } else {
            eq_col_fb = build_eq_fp3(r_fastbool_col);
            neg_am.assign(K, Fp3::zero());
            for (int a = 0; a < K; ++a)
                for (int t = 0; t < T; ++t)
                    neg_am[a] = neg_am[a] - Fp3::from(folder.alpha[a * T + t]) * mix_a[t];
        }
    }

    void fill(ProverHop0BridgeBuf &out) const {
        const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank;
        const int blind_rings = 2 * Rank, rf_rings_per_bt = (blind_rings * 256 / 64) * 6;
        const int rings_per_col = sh.m_padded / 64;
        const int lo = out.lo, hi = out.hi;
        auto add_s = [&](int rep, int ring_idx, int elem, u64 wt) { out.add_single(rep, ring_idx, elem, wt); };
        auto add_p = [&](int rep, int base_ring, int elem, int n_planes, u64 wt) {
            out.add_planar(rep, base_ring, elem, n_planes, wt, p85_6);
        };
        auto meets = [&](int first, int count) { return first < hi && first + count > lo; };
        // Indices of a section of `n` values, 64 to a group of `planes` rings
        // from ring `start`, whose rings the buffer may hold.
        auto span = [&](int start, i64 n, int planes) {
            i64 groups = (n + 63) / 64;
            i64 g0 = std::clamp<i64>((i64(lo) - start) / planes, 0, groups);
            i64 g1 = std::clamp<i64>((i64(hi) - start + planes - 1) / planes, 0, groups);
            return std::pair<i64, i64>{g0 * 64, std::min(n, g1 * 64)};
        };
        for (int rep = 0; rep < 5; ++rep)
            out.rhs[rep] = q36_add(out.rhs[rep], rhs[rep]);

        // 1. Carry-ring self-weights + small `D_C, D_Z_v4, D_R_v4, D_Z_v8` radix-4 ties:
        array<u64, 5> dummy_rhs = {};
        for (int eq = 0; eq < N_EQS; ++eq)
            if (meets(h0.r_v4_carries_start + eq * 5, 5))
                emit_radix4_carry_ring_weights(h0.r_v4_carries_start + eq * 5, P_B4[eq & 1], 0ULL,
                                               v4_lw[eq], p85_6, dummy_rhs, add_s);
        {
            auto [i0, i1] = span(h0.r_dz4_start, i64(N_EQS) * B * T * 12, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                int eq = int(idx / (B * T * 12)), bt = int(idx % (B * T * 12)) / 12, lm = int(idx % 12);
                emit_signed_5planes_radix4(h0.r_dz4_start, int(idx),
                                           i128(v4_rlc.bt_w[eq][bt]) * p85_s[lm / 4] * (i128(1) << (9 * (lm % 4))),
                                           v4_luts[eq], add_s);
            }
        }
        {
            auto [i0, i1] = span(h0.r_dr4_start, i64(N_EQS) * B * T * 24, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                int eq = int(idx / (B * T * 24)), bt = int(idx % (B * T * 24)) / 24, lm = int(idx % 24);
                emit_signed_5planes_radix4(h0.r_dr4_start, int(idx),
                                           i128(v4_rlc.bt_w[eq][bt]) * p85_s[lm / 4] * (i128(1) << (9 * (lm % 4))),
                                           v4_luts[eq], add_s);
            }
        }
        {
            auto [i0, i1] = span(h0.r_dc_start, i64(N_EQS) * B * K * 5, 5);
            i64 known = -1;
            i128 asum = 0;
            for (i64 idx = i0; idx < i1; ++idx) {
                int eq = int(idx / (B * K * 5)), bk = int(idx % (B * K * 5)) / 5, l = int(idx % 5);
                if (idx / 5 != known) {
                    known = idx / 5;
                    int b = bk / K, a = bk % K;
                    asum = 0;
                    for (int t = 0; t < T; ++t)
                        asum -= i128(v4_rlc.bt_w[eq][b * T + t]) * i128(folder.alpha[a * T + t]);
                }
                emit_signed_5planes_radix4(h0.r_dc_start, int(idx), asum * p85_s[l], v4_luts[eq], add_s);
            }
        }
        for (int eq = 0; eq < n_p61_eqs; ++eq)
            if (meets(h0.r_p61_carries_start + eq * 5, 5))
                emit_radix4_carry_ring_weights(h0.r_p61_carries_start + eq * 5, PRIME61, p61_rhs_vals[eq],
                                               p61_lw[eq], p85_6, dummy_rhs, add_s);
        {
            auto [i0, i1] = span(h0.r_dv8_start, i64(n_v8_coords) * B * T * 21, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                if (shared) {
                    const auto &w = shared->at(int(idx), B);
                    for (int l = 0; l < 5; ++l)
                        for (int rep = 0; rep < 5; ++rep)
                            add_s(rep, h0.r_dv8_start + int(idx / 64) * 5 + l, int(idx % 64), w[l][rep]);
                    continue;
                }
                int c = int(idx / (B * T * 21)), lm = int(idx % 21);
                emit_signed_5planes_radix4(h0.r_dv8_start, int(idx),
                                           p85_s[lm / 7] * (i128(1) << (9 * (lm % 7))),
                                           p61_luts[v8_eq_base + c], add_s);
            }
        }

        // 2. Direct Exact-Over-`Z` Block Dot-Product Equations (`D_C, D_Z_v4, D_R_v4, D_Z_v8` — ZERO `Radix4`!):
        auto powers = [&](int start, i64 n, const array<BlockPowers36, 5> &pw) {
            auto [i0, i1] = span(start, n, 5);
            for (i64 idx = i0; idx < i1; ++idx)
                for (int rep = 0; rep < 5; ++rep)
                    add_p(rep, start + int(idx / 64) * 5, int(idx % 64), 5, Q36 - pw[rep][idx]);
        };
        powers(h0.r_dc_start, i64(N_EQS) * B * K * 5, pw_dc);
        powers(h0.r_dz4_start, i64(N_EQS) * B * T * 12, pw_dz4);
        powers(h0.r_dr4_start, i64(N_EQS) * B * T * 24, pw_dr4);
        powers(h0.r_dv8_start, i64(n_v8_coords) * B * T * 21, pw_dv8);

        add_dc_prover_weights(B * K, h0, v4_rlc, pw_dc, out);

        // 2b. `Z` (`(V5)` + `D_Z_v4` + `D_Z_v8`), one folded column at a time:
        out.each(0, T, [&](int t) {
            int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
            int g0 = std::clamp((lo - z_col_ring0) / 3, 0, rings_per_col);
            int g1 = std::clamp((hi - z_col_ring0 + 2) / 3, 0, rings_per_col);
            int loaded = -1;
            u64 w5[5] = {}, wz4[5][3] = {}, cm[5][6][7] = {}, g7[5] = {};
            for (int g = g0; g < g1; ++g) {
                int b = g / 1024, rb = g % 1024, bt = b * T + t;
                if (b != loaded) {
                    loaded = b;
                    for (int rep = 0; rep < 5; ++rep) {
                        w5[rep] = sc.v5_bt[rep][bt];
                        g7[rep] = pw_dv8[rep][7];
                        for (int l = 0; l < 3; ++l)
                            wz4[rep][l] = pw_dz4[rep][bt * 12 + l * 4];
                        for (int c = 0; c < n_v8_coords; ++c)
                            for (int m = 0; m < 7; ++m)
                                cm[rep][c][m] = pw_dv8[rep][(c * (B * T) + bt) * 21 + m];
                    }
                }
                u64 *dst[3][5] = {}; // [l][rep]
                for (int l = 0; l < 3; ++l)
                    if (out.has(z_col_ring0 + g * 3 + l))
                        for (int rep = 0; rep < 5; ++rep)
                            dst[l][rep] = out.at(rep, z_col_ring0 + g * 3 + l);

                // `(V5)` + `D_Z_v4` (`A_star`):
                for (int rep = 0; rep < 5; ++rep) {
                    const u64 *jc = &adj.j_adj[rep][rb * 64];
                    const u64 *as = &A_star[rep][rb * 64];
                    for (int l = 0; l < 3; ++l) {
                        if (!dst[l][rep])
                            continue;
                        u64 w5_l = q36_mul(w5[rep], p85_6[l]);
                        for (int e = 0; e < 64; ++e)
                            dst[l][rep][e] = q36_reduce(u128(dst[l][rep][e]) + u128(w5_l) * jc[e] +
                                                        u128(wz4[rep][l]) * as[e]);
                    }
                }

                // `D_Z_v8` on the active rows of this group:
                for (int e = 0; e < 64; ++e) {
                    int row = g * 64 + e;
                    if (row >= sh.m)
                        break;
                    int j = row / sh.lanes, k = row % sh.lanes;
                    Fp3 aw = kw.adj_w[j];
                    if (aw == Fp3::zero())
                        continue;
                    Fp3 fa = aw * p_ka[k * T + t];
                    u64 f6[6] = {fa.a, fa.b, fa.c, 0, 0, 0};
                    if (n_v8_coords == 6) {
                        Fp3 fd = aw * p_kd[k * T + t];
                        f6[3] = fd.a; f6[4] = fd.b; f6[5] = fd.c;
                    }
                    for (int rep = 0; rep < 5; ++rep) {
                        // 42 products of a 36-bit and a 9-bit value fit 64 bits.
                        u64 base_v8 = 0;
                        for (int c = 0; c < n_v8_coords; ++c) {
                            u64 v = f6[c];
                            for (int m = 0; m < 7; ++m, v >>= 9)
                                base_v8 += cm[rep][c][m] * (v & 511ULL);
                        }
                        u64 bv = q36_reduce(u128(base_v8));
                        for (int l = 0; l < 3; ++l) {
                            if (dst[l][rep])
                                dst[l][rep][e] = q36_add(dst[l][rep][e], bv);
                            bv = q36_mul(bv, g7[rep]);
                        }
                    }
                }
            }
        });

        // `D_R_v4` (`B_star`) on `R_fold`:
        {
            int bt0 = std::clamp((lo - h0.r_rfold_start) / rf_rings_per_bt, 0, B * T);
            int bt1 = std::clamp((hi - h0.r_rfold_start + rf_rings_per_bt - 1) / rf_rings_per_bt, 0, B * T);
            out.each(bt0, bt1, [&](int bt) {
                int rf_base = h0.r_rfold_start + bt * rf_rings_per_bt;
                u64 wr[5][6];
                for (int rep = 0; rep < 5; ++rep)
                    for (int l = 0; l < 6; ++l)
                        wr[rep][l] = pw_dr4[rep][bt * 24 + l * 4];
                for (int rg = 0; rg < blind_rings * 4; ++rg)
                    for (int l = 0; l < 6; ++l) {
                        if (!out.has(rf_base + rg * 6 + l))
                            continue;
                        for (int rep = 0; rep < 5; ++rep) {
                            const u64 *bs = &B_star[rep][rg * 64];
                            u64 *dst = out.at(rep, rf_base + rg * 6 + l);
                            for (int e = 0; e < 64; ++e)
                                dst[e] = q36_reduce(u128(dst[e]) + u128(wr[rep][l]) * bs[e]);
                        }
                    }
            });
        }

        // 3. `(V5)` on `Y`, `(V2)` Gram Symmetry, & `(V6/V7)` `masks_ring0` + `G`:
        int masks_ring0 = h0.r_u1_c;
        int g_ring0 = h0.r_u2_start + h0.r_u2_y;
        {
            int ab0 = std::clamp((lo - h0.r_u2_start) / 12, 0, K * B);
            int ab1 = std::clamp((hi - h0.r_u2_start + 11) / 12, 0, K * B);
            for (int ab = ab0; ab < ab1; ++ab) {
                int a = ab / B, b = ab % B, y_base = h0.r_u2_start + ab * 12;
                for (int rep = 0; rep < 5; ++rep) {
                    u128 asum = 0;
                    for (int t = 0; t < T; ++t)
                        asum += u128(sc.v5_bt[rep][b * T + t]) * q36_from_signed(folder.alpha[a * T + t]);
                    u64 r5 = q36_reduce(asum);
                    u64 neg_as = (r5 == 0) ? 0ULL : (Q36 - r5);
                    for (int rg = 0; rg < 4; ++rg)
                        for (int e = 0; e < 64; ++e)
                            add_p(rep, y_base + rg * 3, e, 3, q36_mul(neg_as, sc.v5_r[rep][rg * 64 + e]));
                }
            }
        }

        bool masks_held = meets(masks_ring0, 5);
        if (arm_mode == 0) {
            if (masks_held) {
                emit_fp3_6limbs_radix4(masks_ring0, 6, coeff_mp, 0, sc, add_s);
                emit_fp3_6limbs_radix4(masks_ring0, 12, coeff_mq, 3, sc, add_s);
                emit_fp3_6limbs_radix4(masks_ring0, 0, Fp3::one(), 6, sc, add_s);
            }
            auto [i0, i1] = span(g_ring0, i64(K) * K, 5);
            for (i64 flat = i0; flat < i1; ++flat) {
                int a = int(flat / K), b = int(flat % K);
                int ring0 = g_ring0 + int(flat / 64) * 5, elem = int(flat % 64);
                Fp3 wg = A_ma[a] * A_md[b];
                if (a == b) wg = wg + A_mg[a];
                u64 g3[3] = {wg.a, wg.b, wg.c};
                for (int rep = 0; rep < 5; ++rep) {
                    if (a != b) {
                        u64 w_ab = q36_add(sc.g_sym[rep][a], sc.g_sym[rep][b]);
                        add_p(rep, ring0, elem, 5, a < b ? w_ab : (w_ab == 0 ? 0ULL : Q36 - w_ab));
                    }
                    for (int l = 0; l < 5; ++l) {
                        u64 wt = q36_reduce(u128(p61_luts[6][rep].eval12(u128(g3[0]) * p85_u128[l])) +
                                            u128(p61_luts[7][rep].eval12(u128(g3[1]) * p85_u128[l])) +
                                            u128(p61_luts[8][rep].eval12(u128(g3[2]) * p85_u128[l])));
                        add_s(rep, ring0 + l, elem, wt);
                    }
                }
            }
        } else {
            if (masks_held) {
                emit_fp3_6limbs_radix4(masks_ring0, 6, coeff_mp, 0, sc, add_s);
                emit_fp3_6limbs_radix4(masks_ring0, 12, coeff_mq, 3, sc, add_s);
                emit_fp3_6limbs_radix4(masks_ring0, 0, Fp3::one(), 9, sc, add_s);
            }
            if (meets(g_ring0, h0.r_u2_g))
                for (int a = 0; a < K; ++a) {
                    emit_fp3_6limbs_radix4(g_ring0, a * 6, scale_data * eq_col_fb[a], 0, sc, add_s);
                    emit_fp3_6limbs_radix4(g_ring0, a * 6, scale_data * eq_col_fb[a], 3, sc, add_s);
                    emit_fp3_6limbs_radix4(g_ring0, a * 6, neg_am[a], 6, sc, add_s);
                }
        }
    }
};

inline void populate_single_prover_bridge(
    const WorkloadShape &sh, u8 arm_mode, const PlanarHop0Layout &h0,
    const FullCodewordV4Adjoints &v4_adj_in, const V4FullRlcChallenges &v4_rlc,
    const SharedBlockBin1 &bin1_key, const Int8Folder &folder,
    const KroneckerAdjointWeights &kw, std::span<const Fp3> mix_a, std::span<const Fp3> mix_d,
    Fp3 gamma_v6, Fp3 r_top_zk, Fp3 coeff_mp, Fp3 coeff_mq,
    const vector<Fp3> &r_fastbool_col, Fp3 eq_tau_at_r_fb,
    const SuccinctProofWire &proof, const ScalarBridgeChallenges &sc,
    ProverHop0BridgeBuf &out) {
    SingleProverBridge(sh, arm_mode, h0, v4_adj_in, v4_rlc, bin1_key, folder, kw, mix_a, mix_d, gamma_v6,
                       r_top_zk, coeff_mp, coeff_mq, r_fastbool_col, eq_tau_at_r_fb, proof, sc)
        .fill(out);
}

// Contract the public scalar bridge at the verifier's sumcheck point.
inline K0_36 contract_single_verifier_bridge(
    const WorkloadShape &sh, u8 arm_mode, const PlanarHop0Layout &h0,
    const FullCodewordV4Adjoints &v4_adj_in, const V4FullRlcChallenges &v4_rlc,
    const SharedBlockBin1 &bin1_key, const Int8Folder &folder,
    const KroneckerAdjointWeights &kw, std::span<const Fp3> mix_a, std::span<const Fp3> mix_d,
    Fp3 gamma_v6, Fp3 r_top_zk, Fp3 coeff_mp, Fp3 coeff_mq,
    const vector<Fp3> &r_fastbool_col, Fp3 eq_tau_at_r_fb,
    const SuccinctProofWire &proof, const ScalarBridgeChallenges &sc,
    int s0_r_col, const vector<K0_36> &eq_c, const vector<K0_36> &eq_r,
    const array<array<K0_36, 64>, 5> &eq_c64) {

    constexpr int N_EQS = V4FullRlcChallenges::N_EQS; // 12
    const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank;
    const int blind_rings = 2 * Rank, rf_rings_per_bt = (blind_rings * 256 / 64) * 6;
    const int rings_per_col = sh.m_padded / 64;
    const u64 p85_6[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};
    const u128 p85_u128[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    const i128 p85_s[6] = {1LL, 85LL, 7225LL, 614125LL, 52200625LL, 4437053125LL};

    FullCodewordV4Adjoints adj = v4_adj_in;
    adj.init_bin1_adjoints(bin1_key, sc);

    auto ring_wt = [&](int fr) -> K0_36 {
        auto [col, r_in] = map_active_ring(fr, s0_r_col);
        return eq_c[col] * eq_r[r_in];
    };
    auto rg_eval = [&](int base_ring, int n_planes) -> K0_36 {
        K0_36 r = K0_36::zero();
        for (int l = 0; l < n_planes; ++l)
            r = r + ring_wt(base_ring + l).scale(p85_6[l]);
        return r;
    };

    K0_36 total = K0_36::zero();
    auto add_s_ver = [&](int rep, int ring_idx, int elem, u64 wt) {
        if (wt == 0) return;
        total = total + ring_wt(ring_idx) * eq_c64[rep][elem].scale(wt);
    };
    auto add_p_ver = [&](int rep, int base_ring, int elem, int n_planes, u64 wt) {
        if (wt == 0) return;
        total = total + rg_eval(base_ring, n_planes) * eq_c64[rep][elem].scale(wt);
    };

    // 1. Carry-ring self-weights + small `D_C, D_Z_v4, D_R_v4, D_Z_v8` ties (`O(B * K + B * T)`, `< 0.5 ms`!):
    array<u64, 5> dummy_rhs = {};
    array<array<Radix4ByteLut, 5>, N_EQS> v4_luts;
    for (int eq = 0; eq < N_EQS; ++eq) {
        array<array<u64, 60>, 5> lw5;
        for (int rep = 0; rep < 5; ++rep) {
            lw5[rep] = sc.v4_limb_w[rep][eq];
            v4_luts[eq][rep].init(sc.v4_limb_w[rep][eq]);
        }
        emit_radix4_carry_ring_weights(h0.r_v4_carries_start + eq * 5, P_B4[eq & 1], 0ULL,
                                       lw5, p85_6, dummy_rhs, add_s_ver);
    }

    {
        vector<i128> neg_asum(size_t(N_EQS) * B * K, 0);
        for (int eq = 0; eq < N_EQS; ++eq)
            for (int b = 0; b < B; ++b)
                for (int a = 0; a < K; ++a) {
                    i128 asum = 0;
                    for (int t = 0; t < T; ++t)
                        asum -= i128(v4_rlc.bt_w[eq][b * T + t]) * i128(folder.alpha[a * T + t]);
                    neg_asum[(eq * B + b) * K + a] = asum;
                }
        // Batch all `N_EQS` across `r_dz4_start`, `r_dr4_start`, `r_dc_start` in 64-element ring groups:
        auto contract_all_v4_ties = [&](int base_ring0, int n_ints, auto &&eq_and_coeff_fn) {
            const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
            int n_grps = (n_ints + 63) / 64;
            total = total + par_sum_k0(n_grps, [&](int gb, K0_36 &sum) {
                int r0 = base_ring0 + gb * 5;
                u128 acc_l[5][8] = {};
                int e_end = std::min(64, n_ints - gb * 64);
                for (int e = 0; e < e_end; ++e) {
                    auto [eq, sc_val] = eq_and_coeff_fn(gb * 64 + e);
                    if (sc_val == 0) continue;
                    bool neg = (sc_val < 0);
                    u128 c_abs = neg ? u128(-sc_val) : u128(sc_val);
                    const auto &luts5 = v4_luts[eq];
                    for (int l = 0; l < 5; ++l) {
                        u128 cp = c_abs * p85[l];
                        for (int rep = 0; rep < 5; ++rep) {
                            u64 w = luts5[rep].eval12(cp);
                            if (neg && w != 0) w = Q36 - w;
                            const u64 *ec = eq_c64[rep][e].c.data();
                            for (int d = 0; d < 8; ++d) acc_l[l][d] += u128(ec[d]) * w;
                        }
                    }
                }
                for (int l = 0; l < 5; ++l) {
                    K0_36 in_l;
                    for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[l][d]);
                    sum = sum + ring_wt(r0 + l) * in_l;
                }
            });
        };
        contract_all_v4_ties(h0.r_dz4_start, N_EQS * B * T * 12, [&](int idx) -> std::pair<int, i128> {
            int lm = idx % 12, q = idx / 12;
            int bt = q % (B * T), eq = q / (B * T);
            int l = lm / 4, m = lm % 4;
            return {eq, i128(v4_rlc.bt_w[eq][bt]) * p85_s[l] * (i128(1) << (9 * m))};
        });
        contract_all_v4_ties(h0.r_dr4_start, N_EQS * B * T * 24, [&](int idx) -> std::pair<int, i128> {
            int lm = idx % 24, q = idx / 24;
            int bt = q % (B * T), eq = q / (B * T);
            int l = lm / 4, m = lm % 4;
            return {eq, i128(v4_rlc.bt_w[eq][bt]) * p85_s[l] * (i128(1) << (9 * m))};
        });
        contract_all_v4_ties(h0.r_dc_start, N_EQS * B * K * 5, [&](int idx) -> std::pair<int, i128> {
            int l = idx % 5, q = idx / 5;
            int bk = q % (B * K), eq = q / (B * K);
            return {eq, neg_asum[eq * (B * K) + bk] * p85_s[l]};
        });
    }

    Fp3 scale_data = Fp3::one() - r_top_zk;
    int n_p61_eqs = (arm_mode == 0) ? 9 : 12;
    u64 p61_rhs_vals[12] = {};
    if (arm_mode == 0) {
        Fp3 rx = proof.stage1_end.x - scale_data * (kw.pub_in_term_a - kw.expected_out_a);
        Fp3 ry = proof.stage1_end.y -
                 scale_data * (kw.pub_in_term_d - kw.expected_out_d - gamma_v6 * kw.active_gate_sum);
        p61_rhs_vals[0] = rx.a; p61_rhs_vals[1] = rx.b; p61_rhs_vals[2] = rx.c;
        p61_rhs_vals[3] = ry.a; p61_rhs_vals[4] = ry.b; p61_rhs_vals[5] = ry.c;
        p61_rhs_vals[6] = proof.stage1_masked_claim.a;
        p61_rhs_vals[7] = proof.stage1_masked_claim.b;
        p61_rhs_vals[8] = proof.stage1_masked_claim.c;
    } else {
        Fp3 ry = proof.stage1_end.y - scale_data * eq_tau_at_r_fb;
        Fp3 rzv = kw.expected_out_a - kw.pub_in_term_a;
        p61_rhs_vals[0] = proof.stage1_end.x.a; p61_rhs_vals[1] = proof.stage1_end.x.b; p61_rhs_vals[2] = proof.stage1_end.x.c;
        p61_rhs_vals[3] = ry.a; p61_rhs_vals[4] = ry.b; p61_rhs_vals[5] = ry.c;
        p61_rhs_vals[6] = rzv.a; p61_rhs_vals[7] = rzv.b; p61_rhs_vals[8] = rzv.c;
        p61_rhs_vals[9] = proof.stage1_masked_claim.a;
        p61_rhs_vals[10] = proof.stage1_masked_claim.b;
        p61_rhs_vals[11] = proof.stage1_masked_claim.c;
    }
    array<array<Radix4ByteLut, 5>, 12> p61_luts;
    for (int eq = 0; eq < n_p61_eqs; ++eq) {
        array<array<u64, 60>, 5> lw5;
        for (int rep = 0; rep < 5; ++rep) {
            lw5[rep] = sc.p61_limb_w[rep][eq];
            p61_luts[eq][rep].init(sc.p61_limb_w[rep][eq]);
        }
        emit_radix4_carry_ring_weights(h0.r_p61_carries_start + eq * 5, PRIME61, p61_rhs_vals[eq],
                                       lw5, p85_6, dummy_rhs, add_s_ver);
    }

    int n_v8_coords = arm_mode == 0 && !h0.shared_v8 ? 6 : 3;
    int v8_eq_base = (arm_mode == 0) ? 0 : 6;
    {
        std::optional<SharedV8> shared;
        if (h0.shared_v8) {
            shared.emplace(mix_a, mix_d);
            shared->prepare(p61_luts);
        }
        const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
        int n_ints = n_v8_coords * B * T * 21;
        int n_grps = (n_ints + 63) / 64;
        total = total + par_sum_k0(n_grps, [&](int gb, K0_36 &sum) {
            int r0 = h0.r_dv8_start + gb * 5;
            u128 acc_l[5][8] = {};
            int e_end = std::min(64, n_ints - gb * 64);
            for (int e = 0; e < e_end; ++e) {
                int idx = gb * 64 + e;
                int lm = idx % 21, c = idx / (B * T * 21);
                int l = lm / 7, m = lm % 7;
                u128 c_abs = u128(p85[l]) << (9 * m);
                const auto &luts5 = p61_luts[v8_eq_base + c];
                for (int pl = 0; pl < 5; ++pl) {
                    u128 cp = c_abs * p85[pl];
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 w = shared ? shared->at(idx, B)[pl][rep] : luts5[rep].eval12(cp);
                        const u64 *ec = eq_c64[rep][e].c.data();
                        for (int d = 0; d < 8; ++d) acc_l[pl][d] += u128(ec[d]) * w;
                    }
                }
            }
            for (int pl = 0; pl < 5; ++pl) {
                K0_36 in_l;
                for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[pl][d]);
                sum = sum + ring_wt(r0 + pl) * in_l;
            }
        });
    }

    // 2. Subtract `-D_C, -D_Z_v4, -D_R_v4, -D_Z_v8` (`64`-grouped ring contraction = `1` `K0_36` mul per 64 ints!):
    array<BlockPowers36, 5> pw_dc, pw_dz4, pw_dr4, pw_dv8;
    for (int rep = 0; rep < 5; ++rep) {
        fill_pow_table_q36(sc.g_dc[rep], N_EQS * B * K * 5, pw_dc[rep]);
        fill_pow_table_q36(sc.g_dz4[rep], N_EQS * B * T * 12, pw_dz4[rep]);
        fill_pow_table_q36(sc.g_dr4[rep], N_EQS * B * T * 24, pw_dr4[rep]);
        fill_pow_table_q36(sc.g_dv8[rep], n_v8_coords * B * T * 21, pw_dv8[rep]);
    }
    auto sub_d_array = [&](int r_start, int n_ints, const auto &pw) {
        int n_grps = (n_ints + 63) / 64;
        total = total + par_sum_k0(n_grps, [&](int gb, K0_36 &sum) {
            K0_36 rg5 = rg_eval(r_start + gb * 5, 5);
            u128 acc8[8] = {};
            int e_end = std::min(64, n_ints - gb * 64);
            for (int e = 0; e < e_end; ++e) {
                int idx = gb * 64 + e;
                for (int rep = 0; rep < 5; ++rep) {
                    u64 nw = Q36 - pw[rep][idx];
                    const u64 *ec = eq_c64[rep][e].c.data();
                    for (int d = 0; d < 8; ++d) acc8[d] += u128(ec[d]) * nw;
                }
            }
            K0_36 in_k;
            for (int d = 0; d < 8; ++d) in_k.c[d] = q36_reduce(acc8[d]);
            sum = sum + rg5 * in_k;
        });
    };
    sub_d_array(h0.r_dc_start, N_EQS * B * K * 5, pw_dc);
    sub_d_array(h0.r_dz4_start, N_EQS * B * T * 12, pw_dz4);
    sub_d_array(h0.r_dr4_start, N_EQS * B * T * 24, pw_dr4);
    sub_d_array(h0.r_dv8_start, n_v8_coords * B * T * 21, pw_dv8);

    {
        std::optional<RepeatedRingWeights> c;
        if (h0.shared_v8)
            c.emplace(0, h0.r_u1_c, h0.cw / 64 * 5, s0_r_col, eq_c, eq_r);
        total = total + contract_dc_verifier(B * K, h0, v4_rlc, pw_dc, eq_c64, ring_wt, c ? &*c : nullptr);
    }

    // Z uses one shared 1,024-ring template per block. Contract the
    // block weights for V4 and V5 first, including partial hop columns.
    {
        constexpr int z_stride = 3 * 1024;
        RepeatedRingWeights z(h0.r_z_start, h0.r_z, z_stride, s0_r_col, eq_c, eq_r);
        RepeatedRingWeights rf(h0.r_rfold_start, h0.r_rfold, rf_rings_per_bt, s0_r_col, eq_c, eq_r);
        array<array<K0_36, 4>, 5> Ky_rg;
        array<K0_36, 5> parts{};
        par_for(5, [&](int rep) {
            // Z is stored [t][b], while challenges are drawn [b][t].
            auto bt = [&](int block) { return (block % B) * T + block / B; };
            auto z4 = z.fold([&](int block) { return pw_dz4[rep][12 * bt(block)]; });
            auto z5 = z.fold([&](int block) { return sc.v5_bt[rep][bt(block)]; });
            auto r4 = rf.fold([&](int block) { return pw_dr4[rep][24 * block]; });

            // Fuse the four 9-bit limbs with the equation powers once.
            // 16 * 4 * 511 * Q36 < 2^52, including all partial sums.
            auto contract_template = [&](const auto &adjoint, int groups, int planes,
                                         const BlockPowers36 &pw, const vector<K0_36> &folded,
                                         bool with_j) {
                u64 factors[N_EQS][4];
                for (int eq = 0; eq < N_EQS; ++eq)
                    for (int m = 0; m < 4; ++m)
                        factors[eq][m] = pw[eq * B * T * planes * 4 + m];
                K0_36 value{};
                for (int rb = 0; rb < groups; ++rb) {
                    u128 a[8]{}, j[8]{};
                    for (int e = 0; e < 64; ++e) {
                        int idx = rb * 64 + e;
                        u64 acc = 0;
                        for (int eq = 0; eq < N_EQS; ++eq) {
                            u32 v = adjoint[eq][idx];
                            for (int m = 0; m < 4; ++m, v >>= 9)
                                acc += factors[eq][m] * (v & 511u);
                        }
                        u64 aw = q36_reduce(acc);
                        for (int d = 0; d < 8; ++d) {
                            u128 ec = eq_c64[rep][e].c[d];
                            a[d] += ec * aw;
                            if (with_j) j[d] += ec * adj.j_adj[rep][idx];
                        }
                    }
                    K0_36 ka{}, kj{}, rw{}, jw{};
                    for (int d = 0; d < 8; ++d) {
                        ka.c[d] = q36_reduce(a[d]);
                        if (with_j) kj.c[d] = q36_reduce(j[d]);
                    }
                    for (int l = 0; l < planes; ++l) {
                        rw = rw + folded[planes * rb + l].scale(pw[l * 4]);
                        if (with_j) jw = jw + z5[planes * rb + l].scale(p85_6[l]);
                    }
                    value = value + rw * ka;
                    if (with_j) value = value + jw * kj;
                }
                return value;
            };
            parts[rep] = contract_template(adj.a_adj, 1024, 3, pw_dz4[rep], z4, true) +
                         contract_template(adj.b_adj, blind_rings * 4, 6, pw_dr4[rep], r4, false);
            for (int rg = 0; rg < 4; ++rg) {
                K0_36 sy{};
                for (int e = 0; e < 64; ++e)
                    sy = sy + eq_c64[rep][e].scale(sc.v5_r[rep][rg * 64 + e]);
                Ky_rg[rep][rg] = sy;
            }
        });
        for (const auto &p : parts) total = total + p;

        total = total + par_sum_k0(B * K, [&](int ba, K0_36 &total) {
                int b = ba / K, a = ba % K;
                int y_base = h0.r_u2_start + ((a * B + b) * 4) * 3;
                u64 v5_neg_as[5];
                for (int rep = 0; rep < 5; ++rep) {
                    u128 s5 = 0;
                    for (int t = 0; t < T; ++t)
                        s5 += u128(sc.v5_bt[rep][b * T + t]) * q36_from_signed(folder.alpha[a * T + t]);
                    u64 r5 = q36_reduce(s5);
                    v5_neg_as[rep] = (r5 == 0) ? 0ULL : (Q36 - r5);
                }
                for (int rg = 0; rg < 4; ++rg) {
                    K0_36 rg3 = rg_eval(y_base + rg * 3, 3);
                    for (int rep = 0; rep < 5; ++rep)
                        total = total + rg3 * Ky_rg[rep][rg].scale(v5_neg_as[rep]);
                }
        });
    }

    // Shared V8 uses one vector of row digits across all T columns. A
    // 256-ring aligned data width makes eq_c * eq_r separable into the
    // same low eight bits and a column-dependent high weight. Fold the
    // latter with g^(21*t) before visiting any rows. No field inversions.
    {
        const int visits = h0.shared_v8 ? 1 : T;
        vector<PairFp3> lane(size_t(visits) * sh.lanes);
        for (int t = 0; t < visits; ++t)
            for (int k = 0; k < sh.lanes; ++k) {
                Fp3 a = (arm_mode == 0 ? scale_data : Fp3::one()) * kw.eq_lane[k];
                lane[t * sh.lanes + k] = h0.shared_v8 ? PairFp3{a, {}} :
                    PairFp3{a * mix_a[t], arm_mode == 0 ? a * mix_d[t] : Fp3{}};
            }
        constexpr int period = 256;
        array<K0_36, period> low{};
        vector<array<K0_36, 5>> folded;
        const int first = h0.r_z_start / period;
        if (h0.shared_v8) {
            SPLIFF_CHECK((s0_r_col - 3) % period == 0 && rings_per_col % period == 0);
            vector<K0_36> high(eq_r.size() / period);
            for (int i = 0; i < int(eq_r.size()); ++i) {
                low[i % period] = low[i % period] + eq_r[i];
                high[i / period] = high[i / period] + eq_r[i];
            }
            int stride = 3 * rings_per_col / period;
            folded.resize(stride + (h0.r_z_start % period != 0));
            par_for(int(folded.size()), [&](int i) {
                for (int t = 0; t < T; ++t) {
                    auto [c, r] = map_active_ring((first + i + stride * t) * period, s0_r_col);
                    auto w = eq_c[c] * high[r / period];
                    for (int rep = 0; rep < 5; ++rep)
                        folded[i][rep] = folded[i][rep] + w.scale(pw_dv8[rep][21 * t]);
                }
            });
        }
        u64 factors[6][7][5]{};
        for (int c = 0; c < n_v8_coords; ++c)
            for (int m = 0; m < 7; ++m)
                for (int rep = 0; rep < 5; ++rep)
                    factors[c][m][rep] = pw_dv8[rep][c * B * T * 21 + m];

        // One traversal of the template, including sub-word lane counts
        // and short final rings. Tile across gates as well as columns.
        constexpr int tile = 32;
        int groups = (sh.m + 63) / 64;
        int tiles = (groups + tile - 1) / tile;
        total = total + par_sum_k0(tiles * visits, [&](int task, K0_36 &sum) {
            int t = task % visits, start = (task / visits) * tile;
            int bt = (start / 1024) * T + t;
            const auto *p = lane.data() + t * sh.lanes;
            u64 g[5], g7[5], g14[5];
            for (int rep = 0; rep < 5; ++rep) {
                g[rep] = pw_dv8[rep][bt * 21];
                g7[rep] = pw_dv8[rep][7];
                g14[rep] = pw_dv8[rep][14];
            }
            int row = start * 64, gate = row / sh.lanes, k = row % sh.lanes;
            for (int rb = start; rb < std::min(groups, start + tile); ++rb) {
                u128 acc[5][8]{};
                bool active = false;
                for (int e = 0; e < 64 && row < sh.m; ++e, ++row) {
                    Fp3 aw = kw.adj_w[gate];
                    int l = k;
                    if (++k == sh.lanes) { k = 0; ++gate; }
                    if (aw == Fp3{}) continue;
                    active = true;
                    Fp3 a = aw * p[l].x, d = n_v8_coords == 6 ? aw * p[l].y : Fp3{};
                    const u64 coords[6] = {a.a, a.b, a.c, d.a, d.b, d.c};
                    // Each sum is bounded by 42 * 511 * Q36 < 2^51.
                    u64 ws[5]{};
                    for (int c = 0; c < n_v8_coords; ++c) {
                        u64 v = coords[c];
                        for (int m = 0; m < 7; ++m, v >>= 9)
                            for (int rep = 0; rep < 5; ++rep)
                                ws[rep] += factors[c][m][rep] * (v & 511);
                    }
                    for (int rep = 0; rep < 5; ++rep)
                        for (int i = 0; i < 8; ++i)
                            acc[rep][i] += u128(eq_c64[rep][e].c[i]) * ws[rep];
                }
                if (!active) continue;
                int r = h0.r_z_start + (t * rings_per_col + rb) * 3;
                auto x = h0.shared_v8 ? low[r % period] : ring_wt(r);
                auto y = h0.shared_v8 ? low[(r + 1) % period] : ring_wt(r + 1);
                auto z = h0.shared_v8 ? low[(r + 2) % period] : ring_wt(r + 2);
                for (int rep = 0; rep < 5; ++rep) {
                    K0_36 a;
                    for (int i = 0; i < 8; ++i) a.c[i] = q36_reduce(acc[rep][i]);
                    auto wy = y.scale(g7[rep]), wz = z.scale(g14[rep]);
                    auto rw = x + wy + wz;
                    if (h0.shared_v8) {
                        auto f = [&](int i) { return folded[i / period - first][rep]; };
                        rw = r % period <= period - 3 ? rw * f(r) : x * f(r) + wy * f(r+1) + wz * f(r+2);
                    }
                    sum = sum + rw.scale(g[rep]) * a;
                }
            }
        });
    }

    int masks_ring0 = h0.r_u1_c;
    int g_ring0 = h0.r_u2_start + h0.r_u2_y;
    if (arm_mode == 0) {
        emit_fp3_6limbs_radix4(masks_ring0, 6, coeff_mp, 0, sc, add_s_ver);
        emit_fp3_6limbs_radix4(masks_ring0, 12, coeff_mq, 3, sc, add_s_ver);
        emit_fp3_6limbs_radix4(masks_ring0, 0, Fp3::one(), 6, sc, add_s_ver);

        vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
        for (int a = 0; a < K; ++a)
            for (int t = 0; t < T; ++t) {
                Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
                A_ma[a] = A_ma[a] + fal * mix_a[t];
                A_md[a] = A_md[a] + fal * mix_d[t];
                A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
            }
        int n_g_rings = (K * K) / 64;
        total = total + par_sum_k0(n_g_rings, [&](int gb, K0_36 &sum) {
            u128 acc_l[5][8] = {};
            for (int e = 0; e < 64; ++e) {
                int flat = gb * 64 + e;
                int a = flat / K, b = flat % K;
                Fp3 wg = A_ma[a] * A_md[b];
                if (a == b) wg = wg + A_mg[a];
                u64 g3[3] = {wg.a, wg.b, wg.c};
                for (int l = 0; l < 5; ++l)
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 wt = q36_reduce(u128(p61_luts[6][rep].eval12(u128(g3[0]) * p85_u128[l])) +
                                            u128(p61_luts[7][rep].eval12(u128(g3[1]) * p85_u128[l])) +
                                            u128(p61_luts[8][rep].eval12(u128(g3[2]) * p85_u128[l])));
                        if (a < b)
                            wt = q36_add(wt, q36_mul(q36_add(sc.g_sym[rep][a], sc.g_sym[rep][b]), p85_6[l]));
                        else if (a > b)
                            wt = q36_sub(wt, q36_mul(q36_add(sc.g_sym[rep][b], sc.g_sym[rep][a]), p85_6[l]));
                        const u64 *ec = eq_c64[rep][e].c.data();
                        for (int d = 0; d < 8; ++d) acc_l[l][d] += u128(ec[d]) * wt;
                    }
            }
            for (int l = 0; l < 5; ++l) {
                K0_36 in_l;
                for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[l][d]);
                sum = sum + ring_wt(g_ring0 + gb * 5 + l) * in_l;
            }
        });
    } else {
        auto eq_col_fb = build_eq_fp3(r_fastbool_col);
        emit_fp3_6limbs_radix4(masks_ring0, 6, coeff_mp, 0, sc, add_s_ver);
        emit_fp3_6limbs_radix4(masks_ring0, 12, coeff_mq, 3, sc, add_s_ver);
        emit_fp3_6limbs_radix4(masks_ring0, 0, Fp3::one(), 9, sc, add_s_ver);
        for (int a = 0; a < K; ++a) {
            emit_fp3_6limbs_radix4(g_ring0, a * 6, scale_data * eq_col_fb[a], 0, sc, add_s_ver);
            emit_fp3_6limbs_radix4(g_ring0, a * 6, scale_data * eq_col_fb[a], 3, sc, add_s_ver);
            Fp3 neg_am = Fp3::zero();
            for (int t = 0; t < T; ++t)
                neg_am = neg_am - Fp3::from(folder.alpha[a * T + t]) * mix_a[t];
            emit_fp3_6limbs_radix4(g_ring0, a * 6, neg_am, 6, sc, add_s_ver);
        }
    }
    (void)add_p_ver;
    return total;
}

} // namespace spliff
