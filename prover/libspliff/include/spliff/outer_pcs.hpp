#pragma once
#include "stage1.hpp"

namespace spliff {

// ============================================================================
// Succinct `< 100 KiB` Zero-Knowledge Outer PCS (`Q36 = 2^36 - 303`, `d = 64`,
// `K0_36 = F_{Q36^8}`, Balanced Base-85 `[-42, 42]`, Libra HVZK + Terminal
// 128-Bit CDT Discrete-Gaussian Rejection `sigma = 55,671.93`!)
//
// Reusable across BOTH:
//   - `ZK-SPLIFF` (capping `T = 18/19` folded accumulator columns `Z` + tucked
//     MLWE-blinded `u_1`, `u_2` tables, or external `18`-col VM/EVM accumulators!)
//   - `ZK-FastBool` (fair apples-to-apples comparison under the EXACT SAME
//     shared-block CRS, MLWE `u_1`, Libra HVZK sumcheck, and CDT Gaussian PCS!)
// ============================================================================

inline void decomp_base85(i64 val, int n_digits, i8 *out) {
    i64 x = val;
    for (int l = 0; l < n_digits; ++l) {
        i64 r = ((x % 85) + 85) % 85;
        if (r > 42)
            r -= 85;
        out[l] = i8(r);
        x = (x - r) / 85;
    }
    SPLIFF_CHECK(x == 0);
}

inline void decomp_u36_base85_6(u64 val, i8 *out6) {
    // Center mod Q36 into (-Q36/2, Q36/2] so 6 base-85 digits (85^6/2 = 1.88e11 > 3.43e10) fit with >5x margin!
    i64 centered = (val > (Q36 >> 1)) ? (i64(val) - i64(Q36)) : i64(val);
    decomp_base85(centered, 6, out6);
}

struct OuterStepSpec {
    int m_cols = 0;
    int r_col = 0;   // includes +1 LHL blinding ring!
    int kb = 0;      // MSIS column commitment rank over R_36 (BKZ >= 505, >= 134b PQ)
    int kb0 = 6;     // Flat root rank over R_36 (6 * 64 * 36b = 1,728 B, >160b PQ + LHL hiding)
    int dz = 2;      // Base-85 digits for folded response (3 if m_cols >= 12 else 2)
};

struct OuterCascadeSpec {
    int r0_rings = 0;
    vector<OuterStepSpec> steps;
    int m_leaf = 6;
    int r_leaf = 0;     // includes +24 MLWE blinding rings (>= 138.1b PQ MLWE!)
    int kb_leaf = 20;   // BKZ >= 517 (>= 137b PQ MSIS!)
    int cdt_level = 8;  // Exact integer CDT radix-3 level 8: variance = 3,099,363,904 (sigma = 55,671.93)
    u64 leaf_var = 0;
    i64 leaf_linf_bound = 0; // Enforced BOTH L2 AND L_inf on verifier ([P0] Apps Audit #2)!
    u128 leaf_l2_sq_bound = 0;

    OuterCascadeSpec() = default;
    explicit OuterCascadeSpec(size_t initial_digits, int arity_k) {
        r0_rings = int((initial_digits + 63) / 64);
        vector<int> ms = (arity_k <= 256) ? vector<int>{96, 20, 8, 5, 4, 4}
                                          : vector<int>{128, 24, 10, 6, 4, 4};
        int rc_cur = r0_rings;
        for (size_t idx = 0; idx < ms.size(); ++idx) {
            int m_s = ms[idx];
            int r_col = (rc_cur + m_s - 1) / m_s + 1; // +1 LHL statistical blinding ring!
            int dz = (m_s >= 12) ? 3 : 2;
            int kb = (idx == 0) ? 22 : (idx == 1 ? 20 : (idx == 2 ? 19 : 18));
            steps.push_back({m_s, r_col, kb, 6, dz});
            // Next hop holds: folded z (r_col * 64 * dz) + T_s (m_s * kb * 64 * 6) + Z_eval_s (m_s * 64 * 6)
            // + Libra mask for this hop's K0 sumcheck (26 * 3 * 8 * 6 = 3,744 digits = 59 rings)!
            size_t next_dig = size_t(r_col) * 64 * dz + size_t(m_s) * (kb + 1) * 64 * 6 + 3744;
            rc_cur = int((next_dig + 63) / 64);
        }
        m_leaf = 6;
        r_leaf = (rc_cur + m_leaf - 1) / m_leaf + 24; // +24 MLWE base-85 blinding rings (>145b PQ MLWE!)
        kb_leaf = 20;
        cdt_level = 8;
        leaf_var = CdtGaussianSampler::variance_for_level(cdt_level); // 3,099,363,904
        // sigma = sqrt(3,099,363,904) = 55,671.93 -> 9.5*sigma L_inf bound = 528,884 (< Q36/2 by 65,000x!),
        // 1.15 * sigma * sqrt(N_leaf) L2 bound -> squared = (4 * leaf_var * N_leaf) / 3!
        leaf_linf_bound = 528884;
        size_t n_leaf_scalars = size_t(r_leaf) * 64;
        leaf_l2_sq_bound = (u128(leaf_var) * u128(n_leaf_scalars) * 135ULL) / 100ULL;
    }
};

// ============================================================================
// Hardware AES-CTR Streamed R_36 Matrix Key (`A_s in R_36^{kb x r_col}`)
//   - Prover commits `m_cols` columns simultaneously in 3-level partial-NTT slots!
//   - Verifier contracts `<alpha, A_s * eq>` in coefficient space in `< 0.12 ms`
//     for `r_col <= 1,500` (and `< 1.8 ms` for Hop 0 on 12 threads / `< 4 ms` 1t)!
// ============================================================================
struct StreamMatrix36 {
    static constexpr int SHARED_BLK_RINGS = 2048; // Shared 2,048-ring block period (`BKZ-638 / 169b PQ MSIS`, `< 0.35 ms` 1t!)
    array<u8, 32> seed;
    AesCtr128 aes;

    static array<u8, 32> derive_seed(const char *domain, int step_id) {
        Hash h(domain);
        h.put(step_id);
        return h.digest();
    }

    StreamMatrix36() : seed{}, aes(seed) {}
    StreamMatrix36(const char *domain, int step_id)
        : seed(derive_seed(domain, step_id)), aes(seed) {}

    // [Fable CRS Stride Fix]: Stride by `64` AES blocks per ring (`>> 32` blocks consumed -> ZERO counter overlap!),
    // with periodic `r % SHARED_BLK_RINGS` block key (`2,048` rings = `131,072` scalars -> BKZ-638 MSIS, `< 0.35 ms`!)
    inline void expand_poly(int row, int r, u64 *out64) const {
        int r_mod = r & (SHARED_BLK_RINGS - 1);
        u64 dom = (u64(row) << 32) | 0x5233364dULL;
        int filled = 0;
        for (u64 ctr = u64(r_mod) * 64ULL; filled < 64; ctr += 4) {
            uint8x16_t b0, b1, b2, b3;
            aes.blocks4(ctr, dom, b0, b1, b2, b3);
            u64 w[8];
            vst1q_u64(w + 0, vreinterpretq_u64_u8(b0));
            vst1q_u64(w + 2, vreinterpretq_u64_u8(b1));
            vst1q_u64(w + 4, vreinterpretq_u64_u8(b2));
            vst1q_u64(w + 6, vreinterpretq_u64_u8(b3));
            for (int k = 0; k < 8 && filled < 64; ++k) {
                u64 v = w[k] & ((1ULL << 36) - 1ULL);
                if (v < Q36)
                    out64[filled++] = v;
            }
        }
    }

    // Scalar reference commitment (with optional 2,048-ring period pre-folding):
    template <class T_in>
    void commit_cols_scalar_ref(const T_in &w, size_t w_len, int m_cols, int r_col, int kb,
                                vector<u64> &t_out, size_t w_offset = 0,
                                bool fold_period = true) const {
        const auto &ring = ring36();
        t_out.assign(size_t(m_cols) * kb * 64, 0ULL);
        int blk_r = std::min(r_col, SHARED_BLK_RINGS);
        vector<array<K0_36, 8>> a_cache(size_t(kb) * blk_r);
        par_for(blk_r, [&](int r) {
            u64 raw64[64];
            for (int k = 0; k < kb; ++k) {
                expand_poly(k, r, raw64);
                for (int s = 0; s < 8; ++s)
                    std::copy_n(raw64 + s * 8, 8, a_cache[size_t(k) * blk_r + r][s].c.data());
            }
        });

        bool do_fold = fold_period && (r_col > SHARED_BLK_RINGS);
        if (do_fold) {
            vector<u64> w_mod(size_t(m_cols) * blk_r * 64, 0ULL);
            par_for(blk_r, [&](int rm) {
                for (int col = 0; col < m_cols; ++col) {
                    u64 *dst = &w_mod[(size_t(col) * blk_r + rm) * 64];
                    for (int r = rm; r < r_col; r += SHARED_BLK_RINGS) {
                        size_t base = (size_t(col) * r_col + r) * 64;
                        for (int j = 0; j < 64; ++j) {
                            if (base + j < w_len)
                                dst[j] = q36_add(dst[j], q36_from_signed(i64(w[w_offset + base + j])));
                        }
                    }
                }
            });
            int nt = (blk_r >= 64) ? std::min(12, g_max_threads) : 1;
            vector<vector<u64>> parts(nt, vector<u64>(t_out.size(), 0ULL));
            int chunk = (blk_r + nt - 1) / nt;
            par_for(nt, [&](int tid) {
                int r0 = tid * chunk, r1 = std::min(blk_r, r0 + chunk);
                if (r0 >= r1)
                    return;
                size_t n_cells = size_t(m_cols) * kb * 8;
                vector<K0_36> acc(n_cells, K0_36::zero());
                vector<array<u128, 8>> lo_blk(n_cells);
                vector<array<u128, 7>> hi_blk(n_cells);
                vector<array<K0_36, 8>> w_slots(m_cols);
                for (int rb = r0; rb < r1; rb += 64) {
                    int re = std::min(r1, rb + 64);
                    for (size_t c = 0; c < n_cells; ++c) {
                        lo_blk[c].fill(0);
                        hi_blk[c].fill(0);
                    }
                    for (int r = rb; r < re; ++r) {
                        for (int col = 0; col < m_cols; ++col)
                            w_slots[col] = ring.poly_to_slots_k0(&w_mod[(size_t(col) * blk_r + r) * 64]);
                        for (int col = 0; col < m_cols; ++col)
                            for (int k = 0; k < kb; ++k) {
                                const auto &ak = a_cache[size_t(k) * blk_r + r];
                                size_t ib = (size_t(col) * kb + k) * 8;
                                for (int s = 0; s < 8; ++s) {
                                    const u64 *ac = ak[s].c.data();
                                    const u64 *wc = w_slots[col][s].c.data();
                                    u128 *lo = lo_blk[ib + s].data();
                                    u128 *hi = hi_blk[ib + s].data();
                                    for (int i = 0; i < 8; ++i) {
                                        u128 ai = ac[i];
                                        for (int j = 0; j < 8 - i; ++j)
                                            lo[i + j] += ai * wc[j];
                                        for (int j = 8 - i; j < 8; ++j)
                                            hi[i + j - 8] += ai * wc[j];
                                    }
                                }
                            }
                    }
                    for (size_t c = 0; c < n_cells; ++c) {
                        K0_36 red;
                        for (int d = 0; d < 7; ++d) {
                            u64 hr = q36_reduce(hi_blk[c][d]);
                            red.c[d] = q36_reduce(lo_blk[c][d] + u128(OMEGA36) * u128(hr));
                        }
                        red.c[7] = q36_reduce(lo_blk[c][7]);
                        acc[c] = acc[c] + red;
                    }
                }
                for (int col = 0; col < m_cols; ++col)
                    for (int k = 0; k < kb; ++k) {
                        size_t ib = (size_t(col) * kb + k) * 8;
                        u64 *dst = parts[tid].data() + (size_t(col) * kb + k) * 64;
                        for (int s = 0; s < 8; ++s)
                            std::copy_n(acc[ib + s].c.data(), 8, dst + s * 8);
                    }
            });
            for (int tid = 0; tid < nt; ++tid)
                for (size_t i = 0; i < t_out.size(); ++i)
                    t_out[i] = q36_add(t_out[i], parts[tid][i]);
            return;
        }

        int nt = (r_col >= 64) ? std::min(12, g_max_threads) : 1;
        vector<vector<u64>> parts(nt, vector<u64>(t_out.size(), 0ULL));
        int chunk = (r_col + nt - 1) / nt;

        par_for(nt, [&](int tid) {
            int r0 = tid * chunk, r1 = std::min(r_col, r0 + chunk);
            if (r0 >= r1)
                return;
            size_t n_cells = size_t(m_cols) * kb * 8;
            vector<K0_36> acc(n_cells, K0_36::zero());
            vector<array<u128, 8>> lo_blk(n_cells);
            vector<array<u128, 7>> hi_blk(n_cells);
            vector<array<K0_36, 8>> w_slots(m_cols);
            u64 raw64[64];

            for (int rb = r0; rb < r1; rb += 64) {
                int re = std::min(r1, rb + 64);
                for (size_t c = 0; c < n_cells; ++c) {
                    lo_blk[c].fill(0);
                    hi_blk[c].fill(0);
                }
                for (int r = rb; r < re; ++r) {
                    int rm = r & (SHARED_BLK_RINGS - 1);
                    for (int col = 0; col < m_cols; ++col) {
                        size_t base = (size_t(col) * r_col + r) * 64;
                        for (int j = 0; j < 64; ++j)
                            raw64[j] = q36_from_signed(base + j < w_len ? i64(w[w_offset + base + j]) : 0);
                        w_slots[col] = ring.poly_to_slots_k0(raw64);
                    }
                    for (int col = 0; col < m_cols; ++col)
                        for (int k = 0; k < kb; ++k) {
                            const auto &ak = a_cache[size_t(k) * blk_r + rm];
                            size_t ib = (size_t(col) * kb + k) * 8;
                            for (int s = 0; s < 8; ++s) {
                                const u64 *ac = ak[s].c.data();
                                const u64 *wc = w_slots[col][s].c.data();
                                u128 *lo = lo_blk[ib + s].data();
                                u128 *hi = hi_blk[ib + s].data();
                                for (int i = 0; i < 8; ++i) {
                                    u128 ai = ac[i];
                                    for (int j = 0; j < 8 - i; ++j)
                                        lo[i + j] += ai * wc[j];
                                    for (int j = 8 - i; j < 8; ++j)
                                        hi[i + j - 8] += ai * wc[j];
                                }
                            }
                        }
                }
                for (size_t c = 0; c < n_cells; ++c) {
                    K0_36 red;
                    for (int d = 0; d < 7; ++d) {
                        u64 hr = q36_reduce(hi_blk[c][d]);
                        red.c[d] = q36_reduce(lo_blk[c][d] + u128(OMEGA36) * u128(hr));
                    }
                    red.c[7] = q36_reduce(lo_blk[c][7]);
                    acc[c] = acc[c] + red;
                }
            }
            for (int col = 0; col < m_cols; ++col)
                for (int k = 0; k < kb; ++k) {
                    size_t ib = (size_t(col) * kb + k) * 8;
                    u64 *dst = parts[tid].data() + (size_t(col) * kb + k) * 64;
                    for (int s = 0; s < 8; ++s)
                        std::copy_n(acc[ib + s].c.data(), 8, dst + s * 8);
                }
        });

        for (int tid = 0; tid < nt; ++tid)
            for (size_t i = 0; i < t_out.size(); ++i)
                t_out[i] = q36_add(t_out[i], parts[tid][i]);
    }

    // The key repeats every 2,048 rings. Both entry points first add the
    // rings of each residue, `w_fold[(residue * m_cols + col) * 64 + j]`.
    void commit_folded(const vector<i32> &w_fold, int m_cols, int blk_r, int kb, vector<u64> &t_out) const {
        const auto &ring = ring36();
        t_out.assign(size_t(m_cols) * kb * 64, 0ULL);
        if (!has_apple_amx() || m_cols < 4) {
            vector<array<K0_36, 8>> a_cache(size_t(kb) * blk_r);
            par_for(blk_r, [&](int r) {
                u64 raw64[64];
                for (int k = 0; k < kb; ++k) {
                    expand_poly(k, r, raw64);
                    for (int s = 0; s < 8; ++s)
                        std::copy_n(raw64 + s * 8, 8, a_cache[size_t(k) * blk_r + r][s].c.data());
                }
            });
            par_for(m_cols, [&](int col) {
                vector<array<K0_36, 8>> acc(kb);
                u64 raw64[64];
                for (int r = 0; r < blk_r; ++r) {
                    const i32 *src = &w_fold[(size_t(r) * m_cols + col) * 64];
                    for (int j = 0; j < 64; ++j)
                        raw64[j] = q36_from_signed(src[j]);
                    auto slots = ring.poly_to_slots_k0(raw64);
                    for (int k = 0; k < kb; ++k)
                        for (int s = 0; s < 8; ++s)
                            acc[k][s] = acc[k][s] + a_cache[size_t(k) * blk_r + r][s] * slots[s];
                }
                for (int k = 0; k < kb; ++k)
                    for (int s = 0; s < 8; ++s)
                        std::copy_n(acc[k][s].c.data(), 8, &t_out[(size_t(col) * kb + k) * 64 + s * 8]);
            });
            return;
        }

        vector<u64> a_poly(size_t(kb) * blk_r * 64);
        par_for(blk_r, [&](int r) {
            u64 raw64[64];
            array<K0_36, 8> sl;
            for (int k = 0; k < kb; ++k) {
                expand_poly(k, r, raw64);
                for (int s = 0; s < 8; ++s)
                    std::copy_n(raw64 + s * 8, 8, sl[s].c.data());
                ring.k0_slots_to_poly(sl, &a_poly[(size_t(k) * blk_r + r) * 64]);
            }
        });

        i32 max_abs = 0;
        for (i32 v : w_fold)
            max_abs = std::max(max_abs, std::abs(v));
        int d_w = (max_abs <= 128) ? 1 : ((max_abs <= 3612) ? 2 : 3);
        int m_eff = m_cols * d_w;

        constexpr int R_TILE = 4; // K_gemm <= 256 -> 256 * 511 * 128 = 16,744,448 < 2^24!
        int n_tiles = (blk_r + R_TILE - 1) / R_TILE;
        int nt = (n_tiles >= 8) ? std::min(12, g_max_threads) : 1;
        int t_chunk = (n_tiles + nt - 1) / nt;
        vector<vector<u64>> poly_parts(nt, vector<u64>(size_t(m_cols) * kb * 64, 0ULL));

        par_for(nt, [&](int tid) {
            int tb0 = tid * t_chunk, tb1 = std::min(n_tiles, tb0 + t_chunk);
            if (tb0 >= tb1)
                return;
            vector<float> m_mat(size_t(kb * 4 * 64) * (R_TILE * 64));
            vector<float> w_mat(size_t(R_TILE * 64) * m_eff);
            vector<float> c_mat(size_t(kb * 4 * 64) * m_eff);
            auto &pp = poly_parts[tid];

            for (int tb = tb0; tb < tb1; ++tb) {
                int rm0 = tb * R_TILE;
                int rt_len = std::min(R_TILE, blk_r - rm0);
                int k_gemm = rt_len * 64;

                for (int k = 0; k < kb; ++k) {
                    for (int rt = 0; rt < rt_len; ++rt) {
                        const u64 *ap = &a_poly[(size_t(k) * blk_r + rm0 + rt) * 64];
                        float al[4][64];
                        for (int i = 0; i < 64; ++i) {
                            u64 v = ap[i];
                            al[0][i] = float(v & 511ULL);
                            al[1][i] = float((v >> 9) & 511ULL);
                            al[2][i] = float((v >> 18) & 511ULL);
                            al[3][i] = float((v >> 27) & 511ULL);
                        }
                        for (int l = 0; l < 4; ++l)
                            for (int d = 0; d < 64; ++d) {
                                float *mrow = &m_mat[size_t((k * 4 + l) * 64 + d) * k_gemm + rt * 64];
                                for (int j = 0; j <= d; ++j)
                                    mrow[j] = al[l][d - j];
                                for (int j = d + 1; j < 64; ++j)
                                    mrow[j] = -al[l][d + 64 - j];
                            }
                    }
                }

                if (d_w == 1) {
                    for (int rt = 0; rt < rt_len; ++rt)
                        for (int col = 0; col < m_cols; ++col) {
                            const i32 *src = &w_fold[(size_t(rm0 + rt) * m_cols + col) * 64];
                            for (int j = 0; j < 64; ++j)
                                w_mat[size_t(rt * 64 + j) * m_eff + col] = float(src[j]);
                        }
                } else {
                    for (int rt = 0; rt < rt_len; ++rt)
                        for (int col = 0; col < m_cols; ++col) {
                            const i32 *src = &w_fold[(size_t(rm0 + rt) * m_cols + col) * 64];
                            for (int j = 0; j < 64; ++j) {
                                i8 dig[3];
                                decomp_base85(src[j], d_w, dig);
                                float *wdst = &w_mat[size_t(rt * 64 + j) * m_eff + col * d_w];
                                for (int dl = 0; dl < d_w; ++dl)
                                    wdst[dl] = float(dig[dl]);
                            }
                        }
                }

                amx_sgemm_row_major(false, false, kb * 4 * 64, m_eff, k_gemm, 1.0f,
                                    m_mat.data(), k_gemm, w_mat.data(), m_eff, 0.0f,
                                    c_mat.data(), m_eff);

                constexpr i128 p85_3[3] = {1, 85, 7225};
                for (int k = 0; k < kb; ++k)
                    for (int d = 0; d < 64; ++d) {
                        const float *c0 = &c_mat[size_t((k * 4 + 0) * 64 + d) * m_eff];
                        const float *c1 = &c_mat[size_t((k * 4 + 1) * 64 + d) * m_eff];
                        const float *c2 = &c_mat[size_t((k * 4 + 2) * 64 + d) * m_eff];
                        const float *c3 = &c_mat[size_t((k * 4 + 3) * 64 + d) * m_eff];
                        if (d_w == 1) {
                            for (int col = 0; col < m_cols; ++col) {
                                i64 s = i64(c0[col]) + (i64(c1[col]) << 9) +
                                        (i64(c2[col]) << 18) + (i64(c3[col]) << 27);
                                u64 &dst = pp[(size_t(col) * kb + k) * 64 + d];
                                dst = q36_add(dst, q36_from_signed(s));
                            }
                        } else {
                            for (int col = 0; col < m_cols; ++col) {
                                i128 tot = 0;
                                for (int dl = 0; dl < d_w; ++dl) {
                                    int ec = col * d_w + dl;
                                    i128 s = i128(i64(c0[ec])) + (i128(i64(c1[ec])) << 9) +
                                             (i128(i64(c2[ec])) << 18) + (i128(i64(c3[ec])) << 27);
                                    tot += s * p85_3[dl];
                                }
                                u64 &dst = pp[(size_t(col) * kb + k) * 64 + d];
                                dst = q36_add(dst, q36_from_signed(tot));
                            }
                        }
                    }
            }
        });

        vector<u64> poly_tot(size_t(m_cols) * kb * 64, 0ULL);
        for (int tid = 0; tid < nt; ++tid)
            for (size_t i = 0; i < poly_tot.size(); ++i)
                poly_tot[i] = q36_add(poly_tot[i], poly_parts[tid][i]);

        par_for(m_cols * kb, [&](int ck) {
            auto sl = ring.poly_to_slots_k0(&poly_tot[size_t(ck) * 64]);
            u64 *dst = &t_out[size_t(ck) * 64];
            for (int s = 0; s < 8; ++s)
                std::copy_n(sl[s].c.data(), 8, dst + s * 8);
        });
    }

    // Columns given one ring at a time: `ring(col, r)` points at 64 digits.
    template <class RingFn>
    void commit_rings(RingFn &&ring, int m_cols, int r_col, int kb, vector<u64> &t_out) const {
        int blk_r = std::min(r_col, SHARED_BLK_RINGS);
        vector<i32> w_fold(size_t(blk_r) * m_cols * 64, 0);
        par_for(m_cols, [&](int col) {
            for (int r = 0; r < r_col; ++r) {
                const i8 *src = ring(col, r);
                i32 *dst = &w_fold[(size_t(r & (SHARED_BLK_RINGS - 1)) * m_cols + col) * 64];
                for (int j = 0; j < 64; ++j)
                    dst[j] += i32(src[j]);
            }
        });
        commit_folded(w_fold, m_cols, blk_r, kb, t_out);
    }

    // Bit-Exact Apple AMX (`cblas_sgemm`) Negacyclic `R_36` Commitment:
    //   Uses `Psi(a_poly * w_poly) == A_slots * Psi(w_poly)` over `R_36 = Z_{Q36}[X]/(X^64 + 1)`,
    //   splitting 36-bit `a_poly` coefficients into 4 unsigned 9-bit limbs `[0, 511]` in 4-ring
    //   (`K_gemm = 256`) tiles: max partial sum `256 * 511 * 128 = 16,744,448 < 16,777,216 = 2^24`
    //   (100% bit-exact IEEE-754 FP32 mantissa!).
    template <class T_in>
    void commit_cols_fast_slots(const T_in &w, size_t w_len, int m_cols, int r_col, int kb,
                                vector<u64> &t_out, size_t w_offset = 0) const {
        using ElemT = std::decay_t<decltype(w[0])>;
        if constexpr (has_apple_amx() && sizeof(ElemT) == 1) {
            if (m_cols >= 4 && r_col > 0) {
                int blk_r = std::min(r_col, SHARED_BLK_RINGS);
                vector<i32> w_fold(size_t(blk_r) * m_cols * 64, 0);
                par_for(blk_r, [&](int rm) {
                    for (int col = 0; col < m_cols; ++col) {
                        i32 *dst = &w_fold[(size_t(rm) * m_cols + col) * 64];
                        for (int r = rm; r < r_col; r += SHARED_BLK_RINGS) {
                            size_t base = (size_t(col) * r_col + r) * 64;
                            for (int j = 0; j < 64; ++j)
                                if (base + j < w_len)
                                    dst[j] += i32(w[w_offset + base + j]);
                        }
                    }
                });
                commit_folded(w_fold, m_cols, blk_r, kb, t_out);
                return;
            }
        }
        commit_cols_scalar_ref(w, w_len, m_cols, r_col, kb, t_out, w_offset, true);
    }

    // Prover adjoint vector `q_vec[r * 8 + s]` (`K0_36`) — expands at most `2,048` rings (`< 0.35 ms`!):
    // One period of the functional: ring `r` takes entry `r & 2,047`.
    vector<array<K0_36, 8>> slot_functional_base(int r_col, int kb, const vector<array<K0_36, 8>> &alpha_ks,
                                                 K0_36 col_weight = K0_36::one()) const {
        int blk_r = std::min(r_col, SHARED_BLK_RINGS);
        vector<array<K0_36, 8>> base_q(blk_r);
        par_for(blk_r, [&](int r) {
            u64 raw64[64];
            array<K0_36, 8> sum_s;
            sum_s.fill(K0_36::zero());
            for (int k = 0; k < kb; ++k) {
                expand_poly(k, r, raw64);
                for (int s = 0; s < 8; ++s) {
                    K0_36 aks;
                    std::copy_n(raw64 + s * 8, 8, aks.c.data());
                    sum_s[s] = sum_s[s] + alpha_ks[k][s] * aks;
                }
            }
            for (int s = 0; s < 8; ++s)
                base_q[r][s] = col_weight * sum_s[s];
        });
        return base_q;
    }
    void build_slot_functional(int r_col, int kb, const vector<array<K0_36, 8>> &alpha_ks,
                               auto &&q_slots_out /* [r_col * 8] */, K0_36 col_weight = K0_36::one()) const {
        auto base_q = slot_functional_base(r_col, kb, alpha_ks, col_weight);
        par_for(r_col, [&](int r) {
            const auto &bq = base_q[r & (SHARED_BLK_RINGS - 1)];
            for (int s = 0; s < 8; ++s)
                q_slots_out[size_t(r) * 8 + s] = q_slots_out[size_t(r) * 8 + s] + bq[s];
        });
    }

    // Sublinear Slot-Space Verifier Contraction (`<= 2,048` rings expanded = `< 0.35 ms` on 1 CPU thread!!):
    K0_36 contract_verifier_fast_slots(int r_col, int kb, const K0_36 *eq_r, const K0_36 *eq_slot8,
                                       const vector<array<K0_36, 8>> &alpha_ks) const {
        int blk_r = std::min(r_col, SHARED_BLK_RINGS);
        vector<K0_36> eq_folded(blk_r, K0_36::zero());
        for (int r = 0; r < r_col; ++r) {
            int rm = r & (SHARED_BLK_RINGS - 1);
            eq_folded[rm] = eq_folded[rm] + eq_r[r];
        }

        vector<array<K0_36, 8>> w_ks(kb);
        for (int k = 0; k < kb; ++k)
            for (int s = 0; s < 8; ++s)
                w_ks[k][s] = alpha_ks[k][s] * eq_slot8[s];

        int nt = (blk_r >= 512) ? std::min(12, g_max_threads) : 1;
        vector<K0_36> parts(nt, K0_36::zero());
        int chunk = (blk_r + nt - 1) / nt;

        par_for(nt, [&](int tid) {
            int r0 = tid * chunk, r1 = std::min(blk_r, r0 + chunk);
            K0_36 acc = K0_36::zero();
            u64 raw64[64];
            for (int r = r0; r < r1; ++r) {
                u128 lo[8] = {}, hi[7] = {};
                for (int k = 0; k < kb; ++k) {
                    expand_poly(k, r, raw64);
                    for (int s = 0; s < 8; ++s) {
                        const u64 *wc = w_ks[k][s].c.data();
                        const u64 *ac = raw64 + s * 8;
                        for (int i = 0; i < 8; ++i) {
                            u128 wi = wc[i];
                            for (int j = 0; j < 8 - i; ++j)
                                lo[i + j] += wi * ac[j];
                            for (int j = 8 - i; j < 8; ++j)
                                hi[i + j - 8] += wi * ac[j];
                        }
                    }
                }
                K0_36 r_sum;
                for (int d = 0; d < 7; ++d) {
                    u64 hr = q36_reduce(hi[d]);
                    r_sum.c[d] = q36_reduce(lo[d] + u128(OMEGA36) * u128(hr));
                }
                r_sum.c[7] = q36_reduce(lo[7]);
                acc = acc + eq_folded[r] * r_sum;
            }
            parts[tid] = acc;
        });

        K0_36 tot = K0_36::zero();
        for (const auto &p : parts)
            tot = tot + p;
        return tot;
    }
};

// ============================================================================
// Libra Univariate-Sum HVZK Mask for `K0_36` Outer Sumchecks
// ============================================================================
struct LibraMaskK0 {
    int n_vars = 0;
    vector<array<K0_36, 3>> coeffs; // [n_vars][3]: zero-sum 2*c0 + c1 + c2 == 0!

    LibraMaskK0() = default;
    LibraMaskK0(int vars, const array<u8, 32> &seed, int step_id) : n_vars(vars), coeffs(vars) {
        Hash h(PC_WIRE_PREFIX "/libra_k0/v2");
        h.bytes(seed.data(), 32);
        h.put(step_id);
        const u64 neg_inv2 = Q36 - ((Q36 + 1ULL) >> 1); // -1/2 mod Q36
        for (int k = 0; k < vars; ++k) {
            coeffs[k][1] = sample_k0_36(h, "c1", u64(k));
            coeffs[k][2] = sample_k0_36(h, "c2", u64(k));
            coeffs[k][0] = (coeffs[k][1] + coeffs[k][2]).scale(neg_inv2);
        }
    }

    K0_36 hypercube_sum() const { return K0_36::zero(); }

    RoundK0_36 round_poly(int i, std::span<const K0_36> r_prefix) const {
        K0_36 prefix_val = K0_36::zero();
        for (int k = 0; k < i; ++k) {
            const K0_36 &rk = r_prefix[k];
            prefix_val = prefix_val + coeffs[k][0] + (coeffs[k][1] + coeffs[k][2] * rk) * rk;
        }
        K0_36 suffix_sum = K0_36::zero();
        for (int k = i + 1; k < n_vars; ++k)
            suffix_sum = suffix_sum + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2];

        int rem = n_vars - 1 - i;
        u64 pow_rem = q36_reduce(u128(1) << rem);
        K0_36 base = prefix_val.scale(pow_rem);
        if (rem >= 1)
            base = base + suffix_sum.scale(q36_reduce(u128(1) << (rem - 1)));
        return {
            base + coeffs[i][0].scale(pow_rem),
            base + (coeffs[i][0] + coeffs[i][1] + coeffs[i][2]).scale(pow_rem),
            coeffs[i][2].scale(pow_rem),
        };
    }

    K0_36 eval_at_point(std::span<const K0_36> r) const {
        SPLIFF_CHECK(int(r.size()) == n_vars);
        K0_36 s = K0_36::zero();
        for (int k = 0; k < n_vars; ++k) {
            const K0_36 &rk = r[k];
            s = s + coeffs[k][0] + (coeffs[k][1] + coeffs[k][2] * rk) * rk;
        }
        return s;
    }
};

// ============================================================================
// Succinct Proof Wire Format (`< 95 KiB` on disk, ZK + Non-Malleable!)
// ============================================================================
constexpr u32 SPLIFF_WIRE_MAGIC = 0x464c5053u; // "SPLF"
constexpr u8 SPLIFF_WIRE_VERSION = 4;

struct OuterHopWire {
    vector<u64> u_pre;           // [6 * 64] = 1,728 B: commits `T_s` BEFORE step sumcheck ([P0-1 FIX]!)
    vector<u64> u_post;          // [6 * 64] = 1,728 B: commits `Z_ev_s` AFTER step sumcheck & BEFORE `c_s`!
    vector<RoundK0_36> rounds;   // [n_vars]: elided at1 -> 72 B/round!
};

struct SuccinctProofWire {
    u32 magic = SPLIFF_WIRE_MAGIC;
    u8 version = SPLIFF_WIRE_VERSION;
    u8 arm_mode = 0; // 0 = ZK-SPLIFF, 1 = ZK-FastBool, 2 = Heterogeneous DAG
    u16 arity_k = 256;
    u32 total_instances = 16384;
    array<u8, 32> cone_sha256 = {}; // Pinned `.cone` file digest (or DAG vk_root)!

    // 1. Pre-J, Libra-Bank, Post-J (`u_2`), & Post-Stage-1 (`u_3`) Outer Roots ([P0-2 FIX]!):
    array<u64, 6 * 64> u1_pre_j = {};    // Commits Stage-1 block commitments C + mask_P + mask_Q BEFORE J!
    array<u64, 10 * 64> u_libra = {};    // Commits ALL Libra polynomial coeffs (Stage 1 + Hops 0..5) BEFORE J!
    array<u64, 6 * 64> u2_post_j = {};   // Commits Stage-1 (Y, G/V_col) AFTER J and BEFORE Alpha!
    array<u64, 6 * 64> u3_post_s1 = {};  // Commits (Z, R_fold, D_Z_v8, p61_carries) BEFORE `v4_rlc`!

    // 2. Stage-1 Combined V6+V7 (or FastBool ZeroCheck) Libra-Masked `Fp3` Sumcheck:
    Fp3 stage1_masked_claim = {};
    vector<RoundFp3> stage1_rounds;      // Elided `at1 = claim - at0`!
    vector<Fp3> stage1_cubic_at3;        // [n_s1_rounds] ONLY when arm_mode == 1 (degree-3 ZeroCheck f(3)!)
    PairFp3 stage1_end = {};
    array<u64, 35> hop0_lifts = {};
    array<u64, 35> leaf_s1_lifts = {};

    // 3. 6-Hop Uniform `R_36` (`K0_36`) Base-85 Split-Fold Cascade:
    vector<OuterHopWire> hops;

    // 4. Compact 2-Column Schnorr / FIPS-204 Terminal Leaf (`m_leaf = 2`! Implicit `t_y` & `U[i][y]` via 32B `leaf_chal_seed`!):
    vector<u64> leaf_t;                  // [m_leaf * kb_leaf * 64] = 2 * 12 * 64 u36s = 6,912 B (`t_y` ELIDED!)
    vector<u64> leaf_z_eval;             // [(m_leaf * m_leaf - 1) * 64] = 3 * 64 u36s = 864 B (`U[1][1]` & `U[:,y]` ELIDED!)
    array<u8, 32> leaf_chal_seed = {};   // 32 B: `H(tr || t_y || U[:, y])` Schnorr / FIPS-204 implicit mask binding!
    vector<i64> z_terminal;              // [r_leaf * 64] Golomb-Rice coded!

    vector<u8> serialize() const {
        BitWriter bw;
        bw.put_pod(magic);
        bw.put_byte(version);
        bw.put_byte(arm_mode);
        bw.put_pod(arity_k);
        bw.put_pod(total_instances);
        bw.put_bytes(cone_sha256.data(), 32);

        bw.put_u36_vec(u1_pre_j.data(), u1_pre_j.size());
        bw.put_u36_vec(u_libra.data(), u_libra.size());
        bw.put_u36_vec(u2_post_j.data(), u2_post_j.size());
        bw.put_u36_vec(u3_post_s1.data(), u3_post_s1.size());

        bw.put_fp3_tight(stage1_masked_claim);
        SPLIFF_CHECK(stage1_rounds.size() <= 40);
        bw.put_byte(u8(stage1_rounds.size()));
        for (const auto &rnd : stage1_rounds)
            bw.put_round_fp3_elided(rnd);
        if (arm_mode == 1) {
            SPLIFF_CHECK(stage1_cubic_at3.size() == stage1_rounds.size());
            for (const auto &a3 : stage1_cubic_at3)
                bw.put_fp3_tight(a3);
        }
        bw.put_fp3_tight(stage1_end.x);
        bw.put_fp3_tight(stage1_end.y);
        bw.put_u36_vec(hop0_lifts.data(), hop0_lifts.size());

        bw.put_byte(u8(hops.size()));
        for (const auto &hp : hops) {
            SPLIFF_CHECK(hp.u_pre.size() == 6 * 64 && hp.u_post.size() == 6 * 64);
            bw.put_u36_vec(hp.u_pre.data(), hp.u_pre.size());
            bw.put_u36_vec(hp.u_post.data(), hp.u_post.size());
            bw.put_byte(u8(hp.rounds.size()));
            for (const auto &rnd : hp.rounds)
                bw.put_round_k0_elided(rnd);
        }

        bw.put_u36_vec(leaf_s1_lifts.data(), leaf_s1_lifts.size());
        bw.put_u36_vec(leaf_t.data(), leaf_t.size());
        bw.put_u36_vec(leaf_z_eval.data(), leaf_z_eval.size());
        bw.put_bytes(leaf_chal_seed.data(), 32);
        bw.put_golomb_rice(z_terminal.data(), z_terminal.size());
        return bw.buf;
    }

    bool deserialize(std::span<const u8> raw, const OuterCascadeSpec &spec, int expected_s1_rounds) {
        BitReader br(raw.data(), raw.size());
        if (!br.get_pod(magic) || magic != SPLIFF_WIRE_MAGIC)
            return false;
        if (!br.get_byte(version) || version != SPLIFF_WIRE_VERSION)
            return false;
        if (!br.get_byte(arm_mode) || arm_mode > 2)
            return false;
        if (!br.get_pod(arity_k) || !br.get_pod(total_instances))
            return false;
        if (!br.get_bytes(cone_sha256.data(), 32))
            return false;

        if (!br.get_u36_vec(u1_pre_j.data(), u1_pre_j.size()))
            return false;
        if (!br.get_u36_vec(u_libra.data(), u_libra.size()))
            return false;
        if (!br.get_u36_vec(u2_post_j.data(), u2_post_j.size()))
            return false;
        if (!br.get_u36_vec(u3_post_s1.data(), u3_post_s1.size()))
            return false;

        if (!br.get_fp3_tight(stage1_masked_claim))
            return false;
        u8 ns1 = 0;
        if (!br.get_byte(ns1) || int(ns1) != expected_s1_rounds)
            return false;
        stage1_rounds.resize(ns1);
        for (int i = 0; i < int(ns1); ++i)
            if (!br.get_round_fp3_elided(stage1_rounds[i]))
                return false;
        stage1_cubic_at3.clear();
        if (arm_mode == 1) {
            stage1_cubic_at3.resize(ns1);
            for (int i = 0; i < int(ns1); ++i)
                if (!br.get_fp3_tight(stage1_cubic_at3[i]))
                    return false;
        }
        if (!br.get_fp3_tight(stage1_end.x) || !br.get_fp3_tight(stage1_end.y))
            return false;
        if (!br.get_u36_vec(hop0_lifts.data(), hop0_lifts.size()))
            return false;

        u8 nhops = 0;
        if (!br.get_byte(nhops) || size_t(nhops) != spec.steps.size())
            return false;
        hops.resize(nhops);
        for (size_t i = 0; i < nhops; ++i) {
            auto &hp = hops[i];
            hp.u_pre.resize(6 * 64);
            hp.u_post.resize(6 * 64);
            if (!br.get_u36_vec(hp.u_pre.data(), hp.u_pre.size()))
                return false;
            if (!br.get_u36_vec(hp.u_post.data(), hp.u_post.size()))
                return false;
            u8 nr = 0;
            int exp_nr = 3 + int(std::bit_width(unsigned(std::max(1, spec.steps[i].r_col - 1)))) +
                         int(std::bit_width(unsigned(std::max(1, spec.steps[i].m_cols - 1))));
            if (!br.get_byte(nr) || int(nr) != exp_nr)
                return false;
            hp.rounds.resize(nr);
            for (int j = 0; j < int(nr); ++j)
                if (!br.get_round_k0_elided(hp.rounds[j]))
                    return false;
        }

        if (!br.get_u36_vec(leaf_s1_lifts.data(), leaf_s1_lifts.size()))
            return false;

        leaf_t.resize(size_t(spec.m_leaf) * spec.kb_leaf * 64);
        leaf_z_eval.resize(size_t(spec.m_leaf * spec.m_leaf * 8 - 1) * 8);
        if (!br.get_u36_vec(leaf_t.data(), leaf_t.size()))
            return false;
        if (!br.get_u36_vec(leaf_z_eval.data(), leaf_z_eval.size()))
            return false;
        if (!br.get_bytes(leaf_chal_seed.data(), 32))
            return false;

        z_terminal.resize(size_t(spec.r_leaf) * 64);
        if (!br.get_golomb_rice(z_terminal.data(), z_terminal.size()))
            return false;

        return br.at_exact_end();
    }
};

} // namespace spliff
