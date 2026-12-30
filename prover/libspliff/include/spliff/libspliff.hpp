#pragma once
#include <functional>
#include "cascade_tie.hpp"

namespace spliff {

// ============================================================================
// Post-`u_3` Full-Codeword `(V4)` RLC Challenges ([P0-2] + [P0-4 FIX])
//   Drawn strictly after `(u_1, u_2, u_3)` bind `(C, Y, G, Z, R_fold)`.
//   Covers all `2 * Rank * 256` B4 NTT coordinates via 16 independent equations
//   (`8` per prime in `[-8191, 8191] \ {0}` -> `2^{-112}`/prime, `2^{-224}` joint).
// ============================================================================
struct V4FullRlcChallenges {
    static constexpr int N_EQS = 16; // 8 per prime in [-8191, 8191]\{0} -> 2^-112/prime, 2^-224 joint!
    array<vector<i32>, N_EQS> cw_w;  // [16][row_elems] in `[-8191, 8191] \ {0}`
    array<vector<i32>, N_EQS> bt_w;  // [16][B * T] in `[-8191, 8191] \ {0}`

    static V4FullRlcChallenges sample(Hash &tr, int b_blks, int t_cols, int rank) {
        tr.put(u32(0x5634524cu)); // "V4RL"
        Hash h(PC_WIRE_PREFIX "/v4_full_rlc/v4");
        h.put(tr.digest());
        h.put(b_blks);
        h.put(t_cols);
        h.put(rank);

        int row_elems = 256 * rank;
        int bt = b_blks * t_cols;
        u16 buf[1024];
        int pos = 1024;
        u64 seek = 0;
        // Uniform in `[-8191, 8191] \ {0}` (`16,382` nonzero values out of `16,384` 14-bit ints!):
        auto next_signed13_nz = [&]() -> i32 {
            for (;;) {
                if (pos == 1024) {
                    h.get(buf, sizeof(buf), seek);
                    pos = 0;
                    seek += sizeof(buf);
                }
                u16 x = buf[pos++] & 0x3fffu; // [0, 16383]
                if (x < 16382u) {
                    int v = int(x) - 8191; // [-8191, +8190]
                    return (v >= 0) ? (v + 1) : v; // uniform in [-8191, -1] U [1, +8191]!
                }
            }
        };

        V4FullRlcChallenges ch;
        for (int eq = 0; eq < N_EQS; ++eq) {
            ch.cw_w[eq].resize(row_elems);
            for (int j = 0; j < row_elems; ++j)
                ch.cw_w[eq][j] = next_signed13_nz();
            ch.bt_w[eq].resize(bt);
            for (int i = 0; i < bt; ++i)
                ch.bt_w[eq][i] = next_signed13_nz();
        }
        return ch;
    }
};

// ============================================================================
// Post-`hops[0].u_pre` Scalar Bridge Challenges ([P0-1] + [P0-3] + [P1-2 FIX]!)
//   Drawn STRICTLY AFTER `hops[0].u_pre` binds `T_0` (covering `w_0` including
//   `v4_carries`) and STRICTLY BEFORE Hop-0's sumcheck challenges `r_0`!
//   Every `Fp3` / radix-4 carry equation gets independent uniform `F_{Q36}` weights!
// ============================================================================
struct ScalarBridgeChallenges {
    array<vector<u64>, 5> v5_bt;                   // [5][B * T]
    array<array<u64, 256>, 5> v5_r;                // [5][256]
    array<vector<u64>, 5> g_sym;                   // [5][K]
    array<array<u64, 16>, 5> g_node_w;             // [5][16]
    array<u64, 5> g_dv8;  // batches `D_Z_v8[c, b, t, l, m] == <w_v8_{11bit}, Z_{b, t, l}>`
    array<u64, 5> g_dc;   // batches `D_C[eq, b, a, l] == <cw_w[eq], C_{b, a, l}>`
    array<u64, 5> g_dz4;  // batches `D_Z_v4[eq, b, t, l, m] == <a_adj_{11bit}, Z_{b, t, l}>`
    array<u64, 5> g_dr4;  // batches `D_R_v4[eq, b, t, l, m] == <b_adj_{11bit}, R_{b, t, l}>`
    array<array<array<u64, 60>, 16>, 5> p61_limb_w; // [5][16][60]
    array<array<array<u64, 60>, 16>, 5> v4_limb_w;  // [5][16][60]
    array<array<u64, 7>, 5> otp_w;                  // [5][7]: Shannon OTP weights for `hop0_lifts`

    static ScalarBridgeChallenges sample(const Hash &tr, int b_blks, int t_cols, int k_arity) {
        Hash h(PC_WIRE_PREFIX "/sb_chal_xof/v3");
        h.put(tr.digest());
        h.put(b_blks);
        h.put(t_cols);
        h.put(k_arity);

        u64 buf[256];
        int pos = 256;
        u64 seek = 0;
        auto next_q36 = [&]() -> u64 {
            for (;;) {
                if (pos == 256) {
                    h.get(buf, sizeof(buf), seek);
                    pos = 0;
                    seek += sizeof(buf);
                }
                u64 v = buf[pos++] & ((1ULL << 36) - 1ULL);
                if (v < Q36)
                    return v;
            }
        };

        ScalarBridgeChallenges sc;
        int bt = b_blks * t_cols;
        for (int rep = 0; rep < 5; ++rep) {
            sc.v5_bt[rep].resize(bt);
            for (int i = 0; i < bt; ++i)
                sc.v5_bt[rep][i] = next_q36();
            for (int r = 0; r < 256; ++r)
                sc.v5_r[rep][r] = next_q36();
            sc.g_sym[rep].resize(k_arity);
            for (int a = 0; a < k_arity; ++a)
                sc.g_sym[rep][a] = next_q36();
            for (int n = 0; n < 16; ++n)
                sc.g_node_w[rep][n] = next_q36();
            sc.g_dv8[rep] = q36_add(2ULL, next_q36() % (Q36 - 3ULL));
            sc.g_dc[rep]  = q36_add(2ULL, next_q36() % (Q36 - 3ULL));
            sc.g_dz4[rep] = q36_add(2ULL, next_q36() % (Q36 - 3ULL));
            sc.g_dr4[rep] = q36_add(2ULL, next_q36() % (Q36 - 3ULL));
            for (int eq = 0; eq < 16; ++eq)
                for (int b = 0; b < 60; ++b)
                    sc.p61_limb_w[rep][eq][b] = next_q36();
            for (int eq = 0; eq < 16; ++eq)
                for (int b = 0; b < 60; ++b)
                    sc.v4_limb_w[rep][eq][b] = next_q36();
            for (int di = 0; di < 7; ++di)
                sc.otp_w[rep][di] = q36_add(1ULL, next_q36() % (Q36 - 1ULL));
        }
        return sc;
    }
};

// ============================================================================
// Exact Radix-4 Carry-Chain Linear Weight Emitter (`Prover` & `Verifier`)
//
// For a single exact integer divisibility identity `sum_i C_i * d_i - M_mod * Q - rhs == 0`
// (`C_i >= 0` up to 94 bits, `rhs in [0, M_mod)`), with its 5-ring carry block at `carry_ring0`:
//   - For each term `(ring_idx, elem_in_64)` with positive integer weight `C_i`:
//     decomposes `C_i` into 48 quaternary limbs `c_b = (C_i >> (2*b)) & 3`, and adds
//     `sum_{b=0}^{47} limb_w[rep][b] * c_b (mod Q36)` onto `(ring_idx, elem_in_64)`!
//   - On `carry_ring0`:
//     * `elem = 0..8` (`plane 0` ONLY!): `- sum_{b=0}^{47} limb_w[rep][b] * ((M_mod * 85^l >> (2*b)) & 3)`
//     * `elem = 9 + b` (`b = 0..46`, all `5` planes `p85[0..4]`): `(limb_w[rep][b+1] - 4 * limb_w[rep][b]) * p85[p]`!
//   - Adds `sum_{b=0}^{47} limb_w[rep][b] * ((rhs >> (2*b)) & 3)` to `rhs_scalars[rep]`!
// ============================================================================
    // Fast precomputed 15-byte (120-bit, all 60 quaternary limbs) LUT evaluator for `radix4_term_weight_q36`:
    struct Radix4ByteLut {
        u64 lut[15][256];
        Radix4ByteLut() = default;
        explicit Radix4ByteLut(const array<u64, 60> &lw) { init(lw); }
        inline void init(const array<u64, 60> &lw) {
            for (int bi = 0; bi < 15; ++bi) {
                u64 w0 = lw[4 * bi + 0], w1 = lw[4 * bi + 1];
                u64 w2 = lw[4 * bi + 2], w3 = lw[4 * bi + 3];
                for (int v = 0; v < 256; ++v) {
                    u128 s = u128(w0) * (v & 3) + u128(w1) * ((v >> 2) & 3) +
                             u128(w2) * ((v >> 4) & 3) + u128(w3) * ((v >> 6) & 3);
                    lut[bi][v] = q36_reduce(s);
                }
            }
        }
        inline u64 eval8(u64 val64) const {
            if (val64 == 0) return 0ULL;
            u64 s0 = lut[0][(val64 >> 0) & 0xff] + lut[1][(val64 >> 8) & 0xff] +
                     lut[2][(val64 >> 16) & 0xff] + lut[3][(val64 >> 24) & 0xff];
            u64 s1 = lut[4][(val64 >> 32) & 0xff] + lut[5][(val64 >> 40) & 0xff] +
                     lut[6][(val64 >> 48) & 0xff] + lut[7][(val64 >> 56) & 0xff];
            return q36_reduce(u128(s0) + u128(s1));
        }
        inline u64 eval12(u128 val120) const {
            u64 lo = u64(val120), hi = u64(val120 >> 64);
            if (hi == 0) return eval8(lo);
            u64 s0 = lut[0][(lo >> 0) & 0xff] + lut[1][(lo >> 8) & 0xff] +
                     lut[2][(lo >> 16) & 0xff] + lut[3][(lo >> 24) & 0xff];
            u64 s1 = lut[4][(lo >> 32) & 0xff] + lut[5][(lo >> 40) & 0xff] +
                     lut[6][(lo >> 48) & 0xff] + lut[7][(lo >> 56) & 0xff];
            u64 s2 = lut[8][(hi >> 0) & 0xff] + lut[9][(hi >> 8) & 0xff] +
                     lut[10][(hi >> 16) & 0xff] + lut[11][(hi >> 24) & 0xff];
            u64 s3 = lut[12][(hi >> 32) & 0xff] + lut[13][(hi >> 40) & 0xff] +
                     lut[14][(hi >> 48) & 0xff];
            return q36_reduce(u128(s0) + u128(s1) + u128(s2) + u128(s3));
        }
    };

inline u64 radix4_term_weight_q36(u128 coeff_pos, const array<u64, 60> &lw) {
    if (coeff_pos == 0)
        return 0ULL;
    u128 s = 0;
    u128 cur = coeff_pos;
    for (int b = 0; b < 60 && cur != 0; ++b) {
        u64 nib = u64(cur & 3ULL);
        if (nib != 0)
            s += u128(lw[b]) * nib;
        cur >>= 2;
    }
    return q36_reduce(s);
}

inline void accumulate_radix4_limbs(i128 *limbs60, u128 coeff_pos, i64 digit_val) {
    if (coeff_pos == 0 || digit_val == 0)
        return;
    u128 cur = coeff_pos;
    for (int b = 0; b < 60 && cur != 0; ++b) {
        u64 nib = u64(cur & 3ULL);
        if (nib != 0)
            limbs60[b] += i128(nib) * i128(digit_val);
        cur >>= 2;
    }
}

template <class AddSinglePlaneFn>
inline void emit_radix4_carry_ring_weights(
    int carry_ring0, u128 m_mod, u128 rhs_val,
    const array<array<u64, 60>, 5> &lw_5,
    const u64 *p85_5, array<u64, 5> &rhs_out,
    AddSinglePlaneFn &&add_single_plane /* (rep, ring_idx, elem, wt_q36) */) {

    u128 m_pow85[9];
    m_pow85[0] = m_mod;
    for (int l = 1; l < 9; ++l)
        m_pow85[l] = m_pow85[l - 1] * 85ULL;

    for (int rep = 0; rep < 5; ++rep) {
        rhs_out[rep] = q36_add(rhs_out[rep], radix4_term_weight_q36(rhs_val, lw_5[rep]));

        // `q_0..4` at `plane 0, elem 0..4`, `q_5..8` at `plane 1, elem 0..3`:
        for (int l = 0; l < 9; ++l) {
            u64 pos_w = radix4_term_weight_q36(m_pow85[l], lw_5[rep]);
            u64 neg_w = (pos_w == 0) ? 0ULL : (Q36 - pos_w);
            if (l < 5)
                add_single_plane(rep, carry_ring0 + 0, l, neg_w);
            else
                add_single_plane(rep, carry_ring0 + 1, l - 5, neg_w);
        }

        // All 5 base-85 planes on `elem = 5 + b` (`carry_b` for `b = 0..58`):
        for (int b = 0; b < 59; ++b) {
            u64 four_wb = q36_reduce(u128(4) * lw_5[rep][b]);
            u64 net_w = q36_sub(lw_5[rep][b + 1], four_wb);
            for (int p = 0; p < 5; ++p)
                add_single_plane(rep, carry_ring0 + p, 5 + b, q36_mul(net_w, p85_5[p]));
        }
    }
}

template <class AddSinglePlaneFn>
inline void emit_radix4_carry_ring_weights_wide(
    int carry_ring0, u128 m_mod, u128 rhs_val,
    const array<array<u64, 60>, 5> &lw_5,
    const u64 *p85_5, array<u64, 5> &rhs_out,
    AddSinglePlaneFn &&add_single_plane) {

    u128 m_pow85[14];
    m_pow85[0] = m_mod;
    for (int l = 1; l < 14; ++l)
        m_pow85[l] = m_pow85[l - 1] * 85ULL;

    for (int rep = 0; rep < 5; ++rep) {
        rhs_out[rep] = q36_add(rhs_out[rep], radix4_term_weight_q36(rhs_val, lw_5[rep]));
        for (int l = 0; l < 14; ++l) {
            u64 pos_w = radix4_term_weight_q36(m_pow85[l], lw_5[rep]);
            u64 neg_w = (pos_w == 0) ? 0ULL : (Q36 - pos_w);
            add_single_plane(rep, carry_ring0 + (l / 5), l % 5, neg_w);
        }
        for (int b = 0; b < 59; ++b) {
            u64 four_wb = q36_reduce(u128(4) * lw_5[rep][b]);
            u64 net_w = q36_sub(lw_5[rep][b + 1], four_wb);
            for (int p = 0; p < 5; ++p)
                add_single_plane(rep, carry_ring0 + p, 5 + b, q36_mul(net_w, p85_5[p]));
        }
    }
}

// ============================================================================
// Streaming Dense Hop-0 Bridge Buffer for Prover (Zero `std::sort`, `< 15 ms`!)
//   - `u1_c_slots`: streaming per-ring `[r_u1_raw]` dual `K0_36^8` slot weights
//                   for `C` + `u1_masks` (eliminates `32M` `SparseEntry` push + sort!)
//   - `dense_w`:    dense `[r_u2_start .. h0.total_rings)` scalar weights
// ============================================================================
struct ProverHop0BridgeBuf {
    int r_u1_raw = 0;
    int r_u2_start = 0;
    int dense_rings = 0;
    int total_rings = 0;
    // Flat rings [lo, hi) are held. A full buffer holds every ring, and its
    // arrays are then indexed from zero: `u1_w` by flat ring, `dense_w` by
    // ring relative to `r_u2_start`. A tile holds a part of each.
    int lo = 0, hi = 0;
    int u1_lo = 0, u1_hi = 0;
    int dense_lo = 0, dense_hi = 0;
    array<vector<u64>, 5> u1_w;     // [5][(u1_hi - u1_lo) * 64]
    vector<u8> u1_dirty;            // [u1_hi - u1_lo]
    array<vector<u64>, 5> dense_w;  // [5][(dense_hi - dense_lo) * 64]
    vector<u8> dense_dirty;         // [dense_hi - dense_lo]
    array<u64, 5> rhs = {};
    // With a recorder set, weights are listed instead of stored. `replay`
    // later adds the listed weights that fall inside a tile.
    struct Entry {
        int ring;
        u8 rep, elem, planes;
        u64 wt;
    };
    vector<Entry> *record = nullptr;

    explicit ProverHop0BridgeBuf(const PlanarHop0Layout &h0) : ProverHop0BridgeBuf(h0, 0, h0.total_rings) {}
    ProverHop0BridgeBuf(const PlanarHop0Layout &h0, int first, int last)
        : r_u1_raw(h0.r_u1_raw), r_u2_start(h0.r_u2_start),
          dense_rings(h0.total_rings - h0.r_u2_start), total_rings(h0.total_rings) {
        SPLIFF_CHECK(first >= 0 && first <= last && last <= total_rings);
        lo = first;
        hi = last;
        u1_lo = std::min(first, r_u1_raw);
        u1_hi = std::min(last, r_u1_raw);
        dense_lo = std::max(first, r_u2_start) - r_u2_start;
        dense_hi = std::max(last, r_u2_start) - r_u2_start;
        u1_dirty.assign(u1_hi - u1_lo, 0);
        dense_dirty.assign(dense_hi - dense_lo, 0);
        for (int rep = 0; rep < 5; ++rep) {
            u1_w[rep].assign(size_t(u1_hi - u1_lo) * 64, 0);
            dense_w[rep].assign(size_t(dense_hi - dense_lo) * 64, 0);
        }
    }

    bool full() const { return lo == 0 && hi == total_rings; }
    bool has(int ring) const { return ring >= lo && ring < hi; }
    // Run `fn(i)` for i in [first, last). Only a full buffer fans out:
    // tiles are already filled one per thread.
    template <class Fn> void each(int first, int last, Fn fn) const {
        if (full())
            par_for(last - first, [&](int i) { fn(first + i); });
        else
            for (int i = first; i < last; ++i)
                fn(i);
    }
    // The 64 weights of a held ring, for writing. Marks the ring as used.
    u64 *at(int rep, int ring) {
        if (ring < r_u1_raw) {
            u1_dirty[ring - u1_lo] = 1;
            return &u1_w[rep][size_t(ring - u1_lo) * 64];
        }
        int rel = ring - r_u2_start - dense_lo;
        dense_dirty[rel] = 1;
        return &dense_w[rep][size_t(rel) * 64];
    }
    // The 64 weights of a ring, or null when it is not held or was never written.
    const u64 *weights(int rep, int ring) const {
        if (!has(ring))
            return nullptr;
        if (ring < r_u1_raw)
            return u1_dirty[ring - u1_lo] ? &u1_w[rep][size_t(ring - u1_lo) * 64] : nullptr;
        if (ring < r_u2_start)
            return nullptr;
        int rel = ring - r_u2_start - dense_lo;
        return dense_dirty[rel] ? &dense_w[rep][size_t(rel) * 64] : nullptr;
    }

    inline void add_single(int rep, int ring_idx, int elem, u64 wt) {
        if (wt == 0)
            return;
        if (record) {
            record->push_back({ring_idx, u8(rep), u8(elem), 1, wt});
            return;
        }
        SPLIFF_CHECK(ring_idx >= r_u2_start || ring_idx < r_u1_raw);
        if (!has(ring_idx))
            return;
        u64 &x = at(rep, ring_idx)[elem];
        x = q36_add(x, wt);
    }

    inline void add_planar(int rep, int base_ring, int elem, int n_planes, u64 wt, const u64 *p85) {
        if (wt == 0)
            return;
        if (record) {
            record->push_back({base_ring, u8(rep), u8(elem), u8(n_planes), wt});
            return;
        }
        for (int l = 0; l < n_planes; ++l)
            add_single(rep, base_ring + l, elem, q36_mul(wt, p85[l]));
    }

    static void sort(vector<Entry> &list) {
        std::stable_sort(list.begin(), list.end(), [](const Entry &x, const Entry &y) { return x.ring < y.ring; });
    }
    void replay(const vector<Entry> &sorted) {
        static constexpr u64 p85[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};
        auto it = std::lower_bound(sorted.begin(), sorted.end(), lo - 5,
                                   [](const Entry &x, int ring) { return x.ring < ring; });
        for (; it != sorted.end() && it->ring < hi; ++it)
            add_planar(it->rep, it->ring, it->elem, it->planes, it->wt, p85);
    }
};

// How the first opening holds its tables. By default the bridge callback
// runs once into a buffer of every ring. With `tile_rings` set it runs
// first on an empty buffer, which yields the right-hand sides, and then
// once per tile and sweep, so it must fill only the rings a buffer holds.
// `rounds` sumcheck rounds (a multiple of three) are answered from tiles
// before the two field tables are built. `release` runs once the opening
// no longer reads `w0_planar`, which the caller may then free.
struct Hop0Tiling {
    int tile_rings = 0;
    int rounds = 0;
    std::function<void()> release;
    // Only the standard DC equations touch C. An external prefix has
    // additional C weights and must leave this off.
    bool repeat_c = false;
    // Optional homogeneous `K0_36` slot equations on `[lo, hi)` flat rings (`RHS == 0`).
    std::function<void(const ScalarBridgeChallenges &, int /*lo*/, int /*hi*/, K0_36 * /*q_slots*/)> extra_slots;
};

// ============================================================================
// Exact Radix-4 `Libra_s1(r_s1_full)` Terminal Leaf Check ([P0-3] + [P1-2 FIX]!)
//   Proves `sum_{v, deg} Libra_s1.coeffs[v][deg] * r_v^deg == expected_lib_s1 (mod PRIME61)`
//   OVER `Z` with ZERO `mod Q36` wraparound using the 3x5=15 carry rings at `OFF_S1_QUO`!
// ============================================================================
inline void pack_libra_s1_exact_carries(
    std::span<const Fp3> r_s1_full, int max_deg /* 2 or 3 */,
    const vector<i64> &s1_coeff_limbs,
    const i8 *ulibra_coeff_rings,
    Fp3 expected_lib_s1, i8 *dst_15_rings) {

    const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    (void)s1_coeff_limbs;
    Fp3 two31_f = Fp3::from(1LL << 31);
    array<array<i128, 60>, 3> limbs3 = {};

    int n_terms = max_deg + 1;
    for (size_t v = 0; v < r_s1_full.size(); ++v) {
        Fp3 rv = r_s1_full[v], rv2 = rv * rv;
        Fp3 p_rv[4] = {Fp3::one(), rv, rv2, rv2 * rv};
        for (int deg = 0; deg < n_terms; ++deg) {
            Fp3 cf = p_rv[deg], cf_hi = cf * two31_f;
            Fp3 b_lo[3] = {cf, {fp61_reduce(u128(5) * cf.c), cf.a, cf.b},
                           {fp61_reduce(u128(5) * cf.b), fp61_reduce(u128(5) * cf.c), cf.a}};
            Fp3 b_hi[3] = {cf_hi, {fp61_reduce(u128(5) * cf_hi.c), cf_hi.a, cf_hi.b},
                           {fp61_reduce(u128(5) * cf_hi.b), fp61_reduce(u128(5) * cf_hi.c), cf_hi.a}};
            int flat0 = int((v * n_terms + deg) * 6);
            for (int coord = 0; coord < 3; ++coord) {
                int f0 = flat0 + 2 * coord + 0, f1 = flat0 + 2 * coord + 1;
                u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                for (int l = 0; l < 5; ++l) {
                    i64 d_lo = ulibra_coeff_rings[size_t((f0 / 64) * 5 + l) * 64 + (f0 % 64)];
                    i64 d_hi = ulibra_coeff_rings[size_t((f1 / 64) * 5 + l) * 64 + (f1 % 64)];
                    for (int out_c = 0; out_c < 3; ++out_c) {
                        accumulate_radix4_limbs(limbs3[out_c].data(), u128(blo3[out_c]) * p85[l], d_lo);
                        accumulate_radix4_limbs(limbs3[out_c].data(), u128(bhi3[out_c]) * p85[l], d_hi);
                    }
                }
            }
        }
    }
    u64 exp3[3] = {expected_lib_s1.a, expected_lib_s1.b, expected_lib_s1.c};
    for (int out_c = 0; out_c < 3; ++out_c)
        pack_exact_radix4_carries(limbs3[out_c], PRIME61, exp3[out_c],
                                  &dst_15_rings[size_t(out_c * 5) * 64]);
}

inline void build_leaf_s1_libra_weights(
    std::span<const Fp3> r_s1_full, int max_deg /* 2 or 3 */, Fp3 expected_lib_s1, Hash &tr,
    array<array<u64, 7>, 5> &ls1_otp_w_out, array<u64, 5> &ls1_rhs_out,
    array<vector<array<K0_36, 8>>, 5> &ls1_q_slots_out) {

    const auto &ring = ring36();
    const u64 p85_5[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    const u128 p85_u128[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};

    // [P1-2 + P0-3 FIX]: Sample independent `F_{Q36}` weights for all `3 x 48 = 144` radix-4 limb equations!
    array<array<array<u64, 60>, 5>, 3> lw_c; // [out_c < 3][rep < 5][b < 60]
    ls1_rhs_out.fill(0ULL);
    for (int rep = 0; rep < 5; ++rep) {
        for (int c = 0; c < 3; ++c)
            for (int b = 0; b < 60; ++b)
                lw_c[c][rep][b] = sample_k0_36(tr, "ls1_lw", u64((rep * 3 + c) * 64 + b)).c[0];
        for (int di = 0; di < 7; ++di)
            ls1_otp_w_out[rep][di] =
                q36_add(1ULL, sample_k0_36(tr, "ls1_otp", u64(rep * 8 + di)).c[0] % (Q36 - 1ULL));
    }

    const int N_COEFF_R = PlanarLibraBankLayout::coeff_rings(int(r_s1_full.size()), max_deg);
    constexpr int N_QUO_R = PlanarLibraBankLayout::R_S1_QUO;          // 15
    const int N_LS1_RINGS = N_COEFF_R + N_QUO_R;
    array<vector<u64>, 5> ls1_coeff_w;
    for (int rep = 0; rep < 5; ++rep)
        ls1_coeff_w[rep].assign(size_t(N_LS1_RINGS) * 64, 0ULL);

    auto add_ls1 = [&](int rep, int ring_idx, int elem, u64 wt) {
        if (wt == 0) return;
        size_t idx = size_t(ring_idx) * 64 + elem;
        ls1_coeff_w[rep][idx] = q36_add(ls1_coeff_w[rep][idx], wt);
    };

    u64 exp3[3] = {expected_lib_s1.a, expected_lib_s1.b, expected_lib_s1.c};
    array<array<Radix4ByteLut, 5>, 3> ls1_luts;
    for (int out_c = 0; out_c < 3; ++out_c) {
        emit_radix4_carry_ring_weights(N_COEFF_R + out_c * 5, PRIME61, exp3[out_c],
                                       lw_c[out_c], p85_5, ls1_rhs_out, add_ls1);
        for (int rep = 0; rep < 5; ++rep)
            ls1_luts[out_c][rep].init(lw_c[out_c][rep]);
    }

    Fp3 two31_f = Fp3::from(1LL << 31);
    int n_terms = max_deg + 1;
    for (size_t v = 0; v < r_s1_full.size(); ++v) {
        Fp3 rv = r_s1_full[v], rv2 = rv * rv;
        Fp3 p_rv[4] = {Fp3::one(), rv, rv2, rv2 * rv};
        for (int deg = 0; deg < n_terms; ++deg) {
            Fp3 cf = p_rv[deg], cf_hi = cf * two31_f;
            Fp3 b_lo[3] = {cf, {fp61_reduce(u128(5) * cf.c), cf.a, cf.b},
                           {fp61_reduce(u128(5) * cf.b), fp61_reduce(u128(5) * cf.c), cf.a}};
            Fp3 b_hi[3] = {cf_hi, {fp61_reduce(u128(5) * cf_hi.c), cf_hi.a, cf_hi.b},
                           {fp61_reduce(u128(5) * cf_hi.b), fp61_reduce(u128(5) * cf_hi.c), cf_hi.a}};
            int flat0 = int((v * n_terms + deg) * 6);
            for (int coord = 0; coord < 3; ++coord) {
                int f0 = flat0 + 2 * coord + 0, f1 = flat0 + 2 * coord + 1;
                u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                for (int l = 0; l < 5; ++l) {
                    int r0 = (f0 / 64) * 5 + l, e0 = f0 % 64;
                    int r1 = (f1 / 64) * 5 + l, e1 = f1 % 64;
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 w0 = q36_reduce(u128(ls1_luts[0][rep].eval12(u128(blo3[0]) * p85_u128[l])) +
                                            u128(ls1_luts[1][rep].eval12(u128(blo3[1]) * p85_u128[l])) +
                                            u128(ls1_luts[2][rep].eval12(u128(blo3[2]) * p85_u128[l])));
                        u64 w1 = q36_reduce(u128(ls1_luts[0][rep].eval12(u128(bhi3[0]) * p85_u128[l])) +
                                            u128(ls1_luts[1][rep].eval12(u128(bhi3[1]) * p85_u128[l])) +
                                            u128(ls1_luts[2][rep].eval12(u128(bhi3[2]) * p85_u128[l])));
                        add_ls1(rep, r0, e0, w0);
                        add_ls1(rep, r1, e1, w1);
                    }
                }
            }
        }
    }

    for (int rep = 0; rep < 5; ++rep) {
        ls1_q_slots_out[rep].resize(N_LS1_RINGS);
        for (int r = 0; r < N_LS1_RINGS; ++r)
            ls1_q_slots_out[rep][r] = ring.vec64_to_k0_dual(&ls1_coeff_w[rep][size_t(r) * 64]);
    }
}

// ============================================================================
// Reusable Succinct ZK Outer Cascade Prover & Verifier (Causality-Sound v3!)
//
// Enforces [P0-1]:
//   At EVERY hop `step = 0 .. 5`:
//     1. Commit `w_cur` (`T_s`) -> `hops[step].u_pre` (with 16 dense LHL rings!) AND
//        absorb `u_pre` into `tr` **STRICTLY BEFORE** sampling `ScalarBridgeChallenges`
//        (at `step == 0`) or `StepTieChallenges` (at `step > 0`) AND **STRICTLY BEFORE**
//        running `prove_k0_slot_sumcheck` (`r_sc_cur`)!
//     2. Run `prove_k0_slot_sumcheck` -> `rounds`, `r_sc_cur`, `z_ev_s`.
//     3. Commit `z_ev_s` -> `hops[step].u_post` (with 16 dense LHL rings!) AND absorb
//        `u_post` into `tr` **STRICTLY BEFORE** sampling folding challenges `c_s`!
// ============================================================================
using ProverBuildBridgeCallback = std::function<void(
    const ScalarBridgeChallenges & /*sb_chal*/, ProverHop0BridgeBuf & /*bridge_out*/)>;

inline void prove_hop0_and_cascade_zk(
    const PlanarHop0Layout &h0, int b_blks_for_sb, int t_cols_for_sb, int k_for_sb,
    const OuterCascadeSpec &spec, const OuterPublicKeys &pk,
    const ProverBuildBridgeCallback &build_bridge_cb,
    std::span<const Fp3> r_s1_full, int s1_max_deg, Fp3 expected_lib_s1,
    const vector<LibraMaskK0> &libras_k0,
    const vector<i8> &ulibra_planar,
    const auto &w0_planar,
    const array<u8, 32> &zk_seed, Hash &tr, SuccinctProofWire &proof, const Hop0Tiling &tiling = {}) {

    const auto &ring = ring36();
    const u64 p85_6[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};

    // Hop 0 reads `w0_planar` in place. Its column `col` is the flat rings
    // [col * dpc0, (col + 1) * dpc0) followed by three LHL rings.
    const OuterStepSpec &s0 = spec.steps[0];
    const int dpc0 = s0.r_col - 3;
    SPLIFF_CHECK(i64(s0.m_cols) * dpc0 >= h0.total_rings);
    vector<i8> lhl0(size_t(s0.m_cols) * 3 * 64);
    {
        Hash hb(PC_WIRE_PREFIX "/hop0_col_lhl/v3");
        hb.bytes(zk_seed.data(), 32);
        vector<u32> rnd(lhl0.size());
        hb.get(rnd.data(), rnd.size() * sizeof(u32), 0);
        for (size_t j = 0; j < rnd.size(); ++j)
            lhl0[j] = i8(int(rnd[j] % 85) - 42);
    }
    static const i8 zero_ring[64] = {};
    vector<i8> w_cur; // later hops and the leaf: [m_cols][r_col][64]
    auto ring_at = [&](size_t step, int col, int r, i8 *scratch) -> const i8 * {
        if (step)
            return &w_cur[(size_t(col) * spec.steps[step].r_col + r) * 64];
        if (r >= dpc0)
            return &lhl0[(size_t(col) * 3 + (r - dpc0)) * 64];
        size_t fr = size_t(col) * dpc0 + r;
        return fr < size_t(h0.total_rings) ? planar_ring(w0_planar, fr, scratch) : zero_ring;
    };
    auto ring_slots = [&](const i8 *digits) {
        u64 p64[64];
        for (int j = 0; j < 64; ++j)
            p64[j] = q36_from_signed(digits[j]);
        return ring.poly_to_slots_k0(p64);
    };

    proof.hops.resize(spec.steps.size());
    K0_36 target_cur = K0_36::zero();
    vector<K0_36> r_sc_prev;
    K0_36 prev_final_claim = K0_36::zero();
    K0_36 q_prev_at_r = K0_36::zero();
    vector<array<i8, 64>> c_prev;
    vector<u64> u_pre_prev, u_post_prev;

    for (size_t step = 0; step < spec.steps.size(); ++step) {
        const auto &sp = spec.steps[step];
        PlanarStepInputLayout nxt_lay(sp.m_cols, sp.r_col, sp.kb, sp.dz);
        auto rings = [&](int col, int r, i8 *scratch) { return ring_at(step, col, r, scratch); };

        // [P0-1 FIX]: Commit the columns -> `t_s` -> `hops[step].u_pre` AND absorb `u_pre` into `tr`
        // STRICTLY BEFORE sampling challenges or running the sumcheck!!
        vector<u64> t_s;
        if (step == 0)
            pk.hop_keys[0].commit_rings([&](int c, int r, i8 *dst) {
                auto src = rings(c, r, dst);
                if (src != dst) std::copy_n(src, 64, dst);
            }, sp.m_cols, sp.r_col, sp.kb, t_s);
        else
            pk.hop_keys[step].commit_cols_fast_slots(w_cur, w_cur.size(), sp.m_cols, sp.r_col, sp.kb, t_s);
        if (tiling.tile_rings) pk.hop_keys[step].release_pages();
        vector<i8> u_pre_planar(size_t(nxt_lay.u_pre_rings) * 64, 0);
        for (int i = 0; i < sp.m_cols * sp.kb; ++i)
            pack_ring_planar_u36_slots(&t_s[size_t(i) * 64], &u_pre_planar[size_t(i * 6) * 64]);
        {
            Hash hbl(PC_WIRE_PREFIX "/u_pre_lhl/v3");
            hbl.bytes(zk_seed.data(), 32);
            hbl.put(step);
            vector<u32> rnd(PlanarStepInputLayout::R_STEP_BLIND * 64);
            hbl.get(rnd.data(), rnd.size() * sizeof(u32), 0);
            i8 *dst_bl = &u_pre_planar[size_t(nxt_lay.r_t_prev) * 64];
            for (size_t j = 0; j < rnd.size(); ++j)
                dst_bl[j] = i8(int(rnd[j] % 85) - 42);
        }
        pk.hop_roots_pre[step].commit_cols_fast_slots(
            u_pre_planar.data(), u_pre_planar.size(), 1, nxt_lay.u_pre_rings, 6,
            proof.hops[step].u_pre);
        tr.bytes(proof.hops[step].u_pre.data(), proof.hops[step].u_pre.size() * sizeof(u64));
        if (step == 0) {
            pk.hop_keys[0].release_pages();
            pk.hop_roots_pre[0].release_pages();
        }


        // Now that the columns are bound by `hops[step].u_pre`, draw step equations & `target_cur`,
        // then run the zero-sum Libra-masked `K0_36` sumcheck on them.
        const LibraMaskK0 &libra = libras_k0[step];
        vector<K0_36> r_sc_cur;
        vector<u64> z_ev_s;
        K0_36 w_eval_at_r, q_at_r_exact, masked_claim_unused;
        if (step == 0) {
            auto sb_chal = ScalarBridgeChallenges::sample(tr, b_blks_for_sb, t_cols_for_sb, k_for_sb);
            const int n_rings = h0.total_rings;
            const bool tiled = tiling.tile_rings > 0;
            const int tile = tiled ? tiling.tile_rings : 4096;
            const int bits_r0 = int(std::bit_width(unsigned(std::max(1, s0.r_col - 1))));
            // Avoid a second bridge sweep when the two unfolded tables
            // fit in 512 MiB. Streamed callers retain their own budget.
            size_t table_bytes = (size_t(sp.m_cols) << bits_r0) * 8 * 2 * sizeof(K0_36);
            const int tiled_rounds = tiled ? std::min(tiling.rounds - tiling.rounds % 3, 3 + bits_r0 - bits_r0 % 3)
                                           : (table_bytes <= (512ULL << 20) ? 0 : 3);

            // Without tiling this buffer holds every ring. With tiling it is empty and
            // the call yields only the right-hand sides.
            ProverHop0BridgeBuf whole(h0, 0, tiled ? 0 : n_rings);
            build_bridge_cb(sb_chal, whole);
            // C[b,a] has the same codeword weights as C[0,0] times
            // g_dc^(5*(b*K+a)). The dual map and multiplication by mu
            // are linear over Q36. Perform both once per template.
            using Slots = array<K0_36, 8>;
            const int repeat_end = tiled && tiling.repeat_c ? h0.r_u1_c : 0;
            const int stride = h0.cw / 64 * 5;
            vector<array<Slots, 5>> dc;
            vector<array<u64, 5>> powers;
            if (repeat_end) {
                SPLIFF_CHECK(repeat_end % stride == 0);
                ProverHop0BridgeBuf base(h0, 0, stride);
                build_bridge_cb(sb_chal, base);
                dc.resize(stride);
                powers.resize(repeat_end / stride);
                for (int rep = 0; rep < 5; ++rep) {
                    for (int r = 0; r < stride; ++r)
                        dc[r][rep] = ring.vec64_to_k0_dual(base.weights(rep, r));
                    u64 g = sb_chal.g_dc[rep], g2 = q36_mul(g, g);
                    u64 step = q36_mul(q36_mul(g2, g2), g), x = 1;
                    for (auto &p : powers) {
                        p[rep] = x;
                        x = q36_mul(x, step);
                    }
                }
            }
            auto with_weights = [&](int lo, int hi, auto &&body) {
                if (!tiled)
                    return body(whole);
                if (hi <= repeat_end)
                    return body(whole);
                ProverHop0BridgeBuf part(h0, std::max(lo, repeat_end), hi);
                build_bridge_cb(sb_chal, part);
                body(part);
            };

            int r_otp_base = h0.r_u2_start + h0.r_u2_tot - PlanarHop0Layout::R_OTP_RINGS;
            auto is_otp = [&](int fr) { return fr >= r_otp_base && fr < r_otp_base + PlanarHop0Layout::R_OTP_RINGS; };
            // Slot weights of one equation on one flat ring, with its OTP lift blinding.
            auto rep_slots = [&](const ProverHop0BridgeBuf &b, int fr, int rep) {
                array<K0_36, 8> slots{};
                if (fr < repeat_end) {
                    u64 w = powers[fr / stride][rep];
                    const auto &v = dc[fr % stride][rep];
                    for (int s = 0; s < 8; ++s) slots[s] = v[s].scale(w);
                    return slots;
                }
                if (const u64 *w = b.weights(rep, fr))
                    slots = ring.vec64_to_k0_dual(w);
                if (is_otp(fr)) {
                    int di = (fr - r_otp_base) / 6, l = (fr - r_otp_base) % 6;
                    K0_36 mask{};
                    mask.c[di + 1] = sb_chal.otp_w[rep][di];
                    slots[rep] = slots[rep] + mask.scale(p85_6[l]);
                }
                return slots;
            };

            array<K0_36, 5> lift_full;
            {
                int n_tiles = (n_rings + tile - 1) / tile;
                int n_chunks = std::min({n_tiles, 12, std::max(1, g_max_threads)});
                vector<array<K0_36, 5>> parts(n_chunks);
                par_for(n_chunks, [&](int chunk) {
                    array<K0Dot, 5> loc{};
                    int t0 = int(i64(n_tiles) * chunk / n_chunks), t1 = int(i64(n_tiles) * (chunk + 1) / n_chunks);
                    for (int t = t0; t < t1; ++t) {
                        int lo = t * tile, hi = std::min(n_rings, lo + tile);
                        with_weights(lo, hi, [&](const ProverHop0BridgeBuf &b) {
                            for (int fr = lo; fr < hi; ++fr) {
                                if (fr >= repeat_end && !b.weights(0, fr) && !is_otp(fr))
                                    continue;
                                i8 tmp[64];
                                auto w_sl = ring_slots(planar_ring(w0_planar, fr, tmp));
                                for (int rep = 0; rep < 5; ++rep) {
                                    auto q_sl = rep_slots(b, fr, rep);
                                    for (int s = 0; s < 8; ++s)
                                        loc[rep].add(q_sl[s], w_sl[s]);
                                    // Once the scalar lift has consumed this ring, reuse
                                    // its storage for the dual slots (including the OTP).
                                    if (!tiled)
                                        std::memcpy(whole.at(rep, fr), q_sl.data(), sizeof(q_sl));
                                }
                            }
                        });
                    }
                    for (int rep = 0; rep < 5; ++rep)
                        parts[chunk][rep] = loc[rep].sum();
                });
                for (int rep = 0; rep < 5; ++rep) {
                    K0_36 acc{};
                    for (const auto &part : parts)
                        acc = acc + part[rep];
                    SPLIFF_CHECK(acc.c[0] == whole.rhs[rep]);
                    lift_full[rep] = acc;
                    for (int k = 1; k < 8; ++k)
                        proof.hop0_lifts[rep * 7 + (k - 1)] = acc.c[k];
                }
            }
            tr.bytes(proof.hop0_lifts.data(), sizeof(proof.hop0_lifts));

            vector<array<K0_36, 8>> alpha_u1(6), alpha_u2(6), alpha_u3(6);
            vector<array<K0_36, 8>> alpha_u1b(PlanarHop0Layout::U_BLK_KB), alpha_u2b(PlanarHop0Layout::U_BLK_KB), alpha_u3b(PlanarHop0Layout::U_BLK_KB);
            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 8; ++s) {
                    alpha_u1[k][s] = sample_k0_36(tr, "h0_au1", u64(k * 8 + s));
                    alpha_u2[k][s] = sample_k0_36(tr, "h0_au2", u64(k * 8 + s));
                    alpha_u3[k][s] = sample_k0_36(tr, "h0_au3", u64(k * 8 + s));
                }
            K0_36 gamma_u1b = sample_k0_36(tr, "h0_gu1b", 0);
            K0_36 gamma_u2b = sample_k0_36(tr, "h0_gu2b", 0);
            K0_36 gamma_u3b = sample_k0_36(tr, "h0_gu3b", 0);
            for (int k = 0; k < PlanarHop0Layout::U_BLK_KB; ++k)
                for (int s = 0; s < 8; ++s) {
                    alpha_u1b[k][s] = sample_k0_36(tr, "h0_au1b", u64(k * 8 + s));
                    alpha_u2b[k][s] = sample_k0_36(tr, "h0_au2b", u64(k * 8 + s));
                    alpha_u3b[k][s] = sample_k0_36(tr, "h0_au3b", u64(k * 8 + s));
                }
            array<K0_36, 5> mu_rep;
            for (int rep = 0; rep < 5; ++rep)
                mu_rep[rep] = sample_k0_36(tr, "h0_mu", u64(rep));
            for (auto &group : dc)
                for (int rep = 0; rep < 5; ++rep)
                    for (auto &x : group[rep]) x = x * mu_rep[rep];


            // Only block keys use block-local indices. Top keys use absolute
            // indices within the top section, even for large sections.
            constexpr int KB = PlanarHop0Layout::U_BLK_KB, PERIOD = PlanarHop0Layout::U_BLK_RINGS;
            auto f_u1_top = pk.root_u1.slot_functional_base(h0.r_u1_top_tot, 6, alpha_u1);
            pk.root_u1.release_pages();
            auto f_u1_blk = pk.root_u1_blk.slot_functional_base(PERIOD, KB, alpha_u1b);
            pk.root_u1_blk.release_pages();
            auto f_u2_top = pk.root_u2.slot_functional_base(h0.u2_top_rings(), 6, alpha_u2);
            pk.root_u2.release_pages();
            auto f_u2_blk = pk.root_u2_blk.slot_functional_base(std::min(PERIOD, h0.r_u2_raw), KB, alpha_u2b);
            pk.root_u2_blk.release_pages();
            auto f_u3_top = pk.root_u3.slot_functional_base(h0.r_u3_top_tot, 6, alpha_u3);
            pk.root_u3.release_pages();
            auto f_u3_blk = pk.root_u3_blk.slot_functional_base(PERIOD, KB, alpha_u3b);
            pk.root_u3_blk.release_pages();
            vector<K0_36> g_u1(h0.n_u1_blks, K0_36::one()), g_u2(h0.n_u2_blks, K0_36::one()), g_u3(h0.n_u3_blks, K0_36::one());
            for (int i = 1; i < h0.n_u1_blks; ++i)
                g_u1[i] = g_u1[i - 1] * gamma_u1b;
            for (int i = 1; i < h0.n_u2_blks; ++i)
                g_u2[i] = g_u2[i - 1] * gamma_u2b;
            for (int i = 1; i < h0.n_u3_blks; ++i)
                g_u3[i] = g_u3[i - 1] * gamma_u3b;
            // Add the opening weights of flat ring `fr` to its eight slots.
            auto two_tier = [&](int t, int raw, int mid, const auto &f_blk, const auto &f_top,
                                const vector<K0_36> &g, const auto &alpha_b, K0_36 *q) {
                if (t < raw) {
                    const auto &f = f_blk[t % PERIOD];
                    for (int s = 0; s < 8; ++s)
                        q[s] = q[s] + g[t / PERIOD] * f[s];
                    return;
                }
                t -= raw;
                const auto &f = f_top[t];
                for (int s = 0; s < 8; ++s)
                    q[s] = q[s] + f[s];
                if (t < mid) {
                    int blk = t / (KB * 6), k = (t / 6) % KB, l = t % 6;
                    for (int s = 0; s < 8; ++s)
                        q[s] = q[s] - (g[blk] * alpha_b[k][s]).scale(p85_6[l]);
                }
            };
            auto opening = [&](int fr, K0_36 *q) {
                if (fr < h0.r_u2_start)
                    two_tier(fr, h0.r_u1_raw, h0.r_u1_mid, f_u1_blk, f_u1_top, g_u1, alpha_u1b, q);
                else if (fr < h0.r_u3_start)
                    two_tier(fr - h0.r_u2_start, h0.r_u2_raw, h0.r_u2_mid, f_u2_blk, f_u2_top, g_u2,
                             alpha_u2b, q);
                else if (fr < h0.r_dc_start)
                    two_tier(fr - h0.r_u3_start, h0.r_u3_raw, h0.r_u3_mid, f_u3_blk, f_u3_top, g_u3,
                             alpha_u3b, q);
            };

            target_cur = K0_36::zero();
            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 8; ++s) {
                    K0_36 u1_ks, u2_ks, u3_ks;
                    std::copy_n(&proof.u1_pre_j[(k * 8 + s) * 8], 8, u1_ks.c.data());
                    std::copy_n(&proof.u2_post_j[(k * 8 + s) * 8], 8, u2_ks.c.data());
                    std::copy_n(&proof.u3_post_s1[(k * 8 + s) * 8], 8, u3_ks.c.data());
                    target_cur = target_cur + alpha_u1[k][s] * u1_ks + alpha_u2[k][s] * u2_ks +
                                 alpha_u3[k][s] * u3_ks;
                }
            for (int rep = 0; rep < 5; ++rep)
                target_cur = target_cur + mu_rep[rep] * lift_full[rep];

            // Slot values of the witness and of every equation's weights on rings [r0, r1) of a column.
            auto eval = [&](int col, int r0, int r1, K0_36 *p, K0_36 *q) {
                for (int r = r0; r < r1; ++r) {
                    i8 tmp[64];
                    const i8 *digits = rings(col, r, tmp);
                    if (digits != zero_ring) {
                        auto slots = ring_slots(digits);
                        std::copy_n(slots.data(), 8, p + size_t(r - r0) * 8);
                    }
                }
                i64 lo = i64(col) * dpc0 + r0, hi = std::min(i64(col) * dpc0 + std::min(r1, dpc0), i64(n_rings));
                if (lo >= hi)
                    return;
                with_weights(int(lo), int(hi), [&](const ProverHop0BridgeBuf &b) {
                    for (int fr = int(lo); fr < int(hi); ++fr) {
                        K0_36 *qr = q + size_t(fr - lo) * 8;
                        opening(fr, qr);
                        if (fr < repeat_end) {
                            const auto &v = dc[fr % stride];
                            const auto &w = powers[fr / stride];
                            for (int s = 0; s < 8; ++s)
                                for (int i = 0; i < 8; ++i) {
                                    u128 x = qr[s].c[i];
                                    for (int rep = 0; rep < 5; ++rep)
                                        x += u128(w[rep]) * v[rep][s].c[i];
                                    qr[s].c[i] = q36_reduce(x);
                                }
                            continue;
                        }
                        if (!b.weights(0, fr) && !is_otp(fr))
                            continue;
                        array<K0Dot, 8> mix{};
                        for (int rep = 0; rep < 5; ++rep) {
                            array<K0_36, 8> slots;
                            if (tiled)
                                slots = rep_slots(b, fr, rep);
                            else
                                std::memcpy(static_cast<void *>(slots.data()), b.weights(rep, fr), sizeof(slots));
                            for (int s = 0; s < 8; ++s)
                                mix[s].add(mu_rep[rep], slots[s]);
                        }
                        for (int s = 0; s < 8; ++s)
                            qr[s] = qr[s] + mix[s].sum();
                    }
                });
                if (tiling.extra_slots)
                    tiling.extra_slots(sb_chal, int(lo), int(hi), q);
            };
            tiled_k0_slot_sumcheck(eval, sp.m_cols, sp.r_col, tile, tiled_rounds, target_cur, libra, tr,
                                   masked_claim_unused, proof.hops[0].rounds, r_sc_cur, w_eval_at_r,
                                   q_at_r_exact);

            // Per-column 8-slot evaluation `Z_s[col, s] = sum_r eq_r[r] * Psi(W[col, r])[s]`:
            auto eq_r = build_eq_k0_36(std::span<const K0_36>(r_sc_cur.data() + 3, bits_r0));
            z_ev_s.assign(size_t(sp.m_cols) * 64, 0ULL);
            par_for(sp.m_cols, [&](int col) {
                array<K0Dot, 8> acc{};
                for (int r = 0; r < sp.r_col; ++r) {
                    i8 tmp[64];
                    const i8 *digits = rings(col, r, tmp);
                    if (digits == zero_ring)
                        continue;
                    auto slots = ring_slots(digits);
                    for (int s = 0; s < 8; ++s)
                        acc[s].add(eq_r[r], slots[s]);
                }
                for (int s = 0; s < 8; ++s)
                    std::copy_n(acc[s].sum().c.data(), 8, &z_ev_s[size_t(col) * 64 + s * 8]);
            });
        } else {
            const auto &prev_sp = spec.steps[step - 1];
            auto ch = StepTieChallenges::sample(tr, prev_sp.kb);
            int bits_rs = int(std::bit_width(unsigned(std::max(1, sp.r_col - 1))));
            int bits_cs = int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
            int n_vars_s = 3 + bits_rs + bits_cs;
            if (tiling.tile_rings > 0 && n_vars_s >= 17) {
                vector<K0_36> flat_q;
                build_step_equations(int(step - 1), prev_sp.m_cols, prev_sp.r_col, prev_sp.kb, prev_sp.dz,
                                     0 /* flat_mode */, sp.r_col, sp.r_col - 3,
                                     pk.hop_keys[step - 1],
                                     pk.hop_roots_pre[step - 1], pk.hop_roots_post[step - 1],
                                     pk.root_ulibra, proof.u_libra,
                                     u_pre_prev, u_post_prev, c_prev, r_sc_prev, prev_final_claim,
                                     q_prev_at_r, ch, &flat_q, nullptr, nullptr, target_cur, spec.bank);
                const int dpc_s = sp.r_col - 3;
                const int n_flat_s = int(flat_q.size() / 8);
                auto eval_s = [&](int col, int r0, int r1, K0_36 *p, K0_36 *q) {
                    for (int r = r0; r < r1; ++r) {
                        auto sl = ring_slots(&w_cur[(size_t(col) * sp.r_col + r) * 64]);
                        std::copy_n(sl.data(), 8, p + size_t(r - r0) * 8);
                        if (r < dpc_s) {
                            int fr = col * dpc_s + r;
                            if (fr < n_flat_s)
                                std::copy_n(&flat_q[size_t(fr) * 8], 8, q + size_t(r - r0) * 8);
                        }
                    }
                };
                int tr_s = (n_vars_s >= 19) ? 6 : 3;
                tiled_k0_slot_sumcheck(eval_s, sp.m_cols, sp.r_col, 128, tr_s, target_cur, libra, tr,
                                       masked_claim_unused, proof.hops[step].rounds, r_sc_cur,
                                       w_eval_at_r, q_at_r_exact);
                vector<K0_36>().swap(flat_q);
                auto eq_rs = build_eq_k0_36(std::span<const K0_36>(r_sc_cur.data() + 3, bits_rs));
                z_ev_s.assign(size_t(sp.m_cols) * 64, 0ULL);
                par_for(sp.m_cols, [&](int col) {
                    array<K0Dot, 8> acc{};
                    for (int r = 0; r < sp.r_col; ++r) {
                        auto sl = ring_slots(&w_cur[(size_t(col) * sp.r_col + r) * 64]);
                        for (int s = 0; s < 8; ++s)
                            acc[s].add(eq_rs[r], sl[s]);
                    }
                    for (int s = 0; s < 8; ++s)
                        std::copy_n(acc[s].sum().c.data(), 8, &z_ev_s[size_t(col) * 64 + s * 8]);
                });
            } else {
                ScratchTable<K0_36> q_table;
                build_step_equations(int(step - 1), prev_sp.m_cols, prev_sp.r_col, prev_sp.kb, prev_sp.dz,
                                     sp.m_cols, sp.r_col, sp.r_col - 3,
                                     pk.hop_keys[step - 1],
                                     pk.hop_roots_pre[step - 1], pk.hop_roots_post[step - 1],
                                     pk.root_ulibra, proof.u_libra,
                                     u_pre_prev, u_post_prev, c_prev, r_sc_prev, prev_final_claim,
                                     q_prev_at_r, ch, &q_table.resident(), nullptr, nullptr, target_cur, spec.bank);
                fold_k0_slot_sumcheck(w_cur, w_cur.size(), sp.m_cols, sp.r_col, q_table,
                                      target_cur, libra, tr, masked_claim_unused,
                                      proof.hops[step].rounds, r_sc_cur, z_ev_s, w_eval_at_r);
                // The sumcheck folds q at exactly the same point as w.
                q_at_r_exact = q_table[0];
            }
        }
        SPLIFF_CHECK(masked_claim_unused == target_cur);

        K0_36 running = target_cur;
        for (size_t i = 0; i < r_sc_cur.size(); ++i)
            running = proof.hops[step].rounds[i].eval(r_sc_cur[i]);
        K0_36 libra_end = libra.eval_at_point(r_sc_cur);
        SPLIFF_CHECK(w_eval_at_r * q_at_r_exact + libra_end == running);

        // Commit `z_ev_s` -> `hops[step].u_post` AND absorb `u_post` BEFORE sampling `c_prev`!
        vector<i8> u_post_planar(size_t(nxt_lay.u_post_rings) * 64, 0);
        for (int col = 0; col < sp.m_cols; ++col)
            pack_ring_planar_u36_slots(&z_ev_s[size_t(col) * 64], &u_post_planar[size_t(col * 6) * 64]);
        {
            Hash hbl(PC_WIRE_PREFIX "/u_post_lhl/v3");
            hbl.bytes(zk_seed.data(), 32);
            hbl.put(step);
            vector<u32> rnd(PlanarStepInputLayout::R_STEP_BLIND * 64);
            hbl.get(rnd.data(), rnd.size() * sizeof(u32), 0);
            i8 *dst_bl = &u_post_planar[size_t(nxt_lay.r_zev_prev) * 64];
            for (size_t j = 0; j < rnd.size(); ++j)
                dst_bl[j] = i8(int(rnd[j] % 85) - 42);
        }
        pk.hop_roots_post[step].commit_cols_fast_slots(
            u_post_planar.data(), u_post_planar.size(), 1, nxt_lay.u_post_rings, 6,
            proof.hops[step].u_post);
        tr.bytes(proof.hops[step].u_post.data(), proof.hops[step].u_post.size() * sizeof(u64));

        c_prev.resize(sp.m_cols);
        for (int col = 0; col < sp.m_cols; ++col)
            c_prev[col] = sample_challenge_c64(tr, "hop_c", int(step * 1024 + col));

        const bool is_last_hop = (step + 1 == spec.steps.size());
        int extra_bank_rings = is_last_hop ? spec.bank.total()
                                           : spec.bank.committed();
        int total_flat_rings = nxt_lay.total_active_rings + extra_bank_rings;

        vector<i8> next_flat(size_t(total_flat_rings) * 64, 0);
        // Fold 64 consecutive rings of every column at a time.
        par_for((sp.r_col + 63) / 64, [&](int tile) {
            int r0 = tile * 64, n = std::min(64, sp.r_col - r0);
            i64 acc[64][64] = {};
            for (int col = 0; col < sp.m_cols; ++col)
                for (int r = 0; r < n; ++r) {
                    i64 d64[64];
                    i8 tmp[64];
                    std::copy_n(rings(col, r0 + r, tmp), 64, d64);
                    negacyclic_mul64_i64(c_prev[col].data(), d64, acc[r]);
                }
            for (int r = 0; r < n; ++r)
                pack_ring_planar_i64(acc[r], sp.dz, &next_flat[size_t((r0 + r) * sp.dz) * 64]);
        });
        if (step == 0 && tiling.release)
            tiling.release();
        memcpy(&next_flat[size_t(nxt_lay.off_t_prev) * 64], u_pre_planar.data(), u_pre_planar.size());
        memcpy(&next_flat[size_t(nxt_lay.off_zev_prev) * 64], u_post_planar.data(), u_post_planar.size());
        memcpy(&next_flat[size_t(nxt_lay.total_active_rings) * 64], ulibra_planar.data(),
               size_t(extra_bank_rings) * 64);

        int m_next = !is_last_hop ? spec.steps[step + 1].m_cols : spec.m_leaf;
        int r_next = !is_last_hop ? spec.steps[step + 1].r_col : spec.r_leaf;
        int data_per_col = !is_last_hop ? (r_next - 3) : (r_next - 36);
        int blind_rings_per_col = r_next - data_per_col;

        w_cur.assign(size_t(m_next) * r_next * 64, 0);
        {
            Hash hcb(PC_WIRE_PREFIX "/col_mlwe_lhl/v3");
            hcb.bytes(zk_seed.data(), 32);
            hcb.put(step + 1);
            vector<u32> rnd(size_t(m_next) * blind_rings_per_col * 64);
            hcb.get(rnd.data(), rnd.size() * sizeof(u32), 0);
            for (int col = 0; col < m_next; ++col)
                for (int br = 0; br < blind_rings_per_col; ++br)
                    for (int j = 0; j < 64; ++j)
                        w_cur[(size_t(col) * r_next + data_per_col + br) * 64 + j] =
                            i8(int(rnd[(col * blind_rings_per_col + br) * 64 + j] % 85) - 42);
        }
        for (int fr = 0; fr < total_flat_rings; ++fr) {
            int col = fr / data_per_col, r_in = fr % data_per_col;
            SPLIFF_CHECK(col < m_next);
            memcpy(&w_cur[(size_t(col) * r_next + r_in) * 64], &next_flat[size_t(fr) * 64], 64);
        }

        u_pre_prev = proof.hops[step].u_pre;
        u_post_prev = proof.hops[step].u_post;
        r_sc_prev = std::move(r_sc_cur);
        prev_final_claim = running;
        q_prev_at_r = q_at_r_exact;
        pk.hop_keys[step].release_pages();
        pk.hop_roots_pre[step].release_pages();
        pk.hop_roots_post[step].release_pages();
        if (step == 0) {
            pk.root_u1.release_pages();
            pk.root_u1_blk.release_pages();
            pk.root_u2.release_pages();
            pk.root_u2_blk.release_pages();
            pk.root_u3.release_pages();
            pk.root_u3_blk.release_pages();
        }
    }

    // 3. Compact `ML`-Column Schnorr / FIPS-204 Terminal Leaf (`ML = spec.m_leaf`, Implicit `t_y` & `U[:,y]`!):
    //    - `36` UNTOUCHED dense blinding rings per column (`r_in = dpc_leaf .. r_leaf - 1`),
    //      against `kb_leaf + ML` published ring equations -> `>= 11` FULL RINGS (`>= 704` MLWE dims) of headroom!
    //    - Diagonal zero-sum cancellation uses 2 dedicated DATA rings `total_data_before_cancel + 0, 1`!
    //    - `t_leaf_data` (`T_leaf[0..ML-1]`) is committed AND absorbed into `tr` BEFORE `ls1` & `leaf_ch`!
    //    - `t_gauss` (`A_leaf * y_gauss`) and `u_gauss` (`L_i(y_gauss)`) are NEVER serialized on the wire;
    //      ONLY `leaf_chal_seed = H(tr || t_gauss || u_gauss)` (`32 B`!) is sent!
    const auto &last_sp = spec.steps.back();
    const int ML = spec.m_leaf;
    SPLIFF_CHECK(ML >= 2 && ML <= 16);
    int bits_rl = int(std::bit_width(unsigned(std::max(1, spec.r_leaf - 1))));
    int dpc_leaf = spec.r_leaf - 36;
    PlanarStepInputLayout last_lay(last_sp.m_cols, last_sp.r_col, last_sp.kb, last_sp.dz);
    int off_libra_bank_leaf = last_lay.total_active_rings;
    int total_data_before_cancel = off_libra_bank_leaf + spec.bank.total();
    SPLIFF_CHECK(total_data_before_cancel + 2 <= ML * dpc_leaf);

    int cancel_fr0 = total_data_before_cancel;
    int cancel_fr1 = total_data_before_cancel + 1;
    int cancel_c0 = cancel_fr0 / dpc_leaf, cancel_r0 = cancel_fr0 % dpc_leaf;
    int cancel_c1 = cancel_fr1 / dpc_leaf, cancel_r1 = cancel_fr1 % dpc_leaf;
    {
        i64 diag_sum[64] = {};
        for (int i = 0; i < ML; ++i)
            for (int c = 0; c < 64; ++c)
                diag_sum[c] -= i64(w_cur[(size_t(i) * spec.r_leaf + dpc_leaf + i) * 64 + c]);
        i8 cancel_2rings[2 * 64];
        pack_ring_planar_i64(diag_sum, 2, cancel_2rings);
        memcpy(&w_cur[(size_t(cancel_c0) * spec.r_leaf + cancel_r0) * 64], &cancel_2rings[0], 64);
        memcpy(&w_cur[(size_t(cancel_c1) * spec.r_leaf + cancel_r1) * 64], &cancel_2rings[64], 64);
    }

    // [P0-1 FIX at Leaf]: Commit `t_leaf_data` (`T_leaf[0..1]`) AND absorb into `tr` BEFORE `leaf_ch` & `ls1` challenges!
    vector<u64> t_leaf_data;
    pk.leaf_key.commit_cols_fast_slots(w_cur, w_cur.size(), ML, spec.r_leaf,
                                       spec.kb_leaf, t_leaf_data);
    tr.bytes(t_leaf_data.data(), t_leaf_data.size() * sizeof(u64));

    array<array<u64, 7>, 5> ls1_otp_w;
    array<u64, 5> ls1_rhs;
    array<vector<array<K0_36, 8>>, 5> ls1_q_slots;
    build_leaf_s1_libra_weights(r_s1_full, s1_max_deg, expected_lib_s1, tr, ls1_otp_w, ls1_rhs, ls1_q_slots);

    const int N_COEFF_R = PlanarLibraBankLayout::coeff_rings(int(r_s1_full.size()), s1_max_deg);
    constexpr int N_QUO_R = PlanarLibraBankLayout::R_S1_QUO;
    array<K0_36, 5> ls1_lift_full;
    for (int rep = 0; rep < 5; ++rep) {
        K0_36 acc = K0_36::zero();
        u64 p64[64];
        for (int r = 0; r < N_COEFF_R; ++r) {
            for (int j = 0; j < 64; ++j)
                p64[j] = q36_from_signed(ulibra_planar[size_t(r) * 64 + j]);
            auto sl = ring.poly_to_slots_k0(p64);
            for (int s = 0; s < 8; ++s)
                acc = acc + ls1_q_slots[rep][r][s] * sl[s];
        }
        for (int r = 0; r < N_QUO_R; ++r) {
            for (int j = 0; j < 64; ++j)
                p64[j] = q36_from_signed(ulibra_planar[size_t(spec.bank.committed() + r) * 64 + j]);
            auto sl = ring.poly_to_slots_k0(p64);
            for (int s = 0; s < 8; ++s)
                acc = acc + ls1_q_slots[rep][N_COEFF_R + r][s] * sl[s];
        }
        for (int di = 0; di < 7; ++di) {
            K0_36 otp_wt = K0_36::zero();
            otp_wt.c[di + 1] = ls1_otp_w[rep][di];
            for (int l = 0; l < 6; ++l) {
                int ur = spec.bank.otp_offset() + di * 6 + l;
                for (int j = 0; j < 64; ++j)
                    p64[j] = q36_from_signed(ulibra_planar[size_t(ur) * 64 + j]);
                auto sl_otp = ring.poly_to_slots_k0(p64);
                acc = acc + otp_wt.scale(p85_6[l]) * sl_otp[rep];
            }
        }
        SPLIFF_CHECK(acc.c[0] == ls1_rhs[rep]);
        ls1_lift_full[rep] = acc;
        for (int k = 1; k < 8; ++k)
            proof.leaf_s1_lifts[rep * 7 + (k - 1)] = acc.c[k];
    }
    tr.bytes(proof.leaf_s1_lifts.data(), sizeof(proof.leaf_s1_lifts));

    auto leaf_ch = StepTieChallenges::sample(tr, last_sp.kb);
    array<K0_36, 5> mu_ls1;
    for (int rep = 0; rep < 5; ++rep)
        mu_ls1[rep] = sample_k0_36(tr, "ls1_mu", u64(rep));

    vector<K0_36> q_leaf;
    K0_36 target_leaf = K0_36::zero();
    build_step_equations(int(spec.steps.size() - 1), last_sp.m_cols, last_sp.r_col, last_sp.kb,
                         last_sp.dz, ML, spec.r_leaf, dpc_leaf,
                         pk.hop_keys.back(),
                         pk.hop_roots_pre.back(), pk.hop_roots_post.back(),
                         pk.root_ulibra, proof.u_libra,
                         u_pre_prev, u_post_prev, c_prev, r_sc_prev, prev_final_claim,
                         q_prev_at_r, leaf_ch, &q_leaf, nullptr, nullptr, target_leaf, spec.bank);

    auto add_leaf_slot = [&](int fr, int s, const K0_36 &wt) {
        int col = fr / dpc_leaf, r_in = fr % dpc_leaf;
        size_t idx = (((size_t(col) << bits_rl) + size_t(r_in)) << 3) | size_t(s);
        q_leaf[idx] = q_leaf[idx] + wt;
    };
    for (int rep = 0; rep < 5; ++rep) {
        target_leaf = target_leaf + mu_ls1[rep] * ls1_lift_full[rep];
        for (int r = 0; r < N_COEFF_R; ++r)
            for (int s = 0; s < 8; ++s)
                add_leaf_slot(off_libra_bank_leaf + r, s, mu_ls1[rep] * ls1_q_slots[rep][r][s]);
        for (int r = 0; r < N_QUO_R; ++r)
            for (int s = 0; s < 8; ++s)
                add_leaf_slot(off_libra_bank_leaf + spec.bank.committed() + r, s,
                              mu_ls1[rep] * ls1_q_slots[rep][N_COEFF_R + r][s]);
        for (int di = 0; di < 7; ++di) {
            K0_36 otp_wt = K0_36::zero();
            otp_wt.c[di + 1] = ls1_otp_w[rep][di];
            for (int l = 0; l < 6; ++l)
                add_leaf_slot(off_libra_bank_leaf + spec.bank.otp_offset() + di * 6 + l,
                              rep, mu_ls1[rep] * otp_wt.scale(p85_6[l]));
        }
    }
    // Zero-sum diagonal cancellation in dedicated data rings `(cancel_fr0, cancel_fr1)` (36 blinding rings untouched):
    for (int i = 0; i < ML; ++i)
        for (int s = 0; s < 8; ++s) {
            size_t idx = (((size_t(i) << bits_rl) + size_t(dpc_leaf + i)) << 3) | size_t(s);
            q_leaf[idx] = q_leaf[idx] + K0_36::one();
        }
    for (int s = 0; s < 8; ++s) {
        add_leaf_slot(cancel_fr0, s, K0_36::one());
        add_leaf_slot(cancel_fr1, s, K0_36::from_i64(85));
    }

    vector<vector<array<K0_36, 8>>> w_leaf_slots(ML, vector<array<K0_36, 8>>(spec.r_leaf));
    for (int j = 0; j < ML; ++j)
        for (int r = 0; r < spec.r_leaf; ++r) {
            u64 p64[64];
            for (int c = 0; c < 64; ++c)
                p64[c] = q36_from_signed(w_cur[(size_t(j) * spec.r_leaf + r) * 64 + c]);
            w_leaf_slots[j][r] = ring.poly_to_slots_k0(p64);
        }

    vector<vector<array<K0_36, 8>>> U_data(ML, vector<array<K0_36, 8>>(ML));
    K0_36 diag_total_check = K0_36::zero();
    for (int i = 0; i < ML; ++i)
        for (int j = 0; j < ML; ++j) {
            U_data[i][j].fill(K0_36::zero());
            for (int r = 0; r < spec.r_leaf; ++r) {
                size_t q_idx0 = (((size_t(i) << bits_rl) + size_t(r)) << 3);
                for (int s = 0; s < 8; ++s)
                    U_data[i][j][s] = U_data[i][j][s] + q_leaf[q_idx0 + s] * w_leaf_slots[j][r][s];
            }
            if (i == j)
                for (int s = 0; s < 8; ++s)
                    diag_total_check = diag_total_check + U_data[i][j][s];
        }
    SPLIFF_CHECK(diag_total_check == target_leaf);

    // Pack the `ML * ML * 8 - 1` non-redundant `K0_36`s of `U_data` (`U[ML-1][ML-1][7]` is elided!):
    const int n_u_wire_k0 = ML * ML * 8 - 1;
    vector<u64> u_data_wire(size_t(n_u_wire_k0) * 8, 0ULL);
    {
        int out_k = 0;
        for (int i = 0; i < ML; ++i)
            for (int j = 0; j < ML; ++j)
                for (int s = 0; s < 8; ++s) {
                    if (i == ML - 1 && j == ML - 1 && s == 7) continue;
                    std::copy_n(U_data[i][j][s].c.data(), 8, &u_data_wire[size_t(out_k) * 8]);
                    ++out_k;
                }
        SPLIFF_CHECK(out_k == n_u_wire_k0);
    }
    tr.bytes(u_data_wire.data(), u_data_wire.size() * sizeof(u64));

    CdtGaussianSampler cdt(zk_seed);
    size_t n_term = size_t(spec.r_leaf) * 64;
    vector<i64> y_gauss(n_term), shift(n_term), z_cand(n_term);
    vector<u64> t_gauss;
    vector<u64> u_gauss_flat(size_t(ML) * 8 * 8, 0ULL); // U[0..ML-1][gauss][0..7]

    for (int attempt = 0;; ++attempt) {
        SPLIFF_CHECK(attempt < 256);
        cdt.fill_gaussian(y_gauss.data(), n_term, spec.cdt_level);

        pk.leaf_key.commit_cols_fast_slots(y_gauss.data(), y_gauss.size(), 1, spec.r_leaf,
                                           spec.kb_leaf, t_gauss);

        vector<array<K0_36, 8>> yg_slots(spec.r_leaf);
        u64 p64[64];
        for (int r = 0; r < spec.r_leaf; ++r) {
            for (int c = 0; c < 64; ++c)
                p64[c] = q36_from_signed(y_gauss[size_t(r) * 64 + c]);
            yg_slots[r] = ring.poly_to_slots_k0(p64);
        }
        for (int i = 0; i < ML; ++i) {
            array<K0_36, 8> acc;
            acc.fill(K0_36::zero());
            for (int r = 0; r < spec.r_leaf; ++r) {
                size_t q_idx0 = (((size_t(i) << bits_rl) + size_t(r)) << 3);
                for (int s = 0; s < 8; ++s)
                    acc[s] = acc[s] + q_leaf[q_idx0 + s] * yg_slots[r][s];
            }
            for (int s = 0; s < 8; ++s)
                std::copy_n(acc[s].c.data(), 8, &u_gauss_flat[(i * 8 + s) * 8]);
        }

        // Schnorr / FIPS-204 implicit challenge seed `h_c = H(tr || t_gauss || u_gauss)` (`32 B`!):
        Hash tr_try = tr;
        tr_try.bytes(t_gauss.data(), t_gauss.size() * sizeof(u64));
        tr_try.bytes(u_gauss_flat.data(), u_gauss_flat.size() * sizeof(u64));
        array<u8, 32> h_c = tr_try.digest();

        Hash h_c_xof(PC_WIRE_PREFIX "/schnorr_leaf_c/v4");
        h_c_xof.bytes(h_c.data(), 32);
        vector<array<i8, 64>> c_leaf(ML);
        for (int col = 0; col < ML; ++col)
            c_leaf[col] = sample_challenge_c64(h_c_xof, "leaf_c", col);

        std::fill(shift.begin(), shift.end(), 0LL);
        for (int r = 0; r < spec.r_leaf; ++r) {
            i64 acc[64] = {}, d64[64];
            for (int col = 0; col < ML; ++col) {
                const i8 *src = &w_cur[(size_t(col) * spec.r_leaf + r) * 64];
                for (int j = 0; j < 64; ++j)
                    d64[j] = src[j];
                negacyclic_mul64_i64(c_leaf[col].data(), d64, acc);
            }
            std::copy_n(acc, 64, &shift[size_t(r) * 64]);
        }

        u128 shift_l2_sq = 0;
        for (size_t i = 0; i < n_term; ++i) {
            u128 si = u128(std::abs(shift[i]));
            shift_l2_sq += si * si;
        }
        SPLIFF_CHECK(u128(spec.leaf_var) >= 144ULL * shift_l2_sq);

        u128 l2_sq = 0;
        i64 max_inf = 0;
        for (size_t i = 0; i < n_term; ++i) {
            z_cand[i] = y_gauss[i] + shift[i];
            i64 a = std::abs(z_cand[i]);
            max_inf = std::max(max_inf, a);
            l2_sq += u128(a) * u128(a);
        }
        if (max_inf > spec.leaf_linf_bound || l2_sq > spec.leaf_l2_sq_bound)
            continue;
        if (!cdt.accept_shifted(z_cand.data(), shift.data(), n_term, spec.leaf_var))
            continue;

        proof.leaf_t = std::move(t_leaf_data);
        proof.leaf_z_eval = std::move(u_data_wire);
        proof.leaf_chal_seed = h_c;
        proof.z_terminal = std::move(z_cand);
        pk.leaf_key.release_pages();
        pk.root_ulibra.release_pages();
        break;
    }
}

// ============================================================================
// Standalone Zero-GPU Sublinear Verifier (Causality-Sound v3!)
// ============================================================================
using VerifierRhsCallback = std::function<array<u64, 5>(const ScalarBridgeChallenges &)>;
using VerifierHop0BridgeFn = std::function<K0_36(
    const ScalarBridgeChallenges &, int /*s0_r_col*/,
    const vector<K0_36> & /*eq_c*/, const vector<K0_36> & /*eq_r*/,
    const array<array<K0_36, 64>, 5> & /*eq_c64*/)>;
using VerifierExtraSlotFn = std::function<K0_36(
    const ScalarBridgeChallenges &, int /*s0_r_col*/,
    const vector<K0_36> & /*eq_slot*/, const vector<K0_36> & /*eq_c*/,
    const vector<K0_36> & /*eq_r*/)>;

inline const char *verify_hop0_and_cascade_zk(
    const PlanarHop0Layout &h0, int b_blks_for_sb, int t_cols_for_sb, int k_for_sb,
    const OuterCascadeSpec &spec, const OuterPublicKeys &pk,
    const VerifierRhsCallback &compute_rhs_cb,
    const VerifierHop0BridgeFn &eval_bridge_at_r0,
    std::span<const Fp3> r_s1_full, int s1_max_deg, Fp3 expected_lib_s1,
    Hash &tr, const SuccinctProofWire &proof,
    const VerifierExtraSlotFn &eval_extra_slots = {}) {

    const auto &ring = ring36();
    const u64 p85_6[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};

    if (proof.z_terminal.size() != size_t(spec.r_leaf) * 64)
        return "z_terminal_length";
    {
        u128 l2_sq = 0;
        i64 max_inf = 0;
        for (i64 v : proof.z_terminal) {
            i64 a = (v == INT64_MIN) ? INT64_MAX : std::abs(v);
            max_inf = std::max(max_inf, a);
            l2_sq += u128(a) * u128(a);
        }
        if (max_inf > spec.leaf_linf_bound)
            return "z_terminal_linf_exceeded";
        if (l2_sq > spec.leaf_l2_sq_bound)
            return "z_terminal_l2_exceeded";
    }

    ScalarBridgeChallenges sb_chal;
    vector<array<K0_36, 8>> alpha_u1(6), alpha_u2(6), alpha_u3(6);
    vector<array<K0_36, 8>> alpha_u1b(PlanarHop0Layout::U_BLK_KB), alpha_u2b(PlanarHop0Layout::U_BLK_KB), alpha_u3b(PlanarHop0Layout::U_BLK_KB);
    K0_36 gamma_u1b, gamma_u2b, gamma_u3b;
    array<K0_36, 5> mu_rep;

    vector<K0_36> r_sc_prev;
    K0_36 prev_final_claim = K0_36::zero();
    K0_36 q_prev_at_r = K0_36::zero();
    vector<array<i8, 64>> c_prev;
    vector<u64> u_pre_prev, u_post_prev;

    for (size_t step = 0; step < spec.steps.size(); ++step) {
        const auto &sp = spec.steps[step];
        int bits_r = int(std::bit_width(unsigned(std::max(1, sp.r_col - 1))));
        int bits_c = int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));

        // [P0-1 FIX]: Absorb `hops[step].u_pre` BEFORE drawing challenges or replaying sumcheck!
        tr.bytes(proof.hops[step].u_pre.data(), proof.hops[step].u_pre.size() * sizeof(u64));

        K0_36 expected_target = K0_36::zero();
        StepTieChallenges step_ch;
        if (step == 0) {
            sb_chal = ScalarBridgeChallenges::sample(tr, b_blks_for_sb, t_cols_for_sb, k_for_sb);
            auto sc_rhs = compute_rhs_cb(sb_chal);
            array<K0_36, 5> lift_full;
            for (int rep = 0; rep < 5; ++rep) {
                lift_full[rep].c[0] = sc_rhs[rep];
                for (int k = 1; k < 8; ++k)
                    lift_full[rep].c[k] = proof.hop0_lifts[rep * 7 + (k - 1)];
                if (!lift_full[rep].valid())
                    return "hop0_lift_residue";
            }
            tr.bytes(proof.hop0_lifts.data(), sizeof(proof.hop0_lifts));

            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 8; ++s) {
                    alpha_u1[k][s] = sample_k0_36(tr, "h0_au1", u64(k * 8 + s));
                    alpha_u2[k][s] = sample_k0_36(tr, "h0_au2", u64(k * 8 + s));
                    alpha_u3[k][s] = sample_k0_36(tr, "h0_au3", u64(k * 8 + s));
                }
            gamma_u1b = sample_k0_36(tr, "h0_gu1b", 0);
            gamma_u2b = sample_k0_36(tr, "h0_gu2b", 0);
            gamma_u3b = sample_k0_36(tr, "h0_gu3b", 0);
            for (int k = 0; k < PlanarHop0Layout::U_BLK_KB; ++k)
                for (int s = 0; s < 8; ++s) {
                    alpha_u1b[k][s] = sample_k0_36(tr, "h0_au1b", u64(k * 8 + s));
                    alpha_u2b[k][s] = sample_k0_36(tr, "h0_au2b", u64(k * 8 + s));
                    alpha_u3b[k][s] = sample_k0_36(tr, "h0_au3b", u64(k * 8 + s));
                }
            for (int rep = 0; rep < 5; ++rep)
                mu_rep[rep] = sample_k0_36(tr, "h0_mu", u64(rep));

            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 8; ++s) {
                    K0_36 u1_ks, u2_ks, u3_ks;
                    std::copy_n(&proof.u1_pre_j[(k * 8 + s) * 8], 8, u1_ks.c.data());
                    std::copy_n(&proof.u2_post_j[(k * 8 + s) * 8], 8, u2_ks.c.data());
                    std::copy_n(&proof.u3_post_s1[(k * 8 + s) * 8], 8, u3_ks.c.data());
                    expected_target = expected_target + alpha_u1[k][s] * u1_ks +
                                      alpha_u2[k][s] * u2_ks + alpha_u3[k][s] * u3_ks;
                }
            for (int rep = 0; rep < 5; ++rep)
                expected_target = expected_target + mu_rep[rep] * lift_full[rep];
        } else {
            const auto &prev_sp = spec.steps[step - 1];
            step_ch = StepTieChallenges::sample(tr, prev_sp.kb);
            K0_36 rhs = K0_36::zero();
            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 8; ++s) {
                    K0_36 upre_ks, upst_ks;
                    std::copy_n(&u_pre_prev[(k * 8 + s) * 8], 8, upre_ks.c.data());
                    std::copy_n(&u_post_prev[(k * 8 + s) * 8], 8, upst_ks.c.data());
                    rhs = rhs + step_ch.alpha_u_pre[k][s] * upre_ks +
                          step_ch.alpha_u_post[k][s] * upst_ks;
                }
            for (int k = 0; k < 10; ++k)
                for (int s = 0; s < 8; ++s) {
                    K0_36 ul_ks;
                    std::copy_n(&proof.u_libra[(k * 8 + s) * 8], 8, ul_ks.c.data());
                    rhs = rhs + step_ch.alpha_ulibra[k][s] * ul_ks;
                }
            expected_target = rhs + step_ch.rho_sc_bridge * prev_final_claim;
        }

        vector<K0_36> r_sc_cur;
        K0_36 running_end;
        if (!replay_k0_slot_sumcheck(expected_target, proof.hops[step].rounds, tr, r_sc_cur,
                                     running_end))
            return "outer_hop_sumcheck";

        K0_36 q_cur_at_r = K0_36::zero();
        if (step == 0) {
            auto eq_slot = build_eq_k0_36(std::span<const K0_36>(r_sc_cur.data(), 3));
            auto eq_r = build_eq_k0_36(std::span<const K0_36>(r_sc_cur.data() + 3, bits_r));
            auto eq_c = build_eq_k0_36(std::span<const K0_36>(r_sc_cur.data() + 3 + bits_r, bits_c));
            auto ring_wt = [&](int fr) -> K0_36 {
                auto [col, r_in] = map_active_ring(fr, sp.r_col);
                return eq_c[col] * eq_r[r_in];
            };

            // 1. `u_1` + `u_2` + `u_3` top keys:
            int u2_mid0 = h0.r_u2_start + h0.r_u2_raw;
            int u3_mid0 = h0.r_u3_start + h0.r_u3_raw;
            vector<K0_36> eq_u1_top(h0.r_u1_top_tot), eq_u2(h0.u2_top_rings()), eq_u3_top(h0.r_u3_top_tot);
            for (int r = 0; r < h0.r_u1_top_tot; ++r) eq_u1_top[r] = ring_wt(h0.r_u1_raw + r);
            for (int r = 0; r < h0.u2_top_rings(); ++r) eq_u2[r] = ring_wt(u2_mid0 + r);
            for (int r = 0; r < h0.r_u3_top_tot; ++r) eq_u3_top[r] = ring_wt(u3_mid0 + r);

            q_cur_at_r = pk.root_u1.contract_verifier_fast_slots(h0.r_u1_top_tot, 6, eq_u1_top.data(),
                                                                 eq_slot.data(), alpha_u1) +
                         pk.root_u2.contract_verifier_fast_slots(h0.u2_top_rings(), 6, eq_u2.data(),
                                                                 eq_slot.data(), alpha_u2) +
                         pk.root_u3.contract_verifier_fast_slots(h0.r_u3_top_tot, 6, eq_u3_top.data(),
                                                                 eq_slot.data(), alpha_u3);

            // 2. Tie the distinct images of each root to its raw blocks.
            auto contract_2tier_blk = [&](const StreamMatrix36 &blk_key, int r_start_w0, int r_raw_len,
                                          int n_blks, int mid_r_start, K0_36 g_step,
                                          const vector<array<K0_36, 8>> &a_ub) -> K0_36 {
                if (!n_blks) return K0_36::zero();
                int block_len = std::min(PlanarHop0Layout::U_BLK_RINGS, r_raw_len);
                vector<K0_36> eq_folded(block_len), powers(n_blks);
                const bool factor = sp.r_col - 3 >= 2 * PlanarHop0Layout::U_BLK_RINGS;
                array<K0_36, PlanarHop0Layout::U_BLK_KB> s_aub;
                for (int k = 0; k < PlanarHop0Layout::U_BLK_KB; ++k) {
                    K0_36 s_sum = K0_36::zero();
                    for (int s = 0; s < 8; ++s)
                        s_sum = s_sum + eq_slot[s] * a_ub[k][s];
                    s_aub[k] = s_sum;
                }
                K0_36 gp = K0_36::one(), mid_sub = K0_36::zero();
                for (int b_idx = 0; b_idx < n_blks; ++b_idx) {
                    int r_off = b_idx * PlanarHop0Layout::U_BLK_RINGS;
                    int len_s = std::min(PlanarHop0Layout::U_BLK_RINGS, r_raw_len - r_off);
                    powers[b_idx] = gp;
                    if (!factor)
                        for (int r_lo = 0; r_lo < len_s; ++r_lo)
                            eq_folded[r_lo] = eq_folded[r_lo] + gp * ring_wt(r_start_w0 + r_off + r_lo);
                    for (int k = 0; k < PlanarHop0Layout::U_BLK_KB; ++k) {
                        int mr0 = mid_r_start + (b_idx * PlanarHop0Layout::U_BLK_KB + k) * 6;
                        K0_36 rg = K0_36::zero();
                        for (int l = 0; l < 6; ++l)
                            rg = rg + ring_wt(mr0 + l).scale(p85_6[l]);
                        mid_sub = mid_sub + gp * rg * s_aub[k];
                    }
                    gp = gp * g_step;
                }
                if (factor) {
                    RepeatedRingWeights blocks(r_start_w0, r_raw_len, PlanarHop0Layout::U_BLK_RINGS,
                                                sp.r_col, eq_c, eq_r);
                    eq_folded = blocks.fold([&](int b) { return powers[b]; });
                }
                return blk_key.contract_verifier_fast_slots(block_len,
                                                            PlanarHop0Layout::U_BLK_KB,
                                                            eq_folded.data(), eq_slot.data(), a_ub) -
                       mid_sub;
            };
            q_cur_at_r = q_cur_at_r +
                         contract_2tier_blk(pk.root_u1_blk, 0, h0.r_u1_raw, h0.n_u1_blks,
                                            h0.r_u1_raw, gamma_u1b, alpha_u1b) +
                         contract_2tier_blk(pk.root_u2_blk, h0.r_u2_start, h0.r_u2_raw, h0.n_u2_blks,
                                            u2_mid0, gamma_u2b, alpha_u2b) +
                         contract_2tier_blk(pk.root_u3_blk, h0.r_u3_start, h0.r_u3_raw, h0.n_u3_blks,
                                            u3_mid0, gamma_u3b, alpha_u3b);

            // 3. Scalar bridge + OTP contraction:
            array<array<K0_36, 64>, 5> eq_c64;
            int r_otp_base = h0.r_u2_start + h0.r_u2_tot - PlanarHop0Layout::R_OTP_RINGS;
            for (int rep = 0; rep < 5; ++rep) {
                K0_36 mr_slot[8];
                for (int s = 0; s < 8; ++s)
                    mr_slot[s] = mu_rep[rep] * eq_slot[s];
                eq_c64[rep] = ring.slot_weights_to_coeff64(mr_slot);
                for (int di = 0; di < 7; ++di) {
                    K0_36 otp_wt = K0_36::zero();
                    otp_wt.c[di + 1] = sb_chal.otp_w[rep][di];
                    K0_36 rg = K0_36::zero();
                    for (int l = 0; l < 6; ++l)
                        rg = rg + ring_wt(r_otp_base + di * 6 + l).scale(p85_6[l]);
                    q_cur_at_r = q_cur_at_r + rg * mr_slot[rep] * otp_wt;
                }
            }
            q_cur_at_r = q_cur_at_r + eval_bridge_at_r0(sb_chal, sp.r_col, eq_c, eq_r, eq_c64);
            if (eval_extra_slots)
                q_cur_at_r = q_cur_at_r + eval_extra_slots(sb_chal, sp.r_col, eq_slot, eq_c, eq_r);
        } else {
            const auto &prev_sp = spec.steps[step - 1];
            K0_36 dummy_t;
            build_step_equations(int(step - 1), prev_sp.m_cols, prev_sp.r_col, prev_sp.kb, prev_sp.dz,
                                 sp.m_cols, sp.r_col, sp.r_col - 3,
                                 pk.hop_keys[step - 1],
                                 pk.hop_roots_pre[step - 1], pk.hop_roots_post[step - 1],
                                 pk.root_ulibra, proof.u_libra,
                                 u_pre_prev, u_post_prev, c_prev, r_sc_prev, prev_final_claim,
                                 q_prev_at_r, step_ch, nullptr, &r_sc_cur, &q_cur_at_r, dummy_t, spec.bank);
        }

        // [P0-1 FIX]: Absorb `hops[step].u_post` AFTER sumcheck and BEFORE `c_prev`!
        tr.bytes(proof.hops[step].u_post.data(), proof.hops[step].u_post.size() * sizeof(u64));
        c_prev.resize(sp.m_cols);
        for (int col = 0; col < sp.m_cols; ++col)
            c_prev[col] = sample_challenge_c64(tr, "hop_c", int(step * 1024 + col));

        u_pre_prev = proof.hops[step].u_pre;
        u_post_prev = proof.hops[step].u_post;
        r_sc_prev = std::move(r_sc_cur);
        prev_final_claim = running_end;
        q_prev_at_r = q_cur_at_r;
    }

    // 4. Verify Compact `ML`-Column Schnorr / FIPS-204 Terminal Leaf:
    const int ML = spec.m_leaf;
    if (ML < 2 || ML > 16)
        return "leaf_m_cols_unsupported";
    if (proof.leaf_z_eval.size() != size_t(ML * ML * 8 - 1) * 8)
        return "leaf_u_data_size";
    if (proof.leaf_t.size() != size_t(ML) * spec.kb_leaf * 64)
        return "leaf_t_size";
    for (u64 v : proof.leaf_t)
        if (v >= Q36)
            return "leaf_t_data_residue";
    for (u64 v : proof.leaf_z_eval)
        if (v >= Q36)
            return "leaf_u_data_residue";

    // [P0-1 FIX at Leaf]: Absorb `proof.leaf_t` (`T_leaf[0..1]`) BEFORE `ls1` & `leaf_ch`!
    tr.bytes(proof.leaf_t.data(), proof.leaf_t.size() * sizeof(u64));

    const auto &last_sp = spec.steps.back();
    int bits_rl = int(std::bit_width(unsigned(std::max(1, spec.r_leaf - 1))));
    int dpc_leaf = spec.r_leaf - 36;
    PlanarStepInputLayout last_lay(last_sp.m_cols, last_sp.r_col, last_sp.kb, last_sp.dz);
    int off_libra_bank_leaf = last_lay.total_active_rings;
    int cancel_fr0 = off_libra_bank_leaf + spec.bank.total();
    int cancel_fr1 = cancel_fr0 + 1;

    array<array<u64, 7>, 5> ls1_otp_w;
    array<u64, 5> ls1_rhs;
    array<vector<array<K0_36, 8>>, 5> ls1_q_slots;
    build_leaf_s1_libra_weights(r_s1_full, s1_max_deg, expected_lib_s1, tr, ls1_otp_w, ls1_rhs, ls1_q_slots);

    array<K0_36, 5> ls1_lift_full;
    for (int rep = 0; rep < 5; ++rep) {
        ls1_lift_full[rep].c[0] = ls1_rhs[rep];
        for (int k = 1; k < 8; ++k)
            ls1_lift_full[rep].c[k] = proof.leaf_s1_lifts[rep * 7 + (k - 1)];
        if (!ls1_lift_full[rep].valid())
            return "leaf_s1_lift_residue";
    }
    tr.bytes(proof.leaf_s1_lifts.data(), sizeof(proof.leaf_s1_lifts));

    auto leaf_ch = StepTieChallenges::sample(tr, last_sp.kb);
    array<K0_36, 5> mu_ls1;
    for (int rep = 0; rep < 5; ++rep)
        mu_ls1[rep] = sample_k0_36(tr, "ls1_mu", u64(rep));

    vector<K0_36> q_leaf;
    K0_36 target_leaf = K0_36::zero();
    build_step_equations(int(spec.steps.size() - 1), last_sp.m_cols, last_sp.r_col, last_sp.kb,
                         last_sp.dz, ML, spec.r_leaf, dpc_leaf,
                         pk.hop_keys.back(),
                         pk.hop_roots_pre.back(), pk.hop_roots_post.back(),
                         pk.root_ulibra, proof.u_libra,
                         u_pre_prev, u_post_prev, c_prev, r_sc_prev, prev_final_claim,
                         q_prev_at_r, leaf_ch, &q_leaf, nullptr, nullptr, target_leaf, spec.bank);

    auto add_leaf_slot = [&](int fr, int s, const K0_36 &wt) {
        int col = fr / dpc_leaf, r_in = fr % dpc_leaf;
        size_t idx = (((size_t(col) << bits_rl) + size_t(r_in)) << 3) | size_t(s);
        q_leaf[idx] = q_leaf[idx] + wt;
    };
    const int N_COEFF_R = PlanarLibraBankLayout::coeff_rings(int(r_s1_full.size()), s1_max_deg);
    constexpr int N_QUO_R = PlanarLibraBankLayout::R_S1_QUO;
    for (int rep = 0; rep < 5; ++rep) {
        target_leaf = target_leaf + mu_ls1[rep] * ls1_lift_full[rep];
        for (int r = 0; r < N_COEFF_R; ++r)
            for (int s = 0; s < 8; ++s)
                add_leaf_slot(off_libra_bank_leaf + r, s, mu_ls1[rep] * ls1_q_slots[rep][r][s]);
        for (int r = 0; r < N_QUO_R; ++r)
            for (int s = 0; s < 8; ++s)
                add_leaf_slot(off_libra_bank_leaf + spec.bank.committed() + r, s,
                              mu_ls1[rep] * ls1_q_slots[rep][N_COEFF_R + r][s]);
        for (int di = 0; di < 7; ++di) {
            K0_36 otp_wt = K0_36::zero();
            otp_wt.c[di + 1] = ls1_otp_w[rep][di];
            for (int l = 0; l < 6; ++l)
                add_leaf_slot(off_libra_bank_leaf + spec.bank.otp_offset() + di * 6 + l,
                              rep, mu_ls1[rep] * otp_wt.scale(p85_6[l]));
        }
    }
    for (int i = 0; i < ML; ++i)
        for (int s = 0; s < 8; ++s) {
            size_t idx = (((size_t(i) << bits_rl) + size_t(dpc_leaf + i)) << 3) | size_t(s);
            q_leaf[idx] = q_leaf[idx] + K0_36::one();
        }
    for (int s = 0; s < 8; ++s) {
        add_leaf_slot(cancel_fr0, s, K0_36::one());
        add_leaf_slot(cancel_fr1, s, K0_36::from_i64(85));
    }

    // Reconstruct `U_data[ML][ML][8]` (`U[ML-1][ML-1][7]` elided via `target_leaf - ...`!):
    vector<vector<array<K0_36, 8>>> U_data(ML, vector<array<K0_36, 8>>(ML));
    {
        int in_k = 0;
        K0_36 partial_diag = K0_36::zero();
        for (int i = 0; i < ML; ++i)
            for (int j = 0; j < ML; ++j)
                for (int s = 0; s < 8; ++s) {
                    if (i == ML - 1 && j == ML - 1 && s == 7) {
                        U_data[ML - 1][ML - 1][7] = target_leaf - partial_diag;
                    } else {
                        std::copy_n(&proof.leaf_z_eval[size_t(in_k) * 8], 8, U_data[i][j][s].c.data());
                        ++in_k;
                        if (i == j)
                            partial_diag = partial_diag + U_data[i][j][s];
                    }
                }
    }
    tr.bytes(proof.leaf_z_eval.data(), proof.leaf_z_eval.size() * sizeof(u64));

    // Expand `c_leaf[0..ML-1]` from `proof.leaf_chal_seed`:
    Hash h_c_xof(PC_WIRE_PREFIX "/schnorr_leaf_c/v4");
    h_c_xof.bytes(proof.leaf_chal_seed.data(), 32);
    vector<array<K0_36, 8>> c_leaf_slots(ML);
    for (int col = 0; col < ML; ++col) {
        auto c64 = sample_challenge_c64(h_c_xof, "leaf_c", col);
        u64 p64[64];
        for (int k = 0; k < 64; ++k)
            p64[k] = q36_from_signed(c64[k]);
        c_leaf_slots[col] = ring.poly_to_slots_k0(p64);
    }

    // Recompute implicit `t_gauss' = A_leaf * z_terminal - sum_{j=0}^{ML-1} c_leaf[j] * T_leaf[j]`
    // AND implicit `u_gauss'[i, s] = L_i(z_terminal)[s] - sum_{j=0}^{ML-1} c_leaf[j][s] * U_data[i][j][s]`:
    vector<array<K0_36, 8>> z_term_slots(spec.r_leaf);
    for (int r = 0; r < spec.r_leaf; ++r) {
        u64 p64[64];
        for (int k = 0; k < 64; ++k)
            p64[k] = q36_from_signed(proof.z_terminal[size_t(r) * 64 + k]);
        z_term_slots[r] = ring.poly_to_slots_k0(p64);
    }

    vector<u64> u_gauss_rec(size_t(ML) * 8 * 8, 0ULL);
    for (int i = 0; i < ML; ++i) {
        array<K0_36, 8> lhs;
        lhs.fill(K0_36::zero());
        for (int r = 0; r < spec.r_leaf; ++r) {
            size_t q_idx0 = (((size_t(i) << bits_rl) + size_t(r)) << 3);
            for (int s = 0; s < 8; ++s)
                lhs[s] = lhs[s] + q_leaf[q_idx0 + s] * z_term_slots[r][s];
        }
        for (int s = 0; s < 8; ++s) {
            K0_36 ug = lhs[s];
            for (int j = 0; j < ML; ++j)
                ug = ug - c_leaf_slots[j][s] * U_data[i][j][s];
            std::copy_n(ug.c.data(), 8, &u_gauss_rec[(i * 8 + s) * 8]);
        }
    }

    vector<u64> t_z_term;
    pk.leaf_key.commit_precomputed_slots_serial(z_term_slots, spec.r_leaf, spec.kb_leaf, t_z_term);
    vector<u64> t_gauss_rec(size_t(spec.kb_leaf) * 64, 0ULL);
    for (int k = 0; k < spec.kb_leaf; ++k)
        for (int s = 0; s < 8; ++s) {
            K0_36 tg;
            std::copy_n(&t_z_term[(k * 8 + s) * 8], 8, tg.c.data());
            for (int j = 0; j < ML; ++j) {
                K0_36 tj;
                std::copy_n(&proof.leaf_t[((j * spec.kb_leaf + k) * 8 + s) * 8], 8, tj.c.data());
                tg = tg - c_leaf_slots[j][s] * tj;
            }
            std::copy_n(tg.c.data(), 8, &t_gauss_rec[(k * 8 + s) * 8]);
        }

    // Check Schnorr / FIPS-204 implicit challenge equality `H(tr || t_gauss' || u_gauss') == proof.leaf_chal_seed`!
    tr.bytes(t_gauss_rec.data(), t_gauss_rec.size() * sizeof(u64));
    tr.bytes(u_gauss_rec.data(), u_gauss_rec.size() * sizeof(u64));
    if (!(tr.digest() == proof.leaf_chal_seed))
        return "leaf_schnorr_challenge_mismatch";

    return nullptr;
}

} // namespace spliff
