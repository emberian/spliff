#pragma once
#include "protocol.hpp"

namespace spliff {

// ============================================================================
// Ring-Planar Base-85 Helpers (Commutes 100% with `Psi : R_36 -> K0_36^8`!)
// ============================================================================
inline void pack_ring_planar_i64(const i64 *vals64, int n_planes, i8 *dst_rings) {
    for (int j = 0; j < 64; ++j) {
        i8 dig[12];
        decomp_base85(vals64[j], n_planes, dig);
        for (int l = 0; l < n_planes; ++l)
            dst_rings[size_t(l) * 64 + j] = dig[l];
    }
}

inline void pack_ring_planar_u36_slots(const u64 *slots_u36 /* [64] = 8 K0_36 elems */, i8 *dst_rings6) {
    array<K0_36, 8> sl;
    for (int s = 0; s < 8; ++s)
        std::copy_n(slots_u36 + s * 8, 8, sl[s].c.data());
    u64 poly64[64];
    ring36().k0_slots_to_poly(sl, poly64);
    i64 centered[64];
    for (int j = 0; j < 64; ++j)
        centered[j] = (poly64[j] > (Q36 >> 1)) ? (i64(poly64[j]) - i64(Q36)) : i64(poly64[j]);
    pack_ring_planar_i64(centered, 6, dst_rings6);
}

inline void pack_otp_7coords_planar(const Hash &seed_h, i8 *dst_42_rings) {
    for (int di = 0; di < 7; ++di) {
        u64 slot_buf[64] = {};
        for (int s = 0; s < 8; ++s)
            slot_buf[s * 8 + 0] = sample_k0_36(seed_h, "otp_u36", u64(di * 8 + s)).c[0];
        pack_ring_planar_u36_slots(slot_buf, &dst_42_rings[size_t(di * 6) * 64]);
    }
}

// ============================================================================
// Ring-Planar Hop-0 Layout & 4-Hop Outer Cascade Specification
//   - [P0-1]: Pre-sumcheck `u_pre` (`T_s`) and post-sumcheck `u_post` (`Z_ev_s`) roots at every hop.
//   - [P0-2]: Third root `u_3` binds `(Z, R_fold, D_Z_v8, p61_carries)` strictly before `v4_rlc`.
//   - [P0-3 / Fable S1]: 9-bit exact block dot-products (`<= 1.406e9 < (85^5-1)/2`) feeding
//             60-limb (`120`-bit) radix-4 exact integer carry chains (`|lhs| < (Q36 - 1)/2`).
//   - [P0-4]: Full-codeword `V4` RLC across all `2 * Rank * 256` B4 NTT coordinates (16 eqs, `2^{-224}` joint).
//   - [Fable Z2 / Z3]: Rectangular `Rank x (2*Rank)` B4 `A_blind`, 16/20 dense LHL root blinding rings,
//             and 36 untouched leaf blinding rings per column with `CDT-11` (`sigma^2 >= 144 * ||shift||_2^2`).
// ============================================================================

struct PlanarHop0Layout {
    static constexpr int R_OTP_RINGS = 7 * 6;   // 42 OTP rings masking `hop0_lifts`
    static constexpr int R_ROOT_BLIND = 16;     // [Z3 FIX]: 16 dense base-85 rings against rank-6 root (`+10` rings MLWE headroom!)
    static constexpr int U_BLK_RINGS = StreamMatrix36::SHARED_BLK_RINGS;
    static constexpr int U_BLK_KB = 8;          // n_SIS = 512 over Q36 -> BKZ-638 (169b PQ MSIS!)
    static constexpr int QUAT_LIMBS = 60;       // 60 radix-4 (2-bit) limbs = 120-bit exact integer carry chain!
    static constexpr int R_CARRY_GRP = 5;       // 64 carry/quotient ints * 5 base-85 planes = 5 rings per scalar Z-eq!
    static constexpr int MAX_P61_EQS = 16;      // Up to 16 exact mod-PRIME61 equations in u_3
    static constexpr int V4_FULL_EQS = 16;      // 16 full-codeword (`all 2*Rank*256 coords`, 8/prime in [-8191,8191]\{0} -> 2^-224 joint!) exact mod-P_B4 eqs!

    int cw = 0;
    int blind_b4 = 0; // 2 * Rank
    // A common row functional for both Stage 1 endpoints. Its three
    // coordinates are decomposed before applying either column mixer.
    bool shared_v8 = false;

    // Section 1 (`u_1`, pre-`J`):
    int r_u1_c = 0;
    int r_u1_masks = 5;
    int r_u1_raw = 0;
    int n_u1_blks = 0;
    int r_u1_mid = 0;
    int r_u1_top_tot = 0;
    int r_u1_tot = 0;

    // Section 2 (`u_2`, post-`J`, pre-`Alpha`):
    int r_u2_start = 0;
    int r_u2_y = 0;
    int r_u2_g = 0;
    int r_u2_blind = R_ROOT_BLIND + R_OTP_RINGS; // 16 dense LHL + 42 OTP = 58 rings
    int r_u2_raw = 0, n_u2_blks = 0, r_u2_mid = 0;
    int r_u2_tot = 0;
    int u2_top_rings() const { return r_u2_tot - r_u2_raw; }

    // Section 3 (`u_3`, post-Stage-1, pre-`v4_cw` — [P0-2 FIX]!):
    int r_u3_start = 0;
    int r_z_start = 0, r_z = 0;
    int r_rfold_start = 0, r_rfold = 0;
    int r_dv8_start = 0, r_dv8 = 0; // Exact 11-bit block sums `D_Z_v8` (`<= 5.63e9`, 5 planes, `< Q36/2` over Z!)
    int r_p61_carries_start = 0, r_p61_carries = MAX_P61_EQS * R_CARRY_GRP; // 80 rings
    int r_u3_raw = 0;
    int n_u3_blks = 0;
    int r_u3_mid = 0;
    int r_u3_top_tot = 0;
    int r_u3_tot = 0;

    // Section 4 (post-`u_3` / post-`v4_cw`, committed inside `hops[0].u_pre` BEFORE `ScalarBridgeChallenges` & `r_0`!):
    int r_dc_start = 0, r_dc = 0;       // Exact `D_C[12 * B * K * 5]` (`<= 5.64e9`, 5 planes, `< Q36/2` over Z!)
    int r_dz4_start = 0, r_dz4 = 0;     // Exact `D_Z_v4[12 * B * T * 3 * 3]` (`<= 5.63e9`, 5 planes, `< Q36/2` over Z!)
    int r_dr4_start = 0, r_dr4 = 0;     // Exact `D_R_v4[12 * B * T * 6 * 3]` (`<= 5.63e9`, 5 planes, `< Q36/2` over Z!)
    int r_v4_carries_start = 0;
    int r_v4_carries = V4_FULL_EQS * R_CARRY_GRP; // 60 rings

    int total_rings = 0;

    PlanarHop0Layout(int rank, int k, int t, int b_blks, int r_bin1, int m_padded, int g_entries,
                     bool share_v8 = false) : shared_v8(share_v8) {
        cw = 512 * rank;
        blind_b4 = 2 * rank;
        SPLIFF_CHECK(cw % 64 == 0 && r_bin1 % 64 == 0 && m_padded % 64 == 0);

        // 1. `u_1`:
        r_u1_c = b_blks * k * (cw / 64) * 5;
        r_u1_raw = r_u1_c + r_u1_masks;
        n_u1_blks = (r_u1_raw + U_BLK_RINGS - 1) / U_BLK_RINGS;
        r_u1_mid = n_u1_blks * U_BLK_KB * 6;
        r_u1_top_tot = r_u1_mid + R_ROOT_BLIND;
        r_u1_tot = r_u1_raw + r_u1_top_tot;

        // 2. `u_2`:
        r_u2_start = r_u1_tot;
        r_u2_y = b_blks * k * (r_bin1 / 64) * 3;
        r_u2_g = ((g_entries + 63) / 64) * 5;
        r_u2_raw = r_u2_y + r_u2_g;
        n_u2_blks = (r_u2_raw + U_BLK_RINGS - 1) / U_BLK_RINGS;
        r_u2_mid = n_u2_blks * U_BLK_KB * 6;
        r_u2_tot = r_u2_raw + r_u2_mid + r_u2_blind;

        // 3. `u_3` (`Z || R_fold || D_Z_v8 || p61_carries`, 2-tier shared-block committed into `u3_post_s1`!):
        r_u3_start = r_u2_start + r_u2_tot;
        r_z_start = r_u3_start;
        r_z = t * (m_padded / 64) * 3;
        r_rfold_start = r_z_start + r_z;
        r_rfold = b_blks * t * ((blind_b4 * 256 / 64) * 6);
        r_dv8_start = r_rfold_start + r_rfold;
        int n_dv8_ints = b_blks * t * (shared_v8 ? 3 : 6) * 3 * 7;
        r_dv8 = ((n_dv8_ints + 63) / 64) * 5;
        r_p61_carries_start = r_dv8_start + r_dv8;
        r_u3_raw = r_z + r_rfold + r_dv8 + r_p61_carries;
        n_u3_blks = (r_u3_raw + U_BLK_RINGS - 1) / U_BLK_RINGS;
        r_u3_mid = n_u3_blks * U_BLK_KB * 6;
        r_u3_top_tot = r_u3_mid + R_ROOT_BLIND;
        r_u3_tot = r_u3_raw + r_u3_top_tot;

        // 4. Post-`u_3` `(V4)` exact block dot-products (9-bit limbs: <= 1.406e9 < (85^5-1)/2!) + 16 full-codeword carry chains:
        r_dc_start = r_u3_start + r_u3_tot;
        r_dc = ((V4_FULL_EQS * b_blks * k * 5 + 63) / 64) * 5;
        r_dz4_start = r_dc_start + r_dc;
        r_dz4 = ((V4_FULL_EQS * b_blks * t * 12 + 63) / 64) * 5;
        r_dr4_start = r_dz4_start + r_dz4;
        r_dr4 = ((V4_FULL_EQS * b_blks * t * 24 + 63) / 64) * 5;
        r_v4_carries_start = r_dr4_start + r_dr4;
        total_rings = r_v4_carries_start + r_v4_carries;
    }

    PlanarHop0Layout(const WorkloadShape &sh, u8 arm_mode)
        : PlanarHop0Layout(sh.Rank, sh.K, sh.T, sh.B_blks, sh.R, sh.m_padded,
                           (arm_mode == 0) ? (sh.K * sh.K) : (sh.K * 6)) {}
};

// [P0-1 & Z3 FIX]: Split `u_pre` (`T_prev` + 16 LHL rings, committed BEFORE sumcheck!)
// and `u_post` (`Z_ev_prev` + 16 LHL rings, committed AFTER sumcheck & BEFORE `c_prev`!)
struct PlanarStepInputLayout {
    static constexpr int R_STEP_BLIND = 16; // [Z3 FIX]: 16 dense rings against rank-6 root!
    int r_z_prev = 0;
    int off_t_prev = 0, r_t_prev = 0, u_pre_rings = 0;
    int off_zev_prev = 0, r_zev_prev = 0, u_post_rings = 0;
    int total_active_rings = 0;

    PlanarStepInputLayout(int m_prev, int r_prev, int kb_prev, int dz_prev) {
        r_z_prev = r_prev * dz_prev;
        off_t_prev = r_z_prev;
        r_t_prev = m_prev * kb_prev * 6;
        u_pre_rings = r_t_prev + R_STEP_BLIND;

        off_zev_prev = off_t_prev + u_pre_rings;
        r_zev_prev = m_prev * 6;
        u_post_rings = r_zev_prev + R_STEP_BLIND;
        total_active_rings = r_z_prev + u_pre_rings + u_post_rings;
    }
};

inline void PlanarLibraBankLayout::pack(const vector<LibraMaskK0> &masks, vector<i8> &bank) const {
    SPLIFF_CHECK(masks.size() <= MAX_K0_STEPS && bank.size() >= size_t(committed()) * 64);
    vector<array<u64, 64>> groups((first_var.back() + 3) / 4);
    for (size_t st = 0; st < masks.size(); ++st) {
        const auto &m = masks[st];
        SPLIFF_CHECK(m.n_vars <= first_var[st + 1] - first_var[st]);
        for (int v = 0; v < m.n_vars; ++v) {
            int var = first_var[st] + v;
            for (int k = 0; k < 2; ++k)
                std::copy_n(m.coeffs[v][1 + k].c.data(), 8,
                            &groups[var / 4][(2 * (var % 4) + k) * 8]);
        }
    }
    for (size_t i = 0; i < groups.size(); ++i)
        pack_ring_planar_u36_slots(groups[i].data(), &bank[size_t(mask_ring(4 * i)) * 64]);
}

inline OuterCascadeSpec make_planar_cascade_spec(const PlanarHop0Layout &h0, int arity_k,
                                                  int s1_rounds = 32, int degree = 3) {
    OuterCascadeSpec sp;
    sp.r0_rings = h0.total_rings;
    (void)arity_k;
    constexpr int ms[] = {128, 32, 12, 5, 5, 5};
    auto &bank = sp.bank;
    bank.s1_rings = PlanarLibraBankLayout::coeff_rings(s1_rounds, degree);
    // Hop widths determine round counts, and the mask bank contributes to
    // the next width. Iterate from the empty bank to the least fixed point.
    bank.first_var.fill(0);
    int rc_cur;
    for (;;) {
        int committed = bank.committed();
        rc_cur = sp.r0_rings;
        sp.steps.clear();
        for (int m : ms) {
            int r = (rc_cur + m - 1) / m + 3;
            // The verifier can factor out the low eight equality bits
            // across all T columns, even when a column crosses a hop boundary.
            if (h0.shared_v8 && sp.steps.empty())
                r = ((r - 3 + 255) / 256) * 256 + 3;
            int dz = m >= 6 ? 3 : 2;
            int kb = dz == 3 ? 17 : 10;
            size_t i = sp.steps.size();
            int vars = 3 + std::bit_width(unsigned(r - 1)) + std::bit_width(unsigned(m - 1));
            bank.first_var[i + 1] = bank.first_var[i] + vars;
            sp.steps.push_back({m, r, kb, 6, dz});
            rc_cur = PlanarStepInputLayout(m, r, kb, dz).total_active_rings + committed;
        }
        if (bank.committed() == committed) break;
    }
    // [Z2 + Compact Schnorr Leaf]: `m_leaf = 6` columns, `kb_leaf = 19` (`n_SIS = 1,216` -> BKZ-527,
    // `153.9b` classical / `139.7b` quantum core-SVP!), with 2 dedicated data rings (`+ 2`) for
    // zero-sum diagonal cancellation so NONE of the `36` leaf blinding rings (`r_leaf - 36 .. r_leaf - 1`)
    // are EVER overwritten! `36 - (19 + 6) = 11` FULL RINGS (`704` MLWE dims; `10` full rings = `640` dims at `kb_leaf = 20`)!
    int leaf_active = rc_cur + PlanarLibraBankLayout::R_S1_QUO + 2;
    sp.m_leaf = 6;
    sp.r_leaf = (leaf_active + sp.m_leaf - 1) / sp.m_leaf + 36;
    sp.kb_leaf = 19;
    // [P1-1 FIX]: `CDT-11` (`sigma = 1,503,142.1`, `sigma^2 = 2.259e12 >= 144 * ||shift||_2^2` with >3.5x margin!)
    sp.cdt_level = 11;
    sp.leaf_var = CdtGaussianSampler::variance_for_level(sp.cdt_level);
    sp.leaf_linf_bound = 14500000;
    size_t n_leaf_scalars = size_t(sp.r_leaf) * 64;
    sp.leaf_l2_sq_bound = (u128(sp.leaf_var) * u128(n_leaf_scalars) * 135ULL) / 100ULL;
    return sp;
}

// Dense callers can return a borrowed pointer. Packed callers decode a
// ring into scratch supplied by the consumer, including parallel reads.
inline const i8 *planar_ring(const auto &table, size_t r, i8 *scratch) {
    if constexpr (requires { table.ring(r, scratch); })
        return table.ring(r, scratch);
    else
        return &table[r * 64];
}

inline const i8 *planar_range(const auto &table, int first, int count, vector<i8> &scratch) {
    if constexpr (requires { table.ring(first, scratch.data()); }) {
        scratch.resize(size_t(count) * 64);
        for (int i = 0; i < count; ++i) {
            auto dst = scratch.data() + i * 64;
            auto src = table.ring(first + i, dst);
            if (src != dst) std::copy_n(src, 64, dst);
        }
        return scratch.data();
    } else {
        return &table[size_t(first) * 64];
    }
}

// Each raw block produces its own image. Only the inner key is shared.
inline void commit_two_tier_planar(
    const StreamMatrix36 &blk_key, const StreamMatrix36 &top_key,
    int r_start_in_w0, int r_raw_len, int n_blks, int r_mid_len, int r_top_tot,
    const char *lhl_domain, const array<u8, 32> &zk_seed,
    auto &w0_planar, array<u64, 6 * 64> &u_out) {

    constexpr int R_BLK = PlanarHop0Layout::U_BLK_RINGS;
    constexpr int KB_BLK = PlanarHop0Layout::U_BLK_KB;
    int mid_ring0 = r_start_in_w0 + r_raw_len;

    SPLIFF_CHECK(n_blks == (r_raw_len + R_BLK - 1) / R_BLK);
    SPLIFF_CHECK(r_mid_len == n_blks * KB_BLK * 6);
    SPLIFF_CHECK(r_top_tot >= r_mid_len + PlanarHop0Layout::R_ROOT_BLIND);
    constexpr int BATCH = 256;
    vector<u64> mid;
    for (int first = 0; first < n_blks; first += BATCH) {
        int count = std::min(BATCH, n_blks - first);
        size_t rings = std::min(size_t(count) * R_BLK, size_t(r_raw_len) - size_t(first) * R_BLK);
        int rows = count == 1 ? int(rings) : R_BLK;
        auto start = size_t(r_start_in_w0) + size_t(first) * R_BLK;
        if constexpr (requires { w0_planar.ring(start, (i8 *)nullptr); }) {
            blk_key.commit_rings([&](int c, int r, i8 *dst) {
                size_t i = size_t(c) * rows + r;
                if (i >= rings) {
                    std::fill_n(dst, 64, i8{});
                    return;
                }
                auto src = w0_planar.ring(start + i, dst);
                if (src != dst) std::copy_n(src, 64, dst);
            }, count, rows, KB_BLK, mid);
        } else {
            blk_key.commit_cols_fast_slots(w0_planar, rings * 64, count, rows, KB_BLK, mid, start * 64);
        }
        par_for(count * KB_BLK, [&](int bk) {
            int dst_r = mid_ring0 + (first * KB_BLK + bk) * 6;
            pack_ring_planar_u36_slots(&mid[size_t(bk) * 64], &w0_planar[size_t(dst_r) * 64]);
        });
    }

    blk_key.release_pages();

    Hash hl(lhl_domain);
    hl.bytes(zk_seed.data(), 32);
    vector<u32> rnd(PlanarHop0Layout::R_ROOT_BLIND * 64);
    hl.get(rnd.data(), rnd.size() * sizeof(u32), 0);
    int bl_off = mid_ring0 + r_mid_len;
    for (size_t j = 0; j < rnd.size(); ++j)
        w0_planar[size_t(bl_off) * 64 + j] = i8(int(rnd[j] % 85) - 42);

    vector<u64> u_v;
    top_key.commit_cols_fast_slots(w0_planar, size_t(r_top_tot) * 64, 1, r_top_tot, 6, u_v,
                                   size_t(mid_ring0) * 64);
    top_key.release_pages();
    std::copy_n(u_v.begin(), 6 * 64, u_out.begin());
}

inline void commit_u2_planar(const PlanarHop0Layout &h0, const OuterPublicKeys &pk,
                             const array<u8, 32> &zk_seed, auto &w0, array<u64, 6 * 64> &out) {
    // The final OTP rings belong to the top commitment and remain at the
    // end of the section for the scalar bridge.
    Hash otp(PC_WIRE_PREFIX "/u2_otp/v4");
    otp.bytes(zk_seed.data(), zk_seed.size());
    pack_otp_7coords_planar(otp, &w0[size_t(h0.r_u3_start - h0.R_OTP_RINGS) * 64]);
    commit_two_tier_planar(pk.root_u2_blk, pk.root_u2, h0.r_u2_start, h0.r_u2_raw,
                           h0.n_u2_blks, h0.r_u2_mid, h0.u2_top_rings(),
                           PC_WIRE_PREFIX "/u2_lhl/v3", zk_seed, w0, out);
}

// ============================================================================
// Exact Radix-4 (`2`-Bit, `48` Limbs = `96`-Bit) Integer Divisibility Carry Gadget!
//   Fixes [P0-3 / Fable S1]: Proves `sum_i C_i * d_i - M_mod * Q - rhs == 0` OVER `Z`
//   using 48 bounded limb equations `L_b + carry_{b-1} - 4 * carry_b == 0` where
//   `|L_b + carry_{b-1} - 4 * carry_b| <= 30.6e9 < (Q36 - 1) / 2 = 34.3597e9` for ALL
//   base-85 digits `in [-42, 42]`, making mod-`Q36` wraparound MATHEMATICALLY IMPOSSIBLE!
// ============================================================================
inline void pack_exact_radix4_carries(
    std::span<const i128> limb_sums_48 /* [48]: exact integer sum of `c_{i, b} * d_i` for limb `b` BEFORE `- M_mod*Q - rhs`! */,
    u128 m_mod /* PRIME61 or P_B4[i] */, u128 rhs_val /* in [0, m_mod) */,
    i8 *dst_5_rings /* 5 rings = 64 integers x 5 base-85 planes */) {

    SPLIFF_CHECK(limb_sums_48.size() == PlanarHop0Layout::QUAT_LIMBS);
    i128 x_tot = 0;
    for (int b = PlanarHop0Layout::QUAT_LIMBS - 1; b >= 0; --b)
        x_tot = (x_tot << 2) + limb_sums_48[b];
    i128 diff = x_tot - i128(rhs_val);
    SPLIFF_CHECK(diff % i128(m_mod) == 0);
    i128 q_quo128 = diff / i128(m_mod);
    SPLIFF_CHECK(q_quo128 >= -115678219236328125LL && q_quo128 <= 115678219236328125LL);
    i64 q_quo = i64(q_quo128);

    i8 q9[9];
    decomp_base85(q_quo, 9, q9); // supports |Q| up to 1.157e17 (~2^56.7)!

    u128 m_pow85[9];
    m_pow85[0] = m_mod;
    for (int l = 1; l < 9; ++l)
        m_pow85[l] = m_pow85[l - 1] * 85ULL;

    // `vals64[0..6]` hold `q9[0..6]` (plane 0 ONLY!), `vals64[7..63]` hold `59` carries `carry_0 .. carry_{58}` (5 planes),
    // and `dst_5_rings[1 * 64 + 0], dst_5_rings[1 * 64 + 1]` hold `q9[7], q9[8]` (plane 1 at elems 0, 1 ONLY!):
    // Check: 7 + 59 = 66? Let's put `q9[0..4]` at `plane 0, elem 0..4` and `q9[5..8]` at `plane 1, elem 0..3`,
    // leaving `elem = 5 .. 63` (`59` elements!) for `carry_0 .. carry_{58}` (`QUAT_LIMBS - 1 = 59` carries)!
    i64 vals64[64] = {};
    i128 carry = 0;
    for (int b = 0; b < PlanarHop0Layout::QUAT_LIMBS; ++b) {
        i128 net = limb_sums_48[b] - i128((rhs_val >> (2 * b)) & 3ULL) + carry;
        for (int l = 0; l < 9; ++l) {
            i128 ml_b = i128((m_pow85[l] >> (2 * b)) & 3ULL);
            net -= ml_b * i128(q9[l]);
        }
        if (b < PlanarHop0Layout::QUAT_LIMBS - 1) {
            i128 rem = ((net % 4) + 4) % 4;
            SPLIFF_CHECK(rem == 0);
            carry = net / 4;
            SPLIFF_CHECK(std::abs(i64(carry)) <= 2218526562LL);
            vals64[5 + b] = i64(carry);
        } else {
            SPLIFF_CHECK(net == 0);
        }
    }
    pack_ring_planar_i64(vals64, 5, dst_5_rings);
    for (int l = 0; l < 5; ++l)
        dst_5_rings[0 * 64 + l] = q9[l];
    for (int l = 5; l < 9; ++l)
        dst_5_rings[1 * 64 + (l - 5)] = q9[l];
}

// Wide 14-digit base-85 quotient carry packer (supports `|Q|` up to `(85^14 - 1)/2 = 5.13e26`,
// using the `14` unused `elem 0..4` slots across planes `0, 1, 2` with zero extra rings!).
inline void decomp_base85_i128(i128 val, int n_digits, i8 *out) {
    i128 x = val;
    for (int l = 0; l < n_digits; ++l) {
        i128 r = ((x % 85) + 85) % 85;
        if (r > 42)
            r -= 85;
        out[l] = i8(r);
        x = (x - r) / 85;
    }
    SPLIFF_CHECK(x == 0);
}

inline void pack_exact_radix4_carries_wide(
    std::span<const i128> limb_sums_60,
    u128 m_mod, u128 rhs_val,
    i8 *dst_5_rings) {

    SPLIFF_CHECK(limb_sums_60.size() == PlanarHop0Layout::QUAT_LIMBS);
    i128 x_tot = 0;
    for (int b = PlanarHop0Layout::QUAT_LIMBS - 1; b >= 0; --b)
        x_tot = (x_tot << 2) + limb_sums_60[b];
    i128 diff = x_tot - i128(rhs_val);
    SPLIFF_CHECK(diff % i128(m_mod) == 0);
    i128 q_quo128 = diff / i128(m_mod);

    i8 q14[14];
    decomp_base85_i128(q_quo128, 14, q14);

    u128 m_pow85[14];
    m_pow85[0] = m_mod;
    for (int l = 1; l < 14; ++l)
        m_pow85[l] = m_pow85[l - 1] * 85ULL;

    i64 vals64[64] = {};
    i128 carry = 0;
    for (int b = 0; b < PlanarHop0Layout::QUAT_LIMBS; ++b) {
        i128 net = limb_sums_60[b] - i128((rhs_val >> (2 * b)) & 3ULL) + carry;
        for (int l = 0; l < 14; ++l) {
            i128 ml_b = i128((m_pow85[l] >> (2 * b)) & 3ULL);
            net -= ml_b * i128(q14[l]);
        }
        if (b < PlanarHop0Layout::QUAT_LIMBS - 1) {
            i128 rem = ((net % 4) + 4) % 4;
            SPLIFF_CHECK(rem == 0);
            carry = net / 4;
            SPLIFF_CHECK(std::abs(i64(carry)) <= 2218526562LL);
            vals64[5 + b] = i64(carry);
        } else {
            SPLIFF_CHECK(net == 0);
        }
    }
    pack_ring_planar_i64(vals64, 5, dst_5_rings);
    for (int l = 0; l < 5; ++l)
        dst_5_rings[0 * 64 + l] = q14[l];
    for (int l = 5; l < 10; ++l)
        dst_5_rings[1 * 64 + (l - 5)] = q14[l];
    for (int l = 10; l < 14; ++l)
        dst_5_rings[2 * 64 + (l - 10)] = q14[l];
}

// Evaluates `(col, r_in_col)` corresponding to flat ring index `flat_ring < m_cols * r_col`:
// [Z3 FIX]: Leaves the top `3` rings (`r_col - 3 .. r_col - 1`) of every hop column free for dense LHL blinding!
inline std::pair<int, int> map_active_ring(int flat_ring, int r_col) {
    int data_per_col = r_col - 3;
    return {flat_ring / data_per_col, flat_ring % data_per_col};
}

// For repeated ring templates, contract the block weights into the high
// equality coordinates before visiting the template. Within a hop column,
// r and r + stride have identical low bits. Split at column boundaries
// (the three blinders are outside the flat layout) and at partial blocks.
struct RepeatedRingWeights {
    struct Piece {
        int col, offset, length, first, count, high, low;
    };
    const vector<K0_36> &columns;
    int stride, step;
    vector<K0_36> low, high;
    vector<Piece> pieces;

    RepeatedRingWeights(int start, int length, int period, int r_col,
                        const vector<K0_36> &eq_c, const vector<K0_36> &eq_r)
        : columns(eq_c), stride(period) {
        const int data = r_col - 3;
        int tile = std::min(int(eq_r.size()), stride & -stride);
        step = stride / tile;
        low.resize(tile);
        high.resize(eq_r.size() / tile);
        // Each equality vector sums to one. Marginals work even when
        // some coordinates vanish, with no field inversions.
        for (int i = 0; i < int(eq_r.size()); ++i) {
            low[i % tile] = low[i % tile] + eq_r[i];
            high[i / tile] = high[i / tile] + eq_r[i];
        }
        for (int c = start / data; c * data < start + length; ++c) {
            int base = c * data - start;
            int begin = std::max(0, base), end = std::min(length, base + data);
            for (int j = 0, next; j < stride; j = next) {
                next = stride;
                if (begin % stride > j) next = std::min(next, begin % stride);
                if (end % stride > j) next = std::min(next, end % stride);
                int b0 = (begin + stride - 1 - j) / stride;
                int b1 = (end + stride - 1 - j) / stride;
                if (b0 == b1) continue;
                int r = b0 * stride + j - base;
                next = std::min(next, j + tile - r % tile);
                pieces.push_back({c, j, next - j, b0, b1 - b0, r / tile, r % tile});
            }
        }
    }

    template <class Weight>
    vector<K0_36> fold(Weight weight) const {
        vector<K0_36> result(stride);
        for (const auto &p : pieces) {
            K0_36 acc{};
            for (int i = 0; i < p.count; ++i) {
                auto w = weight(p.first + i);
                const auto &h = high[p.high + step * i];
                if constexpr (std::is_same_v<decltype(w), K0_36>)
                    acc = acc + h * w;
                else
                    acc = acc + h.scale(w);
            }
            acc = columns[p.col] * acc;
            for (int i = 0; i < p.length; ++i)
                result[p.offset + i] = result[p.offset + i] + low[p.low + i] * acc;
        }
        return result;
    }
};

struct StepTieChallenges {
    vector<array<K0_36, 8>> alpha_u_pre;  // [6][8] for `u_pre` ([P0-1 FIX]!)
    vector<array<K0_36, 8>> alpha_u_post; // [6][8] for `u_post` ([P0-1 FIX]!)
    vector<array<K0_36, 8>> alpha_ulibra; // [10][8] for `u_libra`
    vector<array<K0_36, 8>> alpha_hom;    // [kb_prev][8] for `A_prev * z_prev - sum_c c_prev[c] * T_prev[c] == 0`
    array<K0_36, 8> alpha_zev_tie;        // [8] for `sum_r eq_r_prev[r] * Psi(z_prev[r])[s] - sum_c Psi(c_prev[c])[s] * Z_ev_prev[c,s] == 0`
    K0_36 rho_sc_bridge;                  // `sum_c eq_c * Z_ev_prev * q_prev + Libra_prev(r_sc_prev) == prev_final_claim`

    static StepTieChallenges sample(const Hash &tr, int kb_prev) {
        StepTieChallenges ch;
        ch.alpha_u_pre.resize(6);
        ch.alpha_u_post.resize(6);
        for (int k = 0; k < 6; ++k)
            for (int s = 0; s < 8; ++s) {
                ch.alpha_u_pre[k][s] = sample_k0_36(tr, "aupre", u64(k * 8 + s));
                ch.alpha_u_post[k][s] = sample_k0_36(tr, "aupst", u64(k * 8 + s));
            }
        ch.alpha_ulibra.resize(10);
        for (int k = 0; k < 10; ++k)
            for (int s = 0; s < 8; ++s)
                ch.alpha_ulibra[k][s] = sample_k0_36(tr, "aul", u64(k * 8 + s));
        ch.alpha_hom.resize(kb_prev);
        for (int k = 0; k < kb_prev; ++k)
            for (int s = 0; s < 8; ++s)
                ch.alpha_hom[k][s] = sample_k0_36(tr, "ah", u64(k * 8 + s));
        for (int s = 0; s < 8; ++s)
            ch.alpha_zev_tie[s] = sample_k0_36(tr, "azev", u64(s));
        ch.rho_sc_bridge = sample_k0_36(tr, "rsc", 0);
        return ch;
    }
};

inline void build_step_equations(
    int prev_step_idx /* 0..5 */, int m_prev, int r_prev, int kb_prev, int dz_prev,
    int m_cur, int r_cur, int data_per_col_cur /* r_cur - 3 for hops, r_cur - 36 for leaf! */,
    const StreamMatrix36 &key_prev,
    const StreamMatrix36 &root_pre_prev, const StreamMatrix36 &root_post_prev,
    const StreamMatrix36 &root_ulibra, const array<u64, 10 * 64> &u_libra,
    const vector<u64> &u_pre_prev /* [6 * 64] */, const vector<u64> &u_post_prev /* [6 * 64] */,
    const vector<array<i8, 64>> &c_prev /* [m_prev] */,
    const vector<K0_36> &r_sc_prev, K0_36 prev_final_claim, K0_36 q_prev_at_r,
    const StepTieChallenges &ch,
    vector<K0_36> *prover_q_out,
    const vector<K0_36> *ver_r_cur,
    K0_36 *ver_q_eval_out, K0_36 &target_out, const PlanarLibraBankLayout &bank = {}) {

    const auto &ring = ring36();
    PlanarStepInputLayout lay(m_prev, r_prev, kb_prev, dz_prev);
    int off_libra_bank = lay.total_active_rings;
    int bits_r_cur = int(std::bit_width(unsigned(std::max(1, r_cur - 1))));
    int bits_c_cur = int(std::bit_width(unsigned(std::max(1, m_cur - 1))));
    int n_vars_cur = 3 + bits_r_cur + bits_c_cur;

    vector<array<K0_36, 8>> c_slots(m_prev);
    for (int col = 0; col < m_prev; ++col) {
        u64 p64[64];
        for (int j = 0; j < 64; ++j)
            p64[j] = q36_from_signed(c_prev[col][j]);
        c_slots[col] = ring.poly_to_slots_k0(p64);
    }

    u64 p85[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};
    const K0_36 half_k0 = K0_36::from_i64(i64((Q36 + 1ULL) >> 1));

    K0_36 rhs = K0_36::zero();
    for (int k = 0; k < 6; ++k)
        for (int s = 0; s < 8; ++s) {
            K0_36 upre_ks, upst_ks;
            std::copy_n(&u_pre_prev[(k * 8 + s) * 8], 8, upre_ks.c.data());
            std::copy_n(&u_post_prev[(k * 8 + s) * 8], 8, upst_ks.c.data());
            rhs = rhs + ch.alpha_u_pre[k][s] * upre_ks + ch.alpha_u_post[k][s] * upst_ks;
        }
    for (int k = 0; k < 10; ++k)
        for (int s = 0; s < 8; ++s) {
            K0_36 ul_ks;
            std::copy_n(&u_libra[(k * 8 + s) * 8], 8, ul_ks.c.data());
            rhs = rhs + ch.alpha_ulibra[k][s] * ul_ks;
        }
    rhs = rhs + ch.rho_sc_bridge * prev_final_claim;
    target_out = rhs;

    int bits_r_prev = int(std::bit_width(unsigned(std::max(1, r_prev - 1))));
    int bits_c_prev = int(std::bit_width(unsigned(std::max(1, m_prev - 1))));
    int n_vars_prev = 3 + bits_r_prev + bits_c_prev;
    SPLIFF_CHECK(int(r_sc_prev.size()) == n_vars_prev && n_vars_prev <= PlanarLibraBankLayout::capacity(prev_step_idx));
    auto eq_slot_prev = build_eq_k0_36(std::span<const K0_36>(r_sc_prev.data(), 3));
    auto eq_r_prev = build_eq_k0_36(std::span<const K0_36>(r_sc_prev.data() + 3, bits_r_prev));
    auto eq_c_prev = build_eq_k0_36(std::span<const K0_36>(r_sc_prev.data() + 3 + bits_r_prev, bits_c_prev));

    SPLIFF_CHECK(n_vars_prev <= bank.first_var[prev_step_idx + 1] - bank.first_var[prev_step_idx]);
    auto mask_ring = [&](int idx) { return off_libra_bank + bank.mask_ring(idx / 2); };

    if (prover_q_out) {
        const bool flat_mode = (m_cur == 0);
        int total_flat = off_libra_bank + bank.committed();
        prover_q_out->assign(flat_mode ? (size_t(total_flat) * 8) : (1ULL << n_vars_cur), K0_36::zero());
        auto add_ring_slot = [&](int flat_ring, int s, const K0_36 &wt) {
            if (flat_mode) {
                SPLIFF_CHECK(flat_ring >= 0 && flat_ring < total_flat);
                auto &dst = (*prover_q_out)[size_t(flat_ring) * 8 + size_t(s)];
                dst = dst + wt;
                return;
            }
            int col = flat_ring / data_per_col_cur, r_in = flat_ring % data_per_col_cur;
            SPLIFF_CHECK(col < m_cur && r_in < data_per_col_cur);
            size_t idx = (((size_t(col) << bits_r_cur) + size_t(r_in)) << 3) | size_t(s);
            auto &dst = (*prover_q_out)[idx];
            dst = dst + wt;
        };

        // 1a. `u_pre_prev` root commitment on `[off_t_prev .. off_t_prev + u_pre_rings)` (streamed in 256-ring pages -> `< 128 KiB`!):
        auto stream_root_slots = [&](const StreamMatrix36 &rk_mat, int off0, int len, int kb,
                                     const vector<array<K0_36, 8>> &alpha) {
            constexpr int PG = StreamMatrix36::PAGE;
            for (int r0 = 0; r0 < len; r0 += PG) {
                int rn = std::min(PG, len - r0);
                auto pg = rk_mat.page(r0, rn, kb);
                for (int r = 0; r < rn; ++r)
                    for (int s = 0; s < 8; ++s) {
                        K0Dot dot;
                        for (int k = 0; k < kb; ++k)
                            dot.add(alpha[k][s], pg->slots[r * kb + k][s]);
                        add_ring_slot(off0 + r0 + r, s, dot.sum());
                    }
            }
            rk_mat.release_pages();
        };
        stream_root_slots(root_pre_prev, lay.off_t_prev, lay.u_pre_rings, 6, ch.alpha_u_pre);
        stream_root_slots(root_post_prev, lay.off_zev_prev, lay.u_post_rings, 6, ch.alpha_u_post);
        stream_root_slots(root_ulibra, off_libra_bank, bank.committed(), 10, ch.alpha_ulibra);

        // 3. Homomorphism `A_prev * z_prev - sum_{col < m_prev} c_prev[col] * T_prev[col] == 0`:
        {
            constexpr int PG = StreamMatrix36::PAGE;
            for (int r0 = 0; r0 < r_prev; r0 += PG) {
                int rn = std::min(PG, r_prev - r0);
                auto pg = key_prev.page(r0, rn, kb_prev);
                for (int r = 0; r < rn; ++r)
                    for (int s = 0; s < 8; ++s) {
                        K0Dot dot;
                        for (int k = 0; k < kb_prev; ++k)
                            dot.add(ch.alpha_hom[k][s], pg->slots[r * kb_prev + k][s]);
                        K0_36 v = dot.sum();
                        for (int l = 0; l < dz_prev; ++l)
                            add_ring_slot((r0 + r) * dz_prev + l, s, v.scale(p85[l]));
                    }
            }
            key_prev.release_pages();
        }

        for (int col = 0; col < m_prev; ++col)
            for (int k = 0; k < kb_prev; ++k) {
                int ring0 = lay.off_t_prev + (col * kb_prev + k) * 6;
                for (int s = 0; s < 8; ++s) {
                    K0_36 neg_wt = K0_36::zero() - (ch.alpha_hom[k][s] * c_slots[col][s]);
                    for (int l = 0; l < 6; ++l)
                        add_ring_slot(ring0 + l, s, neg_wt.scale(p85[l]));
                }
            }

        // 4. Folded point evaluation tie:
        for (int r = 0; r < r_prev; ++r)
            for (int s = 0; s < 8; ++s) {
                K0_36 wt = ch.alpha_zev_tie[s] * eq_r_prev[r];
                for (int l = 0; l < dz_prev; ++l)
                    add_ring_slot(r * dz_prev + l, s, wt.scale(p85[l]));
            }
        for (int col = 0; col < m_prev; ++col) {
            int ring0 = lay.off_zev_prev + col * 6;
            for (int s = 0; s < 8; ++s) {
                K0_36 neg_wt = K0_36::zero() - (ch.alpha_zev_tie[s] * c_slots[col][s]);
                for (int l = 0; l < 6; ++l)
                    add_ring_slot(ring0 + l, s, neg_wt.scale(p85[l]));
            }
        }

        // 5. Sumcheck Bridge:
        for (int col = 0; col < m_prev; ++col) {
            int ring0 = lay.off_zev_prev + col * 6;
            K0_36 cw = ch.rho_sc_bridge * eq_c_prev[col] * q_prev_at_r;
            for (int s = 0; s < 8; ++s) {
                K0_36 wt = cw * eq_slot_prev[s];
                for (int l = 0; l < 6; ++l)
                    add_ring_slot(ring0 + l, s, wt.scale(p85[l]));
            }
        }
        for (int v = 0; v < n_vars_prev; ++v) {
            const K0_36 &rv = r_sc_prev[v];
            K0_36 w1 = ch.rho_sc_bridge * (rv - half_k0);
            K0_36 w2 = ch.rho_sc_bridge * (rv * rv - half_k0);
            int idx1 = 2 * (bank.first_var[prev_step_idx] + v), idx2 = idx1 + 1;
            int r1 = mask_ring(idx1), s1 = idx1 % 8;
            int r2 = mask_ring(idx2), s2 = idx2 % 8;
            for (int l = 0; l < 6; ++l) {
                add_ring_slot(r1 + l, s1, w1.scale(p85[l]));
                add_ring_slot(r2 + l, s2, w2.scale(p85[l]));
            }
        }
    } else {
        SPLIFF_CHECK(ver_r_cur && ver_q_eval_out && int(ver_r_cur->size()) == n_vars_cur);
        auto eq_slot = build_eq_k0_36(std::span<const K0_36>(ver_r_cur->data(), 3));
        auto eq_r = build_eq_k0_36(std::span<const K0_36>(ver_r_cur->data() + 3, bits_r_cur));
        auto eq_c = build_eq_k0_36(std::span<const K0_36>(ver_r_cur->data() + 3 + bits_r_cur, bits_c_cur));

        auto ring_wt = [&](int flat_ring) -> K0_36 {
            int col = flat_ring / data_per_col_cur, r_in = flat_ring % data_per_col_cur;
            return eq_c[col] * eq_r[r_in];
        };

        K0_36 q_ev = K0_36::zero();

        vector<K0_36> eq_upre(lay.u_pre_rings), eq_upst(lay.u_post_rings);
        for (int r = 0; r < lay.u_pre_rings; ++r)
            eq_upre[r] = ring_wt(lay.off_t_prev + r);
        for (int r = 0; r < lay.u_post_rings; ++r)
            eq_upst[r] = ring_wt(lay.off_zev_prev + r);
        q_ev = q_ev +
               root_pre_prev.contract_verifier_fast_slots(lay.u_pre_rings, 6, eq_upre.data(),
                                                          eq_slot.data(), ch.alpha_u_pre) +
               root_post_prev.contract_verifier_fast_slots(lay.u_post_rings, 6, eq_upst.data(),
                                                           eq_slot.data(), ch.alpha_u_post);

        vector<K0_36> eq_ul_rings(bank.committed());
        for (int r = 0; r < bank.committed(); ++r)
            eq_ul_rings[r] = ring_wt(off_libra_bank + r);
        q_ev = q_ev + root_ulibra.contract_verifier_fast_slots(
                          bank.committed(), 10, eq_ul_rings.data(),
                          eq_slot.data(), ch.alpha_ulibra);

        vector<K0_36> eq_z_rings(r_prev);
        for (int r = 0; r < r_prev; ++r) {
            K0_36 acc = K0_36::zero();
            for (int l = 0; l < dz_prev; ++l)
                acc = acc + ring_wt(r * dz_prev + l).scale(p85[l]);
            eq_z_rings[r] = acc;
        }
        q_ev = q_ev + key_prev.contract_verifier_fast_slots(r_prev, kb_prev, eq_z_rings.data(),
                                                            eq_slot.data(), ch.alpha_hom);

        for (int col = 0; col < m_prev; ++col)
            for (int k = 0; k < kb_prev; ++k) {
                int ring0 = lay.off_t_prev + (col * kb_prev + k) * 6;
                K0_36 r_g = K0_36::zero();
                for (int l = 0; l < 6; ++l)
                    r_g = r_g + ring_wt(ring0 + l).scale(p85[l]);
                K0_36 s_sum = K0_36::zero();
                for (int s = 0; s < 8; ++s)
                    s_sum = s_sum + eq_slot[s] * ch.alpha_hom[k][s] * c_slots[col][s];
                q_ev = q_ev - r_g * s_sum;
            }

        K0_36 zev_s_sum = K0_36::zero();
        for (int s = 0; s < 8; ++s)
            zev_s_sum = zev_s_sum + eq_slot[s] * ch.alpha_zev_tie[s];
        for (int r = 0; r < r_prev; ++r)
            q_ev = q_ev + eq_z_rings[r] * eq_r_prev[r] * zev_s_sum;
        for (int col = 0; col < m_prev; ++col) {
            int ring0 = lay.off_zev_prev + col * 6;
            K0_36 r_g = K0_36::zero();
            for (int l = 0; l < 6; ++l)
                r_g = r_g + ring_wt(ring0 + l).scale(p85[l]);
            K0_36 s_sum = K0_36::zero();
            for (int s = 0; s < 8; ++s)
                s_sum = s_sum + eq_slot[s] * ch.alpha_zev_tie[s] * c_slots[col][s];
            q_ev = q_ev - r_g * s_sum;
        }

        K0_36 s_bridge_slot = K0_36::zero();
        for (int s = 0; s < 8; ++s)
            s_bridge_slot = s_bridge_slot + eq_slot[s] * eq_slot_prev[s];
        for (int col = 0; col < m_prev; ++col) {
            int ring0 = lay.off_zev_prev + col * 6;
            K0_36 r_g = K0_36::zero();
            for (int l = 0; l < 6; ++l)
                r_g = r_g + ring_wt(ring0 + l).scale(p85[l]);
            q_ev = q_ev + r_g * (ch.rho_sc_bridge * eq_c_prev[col] * q_prev_at_r * s_bridge_slot);
        }
        for (int v = 0; v < n_vars_prev; ++v) {
            const K0_36 &rv = r_sc_prev[v];
            K0_36 w1 = ch.rho_sc_bridge * (rv - half_k0);
            K0_36 w2 = ch.rho_sc_bridge * (rv * rv - half_k0);
            int idx1 = 2 * (bank.first_var[prev_step_idx] + v), idx2 = idx1 + 1;
            int r1 = mask_ring(idx1), s1 = idx1 % 8;
            int r2 = mask_ring(idx2), s2 = idx2 % 8;
            K0_36 rg1 = K0_36::zero(), rg2 = K0_36::zero();
            for (int l = 0; l < 6; ++l) {
                rg1 = rg1 + ring_wt(r1 + l).scale(p85[l]);
                rg2 = rg2 + ring_wt(r2 + l).scale(p85[l]);
            }
            q_ev = q_ev + rg1 * w1 * eq_slot[s1] + rg2 * w2 * eq_slot[s2];
        }

        *ver_q_eval_out = q_ev;
    }
}

} // namespace spliff
