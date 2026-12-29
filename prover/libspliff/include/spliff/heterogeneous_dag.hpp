#pragma once
#include "zk_prover_verifier.hpp"

namespace spliff {

// ============================================================================
// Heterogeneous Multi-Circuit DAG Folding (`HeterogeneousDagProver` / `Verifier`)
//   Enforces ALL [P0-1..P0-6], [P1-1..P1-2], and [Fable S1/Z2/Z3] Audit Fixes:
//     - Split `DagNodePublic` (ONLY public boundary I/O!) vs `WitnessInputs` ([P0-5]!)
//     - `u_3` binds `(Z_pool, R_fold, p61_carries)` BEFORE `v4_rlc` ([P0-2]!)
//     - Full-codeword `v4_rlc` contracts ALL `2 * Rank * 256` B4 NTT coords ([P0-4]!)
//     - Exact radix-4 (`2`-bit, `48` limbs) integer carry chains ([P0-3 / Fable S1]!)
//     - Pre-sumcheck `u_pre` + post-sumcheck `u_post` at every hop ([P0-1]!)
//     - `36` untouched leaf blinding rings + `CDT-10` `sigma >= 12 * ||shift||_2` ([Z2/P1-1]!)
//     - `os_urandom_32()` default ZK entropy ([P0-6]!)
// ============================================================================

struct DagEdgeTie {
    u32 src_node = 0;
    u32 src_col = 0;
    u32 src_lane = 0;
    u32 src_out_bit = 0;
    u32 dst_node = 0;
    u32 dst_col = 0;
    u32 dst_lane = 0;
    u32 dst_in_bit = 0; // MUST index a PUBLIC input `dst_in_bit < dst.pub_inputs`!

    bool operator==(const DagEdgeTie &) const = default;
};
static_assert(sizeof(DagEdgeTie) == 32);

struct DagNodePublic {
    ConeDesc cone;
    VerificationKey vk;
    PublicStatement stmt; // Contains ONLY `pub_inputs + outputs` (ZERO secret witness inputs!)
};

inline u32 extract_pub_io_bit(const PublicStatement &st, u32 col, u32 pub_io_idx, u32 lane) {
    const int p_ins = st.shape.pub_inputs, outs = st.shape.outputs, words = st.shape.words;
    const u64 *p = st.pub.data() + size_t(col) * (p_ins + outs) * words;
    u64 w = p[size_t(pub_io_idx) * words + (lane >> 6)];
    return u32((w >> (lane & 63u)) & 1ULL);
}

// Helper to chain `n_bits` of public outputs `[src_out_bit0 .. +n_bits)` from `src_pub` into
// PUBLIC inputs `[dst_pub_in_bit0 .. +n_bits)` of `dst_pub`, re-evaluating `dst_cone` with
// `dst_wit` (whose private trailing inputs remain 100% secret!) and recording `DagEdgeTie`s!
inline void chain_dag_public_edges(
    const PublicStatement &src_pub, u32 src_node_id, u32 src_out_bit0,
    const ConeDesc &dst_cone, PublicStatement &dst_pub, const WitnessInputs &dst_wit,
    u32 dst_node_id, u32 dst_pub_in_bit0, u32 n_bits,
    vector<DagEdgeTie> &edges_out, int edge_lane_stride = 16) {

    SPLIFF_CHECK(src_pub.shape.K == dst_pub.shape.K);
    const int K = dst_pub.shape.K;
    const int lanes = std::min(src_pub.shape.lanes, dst_pub.shape.lanes);
    const auto &dsh = dst_pub.shape;
    const int d_pub_in = dsh.pub_inputs, d_priv_in = dsh.total_inputs - d_pub_in;
    const int d_outs = dsh.outputs, d_words = dsh.words;
    SPLIFF_CHECK(int(src_out_bit0 + n_bits) <= src_pub.shape.outputs &&
                 int(dst_pub_in_bit0 + n_bits) <= d_pub_in);

    par_for(K, [&](int col) {
        u64 *dp = dst_pub.pub.data() + size_t(col) * (d_pub_in + d_outs) * d_words;
        const u64 *dw = dst_wit.priv_in.data() + size_t(col) * d_priv_in * d_words;
        for (int lane = 0; lane < lanes; ++lane) {
            int w = lane >> 6, b = lane & 63;
            for (u32 bit = 0; bit < n_bits; ++bit) {
                u32 v = extract_pub_io_bit(src_pub, u32(col),
                                           u32(src_pub.shape.pub_inputs) + src_out_bit0 + bit,
                                           u32(lane));
                u64 &dst_w = dp[size_t(dst_pub_in_bit0 + bit) * d_words + w];
                if (v) dst_w |= (1ULL << b);
                else   dst_w &= ~(1ULL << b);
            }
        }
        vector<u64> full_in(size_t(dsh.total_inputs) * d_words, 0ULL);
        for (int j = 0; j < d_pub_in; ++j)
            std::copy_n(dp + size_t(j) * d_words, d_words, full_in.data() + size_t(j) * d_words);
        for (int j = 0; j < d_priv_in; ++j)
            std::copy_n(dw + size_t(j) * d_words, d_words, full_in.data() + size_t(d_pub_in + j) * d_words);

        vector<u64> scratch(dst_cone.total_wires());
        for (int w = 0; w < d_words; ++w)
            dst_cone.eval_64lanes(full_in.data() + w, d_words, nullptr, nullptr, 0,
                                  dp + size_t(d_pub_in) * d_words + w, scratch);
    });

    for (int col = 0; col < K; ++col)
        for (int lane = 0; lane < lanes; lane += edge_lane_stride)
            for (u32 bit = 0; bit < n_bits; ++bit)
                edges_out.push_back(DagEdgeTie{
                    src_node_id, u32(col), u32(lane), src_out_bit0 + bit,
                    dst_node_id, u32(col), u32(lane), dst_pub_in_bit0 + bit,
                });
}

inline array<u8, 32> compute_dag_vk_root(std::span<const DagNodePublic> nodes,
                                         std::span<const DagEdgeTie> edges, int arity_k) {
    Hash h(PC_WIRE_PREFIX "/dag_vk_root/v3");
    h.put(u32(arity_k));
    h.put(u32(nodes.size()));
    for (const auto &nd : nodes) {
        h.bytes(&nd.vk, sizeof(VerificationKey));
        h.bytes(nd.cone.cone_sha256.data(), 32);
    }
    h.put(u32(edges.size()));
    if (!edges.empty())
        bind_blob(h, edges.data(), edges.size() * sizeof(DagEdgeTie));
    return h.digest();
}

inline const char *validate_dag_nodes_and_edges(std::span<const DagNodePublic> nodes,
                                                std::span<const DagEdgeTie> edges, int arity_k) {
    if (nodes.empty() || nodes.size() > 16)
        return "dag_invalid_node_count";
    if (!(arity_k == 64 || arity_k == 256 || arity_k == 1024))
        return "dag_invalid_arity_k";
    for (const auto &nd : nodes) {
        if (nd.stmt.shape.K != arity_k)
            return "dag_node_arity_mismatch";
        if (nd.stmt.pub.size() != nd.stmt.shape.pub_u64_count())
            return "dag_node_pub_size_mismatch";
        auto exp_vk = VerificationKey::from_cone_desc(nd.cone, arity_k, nd.stmt.shape.total_instances);
        if (!(nd.vk == exp_vk))
            return "dag_node_vk_mismatch";
        i128 max_vp = i128(nd.cone.max_reduced_l1) * i128(nd.stmt.shape.z_max);
        i128 max_res = i128(nd.stmt.shape.m) * max_vp * max_vp +
                       i128(arity_k) * arity_k * 127 * 127 * nd.stmt.shape.m;
        if (!(2 * max_res < i128(PRIME61)))
            return "dag_prime61_wrap_guard";
    }
    for (const auto &e : edges) {
        if (e.src_node >= nodes.size() || e.dst_node >= nodes.size())
            return "dag_edge_node_oob";
        const auto &src = nodes[e.src_node].stmt;
        const auto &dst = nodes[e.dst_node].stmt;
        if (int(e.src_col) >= arity_k || int(e.dst_col) >= arity_k ||
            int(e.src_lane) >= src.shape.lanes || int(e.dst_lane) >= dst.shape.lanes ||
            int(e.src_out_bit) >= src.shape.outputs || int(e.dst_in_bit) >= dst.shape.pub_inputs)
            return "dag_edge_coord_oob";
        u32 out_u = extract_pub_io_bit(src, e.src_col, u32(src.shape.pub_inputs) + e.src_out_bit, e.src_lane);
        u32 in_v = extract_pub_io_bit(dst, e.dst_col, e.dst_in_bit, e.dst_lane);
        if (out_u != in_v)
            return "dag_edge_io_tie_mismatch";
    }
    return nullptr;
}

inline Hash bind_dag_u1_transcript(Hash &tr_h, const array<u8, 32> &vk_root, int arity_k, int rank,
                                   int t_cols, int b_tot, std::span<const DagNodePublic> nodes,
                                   std::span<const DagEdgeTie> edges,
                                   const array<u64, 6 * 64> &u1, const array<u64, 10 * 64> &ulibra) {
    tr_h.bytes(vk_root.data(), 32);
    tr_h.put(u8(2));
    tr_h.put(arity_k);
    tr_h.put(rank);
    tr_h.put(t_cols);
    tr_h.put(b_tot);
    tr_h.put(P_B4);
    tr_h.put(PRIME61);
    tr_h.put(Q36);
    tr_h.put(u32(nodes.size()));
    for (const auto &nd : nodes) {
        tr_h.bytes(&nd.vk, sizeof(VerificationKey));
        if (!nd.stmt.pub.empty())
            bind_blob(tr_h, nd.stmt.pub.data(), nd.stmt.pub.size() * sizeof(u64));
    }
    tr_h.put(u32(edges.size()));
    if (!edges.empty())
        bind_blob(tr_h, edges.data(), edges.size() * sizeof(DagEdgeTie));
    tr_h.bytes(u1.data(), sizeof(u1));
    tr_h.bytes(ulibra.data(), sizeof(ulibra));
    tr_h.put(u32(0x4441474au)); // "DAGJ"
    Hash j_seed(PC_WIRE_PREFIX "/Bin1_shared_blk_dag/v3");
    j_seed.put(tr_h.digest());
    return j_seed;
}

// Pack Exact `D_Z_v8` Block Sums + 9 Exact Radix-4 `p61` Carry Chains (`u_3`, pre-`v4_rlc`!) for DAG:
inline void pack_dag_p61_carries_prover(
    std::span<const DagNodePublic> nodes, const vector<int> &blk_off, int b_tot,
    int K, int T, int bits_max, int bits_node, const PlanarHop0Layout &h0,
    const Int8Folder &folder, const vector<KroneckerAdjointWeights> &kws,
    const vector<Fp3> &rho_v, std::span<const Fp3> mix_a, std::span<const Fp3> mix_d,
    Fp3 gamma_v6, std::span<const Fp3> r_s1, Fp3 r_top_zk, Fp3 coeff_mp, Fp3 coeff_mq,
    const SuccinctProofWire &proof, vector<i8> &w0_planar) {

    const u128 p85_u[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    const i128 p85_s[3] = {1LL, 85LL, 7225LL};
    const int N = int(nodes.size());
    const int rings_per_col = (b_tot * 65536) / 64;
    const int masks_ring0 = h0.r_u1_c;
    const int g_ring0 = h0.r_u2_start + h0.r_u2_y;
    const int c_ring0 = h0.r_p61_carries_start;

    Fp3 scale_data = Fp3::one() - r_top_zk;
    auto eq_node = build_eq_fp3(std::span<const Fp3>(r_s1.data() + bits_max, bits_node));
    Fp3 pub_x_sum = Fp3::zero(), pub_y_sum = Fp3::zero();

    int n_dv8_pad = (h0.r_dv8 / 5) * 64;
    vector<i64> dv8_flat(n_dv8_pad, 0LL);

    for (int v = 0; v < N; ++v) {
        const auto &sh_v = nodes[v].stmt.shape;
        const auto &kw = kws[v];
        Fp3 zero_hi = Fp3::one();
        for (int i = sh_v.bits; i < bits_max; ++i)
            zero_hi = zero_hi * (Fp3::one() - r_s1[i]);
        Fp3 wn = scale_data * eq_node[v] * zero_hi;
        pub_x_sum = pub_x_sum + wn * rho_v[v] * (kw.pub_in_term_a - kw.expected_out_a);
        pub_y_sum = pub_y_sum + wn * (kw.pub_in_term_d - kw.expected_out_d - gamma_v6 * kw.active_gate_sum);

        Fp3 wx_v = wn * rho_v[v], wy_v = wn;
        int row_base_v = blk_off[v] * 65536;
        vector<Fp3> p_ka(size_t(sh_v.lanes) * T), p_kd(size_t(sh_v.lanes) * T);
        for (int k = 0; k < sh_v.lanes; ++k)
            for (int t = 0; t < T; ++t) {
                p_ka[k * T + t] = wx_v * kw.eq_lane[k] * mix_a[t];
                p_kd[k * T + t] = wy_v * kw.eq_lane[k] * mix_d[t];
            }

        par_for(sh_v.B_blks * T, [&](int bt_loc) {
            int b_loc = bt_loc / T, t = bt_loc % T;
            int b = blk_off[v] + b_loc;
            int bt = b * T + t;
            int loc_start = b_loc * 65536, loc_end = std::min(sh_v.m, (b_loc + 1) * 65536);
            if (loc_start >= loc_end)
                return;
            int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
            i64 acc[6][3][7] = {};
            for (int lrow = loc_start; lrow < loc_end; ++lrow) {
                int j = lrow / sh_v.lanes, k = lrow % sh_v.lanes;
                Fp3 aw = kw.adj_w[j];
                if (aw == Fp3::zero()) continue;
                int grow = row_base_v + lrow;
                int rb = grow >> 6, e = grow & 63;
                i64 d0 = w0_planar[size_t(z_col_ring0 + rb * 3 + 0) * 64 + e];
                i64 d1 = w0_planar[size_t(z_col_ring0 + rb * 3 + 1) * 64 + e];
                i64 d2 = w0_planar[size_t(z_col_ring0 + rb * 3 + 2) * 64 + e];
                Fp3 fa = aw * p_ka[k * T + t], fd = aw * p_kd[k * T + t];
                u64 f6[6] = {fa.a, fa.b, fa.c, fd.a, fd.b, fd.c};
                for (int c = 0; c < 6; ++c) {
                    u64 val = f6[c];
                    for (int m = 0; m < 7 && val != 0; ++m, val >>= 9) {
                        i64 wm = i64(val & 511ULL);
                        acc[c][0][m] += wm * d0;
                        acc[c][1][m] += wm * d1;
                        acc[c][2][m] += wm * d2;
                    }
                }
            }
            for (int c = 0; c < 6; ++c)
                for (int l = 0; l < 3; ++l)
                    for (int m = 0; m < 7; ++m)
                        dv8_flat[(c * (b_tot * T) + bt) * 21 + l * 7 + m] = acc[c][l][m];
        });
    }
    for (int gb = 0; gb < h0.r_dv8 / 5; ++gb)
        pack_ring_planar_i64(&dv8_flat[gb * 64], 5, &w0_planar[size_t(h0.r_dv8_start + gb * 5) * 64]);

    array<array<i128, 60>, 3> lx = {}, ly = {};
    for (int bt = 0; bt < b_tot * T; ++bt)
        for (int l = 0; l < 3; ++l)
            for (int m = 0; m < 7; ++m) {
                i128 coeff = p85_s[l] * (i128(1) << (9 * m));
                for (int c = 0; c < 3; ++c) {
                    accum_signed_5planes_prover(h0.r_dv8_start, (c * (b_tot * T) + bt) * 21 + l * 7 + m,
                                                coeff, w0_planar.data(), lx[c].data());
                    accum_signed_5planes_prover(h0.r_dv8_start, ((3 + c) * (b_tot * T) + bt) * 21 + l * 7 + m,
                                                coeff, w0_planar.data(), ly[c].data());
                }
            }
    accum_fp3_6limbs_prover(masks_ring0, 6, coeff_mp, w0_planar.data(), lx);
    accum_fp3_6limbs_prover(masks_ring0, 12, coeff_mq, w0_planar.data(), ly);

    Fp3 rhs_x = proof.stage1_end.x - pub_x_sum;
    Fp3 rhs_y = proof.stage1_end.y - pub_y_sum;
    u64 rx3[3] = {rhs_x.a, rhs_x.b, rhs_x.c}, ry3[3] = {rhs_y.a, rhs_y.b, rhs_y.c};
    for (int c = 0; c < 3; ++c) {
        pack_exact_radix4_carries(lx[c], PRIME61, rx3[c], &w0_planar[size_t(c_ring0 + c * 5) * 64]);
        pack_exact_radix4_carries(ly[c], PRIME61, ry3[c], &w0_planar[size_t(c_ring0 + (3 + c) * 5) * 64]);
    }

    array<array<i128, 60>, 3> lcl = {};
    accum_fp3_6limbs_prover(masks_ring0, 0, Fp3::one(), w0_planar.data(), lcl);
    vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t) {
            Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
            A_ma[a] = A_ma[a] + fal * mix_a[t];
            A_md[a] = A_md[a] + fal * mix_d[t];
            A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
        }
    for (int v = 0; v < N; ++v)
        for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) {
                Fp3 wg = A_ma[a] * A_md[b];
                if (a == b) wg = wg + A_mg[a];
                wg = wg * rho_v[v];
                u64 g3[3] = {wg.a, wg.b, wg.c};
                int flat = v * K * K + a * K + b;
                for (int l = 0; l < 5; ++l) {
                    i64 d = w0_planar[size_t(g_ring0 + (flat / 64) * 5 + l) * 64 + (flat % 64)];
                    for (int c = 0; c < 3; ++c)
                        accumulate_radix4_limbs(lcl[c].data(), u128(g3[c]) * p85_u[l], d);
                }
            }
    u64 rcl3[3] = {proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c};
    for (int c = 0; c < 3; ++c)
        pack_exact_radix4_carries(lcl[c], PRIME61, rcl3[c], &w0_planar[size_t(c_ring0 + (6 + c) * 5) * 64]);
}

inline array<u64, 5> compute_dag_hop0_rhs(
    std::span<const DagNodePublic> nodes, int bits_max, int bits_node,
    const vector<KroneckerAdjointWeights> &kws, const vector<Fp3> &rho_v,
    Fp3 gamma_v6, std::span<const Fp3> r_s1, Fp3 r_top_zk,
    const SuccinctProofWire &proof, const ScalarBridgeChallenges &sc) {

    const int N = int(nodes.size());
    Fp3 scale_data = Fp3::one() - r_top_zk;
    auto eq_node = build_eq_fp3(std::span<const Fp3>(r_s1.data() + bits_max, bits_node));
    Fp3 pub_x_sum = Fp3::zero(), pub_y_sum = Fp3::zero();
    for (int v = 0; v < N; ++v) {
        const auto &sh_v = nodes[v].stmt.shape;
        Fp3 zero_hi = Fp3::one();
        for (int i = sh_v.bits; i < bits_max; ++i)
            zero_hi = zero_hi * (Fp3::one() - r_s1[i]);
        Fp3 wn = scale_data * eq_node[v] * zero_hi;
        pub_x_sum = pub_x_sum + wn * rho_v[v] * (kws[v].pub_in_term_a - kws[v].expected_out_a);
        pub_y_sum = pub_y_sum + wn * (kws[v].pub_in_term_d - kws[v].expected_out_d -
                                      gamma_v6 * kws[v].active_gate_sum);
    }
    Fp3 rx = proof.stage1_end.x - pub_x_sum;
    Fp3 ry = proof.stage1_end.y - pub_y_sum;
    u64 eq_rhs[9] = {
        rx.a, rx.b, rx.c, ry.a, ry.b, ry.c,
        proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c,
    };
    array<u64, 5> rhs = {};
    for (int rep = 0; rep < 5; ++rep)
        for (int eq = 0; eq < 9; ++eq)
            rhs[rep] = q36_add(rhs[rep], radix4_term_weight_q36(eq_rhs[eq], sc.p61_limb_w[rep][eq]));
    return rhs;
}

inline void populate_dag_prover_bridge(
    std::span<const DagNodePublic> nodes, const vector<int> &blk_off, int b_tot,
    int K, int T, int Rank, int bits_max, int bits_node,
    const PlanarHop0Layout &h0, const FullCodewordV4Adjoints &v4_adj_in,
    const V4FullRlcChallenges &v4_rlc, const SharedBlockBin1 &bin1_key,
    const Int8Folder &folder, const vector<KroneckerAdjointWeights> &kws,
    const vector<Fp3> &rho_v, std::span<const Fp3> mix_a, std::span<const Fp3> mix_d,
    Fp3 gamma_v6, std::span<const Fp3> r_s1, Fp3 r_top_zk, Fp3 coeff_mp, Fp3 coeff_mq,
    const SuccinctProofWire &proof, const ScalarBridgeChallenges &sc,
    ProverHop0BridgeBuf &out) {

    constexpr int N_EQS = V4FullRlcChallenges::N_EQS; // 12
    const int N = int(nodes.size());
    const int blind_rings = 2 * Rank, rf_rings_per_bt = (blind_rings * 256 / 64) * 6;
    const int rings_per_col = (b_tot * 65536) / 64;
    const u64 p85_6[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};
    const u128 p85_u128[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
    const i128 p85_s[6] = {1LL, 85LL, 7225LL, 614125LL, 52200625LL, 4437053125LL};

    FullCodewordV4Adjoints adj = v4_adj_in;
    adj.init_bin1_adjoints(bin1_key, sc);

    auto add_s = [&](int rep, int ring_idx, int elem, u64 wt) {
        out.add_single(rep, ring_idx, elem, wt);
    };
    auto add_p = [&](int rep, int base_ring, int elem, int n_planes, u64 wt) {
        out.add_planar(rep, base_ring, elem, n_planes, wt, p85_6);
    };

    // 1. Carry-ring self-weights + small `D_C, D_Z_v4, D_R_v4, D_Z_v8` radix-4 ties:
    array<u64, 5> dummy_rhs = {};
    array<array<Radix4ByteLut, 5>, N_EQS> v4_luts;
    for (int eq = 0; eq < N_EQS; ++eq) {
        array<array<u64, 60>, 5> lw5;
        for (int rep = 0; rep < 5; ++rep) {
            lw5[rep] = sc.v4_limb_w[rep][eq];
            v4_luts[eq][rep].init(sc.v4_limb_w[rep][eq]);
        }
        emit_radix4_carry_ring_weights(h0.r_v4_carries_start + eq * 5, P_B4[eq & 1], 0ULL,
                                       lw5, p85_6, dummy_rhs, add_s);
        for (int bt = 0; bt < b_tot * T; ++bt) {
            i128 w_bt = i128(v4_rlc.bt_w[eq][bt]);
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 4; ++m)
                    emit_signed_5planes_radix4(h0.r_dz4_start, (eq * (b_tot * T) + bt) * 12 + l * 4 + m,
                                               w_bt * p85_s[l] * (i128(1) << (9 * m)), v4_luts[eq], add_s);
            for (int l = 0; l < 6; ++l)
                for (int m = 0; m < 4; ++m)
                    emit_signed_5planes_radix4(h0.r_dr4_start, (eq * (b_tot * T) + bt) * 24 + l * 4 + m,
                                               w_bt * p85_s[l] * (i128(1) << (9 * m)), v4_luts[eq], add_s);
        }
        for (int b = 0; b < b_tot; ++b)
            for (int a = 0; a < K; ++a) {
                i128 asum = 0;
                for (int t = 0; t < T; ++t)
                    asum -= i128(v4_rlc.bt_w[eq][b * T + t]) * i128(folder.alpha[a * T + t]);
                int bk = b * K + a;
                for (int l = 0; l < 5; ++l)
                    emit_signed_5planes_radix4(h0.r_dc_start, (eq * (b_tot * K) + bk) * 5 + l,
                                               asum * p85_s[l], v4_luts[eq], add_s);
            }
    }

    Fp3 scale_data = Fp3::one() - r_top_zk;
    auto eq_node = build_eq_fp3(std::span<const Fp3>(r_s1.data() + bits_max, bits_node));
    vector<Fp3> wn_v(N, Fp3::zero());
    Fp3 pub_x_sum = Fp3::zero(), pub_y_sum = Fp3::zero();
    for (int v = 0; v < N; ++v) {
        const auto &sh_v = nodes[v].stmt.shape;
        Fp3 zero_hi = Fp3::one();
        for (int i = sh_v.bits; i < bits_max; ++i)
            zero_hi = zero_hi * (Fp3::one() - r_s1[i]);
        wn_v[v] = scale_data * eq_node[v] * zero_hi;
        pub_x_sum = pub_x_sum + wn_v[v] * rho_v[v] * (kws[v].pub_in_term_a - kws[v].expected_out_a);
        pub_y_sum = pub_y_sum + wn_v[v] * (kws[v].pub_in_term_d - kws[v].expected_out_d -
                                           gamma_v6 * kws[v].active_gate_sum);
    }
    Fp3 rx = proof.stage1_end.x - pub_x_sum, ry = proof.stage1_end.y - pub_y_sum;
    u64 p61_rhs_vals[9] = {
        rx.a, rx.b, rx.c, ry.a, ry.b, ry.c,
        proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c,
    };
    array<array<Radix4ByteLut, 5>, 9> p61_luts;
    for (int eq = 0; eq < 9; ++eq) {
        array<array<u64, 60>, 5> lw5;
        for (int rep = 0; rep < 5; ++rep) {
            lw5[rep] = sc.p61_limb_w[rep][eq];
            p61_luts[eq][rep].init(sc.p61_limb_w[rep][eq]);
        }
        emit_radix4_carry_ring_weights(h0.r_p61_carries_start + eq * 5, PRIME61, p61_rhs_vals[eq],
                                       lw5, p85_6, out.rhs, add_s);
    }
    for (int c = 0; c < 6; ++c)
        for (int bt = 0; bt < b_tot * T; ++bt)
            for (int l = 0; l < 3; ++l)
                for (int m = 0; m < 7; ++m)
                    emit_signed_5planes_radix4(h0.r_dv8_start, (c * (b_tot * T) + bt) * 21 + l * 7 + m,
                                               p85_s[l] * (i128(1) << (9 * m)),
                                               p61_luts[c], add_s);

    // 2. Direct Exact-Over-`Z` Block Dot-Product Equations (`D_C, D_Z_v4, D_R_v4, D_Z_v8`):
    array<BlockPowers36, 5> pw_dc, pw_dz4, pw_dr4, pw_dv8;
    for (int rep = 0; rep < 5; ++rep) {
        fill_pow_table_q36(sc.g_dc[rep], N_EQS * b_tot * K * 5, pw_dc[rep]);
        fill_pow_table_q36(sc.g_dz4[rep], N_EQS * b_tot * T * 12, pw_dz4[rep]);
        fill_pow_table_q36(sc.g_dr4[rep], N_EQS * b_tot * T * 24, pw_dr4[rep]);
        fill_pow_table_q36(sc.g_dv8[rep], 6 * b_tot * T * 21, pw_dv8[rep]);

        for (int idx = 0; idx < N_EQS * b_tot * K * 5; ++idx)
            add_p(rep, h0.r_dc_start + (idx / 64) * 5, idx % 64, 5, Q36 - pw_dc[rep][idx]);
        for (int idx = 0; idx < N_EQS * b_tot * T * 12; ++idx)
            add_p(rep, h0.r_dz4_start + (idx / 64) * 5, idx % 64, 5, Q36 - pw_dz4[rep][idx]);
        for (int idx = 0; idx < N_EQS * b_tot * T * 24; ++idx)
            add_p(rep, h0.r_dr4_start + (idx / 64) * 5, idx % 64, 5, Q36 - pw_dr4[rep][idx]);
        for (int idx = 0; idx < 6 * b_tot * T * 21; ++idx)
            add_p(rep, h0.r_dv8_start + (idx / 64) * 5, idx % 64, 5, Q36 - pw_dv8[rep][idx]);
    }

    add_dc_prover_weights(b_tot * K, h0, v4_rlc, pw_dc, out);

    // 2b. `Z` (`(V5)` + `D_Z_v4`) & `R_fold` (`D_R_v4`) via `A_star` & `B_star`:
    array<vector<u64>, 5> A_star, B_star;
    for (int rep = 0; rep < 5; ++rep) {
        u64 g = sc.g_dz4[rep], g2 = q36_mul(g, g), g3 = q36_mul(g2, g);
        u64 g_eq_step = pw_dz4[rep][12 * b_tot * T];
        u64 g_eq[N_EQS];
        g_eq[0] = 1ULL;
        for (int eq = 1; eq < N_EQS; ++eq) g_eq[eq] = q36_mul(g_eq[eq - 1], g_eq_step);

        A_star[rep].assign(65536, 0ULL);
        for (int idx = 0; idx < 65536; ++idx) {
            u128 s = 0;
            for (int eq = 0; eq < N_EQS; ++eq) {
                u32 v = adj.a_adj[eq][idx];
                u64 am = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * g +
                                    u128((v >> 18) & 511u) * g2 + u128(v >> 27) * g3);
                s += u128(g_eq[eq]) * am;
            }
            A_star[rep][idx] = q36_reduce(s);
        }

        u64 gr = sc.g_dr4[rep], gr2 = q36_mul(gr, gr), gr3 = q36_mul(gr2, gr);
        u64 gr_eq_step = pw_dr4[rep][24 * b_tot * T];
        u64 gr_eq[N_EQS];
        gr_eq[0] = 1ULL;
        for (int eq = 1; eq < N_EQS; ++eq) gr_eq[eq] = q36_mul(gr_eq[eq - 1], gr_eq_step);

        B_star[rep].assign(size_t(blind_rings) * 256, 0ULL);
        for (int idx = 0; idx < blind_rings * 256; ++idx) {
            u128 s = 0;
            for (int eq = 0; eq < N_EQS; ++eq) {
                u32 v = adj.b_adj[eq][idx];
                u64 bm = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * gr +
                                    u128((v >> 18) & 511u) * gr2 + u128(v >> 27) * gr3);
                s += u128(gr_eq[eq]) * bm;
            }
            B_star[rep][idx] = q36_reduce(s);
        }
    }

    par_for(T, [&](int t) {
        int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
        int rel_z0 = z_col_ring0 - out.r_u2_start;
        for (int b = 0; b < b_tot; ++b) {
            int bt = b * T + t;
            for (int rb = 0; rb < 1024; ++rb) {
                int rel_rb = rel_z0 + b * 1024 * 3 + rb * 3;
                out.dense_dirty[rel_rb + 0] = 1;
                out.dense_dirty[rel_rb + 1] = 1;
                out.dense_dirty[rel_rb + 2] = 1;
                for (int rep = 0; rep < 5; ++rep) {
                    u64 w5 = sc.v5_bt[rep][bt];
                    const u64 *jc = &adj.j_adj[rep][rb * 64];
                    const u64 *as = &A_star[rep][rb * 64];
                    for (int l = 0; l < 3; ++l) {
                        u64 w5_l = q36_mul(w5, p85_6[l]);
                        u64 wz4_l = pw_dz4[rep][bt * 12 + l * 4];
                        u64 *dst = &out.dense_w[rep][size_t(rel_rb + l) * 64];
                        for (int e = 0; e < 64; ++e)
                            dst[e] = q36_reduce(u128(dst[e]) + u128(w5_l) * jc[e] + u128(wz4_l) * as[e]);
                    }
                }
            }

            int rf_base = h0.r_rfold_start + bt * rf_rings_per_bt;
            int rel_rf = rf_base - out.r_u2_start;
            for (int rg = 0; rg < blind_rings * 4; ++rg) {
                for (int l = 0; l < 6; ++l)
                    out.dense_dirty[rel_rf + rg * 6 + l] = 1;
                for (int rep = 0; rep < 5; ++rep) {
                    const u64 *bs = &B_star[rep][rg * 64];
                    for (int l = 0; l < 6; ++l) {
                        u64 wr_l = pw_dr4[rep][bt * 24 + l * 4];
                        u64 *dst = &out.dense_w[rep][size_t(rel_rf + rg * 6 + l) * 64];
                        for (int e = 0; e < 64; ++e)
                            dst[e] = q36_reduce(u128(dst[e]) + u128(wr_l) * bs[e]);
                    }
                }
            }
        }
    });

    // 2c. `D_Z_v8` on per-node active rows:
    for (int v = 0; v < N; ++v) {
        const auto &sh_v = nodes[v].stmt.shape;
        const auto &kw = kws[v];
        int row_base_v = blk_off[v] * 65536;
        Fp3 wx_v = wn_v[v] * rho_v[v], wy_v = wn_v[v];
        vector<Fp3> p_ka(size_t(sh_v.lanes) * T), p_kd(size_t(sh_v.lanes) * T);
        for (int k = 0; k < sh_v.lanes; ++k)
            for (int t = 0; t < T; ++t) {
                p_ka[k * T + t] = wx_v * kw.eq_lane[k] * mix_a[t];
                p_kd[k * T + t] = wy_v * kw.eq_lane[k] * mix_d[t];
            }
        par_for(T, [&](int t) {
            int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
            int rel_z0 = z_col_ring0 - out.r_u2_start;
            for (int lrow = 0; lrow < sh_v.m; ++lrow) {
                int j = lrow / sh_v.lanes, k = lrow % sh_v.lanes;
                Fp3 aw = kw.adj_w[j];
                if (aw == Fp3::zero()) continue;
                int grow = row_base_v + lrow;
                int b = grow >> 16, bt = b * T + t;
                int rb = grow >> 6, e = grow & 63;
                Fp3 fa = aw * p_ka[k * T + t], fd = aw * p_kd[k * T + t];
                u64 f6[6] = {fa.a, fa.b, fa.c, fd.a, fd.b, fd.c};
                for (int rep = 0; rep < 5; ++rep) {
                    u128 base_v8 = 0;
                    for (int c = 0; c < 6; ++c) {
                        u64 val = f6[c];
                        for (int m = 0; m < 7 && val != 0; ++m, val >>= 9)
                            base_v8 += u128(pw_dv8[rep][(c * (b_tot * T) + bt) * 21 + m]) * (val & 511ULL);
                    }
                    u64 bv = q36_reduce(base_v8);
                    u64 g7 = pw_dv8[rep][7];
                    for (int l = 0; l < 3; ++l) {
                        size_t didx = size_t(rel_z0 + rb * 3 + l) * 64 + e;
                        out.dense_w[rep][didx] = q36_add(out.dense_w[rep][didx], bv);
                        bv = q36_mul(bv, g7);
                    }
                }
            }
        });
    }

    // 3. `(V5)` on `Y`, `(V2)` Gram Symmetry across `N` nodes, & `(V6/V7)` `masks_ring0` + `G_0..G_{N-1}`:
    int g_ring0 = h0.r_u2_start + h0.r_u2_y;
    for (int rep = 0; rep < 5; ++rep) {
        for (int b = 0; b < b_tot; ++b)
            for (int a = 0; a < K; ++a) {
                u128 asum = 0;
                for (int t = 0; t < T; ++t)
                    asum += u128(sc.v5_bt[rep][b * T + t]) * q36_from_signed(folder.alpha[a * T + t]);
                u64 as_red = q36_reduce(asum);
                u64 neg_as = (as_red == 0) ? 0ULL : (Q36 - as_red);
                int y_base = h0.r_u2_start + ((a * b_tot + b) * 4) * 3;
                for (int rg = 0; rg < 4; ++rg)
                    for (int e = 0; e < 64; ++e)
                        add_p(rep, y_base + rg * 3, e, 3, q36_mul(neg_as, sc.v5_r[rep][rg * 64 + e]));
            }
        for (int v = 0; v < N; ++v) {
            u64 vm = sc.g_node_w[rep][v];
            int g_off = v * K * K;
            for (int a = 0; a < K; ++a)
                for (int b = a + 1; b < K; ++b) {
                    u64 w_ab = q36_mul(vm, q36_add(sc.g_sym[rep][a], sc.g_sym[rep][b]));
                    u64 neg_wab = (w_ab == 0) ? 0ULL : (Q36 - w_ab);
                    int idx1 = g_off + a * K + b, idx2 = g_off + b * K + a;
                    add_p(rep, g_ring0 + (idx1 / 64) * 5, idx1 % 64, 5, w_ab);
                    add_p(rep, g_ring0 + (idx2 / 64) * 5, idx2 % 64, 5, neg_wab);
                }
        }
    }

    int masks_ring0 = h0.r_u1_c;
    emit_fp3_6limbs_radix4(masks_ring0, 6, coeff_mp, 0, sc, add_s);
    emit_fp3_6limbs_radix4(masks_ring0, 12, coeff_mq, 3, sc, add_s);
    emit_fp3_6limbs_radix4(masks_ring0, 0, Fp3::one(), 6, sc, add_s);

    vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t) {
            Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
            A_ma[a] = A_ma[a] + fal * mix_a[t];
            A_md[a] = A_md[a] + fal * mix_d[t];
            A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
        }
    for (int v = 0; v < N; ++v)
        for (int a = 0; a < K; ++a)
            for (int b = 0; b < K; ++b) {
                Fp3 wg = A_ma[a] * A_md[b];
                if (a == b) wg = wg + A_mg[a];
                wg = wg * rho_v[v];
                u64 g3[3] = {wg.a, wg.b, wg.c};
                int flat = v * K * K + a * K + b;
                for (int l = 0; l < 5; ++l)
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 wt = q36_reduce(u128(p61_luts[6][rep].eval12(u128(g3[0]) * p85_u128[l])) +
                                            u128(p61_luts[7][rep].eval12(u128(g3[1]) * p85_u128[l])) +
                                            u128(p61_luts[8][rep].eval12(u128(g3[2]) * p85_u128[l])));
                        add_s(rep, g_ring0 + (flat / 64) * 5 + l, flat % 64, wt);
                    }
            }
}

inline K0_36 contract_dag_verifier_bridge(
    std::span<const DagNodePublic> nodes, const vector<int> &blk_off, int b_tot,
    int K, int T, int Rank, int bits_max, int bits_node,
    const PlanarHop0Layout &h0, const FullCodewordV4Adjoints &v4_adj_in,
    const V4FullRlcChallenges &v4_rlc, const SharedBlockBin1 &bin1_key,
    const Int8Folder &folder, const vector<KroneckerAdjointWeights> &kws,
    const vector<Fp3> &rho_v, std::span<const Fp3> mix_a, std::span<const Fp3> mix_d,
    Fp3 gamma_v6, std::span<const Fp3> r_s1, Fp3 r_top_zk, Fp3 coeff_mp, Fp3 coeff_mq,
    const SuccinctProofWire &proof, const ScalarBridgeChallenges &sc,
    int s0_r_col, const vector<K0_36> &eq_c, const vector<K0_36> &eq_r,
    const array<array<K0_36, 64>, 5> &eq_c64) {

    constexpr int N_EQS = V4FullRlcChallenges::N_EQS; // 12
    const int N = int(nodes.size());
    const int blind_rings = 2 * Rank, rf_rings_per_bt = (blind_rings * 256 / 64) * 6;
    const int rings_per_col = (b_tot * 65536) / 64;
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

    // 1. Carry-ring self-weights + batched 64-element ring contractions of `D_C, D_Z_v4, D_R_v4, D_Z_v8`:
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
        vector<i128> neg_asum(size_t(N_EQS) * b_tot * K, 0);
        for (int eq = 0; eq < N_EQS; ++eq)
            for (int b = 0; b < b_tot; ++b)
                for (int a = 0; a < K; ++a) {
                    i128 asum = 0;
                    for (int t = 0; t < T; ++t)
                        asum -= i128(v4_rlc.bt_w[eq][b * T + t]) * i128(folder.alpha[a * T + t]);
                    neg_asum[(eq * b_tot + b) * K + a] = asum;
                }
        auto contract_all_v4_ties = [&](int base_ring0, int n_ints, auto &&eq_and_coeff_fn) {
            const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
            int n_grps = (n_ints + 63) / 64;
            for (int gb = 0; gb < n_grps; ++gb) {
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
                    total = total + ring_wt(r0 + l) * in_l;
                }
            }
        };
        contract_all_v4_ties(h0.r_dz4_start, N_EQS * b_tot * T * 12, [&](int idx) -> std::pair<int, i128> {
            int lm = idx % 12, q = idx / 12;
            int bt = q % (b_tot * T), eq = q / (b_tot * T);
            int l = lm / 4, m = lm % 4;
            return {eq, i128(v4_rlc.bt_w[eq][bt]) * p85_s[l] * (i128(1) << (9 * m))};
        });
        contract_all_v4_ties(h0.r_dr4_start, N_EQS * b_tot * T * 24, [&](int idx) -> std::pair<int, i128> {
            int lm = idx % 24, q = idx / 24;
            int bt = q % (b_tot * T), eq = q / (b_tot * T);
            int l = lm / 4, m = lm % 4;
            return {eq, i128(v4_rlc.bt_w[eq][bt]) * p85_s[l] * (i128(1) << (9 * m))};
        });
        contract_all_v4_ties(h0.r_dc_start, N_EQS * b_tot * K * 5, [&](int idx) -> std::pair<int, i128> {
            int l = idx % 5, q = idx / 5;
            int bk = q % (b_tot * K), eq = q / (b_tot * K);
            return {eq, neg_asum[eq * (b_tot * K) + bk] * p85_s[l]};
        });
    }

    Fp3 scale_data = Fp3::one() - r_top_zk;
    auto eq_node = build_eq_fp3(std::span<const Fp3>(r_s1.data() + bits_max, bits_node));
    vector<Fp3> wn_v(N, Fp3::zero());
    Fp3 pub_x_sum = Fp3::zero(), pub_y_sum = Fp3::zero();
    for (int v = 0; v < N; ++v) {
        const auto &sh_v = nodes[v].stmt.shape;
        Fp3 zero_hi = Fp3::one();
        for (int i = sh_v.bits; i < bits_max; ++i)
            zero_hi = zero_hi * (Fp3::one() - r_s1[i]);
        wn_v[v] = scale_data * eq_node[v] * zero_hi;
        pub_x_sum = pub_x_sum + wn_v[v] * rho_v[v] * (kws[v].pub_in_term_a - kws[v].expected_out_a);
        pub_y_sum = pub_y_sum + wn_v[v] * (kws[v].pub_in_term_d - kws[v].expected_out_d -
                                           gamma_v6 * kws[v].active_gate_sum);
    }
    Fp3 rx = proof.stage1_end.x - pub_x_sum, ry = proof.stage1_end.y - pub_y_sum;
    u64 p61_rhs_vals[9] = {
        rx.a, rx.b, rx.c, ry.a, ry.b, ry.c,
        proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c,
    };
    array<array<Radix4ByteLut, 5>, 9> p61_luts;
    for (int eq = 0; eq < 9; ++eq) {
        array<array<u64, 60>, 5> lw5;
        for (int rep = 0; rep < 5; ++rep) {
            lw5[rep] = sc.p61_limb_w[rep][eq];
            p61_luts[eq][rep].init(sc.p61_limb_w[rep][eq]);
        }
        emit_radix4_carry_ring_weights(h0.r_p61_carries_start + eq * 5, PRIME61, p61_rhs_vals[eq],
                                       lw5, p85_6, dummy_rhs, add_s_ver);
    }
    {
        const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
        int n_ints = 6 * b_tot * T * 21;
        int n_grps = (n_ints + 63) / 64;
        for (int gb = 0; gb < n_grps; ++gb) {
            int r0 = h0.r_dv8_start + gb * 5;
            u128 acc_l[5][8] = {};
            int e_end = std::min(64, n_ints - gb * 64);
            for (int e = 0; e < e_end; ++e) {
                int idx = gb * 64 + e;
                int lm = idx % 21, c = idx / (b_tot * T * 21);
                int l = lm / 7, m = lm % 7;
                u128 c_abs = u128(p85[l]) << (9 * m);
                const auto &luts5 = p61_luts[c];
                for (int pl = 0; pl < 5; ++pl) {
                    u128 cp = c_abs * p85[pl];
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 w = luts5[rep].eval12(cp);
                        const u64 *ec = eq_c64[rep][e].c.data();
                        for (int d = 0; d < 8; ++d) acc_l[pl][d] += u128(ec[d]) * w;
                    }
                }
            }
            for (int pl = 0; pl < 5; ++pl) {
                K0_36 in_l;
                for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[pl][d]);
                total = total + ring_wt(r0 + pl) * in_l;
            }
        }
    }

    // 2. Subtract `-D_C, -D_Z_v4, -D_R_v4, -D_Z_v8`:
    array<BlockPowers36, 5> pw_dc, pw_dz4, pw_dr4, pw_dv8;
    for (int rep = 0; rep < 5; ++rep) {
        fill_pow_table_q36(sc.g_dc[rep], N_EQS * b_tot * K * 5, pw_dc[rep]);
        fill_pow_table_q36(sc.g_dz4[rep], N_EQS * b_tot * T * 12, pw_dz4[rep]);
        fill_pow_table_q36(sc.g_dr4[rep], N_EQS * b_tot * T * 24, pw_dr4[rep]);
        fill_pow_table_q36(sc.g_dv8[rep], 6 * b_tot * T * 21, pw_dv8[rep]);
    }
    auto sub_d_array = [&](int r_start, int n_ints, const auto &pw) {
        int n_grps = (n_ints + 63) / 64;
        for (int gb = 0; gb < n_grps; ++gb) {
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
            total = total + rg5 * in_k;
        }
    };
    sub_d_array(h0.r_dc_start, N_EQS * b_tot * K * 5, pw_dc);
    sub_d_array(h0.r_dz4_start, N_EQS * b_tot * T * 12, pw_dz4);
    sub_d_array(h0.r_dr4_start, N_EQS * b_tot * T * 24, pw_dr4);
    sub_d_array(h0.r_dv8_start, 6 * b_tot * T * 21, pw_dv8);

    total = total + contract_dc_verifier(b_tot * K, h0, v4_rlc, pw_dc, eq_c64, ring_wt);

    // 4. Kronecker-Factored `Z` (`(V5)` + `D_Z_v4`), `R_fold` (`D_R_v4`), & `Y` (`(V5)`):
    {
        array<vector<K0_36>, 5> Ka_rb, Kj_rb, Kb_rg;
        array<array<K0_36, 4>, 5> Ky_rg;
        for (int rep = 0; rep < 5; ++rep) {
            u64 g = sc.g_dz4[rep], g2 = q36_mul(g, g), g3 = q36_mul(g2, g);
            u64 g_eq_step = pw_dz4[rep][12 * b_tot * T];
            u64 g_eq[N_EQS];
            g_eq[0] = 1ULL;
            for (int eq = 1; eq < N_EQS; ++eq) g_eq[eq] = q36_mul(g_eq[eq - 1], g_eq_step);

            Ka_rb[rep].assign(1024, K0_36::zero());
            Kj_rb[rep].assign(1024, K0_36::zero());
            for (int rb = 0; rb < 1024; ++rb) {
                u128 aa8[8] = {}, aj8[8] = {};
                for (int e = 0; e < 64; ++e) {
                    int idx = rb * 64 + e;
                    u128 s = 0;
                    for (int eq = 0; eq < N_EQS; ++eq) {
                        u32 v = adj.a_adj[eq][idx];
                        u64 am = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * g +
                                            u128((v >> 18) & 511u) * g2 + u128(v >> 27) * g3);
                        s += u128(g_eq[eq]) * am;
                    }
                    u64 a_st = q36_reduce(s), j_st = adj.j_adj[rep][idx];
                    const u64 *ec = eq_c64[rep][e].c.data();
                    for (int d = 0; d < 8; ++d) {
                        aa8[d] += u128(ec[d]) * a_st;
                        aj8[d] += u128(ec[d]) * j_st;
                    }
                }
                for (int d = 0; d < 8; ++d) {
                    Ka_rb[rep][rb].c[d] = q36_reduce(aa8[d]);
                    Kj_rb[rep][rb].c[d] = q36_reduce(aj8[d]);
                }
            }

            u64 gr = sc.g_dr4[rep], gr2 = q36_mul(gr, gr), gr3 = q36_mul(gr2, gr);
            u64 gr_eq_step = pw_dr4[rep][24 * b_tot * T];
            u64 gr_eq[N_EQS];
            gr_eq[0] = 1ULL;
            for (int eq = 1; eq < N_EQS; ++eq) gr_eq[eq] = q36_mul(gr_eq[eq - 1], gr_eq_step);

            Kb_rg[rep].assign(blind_rings * 4, K0_36::zero());
            for (int rg = 0; rg < blind_rings * 4; ++rg) {
                u128 ab8[8] = {};
                for (int e = 0; e < 64; ++e) {
                    int idx = rg * 64 + e;
                    u128 s = 0;
                    for (int eq = 0; eq < N_EQS; ++eq) {
                        u32 v = adj.b_adj[eq][idx];
                        u64 bm = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * gr +
                                            u128((v >> 18) & 511u) * gr2 + u128(v >> 27) * gr3);
                        s += u128(gr_eq[eq]) * bm;
                    }
                    u64 b_st = q36_reduce(s);
                    const u64 *ec = eq_c64[rep][e].c.data();
                    for (int d = 0; d < 8; ++d) ab8[d] += u128(ec[d]) * b_st;
                }
                for (int d = 0; d < 8; ++d) Kb_rg[rep][rg].c[d] = q36_reduce(ab8[d]);
            }

            for (int rg = 0; rg < 4; ++rg) {
                K0_36 sy = K0_36::zero();
                for (int e = 0; e < 64; ++e)
                    sy = sy + eq_c64[rep][e].scale(sc.v5_r[rep][rg * 64 + e]);
                Ky_rg[rep][rg] = sy;
            }
        }

        for (int b = 0; b < b_tot; ++b)
            for (int t = 0; t < T; ++t) {
                int bt = b * T + t;
                int z_base = h0.r_z_start + (t * rings_per_col + b * 1024) * 3;
                for (int rb = 0; rb < 1024; ++rb) {
                    K0_36 rw[3] = {ring_wt(z_base + rb * 3 + 0), ring_wt(z_base + rb * 3 + 1),
                                   ring_wt(z_base + rb * 3 + 2)};
                    K0_36 rg3 = rw[0] + rw[1].scale(85ULL) + rw[2].scale(7225ULL);
                    for (int rep = 0; rep < 5; ++rep) {
                        K0_36 rz4 = rw[0].scale(pw_dz4[rep][bt * 12 + 0]) +
                                    rw[1].scale(pw_dz4[rep][bt * 12 + 4]) +
                                    rw[2].scale(pw_dz4[rep][bt * 12 + 8]);
                        total = total + rg3 * Kj_rb[rep][rb].scale(sc.v5_bt[rep][bt]) +
                                rz4 * Ka_rb[rep][rb];
                    }
                }

                int rf_base = h0.r_rfold_start + bt * rf_rings_per_bt;
                for (int rg = 0; rg < blind_rings * 4; ++rg) {
                    K0_36 rw6[6];
                    for (int l = 0; l < 6; ++l) rw6[l] = ring_wt(rf_base + rg * 6 + l);
                    for (int rep = 0; rep < 5; ++rep) {
                        K0_36 rr4 = K0_36::zero();
                        for (int l = 0; l < 6; ++l)
                            rr4 = rr4 + rw6[l].scale(pw_dr4[rep][bt * 24 + l * 4]);
                        total = total + rr4 * Kb_rg[rep][rg];
                    }
                }
            }

        for (int b = 0; b < b_tot; ++b)
            for (int a = 0; a < K; ++a) {
                u64 v5_neg_as[5] = {};
                for (int rep = 0; rep < 5; ++rep) {
                    u128 s5 = 0;
                    for (int t = 0; t < T; ++t)
                        s5 += u128(sc.v5_bt[rep][b * T + t]) * q36_from_signed(folder.alpha[a * T + t]);
                    u64 r5 = q36_reduce(s5);
                    v5_neg_as[rep] = (r5 == 0) ? 0ULL : (Q36 - r5);
                }
                int y_base = h0.r_u2_start + ((a * b_tot + b) * 4) * 3;
                for (int rg = 0; rg < 4; ++rg) {
                    K0_36 rg3 = rg_eval(y_base + rg * 3, 3);
                    for (int rep = 0; rep < 5; ++rep)
                        total = total + rg3 * Ky_rg[rep][rg].scale(v5_neg_as[rep]);
                }
            }
    }

    // 5. `D_Z_v8` on per-node `Z` + `(V2)/(V6/V7)` on `G_0..G_{N-1}` & `masks`:
    for (int v = 0; v < N; ++v) {
        const auto &sh_v = nodes[v].stmt.shape;
        const auto &kw = kws[v];
        Fp3 wx_v = wn_v[v] * rho_v[v], wy_v = wn_v[v];
        vector<Fp3> p_ka(size_t(sh_v.lanes) * T), p_kd(size_t(sh_v.lanes) * T);
        for (int k = 0; k < sh_v.lanes; ++k)
            for (int t = 0; t < T; ++t) {
                p_ka[k * T + t] = wx_v * kw.eq_lane[k] * mix_a[t];
                p_kd[k * T + t] = wy_v * kw.eq_lane[k] * mix_d[t];
            }
        vector<K0_36> v8_parts(T, K0_36::zero());
        par_for(T, [&](int t) {
            K0_36 loc = K0_36::zero();
            int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
            for (int j = 0; j < sh_v.n; ++j) {
                Fp3 aw = kw.adj_w[j];
                if (aw == Fp3::zero()) continue;
                for (int w = 0; w < sh_v.words; ++w) {
                    int local_rb = j * sh_v.words + w;
                    int b = blk_off[v] + ((local_rb * 64) >> 16);
                    int bt = b * T + t;
                    int rb = blk_off[v] * 1024 + local_rb;
                    u128 acc8[5][8] = {};
                    for (int e = 0; e < 64; ++e) {
                        int k = w * 64 + e;
                        Fp3 fa = aw * p_ka[k * T + t], fd = aw * p_kd[k * T + t];
                        u64 f6[6] = {fa.a, fa.b, fa.c, fd.a, fd.b, fd.c};
                        for (int rep = 0; rep < 5; ++rep) {
                            u128 ws = 0;
                            for (int c = 0; c < 6; ++c) {
                                u64 val = f6[c];
                                for (int m = 0; m < 7 && val != 0; ++m, val >>= 9)
                                    ws += u128(pw_dv8[rep][(c * (b_tot * T) + bt) * 21 + m]) * (val & 511ULL);
                            }
                            u64 wt = q36_reduce(ws);
                            const u64 *ec = eq_c64[rep][e].c.data();
                            for (int d = 0; d < 8; ++d) acc8[rep][d] += u128(ec[d]) * wt;
                        }
                    }
                    K0_36 rw[3] = {ring_wt(z_col_ring0 + rb * 3 + 0),
                                   ring_wt(z_col_ring0 + rb * 3 + 1),
                                   ring_wt(z_col_ring0 + rb * 3 + 2)};
                    for (int rep = 0; rep < 5; ++rep) {
                        K0_36 base_k;
                        for (int d = 0; d < 8; ++d) base_k.c[d] = q36_reduce(acc8[rep][d]);
                        u64 g7 = pw_dv8[rep][7], g14 = pw_dv8[rep][14];
                        K0_36 r_comb = rw[0] + rw[1].scale(g7) + rw[2].scale(g14);
                        loc = loc + r_comb * base_k;
                    }
                }
            }
            v8_parts[t] = loc;
        });
        for (const auto &pt : v8_parts)
            total = total + pt;
    }

    int masks_ring0 = h0.r_u1_c;
    int g_ring0 = h0.r_u2_start + h0.r_u2_y;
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
    int n_g_rings = (N * K * K) / 64;
    for (int gb = 0; gb < n_g_rings; ++gb) {
        u128 acc_l[5][8] = {};
        for (int e = 0; e < 64; ++e) {
            int flat = gb * 64 + e;
            int v = flat / (K * K), rem = flat % (K * K);
            int a = rem / K, b = rem % K;
            Fp3 wg = A_ma[a] * A_md[b];
            if (a == b) wg = wg + A_mg[a];
            wg = wg * rho_v[v];
            u64 g3[3] = {wg.a, wg.b, wg.c};
            u32 v_idx = u32(v);
            for (int l = 0; l < 5; ++l)
                for (int rep = 0; rep < 5; ++rep) {
                    u64 wt = q36_reduce(u128(p61_luts[6][rep].eval12(u128(g3[0]) * p85_u128[l])) +
                                        u128(p61_luts[7][rep].eval12(u128(g3[1]) * p85_u128[l])) +
                                        u128(p61_luts[8][rep].eval12(u128(g3[2]) * p85_u128[l])));
                    u64 vm = sc.g_node_w[rep][v_idx];
                    if (a < b) {
                        u64 ws = q36_mul(vm, q36_add(sc.g_sym[rep][a], sc.g_sym[rep][b]));
                        wt = q36_add(wt, q36_mul(ws, p85_6[l]));
                    } else if (a > b) {
                        u64 ws = q36_mul(vm, q36_add(sc.g_sym[rep][b], sc.g_sym[rep][a]));
                        wt = q36_sub(wt, q36_mul(ws, p85_6[l]));
                    }
                    const u64 *ec = eq_c64[rep][e].c.data();
                    for (int d = 0; d < 8; ++d) acc_l[l][d] += u128(ec[d]) * wt;
                }
        }
        for (int l = 0; l < 5; ++l) {
            K0_36 in_l;
            for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[l][d]);
            total = total + ring_wt(g_ring0 + gb * 5 + l) * in_l;
        }
    }

    return total;
}

struct HeterogeneousDagProver {
    int K = 256;
    int T = 18;
    int Rank = 7;
    bool use_metal = false;
    SharedBlockB4Key b4_key;
    SharedBlockBin1 bin1_key;

    explicit HeterogeneousDagProver(int arity_k = 256, bool metal = false)
        : K(arity_k), T(arity_k <= 64 ? 17 : arity_k <= 256 ? 18 : 19),
          Rank(arity_k <= 256 ? 7 : 8), use_metal(metal),
          b4_key(Rank, metal), bin1_key(metal) {}

    SuccinctProofWire prove(std::span<const DagNodePublic> nodes,
                            std::span<const WitnessInputs> witnesses,
                            std::span<const DagEdgeTie> edges,
                            const array<u8, 32> &zk_seed = os_urandom_32(),
                            StageTimings *timings_out = nullptr) {
        SPLIFF_CHECK(witnesses.size() == nodes.size());
        const char *verr = validate_dag_nodes_and_edges(nodes, edges, K);
        if (verr != nullptr)
            throw std::runtime_error(string("HeterogeneousDagProver invalid DAG: ") + verr);

        const int N = int(nodes.size());
        const bool cpu = !use_metal;
        const int cw = 512 * Rank, cw64 = cw / 64, blind_rings = b4_key.blind_rings;

        vector<int> blk_off(N, 0);
        int b_tot = 0, bits_max = 1;
        u32 total_inst_sum = 0;
        for (int v = 0; v < N; ++v) {
            blk_off[v] = b_tot;
            b_tot += nodes[v].stmt.shape.B_blks;
            bits_max = std::max(bits_max, nodes[v].stmt.shape.bits);
            total_inst_sum += u32(nodes[v].stmt.shape.total_instances);
        }
        int bits_node = int(std::bit_width(unsigned(std::max(1, N - 1))));
        int s1_base_bits = bits_max + bits_node;
        int n_s1_rounds = s1_base_bits + 1;
        SPLIFF_CHECK(n_s1_rounds <= PlanarLibraBankLayout::MAX_S1_VARS);

        int m_padded_tot = b_tot * 65536;
        PlanarHop0Layout h0(Rank, K, T, b_tot, 256, m_padded_tot, N * K * K);
        OuterCascadeSpec spec = make_planar_cascade_spec(h0, K);
        OuterPublicKeys pk(spec.steps.size());
        auto vk_root = compute_dag_vk_root(nodes, edges, K);

        StageTimings tm{};
        double t_all = now_ms(), t0 = t_all;
        auto lap = [&](double &acc) {
            double now = now_ms();
            acc += now - t0;
            t0 = now;
        };

        SuccinctProofWire proof;
        proof.arm_mode = 2;
        proof.arity_k = u16(K);
        proof.total_instances = total_inst_sum;
        proof.cone_sha256 = vk_root;

        // 1. Trace every node from `(nodes[v].stmt, witnesses[v])`:
        size_t words32_tot_col = size_t(m_padded_tot) / 32;
        SharedBuf<u32> w_pool(size_t(K) * words32_tot_col, use_metal);
        std::fill_n(w_pool.p, size_t(K) * words32_tot_col, 0u);
        vector<SharedBuf<u32>> v_nodes;
        v_nodes.reserve(N);
        for (int v = 0; v < N; ++v) {
            const auto &sh_v = nodes[v].stmt.shape;
            size_t w32_v = size_t(sh_v.m_padded) / 32;
            SharedBuf<u32> w_v(size_t(K) * w32_v, false);
            v_nodes.emplace_back(size_t(K) * w32_v, use_metal);
            trace_cone_with_witness(nodes[v].cone, nodes[v].stmt, witnesses[v], w_v.p, v_nodes[v].p);
            size_t off_w32 = size_t(blk_off[v]) * (65536 / 32);
            par_for(K, [&](int a) {
                std::copy_n(w_v.p + size_t(a) * w32_v, w32_v,
                            w_pool.p + size_t(a) * words32_tot_col + off_w32);
            });
        }
        lap(tm.trace_ms);

        int tot_blocks = K * b_tot;
        SharedBuf<u32> c_blocks(size_t(tot_blocks) * cw, use_metal);
        SharedBuf<u32> wt_scratch(size_t(256 * 8) * tot_blocks, use_metal);
#ifdef SPLIFF_ENABLE_METAL
        // Co-Shard 1: Launch 38-Core Metal 4 GPU `B4 commit` asynchronously while CPU/AMX computes `u_libra` + CDT-7 `r_mlwe`!
        id<MTLCommandBuffer> cb_b4_pre = nil;
        if (!cpu)
            cb_b4_pre = b4_key.commit_blocks_async(w_pool, tot_blocks, c_blocks, wt_scratch);
#endif

        // 2. Pre-sample & commit `u_libra`:
        LibraMaskFp3 libra_s1(n_s1_rounds, zk_seed, 2);
        vector<LibraMaskK0> libras_k0(spec.steps.size());
        for (size_t st = 0; st < spec.steps.size(); ++st) {
            const auto &sp = spec.steps[st];
            int nv = 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                     int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
            libras_k0[st] = LibraMaskK0(nv, zk_seed, int(100 + st));
        }

        vector<i8> ulibra_planar(size_t(PlanarLibraBankLayout::TOTAL_BANK_RINGS) * 64, 0);
        vector<i64> s1_coeff_limbs(768, 0LL);
        for (int v = 0; v < n_s1_rounds; ++v)
            for (int deg = 0; deg <= 2; ++deg)
                split_fp3_6limbs(libra_s1.coeffs[v][deg], &s1_coeff_limbs[(v * 4 + deg) * 6]);
        for (int blk = 0; blk < 12; ++blk)
            pack_ring_planar_i64(&s1_coeff_limbs[blk * 64], 5, &ulibra_planar[size_t(blk * 5) * 64]);
        PlanarLibraBankLayout::pack_masks(libras_k0, ulibra_planar);
        {
            Hash hul(PC_WIRE_PREFIX "/ulibra_lhl/v3");
            hul.bytes(zk_seed.data(), 32);
            vector<u32> rnd(PlanarLibraBankLayout::R_ULIB_LHL * 64);
            hul.get(rnd.data(), rnd.size() * sizeof(u32), 0);
            int bl0 = PlanarLibraBankLayout::OFF_ULIB_BLIND;
            for (size_t j = 0; j < rnd.size(); ++j)
                ulibra_planar[size_t(bl0) * 64 + j] = i8(int(rnd[j] % 85) - 42);
            pack_otp_7coords_planar(hul, &ulibra_planar[size_t(PlanarLibraBankLayout::OFF_ULIB_OTP) * 64]);
            vector<u64> ul_v;
            pk.root_ulibra.commit_cols_fast_slots(ulibra_planar.data(),
                                                  size_t(PlanarLibraBankLayout::U_LIBRA_RINGS) * 64, 1,
                                                  PlanarLibraBankLayout::U_LIBRA_RINGS, 10, ul_v);
            std::copy_n(ul_v.begin(), 10 * 64, proof.u_libra.begin());
        }

        Fp3 mask_P, mask_Q;
        {
            Hash hmp(PC_WIRE_PREFIX "/s1_term_masks/v3");
            hmp.bytes(zk_seed.data(), 32);
            SampleFp3 smp(hmp);
            mask_P = smp.field();
            mask_Q = smp.field();
        }
        i64 u1_masks_64[64] = {};
        split_fp3_6limbs(libra_s1.hypercube_sum(), &u1_masks_64[0]);
        split_fp3_6limbs(mask_P, &u1_masks_64[6]);
        split_fp3_6limbs(mask_Q, &u1_masks_64[12]);

        // 3. Universal shared-block B4 commitment + rectangular `Rank x (2*Rank)` MLWE blinding -> 2-tier `u_1`!
        vector<i32> r_mlwe(size_t(tot_blocks) * blind_rings * 256);
        {
            Hash hm(PC_WIRE_PREFIX "/s1_mlwe_seed/v3");
            hm.bytes(zk_seed.data(), 32);
            CdtGaussianSampler cdt_s1(hm.digest());
            vector<i64> tmp_g(r_mlwe.size());
            cdt_s1.fill_gaussian(tmp_g.data(), tmp_g.size(), 7);
            for (size_t i = 0; i < r_mlwe.size(); ++i)
                r_mlwe[i] = i32(tmp_g[i]);
        }
#ifdef SPLIFF_ENABLE_METAL
        if (cb_b4_pre != nil) {
            [cb_b4_pre waitUntilCompleted];
            SPLIFF_CHECK(cb_b4_pre.status == MTLCommandBufferStatusCompleted);
        } else
#endif
        {
            b4_key.commit_blocks(w_pool, tot_blocks, c_blocks, cpu, wt_scratch);
        }
        par_for(tot_blocks, [&](int ab) {
            b4_key.add_mlwe_blinding(&r_mlwe[size_t(ab) * blind_rings * 256],
                                     &c_blocks[size_t(ab) * cw]);
        });

        vector<i8> w0_planar(size_t(h0.total_rings) * 64, 0);
        par_for(b_tot * K, [&](int bk) {
            int b = bk / K, a = bk % K;
            const u32 *c_src = &c_blocks[size_t(a * b_tot + b) * cw];
            for (int cg = 0; cg < cw64; ++cg) {
                i64 vals[64];
                for (int e = 0; e < 64; ++e)
                    vals[e] = i64(c_src[cg * 64 + e]);
                int dst_ring = ((b * K + a) * cw64 + cg) * 5;
                pack_ring_planar_i64(vals, 5, &w0_planar[size_t(dst_ring) * 64]);
            }
        });
        pack_ring_planar_i64(u1_masks_64, 5, &w0_planar[size_t(h0.r_u1_c) * 64]);
        commit_two_tier_planar(pk.root_u1_blk, pk.root_u1, 0, h0.r_u1_raw, h0.n_u1_blks,
                               h0.r_u1_mid, h0.r_u1_top_tot, PC_WIRE_PREFIX "/u1_lhl/v3",
                               zk_seed, w0_planar, proof.u1_pre_j);
        lap(tm.commit_ms);

        // 4. Bind DAG transcript, expand `bin1_key`, project `Y_pool`, compute `G_0..G_{N-1}` -> `u_2`:
        Hash tr_h(PC_WIRE_PREFIX "/spliff/zk_dag_succinct/v3");
        Hash j_seed = bind_dag_u1_transcript(tr_h, vk_root, K, Rank, T, b_tot, nodes, edges,
                                             proof.u1_pre_j, proof.u_libra);
        bin1_key.expand(j_seed);

        int g_ring0 = h0.r_u2_start + h0.r_u2_y;
        vector<i64> g_flat(size_t(h0.r_u2_g / 5) * 64, 0LL);
        vector<SharedBuf<u32>> grams;
        grams.reserve(N);
        for (int v = 0; v < N; ++v)
            grams.emplace_back(size_t(K) * K, use_metal);
#ifdef SPLIFF_ENABLE_METAL
        // Co-Shard 2: Submit all `N` nodes' `gram_popcnt` to the 38-core Metal 4 GPU while
        // Apple AMX (`cblas_sgemm`) concurrently projects `Y_pool = J_blk * W_pool`!
        vector<id<MTLCommandBuffer>> cb_grams;
        if (!cpu && has_apple_amx()) {
            cb_grams.resize(N, nil);
            for (int v = 0; v < N; ++v)
                cb_grams[v] = compute_gram_async(v_nodes[v], nodes[v].stmt.shape.m_padded, K, grams[v]);
        }
#endif
        SharedBuf<i32> y_blocks(size_t(tot_blocks) * 256, use_metal);
#ifdef SPLIFF_ENABLE_METAL
        if (!cb_grams.empty())
            bin1_key.project_blocks_amx(w_pool, tot_blocks, y_blocks);
        else
#endif
            bin1_key.project_blocks(w_pool, tot_blocks, y_blocks, cpu);
        par_for(K * b_tot, [&](int ab) {
            const i32 *ys = &y_blocks[size_t(ab) * 256];
            int y_base = h0.r_u2_start + (ab * 4) * 3;
            for (int rg = 0; rg < 4; ++rg) {
                i64 vals[64];
                for (int e = 0; e < 64; ++e)
                    vals[e] = ys[rg * 64 + e];
                pack_ring_planar_i64(vals, 3, &w0_planar[size_t(y_base + rg * 3) * 64]);
            }
        });
        lap(tm.proj_ms);

#ifdef SPLIFF_ENABLE_METAL
        if (!cb_grams.empty()) {
            for (int v = 0; v < N; ++v) {
                [cb_grams[v] waitUntilCompleted];
                SPLIFF_CHECK(cb_grams[v].status == MTLCommandBufferStatusCompleted);
                finalize_gram_symmetric(K, grams[v]);
                for (int i = 0; i < K * K; ++i)
                    g_flat[v * K * K + i] = i64(grams[v][i]);
            }
        } else
#endif
        {
            for (int v = 0; v < N; ++v) {
                compute_gram(v_nodes[v], nodes[v].stmt.shape.m_padded, K, grams[v], cpu);
                for (int i = 0; i < K * K; ++i)
                    g_flat[v * K * K + i] = i64(grams[v][i]);
            }
        }
        {
            int n_g_blocks64 = h0.r_u2_g / 5;
            for (int gb = 0; gb < n_g_blocks64; ++gb)
                pack_ring_planar_i64(&g_flat[gb * 64], 5, &w0_planar[size_t(g_ring0 + gb * 5) * 64]);
            Hash hu2(PC_WIRE_PREFIX "/u2_lhl/v3");
            hu2.bytes(zk_seed.data(), 32);
            vector<u32> rnd(PlanarHop0Layout::R_ROOT_BLIND * 64);
            hu2.get(rnd.data(), rnd.size() * sizeof(u32), 0);
            int bl_start = h0.r_u2_start + h0.r_u2_y + h0.r_u2_g;
            for (size_t j = 0; j < rnd.size(); ++j)
                w0_planar[size_t(bl_start) * 64 + j] = i8(int(rnd[j] % 85) - 42);
            pack_otp_7coords_planar(hu2, &w0_planar[size_t(bl_start + PlanarHop0Layout::R_ROOT_BLIND) * 64]);

            vector<u64> u2_v;
            pk.root_u2.commit_cols_fast_slots(&w0_planar[size_t(h0.r_u2_start) * 64],
                                              size_t(h0.r_u2_tot) * 64, 1, h0.r_u2_tot, 6, u2_v);
            std::copy_n(u2_v.begin(), 6 * 64, proof.u2_post_j.begin());
        }
        lap(tm.gram_ms);

        // 5. Sample shared `Alpha`, fold `w_pool -> z_pool` and each node's `v_nodes[v]`:
        tr_h.bytes(proof.u2_post_j.data(), sizeof(proof.u2_post_j));
        tr_h.put(u32(0x44414741u)); // "DAGA"
        Int8Folder folder(K, T, m_padded_tot, use_metal);
        folder.sample(tr_h);

        SharedBuf<i32> z_pool(size_t(m_padded_tot) * T, use_metal);
        vector<SharedBuf<i32>> v_folded_nodes;
        v_folded_nodes.reserve(N);
        for (int v = 0; v < N; ++v)
            v_folded_nodes.emplace_back(size_t(nodes[v].stmt.shape.m_padded) * T, use_metal);
#ifdef SPLIFF_ENABLE_METAL
        // Co-Shard 3: Submit all `N` nodes' `v_nodes[v]` folds to the 38-core Metal 4 GPU while
        // Apple AMX (`cblas_sgemm`) concurrently folds `w_pool -> z_pool`!
        if (!cpu && has_apple_amx()) {
            vector<id<MTLCommandBuffer>> cb_vfs(N, nil);
            for (int v = 0; v < N; ++v)
                cb_vfs[v] = folder.fold_bits_async(v_nodes[v], v_folded_nodes[v],
                                                   nodes[v].stmt.shape.m_padded);
            folder.fold_amx(w_pool.p, z_pool.p, m_padded_tot);
            for (int v = 0; v < N; ++v) {
                [cb_vfs[v] waitUntilCompleted];
                SPLIFF_CHECK(cb_vfs[v].status == MTLCommandBufferStatusCompleted);
            }
        } else
#endif
        {
            folder.fold_bits(w_pool, z_pool, m_padded_tot, cpu);
            for (int v = 0; v < N; ++v)
                folder.fold_bits(v_nodes[v], v_folded_nodes[v], nodes[v].stmt.shape.m_padded, cpu);
        }
        lap(tm.fold_ms);

        // 6. Stage-1 sumcheck across all `N` nodes:
        tr_h.put(u32(0x4441474du)); // "DAGM"
        SampleFp3 smp_m(tr_h);
        vector<Fp3> mix_a(T), mix_d(T);
        for (int t = 0; t < T; ++t) mix_a[t] = smp_m.field();
        for (int t = 0; t < T; ++t) mix_d[t] = smp_m.field();
        Fp3 gamma_v6 = smp_m.field();
        Fp3 rho_base = smp_m.field();
        vector<Fp3> rho_v(N, Fp3::one());
        for (int v = 1; v < N; ++v) rho_v[v] = rho_v[v - 1] * rho_base;
        vector<vector<Fp3>> gamma_outs(N), gamma_ties(N);
        for (int v = 0; v < N; ++v) {
            gamma_outs[v].resize(nodes[v].stmt.shape.outputs);
            gamma_ties[v].resize(nodes[v].stmt.shape.pub_ties);
            for (auto &x : gamma_outs[v]) x = smp_m.field();
            for (auto &x : gamma_ties[v]) x = smp_m.field();
        }

        vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
        for (int a = 0; a < K; ++a)
            for (int t = 0; t < T; ++t) {
                Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
                A_ma[a] = A_ma[a] + fal * mix_a[t];
                A_md[a] = A_md[a] + fal * mix_d[t];
                A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
            }
        Fp3 raw_s1_claim = Fp3::zero();
        for (int v = 0; v < N; ++v) {
            Fp3 node_c = Fp3::zero();
            for (int a = 0; a < K; ++a)
                for (int b = 0; b < K; ++b) {
                    Fp3 wg = A_ma[a] * A_md[b];
                    if (a == b) wg = wg + A_mg[a];
                    node_c = node_c + wg * Fp3::from(i64(grams[v][a * K + b]));
                }
            raw_s1_claim = raw_s1_claim + rho_v[v] * node_c;
        }
        proof.stage1_masked_claim = raw_s1_claim + libra_s1.hypercube_sum();
        tr_h.put(proof.stage1_masked_claim);

        size_t M_slot = 1ULL << bits_max;
        size_t base_pow2 = 1ULL << s1_base_bits;
        SharedBuf<PairFp3> d_tab_a(base_pow2, use_metal);
        SharedBuf<PairFp3> d_tab_b(base_pow2 >> 1, use_metal);
        std::fill_n(d_tab_a.p, base_pow2, PairFp3{Fp3::zero(), Fp3::zero()});

        for (int v = 0; v < N; ++v) {
            int m_v = nodes[v].stmt.shape.m;
            const i32 *vf_v = v_folded_nodes[v].p;
            Fp3 rv = rho_v[v];
            size_t slot_off = size_t(v) * M_slot;
            par_for((m_v + 4095) / 4096, [&](int blk) {
                int b0 = blk * 4096, b1 = std::min(m_v, b0 + 4096);
                for (int j = b0; j < b1; ++j) {
                    const i32 *vf = &vf_v[size_t(j) * T];
                    DotFp3 da, dd;
                    for (int t = 0; t < T; ++t) {
                        da.add(mix_a[t], vf[t]);
                        dd.add(mix_d[t], vf[t]);
                    }
                    d_tab_a[slot_off + j] = {rv * da.sum(), dd.sum() - gamma_v6};
                }
            });
        }

        vector<Fp3> r_s1(n_s1_rounds);
        proof.stage1_rounds.resize(n_s1_rounds);
        Fp3 running_s1 = proof.stage1_masked_claim;
        PairFp3 zk_pair = {Fp3::zero(), Fp3::zero()};
        size_t len = base_pow2;
        PairFp3 *cur_p = d_tab_a.p, *nxt_p = d_tab_b.p;
#ifdef SPLIFF_ENABLE_METAL
        SharedBuf<PairFp3> *gpu_src = &d_tab_a, *gpu_dst = &d_tab_b;
        SharedBuf<RoundFp3> d_partial(use_metal ? ((base_pow2 >> 1) + 511) / 512 : 1, use_metal);
        bool on_gpu = !cpu;
#endif
        for (int rnd = 0; rnd < s1_base_bits; ++rnd) {
            size_t half = len >> 1;
            RoundFp3 data_poly = {Fp3::zero(), Fp3::zero(), Fp3::zero()};
#ifdef SPLIFF_ENABLE_METAL
            if (on_gpu && half < 4096) {
                cur_p = gpu_src->p;
                nxt_p = gpu_dst->p;
                on_gpu = false;
            }
            if (on_gpu) {
                auto &ctx = metal_ctx();
                uint32_t groups = u32((half + 511) / 512);
                uint32_t cfg[4] = {u32(half), 0, 0, 0};
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pipeline("leaf_reduce")];
                [enc setBuffer:gpu_src->mtl offset:0 atIndex:0];
                [enc setBuffer:d_partial.mtl offset:0 atIndex:1];
                [enc setBytes:cfg length:16 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                for (uint32_t g = 0; g < groups; ++g) {
                    data_poly.at0 = data_poly.at0 + d_partial[g].at0;
                    data_poly.at1 = data_poly.at1 + d_partial[g].at1;
                    data_poly.leading = data_poly.leading + d_partial[g].leading;
                }
            } else
#endif
            {
                int nt = (half >= 4096) ? std::min(12, g_max_threads) : 1;
                vector<RoundFp3> parts(nt, {Fp3::zero(), Fp3::zero(), Fp3::zero()});
                size_t chunk = (half + nt - 1) / nt;
                par_for(nt, [&](int tid) {
                    size_t b0 = size_t(tid) * chunk, b1 = std::min(half, b0 + chunk);
                    Fp3 a0 = Fp3::zero(), a1 = Fp3::zero(), ld = Fp3::zero();
                    for (size_t j = b0; j < b1; ++j) {
                        PairFp3 x = cur_p[2 * j], y = cur_p[2 * j + 1];
                        a0 = a0 + x.prod();
                        a1 = a1 + y.prod();
                        ld = ld + (y - x).prod();
                    }
                    parts[tid] = {a0, a1, ld};
                });
                for (const auto &pt : parts) {
                    data_poly.at0 = data_poly.at0 + pt.at0;
                    data_poly.at1 = data_poly.at1 + pt.at1;
                    data_poly.leading = data_poly.leading + pt.leading;
                }
            }

            if (rnd == 0) {
                data_poly.leading = data_poly.leading + (Fp3::zero() - mask_P) * mask_Q;
            } else {
                Fp3 zp = zk_pair.prod();
                data_poly.at0 = data_poly.at0 + zp;
                data_poly.leading = data_poly.leading + zp;
            }
            RoundFp3 msg = libra_s1.round_poly(rnd, std::span<const Fp3>(r_s1.data(), rnd));
            msg.at0 = msg.at0 + data_poly.at0;
            msg.at1 = msg.at1 + data_poly.at1;
            msg.leading = msg.leading + data_poly.leading;
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            tr_h.put(rnd);
            tr_h.put(msg.at0);
            tr_h.put(msg.leading);
            Fp3 ri = SampleFp3(tr_h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval(ri);
            if (rnd == 0) zk_pair = {(Fp3::one() - ri) * mask_P, ri * mask_Q};
            else          zk_pair = zk_pair * (Fp3::one() - ri);

#ifdef SPLIFF_ENABLE_METAL
            if (on_gpu) {
                auto &ctx = metal_ctx();
                SharedBuf<Fp3> d_ri(1, true);
                d_ri[0] = ri;
                uint32_t cfg[4] = {u32(half), 0, 0, 0};
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pipeline("leaf_fold")];
                [enc setBuffer:gpu_src->mtl offset:0 atIndex:0];
                [enc setBuffer:gpu_dst->mtl offset:0 atIndex:1];
                [enc setBuffer:d_ri.mtl offset:0 atIndex:2];
                [enc setBytes:cfg length:16 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((half + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                std::swap(gpu_src, gpu_dst);
                cur_p = gpu_src->p;
                nxt_p = gpu_dst->p;
            } else
#endif
            {
                int nt = (half >= 4096) ? std::min(12, g_max_threads) : 1;
                size_t chunk = (half + nt - 1) / nt;
                par_for(nt, [&](int tid) {
                    size_t b0 = size_t(tid) * chunk, b1 = std::min(half, b0 + chunk);
                    for (size_t j = b0; j < b1; ++j)
                        nxt_p[j] = cur_p[2 * j] + (cur_p[2 * j + 1] - cur_p[2 * j]) * ri;
                });
                std::swap(cur_p, nxt_p);
            }
            len = half;
        }
        {
            int rnd = s1_base_bits;
            PairFp3 x = cur_p[0], y = zk_pair;
            RoundFp3 msg = libra_s1.round_poly(rnd, std::span<const Fp3>(r_s1.data(), rnd));
            msg.at0 = msg.at0 + x.prod();
            msg.at1 = msg.at1 + y.prod();
            msg.leading = msg.leading + (y - x).prod();
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            tr_h.put(rnd);
            tr_h.put(msg.at0);
            tr_h.put(msg.leading);
            Fp3 ri = SampleFp3(tr_h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval(ri);
            proof.stage1_end = x + (y - x) * ri;
        }
        SPLIFF_CHECK(proof.stage1_end.prod() + libra_s1.eval_at_point(r_s1) == running_s1);
        tr_h.put(proof.stage1_end);
        lap(tm.sumcheck_ms);

        // 7. Pack `Libra_s1(r_s1)` exact radix-4 carries & run per-node Kronecker adjoints:
        Fp3 exp_lib = running_s1 - proof.stage1_end.prod();
        pack_libra_s1_exact_carries(r_s1, 2, s1_coeff_limbs, ulibra_planar.data(), exp_lib,
                                    &ulibra_planar[size_t(PlanarLibraBankLayout::OFF_S1_QUO) * 64]);

        vector<i64> sigma_t(T, 0LL);
        for (int a = 0; a < K; ++a)
            for (int t = 0; t < T; ++t)
                sigma_t[t] += folder.alpha[a * T + t];
        vector<KroneckerAdjointWeights> kws(N);
        for (int v = 0; v < N; ++v) {
            FoldedPublicStatement pub_f_v(nodes[v].stmt, folder);
            kws[v] = compute_kronecker_adjoint(
                nodes[v].cone, nodes[v].stmt.shape,
                std::span<const Fp3>(r_s1.data(), nodes[v].stmt.shape.bits),
                mix_a, mix_d, sigma_t, pub_f_v, gamma_outs[v], gamma_ties[v]);
        }
        Fp3 r_top_zk, coeff_mp, coeff_mq;
        compute_disjoint_mask_coeffs(r_s1, r_top_zk, coeff_mp, coeff_mq);
        lap(tm.tie_ms);

        // 8. [P0-2 FIX]: Pack `(Z_pool, R_fold, p61_carries)` & commit 2-tier `u3_post_s1` BEFORE `v4_rlc`!
        int rings_per_col = m_padded_tot / 64;
        par_for(T, [&](int t) {
            int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
            for (int rb = 0; rb < rings_per_col; ++rb) {
                i64 vals[64];
                for (int e = 0; e < 64; ++e)
                    vals[e] = z_pool[size_t(rb * 64 + e) * T + t];
                pack_ring_planar_i64(vals, 3, &w0_planar[size_t(z_col_ring0 + rb * 3) * 64]);
            }
        });
        int rf_rings_per_bt = (blind_rings * 256 / 64) * 6;
        par_for(b_tot * T, [&](int bt) {
            int b = bt / T, t = bt % T;
            vector<i64> r_fold(size_t(blind_rings) * 256, 0LL);
            for (int a = 0; a < K; ++a) {
                i64 al = folder.alpha[a * T + t];
                const i32 *rm = &r_mlwe[size_t(a * b_tot + b) * blind_rings * 256];
                for (int j = 0; j < blind_rings * 256; ++j)
                    r_fold[j] += al * rm[j];
            }
            int rf_base = h0.r_rfold_start + bt * rf_rings_per_bt;
            for (int rg = 0; rg < blind_rings * 4; ++rg)
                pack_ring_planar_i64(&r_fold[rg * 64], 6, &w0_planar[size_t(rf_base + rg * 6) * 64]);
        });
        pack_dag_p61_carries_prover(nodes, blk_off, b_tot, K, T, bits_max, bits_node, h0,
                                    folder, kws, rho_v, mix_a, mix_d, gamma_v6,
                                    r_s1, r_top_zk, coeff_mp, coeff_mq, proof, w0_planar);
        commit_two_tier_planar(pk.root_u3_blk, pk.root_u3, h0.r_u3_start, h0.r_u3_raw, h0.n_u3_blks,
                               h0.r_u3_mid, h0.r_u3_top_tot, PC_WIRE_PREFIX "/u3_lhl/v3",
                               zk_seed, w0_planar, proof.u3_post_s1);
        tr_h.bytes(proof.u3_post_s1.data(), sizeof(proof.u3_post_s1));

        // 9. [P0-4 FIX]: Sample full-codeword `v4_rlc` across ALL `2 * Rank * 256` coords & pack `V4` carries!
        auto v4_rlc = V4FullRlcChallenges::sample(tr_h, b_tot, T, Rank);
        FullCodewordV4Adjoints v4_adj(Rank, b4_key, v4_rlc);
        pack_v4_full_carries_prover(K, T, b_tot, Rank, h0, v4_adj, v4_rlc, folder, w0_planar);

        // 10. Run the SINGLE shared causality-sound ZK Outer Cascade!
        prove_hop0_and_cascade_zk(
            h0, b_tot, T, K, spec, pk,
            [&](const ScalarBridgeChallenges &sb_chal, ProverHop0BridgeBuf &bridge_out) {
                populate_dag_prover_bridge(nodes, blk_off, b_tot, K, T, Rank, bits_max, bits_node,
                                           h0, v4_adj, v4_rlc, bin1_key, folder, kws, rho_v,
                                           mix_a, mix_d, gamma_v6, r_s1, r_top_zk, coeff_mp,
                                           coeff_mq, proof, sb_chal, bridge_out);
            },
            r_s1, 2, exp_lib, libras_k0, ulibra_planar, w0_planar, zk_seed, tr_h, proof);

        lap(tm.outer_cap_ms);
        tm.total_prove_ms = now_ms() - t_all;
        if (timings_out)
            *timings_out = tm;
        return proof;
    }
};

struct HeterogeneousDagVerifier {
    int K = 256;
    int T = 18;
    int Rank = 7;
    SharedBlockB4Key b4_key;
    SharedBlockBin1 bin1_key;

    explicit HeterogeneousDagVerifier(int arity_k = 256)
        : K(arity_k), T(arity_k <= 64 ? 17 : arity_k <= 256 ? 18 : 19),
          Rank(arity_k <= 256 ? 7 : 8), b4_key(Rank, false), bin1_key(false) {}

    const char *verify(std::span<const DagNodePublic> nodes, std::span<const DagEdgeTie> edges,
                       std::span<const u8> raw_proof_bytes, VerifyTimings *vt_out = nullptr) {
        double t_start = now_ms();
        const char *verr = validate_dag_nodes_and_edges(nodes, edges, K);
        if (verr != nullptr)
            return verr;

        if (raw_proof_bytes.size() < 64)
            return "truncated_header";
        if (raw_proof_bytes[5] != 2)
            return "dag_expected_arm_mode_2";

        const int N = int(nodes.size());
        vector<int> blk_off(N, 0);
        int b_tot = 0, bits_max = 1;
        u32 total_inst_sum = 0;
        for (int v = 0; v < N; ++v) {
            blk_off[v] = b_tot;
            b_tot += nodes[v].stmt.shape.B_blks;
            bits_max = std::max(bits_max, nodes[v].stmt.shape.bits);
            total_inst_sum += u32(nodes[v].stmt.shape.total_instances);
        }
        int bits_node = int(std::bit_width(unsigned(std::max(1, N - 1))));
        int s1_base_bits = bits_max + bits_node;
        int n_s1_rounds = s1_base_bits + 1;

        int m_padded_tot = b_tot * 65536;
        PlanarHop0Layout h0(Rank, K, T, b_tot, 256, m_padded_tot, N * K * K);
        OuterCascadeSpec spec = make_planar_cascade_spec(h0, K);
        OuterPublicKeys pk(spec.steps.size());
        auto vk_root = compute_dag_vk_root(nodes, edges, K);

        SuccinctProofWire proof;
        if (!proof.deserialize(raw_proof_bytes, spec, n_s1_rounds))
            return "wire_decode_or_canonical_residue";
        if (proof.arity_k != u16(K) || proof.total_instances != total_inst_sum)
            return "dag_shape_mismatch";
        if (proof.cone_sha256 != vk_root)
            return "dag_vk_root_mismatch";

        Hash tr_h(PC_WIRE_PREFIX "/spliff/zk_dag_succinct/v3");
        Hash j_seed = bind_dag_u1_transcript(tr_h, vk_root, K, Rank, T, b_tot, nodes, edges,
                                             proof.u1_pre_j, proof.u_libra);
        bin1_key.expand(j_seed);

        tr_h.bytes(proof.u2_post_j.data(), sizeof(proof.u2_post_j));
        tr_h.put(u32(0x44414741u));
        Int8Folder folder(K, T, m_padded_tot, false);
        folder.sample(tr_h);

        tr_h.put(u32(0x4441474du));
        SampleFp3 smp_m(tr_h);
        vector<Fp3> mix_a(T), mix_d(T);
        for (int t = 0; t < T; ++t) mix_a[t] = smp_m.field();
        for (int t = 0; t < T; ++t) mix_d[t] = smp_m.field();
        Fp3 gamma_v6 = smp_m.field();
        Fp3 rho_base = smp_m.field();
        vector<Fp3> rho_v(N, Fp3::one());
        for (int v = 1; v < N; ++v) rho_v[v] = rho_v[v - 1] * rho_base;
        vector<vector<Fp3>> gamma_outs(N), gamma_ties(N);
        for (int v = 0; v < N; ++v) {
            gamma_outs[v].resize(nodes[v].stmt.shape.outputs);
            gamma_ties[v].resize(nodes[v].stmt.shape.pub_ties);
            for (auto &x : gamma_outs[v]) x = smp_m.field();
            for (auto &x : gamma_ties[v]) x = smp_m.field();
        }

        if (!proof.stage1_masked_claim.valid() || !proof.stage1_end.x.valid() ||
            !proof.stage1_end.y.valid())
            return "dag_stage1_residue";
        tr_h.put(proof.stage1_masked_claim);
        vector<Fp3> r_s1(n_s1_rounds);
        Fp3 claim = proof.stage1_masked_claim;
        for (int i = 0; i < n_s1_rounds; ++i) {
            RoundFp3 q = proof.stage1_rounds[i];
            q.at1 = claim - q.at0;
            if (!q.valid())
                return "dag_stage1_round";
            tr_h.put(i);
            tr_h.put(q.at0);
            tr_h.put(q.leading);
            r_s1[i] = SampleFp3(tr_h).field();
            claim = q.eval(r_s1[i]);
        }
        Fp3 s1_running_end = claim;
        tr_h.put(proof.stage1_end);

        double t_pub0 = now_ms();
        vector<FoldedPublicStatement> pub_fs;
        pub_fs.reserve(N);
        for (int v = 0; v < N; ++v)
            pub_fs.emplace_back(nodes[v].stmt, folder);
        double pub_fold_dt = now_ms() - t_pub0;

        vector<i64> sigma_t(T, 0LL);
        for (int a = 0; a < K; ++a)
            for (int t = 0; t < T; ++t)
                sigma_t[t] += folder.alpha[a * T + t];
        vector<KroneckerAdjointWeights> kws(N);
        for (int v = 0; v < N; ++v)
            kws[v] = compute_kronecker_adjoint(
                nodes[v].cone, nodes[v].stmt.shape,
                std::span<const Fp3>(r_s1.data(), nodes[v].stmt.shape.bits),
                mix_a, mix_d, sigma_t, pub_fs[v], gamma_outs[v], gamma_ties[v]);

        Fp3 r_top_zk, coeff_mp, coeff_mq;
        compute_disjoint_mask_coeffs(r_s1, r_top_zk, coeff_mp, coeff_mq);

        tr_h.bytes(proof.u3_post_s1.data(), sizeof(proof.u3_post_s1));
        auto v4_rlc = V4FullRlcChallenges::sample(tr_h, b_tot, T, Rank);
        FullCodewordV4Adjoints v4_adj(Rank, b4_key, v4_rlc);

        Fp3 expected_lib_s1 = s1_running_end - proof.stage1_end.prod();
        const char *err = verify_hop0_and_cascade_zk(
            h0, b_tot, T, K, spec, pk,
            [&](const ScalarBridgeChallenges &sb_chal) {
                return compute_dag_hop0_rhs(nodes, bits_max, bits_node, kws, rho_v, gamma_v6,
                                            r_s1, r_top_zk, proof, sb_chal);
            },
            [&](const ScalarBridgeChallenges &sb_chal, int s0_r_col, const vector<K0_36> &eq_c,
                const vector<K0_36> &eq_r, const array<array<K0_36, 64>, 5> &eq_c64) {
                return contract_dag_verifier_bridge(
                    nodes, blk_off, b_tot, K, T, Rank, bits_max, bits_node, h0, v4_adj, v4_rlc,
                    bin1_key, folder, kws, rho_v, mix_a, mix_d, gamma_v6, r_s1, r_top_zk,
                    coeff_mp, coeff_mq, proof, sb_chal, s0_r_col, eq_c, eq_r, eq_c64);
            },
            r_s1, 2, expected_lib_s1, tr_h, proof);
        if (err != nullptr)
            return err;

        double total_dt = now_ms() - t_start;
        if (vt_out) {
            vt_out->pub_fold_ms = pub_fold_dt;
            vt_out->core_verify_ms = std::max(0.0, total_dt - pub_fold_dt);
            vt_out->total_verify_ms = total_dt;
        }
        return nullptr;
    }
};

// One-shot counterparts to prove_cone_zk and verify_cone_zk. Applications
// replaying many receipts can instead retain the keyed workspaces above.
inline SuccinctProofWire prove_dag_zk(std::span<const DagNodePublic> nodes,
                                      std::span<const WitnessInputs> witnesses,
                                      std::span<const DagEdgeTie> edges, bool metal = false,
                                      StageTimings *timings = nullptr) {
    if (nodes.empty() || witnesses.size() != nodes.size())
        throw std::invalid_argument("DAG requires a witness per node");
    HeterogeneousDagProver ws(nodes.front().stmt.shape.K, metal);
    return ws.prove(nodes, witnesses, edges, os_urandom_32(), timings);
}

inline const char *verify_dag_zk(std::span<const DagNodePublic> nodes,
                                 std::span<const DagEdgeTie> edges,
                                 std::span<const u8> proof, VerifyTimings *timings = nullptr) {
    if (nodes.empty()) return "dag_invalid_node_count";
    HeterogeneousDagVerifier ws(nodes.front().stmt.shape.K);
    return ws.verify(nodes, edges, proof, timings);
}

} // namespace spliff
