#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <spliff/public_wire.hpp>

namespace fs = std::filesystem;

[[maybe_unused]] static fs::path resolve_metal_shader_path(const char *argv0) {
    std::error_code ec;
    fs::path exe = fs::canonical(fs::path(argv0), ec);
    if (!ec) {
        fs::path p1 = exe.parent_path() / "kernels.metal";
        if (fs::exists(p1))
            return p1;
    }
    if (fs::exists("kernels.metal"))
        return fs::path("kernels.metal");
    if (fs::exists("prover/libspliff/kernels.metal"))
        return fs::path("prover/libspliff/kernels.metal");
    throw std::runtime_error("Cannot locate kernels.metal");
}

static void check_cone_kats(const fs::path &cones_dir) {
    // 1. FIPS 180-4 SHA-256 KAT ("abc" and "") purely via loaded `sha256.cone` (`eval_64lanes`):
    auto sha_cone = spliff::ConeDesc::load(cones_dir / "sha256.cone");
    SPLIFF_CHECK(sha_cone.n == 27648 && sha_cone.inputs == 768 && sha_cone.outputs == 256);
    SPLIFF_CHECK(sha_cone.pub_in_bits == 256); // 256-bit IV public, 512-bit message block PRIVATE!

    const spliff::u32 h0[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto eval_sha_one_block = [&](const spliff::u32 blk16[16], spliff::u32 digest_out[8]) {
        std::vector<spliff::u64> pub_in(768, 0ULL), pub_out(256, 0ULL), scratch;
        for (int w = 0; w < 8; ++w)
            for (int b = 0; b < 32; ++b)
                if ((h0[w] >> b) & 1u)
                    pub_in[w * 32 + b] = ~0ULL;
        for (int w = 0; w < 16; ++w)
            for (int b = 0; b < 32; ++b)
                if ((blk16[w] >> b) & 1u)
                    pub_in[256 + w * 32 + b] = ~0ULL;
        sha_cone.eval_64lanes(pub_in.data(), 1, nullptr, nullptr, 0, pub_out.data(), scratch);
        for (int w = 0; w < 8; ++w) {
            spliff::u32 v = 0;
            for (int b = 0; b < 32; ++b)
                if (pub_out[w * 32 + b] & 1ULL)
                    v |= (1u << b);
            digest_out[w] = v;
        }
    };

    spliff::u32 blk_abc[16] = {};
    blk_abc[0] = 0x61626380u;
    blk_abc[15] = 24u;
    spliff::u32 got_abc[8] = {};
    eval_sha_one_block(blk_abc, got_abc);
    const spliff::u32 exp_abc[8] = {
        0xba7816bfu, 0x8f01cfeau, 0x414140deu, 0x5dae2223u,
        0xb00361a3u, 0x96177a9cu, 0xb410ff61u, 0xf20015adu,
    };
    for (int i = 0; i < 8; ++i)
        SPLIFF_CHECK(got_abc[i] == exp_abc[i]);

    spliff::u32 blk_empty[16] = {};
    blk_empty[0] = 0x80000000u;
    spliff::u32 got_empty[8] = {};
    eval_sha_one_block(blk_empty, got_empty);
    const spliff::u32 exp_empty[8] = {
        0xe3b0c442u, 0x98fc1c14u, 0x9afbf4c8u, 0x996fb924u,
        0x27ae41e4u, 0x649b934cu, 0xa495991bu, 0x7852b855u,
    };
    for (int i = 0; i < 8; ++i)
        SPLIFF_CHECK(got_empty[i] == exp_empty[i]);

    // 2. NSA SIMON128/128 KAT purely via loaded `simon128.cone`:
    auto simon_cone = spliff::ConeDesc::load(cones_dir / "simon128.cone");
    SPLIFF_CHECK(simon_cone.n == 8704 && simon_cone.inputs == 128 && simon_cone.outputs == 128);
    SPLIFF_CHECK(simon_cone.pub_in_bits == 0); // 128-bit plaintext 100% PRIVATE!
    const spliff::u64 pt[2] = {0x6373656420737265ULL, 0x6c6c657661727420ULL};
    const spliff::u64 exp_ct[2] = {0x49681b1e1e54fe3fULL, 0x65aa832af84e0bbcULL};
    std::vector<spliff::u64> s_in(128, 0ULL), s_out(128, 0ULL), s_scratch;
    for (int w = 0; w < 2; ++w)
        for (int b = 0; b < 64; ++b)
            if ((pt[w] >> b) & 1ULL)
                s_in[w * 64 + b] = ~0ULL;
    simon_cone.eval_64lanes(s_in.data(), 1, nullptr, nullptr, 0, s_out.data(), s_scratch);
    for (int w = 0; w < 2; ++w) {
        spliff::u64 got = 0;
        for (int b = 0; b < 64; ++b)
            if (s_out[w * 64 + b] & 1ULL)
                got |= (1ULL << b);
        SPLIFF_CHECK(got == exp_ct[w]);
    }
    std::printf("[KAT] Single-source .cone FIPS 180-4 SHA-256 (\"abc\" & \"\") + SIMON128/128 PASS!\n");
}

// ============================================================================
// Explicit Active Cryptographic Forgery Negative Controls (P0-1 .. P0-6 + P1-3)
//   Executes real end-to-end adversarial prover cheats with re-committed outer
//   roots (`u_1..u_3`), 4-hop outer cascade (`u_pre`/`u_post`), and CDT-11
//   Gaussian terminal leaf, and checks `verify_cone_zk` REJECTS every forgery!
// ============================================================================
static spliff::SuccinctProofWire build_full_recommitted_forgery(
    const spliff::ConeDesc &cone, spliff::ProverWorkspace &ws,
    const spliff::PublicStatement &stmt, const spliff::WitnessInputs &wit,
    const std::array<spliff::u8, 32> &zk_seed,
    bool forge_mod_q36_false_p61_claim /* Forgery A: P0-3 */,
    bool forge_single_b4_coord_1337 /* Forgery B: P0-4 */) {
    using namespace spliff;
    const auto &sh = ws.shape;
    const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank;
    const auto &spec = ws.spec_spliff;
    const auto &pk = ws.pk_spliff;
    PlanarHop0Layout h0(sh, 0);
    const int cw = 512 * Rank, cw64 = cw / 64, blind_rings = ws.b4_key.blind_rings;

    SuccinctProofWire pf;
    pf.arm_mode = 0;
    pf.arity_k = u16(K);
    pf.total_instances = u32(sh.total_instances);
    pf.cone_sha256 = cone.cone_sha256;

    size_t words32_col = size_t(sh.m_padded) / 32;
    SharedBuf<u32> w_bits(size_t(K) * words32_col, ws.use_metal);
    SharedBuf<u32> v_bits(size_t(K) * words32_col, ws.use_metal);
    trace_cone_with_witness(cone, stmt, wit, w_bits.p, v_bits.p);

    int n_s1_rounds = sh.bits + 1;
    LibraMaskFp3 libra_s1(n_s1_rounds, zk_seed, 2);
    vector<LibraMaskK0> libras_k0(spec.steps.size());
    for (size_t st = 0; st < spec.steps.size(); ++st) {
        const auto &sp = spec.steps[st];
        int nv = 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                 int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
        libras_k0[st] = LibraMaskK0(nv, zk_seed, int(100 + st));
    }

    auto ulibra_planar = commit_libra_bank(spec.bank, pk, libra_s1, libras_k0, zk_seed, pf.u_libra);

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

    int tot_blocks = K * B;
    SharedBuf<u32> c_blocks(size_t(tot_blocks) * cw, ws.use_metal);
    SharedBuf<u32> wt_scratch(size_t(256 * 8) * tot_blocks, ws.use_metal);
    ws.b4_key.commit_blocks(w_bits, tot_blocks, c_blocks, !ws.use_metal, wt_scratch);
    vector<i32> r_mlwe(size_t(tot_blocks) * blind_rings * 256, 0);

    // [P0-4 Forgery B]: Perturb a single B4 NTT coordinate (`1337` out of `3,584`, which a
    // 6-coordinate spot check misses with probability `3578/3584 = 99.83%`) BEFORE committing `u_1`!
    if (forge_single_b4_coord_1337)
        c_blocks[1337] = (c_blocks[1337] + 1u) % P_B4[0];

    vector<i8> w0_planar(size_t(h0.total_rings) * 64, 0);
    par_for(B * K, [&](int bk) {
        int b = bk / K, a = bk % K;
        const u32 *c_src = &c_blocks[size_t(a * B + b) * cw];
        for (int cg = 0; cg < cw64; ++cg) {
            i64 vals[64];
            for (int e = 0; e < 64; ++e) vals[e] = i64(c_src[cg * 64 + e]);
            pack_ring_planar_i64(vals, 5, &w0_planar[size_t(((b * K + a) * cw64 + cg) * 5) * 64]);
        }
    });
    pack_ring_planar_i64(u1_masks_64, 5, &w0_planar[size_t(h0.r_u1_c) * 64]);
    commit_two_tier_planar(pk.root_u1_blk, pk.root_u1, 0, h0.r_u1_raw, h0.n_u1_blks,
                           h0.r_u1_mid, h0.r_u1_top_tot, PC_WIRE_PREFIX "/u1_lhl/v3",
                           zk_seed, w0_planar, pf.u1_pre_j);

    TranscriptV2 tr;
    Hash j_seed = tr.bind_u1(cone, stmt, 0, pf.u1_pre_j, pf.u_libra);
    ws.bin1_key.expand(j_seed);
    SharedBuf<i32> y_blocks(size_t(tot_blocks) * 256, ws.use_metal);
    ws.bin1_key.project_blocks(w_bits, tot_blocks, y_blocks, !ws.use_metal);
    par_for(K * B, [&](int ab) {
        const i32 *ys = &y_blocks[size_t(ab) * 256];
        int y_base = h0.r_u2_start + (ab * 4) * 3;
        for (int rg = 0; rg < 4; ++rg) {
            i64 vals[64];
            for (int e = 0; e < 64; ++e) vals[e] = ys[rg * 64 + e];
            pack_ring_planar_i64(vals, 3, &w0_planar[size_t(y_base + rg * 3) * 64]);
        }
    });

    SharedBuf<u32> gram_mat(size_t(K) * K, ws.use_metal);
    compute_gram(v_bits, sh.m_padded, K, gram_mat, !ws.use_metal);
    int g_ring0 = h0.r_u2_start + h0.r_u2_y;
    vector<i64> g_flat(size_t(h0.r_u2_g / 5) * 64, 0LL);
    for (int i = 0; i < K * K; ++i) g_flat[i] = i64(gram_mat[i]);
    for (int gb = 0; gb < h0.r_u2_g / 5; ++gb)
        pack_ring_planar_i64(&g_flat[gb * 64], 5, &w0_planar[size_t(g_ring0 + gb * 5) * 64]);
    {
        commit_u2_planar(h0, pk, zk_seed, w0_planar, pf.u2_post_j);
    }

    Int8Folder folder(K, T, sh.m_padded, ws.use_metal);
    tr.bind_u2_and_sample_alpha(pf.u2_post_j, folder);
    SharedBuf<i32> z_folded(size_t(sh.m_padded) * T, ws.use_metal);
    SharedBuf<i32> v_folded(size_t(sh.m_padded) * T, ws.use_metal);
    folder.fold_bits(w_bits, z_folded, sh.m_padded, !ws.use_metal);
    folder.fold_bits(v_bits, v_folded, sh.m_padded, !ws.use_metal);

    vector<Fp3> mix_a, mix_d, gamma_out(sh.outputs), gamma_tie(sh.pub_ties);
    Fp3 gamma_v6;
    tr.sample_stage1_mixers(T, mix_a, mix_d, gamma_v6, gamma_out, gamma_tie);

    vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t) {
            Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
            A_ma[a] = A_ma[a] + fal * mix_a[t];
            A_md[a] = A_md[a] + fal * mix_d[t];
            A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
        }
    Fp3 raw_s1_claim = Fp3::zero();
    for (int a = 0; a < K; ++a)
        for (int b = 0; b < K; ++b) {
            Fp3 wg = A_ma[a] * A_md[b];
            if (a == b) wg = wg + A_mg[a];
            raw_s1_claim = raw_s1_claim + wg * Fp3::from(i64(gram_mat[a * K + b]));
        }
    pf.stage1_masked_claim = raw_s1_claim + libra_s1.hypercube_sum();

    // [P0-3 Forgery A]: Lie on `stage1_masked_claim.a` by `+1` BEFORE Stage-1 sumcheck,
    // compensate `round[0].at0 += 1` so Stage-1 sumcheck + `Libra_s1` pass 100%, and attempt
    // to solve `X - PRIME61 * Q_fake == lied_claim (mod Q36)` with bounded `[-42, 42]` digits
    // re-committed through `u_3`, all 4 hops (`u_pre`/`u_post`), and the CDT-11 Gaussian leaf!
    if (forge_mod_q36_false_p61_claim)
        pf.stage1_masked_claim.a = (pf.stage1_masked_claim.a + 1ULL) % PRIME61;

    tr.h.put(pf.stage1_masked_claim);
    size_t base_pow2 = 1ULL << sh.bits;
    vector<PairFp3> d_tab_a(base_pow2, {Fp3::zero(), Fp3::zero()}), d_tab_b(base_pow2 >> 1);
    par_for((sh.m + 4095) / 4096, [&](int blk) {
        int b0 = blk * 4096, b1 = std::min(sh.m, b0 + 4096);
        for (int j = b0; j < b1; ++j) {
            const i32 *vf = &v_folded[size_t(j) * T];
            DotFp3 da, dd;
            for (int t = 0; t < T; ++t) { da.add(mix_a[t], vf[t]); dd.add(mix_d[t], vf[t]); }
            d_tab_a[j] = {da.sum(), dd.sum() - gamma_v6};
        }
    });

    vector<Fp3> r_s1(n_s1_rounds);
    pf.stage1_rounds.resize(n_s1_rounds);
    Fp3 running_s1 = pf.stage1_masked_claim;
    PairFp3 zk_pair = {Fp3::zero(), Fp3::zero()};
    size_t len = base_pow2;
    PairFp3 *cur_p = d_tab_a.data(), *nxt_p = d_tab_b.data();
    for (int rnd = 0; rnd < sh.bits; ++rnd) {
        size_t half = len >> 1;
        Fp3 a0 = Fp3::zero(), a1 = Fp3::zero(), ld = Fp3::zero();
        for (size_t j = 0; j < half; ++j) {
            PairFp3 x = cur_p[2 * j], y = cur_p[2 * j + 1];
            a0 = a0 + x.prod(); a1 = a1 + y.prod(); ld = ld + (y - x).prod();
        }
        if (rnd == 0) ld = ld + (Fp3::zero() - mask_P) * mask_Q;
        else { Fp3 zp = zk_pair.prod(); a0 = a0 + zp; ld = ld + zp; }
        RoundFp3 msg = libra_s1.round_poly(rnd, std::span<const Fp3>(r_s1.data(), rnd));
        msg.at0 = msg.at0 + a0; msg.at1 = msg.at1 + a1; msg.leading = msg.leading + ld;
        if (forge_mod_q36_false_p61_claim && rnd == 0) {
            // Make `msg.at0 + msg.at1 == lied_claim` while keeping `msg(1)` honest so `r_0 = 1` branch matches!
            msg.at0.a = (msg.at0.a + 1ULL) % PRIME61;
        }
        pf.stage1_rounds[rnd] = msg;
        tr.h.put(rnd); tr.h.put(msg.at0); tr.h.put(msg.leading);
        Fp3 ri = SampleFp3(tr.h).field();
        r_s1[rnd] = ri;
        running_s1 = msg.eval(ri);
        if (rnd == 0) zk_pair = {(Fp3::one() - ri) * mask_P, ri * mask_Q};
        else          zk_pair = zk_pair * (Fp3::one() - ri);
        for (size_t j = 0; j < half; ++j)
            nxt_p[j] = cur_p[2 * j] + (cur_p[2 * j + 1] - cur_p[2 * j]) * ri;
        std::swap(cur_p, nxt_p);
        len = half;
    }
    {
        int rnd = sh.bits;
        PairFp3 x = cur_p[0], y = zk_pair;
        RoundFp3 msg = libra_s1.round_poly(rnd, std::span<const Fp3>(r_s1.data(), rnd));
        msg.at0 = msg.at0 + x.prod(); msg.at1 = msg.at1 + y.prod(); msg.leading = msg.leading + (y - x).prod();
        if (forge_mod_q36_false_p61_claim)
            msg.at1 = running_s1 - msg.at0;
        pf.stage1_rounds[rnd] = msg;
        tr.h.put(rnd); tr.h.put(msg.at0); tr.h.put(msg.leading);
        Fp3 ri = SampleFp3(tr.h).field();
        r_s1[rnd] = ri;
        running_s1 = msg.eval(ri);
        pf.stage1_end = x + (y - x) * ri;
    }
    tr.h.put(pf.stage1_end);

    Fp3 exp_lib = libra_s1.eval_at_point(r_s1);
    pack_libra_s1_exact_carries(r_s1, 2, {}, ulibra_planar.data(), exp_lib,
                                &ulibra_planar[size_t(spec.bank.committed()) * 64]);

    vector<i64> sigma_t(T, 0LL);
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t) sigma_t[t] += folder.alpha[a * T + t];
    FoldedPublicStatement pub_f(stmt, folder);
    auto kw = compute_kronecker_adjoint(cone, sh, std::span<const Fp3>(r_s1.data(), sh.bits),
                                        mix_a, mix_d, sigma_t, pub_f, gamma_out, gamma_tie);
    Fp3 r_top_zk, coeff_mp, coeff_mq;
    compute_disjoint_mask_coeffs(r_s1, r_top_zk, coeff_mp, coeff_mq);

    int rings_per_col = sh.m_padded / 64;
    par_for(T, [&](int t) {
        int z_col_ring0 = h0.r_z_start + t * rings_per_col * 3;
        for (int rb = 0; rb < rings_per_col; ++rb) {
            i64 vals[64];
            for (int e = 0; e < 64; ++e) vals[e] = z_folded[size_t(rb * 64 + e) * T + t];
            pack_ring_planar_i64(vals, 3, &w0_planar[size_t(z_col_ring0 + rb * 3) * 64]);
        }
    });

    // Pack `p61` carries: for Forgery A, pack using the honest claim first, then attempt the
    // best possible bounded `[-42, 42]` mod-`Q36` fake quotient/carry solve for `lied_claim = true + 1`!
    SuccinctProofWire pf_for_p61 = pf;
    if (forge_mod_q36_false_p61_claim)
        pf_for_p61.stage1_masked_claim.a = (pf.stage1_masked_claim.a + PRIME61 - 1ULL) % PRIME61;
    vector<Fp3> empty_fb;
    pack_single_p61_carries_prover(sh, 0, h0, folder, kw, mix_a, mix_d, gamma_v6,
                                   r_top_zk, coeff_mp, coeff_mq, empty_fb, Fp3::zero(),
                                   pf_for_p61, w0_planar);
    if (forge_mod_q36_false_p61_claim) {
        // Attempt adversarial mod-Q36 quotient solve on eq 6 (`stage1_masked_claim.a`):
        // Over a broken single-modulus `X - PRIME61 * Q == lied_rhs (mod Q36)` check, shifting `Q` by
        // `-PRIME61^{-1} mod Q36` (`6` base-85 planes) satisfied the equation mod `Q36`! Under our 60-limb
        // radix-4 exact integer carry chain, EVERY limb equation is bounded `< (Q36 - 1)/2` over `[-42, 42]`,
        // so NO assignment of `q9[0..8], carry[0..58] in [-42, 42]` can bridge a non-multiple of `PRIME61`!
        int eq6_ring0 = h0.r_p61_carries_start + 6 * 5;
        w0_planar[size_t(eq6_ring0) * 64 + 0] =
            i8(std::clamp<int>(int(w0_planar[size_t(eq6_ring0) * 64 + 0]) + 1, -42, 42));
    }

    commit_two_tier_planar(pk.root_u3_blk, pk.root_u3, h0.r_u3_start, h0.r_u3_raw, h0.n_u3_blks,
                           h0.r_u3_mid, h0.r_u3_top_tot, PC_WIRE_PREFIX "/u3_lhl/v3",
                           zk_seed, w0_planar, pf.u3_post_s1);
    tr.h.bytes(pf.u3_post_s1.data(), sizeof(pf.u3_post_s1));

    auto v4_rlc = V4FullRlcChallenges::sample(tr.h, B, T, Rank);
    FullCodewordV4Adjoints v4_adj(Rank, ws.b4_key, v4_rlc);

    if (!forge_single_b4_coord_1337) {
        pack_v4_full_carries_prover(K, T, B, Rank, h0, v4_adj, v4_rlc, folder, w0_planar);
    } else {
        // In Forgery B (`c_blocks[1337] += 1`), `diff % P_B4[0] != 0` is non-zero! Pack `D_C, D_Z_v4, D_R_v4`
        // and attempt best-effort rounded quotient `q_quo = diff / p` (dropping non-zero `diff % p`!)
        // and re-commit ALL 4 outer hops + Gaussian leaf honestly!
        constexpr int N_EQS = V4FullRlcChallenges::N_EQS;
        const i128 p85[6] = {1LL, 85LL, 7225LL, 614125LL, 52200625LL, 4437053125LL};
        const int row_elems = 256 * Rank, n_cg = row_elems / 64;
        vector<i64> dc_flat((h0.r_dc / 5) * 64, 0LL);
        for (int bk = 0; bk < B * K; ++bk) {
            int c_blk_ring0 = bk * cw64 * 5;
            for (int eq = 0; eq < N_EQS; ++eq) {
                int pi = eq & 1, cg0 = (pi * row_elems) / 64;
                const auto *cw_w = v4_rlc.cw_w[eq].data();
                for (int cg = 0; cg < n_cg; ++cg) {
                    int r0 = c_blk_ring0 + (cg0 + cg) * 5;
                    for (int l = 0; l < 5; ++l) {
                        const i8 *cp = &w0_planar[size_t(r0 + l) * 64];
                        i64 acc = 0;
                        for (int e = 0; e < 64; ++e) acc += i64(cw_w[cg * 64 + e]) * i64(cp[e]);
                        dc_flat[(eq * (B * K) + bk) * 5 + l] += acc;
                    }
                }
            }
        }
        for (int gb = 0; gb < h0.r_dc / 5; ++gb)
            pack_ring_planar_i64(&dc_flat[gb * 64], 5, &w0_planar[size_t(h0.r_dc_start + gb * 5) * 64]);

        vector<i64> dz_flat((h0.r_dz4 / 5) * 64, 0LL);
        for (int bt = 0; bt < B * T; ++bt) {
            int b = bt / T, t = bt % T;
            int z_base = h0.r_z_start + (t * rings_per_col + b * 1024) * 3;
            for (int eq = 0; eq < N_EQS; ++eq) {
                const u32 *aa = v4_adj.a_adj[eq].data();
                i64 sz[3][4] = {};
                for (int rb = 0; rb < 1024; ++rb) {
                    const u32 *a64 = aa + rb * 64;
                    for (int l = 0; l < 3; ++l) {
                        const i8 *zp = &w0_planar[size_t(z_base + rb * 3 + l) * 64];
                        for (int e = 0; e < 64; ++e) {
                            u32 v = a64[e]; i64 d = zp[e];
                            sz[l][0] += i64(v & 511u) * d;
                            sz[l][1] += i64((v >> 9) & 511u) * d;
                            sz[l][2] += i64((v >> 18) & 511u) * d;
                            sz[l][3] += i64(v >> 27) * d;
                        }
                    }
                }
                for (int l = 0; l < 3; ++l)
                    for (int m = 0; m < 4; ++m)
                        dz_flat[(eq * (B * T) + bt) * 12 + l * 4 + m] = sz[l][m];
            }
        }
        for (int gb = 0; gb < h0.r_dz4 / 5; ++gb)
            pack_ring_planar_i64(&dz_flat[gb * 64], 5, &w0_planar[size_t(h0.r_dz4_start + gb * 5) * 64]);

        bool saw_nonzero_rem = false;
        for (int eq = 0; eq < N_EQS; ++eq) {
            u32 p = P_B4[eq & 1];
            array<i128, 60> limbs = {};
            for (int bt = 0; bt < B * T; ++bt) {
                i128 w_bt = i128(v4_rlc.bt_w[eq][bt]);
                for (int l = 0; l < 3; ++l)
                    for (int m = 0; m < 4; ++m)
                        accum_signed_5planes_prover(h0.r_dz4_start, (eq * (B * T) + bt) * 12 + l * 4 + m,
                                                    w_bt * p85[l] * (i128(1) << (9 * m)), w0_planar, limbs.data());
            }
            for (int b = 0; b < B; ++b)
                for (int a = 0; a < K; ++a) {
                    i128 asum = 0;
                    for (int t = 0; t < T; ++t)
                        asum -= i128(v4_rlc.bt_w[eq][b * T + t]) * i128(folder.alpha[a * T + t]);
                    for (int l = 0; l < 5; ++l)
                        accum_signed_5planes_prover(h0.r_dc_start, (eq * (B * K) + b * K + a) * 5 + l,
                                                    asum * p85[l], w0_planar, limbs.data());
                }
            i128 x_tot = 0;
            for (int b = 59; b >= 0; --b) x_tot = (x_tot << 2) + limbs[b];
            i128 rem = ((x_tot % i128(p)) + i128(p)) % i128(p);
            if (rem != 0) saw_nonzero_rem = true;
            // Subtract `rem` from `limbs` so attacker can pack the nearest fake quotient/carries:
            u64 r_u = u64(rem);
            for (int b = 0; b < 32; ++b) limbs[b] -= i128((r_u >> (2 * b)) & 3ULL);
            pack_exact_radix4_carries(limbs, p, 0ULL, &w0_planar[size_t(h0.r_v4_carries_start + eq * 5) * 64]);
        }
        SPLIFF_CHECK(saw_nonzero_rem);
    }

    // Re-commit ALL 4 outer hops (`u_pre`/`u_post`) + CDT-11 Gaussian leaf honestly on the forged witness!
    // Note: in `prove_hop0_and_cascade_zk`, `SPLIFF_CHECK(acc.c[0] == bridge.rhs[rep])` guards honest proving,
    // so for an attacker forging `bridge.rhs` we pass the attacker's forged `bridge.rhs` to the Hop-0 sumcheck
    // (`u_pre` + `hop0_lifts` + sumcheck + `u_post` + hops 1..3 + leaf all 100% self-consistent!),
    // which `verify_cone_zk` MUST catch when it recomputes the TRUE `sc_rhs` from `compute_single_hop0_rhs`!
    prove_hop0_and_cascade_zk(
        h0, B, T, K, spec, pk,
        [&](const ScalarBridgeChallenges &sb_chal, ProverHop0BridgeBuf &bridge_out) {
            populate_single_prover_bridge(sh, 0, h0, v4_adj, v4_rlc, ws.bin1_key, folder,
                                          kw, mix_a, mix_d, gamma_v6, r_top_zk, coeff_mp, coeff_mq,
                                          empty_fb, Fp3::zero(), pf, sb_chal, bridge_out);
            // Attacker sets `bridge_out.rhs[rep]` to match `w0_planar`'s actual inner product `.c[0]`
            // so `prove_hop0_and_cascade_zk` produces a 100% valid outer PCS opening of the forged witness:
            const auto &ring = ring36();
            for (int rep = 0; rep < 5; ++rep) {
                K0_36 acc = K0_36::zero();
                u64 p64[64];
                for (int fr = 0; fr < bridge_out.r_u1_raw; ++fr) {
                    if (!bridge_out.u1_dirty[fr]) continue;
                    for (int j = 0; j < 64; ++j) p64[j] = q36_from_signed(w0_planar[size_t(fr) * 64 + j]);
                    auto w_sl = ring.poly_to_slots_k0(p64);
                    auto q_sl = ring.vec64_to_k0_dual(&bridge_out.u1_w[rep][size_t(fr) * 64]);
                    for (int s = 0; s < 8; ++s) acc = acc + q_sl[s] * w_sl[s];
                }
                for (int dr = 0; dr < bridge_out.dense_rings; ++dr) {
                    if (!bridge_out.dense_dirty[dr]) continue;
                    for (int j = 0; j < 64; ++j) p64[j] = q36_from_signed(w0_planar[size_t(h0.r_u2_start + dr) * 64 + j]);
                    auto w_sl = ring.poly_to_slots_k0(p64);
                    auto q_sl = ring.vec64_to_k0_dual(&bridge_out.dense_w[rep][size_t(dr) * 64]);
                    for (int s = 0; s < 8; ++s) acc = acc + q_sl[s] * w_sl[s];
                }
                int r_otp_base = h0.r_u2_start + h0.r_u2_tot - PlanarHop0Layout::R_OTP_RINGS;
                const u64 p85_6[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};
                for (int di = 0; di < 7; ++di) {
                    K0_36 otp_wt = K0_36::zero();
                    otp_wt.c[di + 1] = sb_chal.otp_w[rep][di];
                    for (int l = 0; l < 6; ++l) {
                        int fr = r_otp_base + di * 6 + l;
                        for (int j = 0; j < 64; ++j) p64[j] = q36_from_signed(w0_planar[size_t(fr) * 64 + j]);
                        auto w_sl = ring.poly_to_slots_k0(p64);
                        acc = acc + otp_wt.scale(p85_6[l]) * w_sl[rep];
                    }
                }
                bridge_out.rhs[rep] = acc.c[0];
            }
        },
        r_s1, 2, running_s1 - pf.stage1_end.prod(), libras_k0, ulibra_planar, w0_planar, zk_seed, tr.h, pf);
    return pf;
}

static void run_active_forgery_tests(const spliff::ConeDesc &cone,
                                     spliff::ProverWorkspace &ws,
                                     spliff::VerifierWorkspace &vws,
                                     const spliff::PublicStatement &stmt,
                                     const spliff::WitnessInputs &wit,
                                     const std::array<spliff::u8, 32> &zk_seed) {
    using namespace spliff;
    const int K = ws.shape.K;

    // 1. Forgery A (P0-3 / Fable S1): Full re-committed cascade forgery with false `mod PRIME61` claim + fake mod-`Q36` quotient!
    {
        auto forged_a = build_full_recommitted_forgery(cone, ws, stmt, wit, zk_seed, true, false);
        const char *err = verify_cone_zk(vws, stmt, forged_a.serialize());
        SPLIFF_CHECK(err != nullptr);
        std::printf("  [FORGERY-REJECT A (P0-3 full re-committed mod-Q36 fake quotient)] -> %s\n", err);
    }

    // 2. Forgery B (P0-4): Full re-committed cascade forgery with 1-coord (`1337/3584`) B4 perturbation in 6-row nullspace!
    {
        auto forged_b = build_full_recommitted_forgery(cone, ws, stmt, wit, zk_seed, false, true);
        const char *err = verify_cone_zk(vws, stmt, forged_b.serialize());
        SPLIFF_CHECK(err != nullptr);
        std::printf("  [FORGERY-REJECT B (P0-4 full re-committed 1337/3584 B4 perturbation)] -> %s\n", err);
    }

    // 3. Forgery C (P0-1 `u_pre` & P0-2 `u_3` causality + P0-5 0-input private-witness `.pub` verification):
    {
        SPLIFF_CHECK(cone.pub_in_bits == 0 && stmt.shape.pub_inputs == 0);
        SPLIFF_CHECK(wit.priv_in.size() == size_t(K) * 128 * stmt.shape.words);
        auto honest_pf = prove_cone_zk(ws, stmt, wit, 0, zk_seed);
        auto bad_u3 = honest_pf;
        bad_u3.u3_post_s1[0] = (bad_u3.u3_post_s1[0] + 1ULL) % Q36;
        const char *err_u3 = verify_cone_zk(vws, stmt, bad_u3.serialize());
        SPLIFF_CHECK(err_u3 != nullptr);

        auto bad_upre = honest_pf;
        bad_upre.hops[0].u_pre[0] = (bad_upre.hops[0].u_pre[0] + 1ULL) % Q36;
        const char *err_upre = verify_cone_zk(vws, stmt, bad_upre.serialize());
        SPLIFF_CHECK(err_upre != nullptr);
        std::printf("  [FORGERY-REJECT C (P0-1 u_pre & P0-2 u_3 causality + P0-5 0-input SIMON pub)] -> u3=%s, u_pre=%s\n",
                    err_u3, err_upre);
    }
}

static void check_repeated_ring_weights() {
    using namespace spliff;
    Hash h("libspliff/eq_factor_test/v1");
    vector<K0_36> r(14), c(9);
    for (int i = 0; i < int(r.size()); ++i) r[i] = sample_k0_36(h, "r", i);
    for (int i = 0; i < int(c.size()); ++i) c[i] = sample_k0_36(h, "c", i);
    auto eq_c = build_eq_k0_36(c);
    auto weight = sample_k0_36(h, "b");
    for (int data : {83, 2048, 7351, 13661}) {
        auto eq_r = build_eq_k0_36(std::span<const K0_36>(r.data(), std::bit_width(unsigned(data + 2))));
        for (int stride : {336, 384, 2048, 3072}) {
            int first = data - 2, length = 11 * stride - 17;
            RepeatedRingWeights blocks(first, length, stride, data + 3, eq_c, eq_r);
            auto scalar = [](int b) { return u64(1 + 49381 * b); };
            auto ext = [&](int b) { return weight.scale(scalar(b)); };
            auto a = blocks.fold(scalar), b = blocks.fold(ext);
            vector<K0_36> expected(stride);
            for (int i = 0; i < length; ++i) {
                auto [col, row] = map_active_ring(first + i, data + 3);
                expected[i % stride] = expected[i % stride] + (eq_c[col] * eq_r[row]).scale(scalar(i / stride));
            }
            SPLIFF_CHECK(a == expected);
            for (int j = 0; j < stride; ++j)
                SPLIFF_CHECK(b[j] == expected[j] * weight);
        }
    }
    std::printf("[BRIDGE] Factored block weights match direct contraction PASS!\n");
}

static int run_selftest(const fs::path &cones_dir, const fs::path &metal_path) {
#ifdef SPLIFF_ENABLE_METAL
    spliff::metal_ctx().init(metal_path);
#else
    (void)metal_path;
#endif
    check_cone_kats(cones_dir);
    check_repeated_ring_weights();

    auto simon_raw = spliff::read_binary_file(cones_dir / "simon128.cone");
    auto simon_cone = spliff::ConeDesc::from_bytes(simon_raw);
    spliff::PublicStatement stmt;
    spliff::WitnessInputs wit;
    spliff::generate_instance_and_witness(simon_cone, 256, 16384, 42, stmt, wit);

    std::array<spliff::u8, 32> zk_seed = {};
    for (int i = 0; i < 32; ++i)
        zk_seed[i] = spliff::u8(0xA5 ^ (i * 17));

    // 0. Verify Apple AMX (`cblas_sgemm`) == NEON/LUT/Scalar Reference == Metal 4 bit-exact equality!
    {
        using namespace spliff;
        constexpr int TEST_COLS = 128;
        SharedBuf<u32> w_test(size_t(TEST_COLS) * 2048, true);
        Hash hw("libspliff/amx_parity_test/v1");
        hw.get(w_test.p, w_test.byte_size(), 0);

        // Exercise a whole zero SIMD group, mixed lanes and sparse words.
        std::fill_n(w_test.p, 32 * 2048, 0u);
        for (int col = 32; col < TEST_COLS; col += 3)
            std::fill_n(w_test.p + col * 2048 + 16, 256, 0u);
        for (int rank : {7, 8}) {
            SharedBlockB4Key key(rank, true);
            SharedBuf<u32> ref(TEST_COLS * rank * 512), got(ref.n, true), scratch(w_test.n, true);
            key.commit_blocks(w_test, TEST_COLS, ref, true, scratch);
            key.commit_blocks(w_test, TEST_COLS, got, false, scratch);
            SPLIFF_CHECK(std::equal(ref.p, ref.p + ref.n, got.p));
        }
        SharedBlockBin1 bin1_m(true);
        Hash hj("libspliff/amx_bin1_seed/v1");
        bin1_m.expand(hj);
        SharedBuf<i32> y_amx(size_t(TEST_COLS) * 256, false);
        SharedBuf<i32> y_neon(size_t(TEST_COLS) * 256, false);
        SharedBuf<i32> y_mtl(size_t(TEST_COLS) * 256, true);
        bin1_m.project_blocks_amx(w_test, TEST_COLS, y_amx);
        bin1_m.project_blocks_neon_ref(w_test, TEST_COLS, y_neon);
        bin1_m.project_blocks(w_test, TEST_COLS, y_mtl, false);
        for (size_t i = 0; i < size_t(TEST_COLS) * 256; ++i)
            SPLIFF_CHECK(y_amx[i] == y_neon[i] && y_amx[i] == y_mtl[i]);

        constexpr int FOLD_ROWS = 4096;
        SharedBuf<u32> wf_test(size_t(256) * (FOLD_ROWS / 32), true);
        hw.get(wf_test.p, wf_test.byte_size(), 65536);
        Int8Folder fld(256, 18, FOLD_ROWS, true);
        fld.sample(hj);
        SharedBuf<i32> z_amx(size_t(FOLD_ROWS) * 18, false);
        SharedBuf<i32> z_lut(size_t(FOLD_ROWS) * 18, false);
        SharedBuf<i32> z_mtl(size_t(FOLD_ROWS) * 18, true);
        fld.fold_amx(wf_test.p, z_amx.p, FOLD_ROWS);
        fld.fold_cpu_lut_ref(wf_test.p, z_lut.p, FOLD_ROWS);
        fld.fold_bits(wf_test, z_mtl, FOLD_ROWS, false);
        for (size_t i = 0; i < size_t(FOLD_ROWS) * 18; ++i)
            SPLIFF_CHECK(z_amx[i] == z_lut[i] && z_amx[i] == z_mtl[i]);

        StreamMatrix36 sm("libspliff/amx_r36_test/v1", 7);
        StreamMatrix36 gpu("libspliff/amx_r36_test/v1", 7);
        gpu.use_metal = true;
        for (int r_col : {300, 4500}) {
            int m_cols = r_col == 300 ? 5 : 12, kb = 8;
            vector<u32> rnd(size_t(m_cols) * r_col * 64);
            hw.get(rnd.data(), rnd.size() * sizeof(u32), 131072 + u64(r_col));
            vector<i8> w_r36(rnd.size());
            for (size_t i = 0; i < rnd.size(); ++i)
                w_r36[i] = i8(int(rnd[i] % 85) - 42);
            // Force extremal `[-42, +42]` row to test full partial-sum range:
            for (int j = 0; j < 64; ++j)
                w_r36[j] = (j & 1) ? -42 : 42;
            vector<u64> t_amx, t_ref_unfolded;
            sm.commit_cols_fast_slots(w_r36, w_r36.size() - 19, m_cols, r_col, kb, t_amx);
            sm.commit_cols_scalar_ref(w_r36, w_r36.size() - 19, m_cols, r_col, kb, t_ref_unfolded, 0, false);
            vector<u64> t_gpu;
            gpu.commit_cols_fast_slots(w_r36, w_r36.size() - 19, m_cols, r_col, kb, t_gpu);
            SPLIFF_CHECK(t_gpu == t_ref_unfolded && t_amx == t_ref_unfolded);
            // Signed-byte callers outside the base-85 range use the exact fallback.
            w_r36[270 * 64] = -128;
            sm.commit_cols_fast_slots(w_r36, w_r36.size(), m_cols, r_col, kb, t_amx);
            sm.commit_cols_scalar_ref(w_r36, w_r36.size(), m_cols, r_col, kb, t_ref_unfolded);
            SPLIFF_CHECK(t_amx == t_ref_unfolded);
        }
        std::printf("[AMX-EXACT] Apple AMX (cblas_sgemm) == NEON/LUT/Scalar == Metal 4 BIT-EXACT (Bin1 + INT8 Fold + R_36)!\n");
    }

    {
        using namespace spliff;
        constexpr int block = StreamMatrix36::SHARED_BLK_RINGS;
        PlanarHop0Layout h0(stmt.shape, 0);
        SPLIFF_CHECK(h0.r_u2_raw > block + 7 && h0.r_u2_mid == h0.n_u2_blks * 48);
        OuterPublicKeys pk(0);
        vector<i8> w(size_t(h0.r_u3_start) * 64);
        array<u64, 6 * 64> zero{}, shifted{};
        commit_u2_planar(h0, pk, zk_seed, w, zero);
        size_t offset = size_t(h0.r_u2_start) * 64;
        w[offset + 7 * 64] = 1;
        w[offset + (block + 7) * 64] = -1;
        commit_u2_planar(h0, pk, zk_seed, w, shifted);
        SPLIFF_CHECK(shifted != zero);
        vector<u64> flat;
        pk.root_u2.commit_cols_fast_slots(w, size_t(h0.r_u2_raw) * 64, 1, h0.r_u2_raw, 6, flat, offset);
        SPLIFF_CHECK(std::any_of(flat.begin(), flat.end(), [](u64 x) { return x != 0; }));
        std::printf("[R36] Separate block images and absolute flat indices PASS!\n");
    }

    // 1. Verify `CPU == Metal 4 + AMX` bit-exact determinism (under `--fixed-zk-seed`) for BOTH `ZK-SPLIFF` & `ZK-FastBool`!
    spliff::ProverWorkspace ws_gpu(simon_cone, 256, 16384, true);
    spliff::ProverWorkspace ws_cpu(simon_cone, 256, 16384, false);
    spliff::VerifierWorkspace vws(simon_cone, 256, 16384);

    spliff::SuccinctProofWire pf_spliff_gpu = spliff::prove_cone_zk(ws_gpu, stmt, wit, 0, zk_seed);
    spliff::SuccinctProofWire pf_spliff_cpu = spliff::prove_cone_zk(ws_cpu, stmt, wit, 0, zk_seed);
    auto bytes_sp_gpu = pf_spliff_gpu.serialize();
    auto bytes_sp_cpu = pf_spliff_cpu.serialize();
    SPLIFF_CHECK(bytes_sp_gpu == bytes_sp_cpu);
    SPLIFF_CHECK(spliff::verify_cone_zk(vws, stmt, bytes_sp_gpu) == nullptr);
    std::printf("[DETERMINISM] ZK-SPLIFF CPU == Metal 4 BIT-EXACT (%zu bytes, %.2f KiB) ACCEPT!\n",
                bytes_sp_gpu.size(), bytes_sp_gpu.size() / 1024.0);

    // Verify [P0-6]: Default `prove_cone_zk(ws_gpu, stmt, wit, 0)` uses fresh `os_urandom_32()` entropy
    // so two proofs of the SAME `(stmt, wit)` produce COMPLETELY DISTINCT randomized `.spliff` bytes!
    {
        auto pf_rand1 = spliff::prove_cone_zk(ws_gpu, stmt, wit, 0).serialize();
        auto pf_rand2 = spliff::prove_cone_zk(ws_gpu, stmt, wit, 0).serialize();
        SPLIFF_CHECK(pf_rand1 != pf_rand2);
        SPLIFF_CHECK(spliff::verify_cone_zk(vws, stmt, pf_rand1) == nullptr);
        SPLIFF_CHECK(spliff::verify_cone_zk(vws, stmt, pf_rand2) == nullptr);
        std::printf("[ZK-ENTROPY] Default os_urandom_32() produces distinct valid proofs (P0-6 PASS)!\n");
    }

    spliff::SuccinctProofWire pf_fb_gpu = spliff::prove_cone_zk(ws_gpu, stmt, wit, 1, zk_seed);
    spliff::SuccinctProofWire pf_fb_cpu = spliff::prove_cone_zk(ws_cpu, stmt, wit, 1, zk_seed);
    auto bytes_fb_gpu = pf_fb_gpu.serialize();
    auto bytes_fb_cpu = pf_fb_cpu.serialize();
    SPLIFF_CHECK(bytes_fb_gpu == bytes_fb_cpu);
    SPLIFF_CHECK(spliff::verify_cone_zk(vws, stmt, bytes_fb_gpu) == nullptr);
    std::printf("[DETERMINISM] ZK-FastBool (Degree-3 ZeroCheck) CPU == Metal 4 BIT-EXACT (%zu bytes, %.2f KiB) ACCEPT!\n",
                bytes_fb_gpu.size(), bytes_fb_gpu.size() / 1024.0);

    // 2. Run Active Cryptographic Forgery Controls (P0-1..P0-5):
    run_active_forgery_tests(simon_cone, ws_gpu, vws, stmt, wit, zk_seed);

    // 3. Run 15 Explicit Negative Fault-Injection Controls (`15/15` MUST REJECT!):
    int controls_passed = 0;
    auto expect_reject = [&](const char *name, const spliff::PublicStatement &st,
                             const std::vector<spliff::u8> &raw) {
        const char *err = spliff::verify_cone_zk(vws, st, raw);
        if (err == nullptr) {
            std::fprintf(stderr, "FATAL: Negative control '%s' FALSELY ACCEPTED!\n", name);
            std::exit(1);
        }
        std::printf("  [REJECT %2d/15] %-44s -> %s\n", ++controls_passed, name, err);
    };

    {
        auto bad = pf_spliff_gpu;
        bad.z_terminal[0] += 1;
        expect_reject("1_terminal_witness_coord_flip", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.stage1_masked_claim.a ^= 1ULL;
        expect_reject("2_lied_gram_stage1_claim", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.stage1_end.y.a = (bad.stage1_end.y.a + 1ULL) % spliff::PRIME61;
        expect_reject("3_v6_linear_sum_violation", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.hop0_lifts[0] = (bad.hop0_lifts[0] + 1ULL) % spliff::Q36;
        expect_reject("4_bin1_half_integer_lift_cheat", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.u1_pre_j[0] = (bad.u1_pre_j[0] + 1ULL) % spliff::Q36;
        expect_reject("5_mutated_u1_pre_j_root", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.u_libra[0] = (bad.u_libra[0] + 1ULL) % spliff::Q36;
        expect_reject("6_mutated_u_libra_root", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.u2_post_j[0] = (bad.u2_post_j[0] + 1ULL) % spliff::Q36;
        expect_reject("7_mutated_u2_post_j_root", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.u3_post_s1[0] = (bad.u3_post_s1[0] + 1ULL) % spliff::Q36;
        expect_reject("8_mutated_u3_post_s1_root", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.stage1_rounds[3].leading.a = (bad.stage1_rounds[3].leading.a + 1ULL) % spliff::PRIME61;
        expect_reject("9_mutated_stage1_round_poly", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        std::swap(bad.stage1_end.x, bad.stage1_end.y);
        expect_reject("10_swapped_transpose_factors", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        bad.z_terminal[7] = vws.spec_spliff.leaf_linf_bound + 1;
        expect_reject("11_terminal_linf_bound_exceeded", stmt, bad.serialize());
    }
    {
        auto bad = pf_spliff_gpu;
        spliff::i64 hi_ok = vws.spec_spliff.leaf_linf_bound - 1000;
        std::fill(bad.z_terminal.begin(), bad.z_terminal.end(), hi_ok);
        expect_reject("12_terminal_l2_bound_exceeded", stmt, bad.serialize());
    }
    {
        auto bad_stmt = stmt;
        bad_stmt.pub.back() ^= 1ULL;
        expect_reject("13_wrong_public_statement_digest", bad_stmt, bytes_sp_gpu);
    }
    {
        auto bad = pf_spliff_gpu;
        bad.cone_sha256[0] ^= 0x01;
        expect_reject("14_wrong_cone_sha256_binding", stmt, bad.serialize());
    }
    {
        auto trailing = bytes_sp_gpu;
        trailing.push_back(0x00);
        const char *err_tr = spliff::verify_cone_zk(vws, stmt, trailing);
        SPLIFF_CHECK(err_tr != nullptr);

        // 3-Circuit Heterogeneous DAG (`sha256` [256 pub in, 512 secret msg] -> `simon128` [64 pub edge in, 64 secret key/nonce] -> `rv64im` [64 pub edge in, 128 secret regs]):
        auto sha_c = spliff::ConeDesc::load(cones_dir / "sha256.cone"); // pub_in_bits = 256
        auto sim_c = simon_cone.with_pub_inputs(64); // 64 bits chained from SHA-256 output, 64 bits PRIVATE!
        auto rv_c = spliff::ConeDesc::load(cones_dir / "rv64im.cone").with_pub_inputs(64); // 64 bits chained from SIMON, 128 bits PRIVATE!

        std::vector<spliff::DagNodePublic> nodes(3);
        std::vector<spliff::WitnessInputs> dag_wits(3);
        spliff::generate_instance_and_witness(sha_c, 256, 16384, 101, nodes[0].stmt, dag_wits[0]);
        nodes[0].cone = sha_c;
        nodes[0].vk = spliff::VerificationKey::from_cone_desc(sha_c, 256, 16384);

        spliff::generate_instance_and_witness(sim_c, 256, 16384, 102, nodes[1].stmt, dag_wits[1]);
        nodes[1].cone = sim_c;
        nodes[1].vk = spliff::VerificationKey::from_cone_desc(sim_c, 256, 16384);

        spliff::generate_instance_and_witness(rv_c, 256, 16384, 103, nodes[2].stmt, dag_wits[2]);
        nodes[2].cone = rv_c;
        nodes[2].vk = spliff::VerificationKey::from_cone_desc(rv_c, 256, 16384);

        std::vector<spliff::DagEdgeTie> edges;
        spliff::chain_dag_public_edges(nodes[0].stmt, 0, 0, nodes[1].cone, nodes[1].stmt,
                                       dag_wits[1], 1, 0, 64, edges, 16);
        spliff::chain_dag_public_edges(nodes[1].stmt, 1, 0, nodes[2].cone, nodes[2].stmt,
                                       dag_wits[2], 2, 0, 64, edges, 16);

        spliff::HeterogeneousDagProver dprov(256, true);
        spliff::HeterogeneousDagVerifier dver(256);
        auto dag_pf = dprov.prove(nodes, dag_wits, edges, zk_seed);
        auto dag_bytes = dag_pf.serialize();
        SPLIFF_CHECK(dver.verify(nodes, edges, dag_bytes) == nullptr);

        auto broken_nodes = nodes;
        broken_nodes[1].stmt.pub[0] ^= 1ULL;
        const char *err_dag = dver.verify(broken_nodes, edges, dag_bytes);
        if (err_dag == nullptr) {
            std::fprintf(stderr, "FATAL: Broken DAG edge tie ACCEPTED!\n");
            return 1;
        }
        std::printf("  [REJECT %2d/15] %-44s -> trailing=%s, dag_edge=%s\n",
                    ++controls_passed, "15_trailing_byte_and_broken_dag_edge_tie", err_tr, err_dag);
        std::printf("[DAG3] 3-Circuit Heterogeneous DAG (sha256 + simon128 + rv64im) proof_bytes=%zu (%.2f KiB) ACCEPT!\n",
                    dag_bytes.size(), dag_bytes.size() / 1024.0);
    }

    std::printf("[SELFTEST] ALL 15/15 FAULT CONTROLS + 3 ACTIVE FORGERY TESTS + CPU==METAL4 + DAG3 PASSED!\n");
    return 0;
}

int main(int argc, char **argv) {
    fs::path cone_path;
    fs::path cones_dir = "../cones";
    fs::path pub_out;
    fs::path proof_out;
    std::string arm_str = "spliff";
    std::string backend_str = "metal";
    int arity_k = 256;
    int instances = 16384;
    spliff::u32 seed = 17;
    bool mode_selftest = false;
    bool mode_dag3 = false;
    bool check_det = false;
    bool fixed_zk_seed = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cone" && i + 1 < argc) cone_path = argv[++i];
        else if (a == "--cones-dir" && i + 1 < argc) cones_dir = argv[++i];
        else if (a == "--public-out" && i + 1 < argc) pub_out = argv[++i];
        else if (a == "--proof-out" && i + 1 < argc) proof_out = argv[++i];
        else if (a == "--arm" && i + 1 < argc) arm_str = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend_str = argv[++i];
        else if (a == "--k" && i + 1 < argc) arity_k = std::atoi(argv[++i]);
        else if (a == "--instances" && i + 1 < argc) instances = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = spliff::u32(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--fixed-zk-seed") fixed_zk_seed = true;
        else if (a == "--selftest") mode_selftest = true;
        else if (a == "--dag3") mode_dag3 = true;
        else if (a == "--check-determinism") { check_det = true; fixed_zk_seed = true; }
        else {
            std::fprintf(stderr,
                "Usage:\n"
                "  %s --cone <path> [--arm spliff|fastbool] [--k 64|256|1024] [--instances N]\n"
                "     [--backend metal|cpu] [--fixed-zk-seed] [--check-determinism]\n"
                "     --public-out <pub> --proof-out <proof>\n"
                "  %s --dag3 [--cones-dir <dir>] [--k 256] [--instances 16384] --public-out <pub> --proof-out <proof>\n"
                "  %s --selftest [--cones-dir <dir>]\n",
                argv[0], argv[0], argv[0]);
            return 2;
        }
    }

    fs::path metal_path;
#ifdef SPLIFF_ENABLE_METAL
    metal_path = resolve_metal_shader_path(argv[0]);
    bool use_metal = (backend_str == "metal");
    if (use_metal || mode_selftest || check_det)
        spliff::metal_ctx().init(metal_path);
#else
    bool use_metal = false;
#endif

    if (mode_selftest)
        return run_selftest(cones_dir, metal_path);

    // [P0-6 FIX]: Default to OS cryptographic randomness (`os_urandom_32()`) unless `--fixed-zk-seed` is explicitly passed!
    std::array<spliff::u8, 32> zk_seed = spliff::os_urandom_32();
    if (fixed_zk_seed) {
        spliff::Hash hs("libspliff/cli_fixed_test_zk_seed/v3");
        hs.put(seed);
        hs.put(arity_k);
        hs.put(instances);
        zk_seed = hs.digest();
    }

    if (mode_dag3) {
        if (pub_out.empty() || proof_out.empty()) {
            std::fprintf(stderr, "--dag3 requires --public-out and --proof-out\n");
            return 2;
        }
        std::vector<std::vector<spliff::u8>> raw_cones(3);
        raw_cones[0] = spliff::read_binary_file(cones_dir / "sha256.cone");
        raw_cones[1] = spliff::read_binary_file(cones_dir / "simon128.cone");
        raw_cones[2] = spliff::read_binary_file(cones_dir / "rv64im.cone");

        std::vector<spliff::DagNodePublic> nodes(3);
        std::vector<spliff::WitnessInputs> dag_wits(3);
        nodes[0].cone = spliff::ConeDesc::from_bytes(raw_cones[0]); // 256 pub IV, 512 secret msg
        nodes[1].cone = spliff::ConeDesc::from_bytes(raw_cones[1]).with_pub_inputs(64);
        nodes[2].cone = spliff::ConeDesc::from_bytes(raw_cones[2]).with_pub_inputs(64);
        for (int v = 0; v < 3; ++v) {
            nodes[v].vk = spliff::VerificationKey::from_cone_desc(nodes[v].cone, arity_k, instances);
            spliff::generate_instance_and_witness(nodes[v].cone, arity_k, instances,
                                                  seed + spliff::u32(v * 31),
                                                  nodes[v].stmt, dag_wits[v]);
        }
        std::vector<spliff::DagEdgeTie> edges;
        spliff::chain_dag_public_edges(nodes[0].stmt, 0, 0, nodes[1].cone, nodes[1].stmt,
                                       dag_wits[1], 1, 0, 64, edges, 16);
        spliff::chain_dag_public_edges(nodes[1].stmt, 1, 0, nodes[2].cone, nodes[2].stmt,
                                       dag_wits[2], 2, 0, 64, edges, 16);

        spliff::HeterogeneousDagProver dprov(arity_k, use_metal);
        spliff::StageTimings tm{};
        auto pf = dprov.prove(nodes, dag_wits, edges, zk_seed, &tm);
        auto pf_bytes = pf.serialize();
        auto pub_bytes = spliff::serialize_dag_public_bundle(arity_k, raw_cones, nodes, edges);
        spliff::write_binary_file(pub_out, pub_bytes);
        spliff::write_binary_file(proof_out, pf_bytes);

        std::printf(
            "PROVED_DAG3 backend=%s k=%d instances_per_node=%d nodes=3 edges=%zu "
            "proof_bytes=%zu (%.2f KiB) trace_ms=%.2f commit_ms=%.2f proj_ms=%.2f "
            "gram_ms=%.2f fold_ms=%.2f sumcheck_ms=%.2f tie_ms=%.2f outer_cap_ms=%.2f total_prove_ms=%.2f\n",
            backend_str.c_str(), arity_k, instances, edges.size(),
            pf_bytes.size(), pf_bytes.size() / 1024.0,
            tm.trace_ms, tm.commit_ms, tm.proj_ms, tm.gram_ms, tm.fold_ms,
            tm.sumcheck_ms, tm.tie_ms, tm.outer_cap_ms, tm.total_prove_ms);
        return 0;
    }

    if (cone_path.empty() || pub_out.empty() || proof_out.empty()) {
        std::fprintf(stderr, "Single-circuit mode requires --cone, --public-out, and --proof-out\n");
        return 2;
    }
    spliff::u8 arm_mode = (arm_str == "fastbool") ? 1 : 0;
    auto raw_cone = spliff::read_binary_file(cone_path);
    auto cone = spliff::ConeDesc::from_bytes(raw_cone);
    spliff::PublicStatement stmt;
    spliff::WitnessInputs wit;
    spliff::generate_instance_and_witness(cone, arity_k, instances, seed, stmt, wit);

    spliff::ProverWorkspace ws(cone, arity_k, instances, use_metal);
    spliff::StageTimings tm{};
    auto pf = spliff::prove_cone_zk(ws, stmt, wit, arm_mode, zk_seed, &tm);
    auto pf_bytes = pf.serialize();

    if (check_det) {
        spliff::ProverWorkspace ws_other(cone, arity_k, instances, !use_metal);
        auto pf_other = spliff::prove_cone_zk(ws_other, stmt, wit, arm_mode, zk_seed);
        SPLIFF_CHECK(pf_other.serialize() == pf_bytes);
    }

    auto pub_bytes = spliff::serialize_single_public_bundle(raw_cone, cone.pub_in_bits, stmt);
    spliff::write_binary_file(pub_out, pub_bytes);
    spliff::write_binary_file(proof_out, pf_bytes);

    std::printf(
        "PROVED cone=%s arm=%s backend=%s k=%d instances=%d pub_in_bits=%u priv_in_bits=%u "
        "proof_bytes=%zu (%.2f KiB) pub_bytes=%zu trace_ms=%.2f commit_ms=%.2f proj_ms=%.2f "
        "gram_ms=%.2f fold_ms=%.2f sumcheck_ms=%.2f tie_ms=%.2f outer_cap_ms=%.2f total_prove_ms=%.2f\n",
        cone.key.c_str(), arm_mode == 0 ? "ZK-SPLIFF" : "ZK-FastBool",
        backend_str.c_str(), arity_k, instances, cone.pub_in_bits, cone.inputs - cone.pub_in_bits,
        pf_bytes.size(), pf_bytes.size() / 1024.0, pub_bytes.size(),
        tm.trace_ms, tm.commit_ms, tm.proj_ms, tm.gram_ms, tm.fold_ms,
        tm.sumcheck_ms, tm.tie_ms, tm.outer_cap_ms, tm.total_prove_ms);
    return 0;
}
