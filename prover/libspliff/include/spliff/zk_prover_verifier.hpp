#pragma once
#include "block_pins.hpp"
#include "streamed_relation.hpp"
#include <optional>

namespace spliff {

// ============================================================================
// Complete End-to-End `prove_cone_zk` & Standalone Zero-GPU `verify_cone_zk`
//   Enforces ALL [P0-1..P0-6], [P1-1..P1-3], and [Fable S1/Z2/Z3] Audit Fixes!
// ============================================================================

struct ProverWorkspace {
    const ConeDesc &cone;
    WorkloadShape shape;
    bool use_metal = false;
    SharedBlockB4Key b4_key;
    SharedBlockBin1 bin1_key;
    OuterCascadeSpec spec_spliff;
    OuterCascadeSpec spec_fastbool;
    OuterPublicKeys pk_spliff;
    OuterPublicKeys pk_fastbool;

    const StreamedRelation *relation = nullptr;
    // For a streamed relation the first opening rebuilds its bridge weights
    // in tiles of this many rings and answers this many sumcheck rounds
    // from them. Zero rounds picks the count that keeps both field tables
    // within about 1 GiB.
    int opening_tile_rings = 4096;
    int opening_rounds = 0;
    bool compact_digits = true;
    std::function<void()> on_trace_done;
    explicit ProverWorkspace(const StreamedRelation &rel, bool metal = false)
        : cone(rel.descriptor), shape(rel.shape), use_metal(metal),
          b4_key(shape.Rank, metal, metal && shape.K == 64), bin1_key(metal),
          spec_spliff(rel.spec()), pk_spliff(spec_spliff.steps.size(), metal), pk_fastbool(0), relation(&rel) {}

    ProverWorkspace(const ConeDesc &c, int arity_k, int total_instances, bool metal)
        : cone(c), shape(c, arity_k, total_instances), use_metal(metal),
          b4_key(shape.Rank, metal), bin1_key(metal),
          spec_spliff(make_planar_cascade_spec(PlanarHop0Layout(shape, 0), arity_k, shape.bits + 1, 2)),
          spec_fastbool(make_planar_cascade_spec(PlanarHop0Layout(shape, 1), arity_k,
                                                shape.bits + std::countr_zero(unsigned(arity_k)) + 1, 3)),
          pk_spliff(spec_spliff.steps.size(), metal), pk_fastbool(spec_fastbool.steps.size(), metal) {}
};

inline void split_fp3_6limbs(Fp3 f, i64 *out6) {
    u64 c3[3] = {f.a, f.b, f.c};
    for (int i = 0; i < 3; ++i) {
        out6[2 * i + 0] = i64(c3[i] & 0x7fffffffULL);
        out6[2 * i + 1] = i64(c3[i] >> 31);
    }
}

inline vector<i8> commit_libra_bank(const PlanarLibraBankLayout &bank, const OuterPublicKeys &pk,
                                     const LibraMaskFp3 &s1, const vector<LibraMaskK0> &masks,
                                     const array<u8, 32> &seed, array<u64, 10 * 64> &root) {
    SPLIFF_CHECK(bank.s1_rings == bank.coeff_rings(s1.n_vars, s1.max_deg));
    vector<i8> digits(size_t(bank.total()) * 64);
    vector<i64> limbs(size_t(bank.s1_rings / 5) * 64);
    for (int v = 0; v < s1.n_vars; ++v)
        for (int deg = 0; deg <= s1.max_deg; ++deg)
            split_fp3_6limbs(s1.coeffs[v][deg], &limbs[(v * (s1.max_deg + 1) + deg) * 6]);
    for (int blk = 0; blk < bank.s1_rings / 5; ++blk)
        pack_ring_planar_i64(&limbs[blk * 64], 5, &digits[size_t(blk * 5) * 64]);
    bank.pack(masks, digits);
    Hash hul(PC_WIRE_PREFIX "/ulibra_lhl/v3");
    hul.bytes(seed.data(), seed.size());
    vector<u32> rnd(bank.R_ULIB_LHL * 64);
    hul.get(rnd.data(), rnd.size() * sizeof(u32), 0);
    for (size_t j = 0; j < rnd.size(); ++j)
        digits[size_t(bank.blind_offset()) * 64 + j] = i8(int(rnd[j] % 85) - 42);
    pack_otp_7coords_planar(hul, &digits[size_t(bank.otp_offset()) * 64]);
    vector<u64> image;
    pk.root_ulibra.commit_cols_fast_slots(digits, size_t(bank.committed()) * 64,
                                         1, bank.committed(), 10, image);
    std::copy_n(image.begin(), root.size(), root.begin());
    return digits;
}

inline void compute_disjoint_mask_coeffs(std::span<const Fp3> r_s1, Fp3 &r_top_out,
                                         Fp3 &coeff_p_out, Fp3 &coeff_q_out) {
    int n_s1 = int(r_s1.size());
    SPLIFF_CHECK(n_s1 >= 2);
    int base_bits = n_s1 - 1;
    r_top_out = r_s1[base_bits];
    Fp3 mid_zero = Fp3::one();
    for (int i = 1; i < base_bits; ++i)
        mid_zero = mid_zero * (Fp3::one() - r_s1[i]);
    coeff_p_out = r_top_out * (Fp3::one() - r_s1[0]) * mid_zero;
    coeff_q_out = r_top_out * r_s1[0] * mid_zero;
}

inline Fp3 eval_eq_point_fp3(std::span<const Fp3> tau, std::span<const Fp3> r) {
    SPLIFF_CHECK(tau.size() == r.size());
    Fp3 p = Fp3::one();
    for (size_t i = 0; i < tau.size(); ++i)
        p = p * (tau[i] * r[i] + (Fp3::one() - tau[i]) * (Fp3::one() - r[i]));
    return p;
}

} // namespace spliff

#include "streamed_block_fold.hpp"

namespace spliff {

// ============================================================================
// Prover: `prove_cone_zk`
//   - [P0-5 FIX]: Takes `PublicStatement` + secret `WitnessInputs` separately!
//   - [P0-6 FIX]: Uses `os_urandom_32()` by default!
// ============================================================================
inline SuccinctProofWire prove_cone_zk(
    ProverWorkspace &ws, const PublicStatement &stmt, const WitnessInputs &witness,
    u8 arm_mode, const array<u8, 32> &zk_seed = os_urandom_32(),
    StageTimings *timings_out = nullptr, const B4PrefixBuilder &make_prefix = {}, const ReadTraceBlock &read = {}, B4Prefix *published = nullptr) {
    const auto *rel = ws.relation;
    SPLIFF_CHECK(bool(read) == bool(rel) && (!rel || arm_mode == 0));
    if (rel && rel->v8 == StreamedRelation::V8::SharedRows && !published && !make_prefix)
        return prove_streamed_block_fold_zk(ws, stmt, read, zk_seed, timings_out);

    const auto &cone = ws.cone;
    const auto &sh = ws.shape;
    const bool cpu = !ws.use_metal;
    const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank, cw = 512 * Rank;
    const int blind_rings = ws.b4_key.blind_rings; // 2 * Rank ([Z3 FIX]!)
    const auto &spec = (arm_mode == 0) ? ws.spec_spliff : ws.spec_fastbool;
    const auto &pk = (arm_mode == 0) ? ws.pk_spliff : ws.pk_fastbool;
    PlanarHop0Layout h0 = rel ? rel->layout() : PlanarHop0Layout(sh, arm_mode);

    if (!rel) {
        i128 max_vp = i128(cone.max_reduced_l1) * i128(sh.z_max);
        i128 max_res = i128(sh.m) * max_vp * max_vp + i128(K) * K * 127 * 127 * sh.m;
        SPLIFF_CHECK(2 * max_res < i128(PRIME61));
    }

    StageTimings tm{};
    double t_all = now_ms(), t0 = t_all;
    auto lap = [&](double &acc) {
        double now = now_ms();
        acc += now - t0;
        t0 = now;
    };

    SuccinctProofWire proof;
    proof.arm_mode = arm_mode;
    proof.arity_k = u16(K);
    proof.total_instances = u32(sh.total_instances);
    proof.cone_sha256 = cone.cone_sha256;

    // 1. `.cone`-driven 64-way bit-sliced trace (`W, V`) from `(stmt, secret witness)`:
    int batch_rows = rel ? sh.H_blk : sh.m_padded;
    int batches = sh.m_padded / batch_rows;
    int stride = batch_rows / sh.H_blk;
    size_t words32_col = size_t(batch_rows) / 32;
    SharedBuf<u32> w_bits(size_t(K) * words32_col, ws.use_metal);
    // Streamed W and V are consumed on separate passes.
    SharedBuf<u32> v_storage(rel ? 0 : size_t(K) * words32_col, ws.use_metal);
    auto &v_bits = rel ? w_bits : v_storage;
    if (!rel) trace_cone_with_witness(cone, stmt, witness, w_bits.p, v_bits.p);
    lap(tm.trace_ms);

    int tot_blocks = K * stride;
    const int tile = rel && cpu ? std::min(tot_blocks, 64) : tot_blocks;
    SPLIFF_CHECK(tot_blocks % tile == 0);
    SharedBuf<u32> c_blocks(size_t(tile) * cw, ws.use_metal);
    SharedBuf<u32> wt_scratch(ws.b4_key.column_kernel ? 0 : size_t(256 * 8) * tile, ws.use_metal);
#ifdef SPLIFF_ENABLE_METAL
    // Co-Shard 1: Launch 38-Core Metal 4 GPU `B4 commit` asynchronously while CPU/AMX computes `u_libra` + CDT-7 `r_mlwe`!
    id<MTLCommandBuffer> cb_b4_pre = nil;
    if (!rel && !cpu)
        cb_b4_pre = ws.b4_key.commit_blocks_async(w_bits, tile, c_blocks, wt_scratch);
#endif

    // 2. Pre-sample ALL Libra HVZK polynomial coefficients (deg-2 for SPLIFF, deg-3 for FastBool ZeroCheck!)
    int log_k = std::countr_zero(unsigned(K));
    int s1_base_bits = (arm_mode == 0) ? sh.bits : (sh.bits + log_k);
    int n_s1_rounds = s1_base_bits + 1;
    int s1_deg = (arm_mode == 0) ? 2 : 3;
    SPLIFF_CHECK(n_s1_rounds <= PlanarLibraBankLayout::MAX_S1_VARS);

    LibraMaskFp3 libra_s1(n_s1_rounds, zk_seed, s1_deg);
    vector<LibraMaskK0> libras_k0(spec.steps.size());
    for (size_t st = 0; st < spec.steps.size(); ++st) {
        const auto &sp = spec.steps[st];
        int nv = 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                 int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
        SPLIFF_CHECK(nv <= PlanarLibraBankLayout::MAX_K0_VARS);
        libras_k0[st] = LibraMaskK0(nv, zk_seed, int(100 + st));
    }

    auto ulibra_planar = commit_libra_bank(spec.bank, pk, libra_s1, libras_k0, zk_seed, proof.u_libra);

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

    // 3. Shared-block B4 commitment `C` + Rectangular `Rank x (2*Rank)` CDT-7 MLWE blinding -> 2-tier `u_1`!
    StreamedDigits w0_planar(h0, K, h0.shared_v8 && ws.compact_digits);
    vector<i32> r_mlwe(size_t(tot_blocks) * blind_rings * 256);
    auto coins = [&](int batch) {
        Hash hm(PC_WIRE_PREFIX "/s1_mlwe_seed/v3");
        hm.bytes(zk_seed.data(), 32);
        if (rel) hm.put(batch);
        auto seed = hm.digest();
        if (rel && published && rel->prefix_coins && size_t(batch) * tot_blocks * cw < published->images.size())
            seed = rel->prefix_coins(batch, {w_bits.p, w_bits.n});
        if (h0.shared_v8) {
            streamed_b4_coins(seed, r_mlwe);
            return;
        }
        CdtGaussianSampler cdt_s1(seed);
        array<i64, 4096> tmp_g;
        for (size_t off = 0; off < r_mlwe.size(); off += tmp_g.size()) {
            size_t n = std::min(tmp_g.size(), r_mlwe.size() - off);
            cdt_s1.fill_gaussian(tmp_g.data(), n, 7);
            std::copy_n(tmp_g.begin(), n, r_mlwe.begin() + off);
        }
    };
    {
        for (int batch = 0; batch < batches; ++batch) {
            if (rel) read(false, batch, {w_bits.p, w_bits.n});
#ifdef SPLIFF_ENABLE_METAL
            // This batch has its own immutable W until both consumers finish.
            if (rel && !cpu)
                cb_b4_pre = ws.b4_key.commit_blocks_async(w_bits, tile, c_blocks, wt_scratch);
#endif
            coins(batch);
            for (int first = 0; first < tot_blocks; first += tile) {
#ifdef SPLIFF_ENABLE_METAL
                if (cb_b4_pre != nil) {
                    [cb_b4_pre waitUntilCompleted];
                    SPLIFF_CHECK(cb_b4_pre.status == MTLCommandBufferStatusCompleted);
                    cb_b4_pre = nil;
                } else
#endif
                {
                    SharedBuf<u32> slice;
                    slice.p = w_bits.p + size_t(first) * 2048;
                    slice.n = size_t(tile) * 2048;
                    ws.b4_key.commit_blocks(cpu ? slice : w_bits, tile, c_blocks, cpu, wt_scratch);
                }
                par_for(tile, [&](int local) {
                    int ab = first + local;
                    int a = ab / stride, b = batch * stride + ab % stride;
                    u32 *src = &c_blocks[size_t(local) * cw];
                    ws.b4_key.add_mlwe_blinding(&r_mlwe[size_t(ab) * blind_rings * 256], src);
                    for (int cg = 0; cg < cw / 64; ++cg) {
                        size_t dst = ((size_t(b) * K + a) * (cw / 64) + cg) * 5;
                        w0_planar.put_image(dst, src + cg * 64);
                    }
                });
                size_t offset = (size_t(batch) * tot_blocks + first) * cw;
                if (published && offset < published->images.size()) {
                    SPLIFF_CHECK(published->images.size() % (size_t(tot_blocks) * cw) == 0);
                    std::copy_n(c_blocks.p, c_blocks.n, published->images.data() + offset);
                }
            }
        }
    }
    if (rel) {
        c_blocks = {};
        wt_scratch = {};
    }
    pack_ring_planar_i64(u1_masks_64, 5, &w0_planar[size_t(h0.r_u1_c) * 64]);
    commit_two_tier_planar(pk.root_u1_blk, pk.root_u1, 0, h0.r_u1_raw, h0.n_u1_blks,
                           h0.r_u1_mid, h0.r_u1_top_tot, PC_WIRE_PREFIX "/u1_lhl/v3",
                           zk_seed, w0_planar, proof.u1_pre_j);
    lap(tm.commit_ms);

    // 4. Absorb `(u1_pre_j, u_libra)`, squeeze & expand `J_blk` (`4 MiB`), and project `Y`:
    TranscriptV2 tr;
    B4Prefix prefix;
    if (published && !published->bind(tr, sh)) throw std::runtime_error("invalid streamed prefix");
    if (make_prefix) {
        SPLIFF_CHECK(!rel && !published);
        prefix = make_prefix(sh, {c_blocks.p, c_blocks.n}, {w_bits.p, w_bits.n}, r_mlwe);
        if (!prefix.bind(tr, sh)) throw std::runtime_error("invalid B4 prefix");
    }
    Hash j_seed = tr.bind_u1(cone, stmt, arm_mode, proof.u1_pre_j, proof.u_libra);
    ws.bin1_key.expand(j_seed);
    int g_ring0 = h0.r_u2_start + h0.r_u2_y;
    vector<i64> g_flat(size_t(h0.r_u2_g / 5) * 64, 0LL);
    SharedBuf<u32> gram_mat(arm_mode == 0 ? size_t(K) * K : 1, ws.use_metal);
    bool gram_already_computed = false;
    {
#ifdef SPLIFF_ENABLE_METAL
        // Co-Shard 2: Launch 38-Core Metal 4 GPU `gram_popcnt` on `v_bits` asynchronously while
        // Apple AMX (`cblas_sgemm`) concurrently computes `Bin1` (`Y = J_blk * W`) over zero-copy shared memory!
        id<MTLCommandBuffer> cb_gram_co = nil;
        if (!rel && !cpu && arm_mode == 0 && has_apple_amx())
            cb_gram_co = compute_gram_async(v_bits, batch_rows, K, gram_mat);
#endif
        auto coeff = ColumnBus::weights(j_seed, rel ? rel->bus.width() * ColumnBus::reps : 0);
        SharedBuf<i32> y_blocks(size_t(tot_blocks) * 256, ws.use_metal);
        for (int batch = 0; batch < batches; ++batch) {
            if (rel) {
                read(false, batch, {w_bits.p, w_bits.n});
                rel->bus.project(sh, batch, w_bits.p, coeff, g_flat);
            }
#ifdef SPLIFF_ENABLE_METAL
            if (cb_gram_co != nil)
                ws.bin1_key.project_blocks_amx(w_bits, tot_blocks, y_blocks);
            else
#endif
                ws.bin1_key.project_blocks(w_bits, tot_blocks, y_blocks, cpu);
            par_for(tot_blocks, [&](int ab) {
                int a = ab / stride, b = batch * stride + ab % stride;
                int y_base = h0.r_u2_start + (a * B + b) * 12;
                for (int rg = 0; rg < 4; ++rg) {
                    i64 vals[64];
                    std::copy_n(y_blocks.p + size_t(ab) * 256 + rg * 64, 64, vals);
                    pack_ring_planar_i64(vals, 3, &w0_planar[size_t(y_base + rg * 3) * 64]);
                }
            });
        }
        if (rel) rel->bus.check(K, coeff, g_flat);
        lap(tm.proj_ms);
#ifdef SPLIFF_ENABLE_METAL
        if (cb_gram_co != nil) {
            [cb_gram_co waitUntilCompleted];
            SPLIFF_CHECK(cb_gram_co.status == MTLCommandBufferStatusCompleted);
            finalize_gram_symmetric(K, gram_mat);
            for (int i = 0; i < K * K; ++i)
                g_flat[i] += gram_mat[i];
            gram_already_computed = true;
        }
#endif
    }

    auto pack_and_commit_u2 = [&]() {
        int n_g_blocks64 = h0.r_u2_g / 5;
        for (int gb = 0; gb < n_g_blocks64; ++gb)
            pack_ring_planar_i64(&g_flat[gb * 64], 5, &w0_planar[size_t(g_ring0 + gb * 5) * 64]);

        commit_u2_planar(h0, pk, zk_seed, w0_planar, proof.u2_post_j);
    };

    Int8Folder folder(K, T, sh.m_padded, ws.use_metal);
    SharedBuf<i32> z_folded(size_t(batch_rows) * T, ws.use_metal);
    auto pack_fold = [&](int batch) {

        par_for(T, [&](int t) {
            for (int rb = 0; rb < batch_rows / 64; ++rb) {
                i64 vals[64];
                for (int e = 0; e < 64; ++e)
                    vals[e] = z_folded[size_t(rb * 64 + e) * T + t];
                int base = h0.r_z_start + (t * (sh.m_padded / 64) + batch * (batch_rows / 64) + rb) * 3;
                w0_planar.put_fold(base, vals);
            }
        });
        par_for(stride * T, [&](int bt) {
            int b = bt / T, t = bt % T;
            vector<i64> fold(blind_rings * 256);
            for (int a = 0; a < K; ++a) {
                i64 al = folder.alpha[a * T + t];
                auto rm = &r_mlwe[size_t(a * stride + b) * blind_rings * 256];
                for (int j = 0; j < blind_rings * 256; ++j) fold[j] += al * rm[j];
            }
            int base = h0.r_rfold_start + (batch * stride * T + bt) * blind_rings * 4 * 6;
            for (int rg = 0; rg < blind_rings * 4; ++rg)
                pack_ring_planar_i64(&fold[rg * 64], 6, &w0_planar[size_t(base + rg * 6) * 64]);
        });
    };
    vector<Fp3> mix_a, mix_d, gamma_out(sh.outputs), gamma_tie(sh.pub_ties);
    Fp3 gamma_v6 = Fp3::zero();
    vector<Fp3> r_s1(n_s1_rounds);
    vector<Fp3> r_fastbool_col, tau_fb;
    Fp3 eq_tau_at_r_fb = Fp3::zero();
    Fp3 running_s1 = Fp3::zero();

    if (arm_mode == 0) {
        if (!gram_already_computed) {
            for (int batch = 0; batch < batches; ++batch) {
                if (rel) read(true, batch, {v_bits.p, v_bits.n});
                compute_gram(v_bits, batch_rows, K, gram_mat, cpu);
                for (int i = 0; i < K * K; ++i) g_flat[i] += gram_mat[i];
            }
        }
        pack_and_commit_u2();
        lap(tm.gram_ms);
        tr.bind_u2_and_sample_alpha(proof.u2_post_j, folder);
        if (rel && !rel->fits_field(folder)) throw std::runtime_error("prime61_wrap_guard");
        SharedBuf<i32> v_fold_storage(rel ? 0 : size_t(batch_rows) * T, ws.use_metal);
        auto &v_folded = rel ? z_folded : v_fold_storage;
        if (!rel) {
#ifdef SPLIFF_ENABLE_METAL
            // Co-Shard 3: Launch 38-Core Metal 4 GPU `fold(v_bits)` asynchronously while
            // Apple AMX (`cblas_sgemm`) concurrently computes `fold_amx(w_bits)` over zero-copy shared memory!
            if (!cpu && has_apple_amx()) {
                id<MTLCommandBuffer> cb_vf = folder.fold_bits_async(v_bits, v_folded, batch_rows);
                folder.fold_amx(w_bits.p, z_folded.p, batch_rows);
                [cb_vf waitUntilCompleted];
                SPLIFF_CHECK(cb_vf.status == MTLCommandBufferStatusCompleted);
            } else
#endif
            {
                folder.fold_bits(w_bits, z_folded, batch_rows, cpu);
                folder.fold_bits(v_bits, v_folded, batch_rows, cpu);
            }
        }
        if (rel) t0 = now_ms();
        else lap(tm.fold_ms);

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
                raw_s1_claim = raw_s1_claim + wg * Fp3::from(g_flat[a * K + b]);
            }
        if (rel) {
            gram_mat = {};
            vector<i64>().swap(g_flat);
        }
        proof.stage1_masked_claim = raw_s1_claim + libra_s1.hypercube_sum();
        tr.h.put(proof.stage1_masked_claim);

        size_t base_pow2 = 1ULL << sh.bits;
        SharedBuf<PairFp3> d_tab_a(rel ? 0 : base_pow2, ws.use_metal);
        SharedBuf<PairFp3> d_tab_b(rel ? 0 : base_pow2 >> 1, ws.use_metal);
#ifdef SPLIFF_ENABLE_METAL
        if (!cpu && !rel) {
            auto &ctx = metal_ctx();
            SharedBuf<Fp3> d_coeff(2 * T, true);
            SharedBuf<PairFp3> d_bias(1, true);
            SharedBuf<Fp3> d_gamma(1, true);
            for (int t = 0; t < T; ++t) {
                d_coeff[t] = mix_a[t];
                d_coeff[T + t] = mix_d[t];
            }
            int z_bias = 127 * K + 64;
            DotFp3 ba, bd;
            for (int t = 0; t < T; ++t) {
                ba.add(mix_a[t], z_bias);
                bd.add(mix_d[t], z_bias);
            }
            d_bias[0] = {ba.sum(), bd.sum()};
            d_gamma[0] = gamma_v6;
            uint32_t cfg[4] = {u32(sh.m), u32(T), u32(z_bias), 0};
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            auto p_cnt = ctx.pipeline("leaf_contract_v6v7");
            [enc setComputePipelineState:p_cnt];
            [enc setBuffer:v_folded.mtl offset:0 atIndex:0];
            [enc setBuffer:d_coeff.mtl offset:0 atIndex:1];
            [enc setBuffer:d_bias.mtl offset:0 atIndex:2];
            [enc setBuffer:d_gamma.mtl offset:0 atIndex:3];
            [enc setBuffer:d_tab_a.mtl offset:0 atIndex:4];
            [enc setBytes:cfg length:16 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((base_pow2 + 127) / 128, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        } else
#endif
        if (!rel) {
            std::fill_n(d_tab_a.p, base_pow2, PairFp3{Fp3::zero(), Fp3::zero()});
            par_for((sh.m + 4095) / 4096, [&](int blk) {
                for (int j = blk * 4096; j < std::min(sh.m, (blk + 1) * 4096); ++j) {
                    const i32 *vf = &v_folded[size_t(j) * T];
                    DotFp3 da, dd;
                    for (int t = 0; t < T; ++t) {
                        da.add(mix_a[t], vf[t]);
                        dd.add(mix_d[t], vf[t]);
                    }
                    d_tab_a[j] = {da.sum(), dd.sum() - gamma_v6};
                }
            });
        }

        proof.stage1_rounds.resize(n_s1_rounds);
        running_s1 = proof.stage1_masked_claim;
        PairFp3 zk_pair = {Fp3::zero(), Fp3::zero()};
        size_t len = base_pow2;
        PairFp3 *cur_p = d_tab_a.p, *nxt_p = d_tab_b.p;
#ifdef SPLIFF_ENABLE_METAL
        SharedBuf<PairFp3> *gpu_src = &d_tab_a, *gpu_dst = &d_tab_b;
        SharedBuf<RoundFp3> d_partial(ws.use_metal ? ((base_pow2 >> 1) + 511) / 512 : 1, ws.use_metal);
        bool on_gpu = !cpu && !rel;
#endif
        // Add the mask terms to one round's sum over the table, absorb the
        // message and draw the challenge.
        auto send_round = [&](int rnd, RoundFp3 data_poly) {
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
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval(ri);

            if (rnd == 0)
                zk_pair = {(Fp3::one() - ri) * mask_P, ri * mask_Q};
            else
                zk_pair = zk_pair * (Fp3::one() - ri);
            return ri;
        };

        // A streamed relation never holds the leaf table at full height.
        // Row r sits at slot (r / lanes) * pitch + r % lanes. The first
        // rounds are answered three at a time from one sweep over the
        // folded V rows, as in `tiled_k0_slot_sumcheck`. The table is then
        // built already folded. The first sweep also folds W into Z.
        PairFp3 leaf_end{};
        if (rel) {
            const int pitch = int(std::bit_ceil(unsigned(sh.lanes)));
            const int tiled = std::min(6, sh.bits - sh.bits % 3);
            bool fold_w = true;
#ifdef SPLIFF_ENABLE_METAL
            std::optional<PackedLeaf> packed_leaf;
            if (!cpu) packed_leaf.emplace(A_ma, A_md, gamma_v6);
#endif
            SharedBuf<PairFp3> rows(batch_rows, !cpu);
            // sweep(shift, body): body(first_gate, rows, chunks, gates) for runs of whole chunks
            // of `gates` gates, each a whole number of `1 << shift` slot groups.
            auto sweep = [&](int shift, auto &&body) {
                int gates = std::max(1, (1 << shift) / pitch);
                size_t per = size_t(gates) * sh.lanes, first_gate = 0;
                vector<PairFp3> held;
                for (int batch = 0; batch < batches; ++batch) {
                    if (fold_w) {
                        read(false, batch, {w_bits.p, w_bits.n});
                        double fold_start = now_ms();
#ifdef SPLIFF_ENABLE_METAL
                        if (!cpu) {
                            auto cmd = folder.fold_bits_async(w_bits, z_folded, batch_rows);
                            coins(batch);
                            [cmd waitUntilCompleted];
                            SPLIFF_CHECK(cmd.status == MTLCommandBufferStatusCompleted);
                        } else
#endif
                        {
                            folder.fold_bits(w_bits, z_folded, batch_rows, cpu);
                            coins(batch);
                        }
                        pack_fold(batch);
                        tm.fold_ms += now_ms() - fold_start;
                    }
                    read(true, batch, {v_bits.p, v_bits.n});
                    double v_start = now_ms();
                    int live = std::max(0, std::min(batch_rows, sh.m - batch * batch_rows));
#ifdef SPLIFF_ENABLE_METAL
                    if (packed_leaf) {
                        @autoreleasepool { packed_leaf->contract(v_bits, rows); }
                    } else
#endif
                    {
                        folder.fold_bits(v_bits, v_folded, batch_rows, cpu);
                        par_for((live + 4095) / 4096, [&](int blk) {
                            for (int j = blk * 4096; j < std::min(live, (blk + 1) * 4096); ++j) {
                                const i32 *vf = &v_folded[size_t(j) * T];
                                DotFp3 da, dd;
                                for (int t = 0; t < T; ++t) {
                                    da.add(mix_a[t], vf[t]);
                                    dd.add(mix_d[t], vf[t]);
                                }
                                rows[j] = {da.sum(), dd.sum() - gamma_v6};
                            }
                        });
                    }
                    tm.fold_ms += now_ms() - v_start;
                    held.insert(held.end(), rows.p, rows.p + live);
                    if (batch + 1 == batches)
                        held.resize(((held.size() + per - 1) / per) * per); // absent rows are zero
                    size_t chunks = held.size() / per;
                    if (chunks)
                        body(first_gate, held.data(), chunks, gates);
                    first_gate += chunks * gates;
                    held.erase(held.begin(), held.begin() + chunks * per);
                }
                fold_w = false;
            };
            // The value at a slot of a chunk, zero outside the live lanes.
            auto slot = [&](const PairFp3 *chunk, int at) {
                int gate = at / pitch, lane = at % pitch;
                return lane < sh.lanes ? chunk[size_t(gate) * sh.lanes + lane] : PairFp3{};
            };
            const int nt = std::max(1, std::min(12, g_max_threads));

            using Products = array<array<Fp3, 8>, 8>;
            for (int level = 0; level < tiled; level += 3) {
                auto eq = build_eq_fp3(std::span<const Fp3>(r_s1.data(), level));
                const int part = 1 << level, group = 8 * part;
                Products m{};
                sweep(level + 3, [&](size_t, const PairFp3 *held, size_t chunks, int gates) {
                    const int groups = gates * pitch / group;
                    vector<Products> parts(nt);
                    par_for(nt, [&](int tid) {
                        Products loc{};
                        for (size_t c = chunks * tid / nt; c < chunks * (tid + 1) / nt; ++c) {
                            const PairFp3 *chunk = held + c * size_t(gates) * sh.lanes;
                            for (int g = 0; g < groups; ++g) {
                                array<PairFp3, 8> f{};
                                for (int i = 0; i < 8; ++i)
                                    for (int u = 0; u < part; ++u)
                                        f[i] = f[i] + slot(chunk, g * group + i * part + u) * eq[u];
                                for (int i = 0; i < 8; ++i)
                                    for (int j = 0; j < 8; ++j)
                                        loc[i][j] = loc[i][j] + f[i].x * f[j].y;
                            }
                        }
                        parts[tid] = loc;
                    });
                    for (const auto &loc : parts)
                        for (int i = 0; i < 8; ++i)
                            for (int j = 0; j < 8; ++j)
                                m[i][j] = m[i][j] + loc[i][j];
                });
                for (int width = 8, rnd = level; width > 1; width /= 2, ++rnd) {
                    RoundFp3 data{};
                    for (int j = 0; j < width; j += 2) {
                        data.at0 = data.at0 + m[j][j];
                        data.at1 = data.at1 + m[j + 1][j + 1];
                        data.leading = data.leading + m[j + 1][j + 1] - m[j + 1][j] - m[j][j + 1] + m[j][j];
                    }
                    Fp3 ri = send_round(rnd, data), ni = Fp3::one() - ri;
                    Fp3 w00 = ni * ni, w01 = ni * ri, w11 = ri * ri;
                    for (int i = 0; i < width / 2; ++i)
                        for (int j = 0; j < width / 2; ++j)
                            m[i][j] = w00 * m[2 * i][2 * j] + w01 * (m[2 * i][2 * j + 1] + m[2 * i + 1][2 * j]) +
                                      w11 * m[2 * i + 1][2 * j + 1];
                }
            }

            size_t cells = size_t(1) << (sh.bits - tiled);
            vector<PairFp3> table(cells), folded(cells >> 1);
            {
                auto eq = build_eq_fp3(std::span<const Fp3>(r_s1.data(), tiled));
                const int group = 1 << tiled;
                sweep(tiled, [&](size_t first_gate, const PairFp3 *held, size_t chunks, int gates) {
                    const int groups = gates * pitch / group;
                    par_for(nt, [&](int tid) {
                        for (size_t c = chunks * tid / nt; c < chunks * (tid + 1) / nt; ++c) {
                            const PairFp3 *chunk = held + c * size_t(gates) * sh.lanes;
                            size_t cell0 = (first_gate + c * gates) * pitch / group;
                            for (int g = 0; g < groups; ++g) {
                                PairFp3 v{};
                                for (int u = 0; u < group; ++u)
                                    v = v + slot(chunk, g * group + u) * eq[u];
                                table[cell0 + g] = v;
                            }
                        }
                    });
                });
            }
            for (int rnd = tiled; rnd < sh.bits; ++rnd) {
                size_t half = cells >> 1;
                vector<RoundFp3> parts(nt);
                par_for(nt, [&](int tid) {
                    RoundFp3 loc{};
                    for (size_t j = half * tid / nt; j < half * (tid + 1) / nt; ++j) {
                        PairFp3 x = table[2 * j], y = table[2 * j + 1];
                        loc.at0 = loc.at0 + x.prod();
                        loc.at1 = loc.at1 + y.prod();
                        loc.leading = loc.leading + (y - x).prod();
                    }
                    parts[tid] = loc;
                });
                RoundFp3 data{};
                for (const auto &loc : parts) {
                    data.at0 = data.at0 + loc.at0;
                    data.at1 = data.at1 + loc.at1;
                    data.leading = data.leading + loc.leading;
                }
                Fp3 ri = send_round(rnd, data);
                par_for(nt, [&](int tid) {
                    for (size_t j = half * tid / nt; j < half * (tid + 1) / nt; ++j)
                        folded[j] = table[2 * j] + (table[2 * j + 1] - table[2 * j]) * ri;
                });
                table.swap(folded);
                cells = half;
            }
            leaf_end = table[0];
        }

        for (int rnd = 0; !rel && rnd < sh.bits; ++rnd) {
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
            Fp3 ri = send_round(rnd, data_poly);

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
            int rnd = sh.bits;
            PairFp3 x = rel ? leaf_end : cur_p[0], y = zk_pair;
            RoundFp3 msg = libra_s1.round_poly(rnd, std::span<const Fp3>(r_s1.data(), rnd));
            msg.at0 = msg.at0 + x.prod();
            msg.at1 = msg.at1 + y.prod();
            msg.leading = msg.leading + (y - x).prod();
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval(ri);
            proof.stage1_end = x + (y - x) * ri;
        }
        SPLIFF_CHECK(proof.stage1_end.prod() + libra_s1.eval_at_point(r_s1) == running_s1);
        tr.h.put(proof.stage1_end);
        lap(tm.sumcheck_ms);
        if (rel) tm.sumcheck_ms -= tm.fold_ms;
    } else {
        // [P1-3 FIX]: `ZK-FastBool` Degree-3 ZeroCheck (`sum_x eq(tau, x) * V(x) * (V(x) - 1) == 0`)!
        //   - Prevents `V = -1` / `V = 2` cancellation (`2 * 1 + (-1) * (-2) = 4 != 0` under random `eq(tau, x)`!)!
        //   - Rounds 0..2 run via factored 256-entry byte histogram weighted by `sum_{hi} eq_hi[hi]` (`< 1 ms`!),
        //     then rounds `3 .. s1_base_bits - 1` run on Metal 4 GPU (`fastbool_lut_init` + `fastbool_zc_reduce` + `fastbool_zc_fold`)!
        tr.sample_fastbool_tau(s1_base_bits, tau_fb);
        proof.stage1_masked_claim = libra_s1.hypercube_sum();
        tr.h.put(proof.stage1_masked_claim);
        proof.stage1_rounds.resize(n_s1_rounds);
        proof.stage1_cubic_at3.resize(n_s1_rounds);
        running_s1 = proof.stage1_masked_claim;

        SPLIFF_CHECK(sh.bits >= 6 && (sh.m & 7) == 0);
        size_t m_pow2 = 1ULL << sh.bits;
        size_t active_bytes_col = size_t(sh.m) >> 3;
        size_t pad_bytes_col = size_t(sh.m_padded) >> 3;
        size_t pow2_bytes_col = m_pow2 >> 3;
        size_t total_fb_bytes = size_t(K) << (sh.bits - 3);
        const u8 *v_bytes = reinterpret_cast<const u8 *>(v_bits.p);

        auto eq_lo8 = build_eq_fp3(std::span<const Fp3>(tau_fb.data(), 3));
        SharedBuf<Fp3> d_eq_hi(total_fb_bytes, ws.use_metal);
        {
            auto eq_hi_vec = build_eq_fp3(std::span<const Fp3>(tau_fb.data() + 3, s1_base_bits - 3));
            std::copy_n(eq_hi_vec.data(), total_fb_bytes, d_eq_hi.p);
        }

        // Weighted 256-entry byte histogram `byte_eq_wt[bv] = sum_{idx: byte(idx)==bv} eq_hi[idx]`!
        vector<array<Fp3, 256>> col_eq_wt(K);
        par_for(K, [&](int col) {
            col_eq_wt[col].fill(Fp3::zero());
            const u8 *src = v_bytes + size_t(col) * pad_bytes_col;
            const Fp3 *eqc = d_eq_hi.p + size_t(col) * pow2_bytes_col;
            for (size_t i = 0; i < active_bytes_col; ++i)
                col_eq_wt[col][src[i]] = col_eq_wt[col][src[i]] + eqc[i];
            Fp3 zero_tail = Fp3::zero();
            for (size_t i = active_bytes_col; i < pow2_bytes_col; ++i)
                zero_tail = zero_tail + eqc[i];
            col_eq_wt[col][0] = col_eq_wt[col][0] + zero_tail;
        });
        array<Fp3, 256> byte_eq_wt;
        byte_eq_wt.fill(Fp3::zero());
        for (int col = 0; col < K; ++col)
            for (int bv = 0; bv < 256; ++bv)
                byte_eq_wt[bv] = byte_eq_wt[bv] + col_eq_wt[col][bv];

        PairFp3 zk_pair = {Fp3::zero(), Fp3::zero()};
        array<array<Fp3, 8>, 256> bv_vals;
        for (int bv = 0; bv < 256; ++bv)
            for (int b = 0; b < 8; ++b)
                bv_vals[bv][b] = ((bv >> b) & 1) ? Fp3::one() : Fp3::zero();
        array<Fp3, 8> eq_lo_cur;
        std::copy_n(eq_lo8.data(), 8, eq_lo_cur.data());

        // Helper for cubic evaluation of `(v0 + t*(v1-v0))` & `(e0 + t*(e1-e0))`:
        // For data term `e(t) * v(t) * (v(t) - 1)` and ZK term `e_zk(t) * v_zk(t) * (v_zk(t) - 1)`?
        // Notice: at the final round (`rnd == s1_base_bits`), we fold `{v_base, v_base - 1, e_base}` vs `zk_pair`!
        // To keep the polynomial identically cubic `E(x) * V(x) * (V(x) - 1)` on the base half (`x_{top} == 0`)
        // AND disjoint degree-2 `P_zk(x) * Q_zk(x)` (`x_{top} == 1`, where `P_zk` has `mask_P` at `x=0` and `Q_zk`
        // has `mask_Q` at `x=(1,0..0)`), at top round `t = x_{top}`:
        //   `P(t) = (1-t)*V_end + t*P_zk_end`, `Q(t) = (1-t)*(V_end - 1) + t*Q_zk_end`, `E(t) = (1-t)*E_end + t*1`!
        //   Check `t = 0`: `E_end * V_end * (V_end - 1)`!
        //   Check `t = 1`: `1 * P_zk_end * Q_zk_end`!
        //   Check at `r_{top}`: `E(r_{top}) * P(r_{top}) * Q(r_{top})` (`stage1_end = {P(r_top), Q(r_top)}`, and `E(r_top) = (1-r_top)*eq(tau, r_base) + r_top` is KNOWN TO THE VERIFIER)!!
        //   THAT UNIFIES ALL `n_s1_rounds` AS DEGREE-3 CUBIC POLYNOMIALS `(f(0), f(1), f(2), f(3))` WITH ZERO SPECIAL CASES!!

        int cur_w = 8;
        for (int rnd = 0; rnd < 3; ++rnd) {
            int half_w = cur_w >> 1;
            Fp3 f0 = Fp3::zero(), f1 = Fp3::zero(), f2 = Fp3::zero(), f3 = Fp3::zero();
            for (int bv = 0; bv < 256; ++bv) {
                Fp3 w_bv = byte_eq_wt[bv];
                if (w_bv == Fp3::zero()) continue;
                Fp3 b0 = Fp3::zero(), b1 = Fp3::zero(), b2 = Fp3::zero(), b3 = Fp3::zero();
                for (int g = 0; g < half_w; ++g) {
                    Fp3 v0 = bv_vals[bv][2 * g], v1 = bv_vals[bv][2 * g + 1], dv = v1 - v0;
                    Fp3 e0 = eq_lo_cur[2 * g],   e1 = eq_lo_cur[2 * g + 1],   de = e1 - e0;
                    Fp3 v2 = v1 + dv, e2 = e1 + de;
                    Fp3 v3 = v2 + dv, e3 = e2 + de;
                    b0 = b0 + e0 * v0 * (v0 - Fp3::one());
                    b1 = b1 + e1 * v1 * (v1 - Fp3::one());
                    b2 = b2 + e2 * v2 * (v2 - Fp3::one());
                    b3 = b3 + e3 * v3 * (v3 - Fp3::one());
                }
                f0 = f0 + w_bv * b0; f1 = f1 + w_bv * b1;
                f2 = f2 + w_bv * b2; f3 = f3 + w_bv * b3;
            }
            // Add ZK upper-half (`E = 1`, `P_zk * Q_zk` at `t = 0, 1, 2, 3`):
            auto add_zk_pts = [&](PairFp3 z0, PairFp3 z1) {
                PairFp3 dz = z1 - z0;
                PairFp3 z2 = z1 + dz, z3 = z2 + dz;
                f0 = f0 + z0.prod(); f1 = f1 + z1.prod();
                f2 = f2 + z2.prod(); f3 = f3 + z3.prod();
            };
            if (rnd == 0)
                add_zk_pts({mask_P, Fp3::zero()}, {Fp3::zero(), mask_Q});
            else
                add_zk_pts(zk_pair, {Fp3::zero(), Fp3::zero()});

            Fp3 at3_lib;
            RoundFp3 msg = libra_s1.round_poly_cubic(rnd, std::span<const Fp3>(r_s1.data(), rnd), at3_lib);
            msg.at0 = msg.at0 + f0;
            msg.at1 = msg.at1 + f1;
            msg.leading = msg.leading + f2; // `leading` stores `f(2)` in cubic mode!
            Fp3 msg_at3 = at3_lib + f3;
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            proof.stage1_cubic_at3[rnd] = msg_at3;
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            tr.h.put(msg_at3);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval_cubic_pts(ri, msg_at3);

            if (rnd == 0)
                zk_pair = {(Fp3::one() - ri) * mask_P, ri * mask_Q};
            else
                zk_pair = zk_pair * (Fp3::one() - ri);

            for (int bv = 0; bv < 256; ++bv)
                for (int g = 0; g < half_w; ++g)
                    bv_vals[bv][g] = bv_vals[bv][2 * g] + (bv_vals[bv][2 * g + 1] - bv_vals[bv][2 * g]) * ri;
            for (int g = 0; g < half_w; ++g)
                eq_lo_cur[g] = eq_lo_cur[2 * g] + (eq_lo_cur[2 * g + 1] - eq_lo_cur[2 * g]) * ri;
            cur_w = half_w;
        }

        SharedBuf<PairFp3> d_fb_a(total_fb_bytes, ws.use_metal);
        SharedBuf<PairFp3> d_fb_b(total_fb_bytes >> 1, ws.use_metal);
#ifdef SPLIFF_ENABLE_METAL
        if (!cpu) {
            auto &ctx = metal_ctx();
            SharedBuf<Fp3> d_blut(256, true);
            SharedBuf<Fp3> d_eqlo(1, true);
            for (int bv = 0; bv < 256; ++bv)
                d_blut[bv] = bv_vals[bv][0];
            d_eqlo[0] = eq_lo_cur[0];
            uint32_t cfg[4] = {u32(total_fb_bytes), u32(active_bytes_col), u32(pad_bytes_col),
                               u32(sh.bits - 3)};
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipeline("fastbool_lut_init")];
            [enc setBuffer:v_bits.mtl offset:0 atIndex:0];
            [enc setBuffer:d_blut.mtl offset:0 atIndex:1];
            [enc setBuffer:d_eq_hi.mtl offset:0 atIndex:2];
            [enc setBuffer:d_eqlo.mtl offset:0 atIndex:3];
            [enc setBuffer:d_fb_a.mtl offset:0 atIndex:4];
            [enc setBytes:cfg length:16 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((total_fb_bytes + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        } else
#endif
        {
            Fp3 blut[256];
            for (int bv = 0; bv < 256; ++bv)
                blut[bv] = bv_vals[bv][0];
            Fp3 eq0 = eq_lo_cur[0];
            par_for(K, [&](int col) {
                const u8 *src = v_bytes + size_t(col) * pad_bytes_col;
                const Fp3 *eqc = d_eq_hi.p + size_t(col) * pow2_bytes_col;
                PairFp3 *dst = d_fb_a.p + size_t(col) * pow2_bytes_col;
                for (size_t i = 0; i < active_bytes_col; ++i)
                    dst[i] = {blut[src[i]], eq0 * eqc[i]};
                for (size_t i = active_bytes_col; i < pow2_bytes_col; ++i)
                    dst[i] = {blut[0], eq0 * eqc[i]};
            });
        }

        vector<Fp3> v_cols_saved(K, Fp3::zero());
        size_t len = total_fb_bytes;
        PairFp3 *cur_fb = d_fb_a.p, *nxt_fb = d_fb_b.p;
#ifdef SPLIFF_ENABLE_METAL
        SharedBuf<PairFp3> *gpu_fb_src = &d_fb_a, *gpu_fb_dst = &d_fb_b;
        SharedBuf<RoundFp3> d_fb_part(ws.use_metal ? ((total_fb_bytes >> 1) + 511) / 512 : 1, ws.use_metal);
        bool fb_on_gpu = !cpu;
#endif
        for (int rnd = 3; rnd < s1_base_bits; ++rnd) {
            if (rnd == sh.bits) {
                for (int col = 0; col < K; ++col)
                    v_cols_saved[col] = cur_fb[col].x;
            }
            size_t half = len >> 1;
            Fp3 f0 = Fp3::zero(), f2 = Fp3::zero(), f3 = Fp3::zero();
#ifdef SPLIFF_ENABLE_METAL
            if (fb_on_gpu && half < 4096) {
                cur_fb = gpu_fb_src->p;
                nxt_fb = gpu_fb_dst->p;
                fb_on_gpu = false;
            }
            if (fb_on_gpu) {
                auto &ctx = metal_ctx();
                uint32_t groups = u32((half + 511) / 512);
                uint32_t cfg[4] = {u32(half), 0, 0, 0};
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pipeline("fastbool_zc_reduce")];
                [enc setBuffer:gpu_fb_src->mtl offset:0 atIndex:0];
                [enc setBuffer:d_fb_part.mtl offset:0 atIndex:1];
                [enc setBytes:cfg length:16 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                for (uint32_t g = 0; g < groups; ++g) {
                    f0 = f0 + d_fb_part[g].at0;
                    f2 = f2 + d_fb_part[g].at1;
                    f3 = f3 + d_fb_part[g].leading;
                }
            } else
#endif
            {
                int nt = (half >= 4096) ? std::min(12, g_max_threads) : 1;
                vector<RoundFp3> parts(nt, {Fp3::zero(), Fp3::zero(), Fp3::zero()});
                size_t chunk = (half + nt - 1) / nt;
                par_for(nt, [&](int tid) {
                    size_t b0 = size_t(tid) * chunk, b1 = std::min(half, b0 + chunk);
                    Fp3 a0 = Fp3::zero(), a2 = Fp3::zero(), a3 = Fp3::zero();
                    for (size_t j = b0; j < b1; ++j) {
                        PairFp3 p0 = cur_fb[2 * j], p1 = cur_fb[2 * j + 1];
                        Fp3 dv = p1.x - p0.x, de = p1.y - p0.y;
                        Fp3 v2 = p1.x + dv, e2 = p1.y + de;
                        Fp3 v3 = v2 + dv,   e3 = e2 + de;
                        a0 = a0 + p0.y * p0.x * (p0.x - Fp3::one());
                        a2 = a2 + e2 * v2 * (v2 - Fp3::one());
                        a3 = a3 + e3 * v3 * (v3 - Fp3::one());
                    }
                    parts[tid] = {a0, a2, a3};
                });
                for (const auto &pt : parts) {
                    f0 = f0 + pt.at0;
                    f2 = f2 + pt.at1;
                    f3 = f3 + pt.leading;
                }
            }

            // ZK contribution `(z0 = zk_pair, z1 = 0)` -> `z(t) = (1 - t) * zk_pair`, `z(t).prod() = (1-t)^2 * zp`:
            Fp3 zp = zk_pair.prod();
            f0 = f0 + zp;
            f2 = f2 + zp; // (-1)^2 = 1
            f3 = f3 + zp.times(4); // (-2)^2 = 4

            Fp3 at3_lib;
            RoundFp3 msg = libra_s1.round_poly_cubic(rnd, std::span<const Fp3>(r_s1.data(), rnd), at3_lib);
            msg.at0 = msg.at0 + f0;
            msg.at1 = running_s1 - msg.at0; // exact sum consistency!
            msg.leading = msg.leading + f2;
            Fp3 msg_at3 = at3_lib + f3;
            proof.stage1_rounds[rnd] = msg;
            proof.stage1_cubic_at3[rnd] = msg_at3;
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            tr.h.put(msg_at3);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval_cubic_pts(ri, msg_at3);
            zk_pair = zk_pair * (Fp3::one() - ri);

#ifdef SPLIFF_ENABLE_METAL
            if (fb_on_gpu) {
                auto &ctx = metal_ctx();
                SharedBuf<Fp3> d_ri(1, true);
                d_ri[0] = ri;
                uint32_t cfg[4] = {u32(half), 0, 0, 0};
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pipeline("fastbool_zc_fold")];
                [enc setBuffer:gpu_fb_src->mtl offset:0 atIndex:0];
                [enc setBuffer:gpu_fb_dst->mtl offset:0 atIndex:1];
                [enc setBuffer:d_ri.mtl offset:0 atIndex:2];
                [enc setBytes:cfg length:16 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((half + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                std::swap(gpu_fb_src, gpu_fb_dst);
                cur_fb = gpu_fb_src->p;
                nxt_fb = gpu_fb_dst->p;
            } else
#endif
            {
                int nt = (half >= 4096) ? std::min(12, g_max_threads) : 1;
                size_t chunk = (half + nt - 1) / nt;
                par_for(nt, [&](int tid) {
                    size_t b0 = size_t(tid) * chunk, b1 = std::min(half, b0 + chunk);
                    for (size_t j = b0; j < b1; ++j)
                        nxt_fb[j] = cur_fb[2 * j] + (cur_fb[2 * j + 1] - cur_fb[2 * j]) * ri;
                });
                std::swap(cur_fb, nxt_fb);
            }
            len = half;
        }
        // Final `+1` top round (`rnd == s1_base_bits`):
        //   `P(t) = (1-t)*V_end + t*zk_pair.x`, `Q(t) = (1-t)*(V_end - 1) + t*zk_pair.y`, `E(t) = (1-t)*E_end + t`,
        //   where `E_end = eq(tau, r_base)` is verifier-reconstructed so `E(r_top) * stage1_end.prod() + Libra_s1(r_s1) == running_s1`.
        {
            int rnd = s1_base_bits;
            Fp3 v_end = cur_fb[0].x, e_end = cur_fb[0].y;
            eq_tau_at_r_fb = eval_eq_point_fp3(tau_fb, std::span<const Fp3>(r_s1.data(), s1_base_bits));
            SPLIFF_CHECK(e_end == eq_tau_at_r_fb);

            auto eval_top = [&](Fp3 t) -> Fp3 {
                Fp3 omt = Fp3::one() - t;
                Fp3 pt = omt * v_end + t * zk_pair.x;
                Fp3 qt = omt * (v_end - Fp3::one()) + t * zk_pair.y;
                Fp3 et = omt * e_end + t;
                return et * pt * qt;
            };
            Fp3 f0 = eval_top(Fp3::zero()), f1 = eval_top(Fp3::one());
            Fp3 f2 = eval_top(Fp3::from(2)), f3 = eval_top(Fp3::from(3));

            Fp3 at3_lib;
            RoundFp3 msg = libra_s1.round_poly_cubic(rnd, std::span<const Fp3>(r_s1.data(), rnd), at3_lib);
            msg.at0 = msg.at0 + f0;
            msg.at1 = msg.at1 + f1;
            msg.leading = msg.leading + f2;
            Fp3 msg_at3 = at3_lib + f3;
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            proof.stage1_cubic_at3[rnd] = msg_at3;
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            tr.h.put(msg_at3);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval_cubic_pts(ri, msg_at3);

            Fp3 omr = Fp3::one() - ri;
            proof.stage1_end = {omr * v_end + ri * zk_pair.x,
                                omr * (v_end - Fp3::one()) + ri * zk_pair.y};
            Fp3 e_top = omr * eq_tau_at_r_fb + ri;
            SPLIFF_CHECK(e_top * proof.stage1_end.prod() + libra_s1.eval_at_point(r_s1) == running_s1);
        }
        tr.h.put(proof.stage1_end);
        lap(tm.sumcheck_ms);

        for (int col = 0; col < K; ++col)
            split_fp3_6limbs(v_cols_saved[col], &g_flat[col * 6]);
        pack_and_commit_u2();
        lap(tm.gram_ms);

        tr.bind_u2_and_sample_alpha(proof.u2_post_j, folder);
        folder.fold_bits(w_bits, z_folded, sh.m_padded, cpu);
        lap(tm.fold_ms);

        tr.sample_stage1_mixers(T, mix_a, mix_d, gamma_v6, gamma_out, gamma_tie);
        r_fastbool_col.assign(r_s1.begin() + sh.bits, r_s1.begin() + sh.bits + log_k);
    }

    if (rel) {
        w_bits = {};
        z_folded = {};
        vector<i32>().swap(r_mlwe);
    }

    // 5. Pack exact radix-4 carries for `Libra_s1(r_s1)` into `ulibra_planar`:
    Fp3 e_end_mult = Fp3::one();
    if (arm_mode == 1) {
        Fp3 r_top = r_s1.back();
        e_end_mult = (Fp3::one() - r_top) * eq_tau_at_r_fb + r_top;
    }
    Fp3 exp_lib = running_s1 - e_end_mult * proof.stage1_end.prod();
    SPLIFF_CHECK(libra_s1.eval_at_point(r_s1) == exp_lib);
    pack_libra_s1_exact_carries(r_s1, s1_deg, {}, ulibra_planar.data(), exp_lib,
                                &ulibra_planar[size_t(spec.bank.committed()) * 64]);

    // 6. Fast Kronecker Reverse-DAG `L_inst^T` Adjoint Tie (`< 0.12 ms`!):
    vector<i64> sigma_t(T, 0LL);
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t)
            sigma_t[t] += folder.alpha[a * T + t];
    FoldedPublicStatement pub_f(stmt, folder);
    auto kw = rel ? rel->adjoint(std::span<const Fp3>(r_s1.data(), sh.bits), folder, mix_a, mix_d, tr.h)
                  : compute_kronecker_adjoint(cone, sh, std::span<const Fp3>(r_s1.data(), sh.bits),
                                        mix_a, mix_d, sigma_t, pub_f, gamma_out, gamma_tie);
    Fp3 r_top_zk, coeff_mp, coeff_mq;
    compute_disjoint_mask_coeffs(r_s1, r_top_zk, coeff_mp, coeff_mq);
    lap(tm.tie_ms);

    // 7. [P0-2 FIX]: Pack `(Z, R_fold, p61_carries)` AND commit 2-tier `u3_post_s1` + absorb into `tr.h`
    //    STRICTLY BEFORE sampling `v4_rlc` or `ScalarBridgeChallenges`!!
    if (!rel) pack_fold(0);

    // In FastBool (`arm_mode == 1`), `stage1_end.y == (1 - r_top) * (v_end - 1) + coeff_mq * mask_Q`,
    // so `(1 - r_top) * v_end + coeff_mq * mask_Q == stage1_end.y + (1 - r_top)` (`fb_y_shift = -1`).
    Fp3 fb_y_shift = Fp3::zero() - Fp3::one();
    pack_single_p61_carries_prover(sh, arm_mode, h0, folder, kw, mix_a, mix_d, gamma_v6,
                                   r_top_zk, coeff_mp, coeff_mq, r_fastbool_col, fb_y_shift,
                                   proof, w0_planar);

    commit_two_tier_planar(pk.root_u3_blk, pk.root_u3, h0.r_u3_start, h0.r_u3_raw, h0.n_u3_blks,
                           h0.r_u3_mid, h0.r_u3_top_tot, PC_WIRE_PREFIX "/u3_lhl/v3",
                           zk_seed, w0_planar, proof.u3_post_s1);
    tr.h.bytes(proof.u3_post_s1.data(), sizeof(proof.u3_post_s1));

    // 8. [P0-4 FIX]: Now that `(C, Y, G, Z, R_fold)` are ALL bound in `(u_1, u_2, u_3)`,
    //    sample `v4_rlc` across ALL `2 * Rank * 256` B4 NTT coordinates & pack the 6 exact `V4` carry chains!
    auto v4_rlc = V4FullRlcChallenges::sample(tr.h, B, T, Rank);
    FullCodewordV4Adjoints v4_adj(Rank, ws.b4_key, v4_rlc);
    pack_v4_full_carries_prover(K, T, B, Rank, h0, v4_adj, v4_rlc, folder, w0_planar);

    // 9. Run Causality-Sound 6-Hop `R_36` (`K0_36`) + CDT-10 Outer Cascade (`hops[0].u_pre` binds `w0_planar` BEFORE `sb_chal`!):
    // The opening asks for the bridge weights of every ring at once, or of
    // one tile of rings at a time. The single-circuit weights restrict
    // themselves to the rings a buffer holds. The link and prefix weights
    // are sparse: they are listed once and replayed into each buffer.
    std::optional<SingleProverBridge> single;
    ColumnBus::RowWeights bus_rows;
    vector<ProverHop0BridgeBuf::Entry> sparse;
    array<u64, 5> sparse_rhs{};
    Hop0Tiling tiling;
    if (rel) {
        // Each round answered from tiles costs a third of a sweep over every ring and
        // halves both field tables. Stop once the two tables fit in about 1 GiB.
        const auto &s0 = spec.steps[0];
        int vars = 3 + int(std::bit_width(unsigned(s0.r_col - 1))) + int(std::bit_width(unsigned(s0.m_cols - 1)));
        tiling.tile_rings = ws.opening_tile_rings;
        tiling.repeat_c = h0.shared_v8 && !published && !make_prefix;
        tiling.rounds = ws.opening_rounds ? ws.opening_rounds : 3 * std::max(1, (vars - 23 + 2) / 3);
        tiling.release = [&] {
            w0_planar.release();
            single.reset();
            bus_rows = {};
            vector<ProverHop0BridgeBuf::Entry>().swap(sparse);
            kw.adj_w.clear();
        };
    }
    prove_hop0_and_cascade_zk(
        h0, B, T, K, spec, pk,
        [&](const ScalarBridgeChallenges &sb_chal, ProverHop0BridgeBuf &bridge_out) {
            if (!single) {
                single.emplace(sh, arm_mode, h0, v4_adj, v4_rlc, ws.bin1_key, folder, kw, mix_a, mix_d,
                               gamma_v6, r_top_zk, coeff_mp, coeff_mq, r_fastbool_col, fb_y_shift, proof,
                               sb_chal);
                ProverHop0BridgeBuf list(h0, 0, 0);
                list.record = &sparse;
                if (rel) rel->bus.equations(h0, folder, j_seed, sb_chal, list.rhs,
                    [&](int rep, int ring, int elem, int planes, u64 wt) {
                        list.add_planar(rep, ring, elem, planes, wt, SingleProverBridge::p85_6);
                    }, false, ws.opening_tile_rings ? &bus_rows : nullptr);
                if (published) published->add_rhs(sb_chal, list.rhs, &list);
                if (make_prefix) prefix.add_rhs(sb_chal, list.rhs, &list);
                sparse_rhs = list.rhs;
                ProverHop0BridgeBuf::sort(sparse);
            }
            single->fill(bridge_out);
            bus_rows.fill(h0, bridge_out);
            bridge_out.replay(sparse);
            for (int rep = 0; rep < 5; ++rep)
                bridge_out.rhs[rep] = q36_add(bridge_out.rhs[rep], sparse_rhs[rep]);
        },
        r_s1, s1_deg, exp_lib, libras_k0, ulibra_planar, w0_planar, zk_seed, tr.h, proof, tiling);

    lap(tm.outer_cap_ms);
    tm.total_prove_ms = now_ms() - t_all;
    if (timings_out)
        *timings_out = tm;
    return proof;
}

// ============================================================================
// Standalone Zero-GPU Sublinear Verifier (`verify_cone_zk`)
//   Receives ONLY `PublicStatement` (NEVER private `WitnessInputs` — [P0-5 FIX]!)
// ============================================================================
struct VerifierWorkspace {
    const ConeDesc &cone;
    WorkloadShape shape;
    SharedBlockB4Key b4_key;
    SharedBlockBin1 bin1_key;
    OuterCascadeSpec spec_spliff;
    OuterCascadeSpec spec_fastbool;
    OuterPublicKeys pk_spliff;
    OuterPublicKeys pk_fastbool;

    const StreamedRelation *relation = nullptr;
    explicit VerifierWorkspace(const StreamedRelation &rel)
        : cone(rel.descriptor), shape(rel.shape), 
          b4_key(shape.Rank, false), bin1_key(false),
          spec_spliff(rel.spec()), pk_spliff(spec_spliff.steps.size()), pk_fastbool(0), relation(&rel) {}

    VerifierWorkspace(const ConeDesc &c, int arity_k, int total_instances)
        : cone(c), shape(c, arity_k, total_instances),
          b4_key(shape.Rank, false), bin1_key(false),
          spec_spliff(make_planar_cascade_spec(PlanarHop0Layout(shape, 0), arity_k, shape.bits + 1, 2)),
          spec_fastbool(make_planar_cascade_spec(PlanarHop0Layout(shape, 1), arity_k,
                                                shape.bits + std::countr_zero(unsigned(arity_k)) + 1, 3)),
          pk_spliff(spec_spliff.steps.size()), pk_fastbool(spec_fastbool.steps.size()) {}
};

inline const char *verify_cone_zk(
    VerifierWorkspace &vws, const PublicStatement &stmt, std::span<const u8> raw_proof_bytes,
    VerifyTimings *vt_out = nullptr, const B4Prefix *prefix = nullptr) {

    double t_start = now_ms();
    const auto *rel = vws.relation;
    const auto &cone = vws.cone;
    const auto &sh = vws.shape;
    const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank;

    if (stmt.pub.size() != sh.pub_u64_count())
        return "public_statement_size_mismatch";
    if (raw_proof_bytes.size() < 64)
        return "truncated_header";
    u8 arm_mode = raw_proof_bytes[5];
    if (rel && rel->v8 == StreamedRelation::V8::SharedRows && !prefix)
        return verify_streamed_block_fold_zk(vws, stmt, raw_proof_bytes, vt_out);
    if (arm_mode > 1 || (rel && arm_mode != 0))
        return "invalid_arm_mode";

    int log_k = std::countr_zero(unsigned(K));
    int s1_base_bits = (arm_mode == 0) ? sh.bits : (sh.bits + log_k);
    int n_s1_rounds = s1_base_bits + 1;
    int s1_deg = (arm_mode == 0) ? 2 : 3;

    const auto &spec = (arm_mode == 0) ? vws.spec_spliff : vws.spec_fastbool;
    const auto &pk = (arm_mode == 0) ? vws.pk_spliff : vws.pk_fastbool;
    PlanarHop0Layout h0 = rel ? rel->layout() : PlanarHop0Layout(sh, arm_mode);

    SuccinctProofWire proof;
    if (!proof.deserialize(raw_proof_bytes, spec, n_s1_rounds))
        return "wire_decode_or_canonical_residue";
    if (proof.arity_k != u16(K) || proof.total_instances != u32(sh.total_instances))
        return "shape_mismatch";
    if (proof.cone_sha256 != cone.cone_sha256)
        return "cone_sha256_mismatch";

    if (!rel) {
        i128 max_vp = i128(cone.max_reduced_l1) * i128(sh.z_max);
        i128 max_res = i128(sh.m) * max_vp * max_vp + i128(K) * K * 127 * 127 * sh.m;
        if (!(2 * max_res < i128(PRIME61)))
            return "prime61_wrap_guard";
    }

    // 1. Replay Fiat-Shamir Transcript `(u1_pre_j, u_libra)` -> `J_blk`:
    TranscriptV2 tr;
    if (prefix && !prefix->bind(tr, sh)) return "invalid_b4_prefix";
    Hash j_seed = tr.bind_u1(cone, stmt, arm_mode, proof.u1_pre_j, proof.u_libra);
    vws.bin1_key.expand(j_seed);

    Int8Folder folder(K, T, sh.m_padded, false);
    vector<Fp3> mix_a, mix_d, gamma_out(sh.outputs), gamma_tie(sh.pub_ties);
    Fp3 gamma_v6 = Fp3::zero();
    vector<Fp3> r_s1(n_s1_rounds);
    vector<Fp3> r_fastbool_col, tau_fb;
    Fp3 eq_tau_at_r_fb = Fp3::zero();
    Fp3 s1_running_end = Fp3::zero();

    auto replay_s1_rounds = [&]() -> bool {
        if (!proof.stage1_masked_claim.valid() || !proof.stage1_end.x.valid() ||
            !proof.stage1_end.y.valid())
            return false;
        tr.h.put(proof.stage1_masked_claim);
        Fp3 claim = proof.stage1_masked_claim;
        for (int i = 0; i < n_s1_rounds; ++i) {
            RoundFp3 q = proof.stage1_rounds[i];
            q.at1 = claim - q.at0;
            if (!q.valid())
                return false;
            tr.h.put(i);
            tr.h.put(q.at0);
            tr.h.put(q.leading);
            if (arm_mode == 1) {
                Fp3 a3 = proof.stage1_cubic_at3[i];
                if (!a3.valid())
                    return false;
                tr.h.put(a3);
                r_s1[i] = SampleFp3(tr.h).field();
                claim = q.eval_cubic_pts(r_s1[i], a3);
            } else {
                r_s1[i] = SampleFp3(tr.h).field();
                claim = q.eval(r_s1[i]);
            }
        }
        s1_running_end = claim;
        tr.h.put(proof.stage1_end);
        return true;
    };

    if (arm_mode == 0) {
        tr.bind_u2_and_sample_alpha(proof.u2_post_j, folder);
        if (rel && !rel->fits_field(folder)) return "prime61_wrap_guard";
        tr.sample_stage1_mixers(T, mix_a, mix_d, gamma_v6, gamma_out, gamma_tie);
        if (!replay_s1_rounds())
            return "stage1_sumcheck";
    } else {
        tr.sample_fastbool_tau(s1_base_bits, tau_fb);
        if (!replay_s1_rounds())
            return "stage1_fastbool_zerocheck";
        eq_tau_at_r_fb = eval_eq_point_fp3(tau_fb, std::span<const Fp3>(r_s1.data(), s1_base_bits));
        tr.bind_u2_and_sample_alpha(proof.u2_post_j, folder);
        if (rel && !rel->fits_field(folder)) return "prime61_wrap_guard";
        tr.sample_stage1_mixers(T, mix_a, mix_d, gamma_v6, gamma_out, gamma_tie);
        r_fastbool_col.assign(r_s1.begin() + sh.bits, r_s1.begin() + sh.bits + log_k);
    }

    // 2. Public-statement fold (`measured separately` per Fable Round 2 §4.3 Floor #4!):
    double t_pub0 = now_ms();
    FoldedPublicStatement pub_f(stmt, folder);
    double pub_fold_dt = now_ms() - t_pub0;

    // 3. Kronecker Reverse-DAG `L_inst^T` Adjoint (`< 0.10 ms`!):
    vector<i64> sigma_t(T, 0LL);
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t)
            sigma_t[t] += folder.alpha[a * T + t];
    auto kw = rel ? rel->adjoint(std::span<const Fp3>(r_s1.data(), sh.bits), folder, mix_a, mix_d, tr.h)
                  : compute_kronecker_adjoint(cone, sh, std::span<const Fp3>(r_s1.data(), sh.bits),
                                        mix_a, mix_d, sigma_t, pub_f, gamma_out, gamma_tie);
    Fp3 r_top_zk, coeff_mp, coeff_mq;
    compute_disjoint_mask_coeffs(r_s1, r_top_zk, coeff_mp, coeff_mq);

    // 4. [P0-2 & P0-4 FIX]: Absorb `u3_post_s1` BEFORE sampling full-codeword `v4_rlc`!
    tr.h.bytes(proof.u3_post_s1.data(), sizeof(proof.u3_post_s1));
    auto v4_rlc = V4FullRlcChallenges::sample(tr.h, B, T, Rank);
    FullCodewordV4Adjoints v4_adj(Rank, vws.b4_key, v4_rlc);

    Fp3 e_end_mult = (arm_mode == 1) ? ((Fp3::one() - r_s1.back()) * eq_tau_at_r_fb + r_s1.back())
                                     : Fp3::one();
    Fp3 expected_lib_s1 = s1_running_end - e_end_mult * proof.stage1_end.prod();
    Fp3 fb_y_shift = Fp3::zero() - Fp3::one();

    // 5. Verify Causality-Sound 6-Hop `K0_36` Cascade + Terminal CDT-10 Leaf:
    const char *err = verify_hop0_and_cascade_zk(
        h0, B, T, K, spec, pk,
        [&](const ScalarBridgeChallenges &sb_chal) {
            auto rhs = compute_single_hop0_rhs(arm_mode, kw, gamma_v6, r_top_zk, fb_y_shift, proof, sb_chal);
            if (prefix) prefix->add_rhs(sb_chal, rhs);
            if (rel) rel->bus.equations(h0, folder, j_seed, sb_chal, rhs, [](int, int, int, u64) {}, true);
            return rhs;
        },
        [&](const ScalarBridgeChallenges &sb_chal, int s0_r_col, const vector<K0_36> &eq_c,
            const vector<K0_36> &eq_r, const array<array<K0_36, 64>, 5> &eq_c64) {
            auto result = contract_single_verifier_bridge(sh, arm_mode, h0, v4_adj, v4_rlc, vws.bin1_key,
                                                   folder, kw, mix_a, mix_d, gamma_v6, r_top_zk,
                                                   coeff_mp, coeff_mq, r_fastbool_col, fb_y_shift,
                                                   proof, sb_chal, s0_r_col, eq_c, eq_r, eq_c64);
            if (prefix) result = result + prefix->contract(sb_chal, s0_r_col, eq_c, eq_r, eq_c64);
            if (rel) result = result + rel->bus.contract(h0, folder, j_seed, sb_chal, s0_r_col,
                                                        eq_c, eq_r, eq_c64);
            return result;
        },
        r_s1, s1_deg, expected_lib_s1, tr.h, proof);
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

inline SuccinctProofWire prove_streamed_zk(ProverWorkspace &ws, const ReadTraceBlock &read,
                                             StageTimings *tm = nullptr, B4Prefix *prefix = nullptr,
                                             const array<u8, 32> &zk_seed = os_urandom_32()) {
    SPLIFF_CHECK(ws.relation && read);
    return prove_cone_zk(ws, {ws.shape, {}}, {}, 0, zk_seed, tm, {}, read, prefix);
}

inline const char *verify_streamed_zk(VerifierWorkspace &ws, std::span<const u8> proof,
                                      VerifyTimings *tm = nullptr, const B4Prefix *prefix = nullptr) {
    SPLIFF_CHECK(ws.relation);
    return verify_cone_zk(ws, {ws.shape, {}}, proof, tm, prefix);
}
} // namespace spliff
