#include "protocol.hpp"

static inline double medianOf(vector<double> v) {
    CHECK(!v.empty());
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void runKnownAnswerTests() {
    // 1. SHA-256("abc") portable vs ARMv8 hardware crypto
    u8 blk[64]{};
    blk[0] = 'a';
    blk[1] = 'b';
    blk[2] = 'c';
    blk[3] = 0x80;
    blk[63] = 24;
    u32 s_ref[8], s_fast[8];
    memcpy(s_ref, pq_native::SHA256_IV, 32);
    memcpy(s_fast, pq_native::SHA256_IV, 32);
    pq_native::sha256_compress_ref(s_ref, blk);
    pq_native::sha256_compress_fast(s_fast, blk);
    u32 abc[8] = {0xba7816bfu, 0x8f01cfeau, 0x414140deu, 0x5dae2223u,
                  0xb00361a3u, 0x96177a9cu, 0xb410ff61u, 0xf20015adu};
    CHECK(memcmp(s_ref, abc, 32) == 0 && memcmp(s_fast, abc, 32) == 0);

    // 2. BLAKE3 single-chunk compressions (64 B, 80 B, 960 B) vs official blake3_hasher
    for (size_t len : {size_t(64), size_t(80), size_t(960)}) {
        vector<u8> msg(len);
        for (size_t i = 0; i < len; i++)
            msg[i] = u8(i * 131 + 17);
        u8 ref16[16];
        pq_native::blake3_hash_trunc(msg.data(), len, ref16, 16);

        u32 cv[8];
        memcpy(cv, pq_native::BLAKE3_IV, 32);
        size_t nb = (len + 63) / 64;
        for (size_t b = 0; b < nb; b++) {
            u8 block[64]{};
            size_t blen = std::min(size_t(64), len - b * 64);
            memcpy(block, msg.data() + b * 64, blen);
            u32 fl = (b == 0 ? 1u : 0u) | (b + 1 == nb ? 10u : 0u);
            pq_native::blake3_compress_ref(cv, block, u32(blen), fl);
        }
        u8 got16[16];
        for (int w = 0; w < 4; w++)
            pq_native::store_le32(got16 + 4 * w, cv[w]);
        CHECK(memcmp(ref16, got16, 16) == 0);
    }

    // 3. Cubic extension F_p[X]/(X^3 - 5) irreducibility & product associativity
    u64 e = (prime - 1) / 3, base = 5, res = 1;
    for (; e; e >>= 1) {
        if (e & 1)
            res = u64(u128(base) * res % prime);
        base = u64(u128(base) * base % prime);
    }
    CHECK(res != 1);
    Sample smp(Hash("ef_pq/kat/field"));
    for (int i = 0; i < 2048; i++) {
        F x = smp.field(), y = smp.field(), z = smp.field();
        CHECK((x * y) * z == x * (y * z));
        CHECK(x * (y + z) == x * y + x * z);
    }
    printf("PASS [KAT] SHA-256(ARMv8+ref), BLAKE3(64/80/960B), F_{p^3} cubic field\n");
}

// Corrupt witness & run trace to test BOTH circuit-level Positive-Cone rejection
// AND full Verifier rejection if a dishonest prover attempts to submit a proof!
static void verifyDishonestRejection(const char *label,
                                     pq_circuits::WorkloadBatch &wb,
                                     const CompiledDag &dag,
                                     ProverEngine &prover,
                                     StandaloneVerifier &ver) {
    int bad = wb.generateTrace(dag, prover.w, prover.v);
    CHECK(bad > 0);
    // Even if a dishonest prover runs the entire commitment + fold + sumcheck on
    // their inconsistent trace, the verifier MUST reject!
    // Note: SumcheckEngine asserts msg.at0 + msg.at1 == claim on honest runs, so
    // simulate a dishonest prover bypassing prover-side self-checks:
    Transcript tr;
    prover.cm.runMetal(prover.w, prover.p.c, prover.arena);
    prover.proj.expand(tr.bindC(wb, dag, prover.p));
    prover.proj.gpu(prover.w, prover.p.y, prover.arena);
    computeGram(wb.cfg, false, wb.m, prover.v, prover.p.g);
    computeParityGrams(wb.cfg, wb.m, wb.link_man_rows, prover.w.p,
                       prover.p.g_even.p, prover.p.g_odd.p);
    tr.bindYG(prover.p, prover.fold);
    prover.fold.metal(prover.w, prover.p.z);
    prover.fold.metal(prover.v, prover.vf);
    Mixer mix = tr.bindZ(prover.p);
    Target goal(prover.p, prover.fold);

    // Run sumcheck rounds without honest CHECK abort
    size_t half_len = size_t(1) << (wb.bits - 1);
    vector<Pair> b0(half_len), b1(half_len >> 1);
    int T = wb.cfg.T;
    Round m0{};
    for (size_t j = 0; j < half_len; j++) {
        Pair x = (int(2 * j) < wb.m) ? mix.dot(prover.vf.p + (2 * j) * T) : Pair{};
        Pair y = (int(2 * j + 1) < wb.m) ? mix.dot(prover.vf.p + (2 * j + 1) * T) : Pair{};
        m0.at0 = m0.at0 + x.prod();
        m0.at1 = m0.at1 + y.prod();
        m0.leading = m0.leading + (y - x).prod();
    }
    prover.p.rounds[0] = m0;
    F r0 = tr.challenge(0, m0);
    for (size_t j = 0; j < half_len; j++) {
        Pair x = (int(2 * j) < wb.m) ? mix.dot(prover.vf.p + (2 * j) * T) : Pair{};
        Pair y = (int(2 * j + 1) < wb.m) ? mix.dot(prover.vf.p + (2 * j + 1) * T) : Pair{};
        b0[j] = x + (y - x) * r0;
    }
    Pair *in = b0.data(), *out = b1.data();
    size_t len = half_len;
    for (int rnd = 1; rnd < wb.bits; rnd++) {
        len >>= 1;
        Round msg{};
        for (size_t j = 0; j < len; j++) {
            Pair x = in[2 * j], y = in[2 * j + 1];
            msg.at0 = msg.at0 + x.prod();
            msg.at1 = msg.at1 + y.prod();
            msg.leading = msg.leading + (y - x).prod();
        }
        prover.p.rounds[rnd] = msg;
        F ch = tr.challenge(rnd, msg);
        for (size_t j = 0; j < len; j++)
            out[j] = in[2 * j] + (in[2 * j + 1] - in[2 * j]) * ch;
        std::swap(in, out);
    }
    prover.p.end = *in;

    const char *err = ver.verify(prover.p, true);
    CHECK(err != nullptr);
    printf("  REJECT [dishonest prover + verifier] %-32s => bad_lanes=%d verifier_err=%s\n",
           label, bad, err);
}

static void runProtocolFaultSuite(const char *tag,
                                  pq_circuits::WorkloadBatch &wb,
                                  Proof &honest_p, StandaloneVerifier &ver) {
    auto mustReject = [&](const char *what) {
        const char *err = ver.verify(honest_p, true);
        CHECK(err != nullptr);
        printf("  REJECT [protocol fault] %s %-26s => %s\n", tag, what, err);
    };
    honest_p.c[17] ^= 1u;
    mustReject("C_bit_flip");
    honest_p.c[17] ^= 1u;

    honest_p.y[259] ^= 1;
    mustReject("Y_projection_flip");
    honest_p.y[259] ^= 1;

    int K = wb.cfg.K;
    honest_p.g[0 * K + 1] += 1;
    honest_p.g[1 * K + 0] += 1;
    mustReject("G_gram_lie");
    honest_p.g[0 * K + 1] -= 1;
    honest_p.g[1 * K + 0] -= 1;

    int el = wb.active_even_links[0];
    honest_p.g_even[el * K + (el + 1)] -= 1;
    honest_p.g_even[(el + 1) * K + el] -= 1;
    mustReject("G_even_merkle_link_break");
    honest_p.g_even[el * K + (el + 1)] += 1;
    honest_p.g_even[(el + 1) * K + el] += 1;

    honest_p.z[wb.link_man_rows + 5] ^= 1;
    mustReject("W_folded_bit_flip");
    honest_p.z[wb.link_man_rows + 5] ^= 1;

    honest_p.rounds[wb.bits / 2].at1.a ^= 1ull;
    mustReject("sumcheck_round_poly");
    honest_p.rounds[wb.bits / 2].at1.a ^= 1ull;

    std::swap(honest_p.end.x, honest_p.end.y);
    mustReject("sumcheck_terminal_swap");
    std::swap(honest_p.end.x, honest_p.end.y);

    // Confirm clean restoration accepts!
    CHECK(ver.verify(honest_p, true) == nullptr);
}

static void runSelfTests() {
    double t0 = ms();
    runKnownAnswerTests();
    metalInitDevice();

    // --- 1 & 2. Small-lane self-test of leanXMSS-BLAKE3 and leanXMSS-SHA256 ---
    for (bool use_sha : {false, true}) {
        const char *tag = use_sha ? "leanXMSS-SHA256" : "leanXMSS-BLAKE3";
        double tc = ms();
        CompiledDag dag = pq_circuits::buildLeanXmssSegmentDag(use_sha);
        printf("CIRCUIT [%s] n=%d committed_bits/layer, pub=%d, priv=%d, ops=%zu (%.1f ms)\n",
               tag, dag.n, dag.pub_bits, dag.priv_bits, dag.ops.size(),
               ms() - tc);

        // Build a compact K=64, lanes=1 batch (32 full 2-layer leanXMSS signatures!) for exhaustive CPU==Metal + 4-way forgery tests
        pq_circuits::WorkloadBatch wb;
        wb.name = tag;
        wb.ckind = use_sha ? pq_circuits::CircuitKind::LEANXMSS_SHA256
                           : pq_circuits::CircuitKind::LEANXMSS_BLAKE3;
        wb.cfg = {64, 4, 17};
        wb.num_sigs = 32;
        wb.segs_per_sig = 2;
        wb.lanes_per_col = 1;
        wb.initDims(dag);
        for (int p = 0; p < 32; p++)
            wb.active_even_links.push_back(2 * p);

        pq_native::LeanXmssValidator val;
        val.init(use_sha, 777u, 3u);
        auto putBytes = [](u8 *dst, int off, const u8 *bytes, int nbytes) {
            for (int b = 0; b < nbytes; b++)
                for (int k = 0; k < 8; k++)
                    dst[off + b * 8 + k] = (bytes[b] >> k) & 1u;
        };
        for (int p = 0; p < 32; p++) {
            u8 msg[32];
            Hash hm("ef_pq/selftest/lx");
            hm.put(u32(use_sha));
            hm.put(u32(p));
            hm.get(msg, 32);
            auto sig = val.sign(u32(p), msg);
            CHECK(pq_native::leanxmss_verify_native(use_sha, val.pk, msg, sig));

            // Native 4-way negative check
            u8 bad_msg[32];
            memcpy(bad_msg, msg, 32);
            bad_msg[0] ^= 1;
            CHECK(!pq_native::leanxmss_verify_native(use_sha, val.pk, bad_msg, sig));
            auto bad_sig = sig;
            bad_sig.layer[0].y[0][0] ^= 1;
            CHECK(!pq_native::leanxmss_verify_native(use_sha, val.pk, msg, bad_sig));
            bad_sig = sig;
            bad_sig.layer[0].path[5][0] ^= 1;
            CHECK(!pq_native::leanxmss_verify_native(use_sha, val.pk, msg, bad_sig));
            auto bad_pk = val.pk;
            bad_pk.root[0] ^= 1;
            CHECK(!pq_native::leanxmss_verify_native(use_sha, bad_pk, msg, sig));

            u32 sha_iv_p[8];
            if (use_sha)
                pq_native::lx_precompute_sha_iv(val.pk.P, sha_iv_p);
            const u32 *iv_ptr = use_sha ? sha_iv_p : nullptr;
            u8 leaf0[16], X_bot[16];
            CHECK(pq_native::lx_ots_leaf(use_sha, val.pk.P, iv_ptr, 0, sig.idx,
                                         msg, 32, sig.layer[0], leaf0));
            pq_native::lx_tree_fold(use_sha, val.pk.P, iv_ptr, 0, sig.idx,
                                    leaf0, sig.layer[0].path, X_bot);

            for (int seg = 0; seg < 2; seg++) {
                int col = 2 * p + seg;
                u8 *pb = wb.inst_pub_bits[col].data();
                u8 *pr = wb.inst_priv_bits[col].data();
                pb[0] = u8(col & 1);
                pb[1] = u8(seg == 0 ? 1 : 0);
                pb[2] = u8(seg == 1 ? 1 : 0);
                pb[3] = u8(seg);
                putBytes(pb, 4, val.pk.P, 16);
                u32 ev = (seg == 0) ? sig.idx : (sig.idx >> 16);
                for (int b = 0; b < 32; b++)
                    pb[132 + b] = (ev >> b) & 1u;
                if (seg == 0)
                    putBytes(pb, 164, msg, 32);
                else
                    putBytes(pb, 420, val.pk.root, 16);

                for (int b = 0; b < 128; b++) {
                    u8 xb = (X_bot[b / 8] >> (b % 8)) & 1u;
                    pr[b] = xb;
                    pr[128 + b] = 1u - xb;
                    pr[256 + b] = 0u;
                    pr[384 + b] = 1u;
                }
                const auto &ls = sig.layer[seg];
                putBytes(pr, pq_circuits::LeanXmssCircuitLayout::OFF_RHO,
                         ls.rho, 16);
                u8 mr[48], D[16], dg[64];
                if (seg == 0) {
                    memcpy(mr, msg, 32);
                    memcpy(mr + 32, ls.rho, 16);
                    pq_native::lx_th(use_sha, val.pk.P, iv_ptr,
                                     pq_native::LeanXmssAddr::msg(0, ev), mr,
                                     48, D);
                } else {
                    memcpy(mr, X_bot, 16);
                    memcpy(mr + 16, ls.rho, 16);
                    pq_native::lx_th(use_sha, val.pk.P, iv_ptr,
                                     pq_native::LeanXmssAddr::msg(1, ev), mr,
                                     32, D);
                }
                CHECK(pq_native::lx_is_codeword(D, dg));
                for (int i = 0; i < 58; i++) {
                    pr[pq_circuits::LeanXmssCircuitLayout::OFF_DSEL + 2 * i] =
                        dg[i] & 1u;
                    pr[pq_circuits::LeanXmssCircuitLayout::OFF_DSEL + 2 * i +
                       1] = (dg[i] >> 1) & 1u;
                    putBytes(pr,
                             pq_circuits::LeanXmssCircuitLayout::OFF_Y +
                                 i * 128,
                             ls.y[i], 16);
                }
                for (int lam = 0; lam < 16; lam++)
                    putBytes(pr,
                             pq_circuits::LeanXmssCircuitLayout::OFF_PATH +
                                 lam * 128,
                             ls.path[lam], 16);
            }
        }
        wb.syncPubCols(dag);

        AjtaiKey key(wb.cfg, wb.m, true);
        ProverEngine prover(wb, dag, key, true);
        StandaloneVerifier ver(wb, dag, key);

        // Verify 0 bad lanes, schoolbook parity, AND CPU == Metal byte-for-byte!
        CHECK(wb.generateTrace(dag, prover.w, prover.v) == 0);
        prover.prove(false); // warmup page tables
        auto st_metal = prover.prove(false);
        verifySchoolbookCol(key, prover.w.p, prover.p.c.p, 0);
        verifySchoolbookCol(key, prover.w.p, prover.p.c.p, 31);
        CHECK(ver.verify(prover.p, true) == nullptr);

        vector<u8> metal_bytes(prover.p.rawWireBytes());
        size_t off = 0;
        prover.p.fields([&](const void *src, size_t len) {
            memcpy(metal_bytes.data() + off, src, len);
            off += len;
        });

        auto st_cpu = prover.prove(true);
        vector<u8> cpu_bytes(prover.p.rawWireBytes());
        off = 0;
        prover.p.fields([&](const void *src, size_t len) {
            memcpy(cpu_bytes.data() + off, src, len);
            off += len;
        });
        CHECK(metal_bytes == cpu_bytes);
        printf("PASS [%s] 32/32 valid sigs accepted, schoolbook OK, CPU==Metal byte-exact (Metal=%.1fms [trace=%.1f cm=%.1f prj=%.1f gr=%.1f fld=%.1f sc=%.1f] CPU=%.1fms)\n",
               tag, st_metal.total_prove_ms, st_metal.trace_ms,
               st_metal.commit_ms, st_metal.proj_ms, st_metal.gram_ms,
               st_metal.fold_w_ms + st_metal.fold_v_ms,
               st_metal.sc_r0_ms + st_metal.sc_rounds_ms,
               st_cpu.total_prove_ms);

        // Protocol fault tests
        runProtocolFaultSuite(tag, wb, prover.p, ver);

        // Mandatory 4 Application-Level Forgery Rejection Tests!
        // (a) Forged message: flip bit in Layer 0 message_hash (pub bit 164)
        wb.inst_pub_bits[0][164] ^= 1;
        wb.syncPubCols(dag);
        CHECK(ver.verify(prover.p, true) != nullptr); // rejected against honest proof!
        verifyDishonestRejection("(a) forged_message", wb, dag, prover, ver);
        wb.inst_pub_bits[0][164] ^= 1;
        wb.syncPubCols(dag);

        // (b) Mutated WOTS+ digit (selector wire & chain value!)
        wb.inst_priv_bits[0][pq_circuits::LeanXmssCircuitLayout::OFF_DSEL] ^= 1;
        verifyDishonestRejection("(b1) mutated_WOTS_digit_selector", wb, dag,
                                 prover, ver);
        wb.inst_priv_bits[0][pq_circuits::LeanXmssCircuitLayout::OFF_DSEL] ^= 1;

        wb.inst_priv_bits[0][pq_circuits::LeanXmssCircuitLayout::OFF_Y] ^= 1;
        verifyDishonestRejection("(b2) mutated_WOTS_chain_value", wb, dag,
                                 prover, ver);
        wb.inst_priv_bits[0][pq_circuits::LeanXmssCircuitLayout::OFF_Y] ^= 1;

        // (c) Flipped Merkle sibling bit
        wb.inst_priv_bits[1][pq_circuits::LeanXmssCircuitLayout::OFF_PATH + 37] ^= 1;
        verifyDishonestRejection("(c) flipped_Merkle_sibling_bit", wb, dag,
                                 prover, ver);
        wb.inst_priv_bits[1][pq_circuits::LeanXmssCircuitLayout::OFF_PATH + 37] ^= 1;

        // (d) Wrong PK.root (Layer 1 pub bit 420)
        // Re-prove honest first to also test verifier rejection against honest proof
        prover.prove(false);
        CHECK(ver.verify(prover.p, true) == nullptr);
        wb.inst_pub_bits[1][420] ^= 1;
        wb.syncPubCols(dag);
        CHECK(ver.verify(prover.p, true) != nullptr);
        verifyDishonestRejection("(d) wrong_PK_root", wb, dag, prover, ver);
        wb.inst_pub_bits[1][420] ^= 1;
        wb.syncPubCols(dag);
    }

    // --- 3. Full FIPS 205 SLH-DSA-SHA2-128s (8 signatures) Self-Test + 4-Way Forgery ---
    {
        const char *tag = "SLH-DSA-SHA2-128s-8";
        double tc = ms();
        CompiledDag dag = pq_circuits::buildSlhDsaSegmentDag();
        printf("CIRCUIT [%s] n=%d committed_bits/seg, pub=%d, priv=%d, ops=%zu (%.1f ms)\n",
               tag, dag.n, dag.pub_bits, dag.priv_bits, dag.ops.size(),
               ms() - tc);

        pq_circuits::WorkloadBatch wb;
        vector<pq_native::SlhPk> pks;
        vector<array<u8, 32>> msgs;
        vector<pq_native::SlhSig> sigs;
        vector<int> comps;
        pq_circuits::populateSlhDsaBatch(8, dag, wb, pks, msgs, sigs, comps);
        double avg_c =
            std::accumulate(comps.begin(), comps.end(), 0.0) / comps.size();
        printf("NATIVE [SLH-DSA-SHA2-128s] 8/8 FIPS-205 sigs verified! SHA-256 compressions/sig: mean=%.1f min=%d max=%d\n",
               avg_c, *std::min_element(comps.begin(), comps.end()),
               *std::max_element(comps.begin(), comps.end()));

        // Native 4-way forgery check on SLH-DSA-SHA2-128s
        auto bad_msg = msgs[0];
        bad_msg[0] ^= 1;
        CHECK(!pq_native::slh_verify_native(pks[0], bad_msg.data(), sigs[0]));
        auto bad_sig = sigs[0];
        bad_sig.ht[2].wots[4][0] ^= 1;
        CHECK(!pq_native::slh_verify_native(pks[0], msgs[0].data(), bad_sig));
        bad_sig = sigs[0];
        bad_sig.fors[3].auth[7][0] ^= 1;
        CHECK(!pq_native::slh_verify_native(pks[0], msgs[0].data(), bad_sig));
        auto bad_pk = pks[0];
        bad_pk.root[0] ^= 1;
        CHECK(!pq_native::slh_verify_native(bad_pk, msgs[0].data(), sigs[0]));

        AjtaiKey key(wb.cfg, wb.m, true);
        ProverEngine prover(wb, dag, key, true);
        StandaloneVerifier ver(wb, dag, key);

        CHECK(wb.generateTrace(dag, prover.w, prover.v) == 0);
        prover.prove(false); // warmup
        auto st_metal = prover.prove(false);
        verifySchoolbookCol(key, prover.w.p, prover.p.c.p, 0);
        verifySchoolbookCol(key, prover.w.p, prover.p.c.p, 7);
        CHECK(ver.verify(prover.p, true) == nullptr);

        vector<u8> metal_bytes(prover.p.rawWireBytes());
        size_t off = 0;
        prover.p.fields([&](const void *src, size_t len) {
            memcpy(metal_bytes.data() + off, src, len);
            off += len;
        });
        auto st_cpu = prover.prove(true);
        vector<u8> cpu_bytes(prover.p.rawWireBytes());
        off = 0;
        prover.p.fields([&](const void *src, size_t len) {
            memcpy(cpu_bytes.data() + off, src, len);
            off += len;
        });
        CHECK(metal_bytes == cpu_bytes);
        printf("PASS [%s] 8/8 valid sigs accepted, schoolbook OK, CPU==Metal byte-exact (Metal=%.1fms [trace=%.1f cm=%.1f prj=%.1f gr=%.1f fld=%.1f sc=%.1f] CPU=%.1fms)\n",
               tag, st_metal.total_prove_ms, st_metal.trace_ms,
               st_metal.commit_ms, st_metal.proj_ms, st_metal.gram_ms,
               st_metal.fold_w_ms + st_metal.fold_v_ms,
               st_metal.sc_r0_ms + st_metal.sc_rounds_ms,
               st_cpu.total_prove_ms);

        runProtocolFaultSuite(tag, wb, prover.p, ver);

        // Mandatory 4 Application-Level Forgery Rejection Tests on SLH-DSA-SHA2-128s!
        // (a) Forged message (Seg 0 pub bit 264)
        wb.inst_pub_bits[0][264] ^= 1;
        wb.syncPubCols(dag);
        CHECK(ver.verify(prover.p, true) != nullptr);
        verifyDishonestRejection("(a) slh_forged_message", wb, dag, prover, ver);
        wb.inst_pub_bits[0][264] ^= 1;
        wb.syncPubCols(dag);

        // (b) Mutated WOTS+ digit (Seg 1 committed WOTS+ digit selector & WOTS+ chain value)
        wb.inst_priv_bits[1][pq_circuits::SlhCircuitLayout::OFF_WOTS_DSEL] ^= 1;
        verifyDishonestRejection("(b1) slh_mutated_WOTS_digit_selector", wb,
                                 dag, prover, ver);
        wb.inst_priv_bits[1][pq_circuits::SlhCircuitLayout::OFF_WOTS_DSEL] ^= 1;

        wb.inst_priv_bits[1][pq_circuits::SlhCircuitLayout::OFF_WOTS_SIG] ^= 1;
        verifyDishonestRejection("(b2) slh_mutated_WOTS_chain_value", wb, dag,
                                 prover, ver);
        wb.inst_priv_bits[1][pq_circuits::SlhCircuitLayout::OFF_WOTS_SIG] ^= 1;

        // (c) Flipped Merkle sibling bit (FORS tree auth path AND XMSS tree auth path!)
        wb.inst_priv_bits[0][pq_circuits::SlhCircuitLayout::OFF_FORS_AUTH + 19] ^= 1;
        verifyDishonestRejection("(c1) slh_flipped_FORS_Merkle_sibling", wb,
                                 dag, prover, ver);
        wb.inst_priv_bits[0][pq_circuits::SlhCircuitLayout::OFF_FORS_AUTH + 19] ^= 1;

        wb.inst_priv_bits[7][pq_circuits::SlhCircuitLayout::OFF_XMSS_AUTH + 19] ^= 1;
        verifyDishonestRejection("(c2) slh_flipped_XMSS_Merkle_sibling", wb,
                                 dag, prover, ver);
        wb.inst_priv_bits[7][pq_circuits::SlhCircuitLayout::OFF_XMSS_AUTH + 19] ^= 1;

        // (d) Wrong PK.root (Seg 7 pub bit 136)
        prover.prove(false);
        CHECK(ver.verify(prover.p, true) == nullptr);
        wb.inst_pub_bits[7][136] ^= 1;
        wb.syncPubCols(dag);
        CHECK(ver.verify(prover.p, true) != nullptr);
        verifyDishonestRejection("(d) slh_wrong_PK_root", wb, dag, prover, ver);
        wb.inst_pub_bits[7][136] ^= 1;
        wb.syncPubCols(dag);
    }

    printf("ALL SELF-TESTS PASSED 100%% in %.2f s!\n", (ms() - t0) / 1000.0);
}

static void runWorkloadBenchmark(const string &mode, int metal_runs,
                                 int cpu_runs) {
    metalInitDevice();
    double t_setup0 = ms();
    CompiledDag dag;
    pq_circuits::WorkloadBatch wb;

    if (mode == "leanxmss-blake3" || mode == "leanxmss-sha256") {
        bool use_sha = (mode == "leanxmss-sha256");
        dag = pq_circuits::buildLeanXmssSegmentDag(use_sha);
        vector<pq_native::LeanXmssPk> pks;
        vector<array<u8, 32>> msgs;
        vector<pq_native::LeanXmssSig> sigs;
        pq_circuits::populateLeanXmssBatch(use_sha, dag, wb, pks, msgs, sigs);
    } else if (mode == "slh-dsa-8" || mode == "slh-dsa-64") {
        int n_sigs = (mode == "slh-dsa-8") ? 8 : 64;
        dag = pq_circuits::buildSlhDsaSegmentDag();
        vector<pq_native::SlhPk> pks;
        vector<array<u8, 32>> msgs;
        vector<pq_native::SlhSig> sigs;
        vector<int> comps;
        pq_circuits::populateSlhDsaBatch(n_sigs, dag, wb, pks, msgs, sigs,
                                         comps);
        double avg_c =
            std::accumulate(comps.begin(), comps.end(), 0.0) / comps.size();
        printf("SLH_COMPR_AUDIT sigs=%d mean_sha256=%.1f min=%d max=%d\n",
               n_sigs, avg_c, *std::min_element(comps.begin(), comps.end()),
               *std::max_element(comps.begin(), comps.end()));
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        exit(2);
    }
    double t_setup1 = ms();

    AjtaiKey key(wb.cfg, wb.m, true);
    ProverEngine prover(wb, dag, key, true);
    StandaloneVerifier ver(wb, dag, key);
    double t_setup2 = ms();

    size_t total_bits = size_t(wb.cfg.K) * wb.m;
    printf("BENCH_SETUP mode=%s sigs=%d K=%d kappa=%d T=%d lanes_col=%d dag_n=%d m=%d rounds=%d total_bits=%zu (%.3f Gb) fixture_ms=%.1f key_ms=%.1f\n",
           wb.name.c_str(), wb.num_sigs, wb.cfg.K, wb.cfg.kappa, wb.cfg.T,
           wb.lanes_per_col, dag.n, wb.m, wb.bits, total_bits,
           double(total_bits) / 1e9, t_setup1 - t_setup0, t_setup2 - t_setup1);

    // Warmup Metal 4 + timed Metal 4 runs FIRST (so prover_rss_gib reflects pure Metal prover RSS before verifier/CPU scratch!)
    CHECK(wb.generateTrace(dag, prover.w, prover.v) == 0);
    prover.prove(false);

    vector<StageTimings> m_times;
    for (int r = 0; r < metal_runs; r++) {
        auto st = prover.prove(false);
        m_times.push_back(st);
        printf("RUN_METAL,%s,%d,trace=%.2f,commit=%.2f,fs=%.2f,proj=%.2f,gram=%.2f,foldW=%.2f,foldV=%.2f,bindZ=%.2f,scR0=%.2f,scRest=%.2f,TOTAL=%.2f,sigs_per_s=%.2f,rss_GiB=%.3f\n",
               wb.name.c_str(), r + 1, st.trace_ms, st.commit_ms,
               st.fs_expand_ms, st.proj_ms, st.gram_ms, st.fold_w_ms,
               st.fold_v_ms, st.bind_z_ms, st.sc_r0_ms, st.sc_rounds_ms,
               st.total_prove_ms,
               double(wb.num_sigs) * 1000.0 / st.total_prove_ms, st.rss_gib);
    }

    double prover_live_rss = currentRssGiB();
    double metal_peak_rss = peakRssGiB();

    verifySchoolbookCol(key, prover.w.p, prover.p.c.p, 0);

    vector<u8> ref_wire(prover.p.rawWireBytes());
    {
        size_t off = 0;
        prover.p.fields([&](const void *src, size_t len) {
            memcpy(ref_wire.data() + off, src, len);
            off += len;
        });
    }

    // Timed Standalone Verifier runs (both full raw-leaf and Peregrine leaf+tie)
    vector<double> v_full_ms, v_leaf_ms, v_core_ms;
    for (int r = 0; r < 3; r++) {
        double vt0 = ms(), leaf_t = 0, core_t = 0;
        const char *err = ver.verify(prover.p, true, &leaf_t, &core_t);
        double vt1 = ms();
        CHECK(err == nullptr);
        v_full_ms.push_back(vt1 - vt0);
        v_leaf_ms.push_back(leaf_t);
        v_core_ms.push_back(core_t);
    }

    // Timed 12-thread CPU runs + byte-exact match against Metal 4!
    vector<StageTimings> c_times;
    for (int r = 0; r < cpu_runs; r++) {
        auto st = prover.prove(true);
        c_times.push_back(st);
        if (r == 0) {
            vector<u8> cpu_wire(prover.p.rawWireBytes());
            size_t off = 0;
            prover.p.fields([&](const void *src, size_t len) {
                memcpy(cpu_wire.data() + off, src, len);
                off += len;
            });
            CHECK(cpu_wire == ref_wire);
            printf("PASS [%s] 12-thread CPU proof matches Metal 4 proof BYTE-FOR-BYTE (%zu bytes)!\n",
                   wb.name.c_str(), cpu_wire.size());
        }
        printf("RUN_CPU,%s,%d,trace=%.2f,commit=%.2f,fs=%.2f,proj=%.2f,gram=%.2f,foldW=%.2f,foldV=%.2f,bindZ=%.2f,scR0=%.2f,scRest=%.2f,TOTAL=%.2f,sigs_per_s=%.2f,rss_GiB=%.3f\n",
               wb.name.c_str(), r + 1, st.trace_ms, st.commit_ms,
               st.fs_expand_ms, st.proj_ms, st.gram_ms, st.fold_w_ms,
               st.fold_v_ms, st.bind_z_ms, st.sc_r0_ms, st.sc_rounds_ms,
               st.total_prove_ms,
               double(wb.num_sigs) * 1000.0 / st.total_prove_ms, st.rss_gib);
    }

    auto extr = [](const vector<StageTimings> &v, auto field) {
        vector<double> out;
        for (const auto &x : v)
            out.push_back(x.*field);
        return out;
    };
    auto m_tot = extr(m_times, &StageTimings::total_prove_ms);
    auto c_tot = extr(c_times, &StageTimings::total_prove_ms);
    double m_med = medianOf(m_tot);
    double c_med = c_tot.empty() ? 0.0 : medianOf(c_tot);
    double m_min = *std::min_element(m_tot.begin(), m_tot.end());
    double m_max = *std::max_element(m_tot.begin(), m_tot.end());

    printf("SUMMARY,%s,sigs=%d,metal_med_ms=%.2f,metal_range=%.2f-%.2f,metal_sig_s=%.2f,cpu_med_ms=%.2f,cpu_sig_s=%.2f,speedup=%.2fx,prover_rss_GiB=%.3f,peak_rss_GiB=%.3f,raw_proof_MB=%.2f,succinct_kestrel_KiB=%.2f,verify_core_ms=%.3f,verify_leaf_tie_ms=%.2f,verify_raw_full_ms=%.2f\n",
           wb.name.c_str(), wb.num_sigs, m_med, m_min, m_max,
           double(wb.num_sigs) * 1000.0 / m_med, c_med,
           c_med > 0 ? double(wb.num_sigs) * 1000.0 / c_med : 0.0,
           c_med > 0 ? c_med / m_med : 0.0, prover_live_rss, metal_peak_rss,
           double(prover.p.rawWireBytes()) / (1024.0 * 1024.0),
           prover.p.succinctKestrelKiB(), medianOf(v_core_ms),
           medianOf(v_leaf_ms), medianOf(v_full_ms));

    // Write machine-readable JSON summary to results/<mode>.json
    std::ofstream jf("results/" + mode + ".json");
    jf << "{\n"
       << "  \"workload\": \"" << wb.name << "\",\n"
       << "  \"signatures\": " << wb.num_sigs << ",\n"
       << "  \"K\": " << wb.cfg.K << ",\n"
       << "  \"kappa\": " << wb.cfg.kappa << ",\n"
       << "  \"T\": " << wb.cfg.T << ",\n"
       << "  \"lanes_per_col\": " << wb.lanes_per_col << ",\n"
       << "  \"dag_committed_bits\": " << dag.n << ",\n"
       << "  \"column_height_m\": " << wb.m << ",\n"
       << "  \"sumcheck_rounds\": " << wb.bits << ",\n"
       << "  \"total_committed_bits\": " << total_bits << ",\n"
       << "  \"metal_median_ms\": " << m_med << ",\n"
       << "  \"metal_min_ms\": " << m_min << ",\n"
       << "  \"metal_max_ms\": " << m_max << ",\n"
       << "  \"metal_sigs_per_sec\": " << (double(wb.num_sigs) * 1000.0 / m_med) << ",\n"
       << "  \"metal_trace_ms\": " << medianOf(extr(m_times, &StageTimings::trace_ms)) << ",\n"
       << "  \"metal_commit_ms\": " << medianOf(extr(m_times, &StageTimings::commit_ms)) << ",\n"
       << "  \"metal_fs_ms\": " << medianOf(extr(m_times, &StageTimings::fs_expand_ms)) << ",\n"
       << "  \"metal_proj_ms\": " << medianOf(extr(m_times, &StageTimings::proj_ms)) << ",\n"
       << "  \"metal_gram_ms\": " << medianOf(extr(m_times, &StageTimings::gram_ms)) << ",\n"
       << "  \"metal_fold_w_ms\": " << medianOf(extr(m_times, &StageTimings::fold_w_ms)) << ",\n"
       << "  \"metal_fold_v_ms\": " << medianOf(extr(m_times, &StageTimings::fold_v_ms)) << ",\n"
       << "  \"metal_bind_z_ms\": " << medianOf(extr(m_times, &StageTimings::bind_z_ms)) << ",\n"
       << "  \"metal_sumcheck_r0_ms\": " << medianOf(extr(m_times, &StageTimings::sc_r0_ms)) << ",\n"
       << "  \"metal_sumcheck_rest_ms\": " << medianOf(extr(m_times, &StageTimings::sc_rounds_ms)) << ",\n"
       << "  \"cpu_median_ms\": " << c_med << ",\n"
       << "  \"cpu_sigs_per_sec\": " << (c_med > 0 ? double(wb.num_sigs) * 1000.0 / c_med : 0.0) << ",\n"
       << "  \"prover_live_rss_gib\": " << prover_live_rss << ",\n"
       << "  \"peak_rss_gib\": " << metal_peak_rss << ",\n"
       << "  \"raw_proof_bytes\": " << prover.p.rawWireBytes() << ",\n"
       << "  \"succinct_kestrel_kib\": " << prover.p.succinctKestrelKiB() << ",\n"
       << "  \"verify_core_ms\": " << medianOf(v_core_ms) << ",\n"
       << "  \"verify_leaf_tie_ms\": " << medianOf(v_leaf_ms) << ",\n"
       << "  \"verify_raw_full_ms\": " << medianOf(v_full_ms) << "\n"
       << "}\n";
    jf.close();
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout, nullptr);
        checkLock();
        if (argc < 2) {
            puts("Usage: python3 ../../scripts/locked.py ./ef_pq_bench selftest|leanxmss-blake3|leanxmss-sha256|slh-dsa-8|slh-dsa-64 [metal_runs] [cpu_runs]");
            return 2;
        }
        string mode = argv[1];
        if (mode == "selftest") {
            runSelfTests();
            return 0;
        }
        int m_runs = argc > 2 ? atoi(argv[2]) : 5;
        int c_runs = argc > 3 ? atoi(argv[3]) : 2;
        runWorkloadBenchmark(mode, m_runs, c_runs);
        return 0;
    }
}
