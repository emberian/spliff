#include "protocol_engine.hpp"

using namespace zkevm;

// Construct a witness-free algebraic forgery attempt against `verifyOsakaProof` on an
// arbitrary unexecuted `(parentHash, blockHash)` pair and verify deterministic rejection.
static OsakaZkProof buildTranscriptConsistentShell(const OsakaVk &vk, const PublicStatement96 &pub,
                                                   int variant) {
    OsakaZkProof pf;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
        pf.log2Lanes[t] = 0;

    PlanarOsakaHop0Layout h0;
    h0.init(vk, pf.log2Lanes);
    OuterCascadeSpec spec;
    spec.init(h0);
    OuterPublicKeys pk(spec.steps.size());

    int bpDepth = 0, leafDepth = 0, nPortEvals = 0;
    OsakaZkProof::computeExpectedDepths(vk, pf.log2Lanes, bpDepth, leafDepth, nPortEvals);

    for (size_t i = 0; i < pf.u1_pre_j.size(); i++)
        pf.u1_pre_j[i] = (i * 17 + 3) % Q36;
    for (size_t i = 0; i < pf.u_libra.size(); i++)
        pf.u_libra[i] = (i * 29 + 5) % Q36;

    Hash tr(TRANSCRIPT_DOMAIN);
    tr.bytes(&pub, sizeof(pub));
    tr.bytes(pf.log2Lanes.data(), pf.log2Lanes.size());
    tr.bytes(pf.u1_pre_j.data(), sizeof(pf.u1_pre_j));
    tr.bytes(pf.u_libra.data(), sizeof(pf.u_libra));
    pf.u_quo.fill(13);
    tr.put(pf.u_quo);

    Digest seedJ{};
    {
        Hash hj = tr;
        hj.bytes("seed_J", 7);
        seedJ = hj.digest();
        tr.bytes(seedJ.data(), 32);
    }

    (void)squeezeFp3(tr, "gamma_bus");
    Fp3 zetaBus = squeezeFp3(tr, "zeta_bus");
    (void)squeezeFp3(tr, "zeta_poly");

    vector<Fp3> tauBp(bpDepth-OsakaZkProof::portBits(vk));
    for (int k = 0; k < int(tauBp.size()); k++)
        tauBp[k] = squeezeFp3(tr, "tau_bp");
    array<Fp3, 29> alphaCh{};
    for (int c = 1; c <= 28; c++)
        alphaCh[c] = squeezeFp3(tr, "alpha_ch");

    vector<vector<Fp3>> etaPort(OsakaVk::NUM_TABLES), muPoly(OsakaVk::NUM_TABLES);
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        etaPort[t].resize(vk.tables[t].busPorts.size());
        for (auto &e : etaPort[t])
            e = squeezeFp3(tr, "eta_port");
        muPoly[t].resize(vk.tables[t].polyPorts.size());
        for (auto &m : muPoly[t])
            m = squeezeFp3(tr, "mu_poly");
    }
    Fp3 lambdaBp = squeezeFp3(tr, "lambda_bp");

    // Step 1: Pass Stage-1A `Fp3` sumcheck with zero-witness constant polynomials + rigged `bpLibraEval`
    pf.bpMaskedClaim = Fp3::fromU64(42);
    tr.put(pf.bpMaskedClaim);
    pf.bpRounds.resize(bpDepth);
    vector<Fp3> rBp(bpDepth);
    Fp3 bpRun = pf.bpMaskedClaim;
    for (int k = 0; k < bpDepth; k++) {
        CubicRound cr{Fp3::fromU64(21), Fp3::zero(), Fp3::zero(), Fp3::zero()};
        cr.c1 = bpRun - (cr.c0 + cr.c0) - cr.c2 - cr.c3;
        pf.bpRounds[k] = cr;
        tr.put(cr.c0);
        tr.put(cr.c2);
        tr.put(cr.c3);
        rBp[k] = squeezeFp3(tr, "r_bp");
        bpRun = cr.eval(rBp[k]);
    }
    pf.bpPortEvals.assign(nPortEvals, Fp3::zero());
    // Solve `bpExpectedEnd + lambdaBp * bpLibraEval == bpRun`:
    (void)zetaBus;
    pf.bpPortEvals[nPortEvals - 1] = bpRun * lambdaBp.inv();
    tr.bytes(pf.bpPortEvals.data(), pf.bpPortEvals.size() * sizeof(Fp3));

    for (int i = 0; i < nPortEvals - 1; i++)
        (void)squeezeFp3(tr, "chi_bp");

    for (size_t i = 0; i < pf.u2_post_j.size(); i++)
        pf.u2_post_j[i] = (i * 31 + 7) % Q36;
    tr.bytes(pf.u2_post_j.data(), sizeof(pf.u2_post_j));

    array<array<i8, K_COLS * T_FOLD>, OsakaVk::NUM_TABLES> alphaFold{};
    {
        Sample sAlpha(tr);
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
            sAlpha.sampleSmallMatrix(alphaFold[t].data(), K_COLS * T_FOLD, 127);
        tr.bytes(alphaFold.data(), sizeof(alphaFold));
    }

    // Step 2: Pass Stage-1B `Fp3` sumcheck (`V6 + V7`) with rigged `leafEndValues`
    array<Fp3, OsakaVk::NUM_TABLES> gammaLin{};
    GramSelectors rhoTable;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        for (int j = 0; j < T_FOLD; j++)
            (void)squeezeFp3(tr, "a_leaf");
        for (int j = 0; j < T_FOLD; j++)
            (void)squeezeFp3(tr, "d_leaf");
        gammaLin[t] = squeezeFp3(tr, "gamma_lin");
        rhoTable[t].sample(tr, h0.nEpochs[t]);
    }
    Fp3 lambdaLeaf = squeezeFp3(tr, "lambda_leaf");

    pf.leafMaskedClaim = Fp3::fromU64(99);
    tr.put(pf.leafMaskedClaim);
    pf.leafRounds.resize(leafDepth);
    vector<Fp3> rLeaf(leafDepth);
    Fp3 lfRun = pf.leafMaskedClaim;
    for (int k = 0; k < leafDepth; k++) {
        CubicRound qr{Fp3::fromU64(33), {}, {}, {}};
        qr.c1 = lfRun - qr.c0 - qr.c0;
        pf.leafRounds[k] = qr;
        tr.put(qr.c0);
        tr.put(qr.c2);
        tr.put(qr.c3);
        Fp3 r = squeezeFp3(tr, "r_leaf");
        rLeaf[k] = r;
        lfRun = qr.eval(r);
    }
    pf.leafEndValues.fill(Fp3::zero());
    (void)gammaLin;
    (void)rhoTable;
    pf.leafEndValues[OsakaVk::NUM_TABLES * 2] = lfRun * lambdaLeaf.inv();
    tr.bytes(pf.leafEndValues.data(), sizeof(pf.leafEndValues));

    // Step 3: Fill Hop-0 commitments and outer hop rounds
    pf.blockRounds.resize(h0.blockDepth());
    pf.u_pre0_root.fill(11);
    pf.hop0_bridge_evals.fill(0);
    pf.leaf_lq_lifts.fill(0);

    auto nVarsOf = [](const OuterStepSpec &sp) {
        return 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
               int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
    };
    pf.hops.resize(spec.steps.size());
    for (size_t s = 0; s < spec.steps.size(); s++) {
        pf.hops[s].rounds.resize(nVarsOf(spec.steps[s]),
                                 RoundK0_36{K0_36::zero(), K0_36::zero(), K0_36::zero()});
        for (size_t i = 0; i < pf.hops[s].u_root.size(); i++)
            pf.hops[s].u_root[i] = (i * 19 + s + 1) % Q36;
    }

    // Step 4: Attempt to forge terminal opening `(leaf_t, leaf_u_cross, z_terminal)` without a valid witness
    pf.leaf_t.assign(size_t(spec.m_leaf) * spec.kb_leaf * 64, 0ULL);
    pf.leaf_u_cross.assign(size_t(spec.m_leaf) * spec.m_leaf * 64, 0ULL);
    pf.z_terminal.assign(size_t(spec.r_leaf) * 64, 0LL);

    if (variant == 1) {
        // Choose non-zero short `z_terminal` and set `T_gauss = A_leaf * z_terminal` (`T_leaf = 0`)
        for (size_t i = 0; i < pf.z_terminal.size(); i++)
            pf.z_terminal[i] = i64((i % 7) - 3);
        vector<u64> tG;
        pk.leaf_key.commit_cols_fast_slots(pf.z_terminal.data(), pf.z_terminal.size(), 1,
                                           spec.r_leaf, spec.kb_leaf, tG);
        Hash h = tr;
        h.bytes(pf.leaf_t.data(),pf.leaf_t.size()*sizeof(u64));
        h.bytes(tG.data(),tG.size()*sizeof(u64));
        h.bytes(pf.leaf_u_cross.data(),pf.leaf_u_cross.size()*sizeof(u64));
        pf.terminalSeed = h.digest();
    } else if (variant == 2) {
        // Exceed `leaf_linf_bound`
        pf.z_terminal[0] = spec.leaf_linf_bound + 5;
    }

    return pf;
}

int main(int argc, char **argv) {
    require(argc == 2, "usage: test_forgery <emitted_vk_dir>");
    OsakaVk vk;
    vk.loadAll(argv[1]);

    PublicStatement96 fakePub{};
    fakePub.cfgDigest = vk.cfgDigest;
    for (int i = 0; i < 32; i++) {
        fakePub.parentHash[i] = u8(0x11 + i);
        fakePub.blockHash[i] = u8(0xa0 + i);
    }

    // Case 0: Zero-witness shell with `z_terminal = 0, T = 0`
    for (int variant = 0; variant <= 2; variant++) {
        OsakaZkProof forged = buildTranscriptConsistentShell(vk, fakePub, variant);
        vector<u8> wire = forged.serialize();
        string err;
        bool ok = verifyOsakaProof(vk, fakePub, wire.data(), wire.size(), &err);
        require(!ok, "FATAL: witness-free outer forgery variant " + std::to_string(variant) +
                         " was accepted!");
        printf("PASS [variant %d rejected]: %s (wire=%zu B)\n", variant, err.c_str(), wire.size());
    }

    // Case 3: Tampered `cfg_digest` must reject immediately
    {
        PublicStatement96 badCfg = fakePub;
        badCfg.cfgDigest[0] ^= 0x01;
        OsakaZkProof forged = buildTranscriptConsistentShell(vk, fakePub, 0);
        vector<u8> wire = forged.serialize();
        string err;
        require(!verifyOsakaProof(vk, badCfg, wire.data(), wire.size(), &err),
                "FATAL: bad cfgDigest accepted");
        printf("PASS [bad cfg_digest rejected]: %s\n", err.c_str());
    }

    // Case 4: All-zero `blockHash` must reject immediately
    {
        PublicStatement96 zeroBh = fakePub;
        zeroBh.blockHash.fill(0);
        OsakaZkProof forged = buildTranscriptConsistentShell(vk, fakePub, 0);
        vector<u8> wire = forged.serialize();
        string err;
        require(!verifyOsakaProof(vk, zeroBh, wire.data(), wire.size(), &err),
                "FATAL: zero blockHash accepted");
        printf("PASS [zero block_hash rejected]: %s\n", err.c_str());
    }

    printf("ALL 5 WITNESS-FREE OUTER FORGERY CHECKS DETERMINISTICALLY REJECTED.\n");
    return 0;
}
