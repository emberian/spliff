#pragma once
#include "zk_spliff_pcs.hpp"
#include "accelerated.hpp"
#include "gram_epochs.hpp"
#include "block_images.hpp"
#include "radix_bridge.hpp"
#include "block_sumcheck.hpp"
#include "shared_fold.hpp"
#include "prover_tiles.hpp"
#include "slot_stream.hpp"
#if defined(PROVER) && defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/mman.h>
#endif

namespace zkevm {

// Only the fixed public B4 matrix is shared across invocations. The Bin1
// matrix, opening weights, blinds and image buffers all belong to one proof.
inline const spliff::SharedBlockB4Key &publicB4Key(bool metal) {
    if (metal) {
        static const spliff::SharedBlockB4Key key(B4_RANK,true);
        return key;
    }
    static const spliff::SharedBlockB4Key key(B4_RANK,false);
    return key;
}

// ============================================================================
// Single-Source Osaka zkEVM — Shared Prover & Zero-Trace Header-Only Verifier
// Protocol Engine
//
// Cryptographic Primitives:
//   - Stage 1 Commitment: Certified `spliff::SharedBlockB4Key(Rank = 7)`
//     ($n_{\mathrm{SIS}} = 1{,}792$, `P_B4 = {2147483137, 2147478017}`) +
//     per-column CDT-7 discrete-Gaussian MLWE blinding (`A_blind r mod P_B4`).
//   - Stage 1 Projection: Certified `spliff::SharedBlockBin1(R = 256)` exact
//     integer ternary projections (`2^{-256}` rational denominator clearing).
//   - Stage 1 Folding: 18 independent `INT8` columns `[-127, 127]^{256 x 18}`
//     per table, combined `V6 + V7` Libra-masked `Fp3` sumcheck, LogUp 28-ch
//     + `PolyCarry` (`Mul256` 31-carry, `SecpModulus` 31-carry, `Mul384` 46-carry)
//     Libra-masked cubic `Fp3` sumcheck, and Fable §B.3 mod-p evaluation rows `Y_E`.
//   - Outer Cap: 7-hop ring-planar `R_36 = Z_{Q36}[X]/(X^64 + 1)` (`K0_36 = F_{Q36^8}`)
//     split-fold cascade with `u_1`, `u_libra`, `u_2`, `u_quo`, and 128-bit integer
//     CDT-11 discrete-Gaussian rejection (`sigma >= 12 * ||shift||_2`),
//     verifying BOTH `L_2` AND `L_inf` bounds and opening over `[-2, 2]^{64 * 4}`
//     (`5^{256} > 2^{594}` challenge space!).
// ============================================================================

inline void split_fp3_6limbs(Fp3 f, i64 *out6) {
    u64 c3[3] = {f.a, f.b, f.c};
    for (int i = 0; i < 3; i++) {
        out6[2 * i + 0] = i64(c3[i] & 0x7fffffffULL);
        out6[2 * i + 1] = i64(c3[i] >> 31);
    }
}

inline void seedBusPortWireGrad(const BusPortSpec &bp, Fp3 gammaBus, Fp3 wTuple, Fp3 wMult,
                                vector<Fp3> &grad) {
    if (!wTuple.isZero()) {
        grad[1] = grad[1] + wTuple * Fp3::fromU64(bp.busTag);
        Fp3 gPow = gammaBus;
        size_t nBits = bp.bitWires.size();
        for (size_t off = 0; off < nBits; off += 16) {
            size_t take = std::min<size_t>(16, nBits - off);
            for (size_t b = 0; b < take; b++) {
                Fp3 bitScale = gPow * Fp3::fromU64(1ULL << b);
                grad[bp.bitWires[off + b]] = grad[bp.bitWires[off + b]] + wTuple * bitScale;
            }
            gPow = gPow * gammaBus;
        }
    }
    if (!wMult.isZero()) {
        Fp3 signedW = bp.isSend ? wMult : -wMult;
        for (size_t b = 0; b < bp.multWires.size(); b++) {
            Fp3 bitScale = signedW * Fp3::fromU64(1ULL << b);
            grad[bp.multWires[b]] = grad[bp.multWires[b]] + bitScale;
        }
    }
}

inline void seedPolyPortWireGrad(const PolyPortSpec &pp, Fp3 zetaPoly, Fp3 wA, Fp3 wB, Fp3 wLin,
                                 vector<Fp3> &grad) {
    auto addLimbs16 = [&](const vector<u32> &wires, Fp3 baseWeight, Fp3 zStart) {
        if (baseWeight.isZero())
            return;
        Fp3 zPow = zStart;
        for (size_t off = 0; off < wires.size(); off += 16) {
            size_t take = std::min<size_t>(16, wires.size() - off);
            for (size_t b = 0; b < take; b++)
                grad[wires[off + b]] =
                    grad[wires[off + b]] + baseWeight * zPow * Fp3::fromU64(1ULL << b);
            zPow = zPow * zetaPoly;
        }
    };
    auto addCarries = [&](const vector<u32> &wires, int nCarries, int bitsPerCarry, Fp3 factor) {
        if (factor.isZero())
            return;
        Fp3 zPow = Fp3::one();
        for (int k = 0; k < nCarries; k++) {
            for (int b = 0; b < bitsPerCarry; b++)
                grad[wires[size_t(k * bitsPerCarry + b)]] =
                    grad[wires[size_t(k * bitsPerCarry + b)]] + factor * zPow * Fp3::fromU64(1ULL << b);
            zPow = zPow * zetaPoly;
        }
    };

    Fp3 factorCarry = Fp3::fromU64(65536) - zetaPoly;
    if (pp.kind == PolyKind::Mul256) {
        addLimbs16(pp.aWires, wA, Fp3::one());
        addLimbs16(pp.bWires, wB, Fp3::one());
        if (!wLin.isZero()) {
            Fp3 z16 = Fp3::one();
            for (int i = 0; i < 16; i++)
                z16 = z16 * zetaPoly;
            addLimbs16(pp.qWires, wLin, Fp3::one());
            addLimbs16(pp.rWires, wLin, z16);
            addCarries(pp.carryWires, 31, 21, wLin * factorCarry);
        }
    } else if (pp.kind == PolyKind::SecpModulus) {
        if (!wLin.isZero()) {
            Fp3 z2 = zetaPoly * zetaPoly;
            Fp3 z16 = z2;
            for (int i = 0; i < 3; i++)
                z16 = z16 * z16;
            Fp3 qFactor = Fp3::fromU64(977) + z2 - z16;
            addLimbs16(pp.aWires, wLin * qFactor, Fp3::one());
            addLimbs16(pp.bWires, wLin, Fp3::one());
            addLimbs16(pp.qWires, wLin, z16);
            addCarries(pp.carryWires, 31, 10, -(wLin * factorCarry));
        }
    } else {
        addLimbs16(pp.aWires, wA, Fp3::one());
        addLimbs16(pp.bWires, wB, Fp3::one());
        if (!wLin.isZero()) {
            Fp3 pBlsEval = Fp3::zero(), zPow = Fp3::one();
            for (int l = 0; l < 24; l++) {
                pBlsEval = pBlsEval + zPow * Fp3::fromU64(BLS381_P_LIMBS16[l]);
                zPow = zPow * zetaPoly;
            }
            addLimbs16(pp.qWires, wLin * pBlsEval, Fp3::one());
            addLimbs16(pp.rWires, wLin, Fp3::one());
            addCarries(pp.carryWires, 46, 22, wLin * factorCarry);
            Fp3 sumZ46 = Fp3::zero(), zp = Fp3::one();
            for (int k = 0; k < 46; k++) {
                sumZ46 = sumZ46 + zp;
                zp = zp * zetaPoly;
            }
            Fp3 biasTerm = wLin * factorCarry * sumZ46 * Fp3::fromU64(1ULL << 21);
            grad[pp.enableWire] = grad[pp.enableWire] - biasTerm;
        }
    }
}

// ============================================================================
// Exact NTT Vandermonde Unit-Row Transpose for `P_B4`
// ============================================================================
inline void ntt256_unit_row_transpose(const spliff::NTT256 &nt, int fIdx, u32 *rowOut256) {
    u64 vec[256] = {};
    vec[fIdx] = 1ULL;
    u32 p = nt.p;
    int k = 255;
    for (int d = 1; d <= 128; d <<= 1) {
        for (int b = 256 - 2 * d; b >= 0; b -= 2 * d) {
            u64 w = nt.z[k--].w;
            for (int j = b; j < b + d; j++) {
                u64 y0 = vec[j], y1 = vec[j + d];
                vec[j] = (y0 + y1) % p;
                u64 diff = (y0 >= y1) ? (y0 - y1) : (y0 + p - y1);
                vec[j + d] = (w * diff) % p;
            }
        }
    }
    for (int j = 0; j < 256; j++)
        rowOut256[j] = u32(vec[j]);
}

// Bin1 uses its own per-table weights. B4 projection challenges
// become available later, after the evaluation commitment.
struct BlockCombineWeights {
    TableArray<vector<i16>> wBlkY;
    void initPostJ(const Digest &seedJ, const PlanarOsakaHop0Layout &h0) {
        Hash h("osaka/bin1_block_combine/v2");
        h.bytes(seedJ.data(), 32);
        Sample s(h);
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            wBlkY[t].resize(h0.nBlks[t]);
            for (int b = 0; b < h0.nBlks[t]; b++) {
                i8 v = 0;
                while (v == 0)
                    s.sampleSmallMatrix(&v, 1, 64);
                wBlkY[t][b] = i16(v);
            }
        }
    }
};

// Sampled AFTER `u_pre0_root` freezes `(C, Y, G, Y_E, Z, R_fold)`!
struct PostHop0BridgeChallenges {
    int v4Prime[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
    int v4RowH[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
    int v4FreqF[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
    array<array<i8,T_FOLD>,PlanarQuoBankLayout::NUM_V4_SAMPLES> v4TjW{};
    TableArray<Fp3> mixYeClaim{};
    FoldPoint mixOpening{};

    static PostHop0BridgeChallenges sample(Hash &tr, int rank) {
        PostHop0BridgeChallenges ch;
        Hash hv("osaka/post_hop0_v4_coords/v2");
        Digest d = tr.digest();
        hv.bytes(d.data(), 32);
        u32 rnd[32];
        hv.get(rnd, sizeof(rnd), 0);
        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
            ch.v4Prime[q] = q & 1;
            ch.v4RowH[q] = int(rnd[2 * q] % u32(rank));
            ch.v4FreqF[q] = int(rnd[2 * q + 1] & 255u);
        }
        Sample sW(hv);
        for (auto &w : ch.v4TjW) sW.sampleSmallMatrix(w.data(),w.size(),63);
        for (auto &x : ch.mixYeClaim) x = squeezeFp3(tr,"mix_ye_cl");
        for (auto &x : ch.mixOpening) x = squeezeFp3(tr,"mix_opening");
        return ch;
    }
};

// The carry and mask commitments precede every limb batching challenge.
struct ScalarBridge5Challenges {
    array<u64, 5> otpQuoW{};

    static ScalarBridge5Challenges sample(const Hash &tr) {
        ScalarBridge5Challenges sc;
        for (int rep = 0; rep < 5; rep++) {
            sc.otpQuoW[rep] = q36_add(1ULL, sample_k0_36(tr, "sb5_otp", u64(rep)).c[0] % (Q36 - 1ULL));
        }
        return sc;
    }
};

// ============================================================================
// Outer `K0_36` Degree-2 Slot Sumcheck Prover & Verifier + Step Equations
// ============================================================================
// Each output reads two inputs. Parallel in-place compaction races with
// readers in earlier chunks. Keep one reusable destination per field type.
template<class F>
inline void foldPairs(vector<F> &v, const F &x, vector<F> &scratch) {
    const size_t n = v.size() / 2;
    if (n < 4096) {
        for (size_t j = 0; j < n; ++j)
            v[j] = v[2*j] + (v[2*j+1] - v[2*j]) * x;
        v.resize(n);
        return;
    }
    scratch.resize(n);
#if defined(OSAKA_CUDA) && defined(PROVER)
    if constexpr (std::is_same_v<F,Fp3>) {
        if (n >= 32768) {
            spliff::cudaCheck(osakaPairs(v.data(),int(n),&x,scratch.data()));
            v.swap(scratch);
            return;
        }
    }
#endif
    par(int((n + 4095) / 4096), [&](int chunk) {
        size_t begin = size_t(chunk) * 4096;
        for (size_t j = begin; j < std::min(n, begin + 4096); ++j)
            scratch[j] = v[2*j] + (v[2*j+1] - v[2*j]) * x;
    });
    v.swap(scratch);
}

inline void prove_k0_slot_sumcheck(
    const i8 *wDigits, size_t wLen, int mCols, int rCol, vector<K0_36> &qTable,
    K0_36 rawTarget, const LibraMaskK0 &libra, Hash &tr,
    vector<RoundK0_36> &roundsOut, vector<K0_36> &rChalOut, vector<u64> &zEvalPolysOut,
    K0_36 &wEvalAtROut, K0_36 &qEvalAtROut) {

    const auto &ring = ring36();
    int bitsR = int(std::bit_width(unsigned(std::max(1, rCol - 1))));
    int bitsC = int(std::bit_width(unsigned(std::max(1, mCols - 1))));
    int nVars = 3 + bitsR + bitsC;
    size_t nPow2 = 1ULL << nVars;
    const bool compact = qTable.size()!=nPow2;
    const size_t pitch = compact ? rCol : size_t(1)<<bitsR;
    require((!compact || qTable.size()==size_t(mCols)*rCol*8) &&
            libra.n_vars == nVars,"prove_k0_slot_sumcheck shape");

    vector<K0_36> pTable(qTable.size());
    par(std::min(12, mCols), [&](int tid) {
        int nt = std::min(12, mCols);
        int c0 = (mCols * tid) / nt, c1 = (mCols * (tid + 1)) / nt;
        u64 poly64[64];
        for (int col = c0; col < c1; col++) {
            for (int r = 0; r < rCol; r++) {
                size_t base = (size_t(col) * rCol + r) * 64;
                bool any = false;
                for (int j = 0; j < 64; j++) {
                    i64 v = (base + j < wLen) ? i64(wDigits[base + j]) : 0;
                    any |= (v != 0);
                    poly64[j] = q36_from_i64(v);
                }
                if (!any)
                    continue;
                auto slots = ring.poly_to_slots_k0(poly64);
                size_t idx0 = (size_t(col)*pitch+r)*8;
                for (int s = 0; s < 8; s++)
                    pTable[idx0 + s] = slots[s];
            }
        }
    });

    vector<K0_36> scratch;
    auto &qCur = qTable;

    tr.put(rawTarget);
    roundsOut.resize(nVars);
    rChalOut.resize(nVars);
    K0_36 runningClaim = rawTarget;
    size_t len = qTable.size();

    for (int rnd = 0; rnd < nVars; rnd++) {
        size_t half = len >> 1;
        int nt = (half >= 4096) ? 12 : 1;
        vector<RoundK0_36> parts(nt);
        par(nt, [&](int tid) {
            size_t b0 = (half * tid) / nt, b1 = (half * (tid + 1)) / nt;
            K0_36 a0 = K0_36::zero(), a1 = K0_36::zero(), ld = K0_36::zero();
            for (size_t j = b0; j < b1; j++) {
                const K0_36 &p0 = pTable[2 * j], &p1 = pTable[2 * j + 1];
                const K0_36 &q0 = qCur[2 * j], &q1 = qCur[2 * j + 1];
                a0 = a0 + p0 * q0;
                a1 = a1 + p1 * q1;
                ld = ld + (p1 - p0) * (q1 - q0);
            }
            parts[tid] = {a0, a1, ld};
        });

        RoundK0_36 msg = libra.round_poly(rnd, std::span<const K0_36>(rChalOut.data(), rnd));
        for (const auto &pt : parts) {
            msg.at0 = msg.at0 + pt.at0;
            msg.at1 = msg.at1 + pt.at1;
            msg.leading = msg.leading + pt.leading;
        }
        require(msg.at0 + msg.at1 == runningClaim, "prove_k0_slot_sumcheck round sum");
        roundsOut[rnd] = msg;
        tr.put(rnd);
        tr.put(msg.at0);
        tr.put(msg.leading);
        K0_36 ri = sample_k0_36(tr, "sc_r", u64(rnd));
        rChalOut[rnd] = ri;
        runningClaim = msg.eval(ri);

        foldPairs(pTable, ri, scratch);
        foldPairs(qCur, ri, scratch);
        len = half;
        if (compact && rnd == 2) {
            // The first three variables only combine slots of a single
            // ring. Padding becomes observable at the first row round.
            vector<K0_36>().swap(scratch);
            len = nPow2/8;
            for (auto *table : {&pTable,&qCur}) {
                vector<K0_36> padded(len);
                par(mCols,[&](int c) {
                    std::copy_n(table->data()+size_t(c)*pitch,rCol,
                                padded.data()+(size_t(c)<<bitsR));
                });
                table->swap(padded);
            }
        }
    }

    wEvalAtROut = pTable[0];
    qEvalAtROut = qCur[0];
    K0_36 lEnd = libra.eval_at_point(rChalOut);
    require(pTable[0] * qCur[0] + lEnd == runningClaim, "prove_k0_slot_sumcheck endpoint");

    auto eqR = buildEqK0_36(std::span<const K0_36>(rChalOut.data() + 3, bitsR));
    zEvalPolysOut.assign(size_t(mCols) * 64, 0ULL);
    par(std::min(12, mCols), [&](int tid) {
        int nt = std::min(12, mCols);
        int c0 = (mCols * tid) / nt, c1 = (mCols * (tid + 1)) / nt;
        for (int col = c0; col < c1; col++) {
            array<K0_36, 8> acc{};
            for (int r = 0; r < rCol; r++) {
                const K0_36 &er = eqR[r];
                // Recompute only live rings instead of retaining a padded copy.
                const size_t base = (size_t(col) * rCol + r) * 64;
                u64 poly[64];
                bool any = false;
                for (int j = 0; j < 64; ++j) {
                    i64 v = base + j < wLen ? wDigits[base + j] : 0;
                    any |= v != 0;
                    poly[j] = q36_from_i64(v);
                }
                if (!any) continue;
                auto slots = ring.poly_to_slots_k0(poly);
                for (int s = 0; s < 8; s++)
                    acc[s] = acc[s] + er * slots[s];
            }
            u64 *dst = zEvalPolysOut.data() + size_t(col) * 64;
            for (int s = 0; s < 8; s++)
                std::copy_n(acc[s].c.data(), 8, dst + s * 8);
        }
    });
}

inline bool replay_k0_slot_sumcheck(K0_36 maskedClaim, const vector<RoundK0_36> &rounds,
                                    Hash &tr, vector<K0_36> &rOut, K0_36 &finalClaimOut) {
    if (!maskedClaim.valid())
        return false;
    tr.put(maskedClaim);
    K0_36 claim = maskedClaim;
    rOut.resize(rounds.size());
    for (size_t i = 0; i < rounds.size(); i++) {
        RoundK0_36 q = rounds[i];
        q.at1 = claim - q.at0;
        if (!q.valid())
            return false;
        tr.put(int(i));
        tr.put(q.at0);
        tr.put(q.leading);
        rOut[i] = sample_k0_36(tr, "sc_r", u64(i));
        claim = q.eval(rOut[i]);
    }
    finalClaimOut = claim;
    return true;
}

struct StepTieChallenges {
    vector<array<K0_36, 8>> alpha_pre0_root;
    vector<array<K0_36, 8>> alpha_u_root;
    vector<array<K0_36, 8>> alpha_ulibra;
    vector<array<K0_36, 8>> alpha_uquo;
    vector<array<K0_36, 8>> alpha_hom;
    array<K0_36, 8> alpha_zev_tie{};
    K0_36 rho_sc_bridge{};

    static StepTieChallenges sample(const Hash &tr, int kbPrev, bool hasPre0) {
        StepTieChallenges ch;
        if (hasPre0) {
            ch.alpha_pre0_root.resize(6);
            for (int k = 0; k < 6; k++)
                for (int s = 0; s < 8; s++)
                    ch.alpha_pre0_root[k][s] = sample_k0_36(tr, "apre0", u64(k * 8 + s));
        }
        ch.alpha_u_root.resize(6);
        for (int k = 0; k < 6; k++)
            for (int s = 0; s < 8; s++)
                ch.alpha_u_root[k][s] = sample_k0_36(tr, "au", u64(k * 8 + s));
        ch.alpha_ulibra.resize(8);
        for (int k = 0; k < 8; k++)
            for (int s = 0; s < 8; s++)
                ch.alpha_ulibra[k][s] = sample_k0_36(tr, "aul", u64(k * 8 + s));
        ch.alpha_uquo.resize(6);
        for (int k = 0; k < 6; k++)
            for (int s = 0; s < 8; s++)
                ch.alpha_uquo[k][s] = sample_k0_36(tr, "auq", u64(k * 8 + s));
        ch.alpha_hom.resize(kbPrev);
        for (int k = 0; k < kbPrev; k++)
            for (int s = 0; s < 8; s++)
                ch.alpha_hom[k][s] = sample_k0_36(tr, "ah", u64(k * 8 + s));
        for (int s = 0; s < 8; s++)
            ch.alpha_zev_tie[s] = sample_k0_36(tr, "azev", u64(s));
        ch.rho_sc_bridge = sample_k0_36(tr, "rsc", 0);
        return ch;
    }
};

// Check the mask contribution to the scalar bridge at the first
// recursive tie, while its entire committed bank is still available.
struct MaskTie {
    vector<array<K0_36,8>> weights;
    K0_36 target{};

    void init(const Hash &tr, const array<vector<u64>,5> &masks,
              const array<K0_36,5> &lift, const ScalarBridge5Challenges &sb) {
        using L = PlanarOsakaLibraLayout;
        weights.resize(L::U_LIBRA_RINGS);
        for (int rep = 0; rep < 5; ++rep) {
            auto mix = sample_k0_36(tr,"mask_tie",rep);
            target = target+mix*lift[rep];
            for (int r = 0; r < L::OFF_K0; ++r) {
                auto dual = vec64ToK0Dual36(ring36(),masks[rep].data()+r*64);
                for (int s = 0; s < 8; ++s) weights[r][s] = weights[r][s]+mix*dual[s];
            }
            weights[L::U_LIBRA_RINGS-2][rep] = mix;
            K0_36 otp{};
            otp.c[1] = sb.otpQuoW[rep];
            weights.back()[rep] = mix*otp;
        }
    }
};

inline void build_step_equations(
    int prevStepIdx, int mPrev, int rPrev, int kbPrev, int dzPrev,
    int mCur, int rCur, int dataPerColCur,
    const StreamKey36 &keyPrev, const StreamKey36 &rootPrev,
    const StreamKey36 &rootPre0, const array<u64, 6 * 64> &uPre0, int earlyCols,
    const StreamKey36 &rootUlibra, const StreamKey36 &rootUquo,
    const array<u64, 8 * 64> &uLibra, const array<u64, 6 * 64> &uQuo,
    const array<u64, 6 * 64> &uPrev, const vector<array<i8, 64>> &cPrev,
    const vector<K0_36> &rScPrev, K0_36 prevFinalClaim, K0_36 qPrevAtR,
    const StepTieChallenges &ch, const MaskTie &tie,
    vector<K0_36> *proverQOut, const vector<K0_36> *verRCur, K0_36 *verQEvalOut,
    K0_36 &targetOut) {

    const auto &ring = ring36();
    const bool hasPre0 = (prevStepIdx == 0);
    PlanarStepInputLayout lay(mPrev, rPrev, kbPrev, dzPrev, hasPre0);
    int offLibraBank = lay.total_active_rings;
    const bool early = prevStepIdx < PlanarOsakaLibraLayout::EARLY;
    const int bankSize = PlanarOsakaLibraLayout::bankSize(prevStepIdx);
    const auto &bankKey = early ? rootUlibra : rootUquo;
    const auto &bankMix = early ? ch.alpha_ulibra : ch.alpha_uquo;

    int bitsRCur = int(std::bit_width(unsigned(std::max(1, rCur - 1))));
    int bitsCCur = int(std::bit_width(unsigned(std::max(1, mCur - 1))));
    int nVarsCur = 3 + bitsRCur + bitsCCur;

    vector<array<K0_36, 8>> cSlots(mPrev);
    for (int col = 0; col < mPrev; col++) {
        u64 p64[64];
        for (int j = 0; j < 64; j++)
            p64[j] = q36_from_i64(cPrev[col][j]);
        cSlots[col] = ring.poly_to_slots_k0(p64);
    }

    u64 p85[7] = {1ULL};
    for (int l = 1; l <= 6; l++)
        p85[l] = q36_mul(p85[l - 1], 85ULL);
    const K0_36 halfK0 = K0_36::from_i64(i64((Q36 + 1ULL) >> 1));

    K0_36 rhs = K0_36::zero();
    if (hasPre0) {
        for (int k = 0; k < 6; k++)
            for (int s = 0; s < 8; s++) {
                K0_36 up0Ks;
                std::copy_n(&uPre0[(k * 8 + s) * 8], 8, up0Ks.c.data());
                rhs = rhs + ch.alpha_pre0_root[k][s] * up0Ks;
            }
    }
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            K0_36 uKs, uqKs;
            std::copy_n(&uPrev[(k * 8 + s) * 8], 8, uKs.c.data());
            std::copy_n(&uQuo[(k * 8 + s) * 8], 8, uqKs.c.data());
            rhs = rhs + ch.alpha_u_root[k][s]*uKs;
            if (!early) rhs = rhs+ch.alpha_uquo[k][s]*uqKs;
        }
    for (int k = 0; k < 8; k++)
        for (int s = 0; s < 8; s++) {
            K0_36 ulKs;
            std::copy_n(&uLibra[(k * 8 + s) * 8], 8, ulKs.c.data());
            if (early) rhs = rhs + ch.alpha_ulibra[k][s] * ulKs;
        }
    if (hasPre0) rhs = rhs+tie.target;
    rhs = rhs + ch.rho_sc_bridge * prevFinalClaim;
    targetOut = rhs;

    int bitsRPrev = int(std::bit_width(unsigned(std::max(1, rPrev - 1))));
    int bitsCPrev = int(std::bit_width(unsigned(std::max(1, mPrev - 1))));
    int nVarsPrev = 3 + bitsRPrev + bitsCPrev;
    require(int(rScPrev.size()) == nVarsPrev && nVarsPrev <= PlanarOsakaLibraLayout::MAX_K0_VARS,
            "build_step_equations prev vars");
    auto eqSlotPrev = buildEqK0_36(std::span<const K0_36>(rScPrev.data(), 3));
    auto eqRPrev = buildEqK0_36(std::span<const K0_36>(rScPrev.data() + 3, bitsRPrev));
    auto eqCPrev = buildEqK0_36(std::span<const K0_36>(rScPrev.data() + 3 + bitsRPrev, bitsCPrev));

    int libPrevRing0 = offLibraBank+PlanarOsakaLibraLayout::maskStart(prevStepIdx);

    if (proverQOut) {
        proverQOut->assign(1ULL << nVarsCur, K0_36::zero());
        auto addRingSlot = [&](int flatRing, int s, const K0_36 &wt) {
            int col = flatRing / dataPerColCur, rIn = flatRing % dataPerColCur;
            require(col < mCur && rIn < dataPerColCur, "build_step_equations ring overflow");
            size_t idx = (((size_t(col) << bitsRCur) + size_t(rIn)) << 3) | size_t(s);
            (*proverQOut)[idx] = (*proverQOut)[idx] + wt;
        };

        if (hasPre0) {
            vector<K0_36> qP0(size_t(lay.pre0_root_rings) * 8, K0_36::zero());
            rootPre0.build_slot_functional(lay.pre0_root_rings, 6, ch.alpha_pre0_root, qP0.data());
            for (int r = 0; r < lay.pre0_root_rings; ++r) {
                if (r >= earlyCols*kbPrev*6 && r < lay.r_t_prev) continue;
                for (int s = 0; s < 8; ++s)
                    addRingSlot(lay.off_t_prev + r, s, qP0[size_t(r)*8+s]);
            }
        }

        vector<K0_36> qU(size_t(lay.u_root_rings) * 8, K0_36::zero());
        rootPrev.build_slot_functional(lay.u_root_rings, 6, ch.alpha_u_root, qU.data());
        for (int r = 0; r < lay.u_root_rings; r++)
            for (int s = 0; s < 8; s++)
                addRingSlot(lay.off_t_prev + r, s, qU[size_t(r) * 8 + s]);

        vector<K0_36> bank(size_t(bankSize)*8);
        bankKey.build_slot_functional(bankSize,int(bankMix.size()),bankMix,bank.data());
        for (int r = 0; r < bankSize; ++r)
            for (int s = 0; s < 8; ++s) {
                auto x = bank[r*8+s];
                if (hasPre0) x = x+tie.weights[r][s];
                addRingSlot(offLibraBank+r,s,x);
            }

        vector<K0_36> qA(size_t(rPrev) * 8, K0_36::zero());
        keyPrev.build_slot_functional(rPrev, kbPrev, ch.alpha_hom, qA.data());
        for (int r = 0; r < rPrev; r++)
            for (int l = 0; l < dzPrev; l++)
                for (int s = 0; s < 8; s++)
                    addRingSlot(r * dzPrev + l, s, qA[size_t(r) * 8 + s].scale(p85[l]));

        for (int col = 0; col < mPrev; col++)
            for (int k = 0; k < kbPrev; k++) {
                int ring0 = lay.off_t_prev + (col * kbPrev + k) * 6;
                for (int s = 0; s < 8; s++) {
                    K0_36 negWt = K0_36::zero() - (ch.alpha_hom[k][s] * cSlots[col][s]);
                    for (int l = 0; l < 6; l++)
                        addRingSlot(ring0 + l, s, negWt.scale(p85[l]));
                }
            }

        for (int r = 0; r < rPrev; r++)
            for (int s = 0; s < 8; s++) {
                K0_36 wt = ch.alpha_zev_tie[s] * eqRPrev[r];
                for (int l = 0; l < dzPrev; l++)
                    addRingSlot(r * dzPrev + l, s, wt.scale(p85[l]));
            }
        for (int col = 0; col < mPrev; col++) {
            int ring0 = lay.off_zev_prev + col * 6;
            for (int s = 0; s < 8; s++) {
                K0_36 negWt = K0_36::zero() - (ch.alpha_zev_tie[s] * cSlots[col][s]);
                for (int l = 0; l < 6; l++)
                    addRingSlot(ring0 + l, s, negWt.scale(p85[l]));
            }
        }

        for (int col = 0; col < mPrev; col++) {
            int ring0 = lay.off_zev_prev + col * 6;
            K0_36 cw = ch.rho_sc_bridge * eqCPrev[col] * qPrevAtR;
            for (int s = 0; s < 8; s++) {
                K0_36 wt = cw * eqSlotPrev[s];
                for (int l = 0; l < 6; l++)
                    addRingSlot(ring0 + l, s, wt.scale(p85[l]));
            }
        }
        for (int v = 0; v < nVarsPrev; v++) {
            const K0_36 &rv = rScPrev[v];
            K0_36 w1 = ch.rho_sc_bridge * (rv - halfK0);
            K0_36 w2 = ch.rho_sc_bridge * (rv * rv - halfK0);
            int idx1 = 2 * v, idx2 = 2 * v + 1;
            int r1 = libPrevRing0 + (idx1 / 8) * 6, s1 = idx1 % 8;
            int r2 = libPrevRing0 + (idx2 / 8) * 6, s2 = idx2 % 8;
            for (int l = 0; l < 6; l++) {
                addRingSlot(r1 + l, s1, w1.scale(p85[l]));
                addRingSlot(r2 + l, s2, w2.scale(p85[l]));
            }
        }
    } else {
        require(verRCur && verQEvalOut && int(verRCur->size()) == nVarsCur,
                "build_step_equations verifier args");
        auto eqSlot = buildEqK0_36(std::span<const K0_36>(verRCur->data(), 3));
        auto eqR = buildEqK0_36(std::span<const K0_36>(verRCur->data() + 3, bitsRCur));
        auto eqC = buildEqK0_36(std::span<const K0_36>(verRCur->data() + 3 + bitsRCur, bitsCCur));

        auto ringWt = [&](int flatRing) -> K0_36 {
            int col = flatRing / dataPerColCur, rIn = flatRing % dataPerColCur;
            return eqC[col] * eqR[rIn];
        };

        K0_36 qEv = K0_36::zero();

        if (hasPre0) {
            vector<K0_36> eqP0Rings(lay.pre0_root_rings);
            for (int r = 0; r < lay.pre0_root_rings; r++)
                if (r < earlyCols*kbPrev*6 || r >= lay.r_t_prev)
                    eqP0Rings[r] = ringWt(lay.off_t_prev + r);
            qEv = qEv + rootPre0.contract_verifier_fast_slots(lay.pre0_root_rings, 6, eqP0Rings.data(),
                                                              eqSlot.data(), ch.alpha_pre0_root);
        }

        vector<K0_36> eqURings(lay.u_root_rings);
        for (int r = 0; r < lay.u_root_rings; r++)
            eqURings[r] = ringWt(lay.off_t_prev + r);
        qEv = qEv + rootPrev.contract_verifier_fast_slots(lay.u_root_rings, 6, eqURings.data(),
                                                          eqSlot.data(), ch.alpha_u_root);

        vector<K0_36> eqBank(bankSize);
        for (int r = 0; r < bankSize; ++r) {
            eqBank[r] = ringWt(offLibraBank+r);
            if (hasPre0)
                for (int s = 0; s < 8; ++s)
                    qEv = qEv+eqBank[r]*eqSlot[s]*tie.weights[r][s];
        }
        qEv = qEv+bankKey.contract_verifier_fast_slots(bankSize,int(bankMix.size()),
                                                       eqBank.data(),eqSlot.data(),bankMix);

        vector<K0_36> eqZRings(rPrev);
        for (int r = 0; r < rPrev; r++) {
            K0_36 acc = K0_36::zero();
            for (int l = 0; l < dzPrev; l++)
                acc = acc + ringWt(r * dzPrev + l).scale(p85[l]);
            eqZRings[r] = acc;
        }
        qEv = qEv + keyPrev.contract_verifier_fast_slots(rPrev, kbPrev, eqZRings.data(),
                                                         eqSlot.data(), ch.alpha_hom);

        for (int col = 0; col < mPrev; col++)
            for (int k = 0; k < kbPrev; k++) {
                int ring0 = lay.off_t_prev + (col * kbPrev + k) * 6;
                K0_36 rG = K0_36::zero();
                for (int l = 0; l < 6; l++)
                    rG = rG + ringWt(ring0 + l).scale(p85[l]);
                K0_36 sSum = K0_36::zero();
                for (int s = 0; s < 8; s++)
                    sSum = sSum + eqSlot[s] * ch.alpha_hom[k][s] * cSlots[col][s];
                qEv = qEv - rG * sSum;
            }

        K0_36 zevSSum = K0_36::zero();
        for (int s = 0; s < 8; s++)
            zevSSum = zevSSum + eqSlot[s] * ch.alpha_zev_tie[s];
        for (int r = 0; r < rPrev; r++)
            qEv = qEv + eqZRings[r] * eqRPrev[r] * zevSSum;
        for (int col = 0; col < mPrev; col++) {
            int ring0 = lay.off_zev_prev + col * 6;
            K0_36 rG = K0_36::zero();
            for (int l = 0; l < 6; l++)
                rG = rG + ringWt(ring0 + l).scale(p85[l]);
            K0_36 sSum = K0_36::zero();
            for (int s = 0; s < 8; s++)
                sSum = sSum + eqSlot[s] * ch.alpha_zev_tie[s] * cSlots[col][s];
            qEv = qEv - rG * sSum;
        }

        K0_36 sBridgeSlot = K0_36::zero();
        for (int s = 0; s < 8; s++)
            sBridgeSlot = sBridgeSlot + eqSlot[s] * eqSlotPrev[s];
        for (int col = 0; col < mPrev; col++) {
            int ring0 = lay.off_zev_prev + col * 6;
            K0_36 rG = K0_36::zero();
            for (int l = 0; l < 6; l++)
                rG = rG + ringWt(ring0 + l).scale(p85[l]);
            qEv = qEv + rG * (ch.rho_sc_bridge * eqCPrev[col] * qPrevAtR * sBridgeSlot);
        }
        for (int v = 0; v < nVarsPrev; v++) {
            const K0_36 &rv = rScPrev[v];
            K0_36 w1 = ch.rho_sc_bridge * (rv - halfK0);
            K0_36 w2 = ch.rho_sc_bridge * (rv * rv - halfK0);
            int idx1 = 2 * v, idx2 = 2 * v + 1;
            int r1 = libPrevRing0 + (idx1 / 8) * 6, s1 = idx1 % 8;
            int r2 = libPrevRing0 + (idx2 / 8) * 6, s2 = idx2 % 8;
            K0_36 rg1 = K0_36::zero(), rg2 = K0_36::zero();
            for (int l = 0; l < 6; l++) {
                rg1 = rg1 + ringWt(r1 + l).scale(p85[l]);
                rg2 = rg2 + ringWt(r2 + l).scale(p85[l]);
            }
            qEv = qEv + rg1 * w1 * eqSlot[s1] + rg2 * w2 * eqSlot[s2];
        }

        *verQEvalOut = qEv;
    }
}

// ============================================================================
// Structured Hop-0 + Terminal-Leaf Scalar Bridge Builder (Shared by Prover & Verifier!)
// ============================================================================
struct Hop0StructuredBridge {
    vector<BlockOpening::Weights> beta;
    array<vector<u64>,5> libraWeights;
    Radix64::Weights rhsScalars{};
    std::function<void(const RadixAccumulator::Sink &)> visit;
};

// Equations 0..7 open the B4 coordinates. The field equations bind
// the two cubic masks (8..19), Y_E (20..22), the masked block sum
// (23..25), and its endpoint batched with the short projections (26..28).
inline void build_osaka_structured_bridge(
    const PlanarOsakaHop0Layout &h0, const spliff::SharedBlockB4Key &b4Key,
    const BlockTranspose &transpose, const BlockOpening &opening,
    int bpDepth, int leafDepth, Fp3 lambdaBp, const vector<Fp3> &rBp,
    const TableArray<vector<Fp3>> &eqColBp, const TableArray<Fp3> &targetWitnessBp,
    const TableArray<FoldMatrix> &alphaFold, const TableArray<FoldPoint> &aLeaf,
    const TableArray<FoldPoint> &dLeaf, const TableArray<Fp3> &gammaLin,
    const GramSelectors &rhoTable, Fp3 lambdaLeaf, const vector<Fp3> &rLeaf,
    const TableArray<Fp3> &pubOffA, const TableArray<Fp3> &pubOffD,
    const OsakaZkProof &proof, const PostHop0BridgeChallenges &postCh, RadixAccumulator &lift) {

    auto dataRing = [&](int col, int r) -> size_t {
        return size_t(col + r/h0.H0_DPC)*h0.H0_R_COL + r%h0.H0_DPC;
    };
    auto addFp3Limbs6 = [&](int start, int limbOff, Fp3 coeff, int q, int section = -1) {
        // Multiplication by 1, u, u² with u³ = 5, then by each limb place.
        Fp3 basis[] = {coeff, {mulFp(5,coeff.c),coeff.a,coeff.b},
                      {mulFp(5,coeff.b),mulFp(5,coeff.c),coeff.a}};
        for (int i = 0; i < 6; ++i) {
            Fp3 w = basis[i/2] * Fp3::fromU64(i%2 ? 1ULL<<31 : 1);
            int x = limbOff+i;
            for (int l = 0; l < 5; ++l) {
                int r = start + (x/64)*5+l;
                size_t ring = section < 0 ? RadixAccumulator::MASK+r : dataRing(section,r);
                lift.term3(q,ring,x%64,w);
                w = w.scaleInt(85);
            }
        }
    };

    // Commitment coordinates are linear in the actual stored digits.
    // Reduce each coefficient in its source field before taking limbs.
    constexpr int samples = PlanarQuoBankLayout::NUM_V4_SAMPLES;
    constexpr int rowElems = B4_RANK*256;
    array<vector<u32>,samples> aAdj;
    array<array<u32,256>,samples> rows;
    array<int,samples> coord;
    par(samples,[&](int q) {
        int pi = postCh.v4Prime[q], k = postCh.v4RowH[q], f = postCh.v4FreqF[q];
        u32 p = spliff::P_B4[pi];
        ntt256_unit_row_transpose(b4Key.ntt[pi],f,rows[q].data());
        coord[q] = pi*rowElems+k*256+f;
        aAdj[q].resize(H_BLK);
        for (int i = 0; i < H_BLK; ++i) {
            u64 a = b4Key.freq[(pi*256+i/256)*rowElems+k*256+f];
            aAdj[q][i] = u32(a*rows[q][i%256]%p);
        }
    });
    // Keep each chain in (projection, column, plane) order. Interleave
    // the eight samples so the blind digits need just one contraction.
    static_assert(samples==8);
    const auto ids = {0,1,2,3,4,5,6,7};
    for (int j = 0; j < T_FOLD; ++j) {
        lift.batch(K_COLS,5*h0.u1Planes,ids,[&](RadixAccumulator &part,int c) {
            for (int q = 0; q < samples; ++q) {
                u32 p = spliff::P_B4[postCh.v4Prime[q]];
                i64 u = postCh.v4TjW[q][j];
                u64 scale = (i64(p)-u*opening.columns[c*T_FOLD+j])%p;
                int base = ((c*B4_CW + coord[q])/64)*5;
                for (int i = 0; i < 5; ++i) {
                    u64 w = scale;
                    for (int l = 0; l < h0.u1Planes; ++l) {
                        part.term(q,dataRing(0,h0.u1Ring(j,base+i,l)),coord[q]%64,w);
                        w = w*85%p;
                    }
                    scale = scale*85%p;
                }
            }
        });
        lift.batch(B4_BLIND_RINGS*4,h0.RF_PLANES*64,ids,[&](RadixAccumulator &part,int r) {
            array<u64,samples> w;
            for (int q = 0; q < samples; ++q) {
                int pi = postCh.v4Prime[q];
                u32 p = spliff::P_B4[pi];
                int offset = (pi*B4_BLIND_RINGS+r/4)*rowElems+coord[q]%rowElems;
                u64 a = b4Key.blind_freq[offset];
                w[q] = a*(i64(p)+postCh.v4TjW[q][j])%p;
            }
            for (int l = 0; l < h0.RF_PLANES; ++l) {
                int idx = (j*B4_BLIND_RINGS*4+r)*h0.RF_PLANES+l;
                part.dense(0,dataRing(h0.aux_col_begin,idx),nullptr,[&](int q,int e) {
                    return w[q]*rows[q][(r%4)*64+e]%part.modulus(q);
                });
                for (int q = 0; q < samples; ++q) w[q] = w[q]*85%part.modulus(q);
            }
        });
    }

    auto mask = [&](int depth, const vector<Fp3> &point, Fp3 lambda,
                    int start, int q, Fp3 claim, Fp3 end, int count = 4) {
        lift.target3(q,claim);
        lift.target3(q+3,end);
        Fp3 factor = lambda * LibraMaskFp3::pow2Fp3(depth-1);
        for (int k = 0; k < depth; ++k) {
            Fp3 power = Fp3::one();
            for (int d = 0; d < count; ++d) {
                int off = (count*k+d)*6;
                addFp3Limbs6(start,off,d ? factor : factor+factor,q);
                addFp3Limbs6(start,off,count == 3 ? power*lambda : power,q+3);
                power = power*point[k];
            }
        }
    };
    mask(bpDepth,rBp,lambdaBp,0,8,proof.bpMaskedClaim,proof.bpPortEvals.back());
    mask(leafDepth,rLeaf,lambdaLeaf,PlanarOsakaLibraLayout::OFF_LIBRA2,14,
         proof.leafMaskedClaim,proof.leafEndValues.back());

    Fp3 ye{}, publicLeaf{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        // All epochs use the same triangle. Introduce the selector
        // only inside the worker handling that group of 64 entries.
        vector<Fp3> gram(GramEpoch::UPPER);
        GramSelector unit{{Fp3::one()}};
        visitGramWeights(alphaFold[t],aLeaf[t],dLeaf[t],gammaLin[t],unit,1,
                         [&](int,int idx,Fp3 w) { gram[idx] = w; });
        constexpr int groups = GramEpoch::UPPER/64;
        static_assert(GramEpoch::UPPER%64==0);
        lift.batch(h0.nEpochs[t]*groups,64*GramEpoch::PLANES,{14,15,16},
                   [&](RadixAccumulator &part,int group) {
            int epoch = group/groups, idx = group%groups;
            int start = h0.gramRing(t,epoch)+idx*GramEpoch::PLANES;
            Fp3 power = rhoTable[t].weights[epoch];
            for (int l = 0; l < GramEpoch::PLANES; ++l) {
                size_t r = dataRing(h0.u2_col_begin,start+l);
                part.dense(14,r,[&](int e) { return power*gram[idx*64+e]; });
                power = power.scaleInt(85);
            }
        });

        ye = ye + postCh.mixYeClaim[t]*targetWitnessBp[t];
        const auto &v = transpose.tables[t];
        publicLeaf = publicLeaf + v.mixA*(proof.leafEndValues[2*t]-pubOffA[t])
                                + v.mixD*(proof.leafEndValues[2*t+1]-pubOffD[t]);
        array<Fp3,K_COLS> yMix{};
        for (int c = 0; c < K_COLS; ++c) {
            int off = (t*K_COLS+c)*6;
            addFp3Limbs6(h0.off_ye_ring,off,postCh.mixYeClaim[t]*eqColBp[t][c],20,h0.u2_col_begin);
            DotFp3 bus,bin;
            for (int j = 0; j < T_FOLD; ++j) {
                bus.add(v.busMix[j],alphaFold[t][c*T_FOLD+j]);
                bin.add(v.bin[j],alphaFold[t][c*T_FOLD+j]);
            }
            // Y_E already includes the bus top mask. The original
            // unscaled mixer is stored separately for this linear form.
            addFp3Limbs6(h0.off_ye_ring,off,bus.finish(),23,h0.u2_col_begin);
            yMix[c] = bin.finish();
        }
        lift.batch(K_COLS,5*BIN1_ROWS,{23,24,25},[&](RadixAccumulator &part,int c) {
            Fp3 y = yMix[c];
            for (int l = 0; l < 5; ++l) {
                for (int i = 0; i < BIN1_ROWS; i += 64) {
                    int r = h0.off_y_ring + ((t*K_COLS+c)*4+i/64)*5+l;
                    part.dense(23,dataRing(h0.u2_col_begin,r),
                               [&](int e) { return y*transpose.binRow[i+e]; });
                }
                y = y.scaleInt(85);
            }
        });
    }
    lift.target3(20,ye);
    mask(h0.blockDepth(),opening.point,transpose.lambda,PlanarOsakaLibraLayout::OFF_BLOCK,
         23,proof.blockMaskedClaim-publicLeaf,opening.end,3);

    // E is bound twice, at the sumcheck endpoint and in an independent
    // test of its inner products against the short integer block fold.
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        array<Fp3,K_COLS> vCol{};
        for (int c = 0; c < K_COLS; ++c) {
            DotFp3 d;
            for (int j = 0; j < T_FOLD; ++j)
                d.add(opening.vEnd[j],alphaFold[t][c*T_FOLD+j]);
            vCol[c] = d.finish();
        }
        lift.batch(h0.nBlks[t],K_COLS*6*5,{26,27,28},[&](RadixAccumulator &part,int idx) {
            int b = h0.blkOff[t]+idx;
            // Complete each ring before sending it to the slot transform.
            // The projection challenges follow all of E, Z and the
            // sumcheck messages, so both identities can share a target.
            array<Fp3,K_COLS*6> limbs;
            for (int c = 0; c < K_COLS; ++c) {
                DotFp3 shortMix;
                for (int j = 0; j < T_FOLD; ++j)
                    shortMix.add(postCh.mixOpening[j],opening.beta[b][j]*opening.columns[c*T_FOLD+j]);
                Fp3 x = opening.eqBlock[b]*vCol[c]+shortMix.finish();
                limbs[6*c] = x;
                limbs[6*c+2] = {mulFp(5,x.c),x.a,x.b};
                limbs[6*c+4] = {mulFp(5,x.b),mulFp(5,x.c),x.a};
                for (int k = 0; k < 6; k += 2)
                    limbs[6*c+k+1] = limbs[6*c+k]*Fp3::fromU64(1ULL<<31);
            }
            for (int i = 0; i < K_COLS*6; i += 64) {
                int start = ((b*K_COLS*6+i)/64)*5;
                for (int l = 0; l < 5; ++l) {
                    size_t r = dataRing(h0.evalBegin,start+l);
                    part.dense(26,r,[&](int e) {
                        auto x = limbs[i+e];
                        if (l < 4) limbs[i+e] = x.scaleInt(85);
                        return x;
                    });
                }
            }
        });
    }
    for (int j = 0; j < T_FOLD; ++j) {
        array<u64,samples> a{};
        for (int q = 0; q < samples; ++q)
            a[q] = (i64(lift.modulus(q))+postCh.v4TjW[q][j])%lift.modulus(q);
        Fp3 m = -postCh.mixOpening[j];
        for (int l = 0; l < h0.zPlanes; ++l) {
            lift.batch(H_BLK/64,64,{0,1,2,3,4,5,6,7,26,27,28},[&](RadixAccumulator &part,int g) {
                int idx = (j*(H_BLK/64)+g)*h0.zPlanes+l;
                size_t r = dataRing(h0.z_col_begin,idx);
                part.dense(26,r,[&](int e) { return m*opening.eqIn[64*g+e]; },
                           [&](int q,int e) { return a[q]*aAdj[q][64*g+e]%lift.modulus(q); });
            });
            for (int q = 0; q < samples; ++q) a[q] = a[q]*85%lift.modulus(q);
            m = m.scaleInt(85);
        }
    }
    lift.finish();
}

inline void build_osaka_hop0_equations(
    const PlanarOsakaHop0Layout &h0, const OuterStepSpec &s0, const OuterPublicKeys &pk,
    const Hop0StructuredBridge &br,
    const vector<array<K0_36, 8>> &alphaColU1 /* [8][8] */,
    const vector<array<K0_36, 8>> &alphaRootU1 /* [6][8] */,
    const vector<array<K0_36, 8>> &alphaColU2 /* [8][8] */,
    const vector<array<K0_36, 8>> &alphaRootU2 /* [6][8] */,
    const vector<array<K0_36, 8>> &alphaCarry, const vector<array<K0_36,8>> &alphaEval,
    const array<K0_36, 5> &muRep,
    const array<u64, 6 * 64> &u1PreJ,
    const array<u64, 6 * 64> &u2PostJ,
    const array<u64, 6 * 64> &uCarry, const array<u64,6*64> &uEval,
    const array<K0_36, 5> &hop0BridgeFull,
    Hop0Slots *proverQOut,
    const vector<K0_36> *verR0,
    K0_36 *verQEvalOut,
    K0_36 &targetOut) {

    const auto &ring = ring36();
    const int dpc = PlanarOsakaHop0Layout::H0_DPC;
    const int bitsR0 = int(std::bit_width(unsigned(std::max(1, s0.r_col - 1))));
    const int bitsC0 = int(std::bit_width(unsigned(std::max(1, s0.m_cols - 1))));
    const int nVars0 = 3 + bitsR0 + bitsC0;

    u64 p85[7] = {1ULL};
    for (int l = 1; l <= 6; l++)
        p85[l] = q36_mul(p85[l - 1], 85ULL);

    // The pre-root covers all original tags. Auxiliary columns are
    // committed separately after the source-field coefficients are known.
    K0_36 rhs = K0_36::zero();
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            K0_36 u1Ks, u2Ks;
            std::copy_n(&u1PreJ[(k * 8 + s) * 8], 8, u1Ks.c.data());
            std::copy_n(&u2PostJ[(k * 8 + s) * 8], 8, u2Ks.c.data());
            K0_36 carry;
            std::copy_n(&uCarry[(k*8+s)*8],8,carry.c.data());
            K0_36 eval;
            std::copy_n(&uEval[(k*8+s)*8],8,eval.c.data());
            rhs = rhs + alphaEval[k][s]*eval + alphaRootU1[k][s] * u1Ks + alphaRootU2[k][s] * u2Ks + alphaCarry[k][s]*carry;
        }
    for (int rep = 0; rep < 5; rep++)
        rhs = rhs + muRep[rep] * hop0BridgeFull[rep];
    targetOut = rhs;

    // One power sequence batches all columns under the metadata key.
    vector<K0_36> colW1(T_FOLD), colW2(h0.metadataCols());
    {
        K0_36 g1 = alphaColU1[0][1] + K0_36::one(), cur1 = K0_36::one();
        for (int c = 0; c < T_FOLD; c++) {
            colW1[c] = cur1;
            cur1 = cur1 * g1;
        }
        K0_36 g2 = alphaColU2[0][1] + K0_36::one(), cur2 = K0_36::one();
        for (int c = 0; c < h0.metadataCols(); c++) {
            colW2[c] = cur2;
            cur2 = cur2 * g2;
        }
    }

    vector<K0_36> tagWeights(h0.totalBlocks);
    for (int b = 0; b < h0.totalBlocks; ++b)
        for (int j = 0; j < T_FOLD; ++j)
            tagWeights[b] = tagWeights[b] - colW1[j].scale(q36_from_i64(br.beta[b][j]));
    int otpU2Ring = h0.off_otp_ring + h0.r_u2_otp - 1;

    if (proverQOut) {
        proverQOut->init(h0,colW1);
        auto addSlot = [&](int col, int rIn, int s, const K0_36 &wt) {
            size_t idx = (size_t(col)*s0.r_col+rIn-proverQOut->first)*8+s;
            auto &x = proverQOut->tail[idx];
            x = x+wt;
        };
        auto addAuxRingSlot = [&](int auxRing, int s, const K0_36 &wt) {
            int col = h0.aux_col_begin + (auxRing / dpc);
            int rIn = auxRing % dpc;
            addSlot(col, rIn, s, wt);
        };

        auto addRoot = [&](const StreamKey36 &key, int offset, int count, const auto &alpha) {
            vector<K0_36> weights(size_t(count)*8);
            key.build_slot_functional(count,6,alpha,weights.data());
            for (int r = 0; r < count; ++r)
                for (int s = 0; s < 8; ++s)
                    addAuxRingSlot(offset+r,s,weights[r*8+s]);
        };
        addRoot(pk.root_u1,h0.off_tu1_ring,h0.u1_root_in_rings,alphaRootU1);
        addRoot(pk.root_u2,h0.off_tu2_ring,h0.u2_root_in_rings,alphaRootU2);
        addRoot(pk.root_eval,h0.offEvalRoot,h0.evalRootRings,alphaEval);

        // A * sum_b w_b * digits(C_b) = sum_b w_b * T_b in R36.
        pk.col_u1.build_slot_functional(h0.U1_RINGS,h0.U1_RANK,alphaColU1,proverQOut->key.data());
        par(h0.totalBlocks,[&](int b) {
            for (int k = 0; k < h0.U1_RANK; ++k) {
                int base = h0.u1Tag(b,k);
                for (int s = 0; s < 8; ++s) {
                    K0_36 neg = tagWeights[b]*alphaColU1[k][s];
                    for (int l = 0; l < 6; ++l)
                        addSlot(h0.imgBegin+base/dpc,base%dpc+l,s,neg.scale(p85[l]));
                }
            }
        });

        // Tie each metadata column to its tag in its own ordered root.
        vector<K0_36> qCu2(size_t(s0.r_col) * 8, K0_36::zero());
        pk.col_u2.build_slot_functional(s0.r_col, 8, alphaColU2, qCu2.data());
        for (int c = 0; c < h0.metadataCols(); c++) {
            int col = h0.imgBegin + c;
            for (int r = 0; r < s0.r_col; r++)
                for (int s = 0; s < 8; s++)
                    addSlot(col, r, s, colW2[c] * qCu2[size_t(r) * 8 + s]);
            for (int k = 0; k < 8; k++) {
                int ring0 = h0.metaTag(c,k);
                for (int s = 0; s < 8; s++) {
                    K0_36 negW = K0_36::zero() - (colW2[c] * alphaColU2[k][s]);
                    for (int l = 0; l < 6; l++)
                        addAuxRingSlot(ring0 + l, s, negW.scale(p85[l]));
                }
            }
        }

        auto columnPtr = [&](int col) {
            return proverQOut->tail.data()+(size_t(col)*s0.r_col-proverQOut->first)*8;
        };
        pk.root_carry.build_slot_functional(h0.carryRings(),6,alphaCarry,columnPtr(h0.carryBegin));
        br.visit([&](int worker, size_t r, const RadixAccumulator::Ring &terms) {
            if (terms.single()) {
                K0_36 scale{};
                for (int k = 0; k < 5; ++k) scale = scale+muRep[k].scale(terms[terms.lo][k]);
                if (r < proverQOut->first) {
                    proverQOut->addCorrection(worker,r,terms.lo,scale);
                    return;
                }
                const auto &basis = slotBasis36(ring)[terms.lo];
                for (int s = 0; s < 8; ++s)
                    addSlot(int(r/s0.r_col),int(r%s0.r_col),s,scale*basis[s]);
                return;
            }
            require(r >= proverQOut->first,"unexpected dense B4 correction");
            for (int rep = 0; rep < 5; ++rep) {
                u64 w[64];
                for (int i = 0; i < 64; ++i) w[i] = terms[i][rep];
                auto dual = vec64ToK0Dual36(ring,w);
                for (int s = 0; s < 8; ++s)
                    addSlot(int(r/s0.r_col),int(r%s0.r_col),s,muRep[rep]*dual[s]);
            }
        });
        for (int rep = 0; rep < 5; ++rep)
            addSlot(h0.u2_col_begin+otpU2Ring/dpc,otpU2Ring%dpc,rep,muRep[rep]);
    } else {
        // ====================================================================
        // CPU verifier contraction at `verR0`
        // ====================================================================
        require(verR0 && verQEvalOut && int(verR0->size()) == nVars0, "hop0 verifier args");
        auto eqSlot = buildEqK0_36(std::span<const K0_36>(verR0->data(), 3));
        auto eqR = buildEqK0_36(std::span<const K0_36>(verR0->data() + 3, bitsR0));
        auto eqC = buildEqK0_36(std::span<const K0_36>(verR0->data() + 3 + bitsR0, bitsC0));

        auto auxRingWt = [&](int auxRing) -> K0_36 {
            int col = h0.aux_col_begin + (auxRing / dpc);
            int rIn = auxRing % dpc;
            return eqC[col] * eqR[rIn];
        };

        K0_36 qEv = K0_36::zero();

        auto contractRoot = [&](const StreamKey36 &key, int offset, int count, const auto &alpha) {
            vector<K0_36> weights(count);
            for (int r = 0; r < count; ++r) weights[r] = auxRingWt(offset+r);
            return key.contract_verifier_fast_slots(count,6,weights.data(),eqSlot.data(),alpha);
        };
        qEv = contractRoot(pk.root_u1,h0.off_tu1_ring,h0.u1_root_in_rings,alphaRootU1)
            + contractRoot(pk.root_u2,h0.off_tu2_ring,h0.u2_root_in_rings,alphaRootU2)
            + contractRoot(pk.root_eval,h0.offEvalRoot,h0.evalRootRings,alphaEval);

        // Contract the transpose of the same two maps at the sumcheck point.
        // Digit planes share the same column weight until a column
        // boundary. Reuse the row contraction for all complete groups.
        vector<K0_36> u1Rows(h0.U1_RINGS), planeRows(dpc);
        for (int r = 0; r+h0.u1Planes <= dpc; ++r)
            for (int l = 0; l < h0.u1Planes; ++l)
                planeRows[r] = planeRows[r]+eqR[r+l].scale(p85[l]);
        // Each projection crosses only a few dozen column boundaries.
        // Fold the column factors once per run and contract all 18 rows
        // before reducing. The general case also handles split planes.
        int span = (h0.U1_RINGS*h0.u1Planes+dpc-1)/dpc+1;
        vector<K0_36> factors(T_FOLD*span);
        for (int t = 0; t < T_FOLD; ++t) {
            int first = h0.u1Ring(t,0,0)/dpc;
            int last = (h0.u1Ring(t+1,0,0)-1)/dpc;
            for (int c = first; c <= last; ++c)
                factors[t*span+c-first] = colW1[t]*eqC[c];
        }
        par(16,[&](int task) {
            for (int r = h0.U1_RINGS*task/16; r < h0.U1_RINGS*(task+1)/16; ++r) {
                SlotDot36 dot;
                for (int t = 0; t < T_FOLD; ++t) {
                    int start = h0.u1Ring(t,r,0);
                    int base = t*span-h0.u1Ring(t,0,0)/dpc;
                    if (start%dpc+h0.u1Planes <= dpc)
                        dot.add(factors[base+start/dpc],planeRows[start%dpc].c.data());
                    else
                        for (int l = 0; l < h0.u1Planes; ++l) {
                            int i = start+l;
                            dot.add(factors[base+i/dpc],eqR[i%dpc].scale(p85[l]).c.data());
                        }
                }
                u1Rows[r] = dot.finish();
            }
        });
        qEv = qEv + pk.col_u1.contract_verifier_fast_slots(h0.U1_RINGS, h0.U1_RANK,
                                                           u1Rows.data(), eqSlot.data(), alphaColU1);
        // Six-plane tags never cross a column. All eight tags in
        // a block share that column and reuse the same row offset
        // every dpc/48 blocks.
        constexpr int tagsPerCol = PlanarOsakaHop0Layout::H0_DPC/(6*PlanarOsakaHop0Layout::U1_RANK);
        static_assert(tagsPerCol*6*PlanarOsakaHop0Layout::U1_RANK == PlanarOsakaHop0Layout::H0_DPC);
        array<K0_36,tagsPerCol> tagRows{};
        for (int k = 0; k < h0.U1_RANK; ++k) {
            K0_36 slot{};
            for (int s = 0; s < 8; ++s) slot = slot + eqSlot[s] * alphaColU1[k][s];
            for (int b = 0; b < tagsPerCol; ++b) {
                int base = h0.u1Tag(b,k);
                K0_36 digit{};
                for (int l = 0; l < 6; ++l) digit = digit+eqR[base+l].scale(p85[l]);
                tagRows[b] = tagRows[b]+digit*slot;
            }
        }
        for (int c = 0; c < h0.imgCols; ++c) {
            SlotDot36 dot;
            for (int b = 0; b < tagsPerCol && c*tagsPerCol+b < h0.totalBlocks; ++b)
                dot.add(tagRows[b],tagWeights[c*tagsPerCol+b].c.data());
            qEv = qEv+dot.finish()*eqC[h0.imgBegin+c];
        }

        // Contract the shared column key once across all metadata columns.
        K0_36 sumCol2 = K0_36::zero();
        for (int c = 0; c < h0.metadataCols(); c++)
            sumCol2 = sumCol2 + colW2[c] * eqC[h0.imgBegin + c];
        qEv = qEv + sumCol2 * pk.col_u2.contract_verifier_fast_slots(s0.r_col, 8, eqR.data(),
                                                                     eqSlot.data(), alphaColU2);
        for (int c = 0; c < h0.metadataCols(); c++)
            for (int k = 0; k < 8; k++) {
                int ring0 = h0.metaTag(c,k);
                K0_36 rg = K0_36::zero();
                for (int l = 0; l < 6; l++)
                    rg = rg + auxRingWt(ring0 + l).scale(p85[l]);
                K0_36 ss = K0_36::zero();
                for (int s = 0; s < 8; s++)
                    ss = ss + eqSlot[s] * alphaColU2[k][s];
                qEv = qEv - colW2[c] * rg * ss;
            }

        // 4. Scalar-bridge contraction via `k0SlotWeightsToCoeff64` (`0` NTTs per ring!):
        array<array<K0_36, 64>, 5> eqC64Rep;
        for (int rep = 0; rep < 5; rep++) {
            K0_36 mrSlot[8];
            for (int s = 0; s < 8; s++)
                mrSlot[s] = muRep[rep] * eqSlot[s];
            eqC64Rep[rep] = k0SlotWeightsToCoeff64(ring, mrSlot);
        }

        vector<K0_36> aux(h0.carryRings());
        for (int r = 0; r < h0.carryRings(); ++r)
            aux[r] = eqC[h0.carryBegin+r/s0.r_col]*eqR[r%s0.r_col];
        qEv = qEv + pk.root_carry.contract_verifier_fast_slots(h0.carryRings(),6,aux.data(),
                                                               eqSlot.data(),alphaCarry);
        BridgeBasis basis(eqC64Rep);
        array<K0_36,RadixAccumulator::WORKERS> partial{};
        br.visit([&](int worker, size_t r, const RadixAccumulator::Ring &terms) {
            auto dot = basis.dot(terms);
            partial[worker] = partial[worker] + (eqC[r/s0.r_col]*eqR[r%s0.r_col])*dot;
        });
        for (auto &x : partial) qEv = qEv+x;
        for (int rep = 0; rep < 5; ++rep)
            qEv = qEv + eqC[h0.u2_col_begin+otpU2Ring/dpc]*eqR[otpU2Ring%dpc]*eqSlot[rep]*muRep[rep];
        *verQEvalOut = qEv;
    }
}

// ============================================================================
// Standalone header-only verifier
// ============================================================================
inline bool verifyOsakaProof(const OsakaVk &vk, const PublicStatement96 &pub,
                             const u8 *proofBytes, size_t proofLen, string *errOut = nullptr) {
    auto fail = [&](const char *reason) -> bool {
        if (errOut)
            *errOut = reason;
        return false;
    };

    if (pub.cfgDigest != vk.cfgDigest)
        return fail("cfg_digest mismatch against Lean-emitted verification key");
    bool bhNonZero = false;
    for (u8 b : pub.blockHash)
        bhNonZero |= (b != 0);
    if (!bhNonZero)
        return fail("block_hash cannot be all-zero");

    PlanarOsakaHop0Layout h0;
    OuterCascadeSpec spec;
    OsakaZkProof proof;
    if (!proof.deserialize(vk, proofBytes, proofLen, h0, spec))
        return fail("proof wire deserialization / canonical bit-packing check failed");

    // 1. Enforce BOTH L2 AND L_inf bounds on `z_terminal` up front:
    {
        if (int(proof.z_terminal.size()) != spec.r_leaf * 64)
            return fail("z_terminal length mismatch");
        u128 l2Sq = 0;
        i64 maxInf = 0;
        for (i64 v : proof.z_terminal) {
            i64 a = (v == INT64_MIN) ? INT64_MAX : std::abs(v);
            maxInf = std::max(maxInf, a);
            l2Sq += u128(a) * u128(a);
        }
        if (maxInf > spec.leaf_linf_bound)
            return fail("Terminal CDT Gaussian opening exceeded L_infinity bound");
        if (l2Sq > spec.leaf_l2_sq_bound)
            return fail("Terminal CDT Gaussian opening exceeded L_2 norm bound");
    }

    int bpDepth = 0, leafDepth = 0, nPortEvals = 0;
    OsakaZkProof::computeExpectedDepths(vk, proof.log2Lanes, bpDepth, leafDepth, nPortEvals);
    if (bpDepth > PlanarOsakaLibraLayout::MAX_BP_VARS ||
        leafDepth > PlanarOsakaLibraLayout::MAX_LF_VARS)
        return fail("sumcheck depth exceeded Libra bank allocation");

    const auto &b4Key = publicB4Key(false);
    spliff::SharedBlockBin1 bin1Key(false);
    OuterPublicKeys pk(spec.steps.size());
    BlockCombineWeights blkW;

    // 3. Causally-separated Fiat-Shamir transcript:
    Hash tr(TRANSCRIPT_DOMAIN);
    tr.bytes(&pub, sizeof(pub));
    tr.bytes(proof.log2Lanes.data(), proof.log2Lanes.size());
    tr.bytes(proof.u1_pre_j.data(), sizeof(proof.u1_pre_j));
    tr.bytes(proof.u_libra.data(), sizeof(proof.u_libra));
    tr.put(proof.u_quo);

    Digest seedJ{};
    {
        Hash hj = tr;
        hj.bytes("seed_J", 7);
        seedJ = hj.digest();
        tr.bytes(seedJ.data(), 32);
    }
    spliff::Hash jSeedHash("osaka/shared_bin1_256/v2");
    jSeedHash.bytes(seedJ.data(), 32);
    bin1Key.expand(jSeedHash);
    blkW.initPostJ(seedJ, h0);

    Fp3 gammaBus = squeezeFp3(tr, "gamma_bus");
    Fp3 zetaBus = squeezeFp3(tr, "zeta_bus");
    Fp3 zetaPoly = squeezeFp3(tr, "zeta_poly");

    const int portBits = OsakaZkProof::portBits(vk);
    const int instDepth = bpDepth-portBits;
    vector<Fp3> tauBp(instDepth);
    for (int k = 0; k < instDepth; k++)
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

    // 4. Stage-1A: Replay LogUp + PolyCarry Cubic `Fp3` Sumcheck:
    tr.put(proof.bpMaskedClaim);
    vector<Fp3> rBp(bpDepth);
    Fp3 bpRun = proof.bpMaskedClaim;
    for (int k = 0; k < bpDepth; k++) {
        CubicRound cr = proof.bpRounds[k];
        cr.c1 = bpRun - (cr.c0 + cr.c0) - cr.c2 - cr.c3;
        if (!cr.valid())
            return fail("bpRounds noncanonical Fp3");
        tr.put(cr.c0);
        tr.put(cr.c2);
        tr.put(cr.c3);
        rBp[k] = squeezeFp3(tr, "r_bp");
        bpRun = cr.eval(rBp[k]);
    }
    Fp3 bpFinalClaim = bpRun;
    tr.bytes(proof.bpPortEvals.data(), proof.bpPortEvals.size() * sizeof(Fp3));

    Fp3 eqTauAtRBp = Fp3::one();
    for (int k = 0; k < instDepth; k++) {
        Fp3 t1 = (Fp3::one() - tauBp[k]) * (Fp3::one() - rBp[k]);
        Fp3 t2 = tauBp[k] * rBp[k];
        eqTauAtRBp = eqTauAtRBp * (t1 + t2);
    }

    const auto eqPort = buildEqTable(rBp.data()+instDepth,portBits);
    Fp3 bpExpectedEnd = Fp3::zero();
    size_t peCursor = 0;
    array<Fp3, OsakaVk::NUM_TABLES> bpTopMask{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        int instBits = LOG2_K_COLS + int(proof.log2Lanes[t]);
        Fp3 topM = Fp3::one();
        for (int k = instBits; k < instDepth; k++)
            topM = topM * (Fp3::one() - rBp[k]);
        bpTopMask[t] = topM;

        Fp3 hVal = proof.bpPortEvals[peCursor++];
        Fp3 tupVal = proof.bpPortEvals[peCursor++];
        Fp3 multVal = proof.bpPortEvals[peCursor++];
        Fp3 constant{};
        for (size_t p = 0; p < vk.tables[t].busPorts.size(); ++p) {
            auto ch = vk.tables[t].busPorts[p].busTag;
            constant = constant+eqPort[p]*(alphaCh[ch]+eqTauAtRBp*etaPort[t][p]*zetaBus);
        }
        bpExpectedEnd = bpExpectedEnd+hVal*(constant*topM-eqTauAtRBp*tupVal)
                                      -eqTauAtRBp*multVal;
        for (size_t q = 0; q < vk.tables[t].polyPorts.size(); q++) {
            Fp3 aVal = proof.bpPortEvals[peCursor++];
            Fp3 bVal = proof.bpPortEvals[peCursor++];
            Fp3 linVal = proof.bpPortEvals[peCursor++];
            Fp3 pc = aVal * bVal - topM * linVal;
            bpExpectedEnd = bpExpectedEnd + eqPort[0]*eqTauAtRBp * muPoly[t][q] * pc;
        }
    }
    Fp3 bpLibraEval = proof.bpPortEvals[peCursor++];
    if (peCursor != proof.bpPortEvals.size() ||
        !(bpExpectedEnd + lambdaBp * bpLibraEval == bpFinalClaim))
        return fail("LogUp + PolyCarry cubic sumcheck endpoint mismatch");

    vector<Fp3> chiAll(nPortEvals - 1);
    for (auto &c : chiAll)
        c = squeezeFp3(tr, "chi_bp");

    array<vector<Fp3>, OsakaVk::NUM_TABLES> wBpWeights;
    array<Fp3, OsakaVk::NUM_TABLES> targetWitnessBp{};
    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqLaneBp;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqColBp;
    TableArray<size_t> portStart{};
    for (int t = 1; t < OsakaVk::NUM_TABLES; ++t)
        portStart[t] = portStart[t-1]+3*(1+vk.tables[t-1].polyPorts.size());
    parChecked(OsakaVk::NUM_TABLES,[&](int t) {
        size_t chiIdx = portStart[t], peIdx2 = portStart[t];
        const auto &tbl = vk.tables[t];
        int bL = int(proof.log2Lanes[t]);
        vector<Fp3> grad(tbl.totalWires(), Fp3::zero());
        Fp3 lhsClaimed = Fp3::zero();

        // At the port point the two linear quantities already contain
        // eta. Apply exactly those factors in the reverse cone as well.
        ++chiIdx;
        ++peIdx2;
        Fp3 cT = chiAll[chiIdx++], cM = chiAll[chiIdx++];
        Fp3 tV = proof.bpPortEvals[peIdx2++], mV = proof.bpPortEvals[peIdx2++];
        lhsClaimed = lhsClaimed+cT*tV+cM*mV;
        for (size_t p = 0; p < tbl.busPorts.size(); ++p) {
            Fp3 w = eqPort[p]*etaPort[t][p];
            seedBusPortWireGrad(tbl.busPorts[p],gammaBus,w*cT,w*cM,grad);
        }
        for (size_t q = 0; q < tbl.polyPorts.size(); q++) {
            Fp3 cA = chiAll[chiIdx++], cB = chiAll[chiIdx++], cL = chiAll[chiIdx++];
            Fp3 aV = proof.bpPortEvals[peIdx2++], bV = proof.bpPortEvals[peIdx2++],
                lV = proof.bpPortEvals[peIdx2++];
            lhsClaimed = lhsClaimed + cA * aV + cB * bV + cL * lV;
            seedPolyPortWireGrad(tbl.polyPorts[q], zetaPoly, cA, cB, cL, grad);
        }

        tbl.propagateAdjoint(grad);
        wBpWeights[t].assign(grad.begin() + tbl.wbase, grad.begin() + tbl.base);
        eqLaneBp[t] = buildEqTable(rBp.data(), bL);
        eqColBp[t] = buildEqTable(rBp.data() + bL, LOG2_K_COLS);

        Fp3 pubConst = grad[1] * bpTopMask[t];
        if (t == 0) {
            Fp3 eqZeroInst = bpTopMask[0];
            for (int k = 0; k < bL + LOG2_K_COLS; k++)
                eqZeroInst = eqZeroInst * (Fp3::one() - rBp[k]);
            Fp3 pDot = Fp3::zero();
            for (u32 j = 0; j < tbl.inputs; j++)
                if (getPublicStatementBit(pub, int(j)))
                    pDot = pDot + grad[2 + j];
            pubConst = pubConst + eqZeroInst * pDot;
        } else if (t == 1) {
            int lanes1 = 1 << bL;
            Fp3 accLut = Fp3::zero();
            for (int op = 0; op < 256; op++) {
                int col = op / lanes1, lane = op % lanes1;
                if (col >= K_COLS)
                    break;
                u64 bits50 = vk.packedOpcodeLutBits(op, true);
                Fp3 pDot = Fp3::zero();
                for (u32 j = 0; j < tbl.inputs; j++)
                    if ((bits50 >> j) & 1ULL)
                        pDot = pDot + grad[2 + j];
                accLut = accLut + (eqLaneBp[1][lane] * eqColBp[1][col]) * pDot;
            }
            pubConst = pubConst + bpTopMask[1] * accLut;
        }
        targetWitnessBp[t] = lhsClaimed - pubConst;
    });

    // 5. Stage-1B: Absorb `u2_post_j`, squeeze 18 independent INT8 folding columns, replay `V6 + V7` Sumcheck:
    tr.bytes(proof.u2_post_j.data(), sizeof(proof.u2_post_j));
    array<array<i8, K_COLS * T_FOLD>, OsakaVk::NUM_TABLES> alphaFold{};
    {
        Sample sAlpha(tr);
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
            sAlpha.sampleSmallMatrix(alphaFold[t].data(), K_COLS * T_FOLD, 127);
        tr.bytes(alphaFold.data(), sizeof(alphaFold));
    }

    array<array<Fp3, T_FOLD>, OsakaVk::NUM_TABLES> aLeaf{}, dLeaf{};
    array<Fp3, OsakaVk::NUM_TABLES> gammaLin{};
    GramSelectors rhoTable;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        for (int j = 0; j < T_FOLD; j++)
            aLeaf[t][j] = squeezeFp3(tr, "a_leaf");
        for (int j = 0; j < T_FOLD; j++)
            dLeaf[t][j] = squeezeFp3(tr, "d_leaf");
        gammaLin[t] = squeezeFp3(tr, "gamma_lin");
        rhoTable[t].sample(tr, h0.nEpochs[t]);
    }
    Fp3 lambdaLeaf = squeezeFp3(tr, "lambda_leaf");

    tr.put(proof.leafMaskedClaim);
    vector<Fp3> rLeaf(leafDepth);
    Fp3 leafRun = proof.leafMaskedClaim;
    for (int k = 0; k < leafDepth; k++) {
        CubicRound qr = proof.leafRounds[k];
        qr.c1 = leafRun - qr.c0 - qr.c0 - qr.c2 - qr.c3;
        if (!qr.valid())
            return fail("leafRounds noncanonical Fp3");
        tr.put(qr.c0);
        tr.put(qr.c2);
        tr.put(qr.c3);
        rLeaf[k] = squeezeFp3(tr, "r_leaf");
        leafRun = qr.eval(rLeaf[k]);
    }
    Fp3 leafFinalClaim = leafRun;
    tr.bytes(proof.leafEndValues.data(), sizeof(proof.leafEndValues));

    Fp3 leafExpectedEnd = Fp3::zero();
    array<Fp3, OsakaVk::NUM_TABLES> leafTopMask{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        int bL = int(proof.log2Lanes[t]);
        int wB = int(std::bit_width(unsigned(std::max<u32>(1, vk.tables[t].n - 1))));
        Fp3 topM = Fp3::one();
        for (int k = bL + wB; k < leafDepth; k++)
            topM = topM * (Fp3::one() - rLeaf[k]);
        leafTopMask[t] = topM;

        Fp3 zvA = proof.leafEndValues[2 * t];
        Fp3 zvD = proof.leafEndValues[2 * t + 1];
        leafExpectedEnd = leafExpectedEnd + rhoTable[t].eval(rLeaf) * zvA * (zvD - topM * gammaLin[t]);
    }
    leafExpectedEnd = leafExpectedEnd + lambdaLeaf * proof.leafEndValues[OsakaVk::NUM_TABLES * 2];
    if (!(leafExpectedEnd == leafFinalClaim))
        return fail("Combined V6 + V7 leaf sumcheck endpoint mismatch");

    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqLaneLf;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> wLeafWeights;
    array<Fp3, OsakaVk::NUM_TABLES> pubOffA{}, pubOffD{};
    parChecked(OsakaVk::NUM_TABLES,[&](int t) {
        const auto &tbl = vk.tables[t];
        int bL = int(proof.log2Lanes[t]);
        int wB = int(std::bit_width(unsigned(std::max<u32>(1, tbl.n - 1))));
        eqLaneLf[t] = buildEqTable(rLeaf.data(), bL);
        auto eqWire = buildEqTable(rLeaf.data() + bL, wB);

        vector<Fp3> grad(tbl.totalWires(), Fp3::zero());
        for (u32 r = 0; r < tbl.n; r++)
            grad[tbl.rows[r]] = grad[tbl.rows[r]] + eqWire[r];
        tbl.propagateAdjoint(grad);
        wLeafWeights[t].assign(grad.begin() + tbl.wbase, grad.begin() + tbl.base);

        Fp3 sigA = Fp3::zero(), sigD = Fp3::zero();
        for (int j = 0; j < T_FOLD; j++) {
            i64 s = 0;
            for (int c = 0; c < K_COLS; c++)
                s += alphaFold[t][c * T_FOLD + j];
            sigA = sigA + aLeaf[t][j] * Fp3::fromSigned(s);
            sigD = sigD + dLeaf[t][j] * Fp3::fromSigned(s);
        }
        pubOffA[t] = grad[1] * sigA * leafTopMask[t];
        pubOffD[t] = grad[1] * sigD * leafTopMask[t];

        if (t == 0) {
            Fp3 eqLane0 = leafTopMask[0];
            for (int k = 0; k < bL; k++)
                eqLane0 = eqLane0 * (Fp3::one() - rLeaf[k]);
            Fp3 pDot = Fp3::zero();
            for (u32 p = 0; p < tbl.inputs; p++)
                if (getPublicStatementBit(pub, int(p)))
                    pDot = pDot + grad[2 + p];
            Fp3 col0A = Fp3::zero(), col0D = Fp3::zero();
            for (int j = 0; j < T_FOLD; j++) {
                col0A = col0A + aLeaf[0][j].scaleInt(alphaFold[0][0 * T_FOLD + j]);
                col0D = col0D + dLeaf[0][j].scaleInt(alphaFold[0][0 * T_FOLD + j]);
            }
            pubOffA[0] = pubOffA[0] + eqLane0 * pDot * col0A;
            pubOffD[0] = pubOffD[0] + eqLane0 * pDot * col0D;
        } else if (t == 1) {
            int lanes1 = 1 << bL;
            Fp3 accA = Fp3::zero(), accD = Fp3::zero();
            for (int op = 0; op < 256; op++) {
                int col = op / lanes1, lane = op % lanes1;
                if (col >= K_COLS)
                    break;
                u64 bits50 = vk.packedOpcodeLutBits(op, true);
                Fp3 pDot = Fp3::zero();
                for (u32 p = 0; p < tbl.inputs; p++)
                    if ((bits50 >> p) & 1ULL)
                        pDot = pDot + grad[2 + p];
                Fp3 cA = Fp3::zero(), cD = Fp3::zero();
                for (int j = 0; j < T_FOLD; j++) {
                    cA = cA + aLeaf[1][j].scaleInt(alphaFold[1][col * T_FOLD + j]);
                    cD = cD + dLeaf[1][j].scaleInt(alphaFold[1][col * T_FOLD + j]);
                }
                accA = accA + eqLaneLf[1][lane] * pDot * cA;
                accD = accD + eqLaneLf[1][lane] * pDot * cD;
            }
            pubOffA[1] = pubOffA[1] + leafTopMask[1] * accA;
            pubOffD[1] = pubOffD[1] + leafTopMask[1] * accD;
        }
    });

    BlockTranspose transpose;
    transpose.init(tr,bin1Key,blkW.wBlkY,leafTopMask,bpTopMask,aLeaf,dLeaf,
                   eqLaneLf,eqLaneBp,wLeafWeights,wBpWeights);
    BlockOpening opening;
    opening.replay(tr,h0,transpose,proof);

    // Match the two commitment phases before sampling the bridge checks.
    tr.bytes(proof.u_pre0_root.data(), sizeof(proof.u_pre0_root));
    auto postCh = PostHop0BridgeChallenges::sample(tr, B4_RANK);
    tr.bytes(proof.u_carry.data(), sizeof(proof.u_carry));
    auto sb5 = ScalarBridge5Challenges::sample(tr);

    Hop0StructuredBridge br;
    br.beta = opening.beta;
    const Digest limbSeed = tr.digest();
    br.visit = [&](const RadixAccumulator::Sink &sink) {
        RadixAccumulator lift(h0,limbSeed,sink,nullptr,nullptr,false,br.libraWeights,br.rhsScalars);
        build_osaka_structured_bridge(h0,b4Key,transpose,opening,bpDepth,leafDepth,lambdaBp,rBp,
                                      eqColBp,targetWitnessBp,alphaFold,aLeaf,dLeaf,gammaLin,
                                      rhoTable,lambdaLeaf,rLeaf,pubOffA,pubOffD,proof,postCh,lift);
    };

    array<K0_36, 5> hop0BridgeFull, leafLqFull;
    for (int rep = 0; rep < 5; rep++) {
        std::copy_n(&proof.hop0_bridge_evals[rep * 8], 8, hop0BridgeFull[rep].c.data());
        for (int k = 1; k < 8; k++)
            leafLqFull[rep].c[k] = proof.leaf_lq_lifts[rep * 7 + (k - 1)];
    }
    tr.bytes(proof.hop0_bridge_evals.data(), sizeof(proof.hop0_bridge_evals));
    tr.bytes(proof.leaf_lq_lifts.data(), sizeof(proof.leaf_lq_lifts));

    vector<array<K0_36, 8>> alphaColU1(8), alphaRootU1(6), alphaColU2(8), alphaRootU2(6),
        alphaCarry(6), alphaEval(6);
    for (int k = 0; k < 8; k++)
        for (int s = 0; s < 8; s++) {
            alphaColU1[k][s] = sample_k0_36(tr, "h0_acu1", u64(k * 8 + s));
            alphaColU2[k][s] = sample_k0_36(tr, "h0_acu2", u64(k * 8 + s));
        }
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            alphaEval[k][s] = sample_k0_36(tr,"h0_eval",u64(k*8+s));
            alphaCarry[k][s] = sample_k0_36(tr, "h0_carry", u64(k*8+s));
            alphaRootU1[k][s] = sample_k0_36(tr, "h0_aru1", u64(k * 8 + s));
            alphaRootU2[k][s] = sample_k0_36(tr, "h0_aru2", u64(k * 8 + s));
        }
    array<K0_36, 5> muRep;
    for (int rep = 0; rep < 5; rep++)
        muRep[rep] = sample_k0_36(tr, "h0_mu", u64(rep));

    // 7. Replay All 7 Outer `R_36` (`K0_36`) Split-Fold Hops:
    K0_36 target0 = K0_36::zero();
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            K0_36 u1Ks, u2Ks;
            std::copy_n(&proof.u1_pre_j[(k * 8 + s) * 8], 8, u1Ks.c.data());
            std::copy_n(&proof.u2_post_j[(k * 8 + s) * 8], 8, u2Ks.c.data());
            K0_36 carry;
            std::copy_n(&proof.u_carry[(k*8+s)*8],8,carry.c.data());
            K0_36 eval;
            std::copy_n(&proof.u_eval[(k*8+s)*8],8,eval.c.data());
            target0 = target0 + alphaEval[k][s]*eval + alphaRootU1[k][s]*u1Ks + alphaRootU2[k][s]*u2Ks + alphaCarry[k][s]*carry;
        }
    for (int rep = 0; rep < 5; rep++)
        target0 = target0 + muRep[rep] * hop0BridgeFull[rep];

    MaskTie tie;
    vector<K0_36> rScPrev;
    K0_36 prevFinalClaim = K0_36::zero();
    K0_36 qPrevAtR = K0_36::zero();
    vector<array<i8, 64>> cPrev;
    array<u64, 6 * 64> uPrev{};

    for (size_t step = 0; step < spec.steps.size(); step++) {
        const auto &sp = spec.steps[step];
        K0_36 expectedTarget = target0;
        StepTieChallenges stepCh;
        if (step > 0) {
            const auto &prevSp = spec.steps[step - 1];
            const bool hasPre0 = (step == 1);
            stepCh = StepTieChallenges::sample(tr, prevSp.kb, hasPre0);
            const bool early = step-1 < PlanarOsakaLibraLayout::EARLY;
            if (hasPre0) tie.init(tr,br.libraWeights,leafLqFull,sb5);
            K0_36 rhs = K0_36::zero();
            if (hasPre0) {
                for (int k = 0; k < 6; k++)
                    for (int s = 0; s < 8; s++) {
                        K0_36 up0Ks;
                        std::copy_n(&proof.u_pre0_root[(k * 8 + s) * 8], 8, up0Ks.c.data());
                        rhs = rhs + stepCh.alpha_pre0_root[k][s] * up0Ks;
                    }
            }
            for (int k = 0; k < 6; k++)
                for (int s = 0; s < 8; s++) {
                    K0_36 uKs, uqKs;
                    std::copy_n(&uPrev[(k * 8 + s) * 8], 8, uKs.c.data());
                    std::copy_n(&proof.u_quo[(k * 8 + s) * 8], 8, uqKs.c.data());
                    rhs = rhs+stepCh.alpha_u_root[k][s]*uKs;
                    if (!early) rhs = rhs+stepCh.alpha_uquo[k][s]*uqKs;
                }
            for (int k = 0; k < 8; k++)
                for (int s = 0; s < 8; s++) {
                    K0_36 ulKs;
                    std::copy_n(&proof.u_libra[(k * 8 + s) * 8], 8, ulKs.c.data());
                    if (early) rhs = rhs + stepCh.alpha_ulibra[k][s] * ulKs;
                }
            if (hasPre0) rhs = rhs+tie.target;
            expectedTarget = rhs + stepCh.rho_sc_bridge * prevFinalClaim;
        }

        vector<K0_36> rScCur;
        K0_36 runningEnd;
        if (!replay_k0_slot_sumcheck(expectedTarget, proof.hops[step].rounds, tr, rScCur, runningEnd))
            return fail("outer R_36 hop sumcheck failed");

        K0_36 qCurAtR = K0_36::zero();
        K0_36 dummyTarget;
        if (step == 0) {
            build_osaka_hop0_equations(h0, sp, pk, br, alphaColU1, alphaRootU1,
                                       alphaColU2, alphaRootU2, alphaCarry, alphaEval, muRep,
                                       proof.u1_pre_j, proof.u2_post_j, proof.u_carry, proof.u_eval,
                                       hop0BridgeFull, nullptr, &rScCur, &qCurAtR, dummyTarget);
            for (int rep = 0; rep < 5; ++rep)
                leafLqFull[rep].c[0] = q36_sub(br.rhsScalars[rep],hop0BridgeFull[rep].c[0]);
        } else {
            const auto &prevSp = spec.steps[step - 1];
            build_step_equations(int(step - 1), prevSp.m_cols, prevSp.r_col, prevSp.kb, prevSp.dz,
                                 sp.m_cols, sp.r_col, sp.r_col - 1, pk.hop_keys[step - 1],
                                 pk.hop_roots[step - 1], pk.root_pre0, proof.u_pre0_root, h0.carryBegin,
                                 pk.root_ulibra, pk.root_uquo, proof.u_libra, proof.u_quo, uPrev,
                                 cPrev, rScPrev, prevFinalClaim, qPrevAtR, stepCh, tie, nullptr, &rScCur,
                                 &qCurAtR, dummyTarget);
        }

        tr.bytes(proof.hops[step].u_root.data(), sizeof(proof.hops[step].u_root));
        cPrev.resize(sp.m_cols);
        for (int col = 0; col < sp.m_cols; col++)
            cPrev[col] = sample_challenge_c64(tr, "hop_c", int(step * 4096 + col));

        uPrev = proof.hops[step].u_root;
        rScPrev = std::move(rScCur);
        prevFinalClaim = runningEnd;
        qPrevAtR = qCurAtR;
    }

    // 8. Verify Terminal Leaf (`build_step_equations` + `leafLqFull` + `U[4][5]` Cross-Terms + `A_leaf * z_terminal`!):
    const auto &ring = ring36();
    const auto &lastSp = spec.steps.back();
    const int bitsRl = int(std::bit_width(unsigned(std::max(1, spec.r_leaf - 1))));
    const int dpcLeaf = spec.r_leaf - 24;
    auto leafCh = StepTieChallenges::sample(tr, lastSp.kb, false);
    vector<K0_36> qLeaf;
    K0_36 targetLeaf = K0_36::zero();
    build_step_equations(int(spec.steps.size() - 1), lastSp.m_cols, lastSp.r_col, lastSp.kb,
                         lastSp.dz, spec.m_leaf, spec.r_leaf, dpcLeaf, pk.hop_keys.back(),
                         pk.hop_roots.back(), pk.root_pre0, proof.u_pre0_root, h0.carryBegin, pk.root_ulibra,
                         pk.root_uquo, proof.u_libra, proof.u_quo, uPrev, cPrev, rScPrev,
                         prevFinalClaim, qPrevAtR, leafCh, tie, &qLeaf, nullptr, nullptr, targetLeaf);

    // Zero-sum LHL diagonal blinding weights on `r = dpcLeaf + 0 .. 3` and `dpcLeaf + 4, 5` of `col = 0`:
    for (int i = 0; i < spec.m_leaf; i++)
        for (int s = 0; s < 8; s++) {
            size_t idx = (((size_t(i) << bitsRl) + size_t(dpcLeaf + i)) << 3) | size_t(s);
            qLeaf[idx] = qLeaf[idx] + K0_36::one();
        }
    for (int s = 0; s < 8; s++) {
        size_t idx4 = (((size_t(0) << bitsRl) + size_t(dpcLeaf + spec.m_leaf)) << 3) | size_t(s);
        size_t idx5 = (((size_t(0) << bitsRl) + size_t(dpcLeaf + spec.m_leaf + 1)) << 3) | size_t(s);
        qLeaf[idx4] = qLeaf[idx4] + K0_36::one();
        qLeaf[idx5] = qLeaf[idx5] + K0_36::from_i64(85);
    }

    // The seed commits to the full terminal transcript. Reconstruct the
    // Gaussian tag and cross column from the response before accepting.
    Hash challenge("osaka/terminal/v6");
    challenge.put(proof.terminalSeed);
    vector<array<i8, 64>> cLeaf(spec.m_leaf);
    vector<array<K0_36, 8>> cLeafSlots(spec.m_leaf);
    for (int col = 0; col < spec.m_leaf; col++) {
        cLeaf[col] = sample_challenge_c64(challenge, "leaf_c", col);
        u64 p64[64];
        for (int j = 0; j < 64; j++)
            p64[j] = q36_from_i64(cLeaf[col][j]);
        cLeafSlots[col] = ring.poly_to_slots_k0(p64);
    }

    // (a) Verify `sum_{i=0}^{m_leaf-1} sum_{s=0}^7 U[i][i][s] == targetLeaf`:
    const int nCrossCols = spec.m_leaf;
    K0_36 diagSum = K0_36::zero();
    for (int i = 0; i < spec.m_leaf; i++)
        for (int s = 0; s < 8; s++) {
            K0_36 uii;
            std::copy_n(&proof.leaf_u_cross[((i * nCrossCols + i) * 8 + s) * 8], 8, uii.c.data());
            diagSum = diagSum + uii;
        }
    if (!(diagSum == targetLeaf))
        return fail("Terminal leaf diagonal functional sum mismatch against targetLeaf");

    // (b) Transform `z_terminal` to slots and verify `L_i(z_terminal)[s] == U[i][m_leaf][s] + sum_j Psi(cLeaf[j])[s] * U[i][j][s]`:
    vector<u64> cross(size_t(spec.m_leaf)*(spec.m_leaf+1)*64);
    vector<array<K0_36, 8>> zTermSlots(spec.r_leaf);
    for (int r = 0; r < spec.r_leaf; r++) {
        u64 p64[64];
        for (int j = 0; j < 64; j++)
            p64[j] = q36_from_i64(proof.z_terminal[size_t(r) * 64 + j]);
        zTermSlots[r] = ring.poly_to_slots_k0(p64);
    }
    for (int i = 0; i < spec.m_leaf; i++) {
        array<K0_36, 8> lhs{};
        for (int r = 0; r < spec.r_leaf; r++) {
            size_t qIdx0 = (((size_t(i) << bitsRl) + size_t(r)) << 3);
            for (int s = 0; s < 8; s++)
                lhs[s] = lhs[s] + qLeaf[qIdx0 + s] * zTermSlots[r][s];
        }
        for (int s = 0; s < 8; s++) {
            K0_36 gaussian = lhs[s];
            for (int j = 0; j < spec.m_leaf; ++j) {
                K0_36 uij;
                std::copy_n(&proof.leaf_u_cross[(i*nCrossCols+j)*64+s*8],8,uij.c.data());
                std::copy_n(uij.c.data(),8,&cross[(i*(nCrossCols+1)+j)*64+s*8]);
                gaussian = gaussian-cLeafSlots[j][s]*uij;
            }
            std::copy_n(gaussian.c.data(),8,&cross[(i*(nCrossCols+1)+spec.m_leaf)*64+s*8]);
        }
    }

    // (c) Verify `A_leaf * z_terminal == T_gauss + sum_{j=0}^{m_leaf-1} cLeaf[j] * T_leaf[j]` in slot space:
    vector<u64> azSlots;
    pk.leaf_key.commit_cols_fast_slots(proof.z_terminal.data(), proof.z_terminal.size(), 1,
                                       spec.r_leaf, spec.kb_leaf, azSlots);
    const size_t colTWords = size_t(spec.kb_leaf) * 64;
    for (int k = 0; k < spec.kb_leaf; k++) {
        for (int s = 0; s < 8; s++) {
            K0_36 gaussian;
            std::copy_n(&azSlots[k*64+s*8],8,gaussian.c.data());
            for (int j = 0; j < spec.m_leaf; ++j) {
                K0_36 tj;
                std::copy_n(&proof.leaf_t[j*colTWords+k*64+s*8],8,tj.c.data());
                gaussian = gaussian-cLeafSlots[j][s]*tj;
            }
            std::copy_n(gaussian.c.data(),8,&azSlots[k*64+s*8]);
        }
    }
    tr.bytes(proof.leaf_t.data(),proof.leaf_t.size()*sizeof(u64));
    tr.bytes(azSlots.data(),azSlots.size()*sizeof(u64));
    tr.bytes(cross.data(),cross.size()*sizeof(u64));
    if (tr.digest()!=proof.terminalSeed) return fail("terminal transcript mismatch");
    return true;
}

#ifdef PROVER
// ============================================================================
// Prover-Side Complete Succinct ZK-SPLIFF Prover
// ============================================================================
// Convert 64 consecutive instances (column * lanes + lane) to
// column-major packed rows (wire * lanes + lane). Inputs include padding.
inline void scatterPack64(std::span<const u64> w, std::span<const u64> v,
                          int lanes, size_t instBase, size_t stride, u32 *wBits, u32 *vBits) {
    size_t off = (instBase / lanes) * stride;
    if (lanes >= 64) {
        off += (instBase % lanes) / 32;
        for (size_t i = 0; i < w.size(); ++i, off += lanes / 32) {
            wBits[off] = u32(w[i]);
            wBits[off+1] = u32(w[i] >> 32);
            vBits[off] = u32(v[i]);
            vBits[off+1] = u32(v[i] >> 32);
        }
    } else {
        const u32 mask = u32((1ULL << lanes) - 1);
        for (int bit = 0; bit < 64; bit += lanes, off += stride) {
            for (size_t i = 0; i < w.size(); ++i) {
                size_t row = i * lanes;
                wBits[off + row / 32] |= ((w[i] >> bit) & mask) << (row % 32);
                vBits[off + row / 32] |= ((v[i] >> bit) & mask) << (row % 32);
            }
        }
    }
}

// Inverse of scatterPack64 for the sparse set of wires used by ports.
inline u64 gatherPack64(const u32 *bits, size_t stride, int lanes, size_t base, u32 wire) {
    const size_t row = size_t(wire) * lanes + base % lanes;
    const u32 *src = bits + (base / lanes) * stride + row / 32;
    if (lanes >= 64)
        return u64(src[0]) | (u64(src[1]) << 32);
    const u64 mask = (1ULL << lanes) - 1;
    u64 v = 0;
    for (int b = 0; b < 64; b += lanes)
        v |= ((src[(b / lanes) * stride] >> (row % 32)) & mask) << b;
    return v;
}

template<class Fn>
inline void visitConePacks(const OsakaVk &vk, const PublicStatement96 &pub, int t,
                           const TableRowBuffer &rb, size_t nPacks64, bool checkHonestCone, Fn visit,
                           size_t firstPack = 0, size_t count = SIZE_MAX) {
    const auto &tbl = vk.tables[t];
    const size_t totalInst = 64 * nPacks64;
    require(totalInst >= rb.numRows && rb.hintCount == tbl.hintCount, "witness table shape");
    count = std::min(count,nPacks64-firstPack);
    const int tasks = int(std::min<size_t>(count, 48));
    vector<std::exception_ptr> errors(tasks);
    par(tasks, [&](int task) {
        try {
            vector<u64> memPlanes, packScratch;
            vector<u64> pub64(std::max<u32>(1, tbl.inputs), 0ULL);
            vector<u64> hint64(std::max<u32>(1, tbl.hintCount), 0ULL);
            vector<u64> wOut(std::max<u32>(1, tbl.n)), vOut(std::max<u32>(1, tbl.n));

            for (size_t p64 = firstPack+count*task/tasks; p64 < firstPack+count*(task+1)/tasks; ++p64) {
                std::fill(pub64.begin(), pub64.end(), 0ULL);
                std::fill(hint64.begin(), hint64.end(), 0ULL);
                size_t instBase = p64 * 64;
                if (t == 0 && instBase == 0) {
                    for (u32 j = 0; j < tbl.inputs; j++)
                        if (getPublicStatementBit(pub, int(j)))
                            pub64[j] |= 1ULL;
                } else if (t == 1) {
                    for (int l = 0; l < 64; l++) {
                        size_t inst = instBase + l;
                        if (inst < totalInst && inst < 256) {
                            u64 bits50 = vk.packedOpcodeLutBits(int(inst), true);
                            for (u32 j = 0; j < tbl.inputs; j++)
                                if ((bits50 >> j) & 1ULL)
                                    pub64[j] |= (1ULL << l);
                        }
                    }
                }

                if (instBase < rb.numRows) {
                    int maxL = int(std::min<size_t>(64, std::min(totalInst, rb.numRows) - instBase));
                    const u64 *pack = rb.readPack(p64, packScratch);
                    for (int l = 0; l < maxL; l++) {
                        const u64 *srcRow = pack + size_t(l) * rb.hintWords64;
                        for (u32 hw = 0; hw < rb.hintWords64; hw++) {
                            u64 word = srcRow[hw];
                            while (word) {
                                int bit = std::countr_zero(word);
                                u32 hIdx = hw * 64 + bit;
                                if (hIdx < tbl.hintCount)
                                    hint64[hIdx] |= (1ULL << l);
                                word &= word - 1;
                            }
                        }
                    }
                }

                tbl.evalBitSliced64(pub64.data(), hint64.data(), wOut.data(), vOut.data(), memPlanes,
                                    checkHonestCone);

                visit(p64, pub64, wOut, vOut);
            }
        } catch (...) {
            errors[task] = std::current_exception();
        }
    });
    for (const auto &err : errors)
        if (err) std::rethrow_exception(err);
}

// Compile each affine port once. Both the prover and streaming diagnostic
// use the same reverse DAG, field coefficients and batch inversion.
struct PortWeights {
    using Terms = vector<std::pair<u32, Fp3>>;
    vector<array<Terms, 2>> bus;
    vector<array<Terms, 3>> poly;

    PortWeights(const ConeTable &tbl, Fp3 gamma, Fp3 zeta)
        : bus(tbl.busPorts.size()), poly(tbl.polyPorts.size()) {
        vector<Fp3> g(tbl.totalWires());
        auto collect = [&](Terms &dst) {
            tbl.propagateAdjoint(g);
            for (u32 id = 1; id < tbl.base; ++id)
                if (!g[id].isZero()) dst.emplace_back(id, g[id]);
            std::fill(g.begin(), g.end(), Fp3{});
        };
        for (size_t i = 0; i < bus.size(); ++i) {
            seedBusPortWireGrad(tbl.busPorts[i], gamma, Fp3::one(), {}, g);
            collect(bus[i][0]);
            seedBusPortWireGrad(tbl.busPorts[i], gamma, {}, Fp3::one(), g);
            collect(bus[i][1]);
        }
        for (size_t i = 0; i < poly.size(); ++i)
            for (int k = 0; k < 3; ++k) {
                seedPolyPortWireGrad(tbl.polyPorts[i], zeta, Fp3::fromU64(k == 0),
                                     Fp3::fromU64(k == 1), Fp3::fromU64(k == 2), g);
                collect(poly[i][k]);
            }
    }

    template<class Read> static void eval(const Terms &terms, Read read, Fp3 *dst) {
        std::fill_n(dst, 64, Fp3{});
        Fp3 common{};
        for (const auto &[id, weight] : terms) {
            u64 mask = read(id);
            if (!mask) continue;
            if (mask == ~0ULL) {
                common = common + weight;
                continue;
            }
            while (mask) {
                int i = std::countr_zero(mask);
                dst[i] = dst[i] + weight;
                mask &= mask - 1;
            }
        }
        if (!common.isZero())
            for (int i = 0; i < 64; ++i) dst[i] = dst[i] + common;
    }

    template<class Read>
    void evalBus(size_t p, Read read, Fp3 zeta, Fp3 *tup, Fp3 *mult, Fp3 *h) const {
        eval(bus[p][0], read, tup);
        eval(bus[p][1], read, mult);
        Fp3 den[64], pref[65];
        pref[0] = Fp3::one();
        for (int i = 0; i < 64; ++i) {
            den[i] = zeta - tup[i];
            pref[i+1] = pref[i] * den[i];
        }
        Fp3 inv = pref[64].inv();
        for (int i = 63; i >= 0; --i) {
            h[i] = mult[i] * (pref[i] * inv);
            inv = inv * den[i];
        }
    }

    template<class Read>
    void evalPoly(size_t p, Read read, Fp3 *a, Fp3 *b, Fp3 *lin) const {
        eval(poly[p][0], read, a);
        eval(poly[p][1], read, b);
        eval(poly[p][2], read, lin);
    }
};

// Check all witness rows independently of proof layout limits. The field
// challenges here are local diagnostics, never proof transcript challenges.
inline void checkWitnessTables(const OsakaVk &vk, const PublicStatement96 &pub,
                               const array<TableRowBuffer, OsakaVk::NUM_TABLES> &rows) {
    Hash seed("osaka/check-witness");
    seed.bytes(&pub, sizeof(pub));
    Sample rnd(seed);
    const Fp3 gamma = rnd.field(), zeta = rnd.field(), polyPoint = rnd.field();
    array<Fp3,29> totals{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        const auto &tbl = vk.tables[t];
        const auto &rb = rows[t];
        const size_t n = std::bit_ceil(std::max<size_t>(K_COLS, rb.numRows));
        // All fully padded packs have identical public and hint inputs.
        const size_t packs = std::min(n / 64, (std::max<size_t>(t == 1 ? 256 : 1, rb.numRows) + 63) / 64 + 1);
        const PortWeights weights(tbl, gamma, polyPoint);
        vector<array<Fp3, 29>> partial(packs);
        visitConePacks(vk, pub, t, rb, packs, true,
            [&](size_t pack, const auto &pub64, const auto &w, const auto &) {
                auto read = [&](u32 id) -> u64 {
                    if (id <= 1) return id ? ~0ULL : 0ULL;
                    return id < tbl.wbase ? pub64[id - 2] : w[id - tbl.wbase];
                };
                Fp3 a[64], b[64], c[64];
                for (size_t p = 0; p < weights.bus.size(); ++p) {
                    weights.evalBus(p, read, zeta, a, b, c);
                    auto &v = partial[pack][tbl.busPorts[p].busTag];
                    for (Fp3 x : c) v = v + x;
                }
                for (size_t p = 0; p < weights.poly.size(); ++p) {
                    weights.evalPoly(p, read, a, b, c);
                    for (int i = 0; i < 64; ++i)
                        if (!(a[i] * b[i] == c[i]))
                            throw std::runtime_error("polynomial residual in " + tbl.name +
                                                     " instance " + std::to_string(pack * 64 + i));
                }
            });
        for (size_t i = 0; i < packs; ++i)
            for (int ch = 1; ch <= 28; ++ch)
                totals[ch] = totals[ch] + partial[i][ch].scaleInt(i+1 == packs ? int(n/64-i) : 1);
        fprintf(stderr, "TABLE_OK %s rows=%zu padded=%zu\n", tbl.name.c_str(), rb.numRows, n);
    }
    for (int ch = 1; ch <= 28; ++ch)
        require(totals[ch].isZero(), "unbalanced LogUp channel " + std::to_string(ch));
}

struct AdversarialFaultConfig {
    string mode;
};

struct ProverStageTimings {
    double traceEvalMs = 0;
    double commitU1Ms = 0;
    double logupPolyScMs = 0;
    double projGramYeU2Ms = 0;
    double foldLeafScMs = 0;
    double blockScMs = 0, sharedFoldMs = 0;
    double outerCascadeMs = 0;
    double totalProveMs = 0;
};

inline void initOsakaMetal(const OsakaVk &vk) {
#ifdef SPLIFF_ENABLE_METAL
    string shaderPath;
    if (const char *envP = std::getenv("SPLIFF_METAL_SHADER"); envP && std::filesystem::exists(envP)) {
        shaderPath = envP;
    } else {
        const std::filesystem::path cands[] = {
            vk.vkDir / "../../../prover/libspliff/kernels.metal",
            vk.vkDir / "../../prover/libspliff/kernels.metal",
            "prover/libspliff/kernels.metal",
            "../../prover/libspliff/kernels.metal",
            "../../../prover/libspliff/kernels.metal"};
        for (const auto &cp : cands) {
            if (std::filesystem::exists(cp)) {
                shaderPath = cp.string();
                break;
            }
        }
    }
    require(!shaderPath.empty(), "cannot locate prover/libspliff/kernels.metal");
    spliff::metal_ctx().init(shaderPath.c_str());
#else
    (void)vk;
    throw std::runtime_error("Metal unavailable");
#endif
}

inline vector<u8> proveOsakaTables(const OsakaVk &vk, const PublicStatement96 &pub,
                                   array<TableRowBuffer, OsakaVk::NUM_TABLES> &rowBufs,
                                   const AdversarialFaultConfig &fault = {},
                                   bool useMetal = true,
                                   ProverStageTimings *tmOut = nullptr, bool useBlas = false,
                                   const string &imagePath = {}, bool consumeRows = false) {
    double tAll0 = nowMs(), tLap = tAll0;
    auto lap = [&](const char *stage, double &acc) {
        double now = nowMs();
        fprintf(stderr,"STAGE_MS %s=%.3f elapsed_ms=%.3f\n",stage,now-tLap,now-tAll0);
        acc += now - tLap;
        tLap = now;
    };
    ProverStageTimings tm{};

    OsakaZkProof proof;
    const bool checkHonestCone = fault.mode.empty();

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        size_t needRows = std::max<size_t>(t == 1 ? 256 : 1, rowBufs[t].numRows);
        size_t needLanes = (needRows + K_COLS - 1) / K_COLS;
        int b = 0;
        while ((size_t(1) << b) < needLanes)
            b++;
        require(b <= 16, "table exceeded max 2^16 lanes/col");
        proof.log2Lanes[t] = u8(b);
    }

    if (useMetal) initOsakaMetal(vk);
    const bool cpuMode = !useMetal;
#ifdef __APPLE__
    constexpr bool nativeFold = false;
#else
    constexpr bool nativeFold = true;
#endif
    auto commitDigits = [&](const StreamKey36 &key, const i8 *w, int m, int r, int k,
                            vector<u64> &out) {
        if (useBlas && m >= 32)
            commitBlas36(key, w, m, r, k, out);
        else
            key.commit_cols_fast_slots(w, size_t(m)*r*64, m, r, k, out);
    };

    int bpDepth = 0, leafDepth = 0, nPortEvals = 0;
    OsakaZkProof::computeExpectedDepths(vk, proof.log2Lanes, bpDepth, leafDepth, nPortEvals);
    require(bpDepth <= PlanarOsakaLibraLayout::MAX_BP_VARS &&
            leafDepth <= PlanarOsakaLibraLayout::MAX_LF_VARS,"sumcheck exceeds mask bank");

    PlanarOsakaHop0Layout h0;
    h0.init(vk, proof.log2Lanes);
    OuterCascadeSpec spec;
    spec.init(h0);
    // Report the compact post-slot dimension for each folded table.
    const size_t slots = size_t((h0.H0_R_COL+7)/8) * h0.m0_total_cols;
    const size_t slotBytes = slots * sizeof(K0_36);
    fprintf(stderr, "LAYOUT blocks=%d gram_epochs=%d hop0_cols=%d folded_slot_array_bytes=%zu "
                    "terminal_coords=%d\n", h0.totalBlocks, h0.totalEpochs,
                    h0.m0_total_cols, slotBytes, spec.r_leaf*64);
#if defined(__APPLE__)
    u64 physical = 0;
    size_t length = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &length, nullptr, 0) == 0)
        require(slotBytes <= physical/2,"Hop-0 folded tables exceed physical memory");
#endif
    OuterPublicKeys pk(spec.steps.size());
    BlockCombineWeights blkW;

    const auto &b4Key = publicB4Key(useMetal);
    spliff::SharedBlockBin1 bin1Key(useMetal);

    Digest zkSeed = osUrandom32();
    const auto &ring = ring36();
    const int dpc0 = PlanarOsakaHop0Layout::H0_DPC;
    const OuterStepSpec &s0 = spec.steps[0];

    // Bind the two cubic, one quadratic and all outer masks before seed_J.
    LibraCubicMaskFp3 libra1;
    libra1.sampleRandom(bpDepth, zkSeed, "osaka/libra1_cubic/v2");
    LibraCubicMaskFp3 libra2;
    libra2.sampleRandom(leafDepth, zkSeed, "osaka/libra2_cubic/v4");

    LibraMaskFp3 blockMask;
    blockMask.sampleRandom(h0.blockDepth(),zkSeed,"osaka/libra_block/v6");
    vector<LibraMaskK0> librasK0(spec.steps.size());
    for (size_t st = 0; st < spec.steps.size(); st++) {
        const auto &sp = spec.steps[st];
        int nv = 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                 int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
        require(nv <= PlanarOsakaLibraLayout::MAX_K0_VARS, "outer hop nVars exceeded MAX_K0_VARS");
        librasK0[st] = LibraMaskK0(nv, zkSeed, int(100 + st));
    }

    using Bank = PlanarOsakaLibraLayout;
    array<i8,64> otpU2Poly{};
    vector<i8> latePlanar(size_t(Bank::U_LATE_RINGS)*64);
    vector<i8> ulibraPlanar(size_t(PlanarOsakaLibraLayout::U_LIBRA_RINGS) * 64, 0);
    {
        vector<i64> l1Limbs(PlanarOsakaLibraLayout::R_LIBRA1 / 5 * 64, 0LL);
        for (int k = 0; k < bpDepth; k++)
            for (int d = 0; d < 4; d++)
                split_fp3_6limbs(libra1.coeffs[k][d], &l1Limbs[(k * 4 + d) * 6]);
        for (int blk = 0; blk < PlanarOsakaLibraLayout::R_LIBRA1 / 5; blk++)
            pack_ring_planar_i64(&l1Limbs[blk * 64], 5, &ulibraPlanar[size_t(blk * 5) * 64]);

        vector<i64> l2Limbs(PlanarOsakaLibraLayout::R_LIBRA2 / 5 * 64, 0LL);
        for (int k = 0; k < leafDepth; k++)
            for (int d = 0; d < 4; d++)
                split_fp3_6limbs(libra2.coeffs[k][d], &l2Limbs[(k * 4 + d) * 6]);
        for (int blk = 0; blk < PlanarOsakaLibraLayout::R_LIBRA2 / 5; blk++)
            pack_ring_planar_i64(
                &l2Limbs[blk * 64], 5,
                &ulibraPlanar[size_t(PlanarOsakaLibraLayout::OFF_LIBRA2 + blk * 5) * 64]);

        vector<i64> limbs(PlanarOsakaLibraLayout::R_BLOCK/5*64);
        for (int k = 0; k < blockMask.depth; ++k)
            for (int d = 0; d < 3; ++d)
                split_fp3_6limbs(blockMask.coeffs[k][d],limbs.data()+(k*3+d)*6);
        for (int g = 0; g < PlanarOsakaLibraLayout::R_BLOCK/5; ++g)
            pack_ring_planar_i64(limbs.data()+64*g,5,
                ulibraPlanar.data()+size_t(PlanarOsakaLibraLayout::OFF_BLOCK+g*5)*64);

        for (size_t st = 0; st < spec.steps.size(); st++) {
            vector<u64> slotBuf(64 * 8, 0ULL);
            for (int v = 0; v < librasK0[st].n_vars; v++) {
                std::copy_n(librasK0[st].coeffs[v][1].c.data(), 8, &slotBuf[(2 * v) * 8]);
                std::copy_n(librasK0[st].coeffs[v][2].c.data(), 8, &slotBuf[(2 * v + 1) * 8]);
            }
            int groups = Bank::GROUPS[st];
            require(librasK0[st].n_vars<=4*groups,"mask bank capacity");
            auto &dest = st < Bank::EARLY ? ulibraPlanar : latePlanar;
            int start = Bank::maskStart(int(st));
            for (int g = 0; g < groups; ++g)
                pack_ring_planar_u36_slots(slotBuf.data()+g*64,dest.data()+size_t(start+g*6)*64);
        }

        Hash hUl("osaka/ulibra_lhl_blind/v2");
        hUl.bytes(zkSeed.data(), 32);
        Sample sUl(hUl);
        sUl.sampleSmallMatrix(&ulibraPlanar[size_t(PlanarOsakaLibraLayout::OFF_BLIND) * 64],
                              PlanarOsakaLibraLayout::R_BLIND * 64, 42);

        sUl.sampleSmallMatrix(otpU2Poly.data(),64,42);
        for (int i = 0; i < 64; ++i)
            ulibraPlanar[size_t(Bank::U_LIBRA_RINGS-2)*64+i] = -otpU2Poly[i];
        i8 otp[8];
        sUl.sampleSmallMatrix(otp,8,42);
        for (int i = 0; i < 8; ++i) ulibraPlanar[size_t(Bank::U_LIBRA_RINGS-1)*64+8*i] = otp[i];
        sUl.sampleSmallMatrix(latePlanar.data()+size_t(Bank::U_LATE_RINGS-Bank::R_BLIND)*64,
                              Bank::R_BLIND*64,42);
        vector<u64> ulVec;
        pk.root_uquo.commit_cols_fast_slots(latePlanar.data(),latePlanar.size(),1,
                                             Bank::U_LATE_RINGS,6,ulVec);
        std::copy_n(ulVec.begin(),6*64,proof.u_quo.begin());
        pk.root_ulibra.commit_cols_fast_slots(
            ulibraPlanar.data(), ulibraPlanar.size(), 1, PlanarOsakaLibraLayout::U_LIBRA_RINGS, 8,
            ulVec);
        std::copy_n(ulVec.begin(), 8 * 64, proof.u_libra.begin());
    }

    // Scatter 64-lane cone packs into private epoch storage.
    struct EvalTableData {
        int bL = 0, lanes = 0, mRows = 0, nBlks = 0, mPadded = 0;
        PackedEpochs wBits, vBits;
        vector<i64> yAggCols;   // [K_COLS * BIN1_ROWS] aggregated exact-integer Bin1 projections
        vector<u32> gramMat;    // Upper triangles in epoch order
        array<Fp3, K_COLS> yEvalBp{};
    };
    array<EvalTableData, OsakaVk::NUM_TABLES> tData;

    size_t cacheLeft = proverCacheBytes();
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        auto &td = tData[t];
        td.bL = int(proof.log2Lanes[t]);
        td.lanes = 1 << td.bL;
        require(size_t(tbl.n)*td.lanes <= INT_MAX-H_BLK, "prover table row range");
        td.mRows = int(tbl.n) * td.lanes;
        td.nBlks = h0.nBlks[t];
        td.mPadded = td.nBlks * H_BLK;
        const size_t packs = size_t(K_COLS)*td.lanes/64;
        const size_t bytes = size_t(td.mPadded)*K_COLS/8*2;
        if (bytes > cacheLeft) {
            for (auto *plane : {&td.wBits,&td.vBits}) {
                plane->blocks = td.nBlks;
                plane->rebuild = [&,t,packs,isW=plane==&td.wBits](int b,int n,u32 *dst) {
                    int lanes = tData[t].lanes;
                    size_t first = b*(H_BLK/lanes), pitch = n*(H_BLK/32);
                    size_t len = std::min<size_t>(vk.tables[t].n-first,n*(H_BLK/lanes));
                    vector<u32> other(K_COLS*pitch);
                    visitConePacks(vk,pub,t,rowBufs[t],packs,false,
                        [&](size_t pack,const auto &,const auto &w,const auto &v) {
                            scatterPack64({w.data()+first,len},{v.data()+first,len},lanes,
                                pack*64,pitch,isW ? dst : other.data(),isW ? other.data() : dst);
                        });
                };
            }
            continue;
        }
        cacheLeft -= bytes;
        td.wBits.allocate(td.nBlks,useMetal && !useBlas);
        td.vBits.allocate(td.nBlks,useMetal);
        // A pack owns all the words it touches. Only sub-word lanes and
        // the last partial block need pre-zeroing.
        const size_t wires = GramEpoch::ROWS/td.lanes;
        for (auto *plane : {&td.wBits,&td.vBits})
            for (auto &buf : plane->tiles)
                if (td.lanes < 64 || (&buf == &plane->tiles.back() && td.mRows != td.mPadded))
                    std::fill_n(buf.p,buf.n,0u);
        visitConePacks(vk,pub,t,rowBufs[t],packs,false,
            [&](size_t pack,const auto &,const auto &w,const auto &v) {
                for (size_t first = 0; first < tbl.n; first += wires) {
                    size_t e = first/wires, len = std::min(wires,tbl.n-first);
                    auto &wb = td.wBits.tiles[e];
                    scatterPack64({w.data()+first,len},{v.data()+first,len},td.lanes,
                                  pack*64,wb.n/K_COLS,wb.p,td.vBits.tiles[e].p);
                }
            });
    }
    lap("traceEval",tm.traceEvalMs);

    // Use a common column map but bind each ordered root at the stage
    // when its contents first become available.
    auto commitMetadata = [&](const i8 *data, int cols, const StreamKey36 &root,
                              const char *domain, array<u64,6*64> &out) {
        vector<u64> tags;
        commitDigits(pk.col_u2,data,cols,s0.r_col,8,tags);
        int rings = cols*8*6 + 6;
        vector<i8> top(size_t(rings)*64);
        for (int i = 0; i < cols*8; ++i)
            pack_ring_planar_u36_slots(tags.data()+i*64,top.data()+i*6*64);
        Hash h(domain);
        h.put(zkSeed);
        Sample(h).sampleSmallMatrix(top.data()+(rings-6)*64,6*64,42);
        commitDigits(root,top.data(),1,rings,6,tags);
        std::copy_n(tags.begin(),out.size(),out.begin());
        return top;
    };
    vector<i8> imgDigits(size_t(h0.imgCols)*s0.r_col*64), u1RootIn;
    ImageReader prepared(imagePath,pub,h0.totalBlocks);
    // Keep exactly the original digits and blinds through the late opening.
    // Uncached images are deterministic given the per-proof seed and index.
    struct SavedImage { vector<i8> digits; vector<i32> blinds; };
    vector<SavedImage> saved(prepared.in.is_open() ? 0 :
        std::min<size_t>(h0.totalBlocks,cacheLeft/ImageReader::stride));
    fprintf(stderr,"CACHED_IMAGES %zu/%d\n",saved.size(),h0.totalBlocks);
    {
        BlockImage image(useMetal);
        vector<u64> tag;
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            const auto &td = tData[t];
            auto commit = [&](int start, int count, const u32 *bits) {
                for (int b = 0; b < count; ++b) {
                    int global = h0.blkOff[t]+start+b;
                    if (!bits) prepared.readTag(global,tag);
                    else {
                        image.buildAndTag(b4Key,bits,count,b,global,zkSeed,useMetal,pk.col_u1,tag);
                        if (size_t(global) < saved.size())
                            saved[global] = {image.digits,image.blinds};
                    }
                    for (int k = 0; k < h0.U1_RANK; ++k) {
                        int r = h0.u1Tag(global,k);
                        pack_ring_planar_u36_slots(tag.data()+k*64,
                            imgDigits.data()+size_t(r+r/dpc0)*64);
                    }
                }
            };
            if (prepared.in.is_open()) commit(0,td.nBlks,nullptr);
            else td.wBits.visit([&](int start,int n,auto &buf) { commit(start,n,buf.p); });
        }
        Hash hide("osaka/img_cols/v6");
        hide.put(zkSeed);
        Sample sample(hide);
        for (int c = 0; c < h0.imgCols; ++c)
            sample.sampleSmallMatrix(imgDigits.data()+(size_t(c)*s0.r_col+dpc0)*64,64,42);
        u1RootIn = commitMetadata(imgDigits.data(),h0.imgCols,pk.root_u1,
                                  "osaka/img_root/v6",proof.u1_pre_j);
    }
    lap("commitU1",tm.commitU1Ms);

    // 4. Transcript Round 1 -> `seedJ`, `SharedBlockBin1(R = 256)` expansion, and Stage-1A LogUp + PolyCarry Sumcheck!
    Hash tr(TRANSCRIPT_DOMAIN);
    tr.bytes(&pub, sizeof(pub));
    tr.bytes(proof.log2Lanes.data(), proof.log2Lanes.size());
    tr.bytes(proof.u1_pre_j.data(), sizeof(proof.u1_pre_j));
    tr.bytes(proof.u_libra.data(), sizeof(proof.u_libra));
    tr.put(proof.u_quo);

    Digest seedJ{};
    {
        Hash hj = tr;
        hj.bytes("seed_J", 7);
        seedJ = hj.digest();
        tr.bytes(seedJ.data(), 32);
    }
    spliff::Hash jSeedHash("osaka/shared_bin1_256/v2");
    jSeedHash.bytes(seedJ.data(), 32);
    bin1Key.expand(jSeedHash);
    blkW.initPostJ(seedJ, h0);

    Fp3 gammaBus = squeezeFp3(tr, "gamma_bus");
    Fp3 zetaBus = squeezeFp3(tr, "zeta_bus");
    Fp3 zetaPoly = squeezeFp3(tr, "zeta_poly");

    const int portBits = OsakaZkProof::portBits(vk);
    const int instDepth = bpDepth-portBits;
    vector<Fp3> tauBp(instDepth);
    for (int k = 0; k < instDepth; k++)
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

    // Evaluate bounded instance panels directly from the bit-sliced cone.
    struct PortMleSet {
        vector<Fp3> h, tup, mult;
    };
    struct PolyMleSet {
        vector<Fp3> a, b, lin;
    };
    array<vector<PortMleSet>, OsakaVk::NUM_TABLES> portMles;
    array<vector<PolyMleSet>, OsakaVk::NUM_TABLES> polyMles;
    array<Fp3, 29> channelSums{};

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        const auto &td = tData[t];
        const size_t nInst = size_t(K_COLS) * td.lanes;
        const size_t nPacks64 = std::max<size_t>(1, (nInst + 63) / 64);
        portMles[t].resize(tbl.busPorts.size());
        polyMles[t].resize(tbl.polyPorts.size());

        for (auto &pm : portMles[t]) {
            pm.h.resize(nInst);
            pm.tup.resize(nInst);
            pm.mult.resize(nInst);
        }
        for (auto &poly : polyMles[t]) {
            poly.a.resize(nInst);
            poly.b.resize(nInst);
            poly.lin.resize(nInst);
        }
        const PortWeights weights(tbl, gammaBus, zetaPoly);
        constexpr size_t panel = 32768;
        for (size_t off = 0; off < nInst; off += panel) {
            size_t n = std::min(nInst-off,panel);

            visitConePacks(vk,pub,t,rowBufs[t],nPacks64,false,
                [&](size_t pack,const auto &pub64,const auto &w,const auto &) {
                    auto read = [&](u32 id) -> u64 {
                        if (id <= 1) return id ? ~0ULL : 0ULL;
                        return id < tbl.wbase ? pub64[id-2] : w[id-tbl.wbase];
                    };
                    size_t base = pack*64;
                    for (size_t p = 0; p < weights.bus.size(); ++p) {
                        auto &pm = portMles[t][p];
                        weights.evalBus(p,read,zetaBus,&pm.tup[base],&pm.mult[base],&pm.h[base]);
                    }
                    for (size_t q = 0; q < weights.poly.size(); ++q) {
                        auto &pm = polyMles[t][q];
                        weights.evalPoly(q,read,&pm.a[base],&pm.b[base],&pm.lin[base]);
                    }
                },off/64,n/64);
            for (size_t p = 0; p < weights.bus.size(); ++p) {
                auto &pm = portMles[t][p];
                Fp3 *src = pm.h.data()+off;
                auto &sum = channelSums[tbl.busPorts[p].busTag];
                for (size_t i = 0; i < n; ++i) sum = sum+src[i];
            }
        }
        if (consumeRows && !td.wBits.rebuild) rowBufs[t] = {};
    }

    if (checkHonestCone) {
        for (int ch = 1; ch <= 28; ch++)
            require(channelSums[ch].isZero(),
                    "Honest prover LogUp BusChannel " + std::to_string(ch) +
                        " failed multiset balance!");
    }

    auto eqTauTable = buildEqTable(tauBp.data(), instDepth);
    Fp3 unmaskedBpSum = Fp3::zero();
    for (int c = 1; c <= 28; c++)
        unmaskedBpSum = unmaskedBpSum + alphaCh[c] * channelSums[c];
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        size_t nInst = size_t(K_COLS) * tData[t].lanes;
        for (size_t q = 0; q < vk.tables[t].polyPorts.size(); q++) {
            Fp3 ps = Fp3::zero();
            for (size_t i = 0; i < nInst; i++)
                ps = ps + eqTauTable[i] *
                              (polyMles[t][q].a[i] * polyMles[t][q].b[i] - polyMles[t][q].lin[i]);
            unmaskedBpSum = unmaskedBpSum + muPoly[t][q] * ps;
        }
    }
    if (checkHonestCone)
        require(unmaskedBpSum.isZero(), "Honest prover PolyCarry residual nonzero!");

    proof.bpMaskedClaim = unmaskedBpSum + lambdaBp * libra1.hypercubeSum();
    tr.put(proof.bpMaskedClaim);

    // Reduce instances before the port dimension.
    vector<Fp3> foldScratch;
    proof.bpRounds.resize(bpDepth);
    vector<Fp3> rBp;
    rBp.reserve(bpDepth);
    size_t curTauLen = size_t(1) << instDepth;
    array<Fp3, OsakaVk::NUM_TABLES> topFoldScale;
    topFoldScale.fill(Fp3::one());

    for (int k = 0; k < instDepth; k++) {
        size_t halfTau = curTauLen >> 1;
        CubicRound acc{};

        auto addCubicProd = [](CubicRound &dst, Fp3 e0, Fp3 dE, Fp3 a0, Fp3 dA, Fp3 b0, Fp3 dB,
                               Fp3 weight) {
            Fp3 q0 = a0 * b0;
            Fp3 q1 = a0 * dB + dA * b0;
            Fp3 q2 = dA * dB;
            dst.c0 = dst.c0 + weight * (e0 * q0);
            dst.c1 = dst.c1 + weight * (e0 * q1 + dE * q0);
            dst.c2 = dst.c2 + weight * (e0 * q2 + dE * q1);
            dst.c3 = dst.c3 + weight * (dE * q2);
        };
        auto addQuadProd = [](CubicRound &dst, Fp3 a0, Fp3 dA, Fp3 b0, Fp3 dB, Fp3 weight) {
            dst.c0 = dst.c0 + weight * (a0 * b0);
            dst.c1 = dst.c1 + weight * (a0 * dB + dA * b0);
            dst.c2 = dst.c2 + weight * (dA * dB);
        };

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            size_t tLen = portMles[t].empty() ? polyMles[t][0].a.size() : portMles[t][0].h.size();
            if (tLen > 1) {
                size_t halfT = tLen >> 1;
                int nt = (halfT >= 2048) ? 12 : 1;
                vector<CubicRound> parts(nt);
                for (size_t p = 0; p < vk.tables[t].busPorts.size(); ++p) {
                    auto &pm = portMles[t][p];
#ifdef OSAKA_CUDA
                    if (halfT >= 32768) {
                        vector<CubicRound> partial(1024);
                        spliff::cudaCheck(osakaBus(pm.h.data(),pm.tup.data(),
                            pm.mult.data(),eqTauTable.data(),int(halfT),&zetaBus,
                            &alphaCh[vk.tables[t].busPorts[p].busTag],&etaPort[t][p],partial.data()));
                        for (auto &s : partial) {
                            parts[0].c0 = parts[0].c0+s.c0;
                            parts[0].c1 = parts[0].c1+s.c1;
                            parts[0].c2 = parts[0].c2+s.c2;
                            parts[0].c3 = parts[0].c3+s.c3;
                        }
                    } else
#endif
                    par(nt,[&](int tid) {
                        size_t b0 = halfT*tid/nt, b1 = halfT*(tid+1)/nt;
                        auto &loc = parts[tid];
                        Fp3 wCh = alphaCh[vk.tables[t].busPorts[p].busTag];
                        Fp3 wEta = etaPort[t][p];
                        for (size_t j = b0; j < b1; j++) {
                            Fp3 h0v = pm.h[2 * j], dH = pm.h[2 * j + 1] - h0v;
                            loc.c0 = loc.c0 + wCh * h0v;
                            loc.c1 = loc.c1 + wCh * dH;

                            Fp3 e0 = eqTauTable[2 * j], dE = eqTauTable[2 * j + 1] - e0;
                            Fp3 den0 = zetaBus - pm.tup[2 * j];
                            Fp3 den1 = zetaBus - pm.tup[2 * j + 1];
                            addCubicProd(loc, e0, dE, h0v, dH, den0, den1 - den0, wEta);

                            Fp3 m0 = pm.mult[2 * j], dM = pm.mult[2 * j + 1] - m0;
                            addQuadProd(loc, e0, dE, m0, dM, -wEta);
                        }
                    });
                }
                par(nt,[&](int tid) {
                    size_t b0 = halfT*tid/nt, b1 = halfT*(tid+1)/nt;
                    auto &loc = parts[tid];
                    for (size_t q = 0; q < vk.tables[t].polyPorts.size(); q++) {
                        const auto &qm = polyMles[t][q];
                        Fp3 wMu = muPoly[t][q];
                        for (size_t j = b0; j < b1; j++) {
                            Fp3 e0 = eqTauTable[2 * j], dE = eqTauTable[2 * j + 1] - e0;
                            Fp3 a0 = qm.a[2 * j], dA = qm.a[2 * j + 1] - a0;
                            Fp3 b0v = qm.b[2 * j], dB = qm.b[2 * j + 1] - b0v;
                            addCubicProd(loc, e0, dE, a0, dA, b0v, dB, wMu);

                            Fp3 l0 = qm.lin[2 * j], dL = qm.lin[2 * j + 1] - l0;
                            addQuadProd(loc, e0, dE, l0, dL, -wMu);
                        }
                    }
                });
                for (const auto &pt : parts) {
                    acc.c0 = acc.c0 + pt.c0;
                    acc.c1 = acc.c1 + pt.c1;
                    acc.c2 = acc.c2 + pt.c2;
                    acc.c3 = acc.c3 + pt.c3;
                }
            } else {
                // Table `t` is already reduced to 1 point (`X_k = 0` active, `X_k = 1` zero on `h, tup, mult, a, b, lin` AND `topMask`!):
                // Note `eqTau` still sums over remaining suffix bits `j = 0 .. halfTau - 1`; since all table arrays
                // vanish for `j > 0`, ONLY `j = 0` (`X_k = 0` -> `eqTauTable[0]`, `X_k = 1` -> `eqTauTable[1]`) contributes,
                // and at `X_k = 1` the table terms are all `0`, so `(1 - X_k)^2` or `(1 - X_k)^3` multiplies `eqTau(X_k)`!
                Fp3 e0 = eqTauTable[0], dE = eqTauTable[1] - e0;
                Fp3 tm0 = topFoldScale[t], dTm = -tm0;
                for (size_t p = 0; p < vk.tables[t].busPorts.size(); p++) {
                    const auto &pm = portMles[t][p];
                    Fp3 wCh = alphaCh[vk.tables[t].busPorts[p].busTag];
                    Fp3 wEta = etaPort[t][p];
                    Fp3 h0v = pm.h[0], dH = -h0v;
                    addQuadProd(acc, h0v, dH, tm0, dTm, wCh);
                    Fp3 den0 = tm0 * zetaBus - pm.tup[0];
                    addCubicProd(acc, e0, dE, h0v, dH, den0, -den0, wEta);
                    Fp3 m0 = pm.mult[0], dM = -m0;
                    addQuadProd(acc, e0, dE, m0, dM, -wEta);
                }
                for (size_t q = 0; q < vk.tables[t].polyPorts.size(); q++) {
                    const auto &qm = polyMles[t][q];
                    Fp3 wMu = muPoly[t][q];
                    Fp3 a0 = qm.a[0], b0v = qm.b[0], l0 = qm.lin[0];
                    addCubicProd(acc, e0, dE, a0, -a0, b0v, -b0v, wMu);
                    addCubicProd(acc, e0, dE, tm0, dTm, l0, -l0, -wMu);
                }
            }
        }

        CubicRound libR = libra1.roundPoly(k, rBp);
        acc.c0 = acc.c0 + lambdaBp * libR.c0;
        acc.c1 = acc.c1 + lambdaBp * libR.c1;
        acc.c2 = acc.c2 + lambdaBp * libR.c2;
        acc.c3 = acc.c3 + lambdaBp * libR.c3;

        proof.bpRounds[k] = acc;
        tr.put(acc.c0);
        tr.put(acc.c2);
        tr.put(acc.c3);
        Fp3 rk = squeezeFp3(tr, "r_bp");
        rBp.push_back(rk);

        foldPairs(eqTauTable, rk, foldScratch);
        curTauLen = halfTau;
        auto foldVec = [&](vector<Fp3> &v) { foldPairs(v, rk, foldScratch); };
        Fp3 oneMinusRk = Fp3::one() - rk;
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            size_t tLen = portMles[t].empty() ? polyMles[t][0].a.size() : portMles[t][0].h.size();
            if (tLen > 1) {
                for (auto &pm : portMles[t]) {
                    for (auto *plane : {&pm.h,&pm.tup,&pm.mult}) {
                        foldVec(*plane);
                    }
                }
                for (auto &qm : polyMles[t]) {
                    foldVec(qm.a);
                    foldVec(qm.b);
                    foldVec(qm.lin);
                }
            } else {
                topFoldScale[t] = topFoldScale[t] * oneMinusRk;
                for (auto &pm : portMles[t]) {
                    pm.h[0] = pm.h[0] * oneMinusRk;
                    pm.tup[0] = pm.tup[0] * oneMinusRk;
                    pm.mult[0] = pm.mult[0] * oneMinusRk;
                }
                for (auto &qm : polyMles[t]) {
                    qm.a[0] = qm.a[0] * oneMinusRk;
                    qm.b[0] = qm.b[0] * oneMinusRk;
                    qm.lin[0] = qm.lin[0] * oneMinusRk;
                }
            }
        }
    }

    // Append a port dimension to the same masked sumcheck. Per table
    // reduce H[p] * (top*(alpha[ch]+eqTau*eta[p]*zeta)-eqTau*eta[p]*T[p])
    // - eqTau*eta[p]*M[p]. Polynomial residuals occupy only port zero.
    struct BusPoint { Fp3 h, tuple, mult, constant; };
    TableArray<vector<BusPoint>> bus;
    Fp3 polyResidual{};
    const Fp3 eqTau = eqTauTable[0];
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        bus[t].resize(size_t(1)<<portBits);
        for (size_t p = 0; p < portMles[t].size(); ++p) {
            const auto &v = portMles[t][p];
            auto ch = vk.tables[t].busPorts[p].busTag;
            Fp3 eta = etaPort[t][p];
            bus[t][p] = {v.h[0],eta*v.tup[0],eta*v.mult[0],
                         topFoldScale[t]*(alphaCh[ch]+eqTau*eta*zetaBus)};
        }
        for (size_t q = 0; q < polyMles[t].size(); ++q) {
            auto &v = polyMles[t][q];
            polyResidual = polyResidual+eqTau*muPoly[t][q]*
                (v.a[0]*v.b[0]-topFoldScale[t]*v.lin[0]);
        }
    }
    for (int k = instDepth; k < bpDepth; ++k) {
        CubicRound m = libra1.roundPoly(k,rBp);
        CubicRound msg{lambdaBp*m.c0+polyResidual,lambdaBp*m.c1-polyResidual,
                       lambdaBp*m.c2,lambdaBp*m.c3};
        for (auto &v : bus)
            for (size_t i = 0; i < v.size(); i += 2) {
                auto &a = v[i], &b = v[i+1];
                Fp3 y = a.constant-eqTau*a.tuple;
                Fp3 dy = b.constant-eqTau*b.tuple-y;
                Fp3 dh = b.h-a.h;
                msg.c0 = msg.c0+a.h*y-eqTau*a.mult;
                msg.c1 = msg.c1+dh*y+a.h*dy-eqTau*(b.mult-a.mult);
                msg.c2 = msg.c2+dh*dy;
            }
        proof.bpRounds[k] = msg;
        tr.put(msg.c0);
        tr.put(msg.c2);
        tr.put(msg.c3);
        Fp3 x = squeezeFp3(tr,"r_bp");
        rBp.push_back(x);
        polyResidual = polyResidual*(Fp3::one()-x);
        for (auto &v : bus) {
            for (size_t i = 0; i < v.size()/2; ++i) {
                auto fold = [&](Fp3 a,Fp3 b) { return a+x*(b-a); };
                auto a = v[2*i], b = v[2*i+1];
                v[i] = {fold(a.h,b.h),fold(a.tuple,b.tuple),fold(a.mult,b.mult),
                        fold(a.constant,b.constant)};
            }
            v.resize(v.size()/2);
        }
    }
    const auto eqPort = buildEqTable(rBp.data()+instDepth,portBits);
    proof.bpPortEvals.reserve(nPortEvals);
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &value = bus[t][0];
        proof.bpPortEvals.push_back(value.h);
        proof.bpPortEvals.push_back(value.tuple);
        proof.bpPortEvals.push_back(value.mult);
        for (const auto &qm : polyMles[t]) {
            proof.bpPortEvals.push_back(qm.a[0]);
            proof.bpPortEvals.push_back(qm.b[0]);
            proof.bpPortEvals.push_back(qm.lin[0]);
        }
    }
    proof.bpPortEvals.push_back(libra1.evalPoint(rBp));
    tr.bytes(proof.bpPortEvals.data(), proof.bpPortEvals.size() * sizeof(Fp3));

    vector<Fp3> chiAll(nPortEvals - 1);
    for (auto &c : chiAll)
        c = squeezeFp3(tr, "chi_bp");
    portMles = {};
    polyMles = {};
    vector<Fp3>().swap(eqTauTable);
    vector<Fp3>().swap(foldScratch);
    lap("logupPolySc",tm.logupPolyScMs);

    vector<i8> wHop0(size_t(s0.m_cols) * s0.r_col * 64, 0);
    {
        Hash hColBl("osaka/hop0_col_lhl_blind/v2");
        hColBl.bytes(zkSeed.data(), 32);
        Sample sCb(hColBl);
        for (int col = 0; col < s0.m_cols; col++)
            sCb.sampleSmallMatrix(&wHop0[(size_t(col) * s0.r_col + dpc0) * 64], 64, 42);
    }

    auto putHop0SectionRing = [&](int colBegin, int relRing, const i8 *ring64) {
        int col = colBegin + (relRing / dpc0);
        int rIn = relRing % dpc0;
        memcpy(&wHop0[(size_t(col) * s0.r_col + rIn) * 64], ring64, 64);
    };

    std::copy(imgDigits.begin(),imgDigits.end(),wHop0.data()+size_t(h0.imgBegin)*s0.r_col*64);
    vector<i8>().swap(imgDigits);
    for (int r = 0; r < h0.u1_root_in_rings; ++r)
        putHop0SectionRing(h0.aux_col_begin,h0.off_tu1_ring+r,u1RootIn.data()+size_t(r)*64);
    vector<i8>().swap(u1RootIn);

    // 5. Compute Certified `R = 256` Exact-Integer `SharedBlockBin1` Projections `Y`,
    //    `256 x 256` Popcount Gram Matrices `G`, and Fable §B.3 Evaluation Rows `Y_E` -> `u2_post_j`!
    array<vector<Fp3>, OsakaVk::NUM_TABLES> wBpWeights;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqLaneBp;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqColBp;
    array<Fp3, OsakaVk::NUM_TABLES> bpTopMask{};
    array<Fp3, OsakaVk::NUM_TABLES> targetWitnessBp{};
    size_t chiIdx = 0, peIdx2 = 0;

    vector<i64> yeAllLimbs(((OsakaVk::NUM_TABLES * K_COLS * 6 + 63) / 64) * 64, 0LL);

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        auto &td = tData[t];
        int bL = td.bL;
        bpTopMask[t] = topFoldScale[t];

        vector<Fp3> grad(tbl.totalWires(), Fp3::zero());
        Fp3 lhsClaimed = Fp3::zero();
        // At the port point the two linear quantities already contain
        // eta. Apply exactly those factors in the reverse cone as well.
        ++chiIdx;
        ++peIdx2;
        Fp3 cT = chiAll[chiIdx++], cM = chiAll[chiIdx++];
        Fp3 tV = proof.bpPortEvals[peIdx2++], mV = proof.bpPortEvals[peIdx2++];
        lhsClaimed = lhsClaimed+cT*tV+cM*mV;
        for (size_t p = 0; p < tbl.busPorts.size(); ++p) {
            Fp3 w = eqPort[p]*etaPort[t][p];
            seedBusPortWireGrad(tbl.busPorts[p],gammaBus,w*cT,w*cM,grad);
        }
        for (size_t q = 0; q < tbl.polyPorts.size(); q++) {
            Fp3 cA = chiAll[chiIdx++], cB = chiAll[chiIdx++], cL = chiAll[chiIdx++];
            Fp3 aV = proof.bpPortEvals[peIdx2++], bV = proof.bpPortEvals[peIdx2++],
                lV = proof.bpPortEvals[peIdx2++];
            lhsClaimed = lhsClaimed + cA * aV + cB * bV + cL * lV;
            seedPolyPortWireGrad(tbl.polyPorts[q], zetaPoly, cA, cB, cL, grad);
        }
        tbl.propagateAdjoint(grad);
        wBpWeights[t].assign(grad.begin() + tbl.wbase, grad.begin() + tbl.base);
        eqLaneBp[t] = buildEqTable(rBp.data(), bL);
        eqColBp[t] = buildEqTable(rBp.data() + bL, LOG2_K_COLS);

        Fp3 pubConst = grad[1] * bpTopMask[t];
        if (t == 0) {
            Fp3 eqZeroInst = bpTopMask[0];
            for (int k = 0; k < bL + LOG2_K_COLS; k++)
                eqZeroInst = eqZeroInst * (Fp3::one() - rBp[k]);
            Fp3 pDot = Fp3::zero();
            for (u32 j = 0; j < tbl.inputs; j++)
                if (getPublicStatementBit(pub, int(j)))
                    pDot = pDot + grad[2 + j];
            pubConst = pubConst + eqZeroInst * pDot;
        } else if (t == 1) {
            int lanes1 = 1 << bL;
            Fp3 accLut = Fp3::zero();
            for (int op = 0; op < 256; op++) {
                int col = op / lanes1, lane = op % lanes1;
                if (col >= K_COLS)
                    break;
                u64 bits50 = vk.packedOpcodeLutBits(op, true);
                Fp3 pDot = Fp3::zero();
                for (u32 j = 0; j < tbl.inputs; j++)
                    if ((bits50 >> j) & 1ULL)
                        pDot = pDot + grad[2 + j];
                accLut = accLut + (eqLaneBp[1][lane] * eqColBp[1][col]) * pDot;
            }
            pubConst = pubConst + bpTopMask[1] * accLut;
        }
        targetWitnessBp[t] = lhsClaimed - pubConst;

        td.yAggCols.assign(size_t(K_COLS)*BIN1_ROWS,0);
        td.wBits.visit([&](int start,int blocks,auto &bits) {
            int columns = K_COLS*blocks;
            spliff::SharedBuf<i32> y(size_t(columns)*BIN1_ROWS,useMetal && !useBlas);
            if (useBlas) projectBlas(bin1Key,bits.p,columns,y.p);
            else bin1Key.project_blocks(bits,columns,y,cpuMode);
            parChecked(K_COLS,[&](int c) {
                auto *dst = td.yAggCols.data()+size_t(c)*BIN1_ROWS;
                for (int b = 0; b < blocks; ++b) {
                    const i32 *src = y.p+size_t(c*blocks+b)*BIN1_ROWS;
                    i64 scale = blkW.wBlkY[t][start+b], sq = 0;
                    for (int r = 0; r < BIN1_ROWS; ++r) {
                        sq += i64(src[r])*src[r];
                        dst[r] += scale*src[r];
                    }
                    if (checkHonestCone) require(sq <= 1296LL*H_BLK,"Bin1 block L2 norm bound");
                }
                const u32 *w = bits.p+size_t(c)*blocks*(H_BLK/32);
                int first = start*(H_BLK/td.lanes);
                int end = std::min(int(tbl.n),first+blocks*(H_BLK/td.lanes));
                Fp3 ye{};
                for (int i = first; i < end; ++i) {
                    auto ww = wBpWeights[t][i];
                    if (ww.isZero()) continue;
                    Fp3 sum{};
                    size_t row = size_t(i-first)*td.lanes;
                    for (int l = 0; l < td.lanes; ++l)
                        if ((w[(row+l)/32] >> ((row+l)%32))&1) sum = sum+eqLaneBp[t][l];
                    ye = ye+ww*sum;
                }
                td.yEvalBp[c] = td.yEvalBp[c]+bpTopMask[t]*ye;
            });
        },useMetal && !useBlas);

        par(K_COLS, [&](int col) {
            split_fp3_6limbs(td.yEvalBp[col], &yeAllLimbs[(t*K_COLS+col)*6]);
            const i64 *dstY = td.yAggCols.data()+size_t(col)*BIN1_ROWS;
            int rel0 = h0.off_y_ring + ((t * K_COLS + col) * 4) * 5;
            for (int rg = 0; rg < 4; rg++) {
                i8 planes[5 * 64];
                pack_ring_planar_i64(&dstY[rg * 64], 5, planes);
                for (int l = 0; l < 5; l++)
                    putHop0SectionRing(h0.u2_col_begin, rel0 + rg * 5 + l, &planes[l * 64]);
            }
        });

        vector<i64>().swap(td.yAggCols);
        td.vBits.visit([&](int,int n,auto &bits) {
            auto triangle = computeGramEpochs(bits,n*H_BLK,useMetal);
            td.gramMat.insert(td.gramMat.end(),triangle.begin(),triangle.end());
        },useMetal);
        for (int e = 0; e < h0.nEpochs[t]; ++e) {
            for (int i = 0; i < GramEpoch::UPPER; i += 64) {
                i64 vals[64]{};
                const int count = std::min(64, GramEpoch::UPPER - i);
                std::copy_n(td.gramMat.data() + size_t(e) * GramEpoch::UPPER + i, count, vals);
                i8 planes[GramEpoch::PLANES * 64];
                pack_ring_planar_i64(vals, GramEpoch::PLANES, planes);
                int base = h0.gramRing(t, e) + (i / 64) * GramEpoch::PLANES;
                for (int l = 0; l < GramEpoch::PLANES; ++l)
                    putHop0SectionRing(h0.u2_col_begin, base + l, planes + l * 64);
            }
        }

    }

    for (int blk = 0; blk < h0.r_u2_ye / 5; blk++) {
        i8 planes[5 * 64];
        pack_ring_planar_i64(&yeAllLimbs[blk * 64], 5, planes);
        for (int l = 0; l < 5; l++)
            putHop0SectionRing(h0.u2_col_begin, h0.off_ye_ring + blk * 5 + l, &planes[l * 64]);
    }
    // The early mask bank contains the negative of this U2 pad.
    {
        Hash hOtp2("osaka/u2_otp_bridge/v2");
        hOtp2.bytes(zkSeed.data(), 32);
        Sample sOtp2(hOtp2);
        for (int r = 0; r < h0.r_u2_otp - 1; r++) {
            i8 tmp[64];
            sOtp2.sampleSmallMatrix(tmp, 64, 42);
            putHop0SectionRing(h0.u2_col_begin, h0.off_otp_ring + r, tmp);
        }
        putHop0SectionRing(h0.u2_col_begin, h0.off_otp_ring + h0.r_u2_otp - 1, otpU2Poly.data());
    }

    auto bindMetadata = [&](int begin, int cols, int offset, const StreamKey36 &root,
                            const char *domain, array<u64,6*64> &out) {
        auto top = commitMetadata(wHop0.data()+size_t(begin)*s0.r_col*64,cols,root,domain,out);
        for (int r = 0; r < int(top.size()/64); ++r)
            putHop0SectionRing(h0.aux_col_begin,offset+r,top.data()+r*64);
    };
    bindMetadata(h0.u2_col_begin,h0.m_u2_cols,h0.off_tu2_ring,pk.root_u2,
                 "osaka/u2_root/v6",proof.u2_post_j);
    lap("projGramYeU2",tm.projGramYeU2Ms);

    // Evaluate the leaf before projecting the witness at the block point.
    tr.bytes(proof.u2_post_j.data(), sizeof(proof.u2_post_j));
    array<array<i8, K_COLS * T_FOLD>, OsakaVk::NUM_TABLES> alphaFold{};
    {
        Sample sAlpha(tr);
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
            sAlpha.sampleSmallMatrix(alphaFold[t].data(), K_COLS * T_FOLD, 127);
        tr.bytes(alphaFold.data(), sizeof(alphaFold));
    }

    array<array<Fp3, T_FOLD>, OsakaVk::NUM_TABLES> aLeaf{}, dLeaf{};
    array<Fp3, OsakaVk::NUM_TABLES> gammaLin{};
    GramSelectors rhoTable;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        for (int j = 0; j < T_FOLD; j++)
            aLeaf[t][j] = squeezeFp3(tr, "a_leaf");
        for (int j = 0; j < T_FOLD; j++)
            dLeaf[t][j] = squeezeFp3(tr, "d_leaf");
        gammaLin[t] = squeezeFp3(tr, "gamma_lin");
        rhoTable[t].sample(tr, h0.nEpochs[t]);
    }
    Fp3 lambdaLeaf = squeezeFp3(tr, "lambda_leaf");

    Fp3 trueGramSum{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        auto &td = tData[t];
        visitGramWeights(alphaFold[t], aLeaf[t], dLeaf[t], gammaLin[t], rhoTable[t],
                         h0.nEpochs[t], [&](int epoch, int idx, Fp3 w) {
            u32 g = td.gramMat[size_t(epoch) * GramEpoch::UPPER + idx];
            trueGramSum = trueGramSum + w * Fp3::fromU64(g);
        });
    }

    proof.leafMaskedClaim = trueGramSum + lambdaLeaf * libra2.hypercubeSum();
    tr.put(proof.leafMaskedClaim);

    TableArray<vector<Fp3>> leafU, leafW;
    GramPrefix prefix;
    int prefixBits = GramPrefix::BITS;
    for (const auto &td : tData)
        if (td.mRows <= GramPrefix::N/2) prefixBits = 0;
    const int groupSize = 1<<prefixBits;
    auto visitLeaf = [&](bool moments, const vector<Fp3> &point) {
        auto eq = buildEqTable(point.data(),int(point.size()));
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            auto &td = tData[t];
            size_t activeBox = size_t(1) << (td.bL+std::max(1,int(std::bit_width(vk.tables[t].n-1))));
            if (!moments) {
                leafU[t].resize(activeBox/groupSize);
                leafW[t].assign(activeBox/groupSize,-gammaLin[t]);
            }
            int tile = std::min(GramEpoch::ROWS,td.mPadded);
            spliff::SharedBuf<i32> z(size_t(tile)*T_FOLD,useMetal && !useBlas);
            td.vBits.visit([&](int first,int blocks,auto &bits) {
                int start = first*H_BLK, count = blocks*H_BLK;
                if (useBlas || nativeFold) {
                    foldBlas(bits.p,alphaFold[t].data(),count,z.p);
                } else {
                    spliff::Int8Folder folder(K_COLS,T_FOLD,count,useMetal);
                    std::copy_n(alphaFold[t].data(),K_COLS*T_FOLD,folder.alpha.p);
                    folder.fold_bits(bits,z,count,cpuMode);
                }
                if (t == 2 && start == 0) {
                    for (int j = 0; j < T_FOLD; ++j) {
                        if (fault.mode == "V6_minus_one") z[j] = -alphaFold[t][j];
                        if (fault.mode == "P1_B1_nonboolean") z[j] += 2*alphaFold[t][j];
                    }
                }
                constexpr int tasks = 16;
                array<GramPrefix,tasks> partial{};
                int groups = (std::min(count,td.mRows-start)+groupSize-1)/groupSize;
                par(tasks,[&](int task) {
                    for (int g = groups*task/tasks; g < groups*(task+1)/tasks; ++g) {
                        Fp3 u[GramPrefix::N], w[GramPrefix::N];
                        for (int i = 0; i < groupSize; ++i) {
                            const i32 *src = z.p+(g*groupSize+i)*T_FOLD;
                            DotFp3 da,dd;
                            for (int j = 0; j < T_FOLD; ++j) {
                                da.add(aLeaf[t][j],src[j]);
                                dd.add(dLeaf[t][j],src[j]);
                            }
                            u[i] = da.finish();
                            w[i] = dd.finish()-gammaLin[t];
                        }
                        if (moments) {
                            auto &m = partial[task].cross;
                            for (int i = 0; i < groupSize; ++i)
                                for (int l = 0; l < groupSize; ++l)
                                    m[i][l] = m[i][l]+u[i]*w[l];
                        } else {
                            int idx = start/groupSize+g;
                            leafU[t][idx] = BlockTranspose::dot(eq,{u,size_t(groupSize)});
                            leafW[t][idx] = BlockTranspose::dot(eq,{w,size_t(groupSize)});
                        }
                    }
                });
                if (moments)
                    for (const auto &p : partial)
                        for (int i = 0; i < groupSize; ++i)
                            for (int j = 0; j < groupSize; ++j)
                                prefix.cross[i][j] = prefix.cross[i][j]+p.cross[i][j]*
                                    rhoTable[t].weights[start/GramEpoch::ROWS];
            },useMetal && !useBlas);
            if (!moments) {
                td.vBits = {};
            }
        }
    };
    if (prefixBits) visitLeaf(true,{});

    proof.leafRounds.resize(leafDepth);
    vector<Fp3> rLeaf;
    rLeaf.reserve(leafDepth);
    GramSelectors selectors = rhoTable;
    Fp3 leafClaim = proof.leafMaskedClaim;
    for (int k = 0; k < leafDepth; ++k) {
        CubicRound mask = libra2.roundPoly(k, rLeaf);
        CubicRound msg{lambdaLeaf * mask.c0, lambdaLeaf * mask.c1,
                       lambdaLeaf * mask.c2, lambdaLeaf * mask.c3};
        if (k == prefixBits) visitLeaf(false,rLeaf);
        if (k < prefixBits) {
            auto p = prefix.round(k);
            msg.c0 = msg.c0+p.at0;
            msg.c1 = msg.c1+p.at1-p.at0-p.quad;
            msg.c2 = msg.c2+p.quad;
        } else for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            auto p = gramLeafRound(leafU[t],leafW[t],selectors[t],k);
            msg.c0 = msg.c0 + p.c0;
            msg.c1 = msg.c1 + p.c1;
            msg.c2 = msg.c2 + p.c2;
            msg.c3 = msg.c3 + p.c3;
        }
        if (checkHonestCone)
            require(msg.c0 + msg.eval(Fp3::one()) == leafClaim, "Gram sumcheck round");
        proof.leafRounds[k] = msg;
        tr.put(msg.c0);
        tr.put(msg.c2);
        tr.put(msg.c3);
        Fp3 rk = squeezeFp3(tr, "r_leaf");
        rLeaf.push_back(rk);
        leafClaim = msg.eval(rk);
        if (k < prefixBits) {
            prefix.fold(k,rk);
            continue;
        }
        for (auto &selector : selectors) selector.fold(k, rk);

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            size_t curSz = leafU[t].size();
            if (curSz <= 1) {
                Fp3 scale = Fp3::one() - rk;
                leafU[t][0] = leafU[t][0] * scale;
                leafW[t][0] = leafW[t][0] * scale;
            } else {
                for (auto *plane : {&leafU[t],&leafW[t]}) {
                    foldPairs(*plane,rk,foldScratch);
                }
            }
        }
    }

    array<Fp3, OsakaVk::NUM_TABLES> leafTopMask{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        int bL = int(proof.log2Lanes[t]);
        int wB = int(std::bit_width(unsigned(std::max<u32>(1, vk.tables[t].n - 1))));
        Fp3 topM = Fp3::one();
        for (int k = bL + wB; k < leafDepth; k++)
            topM = topM * (Fp3::one() - rLeaf[k]);
        leafTopMask[t] = topM;
        proof.leafEndValues[2 * t] = leafU[t][0];
        proof.leafEndValues[2 * t + 1] = leafW[t][0] + topM * gammaLin[t];
    }
    proof.leafEndValues[OsakaVk::NUM_TABLES * 2] = libra2.evalPoint(rLeaf);
    tr.bytes(proof.leafEndValues.data(), sizeof(proof.leafEndValues));

    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqLaneLf;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> wLeafWeights;
    array<Fp3, OsakaVk::NUM_TABLES> pubOffA{}, pubOffD{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        int bL = int(proof.log2Lanes[t]);
        int wB = int(std::bit_width(unsigned(std::max<u32>(1, tbl.n - 1))));
        eqLaneLf[t] = buildEqTable(rLeaf.data(), bL);
        auto eqWire = buildEqTable(rLeaf.data() + bL, wB);
        vector<Fp3> grad(tbl.totalWires(), Fp3::zero());
        for (u32 r = 0; r < tbl.n; r++)
            grad[tbl.rows[r]] = grad[tbl.rows[r]] + eqWire[r];
        tbl.propagateAdjoint(grad);
        wLeafWeights[t].assign(grad.begin() + tbl.wbase, grad.begin() + tbl.base);

        Fp3 sigA = Fp3::zero(), sigD = Fp3::zero();
        for (int j = 0; j < T_FOLD; j++) {
            i64 s = 0;
            for (int c = 0; c < K_COLS; c++)
                s += alphaFold[t][c * T_FOLD + j];
            sigA = sigA + aLeaf[t][j] * Fp3::fromSigned(s);
            sigD = sigD + dLeaf[t][j] * Fp3::fromSigned(s);
        }
        pubOffA[t] = grad[1] * sigA * leafTopMask[t];
        pubOffD[t] = grad[1] * sigD * leafTopMask[t];
        if (t == 0) {
            Fp3 eqLane0 = leafTopMask[0];
            for (int k = 0; k < bL; k++)
                eqLane0 = eqLane0 * (Fp3::one() - rLeaf[k]);
            Fp3 pDot = Fp3::zero();
            for (u32 p = 0; p < tbl.inputs; p++)
                if (getPublicStatementBit(pub, int(p)))
                    pDot = pDot + grad[2 + p];
            Fp3 col0A = Fp3::zero(), col0D = Fp3::zero();
            for (int j = 0; j < T_FOLD; j++) {
                col0A = col0A + aLeaf[0][j].scaleInt(alphaFold[0][0 * T_FOLD + j]);
                col0D = col0D + dLeaf[0][j].scaleInt(alphaFold[0][0 * T_FOLD + j]);
            }
            pubOffA[0] = pubOffA[0] + eqLane0 * pDot * col0A;
            pubOffD[0] = pubOffD[0] + eqLane0 * pDot * col0D;
        } else if (t == 1) {
            int lanes1 = 1 << bL;
            Fp3 accA = Fp3::zero(), accD = Fp3::zero();
            for (int op = 0; op < 256; op++) {
                int col = op / lanes1, lane = op % lanes1;
                if (col >= K_COLS)
                    break;
                u64 bits50 = vk.packedOpcodeLutBits(op, true);
                Fp3 pDot = Fp3::zero();
                for (u32 p = 0; p < tbl.inputs; p++)
                    if ((bits50 >> p) & 1ULL)
                        pDot = pDot + grad[2 + p];
                Fp3 cA = Fp3::zero(), cD = Fp3::zero();
                for (int j = 0; j < T_FOLD; j++) {
                    cA = cA + aLeaf[1][j].scaleInt(alphaFold[1][col * T_FOLD + j]);
                    cD = cD + dLeaf[1][j].scaleInt(alphaFold[1][col * T_FOLD + j]);
                }
                accA = accA + eqLaneLf[1][lane] * pDot * cA;
                accD = accD + eqLaneLf[1][lane] * pDot * cD;
            }
            pubOffA[1] = pubOffA[1] + leafTopMask[1] * accA;
            pubOffD[1] = pubOffD[1] + leafTopMask[1] * accD;
        }
    }
    lap("foldLeafSc",tm.foldLeafScMs);

    // Free the leaf scratch before the outer commitment.
    vector<Fp3>().swap(foldScratch);
    leafU = {};
    leafW = {};

    BlockTranspose transpose;
    transpose.init(tr,bin1Key,blkW.wBlkY,leafTopMask,bpTopMask,aLeaf,dLeaf,
                   eqLaneLf,eqLaneBp,wLeafWeights,wBpWeights);
    BlockOpening opening;
    {
        BlockProver prover(h0,transpose,alphaFold);
        prover.prove(tr,tData,blockMask,proof);
        opening = std::move(prover.opening);
        const auto &eval = prover.evaluations;
        parChecked(h0.totalBlocks,[&](int b) {
            i64 limbs[K_COLS*6];
            for (int c = 0; c < K_COLS; ++c)
                split_fp3_6limbs(eval[b*K_COLS+c],limbs+c*6);
            for (int g = 0; g < K_COLS*6/64; ++g) {
                i8 planes[5*64];
                pack_ring_planar_i64(limbs+g*64,5,planes);
                int start = (b*(K_COLS*6/64)+g)*5;
                for (int l = 0; l < 5; ++l)
                    putHop0SectionRing(h0.evalBegin,start+l,planes+l*64);
            }
        });
        Hash hide("osaka/block_eval/blind/v5");
        hide.put(zkSeed);
        i8 blind[6*64];
        Sample(hide).sampleSmallMatrix(blind,sizeof(blind),42);
        for (int l = 0; l < 6; ++l)
            putHop0SectionRing(h0.evalBegin,h0.totalBlocks*(K_COLS*6/64)*5+l,blind+l*64);
        bindMetadata(h0.evalBegin,h0.evalCols,h0.offEvalRoot,pk.root_eval,
                     "osaka/eval_root/v6",proof.u_eval);
        opening.finish(tr,h0,transpose,proof);
    }
    lap("blockSc",tm.blockScMs);
    {
        SharedBlockFold fold;
        SharedImageFold images(h0.totalBlocks);
        BlockImage image(useMetal);
        constexpr int tile = GramEpoch::ROWS;
        vector<i32> z(size_t(tile)*T_FOLD);
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            auto &td = tData[t];
            td.wBits.visit([&](int first,int blocks,auto &bits) {
                int global = h0.blkOff[t]+first;
                foldBlas(bits.p,opening.columns.data(),blocks*H_BLK,z.data());
                fold.absorbColumns(z.data(),{opening.beta.data()+global,size_t(blocks)});
                for (int b = 0; b < blocks; ++b) {
                    if (prepared.in.is_open()) prepared.readImage(global+b,image);
                    else if (size_t(global+b) < saved.size()) {
                        auto &entry = saved[global+b];
                        image.digits = std::move(entry.digits);
                        image.blinds = std::move(entry.blinds);
                    } else image.build(b4Key,bits.p,blocks,b,global+b,zkSeed,useMetal);
                    images.absorb(image,opening,global+b);
                }
            });
            td.wBits = {};
            if (consumeRows) rowBufs[t] = {};
        }
        parChecked(T_FOLD,[&](int j) {
            i8 packed[9*64];
            for (int i = 0; i < h0.U1_RINGS; ++i) {
                images.pack(j,i,h0.u1Planes,packed);
                for (int l = 0; l < h0.u1Planes; ++l)
                    putHop0SectionRing(0,h0.u1Ring(j,i,l),packed+l*64);
            }
            for (int i = 0; i < H_BLK/64; ++i) {
                i64 vals[64];
                for (int e = 0; e < 64; ++e) vals[e] = fold.entries[(i*64+e)*T_FOLD+j];
                pack_ring_planar_i64(vals,h0.zPlanes,packed);
                int base = (j*(H_BLK/64)+i)*h0.zPlanes;
                for (int l = 0; l < h0.zPlanes; ++l)
                    putHop0SectionRing(h0.z_col_begin,base+l,packed+l*64);
            }
            for (int r = 0; r < B4_BLIND_RINGS*4; ++r) {
                int i = j*B4_BLIND_RINGS*4+r;
                pack_ring_planar_i64(images.rFold.data()+i*64,h0.RF_PLANES,packed);
                for (int l = 0; l < h0.RF_PLANES; ++l)
                    putHop0SectionRing(h0.aux_col_begin,i*h0.RF_PLANES+l,packed+l*64);
            }
        });
    }
    lap("sharedFold",tm.sharedFoldMs);

    // 7. Commit Hop-0 Columns `T_hop0` (`pk.hop_keys[0]`) -> `u_pre0_root` STRICTLY BEFORE `postCh`!
    vector<u64> tHop0;
    commitDigits(pk.hop_keys[0], wHop0.data(), h0.carryBegin, s0.r_col, s0.kb, tHop0);
    PlanarStepInputLayout lay0(s0.m_cols, s0.r_col, s0.kb, s0.dz, true);
    vector<i8> pre0InPlanar(size_t(lay0.pre0_root_rings) * 64, 0);
    for (int i = 0; i < h0.carryBegin * s0.kb; i++)
        pack_ring_planar_u36_slots(&tHop0[size_t(i) * 64], &pre0InPlanar[size_t(i * 6) * 64]);
    {
        Hash hP0("osaka/pre0_root_lhl/v2");
        hP0.bytes(zkSeed.data(), 32);
        Sample sP0(hP0);
        sP0.sampleSmallMatrix(&pre0InPlanar[size_t(lay0.r_t_prev) * 64], 6 * 64, 42);
        vector<u64> p0Vec;
        pk.root_pre0.commit_cols_fast_slots(pre0InPlanar.data(), pre0InPlanar.size(), 1,
                                            lay0.pre0_root_rings, 6, p0Vec);
        std::copy_n(p0Vec.begin(), 6 * 64, proof.u_pre0_root.begin());
    }

    tr.bytes(proof.u_pre0_root.data(), sizeof(proof.u_pre0_root));
    auto postCh = PostHop0BridgeChallenges::sample(tr, B4_RANK);

    // 8. Materialize bounded quotients and carries from the original
    // digits. Freeze them before any of the limb batching challenges.
    {
        Hop0StructuredBridge tmp;
        RadixAccumulator::Sink unused;
        RadixAccumulator lift(h0,{},unused,wHop0.data(),ulibraPlanar.data(),checkHonestCone,
                              tmp.libraWeights,tmp.rhsScalars);
        build_osaka_structured_bridge(h0,b4Key,transpose,opening,bpDepth,leafDepth,lambdaBp,rBp,
                                      eqColBp,targetWitnessBp,alphaFold,aLeaf,dLeaf,gammaLin,
                                      rhoTable,lambdaLeaf,rLeaf,pubOffA,pubOffD,proof,postCh,lift);
        i8 *aux = wHop0.data() + h0.carryRing()*64;
        Hash h("osaka/carry/blind/v4");
        h.put(zkSeed);
        Sample(h).sampleSmallMatrix(aux + size_t(h0.carryRings()-9)*64, 8*64, 42);
        vector<u64> tag;
        commitDigits(pk.root_carry,aux,1,h0.carryRings(),6,tag);
        std::copy_n(tag.begin(),proof.u_carry.size(),proof.u_carry.begin());
        commitDigits(pk.hop_keys[0],aux,h0.carryCols,s0.r_col,s0.kb,tag);
        tHop0.insert(tHop0.end(),tag.begin(),tag.end());
        for (int i = h0.carryBegin*s0.kb; i < s0.m_cols*s0.kb; ++i)
            pack_ring_planar_u36_slots(&tHop0[size_t(i)*64],&pre0InPlanar[size_t(i)*6*64]);
    }
    tr.bytes(proof.u_carry.data(), sizeof(proof.u_carry));
    auto sb5 = ScalarBridge5Challenges::sample(tr);

    Hop0StructuredBridge br;
    br.beta = opening.beta;
    const Digest limbSeed = tr.digest();
    br.visit = [&](const RadixAccumulator::Sink &sink) {
        RadixAccumulator lift(h0,limbSeed,sink,nullptr,nullptr,false,br.libraWeights,br.rhsScalars);
        build_osaka_structured_bridge(h0,b4Key,transpose,opening,bpDepth,leafDepth,lambdaBp,rBp,
                                      eqColBp,targetWitnessBp,alphaFold,aLeaf,dLeaf,gammaLin,
                                      rhoTable,lambdaLeaf,rLeaf,pubOffA,pubOffD,proof,postCh,lift);
    };

    array<K0_36, 5> hop0BridgeFull{}, leafLqFull{};
    {
        // Evaluate the five Hop-0 forms before the independent outer mixers.
        array<array<K0_36,5>,RadixAccumulator::WORKERS> partial{};
        br.visit([&](int worker, size_t r, const RadixAccumulator::Ring &terms) {
            u64 p[64];
            bool any = false;
            for (int i = 0; i < 64; ++i) {
                p[i] = q36_from_i64(wHop0[r*64+i]);
                any |= p[i] != 0;
            }
            if (!any) return;
            auto slots = ring.poly_to_slots_k0(p);
            if (terms.single()) {
                const auto &basis = slotBasis36(ring)[terms.lo];
                K0_36 value{};
                for (int s = 0; s < 8; ++s) value = value+basis[s]*slots[s];
                for (int k = 0; k < 5; ++k)
                    partial[worker][k] = partial[worker][k]+value.scale(terms[terms.lo][k]);
                return;
            }
            for (int k = 0; k < 5; ++k) {
                u64 w[64];
                for (int i = 0; i < 64; ++i) w[i] = terms[i][k];
                auto du = vec64ToK0Dual36(ring,w);
                for (int s = 0; s < 8; ++s)
                    partial[worker][k] = partial[worker][k] + du[s]*slots[s];
            }
        });
        for (auto &row : partial)
            for (int k = 0; k < 5; ++k) hop0BridgeFull[k] = hop0BridgeFull[k]+row[k];
        u64 otp[64];
        for (int i = 0; i < 64; ++i) otp[i] = q36_from_i64(otpU2Poly[i]);
        auto otpSlots = ring.poly_to_slots_k0(otp);
        for (int k = 0; k < 5; ++k) hop0BridgeFull[k] = hop0BridgeFull[k] + otpSlots[k];
        const int otpQuoRingRel = Bank::U_LIBRA_RINGS - 1;
        const int otpU2CopyRingRel = Bank::U_LIBRA_RINGS - 2;
        for (int rep = 0; rep < 5; rep++) {
            K0_36 acc = K0_36::zero();
            u64 p64[64];
            for (int r = 0; r < PlanarOsakaLibraLayout::OFF_K0; r++) {
                auto du = vec64ToK0Dual36(ring, &br.libraWeights[rep][size_t(r) * 64]);
                for (int j = 0; j < 64; j++)
                    p64[j] = q36_from_i64(ulibraPlanar[size_t(r) * 64 + j]);
                auto sl = ring.poly_to_slots_k0(p64);
                for (int s = 0; s < 8; s++)
                    acc = acc + du[s] * sl[s];
            }
            for (int j = 0; j < 64; j++)
                p64[j] = q36_from_i64(ulibraPlanar[size_t(otpU2CopyRingRel) * 64 + j]);
            auto slNegOtp = ring.poly_to_slots_k0(p64);
            acc = acc + slNegOtp[rep];

            for (int j = 0; j < 64; j++)
                p64[j] = q36_from_i64(ulibraPlanar[size_t(otpQuoRingRel) * 64 + j]);
            auto slOtpQ = ring.poly_to_slots_k0(p64);
            K0_36 otpWt = K0_36::zero();
            otpWt.c[1] = sb5.otpQuoW[rep];
            acc = acc + otpWt * slOtpQ[rep];

            leafLqFull[rep] = acc;
            for (int k = 1; k < 8; k++)
                proof.leaf_lq_lifts[rep * 7 + (k - 1)] = acc.c[k];

            // Now `hop0BridgeFull[rep].c[0]` MUST equal `br.rhsScalars[rep] - leafLqFull[rep].c[0]` on honest witnesses;
            // we compute `hop0BridgeFull[rep]` directly from `wHop0` and assert exact equality!
        }

        for (int rep = 0; rep < 5; rep++) {
            if (checkHonestCone)
                require(q36_add(hop0BridgeFull[rep].c[0], leafLqFull[rep].c[0]) ==
                            br.rhsScalars[rep],
                        "Honest prover Hop-0 + Leaf F_{Q36} scalar bridge identity failed!");
            std::copy_n(hop0BridgeFull[rep].c.data(), 8, &proof.hop0_bridge_evals[rep * 8]);
        }
    }

    tr.bytes(proof.hop0_bridge_evals.data(), sizeof(proof.hop0_bridge_evals));
    tr.bytes(proof.leaf_lq_lifts.data(), sizeof(proof.leaf_lq_lifts));

    vector<array<K0_36, 8>> alphaColU1(8), alphaRootU1(6), alphaColU2(8), alphaRootU2(6),
        alphaCarry(6), alphaEval(6);
    for (int k = 0; k < 8; k++)
        for (int s = 0; s < 8; s++) {
            alphaColU1[k][s] = sample_k0_36(tr, "h0_acu1", u64(k * 8 + s));
            alphaColU2[k][s] = sample_k0_36(tr, "h0_acu2", u64(k * 8 + s));
        }
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            alphaEval[k][s] = sample_k0_36(tr,"h0_eval",u64(k*8+s));
            alphaCarry[k][s] = sample_k0_36(tr, "h0_carry", u64(k*8+s));
            alphaRootU1[k][s] = sample_k0_36(tr, "h0_aru1", u64(k * 8 + s));
            alphaRootU2[k][s] = sample_k0_36(tr, "h0_aru2", u64(k * 8 + s));
        }
    array<K0_36, 5> muRep;
    for (int rep = 0; rep < 5; rep++)
        muRep[rep] = sample_k0_36(tr, "h0_mu", u64(rep));

    tData = {};
    fprintf(stderr,"BRIDGE_OK elapsed_ms=%.3f\n",nowMs()-tAll0);
    // 10. Run Uniform 7-Hop `R_36` (`K0_36`) Split-Fold Cascade:
    proof.hops.resize(spec.steps.size());
    vector<i8> wCur = std::move(wHop0);
    vector<K0_36> qTable;
    Hop0Slots q0;
    K0_36 targetCur = K0_36::zero();
    build_osaka_hop0_equations(h0, s0, pk, br, alphaColU1, alphaRootU1, alphaColU2, alphaRootU2,
                               alphaCarry, alphaEval, muRep, proof.u1_pre_j, proof.u2_post_j,
                               proof.u_carry, proof.u_eval, hop0BridgeFull, &q0, nullptr, nullptr,
                               targetCur);

    MaskTie tie;
    vector<K0_36> rScPrev;
    K0_36 prevFinalClaim = K0_36::zero();
    K0_36 qPrevAtR = K0_36::zero();
    vector<array<i8, 64>> cPrev;
    array<u64, 6 * 64> uPrev{};

    for (size_t step = 0; step < spec.steps.size(); step++) {
        const auto &sp = spec.steps[step];
        if (step > 0) {
            const auto &prevSp = spec.steps[step - 1];
            auto ch = StepTieChallenges::sample(tr, prevSp.kb, step == 1);
            if (step==1) tie.init(tr,br.libraWeights,leafLqFull,sb5);
            build_step_equations(int(step - 1), prevSp.m_cols, prevSp.r_col, prevSp.kb, prevSp.dz,
                                 sp.m_cols, sp.r_col, sp.r_col - 1, pk.hop_keys[step - 1],
                                 pk.hop_roots[step - 1], pk.root_pre0, proof.u_pre0_root, h0.carryBegin,
                                 pk.root_ulibra, pk.root_uquo, proof.u_libra, proof.u_quo, uPrev,
                                 cPrev, rScPrev, prevFinalClaim, qPrevAtR, ch, tie, &qTable, nullptr,
                                 nullptr, targetCur);
        }

        vector<u64> tS;
        if (step == 0)
            tS = tHop0;
        else
            commitDigits(pk.hop_keys[step], wCur.data(), sp.m_cols, sp.r_col, sp.kb, tS);

        const LibraMaskK0 &libra = librasK0[step];
        vector<K0_36> rScCur;
        vector<u64> zEvS;
        K0_36 wEvalAtR, qAtRExact;
        if (!step) {
            proveStreamedSlots(wCur.data(),sp.m_cols,sp.r_col,std::cref(q0),targetCur,libra,tr,
                               proof.hops[step].rounds,rScCur,zEvS,wEvalAtR,qAtRExact);
            q0 = {};
        } else {
            prove_k0_slot_sumcheck(wCur.data(),wCur.size(),sp.m_cols,sp.r_col,qTable,targetCur,
                                   libra,tr,proof.hops[step].rounds,rScCur,zEvS,wEvalAtR,qAtRExact);
        }

        fprintf(stderr,"HOP_OK step=%zu elapsed_ms=%.3f\n",step,nowMs()-tAll0);
        K0_36 running = targetCur;
        for (size_t i = 0; i < rScCur.size(); i++)
            running = proof.hops[step].rounds[i].eval(rScCur[i]);
        K0_36 libraEnd = libra.eval_at_point(rScCur);

        require(wEvalAtR * qAtRExact + libraEnd == running, "outer hop endpoint check");

        const bool hasPre0 = (step == 0);
        PlanarStepInputLayout nxtLay(sp.m_cols, sp.r_col, sp.kb, sp.dz, hasPre0);
        vector<i8> uInPlanar(size_t(nxtLay.u_root_rings) * 64, 0);
        if (hasPre0) {
            memcpy(uInPlanar.data(), pre0InPlanar.data(), pre0InPlanar.size());
        } else {
            for (int i = 0; i < sp.m_cols * sp.kb; i++)
                pack_ring_planar_u36_slots(&tS[size_t(i) * 64], &uInPlanar[size_t(i * 6) * 64]);
        }
        for (int col = 0; col < sp.m_cols; col++)
            pack_ring_planar_u36_slots(&zEvS[size_t(col) * 64],
                                       &uInPlanar[size_t(nxtLay.pre0_root_rings + col * 6) * 64]);
        {
            Hash hBl("osaka/u_root_lhl/v2");
            hBl.bytes(zkSeed.data(), 32);
            hBl.put(int(step));
            Sample sBl(hBl);
            sBl.sampleSmallMatrix(&uInPlanar[size_t(nxtLay.u_root_rings - 6) * 64], 6 * 64, 42);
        }

        vector<u64> uRootVec;
        pk.hop_roots[step].commit_cols_fast_slots(uInPlanar.data(), uInPlanar.size(), 1,
                                                  nxtLay.u_root_rings, 6, uRootVec);
        std::copy_n(uRootVec.begin(), 6 * 64, proof.hops[step].u_root.begin());
        tr.bytes(proof.hops[step].u_root.data(), sizeof(proof.hops[step].u_root));

        cPrev.resize(sp.m_cols);
        for (int col = 0; col < sp.m_cols; col++)
            cPrev[col] = sample_challenge_c64(tr, "hop_c", int(step * 4096 + col));

        vector<i64> zFold(size_t(sp.r_col) * 64, 0LL);
        par(12, [&](int tid) {
            int r0 = (sp.r_col * tid) / 12, r1 = (sp.r_col * (tid + 1)) / 12;
            for (int r = r0; r < r1; r++) {
                i64 acc[64] = {}, d64[64];
                for (int col = 0; col < sp.m_cols; col++) {
                    const i8 *src = &wCur[(size_t(col) * sp.r_col + r) * 64];
                    for (int j = 0; j < 64; j++)
                        d64[j] = src[j];
                    negacyclic_mul64_i64(cPrev[col].data(), d64, acc);
                }
                std::copy_n(acc, 64, &zFold[size_t(r) * 64]);
            }
        });

        const bool isLastHop = (step + 1 == spec.steps.size());
        const int totalFlatRings =
            nxtLay.total_active_rings + Bank::bankSize(int(step));

        vector<i8> nextFlat(size_t(totalFlatRings) * 64, 0);
        par(12, [&](int tid) {
            int r0 = (sp.r_col * tid) / 12, r1 = (sp.r_col * (tid + 1)) / 12;
            for (int r = r0; r < r1; r++)
                pack_ring_planar_i64(&zFold[size_t(r) * 64], sp.dz,
                                     &nextFlat[size_t(r * sp.dz) * 64]);
        });
        memcpy(&nextFlat[size_t(nxtLay.off_t_prev) * 64], uInPlanar.data(), uInPlanar.size());
        const auto &bank = step < Bank::EARLY ? ulibraPlanar : latePlanar;
        memcpy(nextFlat.data()+size_t(nxtLay.total_active_rings)*64,bank.data(),bank.size());

        int mNext = !isLastHop ? spec.steps[step + 1].m_cols : spec.m_leaf;
        int rNext = !isLastHop ? spec.steps[step + 1].r_col : spec.r_leaf;
        int dpcNext = !isLastHop ? (rNext - 1) : (rNext - 24);
        int blindRingsNext = rNext - dpcNext;

        wCur = vector<i8>(size_t(mNext)*rNext*64);
        {
            Hash hCb("osaka/col_mlwe_lhl/v2");
            hCb.bytes(zkSeed.data(), 32);
            hCb.put(int(step + 1));
            Sample sCb(hCb);
            for (int col = 0; col < mNext; col++)
                sCb.sampleSmallMatrix(&wCur[(size_t(col) * rNext + dpcNext) * 64],
                                      blindRingsNext * 64, 42);
        }
        for (int fr = 0; fr < totalFlatRings; fr++) {
            int col = fr / dpcNext, rIn = fr % dpcNext;
            require(col < mNext, "nextFlat reshape overflow");
            memcpy(&wCur[(size_t(col) * rNext + rIn) * 64], &nextFlat[size_t(fr) * 64], 64);
        }

        uPrev = proof.hops[step].u_root;
        rScPrev = std::move(rScCur);
        prevFinalClaim = running;
        qPrevAtR = qAtRExact;
    }

    // 11. Terminal Leaf (`U[4][5]` Zero-Sum LHL Diagonal Mask + 128-Bit CDT-11 Discrete-Gaussian Rejection!):
    const auto &lastSp = spec.steps.back();
    const int bitsRl = int(std::bit_width(unsigned(std::max(1, spec.r_leaf - 1))));
    const int dpcLeaf = spec.r_leaf - 24;
    auto leafCh = StepTieChallenges::sample(tr, lastSp.kb, false);
    vector<K0_36> qLeaf;
    K0_36 targetLeaf = K0_36::zero();
    build_step_equations(int(spec.steps.size() - 1), lastSp.m_cols, lastSp.r_col, lastSp.kb,
                         lastSp.dz, spec.m_leaf, spec.r_leaf, dpcLeaf, pk.hop_keys.back(),
                         pk.hop_roots.back(), pk.root_pre0, proof.u_pre0_root, h0.carryBegin, pk.root_ulibra,
                         pk.root_uquo, proof.u_libra, proof.u_quo, uPrev, cPrev, rScPrev,
                         prevFinalClaim, qPrevAtR, leafCh, tie, &qLeaf, nullptr, nullptr, targetLeaf);

    // Zero-sum LHL diagonal cancellation on `dpcLeaf + 0 .. m_leaf - 1` and `dpcLeaf + m_leaf, m_leaf + 1`:
    {
        i64 diagCancel[64] = {};
        for (int i = 0; i < spec.m_leaf; i++)
            for (int c = 0; c < 64; c++)
                diagCancel[c] -= i64(wCur[(size_t(i) * spec.r_leaf + dpcLeaf + i) * 64 + c]);
        i8 cancel2Rings[2 * 64];
        pack_ring_planar_i64(diagCancel, 2, cancel2Rings);
        memcpy(&wCur[(0 * spec.r_leaf + dpcLeaf + spec.m_leaf) * 64], &cancel2Rings[0], 64);
        memcpy(&wCur[(0 * spec.r_leaf + dpcLeaf + spec.m_leaf + 1) * 64], &cancel2Rings[64], 64);

        for (int i = 0; i < spec.m_leaf; i++)
            for (int s = 0; s < 8; s++) {
                size_t idx = (((size_t(i) << bitsRl) + size_t(dpcLeaf + i)) << 3) | size_t(s);
                qLeaf[idx] = qLeaf[idx] + K0_36::one();
            }
        for (int s = 0; s < 8; s++) {
            size_t idx4 = (((size_t(0) << bitsRl) + size_t(dpcLeaf + spec.m_leaf)) << 3) | size_t(s);
            size_t idx5 =
                (((size_t(0) << bitsRl) + size_t(dpcLeaf + spec.m_leaf + 1)) << 3) | size_t(s);
            qLeaf[idx4] = qLeaf[idx4] + K0_36::one();
            qLeaf[idx5] = qLeaf[idx5] + K0_36::from_i64(85);
        }
    }

    vector<u64> tLeafData;
    pk.leaf_key.commit_cols_fast_slots(wCur.data(), wCur.size(), spec.m_leaf, spec.r_leaf,
                                       spec.kb_leaf, tLeafData);

    vector<vector<array<K0_36, 8>>> wLeafSlots(spec.m_leaf, vector<array<K0_36, 8>>(spec.r_leaf));
    for (int j = 0; j < spec.m_leaf; j++)
        for (int r = 0; r < spec.r_leaf; r++) {
            u64 p64[64];
            for (int c = 0; c < 64; c++)
                p64[c] = q36_from_i64(wCur[(size_t(j) * spec.r_leaf + r) * 64 + c]);
            wLeafSlots[j][r] = ring.poly_to_slots_k0(p64);
        }

    const int nCrossCols = spec.m_leaf + 1;
    vector<u64> uCrossAll(size_t(spec.m_leaf) * nCrossCols * 64, 0ULL);
    K0_36 diagCheck = K0_36::zero();
    for (int i = 0; i < spec.m_leaf; i++)
        for (int j = 0; j < spec.m_leaf; j++) {
            array<K0_36, 8> acc{};
            for (int r = 0; r < spec.r_leaf; r++) {
                size_t qIdx0 = (((size_t(i) << bitsRl) + size_t(r)) << 3);
                for (int s = 0; s < 8; s++)
                    acc[s] = acc[s] + qLeaf[qIdx0 + s] * wLeafSlots[j][r][s];
            }
            for (int s = 0; s < 8; s++) {
                std::copy_n(acc[s].c.data(), 8, &uCrossAll[((i * nCrossCols + j) * 8 + s) * 8]);
                if (i == j)
                    diagCheck = diagCheck + acc[s];
            }
        }
    require(diagCheck == targetLeaf, "Terminal leaf diagonal sum check failed");

    // Exact 128-Bit Integer CDT-11 Discrete-Gaussian Rejection Loop (`sigma >= 12 * ||shift||_2` enforced!):
    spliff::CdtGaussianSampler cdt(osUrandom32());
    const size_t nTerm = size_t(spec.r_leaf) * 64;
    vector<i64> yGauss(nTerm), shift(nTerm), zCand(nTerm);
    vector<u64> tGauss;

    for (int attempt = 0;; attempt++) {
        require(attempt < 256, "CDT-11 discrete-Gaussian rejection loop exceeded 256 attempts");
        cdt.fill_gaussian(yGauss.data(), nTerm, spec.cdt_level);
        pk.leaf_key.commit_cols_fast_slots(yGauss.data(), yGauss.size(), 1, spec.r_leaf,
                                           spec.kb_leaf, tGauss);

        vector<array<K0_36, 8>> ygSlots(spec.r_leaf);
        u64 p64[64];
        for (int r = 0; r < spec.r_leaf; r++) {
            for (int c = 0; c < 64; c++)
                p64[c] = q36_from_i64(yGauss[size_t(r) * 64 + c]);
            ygSlots[r] = ring.poly_to_slots_k0(p64);
        }
        for (int i = 0; i < spec.m_leaf; i++) {
            array<K0_36, 8> acc{};
            for (int r = 0; r < spec.r_leaf; r++) {
                size_t qIdx0 = (((size_t(i) << bitsRl) + size_t(r)) << 3);
                for (int s = 0; s < 8; s++)
                    acc[s] = acc[s] + qLeaf[qIdx0 + s] * ygSlots[r][s];
            }
            for (int s = 0; s < 8; s++)
                std::copy_n(acc[s].c.data(), 8,
                            &uCrossAll[((i * nCrossCols + spec.m_leaf) * 8 + s) * 8]);
        }

        Hash trTry = tr;
        trTry.bytes(tLeafData.data(), tLeafData.size() * sizeof(u64));
        trTry.bytes(tGauss.data(), tGauss.size() * sizeof(u64));
        trTry.bytes(uCrossAll.data(), uCrossAll.size() * sizeof(u64));

        Hash challenge("osaka/terminal/v6");
        challenge.put(trTry.digest());
        vector<array<i8, 64>> cLeaf(spec.m_leaf);
        for (int col = 0; col < spec.m_leaf; col++)
            cLeaf[col] = sample_challenge_c64(challenge, "leaf_c", col);

        std::fill(shift.begin(), shift.end(), 0LL);
        for (int r = 0; r < spec.r_leaf; r++) {
            i64 acc[64] = {}, d64[64];
            for (int col = 0; col < spec.m_leaf; col++) {
                const i8 *src = &wCur[(size_t(col) * spec.r_leaf + r) * 64];
                for (int j = 0; j < 64; j++)
                    d64[j] = src[j];
                negacyclic_mul64_i64(cLeaf[col].data(), d64, acc);
            }
            std::copy_n(acc, 64, &shift[size_t(r) * 64]);
        }

        // [P1-3] Explicit check that `144 * ||shift||_2^2 <= leaf_var` (`sigma >= 12 * ||shift||_2`)!
        u128 shiftSq = 0;
        for (size_t i = 0; i < nTerm; i++) {
            u128 sa = u128(std::abs(shift[i]));
            shiftSq += sa * sa;
        }
        require(u128(144) * shiftSq <= u128(spec.leaf_var),
                "Terminal Gaussian width violated sigma >= 12 * ||shift||_2 invariant");

        u128 l2Sq = 0;
        i64 maxInf = 0;
        for (size_t i = 0; i < nTerm; i++) {
            zCand[i] = yGauss[i] + shift[i];
            i64 a = std::abs(zCand[i]);
            maxInf = std::max(maxInf, a);
            l2Sq += u128(a) * u128(a);
        }
        if (maxInf > spec.leaf_linf_bound || l2Sq > spec.leaf_l2_sq_bound)
            continue;
        if (!cdt.accept_shifted(zCand.data(), shift.data(), nTerm, spec.leaf_var))
            continue;

        proof.leaf_t = tLeafData;
        proof.terminalSeed = trTry.digest();
        proof.leaf_u_cross.resize(size_t(spec.m_leaf)*spec.m_leaf*64);
        for (int i = 0; i < spec.m_leaf; ++i)
            std::copy_n(uCrossAll.data()+size_t(i)*nCrossCols*64,spec.m_leaf*64,
                        proof.leaf_u_cross.data()+size_t(i)*spec.m_leaf*64);
        proof.z_terminal = std::move(zCand);
        break;
    }

    lap("outerCascade",tm.outerCascadeMs);
    tm.totalProveMs = nowMs() - tAll0;
    if (tmOut)
        *tmOut = tm;
    return proof.serialize();
}
#endif

} // namespace zkevm
