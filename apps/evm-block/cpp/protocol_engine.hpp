#pragma once
#include "zk_spliff_pcs.hpp"
#include "accelerated.hpp"

namespace zkevm {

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
//     CDT-13 discrete-Gaussian rejection (`sigma = 13,528,215 >> 12 * ||shift||_2`),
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

inline void exact_6limb_fp3_contrib(Fp3 coeff, const i64 *limbs6, i128 *accZ3) {
    Fp3 two31 = Fp3::fromU64(1ULL << 31);
    Fp3 cHi = coeff * two31;
    Fp3 bLo[3] = {coeff, {reduceModP(u128(5) * coeff.c), coeff.a, coeff.b},
                  {reduceModP(u128(5) * coeff.b), reduceModP(u128(5) * coeff.c), coeff.a}};
    Fp3 bHi[3] = {cHi, {reduceModP(u128(5) * cHi.c), cHi.a, cHi.b},
                  {reduceModP(u128(5) * cHi.b), reduceModP(u128(5) * cHi.c), cHi.a}};
    for (int coord = 0; coord < 3; coord++) {
        i128 lo = limbs6[2 * coord + 0], hi = limbs6[2 * coord + 1];
        accZ3[0] += i128(bLo[coord].a) * lo + i128(bHi[coord].a) * hi;
        accZ3[1] += i128(bLo[coord].b) * lo + i128(bHi[coord].b) * hi;
        accZ3[2] += i128(bLo[coord].c) * lo + i128(bHi[coord].c) * hi;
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

// Deterministic Per-Table Block Aggregation Weights `wBlkC[b]` & `wBlkY[b]`:
struct BlockCombineWeights {
    array<vector<u16>, OsakaVk::NUM_TABLES> wBlkC; // in [1 .. 256] (derived from vk.cfgDigest)
    array<vector<i16>, OsakaVk::NUM_TABLES> wBlkY; // in [-64 .. 64] \ {0} (derived from seedJ)

    void initPreJ(const Digest &cfgDigest, const PlanarOsakaHop0Layout &h0) {
        Hash h("osaka/b4_block_combine/v2");
        h.bytes(cfgDigest.data(), 32);
        u16 buf[512];
        u64 seek = 0;
        size_t pos = 512;
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            wBlkC[t].resize(h0.nBlks[t]);
            for (int b = 0; b < h0.nBlks[t]; b++) {
                if (pos == 512) {
                    h.get(buf, sizeof(buf), seek);
                    seek += sizeof(buf);
                    pos = 0;
                }
                wBlkC[t][b] = u16((buf[pos++] & 255u) + 1u);
            }
        }
    }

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
    // 1. `(V4)` 8 sampled `(prime_i, row_h, freq_f)` coordinates + `[8][19 * 18]` small combination weights:
    int v4Prime[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
    int v4RowH[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
    int v4FreqF[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
    array<array<i16, OsakaVk::NUM_TABLES * T_FOLD>, PlanarQuoBankLayout::NUM_V4_SAMPLES> v4TjW{};

    // 2. Batch mixers across the 19 tables for `Y_E` claim (1 Fp3 = 3 Fp), `(V8)_A` (3 Fp), `(V8)_D` (3 Fp), and Fable §B.3 (3 Fp):
    array<Fp3, OsakaVk::NUM_TABLES> mixYeClaim{};
    array<Fp3, OsakaVk::NUM_TABLES> mixV8A{};
    array<Fp3, OsakaVk::NUM_TABLES> mixV8D{};
    array<array<Fp3, T_FOLD>, OsakaVk::NUM_TABLES> mixB3Fold{};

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
        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
            for (int idx = 0; idx < OsakaVk::NUM_TABLES * T_FOLD; idx++) {
                i8 v = 0;
                sW.sampleSmallMatrix(&v, 1, 63);
                ch.v4TjW[q][idx] = i16(v);
            }
        }
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            ch.mixYeClaim[t] = squeezeFp3(tr, "mix_ye_cl");
            ch.mixV8A[t] = squeezeFp3(tr, "mix_v8_a");
            ch.mixV8D[t] = squeezeFp3(tr, "mix_v8_d");
            for (int j = 0; j < T_FOLD; j++)
                ch.mixB3Fold[t][j] = squeezeFp3(tr, "mix_b3_f");
        }
        return ch;
    }
};

// Sampled AFTER `u_quo` commits the 38 exact integer quotients!
struct ScalarBridge5Challenges {
    // 5 independent F_{Q36} repetitions (`5 * 36 = 180` bits of soundness!):
    array<array<u64, PlanarQuoBankLayout::NUM_QUO_SCALARS>, 5> eqW{};
    array<array<u64, OsakaVk::NUM_TABLES * T_FOLD>, 5> v5Tj{};
    array<array<u64, BIN1_ROWS>, 5> v5Row{};
    array<u64, 5> otpQuoW{};

    static ScalarBridge5Challenges sample(const Hash &tr) {
        ScalarBridge5Challenges sc;
        for (int rep = 0; rep < 5; rep++) {
            u64 base = u64(rep) * 100000ULL;
            for (int i = 0; i < PlanarQuoBankLayout::NUM_QUO_SCALARS; i++)
                sc.eqW[rep][i] = sample_k0_36(tr, "sb5_eq", base + i).c[0];
            for (int i = 0; i < OsakaVk::NUM_TABLES * T_FOLD; i++)
                sc.v5Tj[rep][i] = sample_k0_36(tr, "sb5_v5tj", base + i).c[0];
            for (int r = 0; r < BIN1_ROWS; r++)
                sc.v5Row[rep][r] = sample_k0_36(tr, "sb5_v5r", base + r).c[0];
            sc.otpQuoW[rep] = q36_add(1ULL, sample_k0_36(tr, "sb5_otp", u64(rep)).c[0] % (Q36 - 1ULL));
        }
        return sc;
    }
};

// ============================================================================
// Shared Hop-0 + Libra + Quo `F_{Q36}` Scalar Bridge Builder
// (Executed identically by Prover and Standalone Zero-GPU Verifier!)
//
// Enforces all 38 exact integer equations + `256`-row `Bin1` `(V5)` over `Q36`:
//   - `q = 0..7`   (`8` eqs):  `(V4)` `Rank = 7` `SharedBlockB4Key` NTT commitment + MLWE blind + `P_B4 * Q_q`
//   - `(V5)`       (`0` quo):  Exact integer `256`-row `SharedBlockBin1` `J_blk * Z == Y * Alpha`
//   - `q = 8..10`  (`3` eqs):  `bpMaskedClaim == lambdaBp * Libra1_sum (mod p)`
//   - `q = 11..13` (`3` eqs):  `bpLibraEval   == Libra1(rBp) (mod p)`
//   - `q = 14..16` (`3` eqs):  `V6 + V7` `leafMaskedClaim == Gram(G, Alpha, a, d, gammaLin) + lambdaLeaf * Libra2_sum (mod p)`
//   - `q = 17..19` (`3` eqs):  `leafLibraEval == Libra2(rLeaf) (mod p)`
//   - `q = 20..22` (`3` eqs):  `sum_t mixYeClaim[t] * (<eqColBp[t], Y_E^(t)> - targetWitnessBp[t]) == 0 (mod p)`
//   - `q = 23..25` (`3` eqs):  `(V8)_A`: `sum_t mixV8A[t] * (<L_t^T eq_t, Z_t * aLeaf_t> - (zvA_t - pubOffA_t)) == 0 (mod p)`
//   - `q = 26..28` (`3` eqs):  `(V8)_D`: `sum_t mixV8D[t] * (<L_t^T eq_t, Z_t * dLeaf_t> - (zvD_t - pubOffD_t)) == 0 (mod p)`
//   - `q = 29..31` (`3` eqs):  `Fable §B.3`: `sum_{t,j} mixB3Fold[t,j] * (<E_bp,t, Z_{t,j}> - (Y_E^(t) * Alpha_t)_j) == 0 (mod p)`
//   - `q = 32..37` (`6` eqs):  Reserved zero-check padding (`0 == P61 * Q`, forcing `Q_{32..37} == 0`)
// ============================================================================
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
    require(qTable.size() == nPow2 && libra.n_vars == nVars, "prove_k0_slot_sumcheck shape");

    vector<K0_36> pTable(nPow2, K0_36::zero());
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
                size_t idx0 = (((size_t(col) << bitsR) + size_t(r)) << 3);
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
    size_t len = nPow2;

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

inline void build_step_equations(
    int prevStepIdx, int mPrev, int rPrev, int kbPrev, int dzPrev,
    int mCur, int rCur, int dataPerColCur,
    const StreamKey36 &keyPrev, const StreamKey36 &rootPrev,
    const StreamKey36 &rootPre0, const array<u64, 6 * 64> &uPre0,
    const StreamKey36 &rootUlibra, const StreamKey36 &rootUquo,
    const array<u64, 8 * 64> &uLibra, const array<u64, 6 * 64> &uQuo,
    const array<u64, 6 * 64> &uPrev, const vector<array<i8, 64>> &cPrev,
    const vector<K0_36> &rScPrev, K0_36 prevFinalClaim, K0_36 qPrevAtR,
    const StepTieChallenges &ch,
    vector<K0_36> *proverQOut, const vector<K0_36> *verRCur, K0_36 *verQEvalOut,
    K0_36 &targetOut) {

    const auto &ring = ring36();
    const bool hasPre0 = (prevStepIdx == 0);
    PlanarStepInputLayout lay(mPrev, rPrev, kbPrev, dzPrev, hasPre0);
    int offLibraBank = lay.total_active_rings;
    int offQuoBank = offLibraBank + PlanarOsakaLibraLayout::U_LIBRA_RINGS;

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
            rhs = rhs + ch.alpha_u_root[k][s] * uKs + ch.alpha_uquo[k][s] * uqKs;
        }
    for (int k = 0; k < 8; k++)
        for (int s = 0; s < 8; s++) {
            K0_36 ulKs;
            std::copy_n(&uLibra[(k * 8 + s) * 8], 8, ulKs.c.data());
            rhs = rhs + ch.alpha_ulibra[k][s] * ulKs;
        }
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

    int libPrevRing0 = offLibraBank + PlanarOsakaLibraLayout::OFF_K0 +
                       prevStepIdx * PlanarOsakaLibraLayout::R_K0_PER_STEP;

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
            for (int r = 0; r < lay.pre0_root_rings; r++)
                for (int s = 0; s < 8; s++)
                    addRingSlot(lay.off_t_prev + r, s, qP0[size_t(r) * 8 + s]);
        }

        vector<K0_36> qU(size_t(lay.u_root_rings) * 8, K0_36::zero());
        rootPrev.build_slot_functional(lay.u_root_rings, 6, ch.alpha_u_root, qU.data());
        for (int r = 0; r < lay.u_root_rings; r++)
            for (int s = 0; s < 8; s++)
                addRingSlot(lay.off_t_prev + r, s, qU[size_t(r) * 8 + s]);

        vector<K0_36> qUl(size_t(PlanarOsakaLibraLayout::U_LIBRA_RINGS) * 8, K0_36::zero());
        rootUlibra.build_slot_functional(PlanarOsakaLibraLayout::U_LIBRA_RINGS, 8, ch.alpha_ulibra,
                                         qUl.data());
        for (int r = 0; r < PlanarOsakaLibraLayout::U_LIBRA_RINGS; r++)
            for (int s = 0; s < 8; s++)
                addRingSlot(offLibraBank + r, s, qUl[size_t(r) * 8 + s]);

        vector<K0_36> qUq(size_t(PlanarQuoBankLayout::U_QUO_RINGS) * 8, K0_36::zero());
        rootUquo.build_slot_functional(PlanarQuoBankLayout::U_QUO_RINGS, 6, ch.alpha_uquo, qUq.data());
        for (int r = 0; r < PlanarQuoBankLayout::U_QUO_RINGS; r++)
            for (int s = 0; s < 8; s++)
                addRingSlot(offQuoBank + r, s, qUq[size_t(r) * 8 + s]);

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
                eqP0Rings[r] = ringWt(lay.off_t_prev + r);
            qEv = qEv + rootPre0.contract_verifier_fast_slots(lay.pre0_root_rings, 6, eqP0Rings.data(),
                                                              eqSlot.data(), ch.alpha_pre0_root);
        }

        vector<K0_36> eqURings(lay.u_root_rings);
        for (int r = 0; r < lay.u_root_rings; r++)
            eqURings[r] = ringWt(lay.off_t_prev + r);
        qEv = qEv + rootPrev.contract_verifier_fast_slots(lay.u_root_rings, 6, eqURings.data(),
                                                          eqSlot.data(), ch.alpha_u_root);

        vector<K0_36> eqUlRings(PlanarOsakaLibraLayout::U_LIBRA_RINGS);
        for (int r = 0; r < PlanarOsakaLibraLayout::U_LIBRA_RINGS; r++)
            eqUlRings[r] = ringWt(offLibraBank + r);
        qEv = qEv + rootUlibra.contract_verifier_fast_slots(PlanarOsakaLibraLayout::U_LIBRA_RINGS, 8,
                                                            eqUlRings.data(), eqSlot.data(),
                                                            ch.alpha_ulibra);

        vector<K0_36> eqUqRings(PlanarQuoBankLayout::U_QUO_RINGS);
        for (int r = 0; r < PlanarQuoBankLayout::U_QUO_RINGS; r++)
            eqUqRings[r] = ringWt(offQuoBank + r);
        qEv = qEv + rootUquo.contract_verifier_fast_slots(PlanarQuoBankLayout::U_QUO_RINGS, 6,
                                                          eqUqRings.data(), eqSlot.data(),
                                                          ch.alpha_uquo);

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
    // 1. Sparse `u_1` terms: `(u1FlatRing, elemIn64, wRep[0..4])` (5 planes per coordinate!)
    struct SparseTerm {
        int ring0;
        int elem;
        u64 w[5];
    };
    vector<SparseTerm> u1Sparse;

    // 2. Dense `u_2` ring weights: `[5][r_u2_data * 64]` (`~5.9 MB` per rep = `29.6 MB` total!)
    array<vector<u64>, 5> u2Weights;

    // 3. Dense `aux` (`R_fold` only; `T_u1, T_u2` are ring-committed via `root_u1, root_u2`!): `[5][r_rfold * 64]` (`147 MB` total!)
    array<vector<u64>, 5> rfoldWeights;

    // 4. Shared `65,536`-entry block templates for `Z`:
    //    - `aAdj[0..7][65536]` (`8` B4 NTT frequency adjoint vectors)
    //    - `jAdj[0..4][65536]` (`5` `SharedBlockBin1` 256-row exact-integer adjoint vectors)
    array<vector<u32>, PlanarQuoBankLayout::NUM_V4_SAMPLES> aAdj;
    array<vector<u64>, 5> jAdj;

    //    - Per-block `(t, b, j)` weights `[rep]` for `aAdj[q]` and `jAdj[rep]`:
    //      For column `zCol = z_col_begin + (blkOff[t] + b) * 18 + j`, its 65,536-entry vector is:
    //        `sum_{q=0}^7 wA[rep][zIdx][q] * aAdj[q][i] + wJ[rep][zIdx] * jAdj[rep][i]`
    //        `+ (if row = b*65536 + i < activeWireBox_t: wWireLf[rep][t][j] * (wLeafWeights[t][row >> bL] * eqLaneLf[t][row & mask])`
    //        `                                         + wWireBp[rep][t][j] * (wBpWeights[t][row >> bL] * eqLaneBp[t][row & mask]))`!
    vector<array<array<u64, PlanarQuoBankLayout::NUM_V4_SAMPLES>, 5>> zCoeffA; // [m_z_cols][5][8]
    vector<array<u64, 5>> zCoeffJ;                                              // [m_z_cols][5]
    array<array<array<u64, T_FOLD>, OsakaVk::NUM_TABLES>, 5> zCoeffLeaf;        // [5][19][18] (deprecated by 3-coord split below)
    array<array<array<array<u64, 3>, T_FOLD>, OsakaVk::NUM_TABLES>, 5> zLeafF3; // [5][19][18][3]: multiplies `(fa.a, fa.b, fa.c)` of `wLeaf[w]*eqLaneLf[l]`!
    array<array<array<array<u64, 3>, T_FOLD>, OsakaVk::NUM_TABLES>, 5> zBpF3;   // [5][19][18][3]: multiplies `(fb.a, fb.b, fb.c)` of `topM*wBp[w]*eqLaneBp[l]`!

    // 5. Libra + Quo Bank weights (verified at Terminal Leaf on `u_libra` [490 rings] & `u_quo` [24 rings]!):
    array<vector<u64>, 5> libraWeights; // [5][100 * 64] (first 100 rings = Libra1 + Libra2!)
    array<vector<u64>, 5> quoWeights;   // [5][R_QUO_DATA * 64]
    array<u64, 5> rhsScalars{};         // Exact RHS scalar mod Q36 for `hop0_bridge_evals[rep] + leaf_lq_evals[rep]`!
};

inline void build_osaka_structured_bridge(
    const OsakaVk &vk, const PlanarOsakaHop0Layout &h0,
    const spliff::SharedBlockB4Key &b4Key, const spliff::SharedBlockBin1 &bin1Key,
    const BlockCombineWeights &blkW,
    int bpDepth, int leafDepth,
    Fp3 lambdaBp, const vector<Fp3> &rBp,
    const array<Fp3, OsakaVk::NUM_TABLES> &bpTopMask,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &eqLaneBp,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &eqColBp,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &wBpWeights,
    const array<Fp3, OsakaVk::NUM_TABLES> &targetWitnessBp,
    const array<array<i8, K_COLS * T_FOLD>, OsakaVk::NUM_TABLES> &alphaFold,
    const array<array<Fp3, T_FOLD>, OsakaVk::NUM_TABLES> &aLeaf,
    const array<array<Fp3, T_FOLD>, OsakaVk::NUM_TABLES> &dLeaf,
    const array<Fp3, OsakaVk::NUM_TABLES> &gammaLin,
    const array<Fp3, OsakaVk::NUM_TABLES> &rhoTable,
    Fp3 lambdaLeaf, const vector<Fp3> &rLeaf,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &eqLaneLf,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &wLeafWeights,
    const array<Fp3, OsakaVk::NUM_TABLES> &pubOffA,
    const array<Fp3, OsakaVk::NUM_TABLES> &pubOffD,
    const OsakaZkProof &proof,
    const PostHop0BridgeChallenges &postCh,
    const ScalarBridge5Challenges &sc,
    Hop0StructuredBridge &out) {

    u64 p85[PlanarQuoBankLayout::R_QUO_DATA] = {1ULL};
    for (int l = 1; l < PlanarQuoBankLayout::R_QUO_DATA; l++)
        p85[l] = q36_mul(p85[l - 1], 85ULL);

    const u64 p61ModQ36 = PRIME_P % Q36;
    const int rowElems = 256 * B4_RANK;
    const int cw64 = B4_CW / 64;

    for (int rep = 0; rep < 5; rep++) {
        out.u2Weights[rep].assign(size_t(h0.r_u2_data) * 64, 0ULL);
        out.rfoldWeights[rep].assign(size_t(h0.r_rfold) * 64, 0ULL);
        out.libraWeights[rep].assign(100 * 64, 0ULL);
        out.quoWeights[rep].assign(size_t(PlanarQuoBankLayout::R_QUO_DATA) * 64, 0ULL);
        out.rhsScalars[rep] = 0ULL;
    }
    out.u1Sparse.clear();
    out.zCoeffA.assign(h0.m_z_cols, {});
    out.zCoeffJ.assign(h0.m_z_cols, {});
    out.zLeafF3 = {};
    out.zBpF3 = {};

    auto addPlanar = [&](vector<u64> &dst, int baseRing, int elem, int nPlanes, u64 wt) {
        if (wt == 0)
            return;
        for (int l = 0; l < nPlanes; l++) {
            size_t idx = size_t(baseRing + l) * 64 + elem;
            dst[idx] = q36_add(dst[idx], q36_mul(wt, p85[l]));
        }
    };

    auto addFp3Limbs6 = [&](array<vector<u64>, 5> &dst5, int ring0, int limbFlatOff, Fp3 coeff,
                            int eqBaseIdx) {
        if (coeff.isZero())
            return;
        Fp3 two31 = Fp3::fromU64(1ULL << 31);
        Fp3 cHi = coeff * two31;
        Fp3 bLo[3] = {coeff, {reduceModP(u128(5) * coeff.c), coeff.a, coeff.b},
                      {reduceModP(u128(5) * coeff.b), reduceModP(u128(5) * coeff.c), coeff.a}};
        Fp3 bHi[3] = {cHi, {reduceModP(u128(5) * cHi.c), cHi.a, cHi.b},
                      {reduceModP(u128(5) * cHi.b), reduceModP(u128(5) * cHi.c), cHi.a}};
        for (int rep = 0; rep < 5; rep++) {
            u64 w0 = sc.eqW[rep][eqBaseIdx + 0];
            u64 w1 = sc.eqW[rep][eqBaseIdx + 1];
            u64 w2 = sc.eqW[rep][eqBaseIdx + 2];
            for (int coord = 0; coord < 3; coord++) {
                u64 wLo = q36_reduce(u128(w0) * (bLo[coord].a % Q36) +
                                     u128(w1) * (bLo[coord].b % Q36) +
                                     u128(w2) * (bLo[coord].c % Q36));
                u64 wHi = q36_reduce(u128(w0) * (bHi[coord].a % Q36) +
                                     u128(w1) * (bHi[coord].b % Q36) +
                                     u128(w2) * (bHi[coord].c % Q36));
                int f0 = limbFlatOff + 2 * coord + 0;
                int f1 = limbFlatOff + 2 * coord + 1;
                addPlanar(dst5[rep], ring0 + (f0 / 64) * 5, f0 % 64, 5, wLo);
                addPlanar(dst5[rep], ring0 + (f1 / 64) * 5, f1 % 64, 5, wHi);
            }
        }
    };

    auto addFp3RhsAndQuo = [&](Fp3 rhsVal, int eqBaseIdx) {
        u64 r3[3] = {rhsVal.a % Q36, rhsVal.b % Q36, rhsVal.c % Q36};
        for (int rep = 0; rep < 5; rep++) {
            for (int c = 0; c < 3; c++) {
                u64 w = sc.eqW[rep][eqBaseIdx + c];
                out.rhsScalars[rep] = q36_add(out.rhsScalars[rep], q36_mul(w, r3[c]));
                u64 negW = (w == 0) ? 0ULL : (Q36 - w);
                addPlanar(out.quoWeights[rep], 0, eqBaseIdx + c, PlanarQuoBankLayout::R_QUO_DATA,
                          q36_mul(negW, p61ModQ36));
            }
        }
    };

    // ------------------------------------------------------------------------
    // 1. `(V4)` Certified `Rank = 7` `SharedBlockB4Key` NTT Commitment Equations (`q = 0..7`)
    // ------------------------------------------------------------------------
    array<vector<u32>, PlanarQuoBankLayout::NUM_V4_SAMPLES> bAdj;
    for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
        int pi = postCh.v4Prime[q], rh = postCh.v4RowH[q], ff = postCh.v4FreqF[q];
        u32 p = spliff::P_B4[pi];
        u32 nttRow[256];
        ntt256_unit_row_transpose(b4Key.ntt[pi], ff, nttRow);

        out.aAdj[q].resize(H_BLK);
        for (int r = 0; r < 256; r++) {
            u64 af = b4Key.freq[size_t(pi * 256 + r) * rowElems + rh * 256 + ff];
            for (int j = 0; j < 256; j++)
                out.aAdj[q][r * 256 + j] = u32((af * nttRow[j]) % p);
        }
        bAdj[q].resize(size_t(B4_BLIND_RINGS) * 256);
        for (int r = 0; r < B4_BLIND_RINGS; r++) {
            u64 bf = b4Key.blind_freq[size_t(pi * B4_BLIND_RINGS + r) * rowElems + rh * 256 + ff];
            for (int j = 0; j < 256; j++)
                bAdj[q][r * 256 + j] = u32((bf * nttRow[j]) % p);
        }

        u64 pModQ36 = u64(p) % Q36;
        for (int rep = 0; rep < 5; rep++) {
            u64 wEq = sc.eqW[rep][q];
            u64 negW = (wEq == 0) ? 0ULL : (Q36 - wEq);
            addPlanar(out.quoWeights[rep], 0, q, PlanarQuoBankLayout::R_QUO_DATA,
                      q36_mul(negW, pModQ36));
        }

        int cwIdx = pi * rowElems + rh * 256 + ff;
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            for (int j = 0; j < T_FOLD; j++) {
                i64 wTj = postCh.v4TjW[q][t * T_FOLD + j];
                if (wTj == 0)
                    continue;
                u64 wTjQ = q36_from_i64(wTj);

                // `Z` blocks of `(t, j)`:
                for (int b = 0; b < h0.nBlks[t]; b++) {
                    int zColIdx = (h0.blkOff[t] + b) * T_FOLD + j;
                    u64 wbQ = q36_mul(wTjQ, u64(blkW.wBlkC[t][b]));
                    for (int rep = 0; rep < 5; rep++)
                        out.zCoeffA[zColIdx][rep][q] =
                            q36_add(out.zCoeffA[zColIdx][rep][q], q36_mul(sc.eqW[rep][q], wbQ));
                }

                // `R_fold` of `(t, j)`:
                int rfRing0 = (t * T_FOLD + j) * (B4_BLIND_RINGS * 4) * 6;
                for (int rg = 0; rg < B4_BLIND_RINGS * 4; rg++) {
                    for (int e = 0; e < 64; e++) {
                        u64 bVal = q36_mul(wTjQ, bAdj[q][rg * 64 + e]);
                        for (int rep = 0; rep < 5; rep++)
                            addPlanar(out.rfoldWeights[rep], rfRing0 + rg * 6, e, 6,
                                      q36_mul(sc.eqW[rep][q], bVal));
                    }
                }
            }

            // `- sum_{j < 18} wTj * alphaFold[t][col, j] * C^(t)_{col}[cwIdx]`:
            for (int col = 0; col < K_COLS; col++) {
                i64 alphaSum = 0;
                for (int j = 0; j < T_FOLD; j++)
                    alphaSum += i64(postCh.v4TjW[q][t * T_FOLD + j]) *
                                i64(alphaFold[t][col * T_FOLD + j]);
                if (alphaSum == 0)
                    continue;
                u64 negAs = q36_from_i64(-alphaSum);
                Hop0StructuredBridge::SparseTerm st{};
                st.ring0 = ((t * K_COLS + col) * cw64 + (cwIdx / 64)) * 5;
                st.elem = cwIdx % 64;
                for (int rep = 0; rep < 5; rep++)
                    st.w[rep] = q36_mul(sc.eqW[rep][q], negAs);
                out.u1Sparse.push_back(st);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. `(V5)` Certified `R = 256`-Row Exact-Integer `SharedBlockBin1` (`0` quotient!)
    // ------------------------------------------------------------------------
    for (int rep = 0; rep < 5; rep++) {
        out.jAdj[rep].assign(H_BLK, 0ULL);
        for (int r = 0; r < BIN1_ROWS; r++) {
            u64 wr = sc.v5Row[rep][r];
            u64 negWr = (wr == 0) ? 0ULL : (Q36 - wr);
            const u32 *xr = bin1Key.raw.p + size_t(r) * 2 * 2048;
            const u32 *dr = xr + 2048;
            for (int w = 0; w < 2048; w++) {
                u32 pos = xr[w] & ~dr[w];
                u32 neg = dr[w] & ~xr[w];
                int base = w * 32;
                while (pos) {
                    int b = std::countr_zero(pos);
                    out.jAdj[rep][base + b] = q36_add(out.jAdj[rep][base + b], wr);
                    pos &= pos - 1;
                }
                while (neg) {
                    int b = std::countr_zero(neg);
                    out.jAdj[rep][base + b] = q36_add(out.jAdj[rep][base + b], negWr);
                    neg &= neg - 1;
                }
            }
        }

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            for (int j = 0; j < T_FOLD; j++) {
                u64 wTj = sc.v5Tj[rep][t * T_FOLD + j];
                for (int b = 0; b < h0.nBlks[t]; b++) {
                    int zColIdx = (h0.blkOff[t] + b) * T_FOLD + j;
                    u64 wb = q36_mul(wTj, q36_from_i64(blkW.wBlkY[t][b]));
                    out.zCoeffJ[zColIdx][rep] = q36_add(out.zCoeffJ[zColIdx][rep], wb);
                }
            }
            for (int col = 0; col < K_COLS; col++) {
                u64 aSum = 0ULL;
                for (int j = 0; j < T_FOLD; j++) {
                    u64 alQ = q36_from_i64(alphaFold[t][col * T_FOLD + j]);
                    aSum = q36_add(aSum, q36_mul(sc.v5Tj[rep][t * T_FOLD + j], alQ));
                }
                u64 negAs = (aSum == 0) ? 0ULL : (Q36 - aSum);
                int yBase = h0.off_y_ring + ((t * K_COLS + col) * 4) * 5;
                for (int rg = 0; rg < 4; rg++)
                    for (int e = 0; e < 64; e++)
                        addPlanar(out.u2Weights[rep], yBase + rg * 5, e, 5,
                                  q36_mul(negAs, sc.v5Row[rep][rg * 64 + e]));
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. `q = 8..13`: `Libra1` Cubic Sumcheck Initial Claim & Endpoint Evaluation
    // ------------------------------------------------------------------------
    addFp3RhsAndQuo(proof.bpMaskedClaim, 8);
    addFp3RhsAndQuo(proof.bpPortEvals.back(), 11);
    Fp3 p2Bp = LibraMaskFp3::pow2Fp3(bpDepth - 1);
    for (int k = 0; k < bpDepth; k++) {
        Fp3 rk = rBp[k], rk2 = rk * rk, rk3 = rk2 * rk;
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 0) * 6, lambdaBp * (p2Bp + p2Bp), 8);
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 1) * 6, lambdaBp * p2Bp, 8);
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 2) * 6, lambdaBp * p2Bp, 8);
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 3) * 6, lambdaBp * p2Bp, 8);

        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 0) * 6, Fp3::one(), 11);
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 1) * 6, rk, 11);
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 2) * 6, rk2, 11);
        addFp3Limbs6(out.libraWeights, 0, (k * 4 + 3) * 6, rk3, 11);
    }

    // ------------------------------------------------------------------------
    // 4. `q = 14..19`: Combined `V6 + V7` Gram Target + `Libra2` Sum & Endpoint
    // ------------------------------------------------------------------------
    addFp3RhsAndQuo(proof.leafMaskedClaim, 14);
    addFp3RhsAndQuo(proof.leafEndValues[OsakaVk::NUM_TABLES * 2], 17);
    Fp3 p2Lf = LibraMaskFp3::pow2Fp3(leafDepth - 1);
    for (int k = 0; k < leafDepth; k++) {
        Fp3 rk = rLeaf[k], rk2 = rk * rk;
        addFp3Limbs6(out.libraWeights, PlanarOsakaLibraLayout::OFF_LIBRA2, (k * 3 + 0) * 6,
                     lambdaLeaf * (p2Lf + p2Lf), 14);
        addFp3Limbs6(out.libraWeights, PlanarOsakaLibraLayout::OFF_LIBRA2, (k * 3 + 1) * 6,
                     lambdaLeaf * p2Lf, 14);
        addFp3Limbs6(out.libraWeights, PlanarOsakaLibraLayout::OFF_LIBRA2, (k * 3 + 2) * 6,
                     lambdaLeaf * p2Lf, 14);

        addFp3Limbs6(out.libraWeights, PlanarOsakaLibraLayout::OFF_LIBRA2, (k * 3 + 0) * 6,
                     Fp3::one(), 17);
        addFp3Limbs6(out.libraWeights, PlanarOsakaLibraLayout::OFF_LIBRA2, (k * 3 + 1) * 6, rk, 17);
        addFp3Limbs6(out.libraWeights, PlanarOsakaLibraLayout::OFF_LIBRA2, (k * 3 + 2) * 6, rk2, 17);
    }

    const int gUpper = K_COLS * (K_COLS + 1) / 2;
    const int gBlocks64PerTbl = (gUpper + 63) / 64;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        array<Fp3, K_COLS> uA{}, uD{};
        for (int c = 0; c < K_COLS; c++) {
            Fp3 sa = Fp3::zero(), sd = Fp3::zero();
            for (int j = 0; j < T_FOLD; j++) {
                int al = alphaFold[t][c * T_FOLD + j];
                sa = sa + aLeaf[t][j].scaleInt(al);
                sd = sd + dLeaf[t][j].scaleInt(al);
            }
            uA[c] = sa;
            uD[c] = sd;
        }
        int gTblRing0 = h0.off_g_ring + t * gBlocks64PerTbl * 5;
        int gIdx = 0;
        for (int r = 0; r < K_COLS; r++) {
            for (int c = r; c < K_COLS; c++) {
                Fp3 wG = rhoTable[t] * ((r == c) ? (uA[r] * (uD[r] - gammaLin[t]))
                                                 : (uA[r] * uD[c] + uA[c] * uD[r]));
                u64 g3[3] = {wG.a % Q36, wG.b % Q36, wG.c % Q36};
                int rb = gTblRing0 + (gIdx / 64) * 5;
                int el = gIdx % 64;
                for (int rep = 0; rep < 5; rep++) {
                    u64 tot = q36_reduce(u128(sc.eqW[rep][14]) * g3[0] +
                                         u128(sc.eqW[rep][15]) * g3[1] +
                                         u128(sc.eqW[rep][16]) * g3[2]);
                    addPlanar(out.u2Weights[rep], rb, el, 5, tot);
                }
                gIdx++;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5. `q = 20..22`: LogUp + PolyCarry Point Evaluation Claim (`<eqColBp[t], Y_E^(t)> == targetWitnessBp[t]`)
    // ------------------------------------------------------------------------
    Fp3 yeRhs = Fp3::zero();
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        yeRhs = yeRhs + postCh.mixYeClaim[t] * targetWitnessBp[t];
        for (int col = 0; col < K_COLS; col++) {
            int limbOff = (t * K_COLS + col) * 6;
            addFp3Limbs6(out.u2Weights, h0.off_ye_ring, limbOff,
                         postCh.mixYeClaim[t] * eqColBp[t][col], 20);
        }
    }
    addFp3RhsAndQuo(yeRhs, 20);

    // ------------------------------------------------------------------------
    // 6. `q = 23..28`: `(V8)` Kronecker Reverse-DAG `L_t^T eq(rLeaf)` Transpose Tie against `Z`
    //    AND `q = 29..31`: Fable §B.3 Evaluation-Row Fold Tie `E_bp * Z == Y_E * Alpha`!
    // ------------------------------------------------------------------------
    Fp3 v8RhsA = Fp3::zero(), v8RhsD = Fp3::zero();
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        v8RhsA = v8RhsA + postCh.mixV8A[t] * (proof.leafEndValues[2 * t] - pubOffA[t]);
        v8RhsD = v8RhsD + postCh.mixV8D[t] * (proof.leafEndValues[2 * t + 1] - pubOffD[t]);

        // Subtract `(Y_E^(t) * Alpha_t)_j` for `q = 29..31`:
        for (int col = 0; col < K_COLS; col++) {
            Fp3 negAlphaMix = Fp3::zero();
            for (int j = 0; j < T_FOLD; j++)
                negAlphaMix = negAlphaMix -
                              postCh.mixB3Fold[t][j].scaleInt(alphaFold[t][col * T_FOLD + j]);
            int limbOff = (t * K_COLS + col) * 6;
            addFp3Limbs6(out.u2Weights, h0.off_ye_ring, limbOff, negAlphaMix, 29);
        }

        // Record `Z_{t, j}` Fp3 multipliers for `(V8)_A`, `(V8)_D`, and `Fable §B.3`:
        // Note: for any `Fp3` product `(M * W_row)` where `M` depends ONLY on `(t, j)` and `W_row`
        // depends on `(wWire, lane)`, `(M * W_row).{a, b, c}` is an `F_p`-linear function of `W_row.{a, b, c}`:
        //   `(M * W).a = M.a * W.a + 5*M.c * W.b + 5*M.b * W.c`
        //   `(M * W).b = M.b * W.a +   M.a * W.b + 5*M.c * W.c`
        //   `(M * W).c = M.c * W.a +   M.b * W.b +   M.a * W.c`!
        auto accumF3MulWeights = [&](Fp3 M, int eqIdx, array<array<u64, 3>, 5> &dstRep) {
            u64 mMat[3][3] = {
                {M.a % Q36, reduceModP(u128(5) * M.c) % Q36, reduceModP(u128(5) * M.b) % Q36},
                {M.b % Q36, M.a % Q36, reduceModP(u128(5) * M.c) % Q36},
                {M.c % Q36, M.b % Q36, M.a % Q36},
            };
            for (int rep = 0; rep < 5; rep++) {
                u64 ew0 = sc.eqW[rep][eqIdx + 0];
                u64 ew1 = sc.eqW[rep][eqIdx + 1];
                u64 ew2 = sc.eqW[rep][eqIdx + 2];
                for (int wc = 0; wc < 3; wc++) {
                    u64 addW = q36_reduce(u128(ew0) * mMat[0][wc] + u128(ew1) * mMat[1][wc] +
                                          u128(ew2) * mMat[2][wc]);
                    dstRep[rep][wc] = q36_add(dstRep[rep][wc], addW);
                }
            }
        };

        Fp3 topLf = Fp3::one();
        int bL = int(proof.log2Lanes[t]);
        int wB = int(std::bit_width(unsigned(std::max<u32>(1, vk.tables[t].n - 1))));
        for (int k = bL + wB; k < leafDepth; k++)
            topLf = topLf * (Fp3::one() - rLeaf[k]);

        for (int j = 0; j < T_FOLD; j++) {
            array<array<u64, 3>, 5> lfW{}, bpW{};
            accumF3MulWeights(postCh.mixV8A[t] * topLf * aLeaf[t][j], 23, lfW);
            accumF3MulWeights(postCh.mixV8D[t] * topLf * dLeaf[t][j], 26, lfW);
            accumF3MulWeights(postCh.mixB3Fold[t][j] * bpTopMask[t], 29, bpW);
            for (int rep = 0; rep < 5; rep++) {
                out.zLeafF3[rep][t][j] = lfW[rep];
                out.zBpF3[rep][t][j] = bpW[rep];
            }
        }
    }
    addFp3RhsAndQuo(v8RhsA, 23);
    addFp3RhsAndQuo(v8RhsD, 26);
    addFp3RhsAndQuo(Fp3::zero(), 29);

    // `q = 32..37`: zero-check quotient slots (`0 == PRIME_P * Q_q` forces `Q_q == 0`):
    for (int q = 32; q < PlanarQuoBankLayout::NUM_QUO_SCALARS; q++) {
        for (int rep = 0; rep < 5; rep++) {
            u64 w = sc.eqW[rep][q];
            u64 negW = (w == 0) ? 0ULL : (Q36 - w);
            addPlanar(out.quoWeights[rep], 0, q, PlanarQuoBankLayout::R_QUO_DATA,
                      q36_mul(negW, p61ModQ36));
        }
    }

    (void)eqLaneBp;
    (void)wBpWeights;
    (void)eqLaneLf;
    (void)wLeafWeights;
}

// ============================================================================
// Hop-0 Equations Builder (Prover `q_table` OR Sublinear Verifier `q_eval`!)
// ============================================================================
inline void build_osaka_hop0_equations(
    const OsakaVk &vk, const PlanarOsakaHop0Layout &h0, const OuterStepSpec &s0,
    const OuterPublicKeys &pk,
    const array<u8, OsakaVk::NUM_TABLES> &log2Lanes,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &eqLaneLf,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &wLeafWeights,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &eqLaneBp,
    const array<vector<Fp3>, OsakaVk::NUM_TABLES> &wBpWeights,
    const Hop0StructuredBridge &br,
    const vector<array<K0_36, 8>> &alphaColU1 /* [8][8] */,
    const vector<array<K0_36, 8>> &alphaRootU1 /* [6][8] */,
    const vector<array<K0_36, 8>> &alphaColU2 /* [8][8] */,
    const vector<array<K0_36, 8>> &alphaRootU2 /* [6][8] */,
    const vector<array<K0_36, 8>> &alphaHop0 /* [9][8] */,
    const vector<array<K0_36, 8>> &alphaRoot0 /* [6][8] */,
    const array<K0_36, 5> &muRep,
    const array<u64, 6 * 64> &u1PreJ,
    const array<u64, 6 * 64> &u2PostJ,
    const array<u64, 6 * 64> &uRoot0,
    const array<K0_36, 5> &hop0BridgeFull,
    vector<K0_36> *proverQOut,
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

    // `u_pre0_root` commits `(T_hop0, 6 LHL rings)` prior to `postCh`, freezing all Hop-0 columns.
    // Hop 1 verifies both `u_pre0_root` and `hops[0].u_root` on the shared `T_hop0` rings in `u_in_0`.
    (void)alphaHop0;
    (void)alphaRoot0;
    (void)uRoot0;

    K0_36 rhs = K0_36::zero();
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            K0_36 u1Ks, u2Ks;
            std::copy_n(&u1PreJ[(k * 8 + s) * 8], 8, u1Ks.c.data());
            std::copy_n(&u2PostJ[(k * 8 + s) * 8], 8, u2Ks.c.data());
            rhs = rhs + alphaRootU1[k][s] * u1Ks + alphaRootU2[k][s] * u2Ks;
        }
    for (int rep = 0; rep < 5; rep++)
        rhs = rhs + muRep[rep] * hop0BridgeFull[rep];
    targetOut = rhs;

    // Column weight multipliers for `col_u1` (`c = 0 .. m_u1_cols-1`) and `col_u2` (`c = 0 .. m_u2_cols-1`):
    // Using deterministic powers `gammaCol1^c`, `gammaCol2^c` derived from `alphaColU1[0][0]` / `alphaColU2[0][0]`:
    vector<K0_36> colW1(h0.m_u1_cols), colW2(h0.m_u2_cols);
    {
        K0_36 g1 = alphaColU1[0][1] + K0_36::one(), cur1 = K0_36::one();
        for (int c = 0; c < h0.m_u1_cols; c++) {
            colW1[c] = cur1;
            cur1 = cur1 * g1;
        }
        K0_36 g2 = alphaColU2[0][1] + K0_36::one(), cur2 = K0_36::one();
        for (int c = 0; c < h0.m_u2_cols; c++) {
            colW2[c] = cur2;
            cur2 = cur2 * g2;
        }
    }

    int otpU2Ring = h0.off_otp_ring + h0.r_u2_otp - 1;

    if (proverQOut) {
        proverQOut->assign(1ULL << nVars0, K0_36::zero());
        auto addSlot = [&](int col, int rIn, int s, const K0_36 &wt) {
            size_t idx = (((size_t(col) << bitsR0) + size_t(rIn)) << 3) | size_t(s);
            (*proverQOut)[idx] = (*proverQOut)[idx] + wt;
        };
        auto addAuxRingSlot = [&](int auxRing, int s, const K0_36 &wt) {
            int col = h0.aux_col_begin + (auxRing / dpc);
            int rIn = auxRing % dpc;
            addSlot(col, rIn, s, wt);
        };

        // 1. `root_u1` on `T_u1` (`off_tu1_ring .. + u1_root_in_rings`) & `root_u2` on `T_u2`:
        vector<K0_36> qRu1(size_t(h0.u1_root_in_rings) * 8, K0_36::zero());
        pk.root_u1.build_slot_functional(h0.u1_root_in_rings, 6, alphaRootU1, qRu1.data());
        for (int r = 0; r < h0.u1_root_in_rings; r++)
            for (int s = 0; s < 8; s++)
                addAuxRingSlot(h0.off_tu1_ring + r, s, qRu1[size_t(r) * 8 + s]);

        vector<K0_36> qRu2(size_t(h0.u2_root_in_rings) * 8, K0_36::zero());
        pk.root_u2.build_slot_functional(h0.u2_root_in_rings, 6, alphaRootU2, qRu2.data());
        for (int r = 0; r < h0.u2_root_in_rings; r++)
            for (int s = 0; s < 8; s++)
                addAuxRingSlot(h0.off_tu2_ring + r, s, qRu2[size_t(r) * 8 + s]);

        // 2. `col_u1` homomorphism: `sum_c colW1[c] * (A_col1 * W_u1[c] - T_u1[c]) == 0`:
        vector<K0_36> qCu1(size_t(s0.r_col) * 8, K0_36::zero());
        pk.col_u1.build_slot_functional(s0.r_col, 8, alphaColU1, qCu1.data());
        for (int c = 0; c < h0.m_u1_cols; c++) {
            for (int r = 0; r < s0.r_col; r++)
                for (int s = 0; s < 8; s++)
                    addSlot(c, r, s, colW1[c] * qCu1[size_t(r) * 8 + s]);
            for (int k = 0; k < 8; k++) {
                int ring0 = h0.off_tu1_ring + (c * 8 + k) * 6;
                for (int s = 0; s < 8; s++) {
                    K0_36 negW = K0_36::zero() - (colW1[c] * alphaColU1[k][s]);
                    for (int l = 0; l < 6; l++)
                        addAuxRingSlot(ring0 + l, s, negW.scale(p85[l]));
                }
            }
        }

        // 3. `col_u2` homomorphism: `sum_c colW2[c] * (A_col2 * W_u2[c] - T_u2[c]) == 0`:
        vector<K0_36> qCu2(size_t(s0.r_col) * 8, K0_36::zero());
        pk.col_u2.build_slot_functional(s0.r_col, 8, alphaColU2, qCu2.data());
        for (int c = 0; c < h0.m_u2_cols; c++) {
            int col = h0.u2_col_begin + c;
            for (int r = 0; r < s0.r_col; r++)
                for (int s = 0; s < 8; s++)
                    addSlot(col, r, s, colW2[c] * qCu2[size_t(r) * 8 + s]);
            for (int k = 0; k < 8; k++) {
                int ring0 = h0.off_tu2_ring + (c * 8 + k) * 6;
                for (int s = 0; s < 8; s++) {
                    K0_36 negW = K0_36::zero() - (colW2[c] * alphaColU2[k][s]);
                    for (int l = 0; l < 6; l++)
                        addAuxRingSlot(ring0 + l, s, negW.scale(p85[l]));
                }
            }
        }

        // 4. Scalar-bridge `muRep[0..4]` dual `K0_36` weights across `u_1`, `u_2`, `Z`, `R_fold`, + OTP!
        //    Notice: for any ring with 64 scalar weights `v_0[0..63], ..., v_4[0..63]`, by `F_{Q36}`-linearity
        //    of `vec64ToK0Dual36`, `sum_{rep=0}^4 muRep[rep] * dual(v_rep)[s]`!
        // (a) Sparse `u_1`:
        {
            // Accumulate sparse `u_1` terms into a compact map of touched rings!
            std::map<int, array<array<u64, 64>, 5>> touchedU1;
            for (const auto &st : br.u1Sparse) {
                for (int l = 0; l < 5; l++) {
                    auto &arr5 = touchedU1[st.ring0 + l];
                    for (int rep = 0; rep < 5; rep++)
                        arr5[rep][st.elem] =
                            q36_add(arr5[rep][st.elem], q36_mul(st.w[rep], p85[l]));
                }
            }
            for (const auto &[u1Ring, arr5] : touchedU1) {
                int col = u1Ring / dpc, rIn = u1Ring % dpc;
                for (int rep = 0; rep < 5; rep++) {
                    auto du = vec64ToK0Dual36(ring, arr5[rep].data());
                    for (int s = 0; s < 8; s++)
                        addSlot(col, rIn, s, muRep[rep] * du[s]);
                }
            }
        }

        // (b) Dense `u_2` + OTP on `otpU2Ring`:
        par(12, [&](int tid) {
            int r0 = (h0.r_u2_data * tid) / 12, r1 = (h0.r_u2_data * (tid + 1)) / 12;
            for (int ur = r0; ur < r1; ur++) {
                int col = h0.u2_col_begin + (ur / dpc), rIn = ur % dpc;
                size_t idx0 = (((size_t(col) << bitsR0) + size_t(rIn)) << 3);
                for (int rep = 0; rep < 5; rep++) {
                    const u64 *v64 = &br.u2Weights[rep][size_t(ur) * 64];
                    bool any = false;
                    for (int j = 0; j < 64; j++)
                        any |= (v64[j] != 0);
                    if (!any)
                        continue;
                    auto du = vec64ToK0Dual36(ring, v64);
                    for (int s = 0; s < 8; s++)
                        (*proverQOut)[idx0 + s] = (*proverQOut)[idx0 + s] + muRep[rep] * du[s];
                }
            }
        });
        {
            int col = h0.u2_col_begin + (otpU2Ring / dpc), rIn = otpU2Ring % dpc;
            for (int rep = 0; rep < 5; rep++)
                addSlot(col, rIn, rep, muRep[rep]); // full K0_36 OTP slot `rep`!
        }

        // (c) Dense `R_fold` (`0 .. r_rfold - 1` inside `aux`):
        par(12, [&](int tid) {
            int r0 = (h0.r_rfold * tid) / 12, r1 = (h0.r_rfold * (tid + 1)) / 12;
            for (int ar = r0; ar < r1; ar++) {
                int col = h0.aux_col_begin + (ar / dpc), rIn = ar % dpc;
                size_t idx0 = (((size_t(col) << bitsR0) + size_t(rIn)) << 3);
                for (int rep = 0; rep < 5; rep++) {
                    const u64 *v64 = &br.rfoldWeights[rep][size_t(ar) * 64];
                    bool any = false;
                    for (int j = 0; j < 64; j++)
                        any |= (v64[j] != 0);
                    if (!any)
                        continue;
                    auto du = vec64ToK0Dual36(ring, v64);
                    for (int s = 0; s < 8; s++)
                        (*proverQOut)[idx0 + s] = (*proverQOut)[idx0 + s] + muRep[rep] * du[s];
                }
            }
        });

        // (d) Block-aligned `Z` (`m_z_cols` columns, 1024 x 3 planes = 3,072 rings per column!):
        //     Pre-transform `aAdj[0..7]` and `jAdj[0..4]` into `1024` dual-slot rings once.
        //     so each `Z` column is a pure `K0_36` linear combination + wire weights!
        array<vector<array<K0_36, 8>>, PlanarQuoBankLayout::NUM_V4_SAMPLES> aDual1024;
        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
            aDual1024[q].resize(1024);
            par(16, [&](int c) {
                u64 v64[64];
                for (int rb = c * 64; rb < (c + 1) * 64; rb++) {
                    for (int e = 0; e < 64; e++)
                        v64[e] = br.aAdj[q][rb * 64 + e] % Q36;
                    aDual1024[q][rb] = vec64ToK0Dual36(ring, v64);
                }
            });
        }
        array<vector<array<K0_36, 8>>, 5> jDual1024;
        for (int rep = 0; rep < 5; rep++) {
            jDual1024[rep].resize(1024);
            par(16, [&](int c) {
                for (int rb = c * 64; rb < (c + 1) * 64; rb++)
                    jDual1024[rep][rb] = vec64ToK0Dual36(ring, &br.jAdj[rep][rb * 64]);
            });
        }

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            const u32 nW = vk.tables[t].n;
            const int bL = int(log2Lanes[t]);
            const int lanes = 1 << bL;
            const int laneMask = lanes - 1;
            const int mRows = int(nW) * lanes;

            // Precompute per-block `1024` dual rings for `wLeaf * eqLaneLf` (3 coords) & `wBp * eqLaneBp` (3 coords):
            for (int b = 0; b < h0.nBlks[t]; b++) {
                vector<array<array<K0_36, 8>, 3>> lfDual(1024), bpDual(1024);
                vector<u8> hasWire(1024, 0);
                par(16, [&](int chunk) {
                    u64 lf64[3][64], bp64[3][64];
                    for (int rb = chunk * 64; rb < (chunk + 1) * 64; rb++) {
                        int row0 = b * H_BLK + rb * 64;
                        if (row0 >= mRows)
                            continue;
                        hasWire[rb] = 1;
                        for (int c = 0; c < 3; c++) {
                            std::fill_n(lf64[c], 64, 0ULL);
                            std::fill_n(bp64[c], 64, 0ULL);
                        }
                        for (int e = 0; e < 64; e++) {
                            int row = row0 + e;
                            if (row >= mRows)
                                break;
                            u32 wWire = u32(row >> bL);
                            int lane = row & laneMask;
                            Fp3 fl = wLeafWeights[t][wWire] * eqLaneLf[t][lane];
                            Fp3 fb = wBpWeights[t][wWire] * eqLaneBp[t][lane];
                            lf64[0][e] = fl.a % Q36;
                            lf64[1][e] = fl.b % Q36;
                            lf64[2][e] = fl.c % Q36;
                            bp64[0][e] = fb.a % Q36;
                            bp64[1][e] = fb.b % Q36;
                            bp64[2][e] = fb.c % Q36;
                        }
                        for (int c = 0; c < 3; c++) {
                            lfDual[rb][c] = vec64ToK0Dual36(ring, lf64[c]);
                            bpDual[rb][c] = vec64ToK0Dual36(ring, bp64[c]);
                        }
                    }
                });

                par(T_FOLD, [&](int j) {
                    int zIdx = (h0.blkOff[t] + b) * T_FOLD + j;
                    int col = h0.z_col_begin + zIdx;

                    K0_36 wAq[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
                    for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++)
                        for (int rep = 0; rep < 5; rep++)
                            wAq[q] = wAq[q] + muRep[rep].scale(br.zCoeffA[zIdx][rep][q]);

                    K0_36 wJRep[5]{};
                    for (int rep = 0; rep < 5; rep++)
                        wJRep[rep] = muRep[rep].scale(br.zCoeffJ[zIdx][rep]);

                    K0_36 wLfC[3]{}, wBpC[3]{};
                    for (int c = 0; c < 3; c++)
                        for (int rep = 0; rep < 5; rep++) {
                            wLfC[c] = wLfC[c] + muRep[rep].scale(br.zLeafF3[rep][t][j][c]);
                            wBpC[c] = wBpC[c] + muRep[rep].scale(br.zBpF3[rep][t][j][c]);
                        }

                    for (int rb = 0; rb < 1024; rb++) {
                        array<K0_36, 8> baseS{};
                        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++)
                            for (int s = 0; s < 8; s++)
                                baseS[s] = baseS[s] + wAq[q] * aDual1024[q][rb][s];
                        for (int rep = 0; rep < 5; rep++)
                            for (int s = 0; s < 8; s++)
                                baseS[s] = baseS[s] + wJRep[rep] * jDual1024[rep][rb][s];
                        if (hasWire[rb]) {
                            for (int c = 0; c < 3; c++)
                                for (int s = 0; s < 8; s++)
                                    baseS[s] = baseS[s] + wLfC[c] * lfDual[rb][c][s] +
                                               wBpC[c] * bpDual[rb][c][s];
                        }
                        for (int l = 0; l < 3; l++) {
                            size_t idx0 = (((size_t(col) << bitsR0) + size_t(rb * 3 + l)) << 3);
                            for (int s = 0; s < 8; s++)
                                (*proverQOut)[idx0 + s] =
                                    (*proverQOut)[idx0 + s] + baseS[s].scale(p85[l]);
                        }
                    }
                });
            }
        }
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

        // 1. `root_u1` & `root_u2`:
        vector<K0_36> eqRu1(h0.u1_root_in_rings), eqRu2(h0.u2_root_in_rings);
        for (int r = 0; r < h0.u1_root_in_rings; r++)
            eqRu1[r] = auxRingWt(h0.off_tu1_ring + r);
        for (int r = 0; r < h0.u2_root_in_rings; r++)
            eqRu2[r] = auxRingWt(h0.off_tu2_ring + r);
        qEv = qEv + pk.root_u1.contract_verifier_fast_slots(h0.u1_root_in_rings, 6, eqRu1.data(),
                                                            eqSlot.data(), alphaRootU1) +
              pk.root_u2.contract_verifier_fast_slots(h0.u2_root_in_rings, 6, eqRu2.data(),
                                                      eqSlot.data(), alphaRootU2);

        // 2. `col_u1` (`1` single shared `A_col1` contraction across all `444` columns!):
        K0_36 sumCol1 = K0_36::zero();
        for (int c = 0; c < h0.m_u1_cols; c++)
            sumCol1 = sumCol1 + colW1[c] * eqC[c];
        qEv = qEv + sumCol1 * pk.col_u1.contract_verifier_fast_slots(s0.r_col, 8, eqR.data(),
                                                                     eqSlot.data(), alphaColU1);
        for (int c = 0; c < h0.m_u1_cols; c++)
            for (int k = 0; k < 8; k++) {
                int ring0 = h0.off_tu1_ring + (c * 8 + k) * 6;
                K0_36 rg = K0_36::zero();
                for (int l = 0; l < 6; l++)
                    rg = rg + auxRingWt(ring0 + l).scale(p85[l]);
                K0_36 ss = K0_36::zero();
                for (int s = 0; s < 8; s++)
                    ss = ss + eqSlot[s] * alphaColU1[k][s];
                qEv = qEv - colW1[c] * rg * ss;
            }

        // 3. `col_u2` (`1` single shared `A_col2` contraction across all `49` columns!):
        K0_36 sumCol2 = K0_36::zero();
        for (int c = 0; c < h0.m_u2_cols; c++)
            sumCol2 = sumCol2 + colW2[c] * eqC[h0.u2_col_begin + c];
        qEv = qEv + sumCol2 * pk.col_u2.contract_verifier_fast_slots(s0.r_col, 8, eqR.data(),
                                                                     eqSlot.data(), alphaColU2);
        for (int c = 0; c < h0.m_u2_cols; c++)
            for (int k = 0; k < 8; k++) {
                int ring0 = h0.off_tu2_ring + (c * 8 + k) * 6;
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

        // (a) Sparse `u_1`:
        for (const auto &st : br.u1Sparse) {
            K0_36 elemFactor = K0_36::zero();
            for (int rep = 0; rep < 5; rep++)
                elemFactor = elemFactor + eqC64Rep[rep][st.elem].scale(st.w[rep]);
            for (int l = 0; l < 5; l++) {
                int u1Ring = st.ring0 + l;
                int col = u1Ring / dpc, rIn = u1Ring % dpc;
                qEv = qEv + (eqC[col] * eqR[rIn]) * elemFactor.scale(p85[l]);
            }
        }

        // (b) Dense `u_2` + OTP:
        {
            vector<K0_36> parts(12, K0_36::zero());
            par(12, [&](int tid) {
                int r0 = (h0.r_u2_data * tid) / 12, r1 = (h0.r_u2_data * (tid + 1)) / 12;
                K0_36 acc = K0_36::zero();
                for (int ur = r0; ur < r1; ur++) {
                    int col = h0.u2_col_begin + (ur / dpc), rIn = ur % dpc;
                    K0_36 rw = eqC[col] * eqR[rIn];
                    K0_36 cSum = K0_36::zero();
                    bool any = false;
                    for (int rep = 0; rep < 5; rep++) {
                        const u64 *rc = &br.u2Weights[rep][size_t(ur) * 64];
                        for (int j = 0; j < 64; j++)
                            if (rc[j] != 0) {
                                cSum = cSum + eqC64Rep[rep][j].scale(rc[j]);
                                any = true;
                            }
                    }
                    if (any)
                        acc = acc + rw * cSum;
                }
                parts[tid] = acc;
            });
            for (const auto &pt : parts)
                qEv = qEv + pt;

            int oCol = h0.u2_col_begin + (otpU2Ring / dpc), oRin = otpU2Ring % dpc;
            K0_36 oRw = eqC[oCol] * eqR[oRin];
            for (int rep = 0; rep < 5; rep++)
                qEv = qEv + oRw * muRep[rep] * eqSlot[rep];
        }

        // (c) Dense `R_fold`:
        {
            vector<K0_36> parts(12, K0_36::zero());
            par(12, [&](int tid) {
                int r0 = (h0.r_rfold * tid) / 12, r1 = (h0.r_rfold * (tid + 1)) / 12;
                K0_36 acc = K0_36::zero();
                for (int ar = r0; ar < r1; ar++) {
                    K0_36 rw = auxRingWt(ar);
                    K0_36 cSum = K0_36::zero();
                    bool any = false;
                    for (int rep = 0; rep < 5; rep++) {
                        const u64 *rc = &br.rfoldWeights[rep][size_t(ar) * 64];
                        for (int j = 0; j < 64; j++)
                            if (rc[j] != 0) {
                                cSum = cSum + eqC64Rep[rep][j].scale(rc[j]);
                                any = true;
                            }
                    }
                    if (any)
                        acc = acc + rw * cSum;
                }
                parts[tid] = acc;
            });
            for (const auto &pt : parts)
                qEv = qEv + pt;
        }

        // (d) Kronecker contraction of the folded columns:
        //     Notice every `Z` column has the SAME `1024 x 3` ring-planar structure:
        //       `eqZ1024[rb] := eqR[rb*3 + 0] + 85*eqR[rb*3 + 1] + 85^2*eqR[rb*3 + 2]` (`0 <= rb < 1024`),
        //     so coordinate `i = rb*64 + e` (`0 <= i < 65,536`) has weight `eqZ1024[rb] * eqC64Rep[rep][e]`!
        vector<K0_36> eqZ1024(1024);
        for (int rb = 0; rb < 1024; rb++)
            eqZ1024[rb] = eqR[rb * 3 + 0] + eqR[rb * 3 + 1].scale(p85[1]) +
                          eqR[rb * 3 + 2].scale(p85[2]);

        // Contract `aAdj[0..7]` (`65,536` entries ONCE!) and `jAdj[0..4]` (`65,536` entries ONCE!):
        array<array<K0_36, 5>, PlanarQuoBankLayout::NUM_V4_SAMPLES> aDotRep{};
        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
            for (int rep = 0; rep < 5; rep++) {
                K0_36 acc = K0_36::zero();
                for (int rb = 0; rb < 1024; rb++) {
                    K0_36 cSum = K0_36::zero();
                    for (int e = 0; e < 64; e++) {
                        u64 v = br.aAdj[q][rb * 64 + e] % Q36;
                        if (v)
                            cSum = cSum + eqC64Rep[rep][e].scale(v);
                    }
                    acc = acc + eqZ1024[rb] * cSum;
                }
                aDotRep[q][rep] = acc;
            }
        }
        array<K0_36, 5> jDotRep{};
        for (int rep = 0; rep < 5; rep++) {
            K0_36 acc = K0_36::zero();
            for (int rb = 0; rb < 1024; rb++) {
                K0_36 cSum = K0_36::zero();
                for (int e = 0; e < 64; e++) {
                    u64 v = br.jAdj[rep][rb * 64 + e];
                    if (v)
                        cSum = cSum + eqC64Rep[rep][e].scale(v);
                }
                acc = acc + eqZ1024[rb] * cSum;
            }
            jDotRep[rep] = acc;
        }

        for (int zIdx = 0; zIdx < h0.m_z_cols; zIdx++) {
            K0_36 ec = eqC[h0.z_col_begin + zIdx];
            K0_36 colTot = K0_36::zero();
            for (int rep = 0; rep < 5; rep++) {
                for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++)
                    if (br.zCoeffA[zIdx][rep][q])
                        colTot = colTot + aDotRep[q][rep].scale(br.zCoeffA[zIdx][rep][q]);
                if (br.zCoeffJ[zIdx][rep])
                    colTot = colTot + jDotRep[rep].scale(br.zCoeffJ[zIdx][rep]);
            }
            qEv = qEv + ec * colTot;
        }

        // Contract wire weights `(wLeaf[t] (x) eqLaneLf[t])` and `(wBp[t] (x) eqLaneBp[t])` per table:
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            const u32 nW = vk.tables[t].n;
            const int bL = int(log2Lanes[t]);
            const int lanes = 1 << bL;
            const int laneMask = lanes - 1;
            const int mRows = int(nW) * lanes;

            for (int b = 0; b < h0.nBlks[t]; b++) {
                // First check if any `(rep, j, c)` has non-zero column sum on block `(t, b)`:
                K0_36 colSumJ[T_FOLD];
                for (int j = 0; j < T_FOLD; j++)
                    colSumJ[j] = eqC[h0.z_col_begin + (h0.blkOff[t] + b) * T_FOLD + j];

                // Compute `[rep][3]` contracted `K0_36` inner products on block `(t, b)`:
                array<array<K0_36, 3>, 5> blkLfDot{}, blkBpDot{};
                int maxRb = std::min(1024, (mRows - b * H_BLK + 63) / 64);
                if (maxRb <= 0)
                    continue;

                vector<array<array<K0_36, 3>, 5>> partsLf(12), partsBp(12);
                par(12, [&](int tid) {
                    int r0 = (maxRb * tid) / 12, r1 = (maxRb * (tid + 1)) / 12;
                    array<array<K0_36, 3>, 5> locL{}, locB{};
                    for (int rb = r0; rb < r1; rb++) {
                        int row0 = b * H_BLK + rb * 64;
                        const K0_36 &ez = eqZ1024[rb];
                        array<array<K0_36, 3>, 5> csL{}, csB{};
                        for (int e = 0; e < 64; e++) {
                            int row = row0 + e;
                            if (row >= mRows)
                                break;
                            u32 wWire = u32(row >> bL);
                            int lane = row & laneMask;
                            Fp3 fl = wLeafWeights[t][wWire] * eqLaneLf[t][lane];
                            Fp3 fb = wBpWeights[t][wWire] * eqLaneBp[t][lane];
                            u64 fl3[3] = {fl.a % Q36, fl.b % Q36, fl.c % Q36};
                            u64 fb3[3] = {fb.a % Q36, fb.b % Q36, fb.c % Q36};
                            for (int rep = 0; rep < 5; rep++) {
                                const K0_36 &eqE = eqC64Rep[rep][e];
                                for (int c = 0; c < 3; c++) {
                                    if (fl3[c])
                                        csL[rep][c] = csL[rep][c] + eqE.scale(fl3[c]);
                                    if (fb3[c])
                                        csB[rep][c] = csB[rep][c] + eqE.scale(fb3[c]);
                                }
                            }
                        }
                        for (int rep = 0; rep < 5; rep++)
                            for (int c = 0; c < 3; c++) {
                                locL[rep][c] = locL[rep][c] + ez * csL[rep][c];
                                locB[rep][c] = locB[rep][c] + ez * csB[rep][c];
                            }
                    }
                    partsLf[tid] = locL;
                    partsBp[tid] = locB;
                });
                for (int tid = 0; tid < 12; tid++)
                    for (int rep = 0; rep < 5; rep++)
                        for (int c = 0; c < 3; c++) {
                            blkLfDot[rep][c] = blkLfDot[rep][c] + partsLf[tid][rep][c];
                            blkBpDot[rep][c] = blkBpDot[rep][c] + partsBp[tid][rep][c];
                        }

                for (int j = 0; j < T_FOLD; j++) {
                    K0_36 jAcc = K0_36::zero();
                    for (int rep = 0; rep < 5; rep++)
                        for (int c = 0; c < 3; c++) {
                            if (br.zLeafF3[rep][t][j][c])
                                jAcc = jAcc + blkLfDot[rep][c].scale(br.zLeafF3[rep][t][j][c]);
                            if (br.zBpF3[rep][t][j][c])
                                jAcc = jAcc + blkBpDot[rep][c].scale(br.zBpF3[rep][t][j][c]);
                        }
                    qEv = qEv + colSumJ[j] * jAcc;
                }
            }
        }

        *verQEvalOut = qEv;
    }
}

// ============================================================================
// Standalone header-only verifier
// ============================================================================
// Both sides must use the same strict V6/V7 integer lifting bound.
// 2 * mRows * ((16 K a)^2 + (K a)^2) < p, with a = 127.
// See ZkEvm.osaka_table_height_iff.
constexpr u64 MAX_TABLE_HEIGHT = (PRIME_P - 1) /
    (2ULL * (16 * 16 + 1) * K_COLS * K_COLS * 127 * 127);

inline string checkTableHeights(const OsakaVk &vk, const array<u8, OsakaVk::NUM_TABLES> &lanes) {
    static_assert(MAX_TABLE_HEIGHT == 4244037);
    string oversized;
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        const u64 height = u64(vk.tables[t].n) << lanes[t];
        if (height > MAX_TABLE_HEIGHT) {
            if (!oversized.empty()) oversized += ", ";
            oversized += vk.tables[t].name + "=" + std::to_string(height);
        }
    }
    if (oversized.empty()) return {};
    return "PRIME_P no-wrap limit " + std::to_string(MAX_TABLE_HEIGHT) +
           " exceeded by table heights " + oversized;
}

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

    if (auto issue = checkTableHeights(vk, proof.log2Lanes); !issue.empty())
        return fail(issue.c_str());

    int bpDepth = 0, leafDepth = 0, nPortEvals = 0;
    OsakaZkProof::computeExpectedDepths(vk, proof.log2Lanes, bpDepth, leafDepth, nPortEvals);
    if (bpDepth > PlanarOsakaLibraLayout::MAX_BP_VARS ||
        leafDepth > PlanarOsakaLibraLayout::MAX_LF_VARS)
        return fail("sumcheck depth exceeded Libra bank allocation");

    static const spliff::SharedBlockB4Key b4Key(B4_RANK, false);
    spliff::SharedBlockBin1 bin1Key(false);
    OuterPublicKeys pk(spec.steps.size());
    BlockCombineWeights blkW;
    blkW.initPreJ(vk.cfgDigest, h0);

    // 3. Causally-separated Fiat-Shamir transcript:
    Hash tr(TRANSCRIPT_DOMAIN);
    tr.bytes(&pub, sizeof(pub));
    tr.bytes(proof.log2Lanes.data(), proof.log2Lanes.size());
    tr.bytes(proof.u1_pre_j.data(), sizeof(proof.u1_pre_j));
    tr.bytes(proof.u_libra.data(), sizeof(proof.u_libra));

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

    vector<Fp3> tauBp(bpDepth);
    for (int k = 0; k < bpDepth; k++)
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
    for (int k = 0; k < bpDepth; k++) {
        Fp3 t1 = (Fp3::one() - tauBp[k]) * (Fp3::one() - rBp[k]);
        Fp3 t2 = tauBp[k] * rBp[k];
        eqTauAtRBp = eqTauAtRBp * (t1 + t2);
    }

    Fp3 bpExpectedEnd = Fp3::zero();
    size_t peCursor = 0;
    array<Fp3, OsakaVk::NUM_TABLES> bpTopMask{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        int instBits = LOG2_K_COLS + int(proof.log2Lanes[t]);
        Fp3 topM = Fp3::one();
        for (int k = instBits; k < bpDepth; k++)
            topM = topM * (Fp3::one() - rBp[k]);
        bpTopMask[t] = topM;

        for (size_t p = 0; p < vk.tables[t].busPorts.size(); p++) {
            Fp3 hVal = proof.bpPortEvals[peCursor++];
            Fp3 tupVal = proof.bpPortEvals[peCursor++];
            Fp3 multVal = proof.bpPortEvals[peCursor++];
            u32 ch = vk.tables[t].busPorts[p].busTag;
            bpExpectedEnd = bpExpectedEnd + alphaCh[ch] * hVal * topM;
            Fp3 wf = hVal * (topM * zetaBus - tupVal) - multVal;
            bpExpectedEnd = bpExpectedEnd + eqTauAtRBp * etaPort[t][p] * wf;
        }
        for (size_t q = 0; q < vk.tables[t].polyPorts.size(); q++) {
            Fp3 aVal = proof.bpPortEvals[peCursor++];
            Fp3 bVal = proof.bpPortEvals[peCursor++];
            Fp3 linVal = proof.bpPortEvals[peCursor++];
            Fp3 pc = aVal * bVal - topM * linVal;
            bpExpectedEnd = bpExpectedEnd + eqTauAtRBp * muPoly[t][q] * pc;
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
    size_t chiIdx = 0, peIdx2 = 0;

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        int bL = int(proof.log2Lanes[t]);
        vector<Fp3> grad(tbl.totalWires(), Fp3::zero());
        Fp3 lhsClaimed = Fp3::zero();

        for (size_t p = 0; p < tbl.busPorts.size(); p++) {
            Fp3 cH = chiAll[chiIdx++], cT = chiAll[chiIdx++], cM = chiAll[chiIdx++];
            (void)cH;
            Fp3 hV = proof.bpPortEvals[peIdx2++], tV = proof.bpPortEvals[peIdx2++],
                mV = proof.bpPortEvals[peIdx2++];
            (void)hV;
            lhsClaimed = lhsClaimed + cT * tV + cM * mV;
            seedBusPortWireGrad(tbl.busPorts[p], gammaBus, cT, cM, grad);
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
    }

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
    array<Fp3, OsakaVk::NUM_TABLES> gammaLin{}, rhoTable{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        for (int j = 0; j < T_FOLD; j++)
            aLeaf[t][j] = squeezeFp3(tr, "a_leaf");
        for (int j = 0; j < T_FOLD; j++)
            dLeaf[t][j] = squeezeFp3(tr, "d_leaf");
        gammaLin[t] = squeezeFp3(tr, "gamma_lin");
        rhoTable[t] = squeezeFp3(tr, "rho_table");
    }
    Fp3 lambdaLeaf = squeezeFp3(tr, "lambda_leaf");

    tr.put(proof.leafMaskedClaim);
    vector<Fp3> rLeaf(leafDepth);
    Fp3 leafRun = proof.leafMaskedClaim;
    for (int k = 0; k < leafDepth; k++) {
        QuadRound qr = proof.leafRounds[k];
        qr.at1 = leafRun - qr.at0;
        if (!qr.valid())
            return fail("leafRounds noncanonical Fp3");
        tr.put(qr.at0);
        tr.put(qr.quad);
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
        leafExpectedEnd = leafExpectedEnd + rhoTable[t] * zvA * (zvD - topM * gammaLin[t]);
    }
    leafExpectedEnd = leafExpectedEnd + lambdaLeaf * proof.leafEndValues[OsakaVk::NUM_TABLES * 2];
    if (!(leafExpectedEnd == leafFinalClaim))
        return fail("Combined V6 + V7 leaf sumcheck endpoint mismatch");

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

    // 6. Post-Hop-0 Bridge Setup: absorb `u_pre0_root` -> squeeze `postCh` -> absorb `u_quo` -> squeeze `sb5`!
    tr.bytes(proof.u_pre0_root.data(), sizeof(proof.u_pre0_root));
    auto postCh = PostHop0BridgeChallenges::sample(tr, B4_RANK);
    tr.bytes(proof.u_quo.data(), sizeof(proof.u_quo));
    auto sb5 = ScalarBridge5Challenges::sample(tr);

    Hop0StructuredBridge br;
    build_osaka_structured_bridge(vk, h0, b4Key, bin1Key, blkW, bpDepth, leafDepth, lambdaBp, rBp,
                                  bpTopMask, eqLaneBp, eqColBp, wBpWeights, targetWitnessBp,
                                  alphaFold, aLeaf, dLeaf, gammaLin, rhoTable, lambdaLeaf, rLeaf,
                                  eqLaneLf, wLeafWeights, pubOffA, pubOffD, proof, postCh, sb5, br);

    array<K0_36, 5> hop0BridgeFull, leafLqFull;
    for (int rep = 0; rep < 5; rep++) {
        std::copy_n(&proof.hop0_bridge_evals[rep * 8], 8, hop0BridgeFull[rep].c.data());
        leafLqFull[rep].c[0] = q36_sub(br.rhsScalars[rep], hop0BridgeFull[rep].c[0]);
        for (int k = 1; k < 8; k++)
            leafLqFull[rep].c[k] = proof.leaf_lq_lifts[rep * 7 + (k - 1)];
    }
    tr.bytes(proof.hop0_bridge_evals.data(), sizeof(proof.hop0_bridge_evals));
    tr.bytes(proof.leaf_lq_lifts.data(), sizeof(proof.leaf_lq_lifts));

    vector<array<K0_36, 8>> alphaColU1(8), alphaRootU1(6), alphaColU2(8), alphaRootU2(6),
        dummyHop0(9), dummyRoot0(6);
    for (int k = 0; k < 8; k++)
        for (int s = 0; s < 8; s++) {
            alphaColU1[k][s] = sample_k0_36(tr, "h0_acu1", u64(k * 8 + s));
            alphaColU2[k][s] = sample_k0_36(tr, "h0_acu2", u64(k * 8 + s));
        }
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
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
            target0 = target0 + alphaRootU1[k][s] * u1Ks + alphaRootU2[k][s] * u2Ks;
        }
    for (int rep = 0; rep < 5; rep++)
        target0 = target0 + muRep[rep] * hop0BridgeFull[rep];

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
                    rhs = rhs + stepCh.alpha_u_root[k][s] * uKs + stepCh.alpha_uquo[k][s] * uqKs;
                }
            for (int k = 0; k < 8; k++)
                for (int s = 0; s < 8; s++) {
                    K0_36 ulKs;
                    std::copy_n(&proof.u_libra[(k * 8 + s) * 8], 8, ulKs.c.data());
                    rhs = rhs + stepCh.alpha_ulibra[k][s] * ulKs;
                }
            expectedTarget = rhs + stepCh.rho_sc_bridge * prevFinalClaim;
        }

        vector<K0_36> rScCur;
        K0_36 runningEnd;
        if (!replay_k0_slot_sumcheck(expectedTarget, proof.hops[step].rounds, tr, rScCur, runningEnd))
            return fail("outer R_36 hop sumcheck failed");

        K0_36 qCurAtR = K0_36::zero();
        K0_36 dummyTarget;
        if (step == 0) {
            build_osaka_hop0_equations(vk, h0, sp, pk, proof.log2Lanes, eqLaneLf, wLeafWeights,
                                       eqLaneBp, wBpWeights, br, alphaColU1, alphaRootU1,
                                       alphaColU2, alphaRootU2, dummyHop0, dummyRoot0, muRep,
                                       proof.u1_pre_j, proof.u2_post_j, proof.u_pre0_root,
                                       hop0BridgeFull, nullptr, &rScCur, &qCurAtR, dummyTarget);
        } else {
            const auto &prevSp = spec.steps[step - 1];
            build_step_equations(int(step - 1), prevSp.m_cols, prevSp.r_col, prevSp.kb, prevSp.dz,
                                 sp.m_cols, sp.r_col, sp.r_col - 1, pk.hop_keys[step - 1],
                                 pk.hop_roots[step - 1], pk.root_pre0, proof.u_pre0_root,
                                 pk.root_ulibra, pk.root_uquo, proof.u_libra, proof.u_quo, uPrev,
                                 cPrev, rScPrev, prevFinalClaim, qPrevAtR, stepCh, nullptr, &rScCur,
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
    PlanarStepInputLayout lastLay(lastSp.m_cols, lastSp.r_col, lastSp.kb, lastSp.dz, false);
    const int offLibraBankLeaf = lastLay.total_active_rings;
    const int offQuoBankLeaf = offLibraBankLeaf + PlanarOsakaLibraLayout::U_LIBRA_RINGS;

    auto leafCh = StepTieChallenges::sample(tr, lastSp.kb, false);
    array<K0_36, 5> muLq;
    for (int rep = 0; rep < 5; rep++)
        muLq[rep] = sample_k0_36(tr, "lq_mu", u64(rep));

    // Build full `qLeaf` slot table:
    vector<K0_36> qLeaf;
    K0_36 targetLeaf = K0_36::zero();
    build_step_equations(int(spec.steps.size() - 1), lastSp.m_cols, lastSp.r_col, lastSp.kb,
                         lastSp.dz, spec.m_leaf, spec.r_leaf, dpcLeaf, pk.hop_keys.back(),
                         pk.hop_roots.back(), pk.root_pre0, proof.u_pre0_root, pk.root_ulibra,
                         pk.root_uquo, proof.u_libra, proof.u_quo, uPrev, cPrev, rScPrev,
                         prevFinalClaim, qPrevAtR, leafCh, &qLeaf, nullptr, nullptr, targetLeaf);

    auto addLeafSlot = [&](int fr, int s, const K0_36 &wt) {
        int col = fr / dpcLeaf, rIn = fr % dpcLeaf;
        size_t idx = (((size_t(col) << bitsRl) + size_t(rIn)) << 3) | size_t(s);
        qLeaf[idx] = qLeaf[idx] + wt;
    };

    const int otpQuoRingRel = PlanarQuoBankLayout::U_QUO_RINGS - 1;
    const int otpU2CopyRingRel = PlanarQuoBankLayout::U_QUO_RINGS - 2; // penultimate ring inside u_quo carries `-otp_u2`!
    for (int rep = 0; rep < 5; rep++) {
        targetLeaf = targetLeaf + muLq[rep] * leafLqFull[rep];
        for (int r = 0; r < 100; r++) {
            auto du = vec64ToK0Dual36(ring, &br.libraWeights[rep][size_t(r) * 64]);
            for (int s = 0; s < 8; s++)
                addLeafSlot(offLibraBankLeaf + r, s, muLq[rep] * du[s]);
        }
        for (int r = 0; r < PlanarQuoBankLayout::R_QUO_DATA; r++) {
            auto du = vec64ToK0Dual36(ring, &br.quoWeights[rep][size_t(r) * 64]);
            for (int s = 0; s < 8; s++)
                addLeafSlot(offQuoBankLeaf + r, s, muLq[rep] * du[s]);
        }
        // Cancel `-otp_u2` (`slot rep` of `otpU2CopyRingRel` inside `u_quo`, where `u_quo` stores `-otp_u2`!):
        addLeafSlot(offQuoBankLeaf + otpU2CopyRingRel, rep, muLq[rep]);
        // Mask `.c[1..7]` of `leafLqFull[rep]` via `otpQuoRingRel` (`d[k*8]` degree-0 OTP):
        K0_36 otpWt = K0_36::zero();
        otpWt.c[1] = sb5.otpQuoW[rep];
        addLeafSlot(offQuoBankLeaf + otpQuoRingRel, rep, muLq[rep] * otpWt);
    }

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

    // Absorb `(leaf_t, leaf_u_cross)` and squeeze `cLeaf[0..3]` (`5^{256} > 2^{594}` challenge space!):
    tr.bytes(proof.leaf_t.data(), proof.leaf_t.size() * sizeof(u64));
    tr.bytes(proof.leaf_u_cross.data(), proof.leaf_u_cross.size() * sizeof(u64));

    vector<array<i8, 64>> cLeaf(spec.m_leaf);
    vector<array<K0_36, 8>> cLeafSlots(spec.m_leaf);
    for (int col = 0; col < spec.m_leaf; col++) {
        cLeaf[col] = sample_challenge_c64(tr, "leaf_c", col);
        u64 p64[64];
        for (int j = 0; j < 64; j++)
            p64[j] = q36_from_i64(cLeaf[col][j]);
        cLeafSlots[col] = ring.poly_to_slots_k0(p64);
    }

    // (a) Verify `sum_{i=0}^{m_leaf-1} sum_{s=0}^7 U[i][i][s] == targetLeaf`:
    const int nCrossCols = spec.m_leaf + 1;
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
            K0_36 rhs;
            std::copy_n(&proof.leaf_u_cross[((i * nCrossCols + spec.m_leaf) * 8 + s) * 8], 8,
                        rhs.c.data());
            for (int j = 0; j < spec.m_leaf; j++) {
                K0_36 uij;
                std::copy_n(&proof.leaf_u_cross[((i * nCrossCols + j) * 8 + s) * 8], 8,
                            uij.c.data());
                rhs = rhs + cLeafSlots[j][s] * uij;
            }
            if (!(lhs[s] == rhs))
                return fail("Terminal leaf cross-term functional opening L_i(z_terminal) mismatch");
        }
    }

    // (c) Verify `A_leaf * z_terminal == T_gauss + sum_{j=0}^{m_leaf-1} cLeaf[j] * T_leaf[j]` in slot space:
    vector<u64> azSlots;
    pk.leaf_key.commit_cols_fast_slots(proof.z_terminal.data(), proof.z_terminal.size(), 1,
                                       spec.r_leaf, spec.kb_leaf, azSlots);
    const size_t colTWords = size_t(spec.kb_leaf) * 64;
    for (int k = 0; k < spec.kb_leaf; k++) {
        for (int s = 0; s < 8; s++) {
            K0_36 lhs, rhs;
            std::copy_n(&azSlots[(k * 8 + s) * 8], 8, lhs.c.data());
            std::copy_n(&proof.leaf_t[spec.m_leaf * colTWords + (k * 8 + s) * 8], 8, rhs.c.data());
            for (int j = 0; j < spec.m_leaf; j++) {
                K0_36 tj;
                std::copy_n(&proof.leaf_t[j * colTWords + (k * 8 + s) * 8], 8, tj.c.data());
                rhs = rhs + cLeafSlots[j][s] * tj;
            }
            if (!(lhs == rhs))
                return fail("Terminal CDT Gaussian Ring-SIS commitment check A_leaf * z == T_gauss + T * cLeaf failed");
        }
    }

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

// Integer lift of M * sum_i(W_i * Z_i). The unreduced product can
// exceed 128 bits even on a single row. Factor out M first, split the
// signed dot product at p, and carry the high part into the quotient.
struct ExactP61Dot {
    i128 rem[3]{}, quot[3]{};
    void add(Fp3 m, const DotFp3 &dot) {
        const i128 p = PRIME_P;
        const i128 d[] = {dot.a, dot.b, dot.c};
        const u64 mat[3][3] = {
            {m.a, mulFp(5, m.c), mulFp(5, m.b)},
            {m.b, m.a, mulFp(5, m.c)},
            {m.c, m.b, m.a}
        };
        for (int k = 0; k < 3; ++k) {
            const i128 hi = d[k] / p, lo = d[k] % p;
            for (int r = 0; r < 3; ++r) {
                i128 x = i128(mat[r][k]) * lo;
                quot[r] += i128(mat[r][k]) * hi + x / p;
                rem[r] += x % p;
            }
        }
    }
    Fp3 value() const {
        return {fromSignedModP(rem[0]), fromSignedModP(rem[1]), fromSignedModP(rem[2])};
    }
};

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
                           const TableRowBuffer &rb, size_t nPacks64, bool checkHonestCone, Fn visit) {
    const auto &tbl = vk.tables[t];
    const size_t totalInst = 64 * nPacks64;
    require(totalInst >= rb.numRows && rb.hintCount == tbl.hintCount, "witness table shape");
    const int tasks = int(std::min<size_t>(nPacks64, 48));
    vector<std::exception_ptr> errors(tasks);
    par(tasks, [&](int task) {
        try {
            vector<u64> memPlanes;
            vector<u64> pub64(std::max<u32>(1, tbl.inputs), 0ULL);
            vector<u64> hint64(std::max<u32>(1, tbl.hintCount), 0ULL);
            vector<u64> wOut(std::max<u32>(1, tbl.n)), vOut(std::max<u32>(1, tbl.n));

            for (size_t p64 = nPacks64 * task / tasks; p64 < nPacks64 * (task + 1) / tasks; ++p64) {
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
                    for (int l = 0; l < maxL; l++) {
                        const u64 *srcRow = rb.rows.data() + (instBase + l) * rb.hintWords64;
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
        for (const auto &[id, weight] : terms)
            for (u64 mask = read(id); mask; mask &= mask - 1) {
                int i = std::countr_zero(mask);
                dst[i] = dst[i] + weight;
            }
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
    double outerCascadeMs = 0;
    double totalProveMs = 0;
};

inline vector<u8> proveOsakaTables(const OsakaVk &vk, const PublicStatement96 &pub,
                                   const array<TableRowBuffer, OsakaVk::NUM_TABLES> &rowBufs,
                                   const AdversarialFaultConfig &fault = {},
                                   bool useMetal = true,
                                   ProverStageTimings *tmOut = nullptr, bool useBlas = false) {
    double tAll0 = nowMs(), tLap = tAll0;
    auto lap = [&](double &acc) {
        double now = nowMs();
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

    // Reject unsupported layouts before allocating any GPU or proof matrices.
    if (auto issue = checkTableHeights(vk, proof.log2Lanes); !issue.empty())
        throw std::runtime_error(issue);

    if (useMetal) {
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
    }
    const bool cpuMode = !useMetal;
    auto commitDigits = [&](const StreamKey36 &key, const i8 *w, int m, int r, int k,
                            vector<u64> &out) {
        if (useBlas && m >= 32)
            commitBlas36(key, w, m, r, k, out);
        else
            key.commit_cols_fast_slots(w, size_t(m)*r*64, m, r, k, out);
    };

    int bpDepth = 0, leafDepth = 0, nPortEvals = 0;
    OsakaZkProof::computeExpectedDepths(vk, proof.log2Lanes, bpDepth, leafDepth, nPortEvals);

    PlanarOsakaHop0Layout h0;
    h0.init(vk, proof.log2Lanes);
    OuterCascadeSpec spec;
    spec.init(h0);
    OuterPublicKeys pk(spec.steps.size());
    BlockCombineWeights blkW;
    blkW.initPreJ(vk.cfgDigest, h0);

    // A CPU call can precede Metal initialization in this process. Construct
    // only the requested key so the Metal key always owns device buffers.
    const auto &b4Key = [](bool gpu) -> const spliff::SharedBlockB4Key & {
        if (gpu) {
            static const spliff::SharedBlockB4Key key(B4_RANK, true);
            return key;
        }
        static const spliff::SharedBlockB4Key key(B4_RANK, false);
        return key;
    }(useMetal);
    spliff::SharedBlockBin1 bin1Key(useMetal);

    Digest zkSeed = osUrandom32();
    const auto &ring = ring36();
    const int dpc0 = PlanarOsakaHop0Layout::H0_DPC;
    const OuterStepSpec &s0 = spec.steps[0];

    // 1. Pre-sample ALL Libra HVZK masks (`Libra1`, `Libra2`, and Outer `Libra_k0[0..6]`)
    //    from `osUrandom32()` and commit `u_libra` STRICTLY BEFORE `seed_J`!
    LibraCubicMaskFp3 libra1;
    libra1.sampleRandom(bpDepth, zkSeed, "osaka/libra1_cubic/v2");
    LibraMaskFp3 libra2;
    libra2.sampleRandom(leafDepth, zkSeed, "osaka/libra2_quad/v2");

    vector<LibraMaskK0> librasK0(spec.steps.size());
    for (size_t st = 0; st < spec.steps.size(); st++) {
        const auto &sp = spec.steps[st];
        int nv = 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                 int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
        require(nv <= PlanarOsakaLibraLayout::MAX_K0_VARS, "outer hop nVars exceeded MAX_K0_VARS");
        librasK0[st] = LibraMaskK0(nv, zkSeed, int(100 + st));
    }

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
            for (int d = 0; d < 3; d++)
                split_fp3_6limbs(libra2.coeffs[k][d], &l2Limbs[(k * 3 + d) * 6]);
        for (int blk = 0; blk < PlanarOsakaLibraLayout::R_LIBRA2 / 5; blk++)
            pack_ring_planar_i64(
                &l2Limbs[blk * 64], 5,
                &ulibraPlanar[size_t(PlanarOsakaLibraLayout::OFF_LIBRA2 + blk * 5) * 64]);

        for (size_t st = 0; st < spec.steps.size(); st++) {
            vector<u64> slotBuf(64 * 8, 0ULL);
            for (int v = 0; v < librasK0[st].n_vars; v++) {
                std::copy_n(librasK0[st].coeffs[v][1].c.data(), 8, &slotBuf[(2 * v) * 8]);
                std::copy_n(librasK0[st].coeffs[v][2].c.data(), 8, &slotBuf[(2 * v + 1) * 8]);
            }
            int baseR =
                PlanarOsakaLibraLayout::OFF_K0 + int(st) * PlanarOsakaLibraLayout::R_K0_PER_STEP;
            for (int g = 0; g < 8; g++)
                pack_ring_planar_u36_slots(&slotBuf[g * 64],
                                           &ulibraPlanar[size_t(baseR + g * 6) * 64]);
        }

        Hash hUl("osaka/ulibra_lhl_blind/v2");
        hUl.bytes(zkSeed.data(), 32);
        Sample sUl(hUl);
        sUl.sampleSmallMatrix(&ulibraPlanar[size_t(PlanarOsakaLibraLayout::OFF_BLIND) * 64],
                              PlanarOsakaLibraLayout::R_BLIND * 64, 42);

        vector<u64> ulVec;
        pk.root_ulibra.commit_cols_fast_slots(
            ulibraPlanar.data(), ulibraPlanar.size(), 1, PlanarOsakaLibraLayout::U_LIBRA_RINGS, 8,
            ulVec);
        std::copy_n(ulVec.begin(), 8 * 64, proof.u_libra.begin());
    }

    // 2. Bit-sliced 64-lane `.cone` witness & cone-row evaluation across all 19 tables!
    //    Packs `wBits` and `vBits` directly in `SharedBuf<u32>` (`[K_COLS * nBlks * 2048]` `u32` words)
    //    for Metal 4 `SharedBlockB4Key`, `SharedBlockBin1`, `compute_gram`, and `Int8Folder`!
    struct EvalTableData {
        int bL = 0, lanes = 0, mRows = 0, nBlks = 0, mPadded = 0;
        spliff::SharedBuf<u32> wBits;
        spliff::SharedBuf<u32> vBits;
        vector<i32> rMlweCols;  // [K_COLS * B4_RANK * 256] aggregated CDT-7 MLWE blinds
        vector<u32> cAggCols;   // [K_COLS * B4_CW] aggregated B4 commitments mod P_B4
        vector<i64> yAggCols;   // [K_COLS * BIN1_ROWS] aggregated exact-integer Bin1 projections
        vector<u32> gramMat;    // [K_COLS * K_COLS]
        array<Fp3, K_COLS> yEvalBp{};
    };
    array<EvalTableData, OsakaVk::NUM_TABLES> tData;

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        auto &td = tData[t];
        td.bL = int(proof.log2Lanes[t]);
        td.lanes = 1 << td.bL;
        td.mRows = int(tbl.n) * td.lanes;
        td.nBlks = h0.nBlks[t];
        td.mPadded = td.nBlks * H_BLK;
        const size_t words32Col = size_t(td.mPadded) / 32;
        td.wBits.alloc(size_t(K_COLS) * words32Col, useMetal);
        td.vBits.alloc(size_t(K_COLS) * words32Col, useMetal);
        std::fill_n(td.wBits.p, td.wBits.n, 0u);
        std::fill_n(td.vBits.p, td.vBits.n, 0u);

        const size_t totalInst = size_t(K_COLS) * td.lanes;
        const size_t nPacks64 = std::max<size_t>(1, (totalInst + 63) / 64);

        visitConePacks(vk, pub, t, rowBufs[t], nPacks64, checkHonestCone,
            [&](size_t p64, const auto &, const auto &w, const auto &v) {
                scatterPack64(w, v, td.lanes, p64 * 64, words32Col, td.wBits.p, td.vBits.p);
            });
    }
    lap(tm.traceEvalMs);

    // 3. Allocate Hop-0 Matrix `wHop0` (`[m0_total_cols][H0_R_COL][64]` `i8` balanced base-85 digits),
    //    fill every column's `+1` LHL blinding ring (`r == H0_DPC`), commit all 19 tables under
    //    certified `SharedBlockB4Key(Rank = 7)` + CDT-7 MLWE blinding, and commit `u1_pre_j`!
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

    const int rowElems = 256 * B4_RANK;
    const int cw64 = B4_CW / 64;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        auto &td = tData[t];
        const int totBlkCols = K_COLS * td.nBlks;
        spliff::SharedBuf<u32> cBlocks(size_t(totBlkCols) * B4_CW, useMetal);
        // The direct sparse NTT is useful only for very sparse inputs.
        // Stop counting early on dense tables, which use the tiled backend.
        size_t live = 0;
        const size_t sparseLimit = size_t(totBlkCols) * (useMetal ? 1 : 8);
        for (size_t i = 0; i < td.wBits.n && live <= sparseLimit; i += 8)
            live += !zeroRing256(td.wBits.p + i);
        if (live <= sparseLimit) {
            commitSparseB4(b4Key, td.wBits.p, totBlkCols, cBlocks.p);
        } else {
            spliff::SharedBuf<u32> wtScratch(size_t(256 * 8) * totBlkCols, useMetal);
            b4Key.commit_blocks(td.wBits, totBlkCols, cBlocks, cpuMode, wtScratch);
        }

        // Sample CDT-7 discrete-Gaussian MLWE blinding `rMlweCols` (`[K_COLS * B4_BLIND_RINGS * 256]`):
        td.rMlweCols.resize(size_t(K_COLS) * B4_BLIND_RINGS * 256);
        {
            spliff::Hash hm("osaka/s1_cdt7_mlwe/v2");
            hm.bytes(zkSeed.data(), 32);
            hm.put(t);
            spliff::CdtGaussianSampler cdtS1(hm.digest());
            vector<i64> tmpG(td.rMlweCols.size());
            cdtS1.fill_gaussian(tmpG.data(), tmpG.size(), 7);
            for (size_t i = 0; i < tmpG.size(); i++)
                td.rMlweCols[i] = i32(tmpG[i]);
        }

        // Aggregate `C^(t)_{col} = (sum_{b=0}^{nBlks-1} wBlkC[t][b] * C_{col, b} + A_blind * rMlwe[col]) mod P_B4`:
        td.cAggCols.assign(size_t(K_COLS) * B4_CW, 0u);
        par(K_COLS, [&](int col) {
            u32 *dstC = &td.cAggCols[size_t(col) * B4_CW];
            for (int pi = 0; pi < 2; pi++) {
                u32 mod = spliff::P_B4[pi];
                for (int j = 0; j < rowElems; j++) {
                    u64 acc = 0;
                    for (int b = 0; b < td.nBlks; b++)
                        acc += u64(blkW.wBlkC[t][b]) *
                               u64(cBlocks[size_t(col * td.nBlks + b) * B4_CW + pi * rowElems + j]);
                    dstC[pi * rowElems + j] = u32(acc % mod);
                }
            }
            b4Key.add_mlwe_blinding(&td.rMlweCols[size_t(col) * B4_BLIND_RINGS * 256], dstC);

            for (int cg = 0; cg < cw64; cg++) {
                i64 vals[64];
                for (int e = 0; e < 64; e++)
                    vals[e] = i64(dstC[cg * 64 + e]);
                i8 planes[5 * 64];
                pack_ring_planar_i64(vals, 5, planes);
                int rel0 = ((t * K_COLS + col) * cw64 + cg) * 5;
                for (int l = 0; l < 5; l++)
                    putHop0SectionRing(0, rel0 + l, &planes[l * 64]);
            }
        });
    }

    // 2-tier commitment of `u_1` columns (`0 .. m_u1_cols - 1`) -> `T_u1` (in `aux`) -> `u1_pre_j`!
    {
        vector<u64> tU1;
        commitDigits(pk.col_u1, wHop0.data(), h0.m_u1_cols, s0.r_col, 8, tU1);
        vector<i8> u1RootIn(size_t(h0.u1_root_in_rings) * 64, 0);
        for (int i = 0; i < h0.m_u1_cols * 8; i++)
            pack_ring_planar_u36_slots(&tU1[size_t(i) * 64], &u1RootIn[size_t(i * 6) * 64]);
        Hash hBl1("osaka/u1_root_lhl/v2");
        hBl1.bytes(zkSeed.data(), 32);
        Sample sBl1(hBl1);
        sBl1.sampleSmallMatrix(&u1RootIn[size_t(h0.u1_root_in_rings - 6) * 64], 6 * 64, 42);
        for (int r = 0; r < h0.u1_root_in_rings; r++)
            putHop0SectionRing(h0.aux_col_begin, h0.off_tu1_ring + r, &u1RootIn[size_t(r) * 64]);

        vector<u64> u1Vec;
        pk.root_u1.commit_cols_fast_slots(u1RootIn.data(), u1RootIn.size(), 1, h0.u1_root_in_rings,
                                          6, u1Vec);
        std::copy_n(u1Vec.begin(), 6 * 64, proof.u1_pre_j.begin());
    }
    lap(tm.commitU1Ms);

    // 4. Transcript Round 1 -> `seedJ`, `SharedBlockBin1(R = 256)` expansion, and Stage-1A LogUp + PolyCarry Sumcheck!
    Hash tr(TRANSCRIPT_DOMAIN);
    tr.bytes(&pub, sizeof(pub));
    tr.bytes(proof.log2Lanes.data(), proof.log2Lanes.size());
    tr.bytes(proof.u1_pre_j.data(), sizeof(proof.u1_pre_j));
    tr.bytes(proof.u_libra.data(), sizeof(proof.u_libra));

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

    vector<Fp3> tauBp(bpDepth);
    for (int k = 0; k < bpDepth; k++)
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

    // Evaluate all LogUp reciprocals + PolyCarry MLEs across all 19 tables from the packed columns:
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

        for (auto &port : portMles[t]) {
            port.h.resize(nInst);
            port.tup.resize(nInst);
            port.mult.resize(nInst);
        }
        for (auto &poly : polyMles[t]) {
            poly.a.resize(nInst);
            poly.b.resize(nInst);
            poly.lin.resize(nInst);
        }
        const PortWeights weights(tbl, gammaBus, zetaPoly);
        par(int(nPacks64), [&](int pack) {
            const size_t base = size_t(pack) * 64;
            auto read = [&](u32 id) -> u64 {
                if (id >= tbl.wbase)
                    return gatherPack64(td.wBits.p, td.mPadded / 32, td.lanes, base, id - tbl.wbase);
                if (id <= 1) return id ? ~0ULL : 0ULL;
                if (t == 0 && !base) return getPublicStatementBit(pub, int(id - 2));
                u64 mask = 0;
                if (t == 1 && base < 256)
                    for (int i = 0; i < 64; ++i)
                        mask |= ((vk.packedOpcodeLutBits(int(base) + i, true) >> (id - 2)) & 1ULL) << i;
                return mask;
            };
            for (size_t p = 0; p < weights.bus.size(); ++p) {
                auto &pm = portMles[t][p];
                weights.evalBus(p, read, zetaBus, &pm.tup[base], &pm.mult[base], &pm.h[base]);
            }
            for (size_t q = 0; q < weights.poly.size(); ++q) {
                auto &pm = polyMles[t][q];
                weights.evalPoly(q, read, &pm.a[base], &pm.b[base], &pm.lin[base]);
            }
        });

        for (size_t p = 0; p < tbl.busPorts.size(); p++) {
            u32 ch = tbl.busPorts[p].busTag;
            Fp3 s = Fp3::zero();
            for (size_t i = 0; i < nInst; i++)
                s = s + portMles[t][p].h[i];
            channelSums[ch] = channelSums[ch] + s;
        }
    }

    if (checkHonestCone) {
        for (int ch = 1; ch <= 28; ch++)
            require(channelSums[ch].isZero(),
                    "Honest prover LogUp BusChannel " + std::to_string(ch) +
                        " failed multiset balance!");
    }

    auto eqTauTable = buildEqTable(tauBp.data(), bpDepth);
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

    // Run `bpDepth`-round cubic sumcheck without padding smaller tables to `2^{bpDepth}`!
    vector<Fp3> foldScratch;
    proof.bpRounds.resize(bpDepth);
    vector<Fp3> rBp;
    rBp.reserve(bpDepth);
    size_t curTauLen = size_t(1) << bpDepth;
    array<Fp3, OsakaVk::NUM_TABLES> topFoldScale;
    topFoldScale.fill(Fp3::one());

    for (int k = 0; k < bpDepth; k++) {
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
                par(nt, [&](int tid) {
                    size_t b0 = (halfT * tid) / nt, b1 = (halfT * (tid + 1)) / nt;
                    CubicRound loc{};
                    for (size_t p = 0; p < vk.tables[t].busPorts.size(); p++) {
                        const auto &pm = portMles[t][p];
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
                    }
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
                    parts[tid] = loc;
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
                    foldVec(pm.h);
                    foldVec(pm.tup);
                    foldVec(pm.mult);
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

    proof.bpPortEvals.clear();
    proof.bpPortEvals.reserve(nPortEvals);
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        for (const auto &pm : portMles[t]) {
            proof.bpPortEvals.push_back(pm.h[0]);
            proof.bpPortEvals.push_back(pm.tup[0]);
            proof.bpPortEvals.push_back(pm.mult[0]);
        }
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
    lap(tm.logupPolyScMs);

    // 5. Compute Certified `R = 256` Exact-Integer `SharedBlockBin1` Projections `Y`,
    //    `256 x 256` Popcount Gram Matrices `G`, and Fable §B.3 Evaluation Rows `Y_E` -> `u2_post_j`!
    array<vector<Fp3>, OsakaVk::NUM_TABLES> wBpWeights;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqLaneBp;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> eqColBp;
    array<Fp3, OsakaVk::NUM_TABLES> bpTopMask{};
    array<Fp3, OsakaVk::NUM_TABLES> targetWitnessBp{};
    size_t chiIdx = 0, peIdx2 = 0;

    const int gUpper = K_COLS * (K_COLS + 1) / 2;
    const int gBlocks64PerTbl = (gUpper + 63) / 64;
    vector<i64> yeAllLimbs(((OsakaVk::NUM_TABLES * K_COLS * 6 + 63) / 64) * 64, 0LL);

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        const auto &tbl = vk.tables[t];
        auto &td = tData[t];
        int bL = td.bL;
        bpTopMask[t] = topFoldScale[t];

        vector<Fp3> grad(tbl.totalWires(), Fp3::zero());
        Fp3 lhsClaimed = Fp3::zero();
        for (size_t p = 0; p < tbl.busPorts.size(); p++) {
            Fp3 cH = chiAll[chiIdx++], cT = chiAll[chiIdx++], cM = chiAll[chiIdx++];
            (void)cH;
            Fp3 hV = proof.bpPortEvals[peIdx2++], tV = proof.bpPortEvals[peIdx2++],
                mV = proof.bpPortEvals[peIdx2++];
            (void)hV;
            lhsClaimed = lhsClaimed + cT * tV + cM * mV;
            seedBusPortWireGrad(tbl.busPorts[p], gammaBus, cT, cM, grad);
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

        // (a) `SharedBlockBin1(R = 256)` exact-integer projection on Metal 4 / NEON:
        const int totBlkCols = K_COLS * td.nBlks;
        spliff::SharedBuf<i32> yBlocks(size_t(totBlkCols) * BIN1_ROWS, useMetal);
        if (useBlas)
            projectBlas(bin1Key, td.wBits.p, totBlkCols, yBlocks.p);
        else
            bin1Key.project_blocks(td.wBits, totBlkCols, yBlocks, cpuMode);

        // Enforce exact integer projection norm bound `||Y_{col,b}||_2^2 <= 1296 * 65536`:
        if (checkHonestCone) {
            for (int cb = 0; cb < totBlkCols; cb++) {
                i64 sq = 0;
                for (int r = 0; r < BIN1_ROWS; r++) {
                    i64 yr = yBlocks[size_t(cb) * BIN1_ROWS + r];
                    sq += yr * yr;
                }
                require(sq <= 1296LL * H_BLK, "SharedBlockBin1 block L2 norm bound");
            }
        }

        td.yAggCols.assign(size_t(K_COLS) * BIN1_ROWS, 0LL);
        par(K_COLS, [&](int col) {
            i64 *dstY = &td.yAggCols[size_t(col) * BIN1_ROWS];
            for (int b = 0; b < td.nBlks; b++) {
                i64 wb = blkW.wBlkY[t][b];
                const i32 *yb = &yBlocks[size_t(col * td.nBlks + b) * BIN1_ROWS];
                for (int r = 0; r < BIN1_ROWS; r++)
                    dstY[r] += wb * i64(yb[r]);
            }
            int rel0 = h0.off_y_ring + ((t * K_COLS + col) * 4) * 5;
            for (int rg = 0; rg < 4; rg++) {
                i8 planes[5 * 64];
                pack_ring_planar_i64(&dstY[rg * 64], 5, planes);
                for (int l = 0; l < 5; l++)
                    putHop0SectionRing(h0.u2_col_begin, rel0 + rg * 5 + l, &planes[l * 64]);
            }
        });

        // (b) `256 x 256` Popcount Gram Matrix `G^(t)` on Metal 4 / NEON:
        spliff::SharedBuf<u32> gBuf(K_COLS * K_COLS, useMetal);
        spliff::compute_gram(td.vBits, td.mPadded, K_COLS, gBuf, cpuMode);
        td.gramMat.assign(gBuf.p, gBuf.p + K_COLS * K_COLS);

        vector<i64> gUpperVals(gBlocks64PerTbl * 64, 0LL);
        int gIdx = 0;
        for (int r = 0; r < K_COLS; r++)
            for (int c = r; c < K_COLS; c++)
                gUpperVals[gIdx++] = i64(td.gramMat[r * K_COLS + c]);
        int gRel0 = h0.off_g_ring + t * gBlocks64PerTbl * 5;
        for (int gb = 0; gb < gBlocks64PerTbl; gb++) {
            i8 planes[5 * 64];
            pack_ring_planar_i64(&gUpperVals[gb * 64], 5, planes);
            for (int l = 0; l < 5; l++)
                putHop0SectionRing(h0.u2_col_begin, gRel0 + gb * 5 + l, &planes[l * 64]);
        }

        // (c) Fable §B.3 Evaluation Rows `Y_E^(t)[col]` from `wBits`:
        const size_t words32Col = size_t(td.mPadded) / 32;
        par(K_COLS, [&](int col) {
            const u32 *wCol = td.wBits.p + size_t(col) * words32Col;
            Fp3 ye = Fp3::zero();
            for (u32 wWire = 0; wWire < tbl.n; wWire++) {
                Fp3 ww = wBpWeights[t][wWire];
                if (ww.isZero())
                    continue;
                Fp3 laneSum = Fp3::zero();
                size_t row0 = size_t(wWire) * td.lanes;
                for (int l = 0; l < td.lanes; l++)
                    if ((wCol[(row0 + l) >> 5] >> ((row0 + l) & 31)) & 1u)
                        laneSum = laneSum + eqLaneBp[t][l];
                ye = ye + ww * laneSum;
            }
            td.yEvalBp[col] = bpTopMask[t] * ye;
            split_fp3_6limbs(td.yEvalBp[col], &yeAllLimbs[(t * K_COLS + col) * 6]);
        });
    }

    // Pack `yeAllLimbs` + `u_2` OTP ring (`otpU2Poly64` saved so `-otp_u2` is mirrored into `u_quo`!):
    for (int blk = 0; blk < h0.r_u2_ye / 5; blk++) {
        i8 planes[5 * 64];
        pack_ring_planar_i64(&yeAllLimbs[blk * 64], 5, planes);
        for (int l = 0; l < 5; l++)
            putHop0SectionRing(h0.u2_col_begin, h0.off_ye_ring + blk * 5 + l, &planes[l * 64]);
    }
    array<i8, 64> otpU2Poly{};
    {
        Hash hOtp2("osaka/u2_otp_bridge/v2");
        hOtp2.bytes(zkSeed.data(), 32);
        Sample sOtp2(hOtp2);
        for (int r = 0; r < h0.r_u2_otp - 1; r++) {
            i8 tmp[64];
            sOtp2.sampleSmallMatrix(tmp, 64, 42);
            putHop0SectionRing(h0.u2_col_begin, h0.off_otp_ring + r, tmp);
        }
        sOtp2.sampleSmallMatrix(otpU2Poly.data(), 64, 42);
        putHop0SectionRing(h0.u2_col_begin, h0.off_otp_ring + h0.r_u2_otp - 1, otpU2Poly.data());
    }

    // 2-tier commitment of `u_2` columns -> `T_u2` (in `aux`) -> `u2_post_j`!
    {
        vector<u64> tU2;
        commitDigits(pk.col_u2, &wHop0[size_t(h0.u2_col_begin) * s0.r_col * 64],
                     h0.m_u2_cols, s0.r_col, 8, tU2);
        vector<i8> u2RootIn(size_t(h0.u2_root_in_rings) * 64, 0);
        for (int i = 0; i < h0.m_u2_cols * 8; i++)
            pack_ring_planar_u36_slots(&tU2[size_t(i) * 64], &u2RootIn[size_t(i * 6) * 64]);
        Hash hBl2("osaka/u2_root_lhl/v2");
        hBl2.bytes(zkSeed.data(), 32);
        Sample sBl2(hBl2);
        sBl2.sampleSmallMatrix(&u2RootIn[size_t(h0.u2_root_in_rings - 6) * 64], 6 * 64, 42);
        for (int r = 0; r < h0.u2_root_in_rings; r++)
            putHop0SectionRing(h0.aux_col_begin, h0.off_tu2_ring + r, &u2RootIn[size_t(r) * 64]);

        vector<u64> u2Vec;
        pk.root_u2.commit_cols_fast_slots(u2RootIn.data(), u2RootIn.size(), 1, h0.u2_root_in_rings,
                                          6, u2Vec);
        std::copy_n(u2Vec.begin(), 6 * 64, proof.u2_post_j.begin());
    }
    lap(tm.projGramYeU2Ms);

    // 6. Squeeze 18 Independent INT8 Folding Columns `alphaFold[19][256 x 18]`, Fold `Z_W` & `Z_V` on
    //    Metal 4 / NEON, Pack `Z` & `R_fold` into `wHop0`, and Run `V6 + V7` Leaf Sumcheck!
    tr.bytes(proof.u2_post_j.data(), sizeof(proof.u2_post_j));
    array<array<i8, K_COLS * T_FOLD>, OsakaVk::NUM_TABLES> alphaFold{};
    {
        Sample sAlpha(tr);
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
            sAlpha.sampleSmallMatrix(alphaFold[t].data(), K_COLS * T_FOLD, 127);
        tr.bytes(alphaFold.data(), sizeof(alphaFold));
    }

    array<array<Fp3, T_FOLD>, OsakaVk::NUM_TABLES> aLeaf{}, dLeaf{};
    array<Fp3, OsakaVk::NUM_TABLES> gammaLin{}, rhoTable{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        for (int j = 0; j < T_FOLD; j++)
            aLeaf[t][j] = squeezeFp3(tr, "a_leaf");
        for (int j = 0; j < T_FOLD; j++)
            dLeaf[t][j] = squeezeFp3(tr, "d_leaf");
        gammaLin[t] = squeezeFp3(tr, "gamma_lin");
        rhoTable[t] = squeezeFp3(tr, "rho_table");
    }
    Fp3 lambdaLeaf = squeezeFp3(tr, "lambda_leaf");

    array<spliff::SharedBuf<i32>, OsakaVk::NUM_TABLES> zWAll, zVAll;
    array<vector<i64>, OsakaVk::NUM_TABLES> rFoldAll;
    Fp3 trueGramSum = Fp3::zero();

    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        auto &td = tData[t];
        zWAll[t].alloc(size_t(td.mPadded) * T_FOLD, useMetal && !useBlas);
        zVAll[t].alloc(size_t(td.mPadded) * T_FOLD, useMetal && !useBlas);
        if (useBlas) {
            foldBlas(td.wBits.p, alphaFold[t].data(), td.mPadded, zWAll[t].p);
            foldBlas(td.vBits.p, alphaFold[t].data(), td.mPadded, zVAll[t].p);
        } else {
            spliff::Int8Folder folder(K_COLS, T_FOLD, td.mPadded, useMetal);
            std::copy_n(alphaFold[t].data(), K_COLS * T_FOLD, folder.alpha.p);
            folder.fold_bits(td.wBits, zWAll[t], td.mPadded, cpuMode);
            folder.fold_bits(td.vBits, zVAll[t], td.mPadded, cpuMode);
        }
        td.wBits = {};
        td.vBits = {};

        // Adversarial Dishonest-Prover Hooks for `V6_minus_one` (`v_0 = -1`) & `P1_B1_nonboolean` (`v_0 = 2`):
        if (fault.mode == "V6_minus_one" && t == 2) {
            for (int j = 0; j < T_FOLD; j++)
                zVAll[t][j] = -alphaFold[t][0 * T_FOLD + j];
        } else if (fault.mode == "P1_B1_nonboolean" && t == 2) {
            for (int j = 0; j < T_FOLD; j++)
                zVAll[t][j] += 2 * alphaFold[t][0 * T_FOLD + j];
        }

        // Pack `zWAll[t]` into Hop-0 `Z` columns (`z_col_begin + (blkOff[t] + b) * 18 + j`):
        par(td.nBlks * T_FOLD, [&](int bj) {
            int b = bj / T_FOLD, j = bj % T_FOLD;
            int col = h0.z_col_begin + (h0.blkOff[t] + b) * T_FOLD + j;
            i8 *dstCol = &wHop0[size_t(col) * s0.r_col * 64];
            for (int rb = 0; rb < 1024; rb++) {
                i64 vals[64];
                size_t row0 = size_t(b * H_BLK + rb * 64);
                for (int e = 0; e < 64; e++)
                    vals[e] = zWAll[t][(row0 + e) * T_FOLD + j];
                pack_ring_planar_i64(vals, 3, &dstCol[size_t(rb * 3) * 64]);
            }
        });

        // Fold MLWE blinds `rFoldAll[t]` (`[T_FOLD * B4_BLIND_RINGS * 256]`) and pack into `aux`:
        rFoldAll[t].assign(size_t(T_FOLD) * B4_BLIND_RINGS * 256, 0LL);
        par(T_FOLD, [&](int j) {
            i64 *rf = &rFoldAll[t][size_t(j) * B4_BLIND_RINGS * 256];
            for (int col = 0; col < K_COLS; col++) {
                i64 al = alphaFold[t][col * T_FOLD + j];
                const i32 *rm = &td.rMlweCols[size_t(col) * B4_BLIND_RINGS * 256];
                for (int i = 0; i < B4_BLIND_RINGS * 256; i++)
                    rf[i] += al * i64(rm[i]);
            }
            int rfRel0 = (t * T_FOLD + j) * (B4_BLIND_RINGS * 4) * 6;
            for (int rg = 0; rg < B4_BLIND_RINGS * 4; rg++) {
                i8 planes[6 * 64];
                pack_ring_planar_i64(&rf[rg * 64], 6, planes);
                for (int l = 0; l < 6; l++)
                    putHop0SectionRing(h0.aux_col_begin, rfRel0 + rg * 6 + l, &planes[l * 64]);
            }
        });

        array<Fp3, K_COLS> uA{}, uD{};
        for (int c = 0; c < K_COLS; c++) {
            Fp3 sa = Fp3::zero(), sd = Fp3::zero();
            for (int j = 0; j < T_FOLD; j++) {
                int al = alphaFold[t][c * T_FOLD + j];
                sa = sa + aLeaf[t][j].scaleInt(al);
                sd = sd + dLeaf[t][j].scaleInt(al);
            }
            uA[c] = sa;
            uD[c] = sd;
        }
        Fp3 tblG = Fp3::zero();
        for (int r = 0; r < K_COLS; r++)
            for (int c = r; c < K_COLS; c++) {
                Fp3 wG = (r == c) ? (uA[r] * (uD[r] - gammaLin[t]))
                                  : (uA[r] * uD[c] + uA[c] * uD[r]);
                tblG = tblG + wG * Fp3::fromU64(td.gramMat[r * K_COLS + c]);
            }
        trueGramSum = trueGramSum + rhoTable[t] * tblG;
    }

    proof.leafMaskedClaim = trueGramSum + lambdaLeaf * libra2.hypercubeSum();
    tr.put(proof.leafMaskedClaim);

    // Run `leafDepth`-round `V6 + V7` Sumcheck across all 19 tables:
    size_t fullLeafLen = size_t(1) << leafDepth;
    array<vector<Fp3>, OsakaVk::NUM_TABLES> leafU, leafW;
    for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
        int bL = int(proof.log2Lanes[t]);
        int wB = int(std::bit_width(unsigned(std::max<u32>(1, vk.tables[t].n - 1))));
        size_t activeBox = size_t(1) << (bL + wB);
        size_t mRows = size_t(tData[t].mRows);
        leafU[t].assign(std::min(fullLeafLen, activeBox), Fp3::zero());
        leafW[t].assign(std::min(fullLeafLen, activeBox), Fp3::zero());
        Fp3 gLin = gammaLin[t];

        par(int((activeBox + 4095) / 4096), [&](int chunk) {
            size_t i0 = size_t(chunk) * 4096, i1 = std::min(activeBox, i0 + 4096);
            for (size_t i = i0; i < i1; i++) {
                if (i < mRows) {
                    const i32 *zv = &zVAll[t][i * T_FOLD];
                    DotFp3 da, dd;
                    for (int j = 0; j < T_FOLD; j++) {
                        da.add(aLeaf[t][j], zv[j]);
                        dd.add(dLeaf[t][j], zv[j]);
                    }
                    leafU[t][i] = da.finish();
                    leafW[t][i] = dd.finish() - gLin;
                } else {
                    leafU[t][i] = Fp3::zero();
                    leafW[t][i] = -gLin;
                }
            }
        });
        zVAll[t] = {};
    }

    proof.leafRounds.resize(leafDepth);
    vector<Fp3> rLeaf;
    rLeaf.reserve(leafDepth);
    for (int k = 0; k < leafDepth; k++) {
        QuadRound msg{};
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            size_t curSz = leafU[t].size();
            if (curSz <= 1) {
                Fp3 p00 = rhoTable[t] * leafU[t][0] * leafW[t][0];
                msg.at0 = msg.at0 + p00;
                msg.quad = msg.quad + p00;
                continue;
            }
            size_t half = curSz >> 1;
            int nTasks = int((half + 4095) / 4096);
            vector<QuadRound> parts(std::max(1, nTasks));
            par(nTasks, [&](int tid) {
                size_t b0 = size_t(tid) * 4096, b1 = std::min(half, b0 + 4096);
                Fp3 a0 = Fp3::zero(), a1 = Fp3::zero(), qd = Fp3::zero();
                for (size_t j = b0; j < b1; j++) {
                    Fp3 u0 = leafU[t][2 * j], u1 = leafU[t][2 * j + 1];
                    Fp3 w0 = leafW[t][2 * j], w1 = leafW[t][2 * j + 1];
                    a0 = a0 + u0 * w0;
                    a1 = a1 + u1 * w1;
                    qd = qd + (u1 - u0) * (w1 - w0);
                }
                parts[tid] = {a0, a1, qd};
            });
            QuadRound tSum{};
            for (const auto &pt : parts) {
                tSum.at0 = tSum.at0 + pt.at0;
                tSum.at1 = tSum.at1 + pt.at1;
                tSum.quad = tSum.quad + pt.quad;
            }
            msg.at0 = msg.at0 + rhoTable[t] * tSum.at0;
            msg.at1 = msg.at1 + rhoTable[t] * tSum.at1;
            msg.quad = msg.quad + rhoTable[t] * tSum.quad;
        }

        QuadRound libR = libra2.roundPoly(k, rLeaf);
        msg.at0 = msg.at0 + lambdaLeaf * libR.at0;
        msg.at1 = msg.at1 + lambdaLeaf * libR.at1;
        msg.quad = msg.quad + lambdaLeaf * libR.quad;

        proof.leafRounds[k] = msg;
        tr.put(msg.at0);
        tr.put(msg.quad);
        Fp3 rk = squeezeFp3(tr, "r_leaf");
        rLeaf.push_back(rk);

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            size_t curSz = leafU[t].size();
            if (curSz <= 1) {
                Fp3 scale = Fp3::one() - rk;
                leafU[t][0] = leafU[t][0] * scale;
                leafW[t][0] = leafW[t][0] * scale;
            } else {
                foldPairs(leafU[t], rk, foldScratch);
                foldPairs(leafW[t], rk, foldScratch);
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
    lap(tm.foldLeafScMs);

    // Free the leaf scratch before the outer commitment.
    vector<Fp3>().swap(foldScratch);
    leafU = {};
    leafW = {};

    // 7. Commit Hop-0 Columns `T_hop0` (`pk.hop_keys[0]`) -> `u_pre0_root` STRICTLY BEFORE `postCh`!
    vector<u64> tHop0;
    commitDigits(pk.hop_keys[0], wHop0.data(), s0.m_cols, s0.r_col, s0.kb, tHop0);
    PlanarStepInputLayout lay0(s0.m_cols, s0.r_col, s0.kb, s0.dz, true);
    vector<i8> pre0InPlanar(size_t(lay0.pre0_root_rings) * 64, 0);
    for (int i = 0; i < s0.m_cols * s0.kb; i++)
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

    // 8. Compute all 38 Exact Integer Quotients `Q_{0..37}` (`8` mod `P_B4`, `30` mod `PRIME_P`) -> Commit `u_quo`!
    array<i128, PlanarQuoBankLayout::NUM_QUO_SCALARS> quoVals{};
    {
        // (a) `q = 0..7`: `(V4)` exact `P_B4` quotients:
        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
            int pi = postCh.v4Prime[q], rh = postCh.v4RowH[q], ff = postCh.v4FreqF[q];
            u32 p = spliff::P_B4[pi];
            u32 nttRow[256];
            ntt256_unit_row_transpose(b4Key.ntt[pi], ff, nttRow);
            vector<u32> aAdjQ(H_BLK), bAdjQ(size_t(B4_BLIND_RINGS) * 256);
            for (int r = 0; r < 256; r++) {
                u64 af = b4Key.freq[size_t(pi * 256 + r) * rowElems + rh * 256 + ff];
                for (int j = 0; j < 256; j++)
                    aAdjQ[r * 256 + j] = u32((af * nttRow[j]) % p);
            }
            for (int r = 0; r < B4_BLIND_RINGS; r++) {
                u64 bf = b4Key.blind_freq[size_t(pi * B4_BLIND_RINGS + r) * rowElems + rh * 256 + ff];
                for (int j = 0; j < 256; j++)
                    bAdjQ[r * 256 + j] = u32((bf * nttRow[j]) % p);
            }
            int cwIdx = pi * rowElems + rh * 256 + ff;
            i128 lhs = 0;
            for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
                const auto &td = tData[t];
                for (int j = 0; j < T_FOLD; j++) {
                    i128 wTj = postCh.v4TjW[q][t * T_FOLD + j];
                    if (!wTj)
                        continue;
                    for (int b = 0; b < td.nBlks; b++) {
                        i128 wb = wTj * i128(blkW.wBlkC[t][b]);
                        size_t row0 = size_t(b * H_BLK);
                        i128 blkDot = 0;
                        for (int idx = 0; idx < H_BLK; idx++)
                            blkDot += i128(aAdjQ[idx]) * i128(zWAll[t][(row0 + idx) * T_FOLD + j]);
                        lhs += wb * blkDot;
                    }
                    const i64 *rf = &rFoldAll[t][size_t(j) * B4_BLIND_RINGS * 256];
                    i128 bDot = 0;
                    for (int idx = 0; idx < B4_BLIND_RINGS * 256; idx++)
                        bDot += i128(bAdjQ[idx]) * i128(rf[idx]);
                    lhs += wTj * bDot;
                }
                for (int col = 0; col < K_COLS; col++) {
                    i128 aSum = 0;
                    for (int j = 0; j < T_FOLD; j++)
                        aSum += i128(postCh.v4TjW[q][t * T_FOLD + j]) *
                                i128(alphaFold[t][col * T_FOLD + j]);
                    lhs -= aSum * i128(td.cAggCols[size_t(col) * B4_CW + cwIdx]);
                }
            }
            if (checkHonestCone)
                require(lhs % i128(p) == 0, "(V4) exact integer P_B4 divisibility failed");
            quoVals[q] = lhs / i128(p);
        }

        auto finishP61Quo = [&](const i128 *lhs3, Fp3 rhsVal, int qIdx) {
            i128 rhs3[3] = {i128(rhsVal.a), i128(rhsVal.b), i128(rhsVal.c)};
            for (int c = 0; c < 3; c++) {
                i128 diff = lhs3[c] - rhs3[c];
                if (checkHonestCone)
                    require(diff % i128(PRIME_P) == 0,
                            "PRIME_P exact integer divisibility failed at qIdx=" +
                                std::to_string(qIdx) + " c=" + std::to_string(c));
                quoVals[qIdx + c] = diff / i128(PRIME_P);
            }
        };

        // (b) `q = 8..10` & `11..13`: `Libra1` sum & eval:
        {
            i128 zSum[3] = {}, zEv[3] = {};
            Fp3 p2Bp = LibraMaskFp3::pow2Fp3(bpDepth - 1);
            for (int k = 0; k < bpDepth; k++) {
                Fp3 rk = rBp[k], rk2 = rk * rk, rk3 = rk2 * rk;
                i64 limbs4[4][6];
                for (int d = 0; d < 4; d++)
                    split_fp3_6limbs(libra1.coeffs[k][d], limbs4[d]);
                exact_6limb_fp3_contrib(lambdaBp * (p2Bp + p2Bp), limbs4[0], zSum);
                exact_6limb_fp3_contrib(lambdaBp * p2Bp, limbs4[1], zSum);
                exact_6limb_fp3_contrib(lambdaBp * p2Bp, limbs4[2], zSum);
                exact_6limb_fp3_contrib(lambdaBp * p2Bp, limbs4[3], zSum);

                exact_6limb_fp3_contrib(Fp3::one(), limbs4[0], zEv);
                exact_6limb_fp3_contrib(rk, limbs4[1], zEv);
                exact_6limb_fp3_contrib(rk2, limbs4[2], zEv);
                exact_6limb_fp3_contrib(rk3, limbs4[3], zEv);
            }
            finishP61Quo(zSum, proof.bpMaskedClaim, 8);
            finishP61Quo(zEv, proof.bpPortEvals.back(), 11);
        }

        // (c) `q = 14..16` & `17..19`: `V6 + V7` Gram + `Libra2` sum & eval:
        {
            i128 zCl[3] = {}, zEv[3] = {};
            Fp3 p2Lf = LibraMaskFp3::pow2Fp3(leafDepth - 1);
            for (int k = 0; k < leafDepth; k++) {
                Fp3 rk = rLeaf[k], rk2 = rk * rk;
                i64 limbs3[3][6];
                for (int d = 0; d < 3; d++)
                    split_fp3_6limbs(libra2.coeffs[k][d], limbs3[d]);
                exact_6limb_fp3_contrib(lambdaLeaf * (p2Lf + p2Lf), limbs3[0], zCl);
                exact_6limb_fp3_contrib(lambdaLeaf * p2Lf, limbs3[1], zCl);
                exact_6limb_fp3_contrib(lambdaLeaf * p2Lf, limbs3[2], zCl);

                exact_6limb_fp3_contrib(Fp3::one(), limbs3[0], zEv);
                exact_6limb_fp3_contrib(rk, limbs3[1], zEv);
                exact_6limb_fp3_contrib(rk2, limbs3[2], zEv);
            }
            for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
                array<Fp3, K_COLS> uA{}, uD{};
                for (int c = 0; c < K_COLS; c++) {
                    Fp3 sa = Fp3::zero(), sd = Fp3::zero();
                    for (int j = 0; j < T_FOLD; j++) {
                        int al = alphaFold[t][c * T_FOLD + j];
                        sa = sa + aLeaf[t][j].scaleInt(al);
                        sd = sd + dLeaf[t][j].scaleInt(al);
                    }
                    uA[c] = sa;
                    uD[c] = sd;
                }
                for (int r = 0; r < K_COLS; r++)
                    for (int c = r; c < K_COLS; c++) {
                        Fp3 wG = rhoTable[t] * ((r == c) ? (uA[r] * (uD[r] - gammaLin[t]))
                                                         : (uA[r] * uD[c] + uA[c] * uD[r]));
                        i128 gv = tData[t].gramMat[r * K_COLS + c];
                        zCl[0] += i128(wG.a) * gv;
                        zCl[1] += i128(wG.b) * gv;
                        zCl[2] += i128(wG.c) * gv;
                    }
            }
            finishP61Quo(zCl, proof.leafMaskedClaim, 14);
            finishP61Quo(zEv, proof.leafEndValues[OsakaVk::NUM_TABLES * 2], 17);
        }

        // (d) `q = 20..22`: `<eqColBp[t], Y_E^(t)> == targetWitnessBp[t]`:
        {
            i128 zYe[3] = {};
            Fp3 yeRhs = Fp3::zero();
            for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
                yeRhs = yeRhs + postCh.mixYeClaim[t] * targetWitnessBp[t];
                for (int col = 0; col < K_COLS; col++)
                    exact_6limb_fp3_contrib(postCh.mixYeClaim[t] * eqColBp[t][col],
                                            &yeAllLimbs[(t * K_COLS + col) * 6], zYe);
            }
            finishP61Quo(zYe, yeRhs, 20);
        }

        // (e) `q = 23..25` (`(V8)_A`), `26..28` (`(V8)_D`), `29..31` (`Fable §B.3`):
        {
            ExactP61Dot totals[3];
            Fp3 v8RhsA = Fp3::zero(), v8RhsD = Fp3::zero();
            for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
                const auto &tbl = vk.tables[t];
                const auto &td = tData[t];
                Fp3 expA = postCh.mixV8A[t] * (proof.leafEndValues[2 * t] - pubOffA[t]);
                Fp3 expD = postCh.mixV8D[t] * (proof.leafEndValues[2 * t + 1] - pubOffD[t]);
                v8RhsA = v8RhsA + expA;
                v8RhsD = v8RhsD + expD;

                for (int col = 0; col < K_COLS; col++) {
                    Fp3 negAlphaMix = Fp3::zero();
                    for (int j = 0; j < T_FOLD; j++)
                        negAlphaMix = negAlphaMix - postCh.mixB3Fold[t][j].scaleInt(
                                                        alphaFold[t][col * T_FOLD + j]);
                    exact_6limb_fp3_contrib(negAlphaMix, &yeAllLimbs[(t * K_COLS + col) * 6], totals[2].rem);
                }

                // Share the row weights across all 18 fold columns.
                using Dots = array<array<DotFp3, T_FOLD>, 2>;
                const int nt = std::min(12, int(tbl.n));
                vector<Dots> parts(nt);
                par(nt, [&](int task) {
                    auto &local = parts[task];
                    for (u32 w = tbl.n * task / nt; w < tbl.n * (task + 1) / nt; ++w) {
                        Fp3 wl = wLeafWeights[t][w], wb = wBpWeights[t][w];
                        if (wl.isZero() && wb.isZero()) continue;
                        for (int l = 0; l < td.lanes; ++l) {
                            const i32 *z = zWAll[t].p + (size_t(w) * td.lanes + l) * T_FOLD;
                            Fp3 fl = wl * eqLaneLf[t][l], fb = wb * eqLaneBp[t][l];
                            for (int j = 0; j < T_FOLD; ++j) {
                                local[0][j].add(fl, z[j]);
                                local[1][j].add(fb, z[j]);
                            }
                        }
                    }
                });
                ExactP61Dot table[3];
                for (const auto &part : parts)
                    for (int j = 0; j < T_FOLD; j++) {
                        table[0].add(postCh.mixV8A[t] * leafTopMask[t] * aLeaf[t][j], part[0][j]);
                        table[1].add(postCh.mixV8D[t] * leafTopMask[t] * dLeaf[t][j], part[0][j]);
                        table[2].add(postCh.mixB3Fold[t][j] * bpTopMask[t], part[1][j]);
                    }
                if (checkHonestCone)
                    require(table[0].value() == expA && table[1].value() == expD,
                            "leaf transpose mismatch on " + tbl.name);
                for (int i = 0; i < 3; ++i)
                    for (int c = 0; c < 3; ++c) {
                        totals[i].quot[c] += table[i].quot[c];
                        totals[i].rem[c] += table[i].rem[c];
                    }
            }
            finishP61Quo(totals[0].rem, v8RhsA, 23);
            finishP61Quo(totals[1].rem, v8RhsD, 26);
            finishP61Quo(totals[2].rem, Fp3::zero(), 29);
            for (int i = 0; i < 3; ++i)
                for (int c = 0; c < 3; ++c)
                    quoVals[23 + 3*i + c] += totals[i].quot[c];
        }
    }

    // Quotient planes followed by four hiding rings and the two OTP rings.
    vector<i8> uquoPlanar(size_t(PlanarQuoBankLayout::U_QUO_RINGS) * 64, 0);
    {
        i128 q64[64] = {};
        for (int i = 0; i < PlanarQuoBankLayout::NUM_QUO_SCALARS; i++)
            q64[i] = quoVals[i];
        pack_ring_planar_i128(q64, PlanarQuoBankLayout::R_QUO_DATA, uquoPlanar.data());

        Hash hUq("osaka/uquo_lhl_blind/v2");
        hUq.bytes(zkSeed.data(), 32);
        Sample sUq(hUq);
        sUq.sampleSmallMatrix(&uquoPlanar[size_t(PlanarQuoBankLayout::R_QUO_DATA) * 64], 4 * 64, 42);

        // Penultimate ring (`U_QUO_RINGS - 2`): `-otpU2Poly` (`[-42, 42]` negated stays in `[-42, 42]`!):
        for (int j = 0; j < 64; j++)
            uquoPlanar[size_t(PlanarQuoBankLayout::U_QUO_RINGS - 2) * 64 + j] = i8(-otpU2Poly[j]);

        // Final ring (`U_QUO_RINGS - 1`): degree-0 OTP ring supported on multiples of 8 (`d[k*8]`):
        i8 *otpQuoR = &uquoPlanar[size_t(PlanarQuoBankLayout::U_QUO_RINGS - 1) * 64];
        std::fill_n(otpQuoR, 64, i8(0));
        i8 d8[8];
        sUq.sampleSmallMatrix(d8, 8, 42);
        for (int k = 0; k < 8; k++)
            otpQuoR[k * 8] = d8[k];

        vector<u64> uqVec;
        pk.root_uquo.commit_cols_fast_slots(uquoPlanar.data(), uquoPlanar.size(), 1,
                                            PlanarQuoBankLayout::U_QUO_RINGS, 6, uqVec);
        std::copy_n(uqVec.begin(), 6 * 64, proof.u_quo.begin());
    }

    tr.bytes(proof.u_quo.data(), sizeof(proof.u_quo));
    auto sb5 = ScalarBridge5Challenges::sample(tr);

    Hop0StructuredBridge br;
    build_osaka_structured_bridge(vk, h0, b4Key, bin1Key, blkW, bpDepth, leafDepth, lambdaBp, rBp,
                                  bpTopMask, eqLaneBp, eqColBp, wBpWeights, targetWitnessBp,
                                  alphaFold, aLeaf, dLeaf, gammaLin, rhoTable, lambdaLeaf, rLeaf,
                                  eqLaneLf, wLeafWeights, pubOffA, pubOffD, proof, postCh, sb5, br);

    // 9. Evaluate `hop0_bridge_evals` (`5` OTP-masked `K0_36` elements) and `leaf_lq_lifts` (`35` u36s):
    array<K0_36, 5> hop0BridgeFull{}, leafLqFull{};
    {
        // Evaluate `leafLqFull` on `ulibraPlanar[0..99]` + `quotient planes` + `-otpU2` + `otpQuo`:
        const int otpQuoRingRel = PlanarQuoBankLayout::U_QUO_RINGS - 1;
        const int otpU2CopyRingRel = PlanarQuoBankLayout::U_QUO_RINGS - 2;
        for (int rep = 0; rep < 5; rep++) {
            K0_36 acc = K0_36::zero();
            u64 p64[64];
            for (int r = 0; r < 100; r++) {
                auto du = vec64ToK0Dual36(ring, &br.libraWeights[rep][size_t(r) * 64]);
                for (int j = 0; j < 64; j++)
                    p64[j] = q36_from_i64(ulibraPlanar[size_t(r) * 64 + j]);
                auto sl = ring.poly_to_slots_k0(p64);
                for (int s = 0; s < 8; s++)
                    acc = acc + du[s] * sl[s];
            }
            for (int r = 0; r < PlanarQuoBankLayout::R_QUO_DATA; r++) {
                auto du = vec64ToK0Dual36(ring, &br.quoWeights[rep][size_t(r) * 64]);
                for (int j = 0; j < 64; j++)
                    p64[j] = q36_from_i64(uquoPlanar[size_t(r) * 64 + j]);
                auto sl = ring.poly_to_slots_k0(p64);
                for (int s = 0; s < 8; s++)
                    acc = acc + du[s] * sl[s];
            }
            for (int j = 0; j < 64; j++)
                p64[j] = q36_from_i64(uquoPlanar[size_t(otpU2CopyRingRel) * 64 + j]);
            auto slNegOtp = ring.poly_to_slots_k0(p64);
            acc = acc + slNegOtp[rep];

            for (int j = 0; j < 64; j++)
                p64[j] = q36_from_i64(uquoPlanar[size_t(otpQuoRingRel) * 64 + j]);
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

        // Evaluate each bridge functional on the committed Hop-0 digits.
        auto readHop0Ring64 = [&](int colBegin, int relRing, u64 *out64) {
            int col = colBegin + (relRing / dpc0);
            int rIn = relRing % dpc0;
            const i8 *src = &wHop0[(size_t(col) * s0.r_col + rIn) * 64];
            for (int j = 0; j < 64; j++)
                out64[j] = q36_from_i64(src[j]);
        };

        u64 p85[7] = {1ULL};
        for (int l = 1; l <= 6; l++)
            p85[l] = q36_mul(p85[l - 1], 85ULL);

        // (i) Sparse `u_1`:
        {
            std::map<int, array<array<u64, 64>, 5>> touchedU1;
            for (const auto &st : br.u1Sparse)
                for (int l = 0; l < 5; l++) {
                    auto &arr5 = touchedU1[st.ring0 + l];
                    for (int rep = 0; rep < 5; rep++)
                        arr5[rep][st.elem] =
                            q36_add(arr5[rep][st.elem], q36_mul(st.w[rep], p85[l]));
                }
            u64 p64[64];
            for (const auto &[u1Ring, arr5] : touchedU1) {
                readHop0Ring64(0, u1Ring, p64);
                auto sl = ring.poly_to_slots_k0(p64);
                for (int rep = 0; rep < 5; rep++) {
                    auto du = vec64ToK0Dual36(ring, arr5[rep].data());
                    for (int s = 0; s < 8; s++)
                        hop0BridgeFull[rep] = hop0BridgeFull[rep] + du[s] * sl[s];
                }
            }
        }

        // (ii) Dense `u_2` + OTP:
        {
            vector<array<K0_36, 5>> parts(12);
            par(12, [&](int tid) {
                int r0 = (h0.r_u2_data * tid) / 12, r1 = (h0.r_u2_data * (tid + 1)) / 12;
                array<K0_36, 5> loc{};
                u64 p64[64];
                for (int ur = r0; ur < r1; ur++) {
                    readHop0Ring64(h0.u2_col_begin, ur, p64);
                    auto sl = ring.poly_to_slots_k0(p64);
                    for (int rep = 0; rep < 5; rep++) {
                        const u64 *v64 = &br.u2Weights[rep][size_t(ur) * 64];
                        bool any = false;
                        for (int j = 0; j < 64; j++)
                            any |= (v64[j] != 0);
                        if (!any)
                            continue;
                        auto du = vec64ToK0Dual36(ring, v64);
                        for (int s = 0; s < 8; s++)
                            loc[rep] = loc[rep] + du[s] * sl[s];
                    }
                }
                parts[tid] = loc;
            });
            for (const auto &pt : parts)
                for (int rep = 0; rep < 5; rep++)
                    hop0BridgeFull[rep] = hop0BridgeFull[rep] + pt[rep];

            u64 p64[64];
            readHop0Ring64(h0.u2_col_begin, h0.off_otp_ring + h0.r_u2_otp - 1, p64);
            auto slOtp2 = ring.poly_to_slots_k0(p64);
            for (int rep = 0; rep < 5; rep++)
                hop0BridgeFull[rep] = hop0BridgeFull[rep] + slOtp2[rep];
        }

        // (iii) Dense `R_fold`:
        {
            vector<array<K0_36, 5>> parts(12);
            par(12, [&](int tid) {
                int r0 = (h0.r_rfold * tid) / 12, r1 = (h0.r_rfold * (tid + 1)) / 12;
                array<K0_36, 5> loc{};
                u64 p64[64];
                for (int ar = r0; ar < r1; ar++) {
                    readHop0Ring64(h0.aux_col_begin, ar, p64);
                    auto sl = ring.poly_to_slots_k0(p64);
                    for (int rep = 0; rep < 5; rep++) {
                        const u64 *v64 = &br.rfoldWeights[rep][size_t(ar) * 64];
                        bool any = false;
                        for (int j = 0; j < 64; j++)
                            any |= (v64[j] != 0);
                        if (!any)
                            continue;
                        auto du = vec64ToK0Dual36(ring, v64);
                        for (int s = 0; s < 8; s++)
                            loc[rep] = loc[rep] + du[s] * sl[s];
                    }
                }
                parts[tid] = loc;
            });
            for (const auto &pt : parts)
                for (int rep = 0; rep < 5; rep++)
                    hop0BridgeFull[rep] = hop0BridgeFull[rep] + pt[rep];
        }

        // (iv) Block-aligned `Z`:
        //      Notice `sum_{l=0}^2 85^l * Psi(plane_l)[s] == Psi(Z_vals64)[s]` IDENTICALLY in `K0_36^8`!!
        //      So we only call `poly_to_slots_k0(Z_vals64)` once per 64-entry ring.
        array<vector<array<K0_36, 8>>, PlanarQuoBankLayout::NUM_V4_SAMPLES> aDual1024;
        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++) {
            aDual1024[q].resize(1024);
            par(16, [&](int c) {
                u64 v64[64];
                for (int rb = c * 64; rb < (c + 1) * 64; rb++) {
                    for (int e = 0; e < 64; e++)
                        v64[e] = br.aAdj[q][rb * 64 + e] % Q36;
                    aDual1024[q][rb] = vec64ToK0Dual36(ring, v64);
                }
            });
        }
        array<vector<array<K0_36, 8>>, 5> jDual1024;
        for (int rep = 0; rep < 5; rep++) {
            jDual1024[rep].resize(1024);
            par(16, [&](int c) {
                for (int rb = c * 64; rb < (c + 1) * 64; rb++)
                    jDual1024[rep][rb] = vec64ToK0Dual36(ring, &br.jAdj[rep][rb * 64]);
            });
        }

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            const u32 nW = vk.tables[t].n;
            const int bL = int(proof.log2Lanes[t]);
            const int lanes = 1 << bL;
            const int laneMask = lanes - 1;
            const int mRows = int(nW) * lanes;

            for (int b = 0; b < h0.nBlks[t]; b++) {
                vector<array<array<K0_36, 8>, 3>> lfDual(1024), bpDual(1024);
                vector<u8> hasWire(1024, 0);
                par(16, [&](int chunk) {
                    u64 lf64[3][64], bp64[3][64];
                    for (int rb = chunk * 64; rb < (chunk + 1) * 64; rb++) {
                        int row0 = b * H_BLK + rb * 64;
                        if (row0 >= mRows)
                            continue;
                        hasWire[rb] = 1;
                        for (int c = 0; c < 3; c++) {
                            std::fill_n(lf64[c], 64, 0ULL);
                            std::fill_n(bp64[c], 64, 0ULL);
                        }
                        for (int e = 0; e < 64; e++) {
                            int row = row0 + e;
                            if (row >= mRows)
                                break;
                            u32 wWire = u32(row >> bL);
                            int lane = row & laneMask;
                            Fp3 fl = wLeafWeights[t][wWire] * eqLaneLf[t][lane];
                            Fp3 fb = wBpWeights[t][wWire] * eqLaneBp[t][lane];
                            lf64[0][e] = fl.a % Q36;
                            lf64[1][e] = fl.b % Q36;
                            lf64[2][e] = fl.c % Q36;
                            bp64[0][e] = fb.a % Q36;
                            bp64[1][e] = fb.b % Q36;
                            bp64[2][e] = fb.c % Q36;
                        }
                        for (int c = 0; c < 3; c++) {
                            lfDual[rb][c] = vec64ToK0Dual36(ring, lf64[c]);
                            bpDual[rb][c] = vec64ToK0Dual36(ring, bp64[c]);
                        }
                    }
                });

                vector<array<K0_36, 5>> jParts(T_FOLD);
                par(T_FOLD, [&](int j) {
                    int zIdx = (h0.blkOff[t] + b) * T_FOLD + j;
                    array<K0_36, 5> loc{};
                    u64 p64[64];
                    for (int rb = 0; rb < 1024; rb++) {
                        size_t row0 = size_t(b * H_BLK + rb * 64);
                        bool any = false;
                        for (int e = 0; e < 64; e++) {
                            i32 zv = zWAll[t][(row0 + e) * T_FOLD + j];
                            any |= (zv != 0);
                            p64[e] = q36_from_i64(zv);
                        }
                        if (!any)
                            continue;
                        auto zSl = ring.poly_to_slots_k0(p64);

                        K0_36 aDot[PlanarQuoBankLayout::NUM_V4_SAMPLES]{};
                        for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++)
                            for (int s = 0; s < 8; s++)
                                aDot[q] = aDot[q] + aDual1024[q][rb][s] * zSl[s];

                        K0_36 lfDot[3]{}, bpDot[3]{};
                        if (hasWire[rb]) {
                            for (int c = 0; c < 3; c++)
                                for (int s = 0; s < 8; s++) {
                                    lfDot[c] = lfDot[c] + lfDual[rb][c][s] * zSl[s];
                                    bpDot[c] = bpDot[c] + bpDual[rb][c][s] * zSl[s];
                                }
                        }

                        for (int rep = 0; rep < 5; rep++) {
                            for (int q = 0; q < PlanarQuoBankLayout::NUM_V4_SAMPLES; q++)
                                if (br.zCoeffA[zIdx][rep][q])
                                    loc[rep] =
                                        loc[rep] + aDot[q].scale(br.zCoeffA[zIdx][rep][q]);
                            if (br.zCoeffJ[zIdx][rep]) {
                                K0_36 jd = K0_36::zero();
                                for (int s = 0; s < 8; s++)
                                    jd = jd + jDual1024[rep][rb][s] * zSl[s];
                                loc[rep] = loc[rep] + jd.scale(br.zCoeffJ[zIdx][rep]);
                            }
                            if (hasWire[rb]) {
                                for (int c = 0; c < 3; c++) {
                                    if (br.zLeafF3[rep][t][j][c])
                                        loc[rep] = loc[rep] +
                                                   lfDot[c].scale(br.zLeafF3[rep][t][j][c]);
                                    if (br.zBpF3[rep][t][j][c])
                                        loc[rep] = loc[rep] +
                                                   bpDot[c].scale(br.zBpF3[rep][t][j][c]);
                                }
                            }
                        }
                    }
                    jParts[j] = loc;
                });
                for (int j = 0; j < T_FOLD; j++)
                    for (int rep = 0; rep < 5; rep++)
                        hop0BridgeFull[rep] = hop0BridgeFull[rep] + jParts[j][rep];
            }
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
        dummyHop0(9), dummyRoot0(6);
    for (int k = 0; k < 8; k++)
        for (int s = 0; s < 8; s++) {
            alphaColU1[k][s] = sample_k0_36(tr, "h0_acu1", u64(k * 8 + s));
            alphaColU2[k][s] = sample_k0_36(tr, "h0_acu2", u64(k * 8 + s));
        }
    for (int k = 0; k < 6; k++)
        for (int s = 0; s < 8; s++) {
            alphaRootU1[k][s] = sample_k0_36(tr, "h0_aru1", u64(k * 8 + s));
            alphaRootU2[k][s] = sample_k0_36(tr, "h0_aru2", u64(k * 8 + s));
        }
    array<K0_36, 5> muRep;
    for (int rep = 0; rep < 5; rep++)
        muRep[rep] = sample_k0_36(tr, "h0_mu", u64(rep));

    zWAll = {};
    tData = {};
    // 10. Run Uniform 7-Hop `R_36` (`K0_36`) Split-Fold Cascade:
    proof.hops.resize(spec.steps.size());
    vector<i8> wCur = std::move(wHop0);
    vector<K0_36> qTable;
    K0_36 targetCur = K0_36::zero();
    build_osaka_hop0_equations(vk, h0, s0, pk, proof.log2Lanes, eqLaneLf, wLeafWeights, eqLaneBp,
                               wBpWeights, br, alphaColU1, alphaRootU1, alphaColU2, alphaRootU2,
                               dummyHop0, dummyRoot0, muRep, proof.u1_pre_j, proof.u2_post_j,
                               proof.u_pre0_root, hop0BridgeFull, &qTable, nullptr, nullptr,
                               targetCur);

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
            build_step_equations(int(step - 1), prevSp.m_cols, prevSp.r_col, prevSp.kb, prevSp.dz,
                                 sp.m_cols, sp.r_col, sp.r_col - 1, pk.hop_keys[step - 1],
                                 pk.hop_roots[step - 1], pk.root_pre0, proof.u_pre0_root,
                                 pk.root_ulibra, pk.root_uquo, proof.u_libra, proof.u_quo, uPrev,
                                 cPrev, rScPrev, prevFinalClaim, qPrevAtR, ch, &qTable, nullptr,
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
        prove_k0_slot_sumcheck(wCur.data(), wCur.size(), sp.m_cols, sp.r_col, qTable, targetCur,
                               libra, tr, proof.hops[step].rounds, rScCur, zEvS, wEvalAtR, qAtRExact);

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
            nxtLay.total_active_rings + PlanarQuoBankLayout::EXTRA_CARRY_RINGS;

        vector<i8> nextFlat(size_t(totalFlatRings) * 64, 0);
        par(12, [&](int tid) {
            int r0 = (sp.r_col * tid) / 12, r1 = (sp.r_col * (tid + 1)) / 12;
            for (int r = r0; r < r1; r++)
                pack_ring_planar_i64(&zFold[size_t(r) * 64], sp.dz,
                                     &nextFlat[size_t(r * sp.dz) * 64]);
        });
        memcpy(&nextFlat[size_t(nxtLay.off_t_prev) * 64], uInPlanar.data(), uInPlanar.size());
        memcpy(&nextFlat[size_t(nxtLay.total_active_rings) * 64], ulibraPlanar.data(),
               ulibraPlanar.size());
        memcpy(&nextFlat[size_t(nxtLay.total_active_rings + PlanarOsakaLibraLayout::U_LIBRA_RINGS) *
                         64],
               uquoPlanar.data(), uquoPlanar.size());

        int mNext = !isLastHop ? spec.steps[step + 1].m_cols : spec.m_leaf;
        int rNext = !isLastHop ? spec.steps[step + 1].r_col : spec.r_leaf;
        int dpcNext = !isLastHop ? (rNext - 1) : (rNext - 24);
        int blindRingsNext = rNext - dpcNext;

        wCur.assign(size_t(mNext) * rNext * 64, 0);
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

    // 11. Terminal Leaf (`U[4][5]` Zero-Sum LHL Diagonal Mask + 128-Bit CDT-13 Discrete-Gaussian Rejection!):
    const auto &lastSp = spec.steps.back();
    const int bitsRl = int(std::bit_width(unsigned(std::max(1, spec.r_leaf - 1))));
    const int dpcLeaf = spec.r_leaf - 24;
    PlanarStepInputLayout lastLay(lastSp.m_cols, lastSp.r_col, lastSp.kb, lastSp.dz, false);
    const int offLibraBankLeaf = lastLay.total_active_rings;
    const int offQuoBankLeaf = offLibraBankLeaf + PlanarOsakaLibraLayout::U_LIBRA_RINGS;

    auto leafCh = StepTieChallenges::sample(tr, lastSp.kb, false);
    array<K0_36, 5> muLq;
    for (int rep = 0; rep < 5; rep++)
        muLq[rep] = sample_k0_36(tr, "lq_mu", u64(rep));

    vector<K0_36> qLeaf;
    K0_36 targetLeaf = K0_36::zero();
    build_step_equations(int(spec.steps.size() - 1), lastSp.m_cols, lastSp.r_col, lastSp.kb,
                         lastSp.dz, spec.m_leaf, spec.r_leaf, dpcLeaf, pk.hop_keys.back(),
                         pk.hop_roots.back(), pk.root_pre0, proof.u_pre0_root, pk.root_ulibra,
                         pk.root_uquo, proof.u_libra, proof.u_quo, uPrev, cPrev, rScPrev,
                         prevFinalClaim, qPrevAtR, leafCh, &qLeaf, nullptr, nullptr, targetLeaf);

    auto addLeafSlot = [&](int fr, int s, const K0_36 &wt) {
        int col = fr / dpcLeaf, rIn = fr % dpcLeaf;
        size_t idx = (((size_t(col) << bitsRl) + size_t(rIn)) << 3) | size_t(s);
        qLeaf[idx] = qLeaf[idx] + wt;
    };

    const int otpQuoRingRel = PlanarQuoBankLayout::U_QUO_RINGS - 1;
    const int otpU2CopyRingRel = PlanarQuoBankLayout::U_QUO_RINGS - 2;
    for (int rep = 0; rep < 5; rep++) {
        targetLeaf = targetLeaf + muLq[rep] * leafLqFull[rep];
        for (int r = 0; r < 100; r++) {
            auto du = vec64ToK0Dual36(ring, &br.libraWeights[rep][size_t(r) * 64]);
            for (int s = 0; s < 8; s++)
                addLeafSlot(offLibraBankLeaf + r, s, muLq[rep] * du[s]);
        }
        for (int r = 0; r < PlanarQuoBankLayout::R_QUO_DATA; r++) {
            auto du = vec64ToK0Dual36(ring, &br.quoWeights[rep][size_t(r) * 64]);
            for (int s = 0; s < 8; s++)
                addLeafSlot(offQuoBankLeaf + r, s, muLq[rep] * du[s]);
        }
        addLeafSlot(offQuoBankLeaf + otpU2CopyRingRel, rep, muLq[rep]);
        K0_36 otpWt = K0_36::zero();
        otpWt.c[1] = sb5.otpQuoW[rep];
        addLeafSlot(offQuoBankLeaf + otpQuoRingRel, rep, muLq[rep] * otpWt);
    }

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

    // Exact 128-Bit Integer CDT-13 Discrete-Gaussian Rejection Loop (`sigma >= 12 * ||shift||_2` enforced!):
    spliff::CdtGaussianSampler cdt(osUrandom32());
    const size_t nTerm = size_t(spec.r_leaf) * 64;
    vector<i64> yGauss(nTerm), shift(nTerm), zCand(nTerm);
    vector<u64> tGauss;

    for (int attempt = 0;; attempt++) {
        require(attempt < 256, "CDT-13 discrete-Gaussian rejection loop exceeded 256 attempts");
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

        vector<array<i8, 64>> cLeaf(spec.m_leaf);
        for (int col = 0; col < spec.m_leaf; col++)
            cLeaf[col] = sample_challenge_c64(trTry, "leaf_c", col);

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
        proof.leaf_t.insert(proof.leaf_t.end(), tGauss.begin(), tGauss.end());
        proof.leaf_u_cross = std::move(uCrossAll);
        proof.z_terminal = std::move(zCand);
        break;
    }

    lap(tm.outerCascadeMs);
    tm.totalProveMs = nowMs() - tAll0;
    if (tmOut)
        *tmOut = tm;
    return proof.serialize();
}
#endif

} // namespace zkevm
