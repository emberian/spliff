#pragma once
#include "outer_pcs.hpp"
#include "scratch_table.hpp"

namespace spliff {

// ============================================================================
// Unified `ZK-SPLIFF` & `ZK-FastBool` Prover + Zero-GPU Standalone Verifier
//
// Enforces EVERY `[P0]` and `[P1]` audit requirement:
//   1. Single-source `.cone` runtime (zero hardcoded SHA-256/SIMON circuits!),
//      with raw `.cone` SHA-256 absorbed into Fiat-Shamir BEFORE `J`!
//   2. Certified `Profile B4-Strict` (`Rank = 7` for `K <= 256`, `Rank = 8`
//      for `K = 1,024`) with cache-resident shared-block `A_blk` (`3.5 MiB`) +
//      MLWE discrete-Gaussian block blinding (`CDT-7`, `>= 134b PQ MLWE`) +
//      exact integer `J_blk` (`4.0 MiB` `Bin1`, zero FP32 `cblas_sgemm`!).
//   3. Combined **V6 + V7 + V8 (public I/O + ties)** Libra-masked degree-2
//      `Fp3` sumcheck (`<a, V'_i>(<d, V'_i> - gamma)`) with certified mod-`p61`
//      no-wrap check AND `< 0.12 ms` Kronecker reverse-DAG `L_inst^T` tie!
//   4. 100% True Zero-Knowledge Hiding + `< 103 KiB` On-Disk `.spliff` Proof:
//      - `C`, `Y`, `G`, and `Z` are NEVER sent in the clear!
//      - Pre-`J` root `u_1` (`1,728 B`, LHL-blinded) commits `C_blk`.
//      - Post-`J` root `u_2` (`1,728 B`, LHL-blinded) commits `(Y_blk, G, Libra)`.
//      - 6-hop uniform `R_36` (`K0_36`) base-85 split-fold cascade + terminal
//        128-bit integer CDT discrete-Gaussian rejection (`sigma = 55,671.93`),
//        verifying BOTH `L2` AND `L_inf` bounds on `z_terminal`!
// ============================================================================

struct StageTimings {
    double setup_ms = 0;
    double trace_ms = 0;
    double commit_ms = 0;
    double proj_ms = 0;
    double gram_ms = 0;
    double fold_ms = 0;
    double sumcheck_ms = 0;
    double tie_ms = 0;
    double outer_cap_ms = 0;
    double total_prove_ms = 0;
};

struct VerifyTimings {
    double pub_fold_ms = 0;
    double core_verify_ms = 0; // everything excluding public-statement fold!
    double total_verify_ms = 0;
};

// Deterministic layout of Hop-0 base-85 digits is defined by `PlanarHop0Layout` in `cascade_tie.hpp`.

// Public CRS keys shared identically by Prover and Standalone Zero-GPU Verifier:
struct OuterPublicKeys {
    StreamMatrix36 root_u1_blk{PC_WIRE_PREFIX "/root_u1_blk/v3", 100};
    StreamMatrix36 root_u1{PC_WIRE_PREFIX "/root_u1/v3", 101};
    StreamMatrix36 root_ulibra{PC_WIRE_PREFIX "/root_ulibra/v3", 103};
    StreamMatrix36 root_u2_blk{PC_WIRE_PREFIX "/root_u2_blk/v4", 106};
    StreamMatrix36 root_u2{PC_WIRE_PREFIX "/root_u2/v3", 102};
    StreamMatrix36 root_u3_blk{PC_WIRE_PREFIX "/root_u3_blk/v3", 104};
    StreamMatrix36 root_u3{PC_WIRE_PREFIX "/root_u3/v3", 105};
    vector<StreamMatrix36> hop_keys;
    vector<StreamMatrix36> hop_roots_pre;  // [P0-1 FIX]: commits `T_s` BEFORE step sumcheck!
    vector<StreamMatrix36> hop_roots_post; // commits `Z_ev_s` AFTER step sumcheck & BEFORE `c_s`!
    StreamMatrix36 leaf_key{PC_WIRE_PREFIX "/leaf_key/v3", 300};

    explicit OuterPublicKeys(size_t n_hops, bool metal = false) {
        root_u1_blk.use_metal = root_u2_blk.use_metal = root_u3_blk.use_metal = metal;
        hop_keys.reserve(n_hops);
        hop_roots_pre.reserve(n_hops);
        hop_roots_post.reserve(n_hops);
        for (size_t i = 0; i < n_hops; ++i) {
            hop_keys.emplace_back(PC_WIRE_PREFIX "/hop_key/v3", int(200 + i));
            hop_keys.back().use_metal = metal;
            hop_roots_pre.emplace_back(PC_WIRE_PREFIX "/hop_root_pre/v3", int(230 + i));
            hop_roots_post.emplace_back(PC_WIRE_PREFIX "/hop_root_post/v3", int(260 + i));
        }
    }
};

// ============================================================================
// Fiat-Shamir Transcript v3 (Fixes [P0-1..P0-5]: Binds `.cone` SHA-256 + Split Statement!)
// ============================================================================
struct TranscriptV2 {
    Hash h{PC_WIRE_PREFIX "/spliff/zk_succinct/v3"};

    Hash bind_u1(const ConeDesc &cone, const PublicStatement &stmt, u8 arm_mode,
                 const array<u64, 6 * 64> &u1, const array<u64, 10 * 64> &ulibra) {
        const auto &s = stmt.shape;
        h.bytes(cone.cone_sha256.data(), 32); // Fable §4.6 #7: bind exact `.cone` SHA-256!
        h.put(arm_mode);
        h.put(s.n);
        h.put(s.total_inputs);
        h.put(s.pub_inputs);
        h.put(s.outputs);
        h.put(s.pub_ties);
        h.put(s.lanes);
        h.put(s.m);
        h.put(s.B_blks);
        h.put(s.H_blk);
        h.put(s.bits);
        h.put(P_B4);
        h.put(PRIME61);
        h.put(Q36);
        h.put(s.K);
        h.put(s.T);
        h.put(s.Rank);
        h.put(s.R);
        h.put(s.z_max);
        i64 b_proj_sq = 1296LL * s.H_blk;
        h.put(b_proj_sq);
        if (!stmt.pub.empty())
            bind_blob(h, stmt.pub.data(), stmt.pub.size() * sizeof(u64));
        h.bytes(u1.data(), sizeof(u1));
        h.bytes(ulibra.data(), sizeof(ulibra));
        h.put(u32(0x55315f4au)); // "U1_J"
        Hash j_seed(PC_WIRE_PREFIX "/Bin1_shared_blk/v3");
        j_seed.put(h.digest());
        return j_seed;
    }

    // [P1-3 FIX]: Sample ZeroCheck point `tau` for FastBool AFTER `(u1, u_libra)`!
    void sample_fastbool_tau(int n_fb_base_bits, vector<Fp3> &tau_out) {
        h.put(u32(0x46425441u)); // "FBTA"
        SampleFp3 smp(h);
        tau_out.resize(n_fb_base_bits);
        for (int i = 0; i < n_fb_base_bits; ++i)
            tau_out[i] = smp.field();
    }

    void bind_u2_and_sample_alpha(const array<u64, 6 * 64> &u2, Int8Folder &folder) {
        h.bytes(u2.data(), sizeof(u2));
        h.put(u32(0x55325f41u)); // "U2_A"
        folder.sample(h);
    }

    void sample_stage1_mixers(int T, vector<Fp3> &mix_a, vector<Fp3> &mix_d, Fp3 &gamma_v6,
                              vector<Fp3> &gamma_out, vector<Fp3> &gamma_tie) {
        h.put(u32(0x53315f4du)); // "S1_M"
        SampleFp3 smp(h);
        mix_a.resize(T);
        mix_d.resize(T);
        for (int i = 0; i < T; ++i)
            mix_a[i] = smp.field();
        for (int i = 0; i < T; ++i)
            mix_d[i] = smp.field();
        gamma_v6 = smp.field(); // [P0 FIX]: enforces V6 linear positive-cone check!
        for (auto &x : gamma_out)
            x = smp.field(); // enforces V8 public output pins!
        for (auto &x : gamma_tie)
            x = smp.field(); // enforces V8 public input ties!
    }
};

// ============================================================================
// Kronecker Adjoint Tie (`< 0.12 ms` — ONE Reverse Pass Over `.cone` Ops!)
// Enforces V6 + V7 + V8 (public outputs & tied PUBLIC inputs; private inputs are witness!)
// ============================================================================
struct FoldedPublicStatement {
    vector<i32> pub_folded; // [(pub_inputs + outputs) * lanes * T]
    FoldedPublicStatement(const PublicStatement &stmt, const Int8Folder &folder)
        : pub_folded(size_t(stmt.shape.pub_inputs + stmt.shape.outputs) * stmt.shape.lanes * stmt.shape.T) {
        int io_rows = (stmt.shape.pub_inputs + stmt.shape.outputs) * stmt.shape.lanes;
        if (io_rows > 0)
            folder.fold_cpu_raw(reinterpret_cast<const u32 *>(stmt.pub.data()), pub_folded.data(),
                                io_rows);
    }
};

struct KroneckerAdjointWeights {
    int lanes = 0, n = 0;
    vector<Fp3> eq_lane; // [lanes]
    ScratchTable<Fp3> adj_w;   // [n]: extended witness weights (`cone.extended_w_rows()`)
    Fp3 const_term = Fp3::zero();
    Fp3 active_gate_sum = Fp3::zero();
    Fp3 pub_in_term_a = Fp3::zero(), pub_in_term_d = Fp3::zero();
    Fp3 expected_out_a = Fp3::zero(), expected_out_d = Fp3::zero();
};

inline KroneckerAdjointWeights compute_kronecker_adjoint(
    const ConeDesc &cone, const WorkloadShape &sh, std::span<const Fp3> r_sc,
    std::span<const Fp3> mix_a, std::span<const Fp3> mix_d, std::span<const i64> sigma_t,
    const FoldedPublicStatement &pub_f, std::span<const Fp3> gamma_out,
    std::span<const Fp3> gamma_tie) {

    KroneckerAdjointWeights kw;
    kw.lanes = sh.lanes;
    kw.n = sh.n;
    int low_bits = std::countr_zero(unsigned(sh.lanes));
    kw.eq_lane = build_eq_fp3(r_sc.subspan(0, low_bits));
    auto eq_gate_full = build_eq_fp3(r_sc.subspan(low_bits));
    vector<Fp3> row_w(sh.n, Fp3::zero());
    for (int i = 0; i < sh.n; ++i) {
        row_w[i] = eq_gate_full[i];
        kw.active_gate_sum = kw.active_gate_sum + row_w[i];
    }

    Fp3 const_adj;
    vector<Fp3> pub_in_adj;
    cone.adjoint_fp3_split(row_w, gamma_out, gamma_tie, const_adj, pub_in_adj, kw.adj_w.resident());

    DotFp3 sig_a, sig_d;
    for (int t = 0; t < sh.T; ++t) {
        sig_a.add(mix_a[t], sigma_t[t]);
        sig_d.add(mix_d[t], sigma_t[t]);
    }
    kw.const_term = const_adj;
    kw.pub_in_term_a = sig_a.sum() * const_adj;
    kw.pub_in_term_d = sig_d.sum() * const_adj;

    // Public input contribution ONLY over `j < sh.pub_inputs` ([P0-5 FIX]!):
    for (int j = 0; j < sh.pub_inputs; ++j) {
        if (pub_in_adj[j] == Fp3::zero())
            continue;
        Fp3 va = Fp3::zero(), vd = Fp3::zero();
        for (int k = 0; k < sh.lanes; ++k) {
            const i32 *pf = &pub_f.pub_folded[(size_t(j) * sh.lanes + k) * sh.T];
            DotFp3 da, dd;
            for (int t = 0; t < sh.T; ++t) {
                da.add(mix_a[t], pf[t]);
                dd.add(mix_d[t], pf[t]);
            }
            va = va + da.sum() * kw.eq_lane[k];
            vd = vd + dd.sum() * kw.eq_lane[k];
        }
        kw.pub_in_term_a = kw.pub_in_term_a + va * pub_in_adj[j];
        kw.pub_in_term_d = kw.pub_in_term_d + vd * pub_in_adj[j];
    }

    // Expected public output contribution (`gamma_out[j]` on `pub_out`):
    for (int j = 0; j < sh.outputs; ++j) {
        Fp3 va = Fp3::zero(), vd = Fp3::zero();
        for (int k = 0; k < sh.lanes; ++k) {
            const i32 *pf = &pub_f.pub_folded[(size_t(sh.pub_inputs + j) * sh.lanes + k) * sh.T];
            DotFp3 da, dd;
            for (int t = 0; t < sh.T; ++t) {
                da.add(mix_a[t], pf[t]);
                dd.add(mix_d[t], pf[t]);
            }
            va = va + da.sum() * kw.eq_lane[k];
            vd = vd + dd.sum() * kw.eq_lane[k];
        }
        kw.expected_out_a = kw.expected_out_a + va * gamma_out[j];
        kw.expected_out_d = kw.expected_out_d + vd * gamma_out[j];
    }
    return kw;
}

// ============================================================================
// Outer `K0_36` Degree-2 Slot Sumcheck Prover & Verifier (with Libra HVZK!)
//   Proves `sum_{col < m_cols, r < r_col, s < 8} Psi(W[col, r])[s] * Q[col, r, s] == target`
//   with Libra mask `R_libra` so ZERO witness sums leak!
// ============================================================================
// Adds the mask to one round's sum over the tables, absorbs the message
// and draws the challenge. Table rounds and tile rounds share it.
struct K0RoundDriver {
    const LibraMaskK0 &libra;
    Hash &tr;
    vector<RoundK0_36> &rounds;
    vector<K0_36> &challenges;
    K0_36 running;

    K0_36 send(int rnd, const RoundK0_36 &data) {
        RoundK0_36 msg = libra.round_poly(rnd, std::span<const K0_36>(challenges.data(), rnd));
        msg.at0 = msg.at0 + data.at0;
        msg.at1 = msg.at1 + data.at1;
        msg.leading = msg.leading + data.leading;
        SPLIFF_CHECK(msg.at0 + msg.at1 == running);
        rounds[rnd] = msg;
        tr.put(rnd);
        tr.put(msg.at0);
        tr.put(msg.leading);
        K0_36 r_i = sample_k0_36(tr, "sc_r", u64(rnd));
        challenges[rnd] = r_i;
        running = msg.eval(r_i);
        return r_i;
    }
};

// Rounds `first .. n_vars - 1` over two resident tables of `len` entries.
inline void k0_table_rounds(auto &p_table, auto &q_cur, size_t len, int first, int n_vars,
                            K0RoundDriver &driver) {
    for (int rnd = first; rnd < n_vars; ++rnd) {
        size_t half = len >> 1;
        int nt = (half >= 4096) ? std::min(12, g_max_threads) : 1;
        vector<RoundK0_36> parts(nt, {K0_36::zero(), K0_36::zero(), K0_36::zero()});
        size_t chunk = (half + nt - 1) / nt;

        par_for(nt, [&](int tid) {
            size_t b0 = size_t(tid) * chunk, b1 = std::min(half, b0 + chunk);
            K0Dot a0, a1, ld;
            for (size_t j = b0; j < b1; ++j) {
                const K0_36 &p0 = p_table[2 * j], &p1 = p_table[2 * j + 1];
                const K0_36 &q0 = q_cur[2 * j], &q1 = q_cur[2 * j + 1];
                a0.add(p0, q0);
                a1.add(p1, q1);
                ld.add(p1 - p0, q1 - q0);
            }
            parts[tid] = {a0.sum(), a1.sum(), ld.sum()};
        });

        RoundK0_36 data{};
        for (const auto &pt : parts) {
            data.at0 = data.at0 + pt.at0;
            data.at1 = data.at1 + pt.at1;
            data.leading = data.leading + pt.leading;
        }
        K0_36 r_i = driver.send(rnd, data);

        // In-place compaction: writing j would race the worker reading
        // input j for output j/2. Process a small prefix in order, then
        // each [lo,2*lo) wave reads exclusively from [2*lo,4*lo).
        auto fold_range = [&](size_t b0, size_t b1) {
            for (size_t j = b0; j < b1; ++j) {
                p_table[j] = p_table[2 * j] + (p_table[2 * j + 1] - p_table[2 * j]) * r_i;
                q_cur[j] = q_cur[2 * j] + (q_cur[2 * j + 1] - q_cur[2 * j]) * r_i;
            }
        };
        size_t prefix = nt == 1 ? half : std::min(half, size_t(1024));
        fold_range(0, prefix);
        for (size_t lo = prefix; lo < half; lo *= 2) {
            par_for(nt, [&](int tid) {
                fold_range(lo + lo * tid / nt, lo + lo * (tid + 1) / nt);
            });
        }
        len = half;
    }
}

inline void fold_k0_slot_sumcheck(
    const auto &w_digits, size_t w_len, int m_cols, int r_col, ScratchTable<K0_36> &q_cur,
    K0_36 raw_target, const LibraMaskK0 &libra, Hash &tr, K0_36 &masked_claim_out,
    vector<RoundK0_36> &rounds_out, vector<K0_36> &r_chal_out, vector<u64> &z_eval_polys_out,
    K0_36 &w_eval_at_r_out) {

    const auto &ring = ring36();
    int bits_r = int(std::bit_width(unsigned(std::max(1, r_col - 1))));
    int bits_c = int(std::bit_width(unsigned(std::max(1, m_cols - 1))));
    int n_vars = 3 + bits_r + bits_c;
    size_t n_pow2 = 1ULL << n_vars;
    SPLIFF_CHECK(q_cur.size() == n_pow2 && libra.n_vars == n_vars);

    // Build slot-transformed witness table `p_table[idx(col, r, s)] = Psi(W[col, r])[s]`:
    ScratchTable<K0_36> p_table;
    p_table.zero(n_pow2);
    auto load_slots = [&](int col, int r) {
        u64 poly64[64];
        size_t base = (size_t(col) * r_col + r) * 64;
        for (int j = 0; j < 64; ++j)
            poly64[j] = q36_from_signed(base + j < w_len ? i64(w_digits[base + j]) : 0);
        return ring.poly_to_slots_k0(poly64);
    };
    par_for(m_cols, [&](int col) {
        for (int r = 0; r < r_col; ++r) {
            auto slots = load_slots(col, r);
            size_t idx0 = (((size_t(col) << bits_r) + size_t(r)) << 3);
            for (int s = 0; s < 8; ++s)
                p_table[idx0 + s] = slots[s];
        }
    });

    masked_claim_out = raw_target + libra.hypercube_sum();
    // Note: when `libra` is zero-sum (`LibraMaskK0`), `masked_claim_out == raw_target` is NOT sent on the wire,
    // and `raw_target` is deterministically known to both Prover and Verifier!
    tr.put(masked_claim_out);

    rounds_out.resize(n_vars);
    r_chal_out.resize(n_vars);
    K0RoundDriver driver{libra, tr, rounds_out, r_chal_out, masked_claim_out};
    k0_table_rounds(p_table, q_cur, n_pow2, 0, n_vars, driver);

    w_eval_at_r_out = p_table[0];
    K0_36 l_end = libra.eval_at_point(r_chal_out);
    SPLIFF_CHECK(p_table[0] * q_cur[0] + l_end == driver.running);

    // Compute per-column 8-slot evaluation `Z_s[col, s] = sum_{r=0}^{r_col-1} eq_r[r] * Psi(W[col, r])[s]`!
    // Stored as `m_cols * 64` `u36` integers (`8` `K0_36` slot values per column — `8x` smaller than coefficient rings!):
    auto eq_r = build_eq_k0_36(std::span<const K0_36>(r_chal_out.data() + 3, bits_r));
    z_eval_polys_out.assign(size_t(m_cols) * 64, 0ULL);
    par_for(m_cols, [&](int col) {
        array<K0_36, 8> acc;
        acc.fill(K0_36::zero());
        for (int r = 0; r < r_col; ++r) {
            const K0_36 &er = eq_r[r];
            // Re-transform the small digit representation instead of
            // retaining a second full-size extension-field table.
            auto slots = load_slots(col, r);
            for (int s = 0; s < 8; ++s)
                acc[s] = acc[s] + er * slots[s];
        }
        u64 *dst = z_eval_polys_out.data() + size_t(col) * 64;
        for (int s = 0; s < 8; ++s)
            std::copy_n(acc[s].c.data(), 8, dst + s * 8);
    });
}

// The same sumcheck without full-height tables. `eval(col, r0, r1, p, q)`
// writes the eight slot values of rings [r0, r1) of one column, eight per
// ring, and may run on several threads at once. The first `tiled_rounds`
// rounds are answered three at a time from one sweep over the tiles:
// a sweep sums the 8 x 8 products of each group's eight partial folds,
// and those 64 sums determine three round messages. The tables are then
// built already folded, `2^tiled_rounds` times smaller.
template <class Eval>
inline void tiled_k0_slot_sumcheck(
    Eval &&eval, int m_cols, int r_col, int tile_rings, int tiled_rounds,
    K0_36 raw_target, const LibraMaskK0 &libra, Hash &tr, K0_36 &masked_claim_out,
    vector<RoundK0_36> &rounds_out, vector<K0_36> &r_chal_out,
    K0_36 &w_eval_at_r_out, K0_36 &q_eval_at_r_out) {

    int bits_r = int(std::bit_width(unsigned(std::max(1, r_col - 1))));
    int bits_c = int(std::bit_width(unsigned(std::max(1, m_cols - 1))));
    int n_vars = 3 + bits_r + bits_c;
    SPLIFF_CHECK(libra.n_vars == n_vars && tiled_rounds >= 0 && tiled_rounds % 3 == 0 &&
                 tiled_rounds <= 3 + bits_r);

    // A tile is a power of two of rings inside one column, so it holds
    // whole groups of every sweep and whole cells of the folded tables.
    int align = tiled_rounds > 3 ? 1 << (tiled_rounds - 3) : 1;
    int tile = std::min(int(std::bit_ceil(unsigned(std::max(tile_rings, align)))), 1 << bits_r);
    int per_col = (r_col + tile - 1) / tile;
    int n_tiles = m_cols * per_col;
    int n_chunks = std::min(n_tiles, 8 * std::max(1, g_max_threads));
    // sweep(body): body(chunk, col, r0, p, q) for each tile, with rings past r_col left zero.
    auto sweep = [&](auto &&body) {
        par_for(n_chunks, [&](int chunk) {
            vector<K0_36> p(size_t(tile) * 8), q(size_t(tile) * 8);
            int t0 = int(i64(n_tiles) * chunk / n_chunks), t1 = int(i64(n_tiles) * (chunk + 1) / n_chunks);
            for (int t = t0; t < t1; ++t) {
                int col = t / per_col, r0 = (t % per_col) * tile, r1 = std::min(r_col, r0 + tile);
                std::fill(p.begin(), p.end(), K0_36::zero());
                std::fill(q.begin(), q.end(), K0_36::zero());
                eval(col, r0, r1, p.data(), q.data());
                body(chunk, col, r0, p.data(), q.data());
            }
        });
    };

    masked_claim_out = raw_target + libra.hypercube_sum();
    tr.put(masked_claim_out);
    rounds_out.resize(n_vars);
    r_chal_out.resize(n_vars);
    K0RoundDriver driver{libra, tr, rounds_out, r_chal_out, masked_claim_out};

    using Products = array<array<K0_36, 8>, 8>;
    for (int level = 0; level < tiled_rounds; level += 3) {
        // Below `level` every ring is already one value: its slots folded by
        // the first three challenges, weighted by its place in the partial fold.
        auto eq_slot = build_eq_k0_36(std::span<const K0_36>(r_chal_out.data(), level ? 3 : 0));
        auto eq_ring = build_eq_k0_36(std::span<const K0_36>(r_chal_out.data() + 3, level ? level - 3 : 0));
        int part = level ? 1 << (level - 3) : 1, group = 8 * part;
        vector<Products> sums(n_chunks);
        sweep([&](int chunk, int, int, const K0_36 *p, const K0_36 *q) {
            Products &m = sums[chunk];
            if (!level) {
                K0Dot dots[8][8];
                for (int r = 0; r < tile; ++r)
                    for (int i = 0; i < 8; ++i)
                        for (int j = 0; j < 8; ++j)
                            dots[i][j].add(p[r * 8 + i], q[r * 8 + j]);
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j < 8; ++j)
                        m[i][j] = m[i][j] + dots[i][j].sum();
                return;
            }
            for (int g = 0; g < tile; g += group) {
                array<K0_36, 8> pf{}, qf{};
                for (int i = 0; i < 8; ++i)
                    for (int u = 0; u < part; ++u) {
                        const K0_36 *pr = p + size_t(g + i * part + u) * 8, *qr = q + size_t(g + i * part + u) * 8;
                        K0_36 ps{}, qs{};
                        for (int s = 0; s < 8; ++s) {
                            ps = ps + eq_slot[s] * pr[s];
                            qs = qs + eq_slot[s] * qr[s];
                        }
                        pf[i] = pf[i] + eq_ring[u] * ps;
                        qf[i] = qf[i] + eq_ring[u] * qs;
                    }
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j < 8; ++j)
                        m[i][j] = m[i][j] + pf[i] * qf[j];
            }
        });
        Products m{};
        for (const auto &part_sum : sums)
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j)
                    m[i][j] = m[i][j] + part_sum[i][j];
        for (int width = 8, rnd = level; width > 1; width /= 2, ++rnd) {
            RoundK0_36 data{};
            for (int j = 0; j < width; j += 2) {
                data.at0 = data.at0 + m[j][j];
                data.at1 = data.at1 + m[j + 1][j + 1];
                data.leading = data.leading + m[j + 1][j + 1] - m[j + 1][j] - m[j][j + 1] + m[j][j];
            }
            K0_36 r = driver.send(rnd, data), nr = K0_36::one() - r;
            K0_36 w00 = nr * nr, w01 = nr * r, w11 = r * r;
            for (int i = 0; i < width / 2; ++i)
                for (int j = 0; j < width / 2; ++j)
                    m[i][j] = w00 * m[2 * i][2 * j] + w01 * (m[2 * i][2 * j + 1] + m[2 * i + 1][2 * j]) +
                              w11 * m[2 * i + 1][2 * j + 1];
        }
    }

    // Build both tables after `tiled_rounds` folds.
    size_t len = size_t(1) << (n_vars - tiled_rounds);
    vector<K0_36> p_table(len), q_table(len);
    {
        auto eq_slot = build_eq_k0_36(std::span<const K0_36>(r_chal_out.data(), tiled_rounds ? 3 : 0));
        auto eq_ring =
            build_eq_k0_36(std::span<const K0_36>(r_chal_out.data() + 3, tiled_rounds ? tiled_rounds - 3 : 0));
        int part = int(eq_ring.size());
        sweep([&](int, int col, int r0, const K0_36 *p, const K0_36 *q) {
            size_t base = (size_t(col) << bits_r) + size_t(r0);
            if (!tiled_rounds) {
                std::copy_n(p, size_t(tile) * 8, &p_table[base << 3]);
                std::copy_n(q, size_t(tile) * 8, &q_table[base << 3]);
                return;
            }
            for (int g = 0; g < tile; g += part) {
                K0_36 pf{}, qf{};
                for (int u = 0; u < part; ++u) {
                    K0_36 ps{}, qs{};
                    for (int s = 0; s < 8; ++s) {
                        ps = ps + eq_slot[s] * p[size_t(g + u) * 8 + s];
                        qs = qs + eq_slot[s] * q[size_t(g + u) * 8 + s];
                    }
                    pf = pf + eq_ring[u] * ps;
                    qf = qf + eq_ring[u] * qs;
                }
                size_t cell = (base + size_t(g)) / size_t(part);
                p_table[cell] = pf;
                q_table[cell] = qf;
            }
        });
    }
    k0_table_rounds(p_table, q_table, len, tiled_rounds, n_vars, driver);

    w_eval_at_r_out = p_table[0];
    q_eval_at_r_out = q_table[0];
    SPLIFF_CHECK(p_table[0] * q_table[0] + libra.eval_at_point(r_chal_out) == driver.running);
}

inline void prove_k0_slot_sumcheck(
    const i8 *w_digits, size_t w_len, int m_cols, int r_col, const vector<K0_36> &q_table,
    K0_36 raw_target, const LibraMaskK0 &libra, Hash &tr, K0_36 &masked_claim_out,
    vector<RoundK0_36> &rounds_out, vector<K0_36> &r_chal_out, vector<u64> &z_eval_polys_out,
    K0_36 &w_eval_at_r_out) {

    ScratchTable<K0_36> q;
    q.resident() = q_table;
    fold_k0_slot_sumcheck(w_digits, w_len, m_cols, r_col, q, raw_target, libra, tr,
                          masked_claim_out, rounds_out, r_chal_out, z_eval_polys_out, w_eval_at_r_out);
}

inline bool replay_k0_slot_sumcheck(K0_36 masked_claim, const vector<RoundK0_36> &rounds,
                                    Hash &tr, vector<K0_36> &r_out, K0_36 &final_claim_out) {
    if (!masked_claim.valid())
        return false;
    tr.put(masked_claim);
    K0_36 claim = masked_claim;
    r_out.resize(rounds.size());
    for (size_t i = 0; i < rounds.size(); ++i) {
        RoundK0_36 q = rounds[i];
        q.at1 = claim - q.at0; // reconstruct elided `at1`!
        if (!q.valid())
            return false;
        tr.put(int(i));
        tr.put(q.at0);
        tr.put(q.leading);
        r_out[i] = sample_k0_36(tr, "sc_r", u64(i));
        claim = q.eval(r_out[i]);
    }
    final_claim_out = claim;
    return true;
}

// ============================================================================
// Helper: Add Base-85 Gadget-Reconstructed Linear Functional on `w_digits`
//   For `n_items` values starting at `digit_offset` (each encoded in `n_dig`
//   base-85 digits `d_0 + 85*d_1 + ...`), adds `weight[i] * val[i]` into:
//   - Prover's `q_table` (via `vec64_to_k0_dual`), OR
//   - Verifier's `q_eval` at `(eq_col, eq_r, eq_c64)` in `O(n_items)`!
// ============================================================================
struct SlotTableCursor {
    int m_cols, r_col, bits_r, bits_c;
    SlotTableCursor(int mc, int rc)
        : m_cols(mc), r_col(rc),
          bits_r(int(std::bit_width(unsigned(std::max(1, rc - 1))))),
          bits_c(int(std::bit_width(unsigned(std::max(1, mc - 1))))) {}

    size_t n_pow2() const { return 1ULL << (3 + bits_r + bits_c); }
};

} // namespace spliff
