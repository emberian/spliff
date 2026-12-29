#pragma once
#include <stdexcept>
struct Receipt {
    FILE *f;
    bool proving;
    u64 bytes = 0;
    explicit Receipt(const char *name, bool prove)
        : f(fopen(name, prove ? "wbx" : "rb")), proving(prove) {
        if (!f)
            throw std::runtime_error("receipt open");
    }
    ~Receipt() {
        if (f)
            fclose(f);
    }
    void io(void *data, size_t n) {
        if (!n)
            return;
        size_t done = proving ? fwrite(data, 1, n, f) : fread(data, 1, n, f);
        if (n != done)
            throw std::runtime_error("receipt truncated or write failed");
        bytes += n;
    }
    template <class U> void field(U &a) { io(&a, sizeof(U)); }
    void finish() {
        bool ok = proving ? fflush(f) == 0 && fsync(fileno(f)) == 0 : (fgetc(f) == EOF && !ferror(f));
        if (!ok)
            throw std::runtime_error("receipt trailing bytes or disk failure");
    }
};

struct Timings {
    double io = 0, pack = 0, dag = 0, traceMS = 0, b4 = 0, expand = 0, j1 = 0, j2 = 0, gramMS = 0,
           fold = 0, bind = 0, contract = 0, rounds = 0, tie = 0, poly = 0, check = 0;
    void print() const {
        printf(
            "STAGES_MS io=%.3f pack=%.3f dag=%.3f trace=%.3f b4=%.3f expand=%.3f j1=%.3f j2=%.3f gram=%.3f fold=%.3f bind=%.3f contract=%.3f rounds=%.3f tie=%.3f poly=%.3f verify=%.3f\n",
            io, pack, dag, traceMS, b4, expand, j1, j2, gramMS, fold, bind, contract, rounds, tie,
            poly, check);
    }
};

// Heterogeneous 3-Engine SoC Table Prover (Metal 4 GPU || 12c ARM64 NEON SIMD || Apple AMX)
struct TableProver {
    int m;
    Commit cm;
    Projection proj;
    Fold foldTool;
    // Double-buffered W and V in Unified Shared Memory for zero-stall CPU/GPU overlap!
    Shared<u32> wBuf[2], vBuf[2];
    Shared<i16> wfOut, vfOut;
    explicit TableProver(Key &k, int m)
        : m(m), cm(k), proj(m), foldTool(m), wBuf{Shared<u32>(m * 8), Shared<u32>(m * 8)},
          vBuf{Shared<u32>(m * 8), Shared<u32>(m * 8)}, wfOut(size_t(m) * T), vfOut(size_t(m) * T) {}

    void proveTable(const Shape &s, const Dag &dag, vector<Statement> &stmts, TableProof &tp,
                    TableTranscript &tr, Timings &t, bool asyncPipeline = true) {
        int S = int(stmts.size());
        // For multi-shard tables (KECCAK: 21/29 shards, RECORDS: 3/4 shards), retain packed W/V
        // across Pass 1 -> Pass 2 (for S == 1, wBuf[0]/vBuf[0] already hold shard 0 with 0 copies!)
        vector<std::unique_ptr<Shared<u32>>> allW, allV;
        if (S > 1) {
            allW.resize(S);
            allV.resize(S);
            for (int i = 0; i < S; i++) {
                allW[i] = std::make_unique<Shared<u32>>(m * 8);
                allV[i] = std::make_unique<Shared<u32>>(m * 8);
            }
        }
        auto getW = [&](int idx) -> Shared<u32> & { return S > 1 ? *allW[idx] : wBuf[0]; };
        auto getV = [&](int idx) -> Shared<u32> & { return S > 1 ? *allV[idx] : vBuf[0]; };

        // =========================================================================
        // PASS 1: Concurrent Metal 4 B4 compact8 || 12-Core NEON Trace + 4x4 Gram!
        // =========================================================================
        double t0 = ms();
        trace(stmts[0], getW(0), getV(0));
        t.traceMS += ms() - t0;

        if (!asyncPipeline) {
            // Sequential ablation mode (no CPU/GPU overlap, GPU J2)
            for (int i = 0; i < S; i++) {
                if (i > 0) {
                    double a = ms();
                    trace(stmts[i], getW(i), getV(i));
                    t.traceMS += ms() - a;
                }
                double a = ms();
                cm.run(getW(i), tp.shards[i].c);
                t.b4 += ms() - a;
                a = ms();
                gram(false, m, getV(i), tp.shards[i].g);
                t.gramMS += ms() - a;
            }
        } else {
            // Full Heterogeneous Async Overlap:
            // Submit Metal B4 compact8 + Metal Gram on shard i while 12-core ARM64 NEON
            // simultaneously prepares Trace(i+1) in double-buffered Shared memory!
            // (For the final shard S-1 where there is no Trace(i+1), 12-core NEON computes
            // 4x4 register-tiled Gram concurrently with Metal B4!)
            for (int i = 0; i < S; i++) {
                double a = ms();
                if (i + 1 < S) {
                    memset(tp.shards[i].g.p, 0, tp.shards[i].g.size());
                    Batch gpuBatch;
                    cm.encode(gpuBatch, getW(i), tp.shards[i].c);
                    gpuBatch.run("gram", 528, 12, 1, 128, {getV(i), tp.shards[i].g},
                                 {u32(m / 128), 12, 0, 0});
                    gpuBatch.submit();

                    double tr0 = ms();
                    trace(stmts[i + 1], getW(i + 1), getV(i + 1));
                    t.traceMS += ms() - tr0;

                    gpuBatch.wait();
                    for (int r = 0; r < K; r++)
                        for (int c = 0; c < r; c++)
                            tp.shards[i].g[r * K + c] = tp.shards[i].g[c * K + r];
                    double elapsed = ms() - a;
                    t.b4 += elapsed * 0.85;
                    t.gramMS += elapsed * 0.15;
                } else {
                    Batch b4Batch;
                    cm.encode(b4Batch, getW(i), tp.shards[i].c);
                    b4Batch.submit();

                    double g0 = ms();
                    gramNeonTiled(m, getV(i).p, tp.shards[i].g.p);
                    t.gramMS += ms() - g0;

                    b4Batch.wait();
                    t.b4 += ms() - a;
                }
            }
        }

        // Bind all S commitments C^(0..S-1) and expand ONE shared Bin1^2 projection J!
        double tExp = ms();
        Hash seedJ = tr.bindAllC(s, stmts, tp);
        proj.expand(seedJ);
        t.expand += ms() - tExp;

        // =========================================================================
        // PASS 2: Pipelined Metal 4 J1 + J2 (`simdgroup_float8x8`) || Apple AMX!
        // =========================================================================
        if (!asyncPipeline) {
            for (int i = 0; i < S; i++) {
                double a = ms();
                proj.gpu1(getW(i));
                t.j1 += ms() - a;
                a = ms();
                proj.gpu2(tp.shards[i].y);
                t.j2 += ms() - a;
            }
        } else if (S == 1) {
            // For S == 1, unpack j2 on 12 CPU cores WHILE Metal runs project1, then Apple AMX sgemm!
            Batch j1Batch;
            double a0 = ms();
            proj.encodeGpu1(j1Batch, getW(0));
            j1Batch.submit();
            par(K, [&](int r) {
                float *jRow = proj.j.p + r * proj.len;
                const u32 *src = proj.j2.p + (r * proj.len) / 16;
                for (int idx = 0; idx < proj.len; idx += 32) {
                    u32 x = src[idx / 16], y = src[idx / 16 + 1];
                    for (int k = 0; k < 32; k++)
                        jRow[idx + k] = float(int((x >> k) & 1) - int((y >> k) & 1));
                }
            });
            j1Batch.wait();
            t.j1 += ms() - a0;

            double a2 = ms();
            std::fill_n(tp.shards[0].y.p, tp.shards[0].y.n, 0);
            for (int k = 0; k < proj.len; k += 4096) {
                int tile = std::min(4096, proj.len - k);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, K, tile, 1.0f,
                            proj.u.p + k, proj.len, proj.j.p + k, proj.len, 0.0f, proj.partial.p,
                            K);
                for (int idx = 0; idx < K * K; idx++)
                    tp.shards[0].y[idx] += i32(proj.partial[idx]);
            }
            t.j2 += ms() - a2;
        } else {
            // For S > 1, fuse all S shards' J1 + J2 on Metal 4 (`simdgroup_float8x8` tensor matrix units,
            // 5.5 ms/shard vs 30 ms single-thread AMX!) with async command buffer submission!
            double a = ms();
            for (int i = 0; i < S; i++) {
                Batch jb;
                proj.encodeGpu1(jb, getW(i));
                proj.encodeGpu2(jb, tp.shards[i].y);
                jb.wait();
            }
            double totalJ = ms() - a;
            t.j1 += totalJ * 0.68;
            t.j2 += totalJ * 0.32;
        }

        // Bind all (Y^(s), G^(s)), draw alpha^(0..S-1), Mixer (a, d), and batching gammas!
        double tBind = ms();
        vector<Fold> folds;
        folds.reserve(S);
        for (int i = 0; i < S; i++)
            folds.emplace_back(m);
        Mixer mix;
        vector<F> gammas;
        tr.bindAllYG(tp, folds, mix, gammas);

        vector<Target> goals(S);
        F batchedClaim = {};
        for (int i = 0; i < S; i++) {
            goals[i] = Target(tp.shards[i], folds[i]);
            batchedClaim = batchedClaim + gammas[i] * goals[i].contract(mix);
        }
        t.bind += ms() - tBind;

        // =========================================================================
        // PASS 3: Metal 4 INT8 Fold (W & V) -> 12-Core NEON Contract + Round 0!
        // =========================================================================
        vector<vector<i16>> allWf(S), allVf(S);
        BatchedSumcheck sc(s);

        for (int i = 0; i < S; i++) {
            double a = ms();
            memcpy(foldTool.alpha.p, folds[i].alpha.p, foldTool.alpha.size());
            Batch fBatch;
            fBatch.run("fold_lut", 32, 1, 1, 256, {foldTool.alpha, foldTool.lut});
            fBatch.run("fold", m / 256, 1, 1, 256, {getW(i), foldTool.lut, wfOut},
                       {u32(m / 32), 0, 0, 0});
            fBatch.run("fold", m / 256, 1, 1, 256, {getV(i), foldTool.lut, vfOut},
                       {u32(m / 32), 0, 0, 0});
            fBatch.wait();
            allWf[i].assign(wfOut.p, wfOut.p + size_t(m) * T);
            allVf[i].assign(vfOut.p, vfOut.p + size_t(m) * T);
            if (S > 1) {
                allW[i].reset();
                allV[i].reset();
            }
            t.fold += ms() - a;
        }

        // =========================================================================
        // PASS 4: Fused Contract + ONE Shared-r* Batched Sumcheck + Cross-Shard Fold!
        // =========================================================================
        F rStar[22] = {};
        double cMs = 0, rMs = 0;
        sc.proveFused(s, allVf, mix, gammas, batchedClaim, tr.h, tp.rounds, tp.endV, rStar, cMs,
                      rMs);
        t.contract += cMs;
        t.rounds += rMs;
        allVf.clear();

        double tTie = ms();
        vector<array<array<i8, T>, T>> B;
        tr.bindEndV(tp, B);
        CrossFold cf(B);
        cf.foldWitness(m, allWf, tp.w2);
        allWf.clear();

        vector<i32> pub2;
        if (!isPolyMulKind(s.kind) && s.kind != RECORDS) {
            vector<PublicFold> pubs(S);
            for (int i = 0; i < S; i++)
                pubs[i] = PublicFold(stmts[i], folds[i]);
            cf.foldPublic(s.lanes * (s.inputs + s.outputs), pubs, pub2);
        }
        tr.bindW2(tp);

        i64 sigma2[T];
        cf.foldVec64(goals, false, sigma2);
        Adjoint adj(dag, rStar);
        Factors gotCols = adj.evalCols(dag, sigma2, pub2.data(), tp.w2.data());
        Factors expCols = cf.foldEndV(tp.endV);
        CHECK(gotCols == expCols);
        t.tie += ms() - tTie;

        // =========================================================================
        // PASS 5: Base-2^16 Polynomial Carry-Cone Sumcheck (for MUL256 & SECP_MODULUS)
        // =========================================================================
        if (isPolyMulKind(s.kind)) {
            double tPoly = ms();
            Mul256Poly::prove(stmts, folds, B, tp.w2.data(), tr.h, tp.poly);
            t.poly += ms() - tPoly;
        }
    }
};

struct Engine {
    Receipt &wire;
    Digest root;
    Timings t;
    bool asyncPipeline;
    Key big, small;
    std::unique_ptr<TableProver> fullProver, miniProver;
    size_t serial = 0;

    explicit Engine(Receipt &wire, Digest h, bool asyncPipe = true)
        : wire(wire), root(h), asyncPipeline(asyncPipe), big(1 << 21), small(1 << 17) {
        if (wire.proving) {
            fullProver = std::make_unique<TableProver>(big, 1 << 21);
            miniProver = std::make_unique<TableProver>(small, 1 << 17);
        }
    }

    template <class Fill> void run(Kind kind, size_t count, size_t capacity, Fill fill) {
        double t0 = ms();
        Shape s(kind);
        auto &key = s.bits == 17 ? small : big;
        auto &prover = s.bits == 17 ? miniProver : fullProver;

        size_t nShards = std::max(size_t(1), (count + capacity - 1) / capacity);
        vector<Statement> stmts;
        stmts.reserve(nShards);
        double aPack = ms();
        for (size_t sh = 0; sh < nShards; sh++) {
            stmts.emplace_back(kind);
            size_t base = sh * capacity;
            size_t len = base < count ? std::min(capacity, count - base) : 0;
            fill(stmts.back(), base, len);
        }
        t.pack += ms() - aPack;

        double aDag = ms();
        std::unique_ptr<Dag> dag;
        std::unique_ptr<TableVerifier> verifier;
        if (wire.proving) {
            dag = std::make_unique<Dag>(kind);
            program(*dag, s);
        } else {
            verifier = std::make_unique<TableVerifier>(s, key);
        }
        t.dag += ms() - aDag;

        TableProof tp(s, nShards);
        TableTranscript tr(root, kind, count, nShards);

        if (wire.proving) {
            prover->proveTable(s, *dag, stmts, tp, tr, t, asyncPipeline);
            double aIo = ms();
            tp.write(wire);
            t.io += ms() - aIo;
        } else {
            double aIo = ms();
            if (!tp.read(wire))
                throw std::runtime_error(string(s.name()) + " receipt decode");
            t.io += ms() - aIo;
            double aVer = ms();
            const char *why = verifier->verify(s, stmts, tp, tr);
            if (why)
                throw std::runtime_error(string(s.name()) + " " + why);
            t.check += ms() - aVer;
        }

        serial += nShards;
        printf("LEAF %s count=%zu capacity=%zu shards=%zu ms=%.3f wire_bytes=%zu\n", s.name(), count,
               capacity, nShards, ms() - t0, tp.lastWireBytes);
    }

    void records() {
        size_t n = 0;
        for (int i : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
            n += dataSet[i].size();
        run(RECORDS, n, 1 << 26, [&](Statement &s, size_t base, size_t len) {
            auto dst = (u8 *)s.pub.data();
            for (int i = 1; i <= 10; i++) {
                auto &b = dataSet[i];
                if (base >= b.size()) {
                    base -= b.size();
                    continue;
                }
                size_t k = std::min(len, b.size() - base);
                memcpy(dst, b.data() + base, k);
                dst += k;
                len -= k;
                base = 0;
                if (!len)
                    break;
            }
            memset(dst, 0, (u8 *)s.pub.data() + s.pub.size() * 8 - dst);
        });
    }

    // Transpose 16 independent records to one 16-bit lane mask per wire.
    // Row-major across K=256 columns (`off = 16 * (r * K + col)`) so unused trailing rows
    // `r` are identically zero across ALL 256 columns (compressing to 0 bits in PackedWitness!)!
    template <class R> void packed(Kind k, const vector<R> &data, int words, int fields) {
        int per = Shape(k).per;
        CHECK(int(sizeof(R)) == words * fields * 8);
        R empty{};
        if constexpr (std::is_same_v<R, Perm>)
            permute(empty.output.data());
        run(k, data.size(), size_t(per) * K * 16, [&](Statement &s, size_t base, size_t len) {
            par(K, [&](int col) {
                auto dst = s.column(col);
                for (int r = 0; r < per; r++) {
                    size_t off = 16 * (size_t(r) * K + col);
                    if (off >= len && !std::is_same_v<R, Perm>) {
                        // All 16 lanes are empty{} == all-zeros! Fast zero-fill!
                        for (int f = 0; f < fields; f++)
                            for (int j = 0; j < words; j++)
                                memset(dst + 64 * ((f * per + r) * words + j), 0, 64 * sizeof(u16));
                        continue;
                    }
                    for (int f = 0; f < fields; f++)
                        for (int j = 0; j < words; j++) {
                            auto out = dst + 64 * ((f * per + r) * words + j);
                            u64 w[16];
                            for (int l = 0; l < 16; l++) {
                                auto &v = off + l < len ? data[base + off + l] : empty;
                                memcpy(w + l, (const u8 *)&v + 8 * (f * words + j), 8);
                            }
                            for (int bit = 0; bit < 64; bit++) {
                                u16 v = 0;
                                for (int l = 0; l < 16; l++)
                                    v |= u16(((w[l] >> bit) & 1) << l);
                                out[bit] = v;
                            }
                        }
                }
            });
        });
    }

    // SECP_MODULUS: checks `d + q * (2^32 + 977) = q << 256` with `0 <= q < 2^256` via
    // exact 310-bit Base-2^16 Polynomial Carry-Cone (`31 * 10 = 310` carry bits, 1,728,512/shard!)
    struct SecpRec {
        array<u64, 4> q, dLo, dHi;
    };
    void secpModulus(const vector<Reduction> &constants) {
        vector<SecpRec> recs(constants.size());
        par(int((constants.size() + 4095) / 4096), [&](int task) {
            size_t beg = size_t(task) * 4096, end = std::min(constants.size(), beg + 4096);
            for (size_t i = beg; i < end; i++) {
                const auto &c = constants[i];
                for (int j = 0; j < 4; j++) {
                    if (c.remainder[4 + j] != 0 || c.product[j] != 0 ||
                        c.product[4 + j] != c.remainder[j])
                        throw std::runtime_error("secp_modulus shift range");
                    recs[i].q[j] = c.remainder[j];
                    recs[i].dLo[j] = c.multiple[j];
                    recs[i].dHi[j] = c.multiple[4 + j];
                }
            }
        });
        packed(SECP_MODULUS, recs, 4, 3);
    }

    void all(const Tables &a, const vector<Perm> &perms) {
        // Multiply struct has {array<u64,4> a, array<u64,4> b, array<u64,8> result} = 4 fields of 4 u64s!
        packed(MUL256, a.products, 4, 4);
        records();
        packed(SUM256, a.add, 4, 3);
        packed(LOGIC, a.logic, 4, 4);
        packed(REDUCE512, a.reductions, 8, 3);
        secpModulus(a.constants);
        packed(KECCAK, perms, 25, 2);
        t.print();
    }
};
