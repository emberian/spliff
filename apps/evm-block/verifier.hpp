#pragma once
#include "ntt.hpp"
#include "leaf.hpp"

static bool validateShardRanges(const Shape &s, const ShardCommit &p) {
    for (int col = 0; col < K; col++) {
        i128 sq = 0;
        for (int i = 0; i < K; i++) {
            auto a = p.g[col * K + i];
            if (a > u32(s.m) || a != p.g[i * K + col])
                return false;
            i128 y = p.y[col * K + i];
            sq += y * y;
        }
        if (sq > 220ll * 220 * s.m)
            return false;
        for (int i = 0; i < 2048; i++)
            if (p.c[col * 2048 + i] >= P[i / 1024])
                return false;
    }
    return true;
}

static i64 maxCrossBound(int S) {
    return S == 1 ? 32512ll : i64(S) * T * 7ll * 32512ll;
}

static bool validateFoldedRanges(const TableProof &tp) {
    int S = int(tp.shards.size());
    i64 limit = maxCrossBound(S);
    if (limit >= i64(P[1] / 2))
        return false; // Guarantees zero mod-P wraparound in B4!
    i64 peak = 0;
    for (i32 val : tp.w2)
        peak = std::max(peak, std::abs(i64(val)));
    return peak <= limit;
}

struct CrossFold {
    int S;
    vector<array<array<i8, T>, T>> B;
    explicit CrossFold(const vector<array<array<i8, T>, T>> &b) : S(int(b.size())), B(b) {}

    void foldWitness(int m, const vector<vector<i16>> &shardsW, vector<i32> &outW2) const {
        outW2.resize(size_t(m) * T);
        if (S == 1) {
            const i16 *src = shardsW[0].data();
            i32 *dst = outW2.data();
            constexpr int STEP = 16384;
            par((m * T + STEP - 1) / STEP, [&](int task) {
                size_t beg = size_t(task) * STEP, end = std::min(size_t(m) * T, beg + STEP);
                for (size_t i = beg; i < end; i++)
                    dst[i] = src[i];
            });
            return;
        }
        constexpr int ROW_STEP = 2048;
        par((m + ROW_STEP - 1) / ROW_STEP, [&](int task) {
            int beg = task * ROW_STEP, end = std::min(m, beg + ROW_STEP);
            for (int r = beg; r < end; r++) {
                i32 acc[T] = {};
                size_t off = size_t(r) * T;
                for (int s = 0; s < S; s++) {
                    const i16 *w = shardsW[s].data() + off;
                    const auto &Bs = B[s];
                    for (int t = 0; t < T; t++) {
                        i32 wt = w[t];
                        if (!wt)
                            continue;
                        for (int u = 0; u < T; u++)
                            acc[u] += wt * Bs[t][u];
                    }
                }
                i32 *dst = outW2.data() + off;
                for (int u = 0; u < T; u++)
                    dst[u] = acc[u];
            }
        });
    }

    void foldPublic(int rows, const vector<PublicFold> &pubs, vector<i32> &outPub2) const {
        outPub2.assign(size_t(rows) * T, 0);
        if (rows == 0)
            return;
        if (S == 1) {
            const i16 *src = pubs[0].v.data();
            for (size_t i = 0; i < size_t(rows) * T; i++)
                outPub2[i] = src[i];
            return;
        }
        constexpr int ROW_STEP = 2048;
        par((rows + ROW_STEP - 1) / ROW_STEP, [&](int task) {
            int beg = task * ROW_STEP, end = std::min(rows, beg + ROW_STEP);
            for (int r = beg; r < end; r++) {
                i32 acc[T] = {};
                size_t off = size_t(r) * T;
                for (int s = 0; s < S; s++) {
                    const i16 *p = pubs[s].v.data() + off;
                    const auto &Bs = B[s];
                    for (int t = 0; t < T; t++) {
                        i32 pt = p[t];
                        if (!pt)
                            continue;
                        for (int u = 0; u < T; u++)
                            acc[u] += pt * Bs[t][u];
                    }
                }
                for (int u = 0; u < T; u++)
                    outPub2[off + u] = acc[u];
            }
        });
    }

    void foldVec64(const vector<Target> &goals, bool useLinear, i64 out[T]) const {
        std::fill_n(out, T, 0);
        for (int s = 0; s < S; s++) {
            const i64 *src = useLinear ? goals[s].linear : goals[s].sigma;
            for (int t = 0; t < T; t++)
                for (int u = 0; u < T; u++)
                    out[u] += src[t] * B[s][t][u];
        }
    }

    Factors foldEndV(const vector<Factors> &endV) const {
        Factors out{};
        for (int u = 0; u < T; u++) {
            Dot d;
            for (int s = 0; s < S; s++)
                for (int t = 0; t < T; t++)
                    d.add(endV[s][t], B[s][t][u]);
            out[u] = d.sum();
        }
        return out;
    }
};

// Verify A W'' == sum_{s=0}^{S-1} C^(s) alpha^(s) B^(s) (mod P[0], P[1]) ONCE per table kind!
static bool checkBatchedCommit(const Key &key, const TableProof &tp, const vector<Fold> &folds,
                               const CrossFold &cf) {
    int S = cf.S;
    // Precompute effective weight effAlpha[s][c][u] = sum_t alpha^(s)[c * T + t] * B[s][t][u]
    vector<array<array<i32, T>, K>> eff(S);
    for (int s = 0; s < S; s++)
        for (int c = 0; c < K; c++)
            for (int u = 0; u < T; u++) {
                i32 sum = 0;
                for (int t = 0; t < T; t++)
                    sum += i32(folds[s].alpha[c * T + t]) * cf.B[s][t][u];
                eff[s][c][u] = sum;
            }

    array<bool, T * 2> ok = {};
    par(T * 2, [&](int h) {
        int u = h / 2, i = h % 2;
        u32 mod = P[i];
        u64 acc[1024] = {};
        for (u32 b = 0; b < key.rings; b++) {
            u32 w[256];
            for (int j = 0; j < 256; j++) {
                i64 x = tp.w2[size_t(b * 256 + j) * T + u];
                i64 rem = x % i64(mod);
                w[j] = u32(rem < 0 ? rem + mod : rem);
            }
            key.n[i].ntt(w);
            auto a = key.freq.data() + (i * key.rings + b) * 1024;
            for (int j = 0; j < 1024; j++)
                acc[j] += u64(a[j]) * w[j % 256];
            if (b % 4 == 3)
                for (auto &x : acc)
                    x %= mod;
        }
        for (auto &x : acc)
            x %= mod;
        for (int j = 0; j < 1024; j++) {
            i128 rhs = 0;
            for (int s = 0; s < S; s++) {
                const auto &sc = tp.shards[s];
                for (int c = 0; c < K; c++)
                    rhs += i128(sc.c[c * 2048 + i * 1024 + j]) * eff[s][c][u];
            }
            i64 rem = i64(rhs % i128(mod));
            if (rem < 0)
                rem += mod;
            if (i64(acc[j]) != rem)
                return;
        }
        ok[h] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool x) { return x; });
}

// Verify J W'' == sum_{s=0}^{S-1} Y^(s)^T alpha^(s) B^(s) ONCE per table kind in exact i64!
static bool checkBatchedProjection(const Projection &j, const TableProof &tp,
                                   const vector<Fold> &folds, const CrossFold &cf) {
    int S = cf.S;
    vector<array<array<i32, T>, K>> eff(S);
    for (int s = 0; s < S; s++)
        for (int c = 0; c < K; c++)
            for (int u = 0; u < T; u++) {
                i32 sum = 0;
                for (int t = 0; t < T; t++)
                    sum += i32(folds[s].alpha[c * T + t]) * cf.B[s][t][u];
                eff[s][c][u] = sum;
            }

    vector<i16> mask(4096 * K);
    for (int k = 0; k < K * 4096; k++) {
        u32 x = j.raw[(k / 32) * 2], y = j.raw[(k / 32) * 2 + 1];
        mask[k] = int((x >> (k % 32)) & 1) - int((y >> (k % 32)) & 1);
    }
    // u[uCol * j.len + block * K + row]: exact i64 through all 4096 terms (since W'' fits in i32!)
    vector<i64> u(size_t(T) * j.len);
    par(j.blocks, [&](int block) {
        alignas(64) i32 z[T][4096];
        for (int k = 0; k < 4096; k++)
            for (int h = 0; h < T; h++)
                z[h][k] = tp.w2[size_t(block * 4096 + k) * T + h];
        for (int row = 0; row < K; row++) {
            auto a = mask.data() + row * 4096;
            for (int uCol = 0; uCol < T; uCol++) {
                int64x2_t s0 = {}, s1 = {};
                for (int k = 0; k < 4096; k += 4) {
                    int32x4_t x = vld1q_s32(z[uCol] + k);
                    int32x4_t y = vmovl_s16(vld1_s16(a + k));
                    s0 = vmlal_s32(s0, vget_low_s32(x), vget_low_s32(y));
                    s1 = vmlal_high_s32(s1, x, y);
                }
                u[size_t(uCol) * j.len + block * K + row] = vaddvq_s64(s0 + s1);
            }
        }
    });
    array<bool, K> ok = {};
    par(K, [&](int row) {
        vector<i32> b(j.len);
        for (int k = 0; k < j.len; k += 32) {
            auto r = (row * j.len + k) / 16;
            u32 x = j.j2[r], y = j.j2[r + 1];
            for (int l = 0; l < 32; l++)
                b[k + l] = int((x >> l) & 1) - int((y >> l) & 1);
        }
        for (int uCol = 0; uCol < T; uCol++) {
            i128 lhs = 0, rhs = 0;
            const i64 *uPtr = u.data() + size_t(uCol) * j.len;
            for (int k = 0; k < j.len; k++)
                lhs += i128(b[k]) * uPtr[k];
            for (int s = 0; s < S; s++) {
                const auto &sc = tp.shards[s];
                for (int c = 0; c < K; c++)
                    rhs += i128(eff[s][c][uCol]) * sc.y[c * K + row];
            }
            if (lhs != rhs)
                return;
        }
        ok[row] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool x) { return x; });
}

// Evaluate L W'' + L_pub Pub'' + c sigma'' independently in Z (i64), checking exact wire bounds,
// public output ties, linear sums 1^T V'' == linear'', AND (for S == 1) exact 171-entry integer Gram!
static bool checkBatchedInteger(const Dag &dag, const TableProof &tp, const vector<i32> &pub2,
                                const i64 sigma2[T], const i64 linear2[T], const Target &goal0) {
    int S = int(tp.shards.size());
    i64 limit = maxCrossBound(S);
    vector<i32> v(size_t(T) * dag.m);
    const int chunk = 16, groups = dag.lanes / chunk;
    vector<u8> ok(T * groups, 0);
    par(T * groups, [&](int task) {
        int u = task / groups, lane = (task % groups) * chunk;
        using Line = array<i64, chunk>;
        vector<Line> mem(dag.size());
        mem[1].fill(sigma2[u]);
        if (!pub2.empty()) {
            for (int j = 0; j < dag.inputs; j++)
                for (int k = 0; k < chunk; k++)
                    mem[2 + j][k] = pub2[size_t(j * dag.lanes + lane + k) * T + u];
        }
        for (int j = 0; j < dag.n; j++)
            for (int k = 0; k < chunk; k++) {
                i64 x = tp.w2[size_t(j * dag.lanes + lane + k) * T + u];
                if (!dag.sim && j < dag.inputs && x != mem[2 + j][k])
                    return;
                mem[dag.wbase + j][k] = x;
            }
        for (int i = 0; i < int(dag.ops.size()); i++) {
            auto &o = dag.ops[i];
            auto &line = mem[dag.base + i];
            for (int j = 0; j < o.count; j++) {
                auto &src = mem[o.src[j]];
                for (int k = 0; k < chunk; k++)
                    line[k] += i64(o.scale[j]) * src[k];
            }
            i64 biggest = 0;
            for (auto x : line)
                biggest = std::max(biggest, std::abs(x));
            if (biggest > limit)
                return;
        }
        for (int j = 0; j < dag.outputs; j++)
            for (int k = 0; k < chunk; k++)
                if (mem[dag.out[j]][k] !=
                    i64(pub2[size_t((dag.inputs + j) * dag.lanes + lane + k) * T + u]))
                    return;
        for (int j = 0; j < dag.n; j++)
            for (int k = 0; k < chunk; k++)
                v[size_t(u) * dag.m + j * dag.lanes + lane + k] = i32(mem[dag.v[j]][k]);
        ok[task] = 1;
    });
    if (std::find(ok.begin(), ok.end(), 0) != ok.end())
        return false;

    array<bool, T> valid = {};
    par(T, [&](int a) {
        const i32 *x = v.data() + size_t(a) * dag.m;
        i64 sum = 0;
        for (int i = 0; i < dag.m; i++)
            sum += x[i];
        if (sum != linear2[a])
            return;
        // For S == 1, also check all 171 entries of the exact integer Gram directly!
        // (For S > 1, per-shard quadratic Gram is verified over Z via the 21-round F_{q^3} sumcheck!)
        if (S == 1) {
            for (int b = a; b < T; b++) {
                const i32 *y = v.data() + size_t(b) * dag.m;
                int64x2_t s0 = {}, s1 = {};
                for (int i = 0; i < dag.m; i += 4) {
                    int32x4_t l = vld1q_s32(x + i), r = vld1q_s32(y + i);
                    s0 = vmlal_s32(s0, vget_low_s32(l), vget_low_s32(r));
                    s1 = vmlal_high_s32(s1, l, r);
                }
                if (vaddvq_s64(s0 + s1) != goal0.gram[a][b])
                    return;
            }
        }
        valid[a] = true;
    });
    return std::all_of(valid.begin(), valid.end(), [](bool x) { return x; });
}

struct TableVerifier {
    Dag dag;
    const Key &key;
    Projection j;
    TableVerifier(const Shape &s, const Key &key) : dag(s.kind), key(key), j(s.m) {
        program(dag, s);
    }
    const char *verify(const Shape &s, const vector<Statement> &stmts, TableProof &tp,
                       TableTranscript &tr) {
        int S = int(stmts.size());
        if (int(tp.shards.size()) != S || int(tp.endV.size()) != S)
            return "shard count";
        for (int i = 0; i < S; i++)
            if (!validateShardRanges(s, tp.shards[i]))
                return "range";

        Hash seedJ = tr.bindAllC(s, stmts, tp);
        vector<Fold> folds;
        folds.reserve(S);
        for (int i = 0; i < S; i++)
            folds.emplace_back(s.m);
        Mixer mix;
        vector<F> gammas;
        tr.bindAllYG(tp, folds, mix, gammas);

        vector<Target> goals(S);
        F claim = {};
        for (int i = 0; i < S; i++) {
            goals[i] = Target(tp.shards[i], folds[i]);
            claim = claim + gammas[i] * goals[i].contract(mix);
        }

        F rStar[22] = {};
        if (!verifyBatchedRounds(tp, mix, gammas, claim, tr.h, rStar))
            return "sumcheck";

        vector<array<array<i8, T>, T>> B;
        tr.bindEndV(tp, B);
        CrossFold cf(B);

        // Compute Pub'' only when needed (skip for MUL256 & SECP_MODULUS where Dag has 0 pub wires!)
        vector<i32> pub2;
        if (!isPolyMulKind(s.kind)) {
            vector<PublicFold> pubs(S);
            for (int i = 0; i < S; i++)
                pubs[i] = PublicFold(stmts[i], folds[i]);
            cf.foldPublic(s.lanes * (s.inputs + s.outputs), pubs, pub2);
            if (s.kind == RECORDS)
                tp.w2 = pub2; // Reconstruct RECORDS W'' === Pub'' identically!
        }

        if (!validateFoldedRanges(tp))
            return "folded range";
        tr.bindW2(tp);

        i64 sigma2[T], linear2[T];
        cf.foldVec64(goals, false, sigma2);
        cf.foldVec64(goals, true, linear2);

        // 1. Check reverse-DAG Tensor Adjoint ONCE per table kind across all 18 columns!
        Adjoint adj(dag, rStar);
        Factors gotCols = adj.evalCols(dag, sigma2, pub2.data(), tp.w2.data());
        Factors expCols = cf.foldEndV(tp.endV);
        if (!(gotCols == expCols))
            return "transpose";

        // 2. Check Base-2^16 Polynomial Carry-Cone Sumcheck & Witness-Tie (for MUL256 & SECP_MODULUS)!
        if (isPolyMulKind(s.kind)) {
            if (!Mul256Poly::verify(stmts, folds, B, tp.w2.data(), tr.h, tp.poly))
                return "polynomial carry";
        }

        // 3. Check B4 Ajtai Commitment ONCE per table kind!
        if (!checkBatchedCommit(key, tp, folds, cf))
            return "commitment";

        // 4. Check Bin1^2 Projections ONCE per table kind!
        j.expand(seedJ);
        if (!checkBatchedProjection(j, tp, folds, cf))
            return "projection";

        // 5. Check Exact Integer DAG & Wire Bounds ONCE per table kind!
        if (!checkBatchedInteger(dag, tp, pub2, sigma2, linear2, goals[0]))
            return "integer";

        return nullptr;
    }
};
