#pragma once
#include "ntt.hpp"
#include "leaf.hpp"
#include "cpu_ntt.hpp"
// All verifier operations consume only the fixed B4 key, the statement,
// and the proof. W,V, the prover's expanded J and alpha are unavailable.
static bool validateRanges(const Shape &s, const Proof &p) {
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
        if (p.plain) {
            for (int i = 0; i < AROWS; i++) {
                i64 x = i32(p.c[col * AROWS + i]);
                if (x < -128ll * s.m || x > 127ll * s.m)
                    return false;
            }
        } else
            for (int i = 0; i < CommitWidth; i++)
                if (p.c[col * CommitWidth + i] >= P[i / PrimeWidth])
                    return false;
    }
    // Component bound implies the specified squared column bound.
    int peak = 0;
    for (size_t i = 0; i < p.z.n; i++)
        peak = std::max(peak, std::abs(int(p.z[i])));
    if (peak > 32512)
        return false;
    return true;
}
static bool checkCommit(const Key &key, const Proof &p, const Fold &fold) {
    array<bool, T * 2> ok = {};
    par(T * 2, [&](int h) {
        int t = h % T, i = h / T;
#ifdef __AVX512BW__
        if (t < 16) {
            ok[h] = t != 0 || check16(key, p, fold, i);
            return;
        }
#endif
        u32 mod = P[i];
        u64 acc[PrimeWidth] = {};
        for (u32 b = 0; b < key.rings; b++) {
            u32 w[256];
            for (int j = 0; j < 256; j++) {
                int x = p.z[(b * 256 + j) * T + t];
                w[j] = x < 0 ? mod + x : u32(x);
            }
            key.n[i].ntt(w);
            auto a = key.freq.data() + (i * key.rings + b) * PrimeWidth;
            for (int j = 0; j < PrimeWidth; j++)
                acc[j] += u64(a[j]) * w[j % 256];
            // Four products plus the previous reduced residue fit in u64.
            if (b % 4 == 3)
                for (auto &x : acc)
                    x %= mod;
        }
        for (int j = 0; j < PrimeWidth; j++) {
            acc[j] %= mod;
            i64 rhs = 0;
            for (int c = 0; c < K; c++)
                rhs += i64(p.c[c * CommitWidth + i * PrimeWidth + j]) * fold.alpha[c * T + t];
            if (i64(acc[j]) != (rhs % mod + mod) % mod)
                return;
        }
        ok[h] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool x) { return x; });
}
// The fixed s8 key is indexed by tile; regenerate it independently here so
// the largest shape works even with less than 11 GB of available host RAM.
static bool checkPlain(const Proof &p, const Fold &f) {
    int blocks = p.z.n / (T * L);
    vector<i64> acc(AROWS * T);
    Hash h = plainKey();
    par(omp_get_max_threads(), [&](int thread) {
        int threads = omp_get_max_threads();
        int lo = AROWS * thread / threads, hi = AROWS * (thread + 1) / threads;
        vector<i16> z(T * L);
        vector<i8> a(16 * L);
        for (int b = 0; b < blocks; b++) {
            transposeZ(p.z.p + size_t(b) * L * T, z.data());
            for (int i = lo; i < hi; i += 16) {
                int n = std::min(16, hi - i);
                h.get(a.data(), n * L, (size_t(b) * AROWS + i) * L);
                for (int j = 0; j < n; j++)
                    cpuDot18(a.data() + j * L, z.data(), acc.data() + (i + j) * T);
            }
        }
    });
    for (int i = 0; i < AROWS; i++)
        for (int t = 0; t < T; t++) {
            i64 rhs = 0;
            for (int col = 0; col < K; col++)
                rhs += i64(i32(p.c[col * AROWS + i])) * f.alpha[col * T + t];
            if (rhs != acc[i * T + t])
                return false;
        }
    return true;
}
static bool checkProjection(const Projection &j, const Proof &p, const Fold &fold) {
    vector<i8> mask(L * K);
    expandSigns(j.raw, mask.data());
    vector<i32> u(T * j.len);
    par(j.blocks, [&](int block) {
        vector<i16> z(T * L);
        transposeZ(p.z.p + block * T * L, z.data());
        for (int row = 0; row < K; row++) {
            i64 a[T] = {};
            cpuDot18(mask.data() + row * L, z.data(), a);
            for (int t = 0; t < T; t++)
                u[t * j.len + block * K + row] = a[t];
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
        for (int t = 0; t < T; t++) {
            i64 lhs = 0, rhs = 0;
            for (int k = 0; k < j.len; k++)
                lhs += i64(b[k]) * u[t * j.len + k];
            for (int c = 0; c < K; c++)
                rhs += i64(fold.alpha[c * T + t]) * p.y[c * K + row];
            if (lhs != rhs)
                return;
        }
        ok[row] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool x) { return x; });
}
// Evaluate L W' + c sigma independently in Z. Reject out-of-range wires
// before reuse. All op sums are consequently safe even on malformed data.
enum class Relation { Good, Range, Sum, Gram, Public };
static Relation integerRelation(const Dag &dag, const Proof &p, const PublicFold &io,
                                const Target &goal) {
    vector<i16> v(T * dag.m);
    const int chunk = 32, groups = dag.lanes / chunk;
    vector<u8> ok(T * groups), badIO(T * groups);
    par(T * groups, [&](int task) {
        int t = task / groups, lane = (task % groups) * chunk;
        using Line = array<i32, chunk>;
        vector<Line> mem(dag.size());
        mem[1].fill(goal.sigma[t]);
        for (int j = 0; j < dag.inputs; j++)
            for (int k = 0; k < chunk; k++)
                mem[2 + j][k] = io.v[(j * dag.lanes + lane + k) * T + t];
        for (int j = 0; j < dag.n; j++)
            for (int k = 0; k < chunk; k++) {
                auto x = p.z[(j * dag.lanes + lane + k) * T + t];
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
                    line[k] += o.scale[j] * src[k];
            }
            int biggest = 0;
            for (auto x : line)
                biggest = std::max(biggest, std::abs(x));
            if (biggest > 32512)
                return;
        }
        for (int j = 0; j < dag.outputs; j++)
            for (int k = 0; k < chunk; k++)
                if (mem[dag.out[j]][k] != io.v[((dag.inputs + j) * dag.lanes + lane + k) * T + t])
                    badIO[task] = 1;
        for (int j = 0; j < dag.n; j++)
            for (int k = 0; k < chunk; k++)
                v[t * dag.m + j * dag.lanes + lane + k] = mem[dag.v[j]][k];
        ok[task] = 1;
    });
    if (std::find(ok.begin(), ok.end(), 0) != ok.end())
        return Relation::Range;
    array<Relation, T> valid = {};
    par(T, [&](int a) {
        auto x = v.data() + a * dag.m;
        i64 sum = 0;
        for (int i = 0; i < dag.m; i++)
            sum += x[i];
        if (sum != goal.linear[a]) {
            valid[a] = Relation::Sum;
            return;
        }
        for (int b = a; b < T; b++) {
            auto y = v.data() + b * dag.m;
            i64 dot = 0;
            for (int i = 0; i < dag.m; i++)
                dot += i64(x[i]) * y[i];
            if (dot != goal.gram[a][b]) {
                valid[a] = Relation::Gram;
                return;
            }
        }
    });
    for (auto r : valid)
        if (r != Relation::Good)
            return r;
    return std::find(badIO.begin(), badIO.end(), 1) != badIO.end() ? Relation::Public : Relation::Good;
}
static bool checkInteger(const Dag &dag, const Proof &p, const PublicFold &io, const Target &goal) {
    return integerRelation(dag, p, io, goal) == Relation::Good;
}
struct Verifier {
    Dag dag;
    const Key *key;
    Projection j;
    Fold f;
    explicit Verifier(const Shape &s, const Key *key) : dag(s.kind), key(key), j(s.m), f(s.m) {
        circuit(dag, s.kind);
    }
    double times[5] = {};
    const char *verify(const Statement &s, Proof &p, bool verbose = false) {
        double t = ms();
        if (!validateRanges(s, p))
            return "range";
        Transcript tr;
        Hash seed = tr.bindC(s, p);
        tr.bindYG(p, f);
        Mixer mix = tr.bindZ(p);
        Target goal(p, f);
        std::vector<F> r(s.bits);
        if (!verifyRounds(p, tr, mix, goal, r.data()))
            return "sumcheck";
        double a = ms();
        PublicFold io(s, f);
        if (!(transposeTie(dag, mix, r.data(), goal, io, p.z.p) == p.end))
            return "transpose";
        double b = ms();
        if (!(p.plain ? checkPlain(p, f) : checkCommit(*key, p, f)))
            return "commitment";
        double c = ms();
        j.expand(seed);
        if (!checkProjection(j, p, f))
            return "projection";
        double d = ms();
        if (!checkInteger(dag, p, io, goal))
            return "integer";
        times[0] = a - t;
        times[1] = b - a;
        times[2] = c - b;
        times[3] = d - c;
        times[4] = ms() - d;
        if (verbose)
            printf("verify %s replay=%.3f tie=%.3f AW=%.3f JW=%.3f exact=%.3f\n", s.name(), a - t, b - a,
                   c - b, d - c, ms() - d);
        return nullptr;
    }
};
