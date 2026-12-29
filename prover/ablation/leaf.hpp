#pragma once
#include "field.hpp"
#include "passes.hpp"
struct Round {
    F at0, at1, leading;
    F eval(F r) const { return at0 + r * (at1 - at0 + (r - ONE) * leading); }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};
static_assert(sizeof(Round) == 72);
enum class Arm { Direct, Fast, Gram, Packed };
struct Proof {
    Arm arm;
    Shared<u32> c{2048 * K}, g{K * K};
    Shared<i32> y{K * K};
    Shared<i16> z;
    vector<Round> rounds;
    Pair end{};
    array<F, K> columns{};
    Proof(const Shape &s, Arm a) : arm(a), z(T * s.m), rounds(s.bits + (a == Arm::Gram ? 0 : 8)) {}
    bool gram() const { return arm == Arm::Gram; }
    bool weighted() const { return arm == Arm::Direct || arm == Arm::Packed; }
    size_t size() const {
        return c.size() + y.size() + z.size() + rounds.size() * sizeof(Round) +
               (gram() ? g.size() + sizeof(end) : sizeof(columns));
    }
    template <class Func> void fields(Func f) {
        f(c.p, c.size());
        f(y.p, y.size());
        if (gram()) {
            f(g.p, g.size());
            f(z.p, z.size());
            f(rounds.data(), rounds.size() * sizeof(Round));
            f(&end, sizeof(end));
        } else {
            f(rounds.data(), rounds.size() * sizeof(Round));
            f(columns.data(), sizeof(columns));
            f(z.p, z.size());
        }
    }
};
// Chunked hashing with explicit framing. All fields little-endian on this platform.
static void bindBlob(Hash &h, const void *ptr, size_t n) {
    constexpr int chunk = 65536;
    vector<array<u8, 32>> parts((n + chunk - 1) / chunk);
    par(parts.size(), [&](int i) {
        Hash b(PC_WIRE_PREFIX "/blob/v1");
        b.put(i);
        size_t off = i * chunk;
        b.bytes((const u8 *)ptr + off, std::min(n - off, size_t(chunk)));
        parts[i] = b.digest();
    });
    h.put(u64(n));
    h.bytes(parts.data(), parts.size() * 32);
}
struct Transcript {
    Hash h{PC_WIRE_PREFIX "/B4/coeff/v1/positive-cone/v1"};
    Hash bindC(const Statement &s, Proof &p) {
        h.put(s.n);
        h.put(s.lanes);
        h.put(s.bits);
        h.put(P);
        h.put(K);
        h.put(T);
        bindBlob(h, s.pub.data(), s.pub.size() * 8);
        bindBlob(h, p.c.p, p.c.size());
        h.put(1u);
        Hash j(PC_WIRE_PREFIX "/Bin1sq/v1");
        j.put(h.digest());
        return j;
    }
    // Identical first challenge for all arms. The two weighted engines
    // implement the same protocol and must produce identical bytes.
    void beginGate(Proof &p, F *tau) {
        bindBlob(h, p.y.p, p.y.size());
        h.put(p.weighted() ? 0x57475431u : 0x48414d31u);
        if (p.weighted()) {
            Sample s(h);
            for (size_t i = 0; i < p.rounds.size(); ++i)
                tau[i] = s.field();
        }
    }
    void bindColumns(Proof &p, Fold &f) {
        bindBlob(h, p.columns.data(), sizeof(p.columns));
        h.put(0x414c5031u);
        f.sample(h);
    }
    void bindYG(Proof &p, Fold &f) {
        bindBlob(h, p.y.p, p.y.size());
        bindBlob(h, p.g.p, p.g.size());
        h.put(2u);
        f.sample(h);
    }
    Mixer bindZ(Proof &p) {
        bindBlob(h, p.z.p, p.z.size());
        h.put(3u);
        return Sample(h).mixer();
    }
    F challenge(int i, const Round &r) {
        h.put(i);
        h.put(r);
        return Sample(h).field();
    }
};
struct Target {
    i64 gram[T][T] = {}, linear[T] = {}, sigma[T] = {};
    Target(const Proof &p, const Fold &f) {
        if (!p.gram()) {
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < T; ++j)
                    sigma[j] += f.alpha[i * T + j];
            return;
        }
        i64 t[K][T] = {};
        for (int i = 0; i < K; i++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < T; j++)
                    t[i][j] += i64(p.g[i * K + k]) * f.alpha[k * T + j];
        for (int i = 0; i < K; i++)
            for (int j = 0; j < T; j++) {
                i64 v = f.alpha[i * T + j];
                sigma[j] += v;
                linear[j] += v * p.g[i * K + i];
                for (int k = 0; k < T; k++)
                    gram[j][k] += t[i][k] * v;
            }
    }
    F contract(const Mixer &mix) const {
        F x = {};
        for (int i = 0; i < T; i++)
            x = x + mix.a[i] * mix.dot(gram[i]).y;
        return x;
    }
};
struct PublicFold {
    vector<i16> v;
    PublicFold(const Statement &s, const Fold &f) : v((s.inputs + s.outputs) * s.lanes * T) {
        f.cpu((const u32 *)s.pub.data(), v.data(), s.lanes * (s.inputs + s.outputs));
    }
};
// Adjoint of the affine program. Separate high circuit-bit weights and
// low lane weights make one common reverse traversal sufficient.
static vector<F> adjoint(const Dag &dag, const vector<F> &row) {
    vector<F> adj(dag.size());
    for (int i = 0; i < dag.n; i++)
        adj[dag.v[i]] = adj[dag.v[i]] + row[i];
    for (int j = int(dag.ops.size()) - 1; j >= 0; j--) {
        auto &op = dag.ops[j];
        auto x = adj[dag.base + j];
        for (int l = 0; l < op.count; l++) {
            auto &a = adj[op.src[l]];
            a = a + x.times(op.scale[l]);
        }
    }
    return adj;
}
static Pair transposeTie(const Dag &dag, const Mixer &mix, const F *r, const Target &goal,
                         const PublicFold &pub, const i16 *z) {
    int low = std::countr_zero(unsigned(dag.lanes));
    auto lane = eq(r, low), row = eq(r + low, dag.bits - low);
    auto adj = adjoint(dag, row);
    Pair total = mix.dot(goal.sigma) * adj[1]; // sum of lane weights = 1
    constexpr int bs = 128;
    vector<Pair> partial((dag.n + bs - 1) / bs);
    par(partial.size(), [&](int block) {
        Pair acc = {};
        for (int j = block * bs; j < std::min(dag.n, (block + 1) * bs); j++) {
            Pair v = {};
            for (int k = 0; k < dag.lanes; k++)
                v = v + mix.dot(z + (j * dag.lanes + k) * T) * lane[k];
            acc = acc + v * adj[dag.wbase + j];
        }
        partial[block] = acc;
    });
    for (auto x : partial)
        total = total + x;
    if (dag.sim)
        for (int j = 0; j < dag.inputs; j++) {
            Pair v = {};
            for (int k = 0; k < dag.lanes; k++)
                v = v + mix.dot(pub.v.data() + (j * dag.lanes + k) * T) * lane[k];
            total = total + v * adj[2 + j];
        }
    return total;
}
struct Sumcheck {
    vector<Pair> a, b;
    double init = 0, round = 0;
    explicit Sumcheck(const Shape &s) : a(1 << s.bits), b(1 << (s.bits - 1)) {}
    void prove(const Shape &s, Proof &p, const i16 *vf, Transcript &tr, const Mixer &mix,
               const Target &goal, F *r) {
        double start = ms();
        par((s.m + 4095) / 4096, [&](int task) {
            for (int j = task * 4096; j < std::min(s.m, (task + 1) * 4096); j++)
                a[j] = mix.dot(vf + j * T);
        });
        std::fill(a.begin() + s.m, a.end(), Pair{});
        F claim = goal.contract(mix);
        Pair *in = a.data(), *out = b.data();
        int len = 1 << s.bits;
        double middle = ms();
        for (int i = 0; i < s.bits; i++) {
            len /= 2;
            constexpr int step = 4096;
            int tasks = (len + step - 1) / step;
            vector<Round> part(tasks);
            auto collect = [&](int task) {
                Round sum = {};
                for (int j = task * step; j < std::min((task + 1) * step, len); j++) {
                    Pair x = in[2 * j], y = in[2 * j + 1];
                    sum.at0 = sum.at0 + x.prod();
                    sum.at1 = sum.at1 + y.prod();
                    sum.leading = sum.leading + (y - x).prod();
                }
                part[task] = sum;
            };
            if (tasks > 1)
                par(tasks, collect);
            else
                collect(0);
            Round msg = {};
            for (auto q : part) {
                msg.at0 = msg.at0 + q.at0;
                msg.at1 = msg.at1 + q.at1;
                msg.leading = msg.leading + q.leading;
            }
            CHECK(msg.at0 + msg.at1 == claim);
            p.rounds[i] = msg;
            r[i] = tr.challenge(i, msg);
            claim = msg.eval(r[i]);
            auto fold = [&](int task) {
                F t = r[i];
                for (int j = task * step; j < std::min((task + 1) * step, len); j++) {
                    Pair x = in[2 * j], y = in[2 * j + 1];
                    out[j] = x + (y - x) * t;
                }
            };
            if (tasks > 1)
                par(tasks, fold);
            else
                fold(0);
            std::swap(in, out);
        }
        p.end = *in;
        CHECK(claim == p.end.prod());
        init = middle - start;
        round = ms() - middle;
    }
};
static bool verifyRounds(const Proof &p, Transcript &tr, const Mixer &mix, const Target &goal, F *r) {
    F claim = goal.contract(mix);
    for (int i = 0; i < int(p.rounds.size()); i++) {
        auto q = p.rounds[i];
        if (!q.valid() || q.at0 + q.at1 != claim)
            return false;
        r[i] = tr.challenge(i, q);
        claim = q.eval(r[i]);
    }
    return p.end.x.valid() && p.end.y.valid() && claim == p.end.prod();
}
