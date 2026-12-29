#pragma once
#include "field.hpp"
#include "passes.hpp"
struct Round {
    F at0, at1, leading;
    F eval(F r) const { return at0 + r * (at1 - at0 + (r - ONE) * leading); }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};
static_assert(sizeof(Round) == 72);
struct Proof {
    bool plain;
    Shared<u32> c, g{K * K};
    Shared<i32> y{K * K};
    Shared<i16> z;
    vector<Round> rounds;
    Pair end;
    explicit Proof(const Shape &s, bool b)
        : plain(b), c((b ? AROWS : CommitWidth) * K), z(T * s.m), rounds(s.bits) {}
    size_t size() const {
        return c.size() + g.size() + y.size() + z.size() + rounds.size() * sizeof(Round) + sizeof(end);
    }
    template <class F> void fields(F f) {
        f(c.p, c.size());
        f(y.p, y.size());
        f(g.p, g.size());
        f(z.p, z.size());
        f(rounds.data(), rounds.size() * sizeof(Round));
        f(&end, sizeof(end));
    }
};
// Chunked hashing with explicit framing. All fields little-endian on this platform.
static void bindBlob(Hash &h, const void *ptr, size_t n) {
    constexpr int chunk = 65536;
    vector<array<u8, 32>> parts((n + chunk - 1) / chunk);
    par(parts.size(), [&](int i) {
        Hash b(PC_WIRE_PREFIX "/blob/v1");
        b.put(i);
        size_t off = size_t(i) * chunk;
        b.bytes((const u8 *)ptr + off, std::min(n - off, size_t(chunk)));
        parts[i] = b.digest();
    });
    h.put(u64(n));
    h.bytes(parts.data(), parts.size() * 32);
}
struct Transcript {
    Hash h{PC_WIRE_PREFIX "/cuda/positive-cone/v2"};
    Hash bindC(const Statement &s, Proof &p) {
        h.put(u32(s.kind));
        h.put(u32(s.sim));
        h.put(u32(s.blake));
        h.put(u32(p.plain));
        h.put(Rank);
        h.put(AROWS);
        h.put(s.inputs);
        h.put(s.outputs);
        h.put(s.m);
        h.put(s.words);
        h.put(L);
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
    void bindYG(Proof &p, Fold &f) {
        bindBlob(h, p.y.p, p.y.size());
        bindBlob(h, p.g.p, p.g.size());
        h.put(2u);
        f.sample(h);
    }
    Mixer bindZ(Proof &p) {
        CHECK(p.z.size() % 65536 == 0);
        vector<array<u8, 32>> parts(p.z.size() / 65536);
        par(parts.size(), [&](int j) {
            blake3_hasher a;
            blake3_hasher_init(&a);
            blake3_hasher_update(&a, (const u8 *)p.z.p + size_t(j) * 65536, 65536);
            blake3_hasher_finalize(&a, parts[j].data(), 32);
        });
        return bindDigests(p, parts.data());
    }
    Mixer bindDigests(Proof &p, const void *digests) {
        h.put(u64(p.z.size()));
        h.bytes(digests, p.z.size() / 65536 * 32);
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
        // Combine the V7 Gram and V6 diagonal claims in one quadratic.
        return x - mix.gamma * mix.dot(linear).x;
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
static Pair transposeTie(const Dag &dag, const Mixer &mix, const F *r, const Target &goal,
                         const PublicFold &pub, const i16 *z) {
    int low = __builtin_ctz(unsigned(dag.lanes));
    auto lane = eq(r, low), row = eq(r + low, dag.bits - low);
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
    Pair total = mix.dot(goal.sigma) * adj[1]; // sum of lane weights = 1
    // The constant is present only on real rows. Padded rows have two zeros.
    for (int j = 0; j < dag.n; ++j)
        total.y = total.y - mix.gamma * row[j];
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
