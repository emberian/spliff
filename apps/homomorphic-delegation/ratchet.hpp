#pragma once
#include "engine.hpp"

namespace stream {
constexpr int E = 16, extra = 4;
static_assert(1 << extra == E);
constexpr size_t auxBytes = (2048 * K + 2 * K * K) * 4;
struct Header {
    Digest link;
    array<u32, 2048> first;
    bool operator==(const Header &) const = default;
};
static_assert(sizeof(Header) == 8224);

// Each public block contains exactly 4 SHA lanes or 16 SIMON lanes per column.
// All CPU and GPU routines below receive packed rows with no inter-row padding.
static void shrink(Shape &s) {
    s.lanes /= E;
    s.m /= E;
    s.bits -= extra;
    s.words = 0; // sub-word lanes, accessed only through the packed bit layout
}
struct Micro {
    Statement s;
    Proof p;
    Fold f;
    Header header{};
    explicit Micro(bool sim) : s(sim), p(small()), f(s.m) {}
    const Shape &small() {
        shrink(s);
        s.pub.resize((s.inputs + s.outputs) * s.lanes * K / 64);
        s.pub.shrink_to_fit();
        return s;
    }
    void take(const Statement &full, int e) {
        int n = s.inputs + s.outputs, stride = 64 / s.lanes;
        u64 mask = (1ull << s.lanes) - 1;
        for (int i = 0; i < K * n / stride; i++) {
            u64 word = 0;
            for (int k = 0; k < stride; k++) {
                u64 a = full.pub[(i * stride + k) * full.words + e / stride];
                word |= ((a >> ((e % stride) * s.lanes)) & mask) << (k * s.lanes);
            }
            s.pub[i] = word;
        }
    }
    void build(Shared<u32> &w, Shared<u32> &v) const {
        int n = s.inputs + s.outputs, stride = 64 / s.lanes;
        u64 mask = (1ull << s.lanes) - 1;
        par(K / stride, [&](int group) {
            vector<u64> pub(n), a(s.n), b(s.n);
            auto read = [&](const u64 *src, int pos) {
                return (src[pos / stride] >> ((pos % stride) * s.lanes)) & mask;
            };
            for (int i = 0; i < n; i++)
                for (int k = 0; k < stride; k++)
                    pub[i] |= read(s.pub.data(), (group * stride + k) * n + i) << (k * s.lanes);
            Packed packed{pub.data(), a.data(), b.data(), 1};
            circuit(packed, s.sim);
            for (int k = 0; k < stride; k++) {
                int offset = (group * stride + k) * s.n / stride;
                for (int i = 0; i < s.n / stride; i++) {
                    u64 x = 0, y = 0;
                    for (int h = 0; h < stride; h++) {
                        x |= ((a[i * stride + h] >> (k * s.lanes)) & mask) << (h * s.lanes);
                        y |= ((b[i * stride + h] >> (k * s.lanes)) & mask) << (h * s.lanes);
                    }
                    ((u64 *)w.p)[offset + i] = x;
                    ((u64 *)v.p)[offset + i] = y;
                }
            }
        });
    }
    Hash begin(Transcript &tr, int e, const Digest &prior) {
        tr.h = Hash("miracle/direct-sum/checkpoint/v1");
        tr.h.put(E);
        tr.h.put(e);
        tr.h.put(prior);
        return tr.bindC(s, p);
    }
    Header bind(Transcript &tr) {
        tr.bindYG(p, f);
        Header h{tr.h.digest(), {}};
        // One actual folded B4 column, in addition to the transcript anchor.
        par(32, [&](int group) {
            i64 acc[64] = {};
            for (int c = 0; c < K; c++)
                for (int j = 0; j < 64; j++)
                    acc[j] += i64(f.alpha[c * T]) * p.c[c * 2048 + group * 64 + j];
            i64 mod = P[group / 16];
            for (int j = 0; j < 64; j++)
                h.first[group * 64 + j] = (acc[j] % mod + mod) % mod;
        });
        return h;
    }
    template <class Fn> void auxiliary(Fn fn) {
        fn(p.c.p, p.c.size());
        fn(p.y.p, p.y.size());
        fn(p.g.p, p.g.size());
    }
};
struct Live {
    int m, padded;
    Key k;
    Commit cm;
    Projection j;
    Shared<u32> w, v, aligned;
    Live(int m)
        : m(m), padded((m + 8191) / 8192 * 8192), k(padded), cm(k), j(m), w(8 * m), v(8 * m),
          aligned(8 * padded) {
        memset(aligned.p, 0, aligned.size());
    }
    void emit_checkpoint(Micro &a, int e, const Digest &prior, bool measured = true) {
        double t = ms();
        a.build(w, v);
        double b = ms();
        // SHA has 432 real rings. The reference swizzle dispatch is 32-wide.
        if (m != padded) {
            par(K, [&](int c) { memcpy(aligned.p + c * padded / 32, w.p + c * m / 32, m / 8); });
            cm.run(aligned, a.p.c, 32);
        } else
            cm.run(w, a.p.c, 32);
        double c = ms();
        Transcript tr;
        j.expand(a.begin(tr, e, prior));
        // One command buffer for J1, J2 and the much shorter popcount
        // reduction. A single partition here replaces 12 at full height.
        auto &gram = a.p.g;
        memset(gram.p, 0, gram.size());
        Batch cmd;
        u32 tiles = (j.len + 4095) / 4096;
        array<u32, 4> cfg = {u32(j.len), tiles, 0, 0};
        cmd.run("project1", 16, K * j.blocks / 4, 1, 128, {w, j.nz, j.neg, j.base, j.u});
        cmd.run("stripe", K * j.len / 256, 1, 1, 256, {j.u, j.j2, j.striped, j.j}, cfg);
        cmd.run("j2small", 16, 16, tiles, 32, {j.striped, j.j, j.partial}, cfg);
        cmd.run("project_sum", 256, 1, 1, 256, {j.partial, a.p.y}, cfg);
        cmd.run("gram", 528, 1, 1, 128, {v, gram}, {u32(m / 128), 1, 0, 0});
        cmd.wait();
        for (int i = 0; i < K; i++)
            for (int k = 0; k < i; k++)
                gram[i * K + k] = gram[k * K + i];
        double g = ms();
        a.header = a.bind(tr);
        a.f.metal(w, a.p.z);
        double end = ms();
        if (measured)
            printf("LIVE,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", a.s.name(), e, b - t, c - b, g - c,
                   end - g, end - b, end - t);
    }
};

// The row selector is (intra-block row, epoch). All micro-tables are
// independently padded to a power of two. This makes the quadratic target
// a sum with NO unknown cross-epoch terms, even for distinct local alphas.
struct Epoch {
    Shape full;
    Dag dag;
    vector<Micro> blocks;
    Proof leaf;
    array<Header, E> headers{};
    explicit Epoch(bool sim) : full(sim), dag(sim), leaf(full) {
        circuit(dag, sim);
        shrink(dag);
        blocks.reserve(E);
        for (int e = 0; e < E; e++)
            blocks.emplace_back(sim);
        CHECK(dag.m * E == full.m && dag.bits + extra == full.bits);
    }
    size_t receiptSize() const {
        return E * auxBytes + leaf.z.size() + leaf.rounds.size() * sizeof(Round) + sizeof(Pair);
    }
    template <class Fn> void fields(Fn fn) {
        for (auto &a : blocks)
            a.auxiliary(fn);
        fn(leaf.z.p, leaf.z.size());
        fn(leaf.rounds.data(), leaf.rounds.size() * sizeof(Round));
        fn(&leaf.end, sizeof(Pair));
    }
    Bytes encodeEpoch() {
        Bytes b(receiptSize());
        size_t pos = 0;
        fields([&](const void *p, size_t n) {
            memcpy(b.data() + pos, p, n);
            pos += n;
        });
        CHECK(pos == b.size());
        return b;
    }
    void save(const string &base, const Bytes &b) {
        std::ofstream out(base + ".public", std::ios::binary);
        for (auto &a : blocks)
            out.write((const char *)a.s.pub.data(), a.s.pub.size() * 8);
        out.close();
        CHECK(out);
        saveFile(base + ".headers", headers.data(), sizeof(headers));
        saveFile(base + ".receipt", b.data(), b.size());
    }
    bool load(const string &base) {
        Bytes b(receiptSize());
        if (!readFile(base + ".receipt", b.data(), b.size()) ||
            !readFile(base + ".headers", headers.data(), sizeof(headers)))
            return false;
        size_t pos = 0;
        fields([&](void *dst, size_t n) {
            memcpy(dst, b.data() + pos, n);
            pos += n;
        });
        if (pos != b.size())
            return false;
        std::ifstream in(base + ".public", std::ios::binary);
        for (int e = 0; e < E; e++) {
            auto &a = blocks[e];
            if (!in.read((char *)a.s.pub.data(), a.s.pub.size() * 8))
                return false;
            memcpy(a.p.z.p, leaf.z.p + e * a.p.z.n, a.p.z.size());
        }
        return in.peek() == EOF;
    }
    Mixer bindLeaf(Transcript &tr) {
        tr.h = Hash("miracle/direct-sum/settlement/v1");
        tr.h.put(full.n);
        tr.h.put(full.lanes);
        tr.h.put(E);
        tr.h.put(headers);
        return tr.bindZ(leaf);
    }
    Target combined() const {
        Target total(blocks.front().p, blocks.front().f);
        for (int e = 1; e < E; e++) {
            Target t(blocks[e].p, blocks[e].f);
            for (int a = 0; a < T; a++) {
                total.linear[a] += t.linear[a];
                for (int b = 0; b < T; b++)
                    total.gram[a][b] += t.gram[a][b];
            }
        }
        return total; // sigma is local, used only in tie() and affineOpening
    }
    Pair tie(const Mixer &mix, const F *r) const {
        auto selector = eq(r + dag.bits, extra);
        Pair sum{};
        for (int e = 0; e < E; e++) {
            auto &a = blocks[e];
            PublicFold io(a.s, a.f);
            Target t(a.p, a.f);
            sum = sum + transposeTie(dag, mix, r, t, io, a.p.z.p) * selector[e];
        }
        return sum;
    }
    Digest prior(int e) const { return e ? headers[e - 1].link : Digest{}; }
    bool anchor(int e) {
        auto &a = blocks[e];
        Transcript tr;
        a.begin(tr, e, prior(e));
        return a.bind(tr) == headers[e];
    }
    Bytes settle_ratchet() {
        double t = ms();
        Shape padded = full;
        padded.m = 1 << full.bits;
        vector<i16> vf(size_t(padded.m) * T);
        Sumcheck sc(full);
        for (int e = 0; e < E; e++) {
            auto &a = blocks[e];
            CHECK(anchor(e));
            memcpy(leaf.z.p + e * a.p.z.n, a.p.z.p, a.p.z.size());
            Target target(a.p, a.f);
            PublicFold io(a.s, a.f);
            CHECK(affineOpening(dag, a.p, io, target, vf.data() + size_t(e) * (1 << dag.bits) * T));
        }
        Transcript tr;
        auto mix = bindLeaf(tr);
        auto target = combined();
        F r[22];
        double init = ms();
        sc.prove(padded, leaf, vf.data(), tr, mix, target, r);
        double proof = ms();
        CHECK(tie(mix, r) == leaf.end);
        double tieTime = ms();
        Bytes b = encodeEpoch();
        double end = ms();
        printf("SETTLE,%s,%d,%zu,%zu,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", full.name(), full.bits,
               sizeof(Header), auxBytes, leaf.z.size(), b.size(), init - t, proof - init,
               tieTime - proof, end - tieTime, end - t, (end - t) / E);
        return b;
    }
};

static bool integerBlock(const Dag &dag, Micro &a) {
    Target goal(a.p, a.f);
    PublicFold io(a.s, a.f);
    vector<i16> vf(a.p.z.n);
    if (!affineOpening(dag, a.p, io, goal, vf.data()))
        return false;
    array<bool, T> ok{};
    par(T, [&](int i) {
        i64 sum = 0, gram[T] = {};
        for (int k = 0; k < dag.m; k++) {
            const auto *row = vf.data() + k * T;
            sum += row[i];
            for (int j = 0; j < T; j++)
                gram[j] += i64(row[i]) * row[j];
        }
        if (sum != goal.linear[i])
            return;
        for (int j = 0; j < T; j++)
            if (gram[j] != goal.gram[i][j])
                return;
        ok[i] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool b) { return b; });
}
static bool checkPadded(const Key &key, Micro &a) {
    if (int(key.rings) * 256 == a.s.m)
        return checkCommit(key, a.p, a.f);
    auto old = a.p.z;
    a.p.z = Shared<i16>(size_t(key.rings) * 256 * T);
    std::copy_n(old.p, old.n, a.p.z.p);
    std::fill(a.p.z.p + old.n, a.p.z.p + a.p.z.n, 0);
    bool ok = checkCommit(key, a.p, a.f);
    a.p.z = old;
    return ok;
}

static int verify(bool sim, const string &base, const string &mode) {
    Epoch batch(sim);
    Key k((batch.dag.m + 8191) / 8192 * 8192);
    Projection j(batch.dag.m);
    double load = ms();
    if (!batch.load(base)) {
        puts("REJECT file size or missing input");
        return 1;
    }
    double t = ms();
    if (mode == "verify-corrupt") {
        // Index supplied by the test harness, not to the verifier's scan.
        auto &p = batch.blocks[11].p;
        p.g[1] ^= 1;
        p.g[K] ^= 1;
    }
    if (mode == "verify-transplant") {
        batch.leaf.z[11 * batch.blocks[0].p.z.n + 137] ^= 1;
        batch.blocks[11].p.z[137] ^= 1;
    }
    if (mode == "verify-round")
        batch.leaf.rounds[7].at0.a ^= 1;
    auto reject = [&](int e, const char *why, double start) {
        printf("REJECT epoch=%d cause=%s block_ms=%.6f scan_ms=%.6f\n", e, why, ms() - start, ms() - t);
        return 1;
    };
    // Anchor scan needs no commitment key, trace, or opening computation.
    vector<Hash> seeds;
    for (int e = 0; e < E; e++) {
        double start = ms();
        auto &a = batch.blocks[e];
        Transcript tr;
        seeds.push_back(a.begin(tr, e, batch.prior(e)));
        if (a.bind(tr) != batch.headers[e])
            return reject(e, "checkpoint", start);
        if (!validateRanges(a.s, a.p))
            return reject(e, "range", start);
    }
    double anchored = ms();
    for (int e = 0; e < E; e++) {
        double start = ms();
        auto &a = batch.blocks[e];
        if (!checkPadded(k, a))
            return reject(e, "commitment", start);
        j.expand(seeds[e]);
        if (!checkProjection(j, a.p, a.f))
            return reject(e, "projection", start);
        if (!integerBlock(batch.dag, a))
            return reject(e, "integer", start);
    }
    double blocks = ms();
    Transcript tr;
    auto mix = batch.bindLeaf(tr);
    F r[22];
    if (!verifyRounds(batch.leaf, tr, mix, batch.combined(), r))
        return reject(-1, "sumcheck", blocks);
    if (batch.tie(mix, r) != batch.leaf.end)
        return reject(-1, "transpose", blocks);
    double end = ms();
    printf("VERIFY_STREAM,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", batch.full.name(), batch.full.bits,
           t - load, anchored - t, blocks - anchored, end - blocks, end - t);
    printf("ACCEPT epochs=%d ops=%d openings=1 sumchecks=1 rounds=%d receipt=%zu\n", E,
           batch.full.count(), batch.full.bits, batch.receiptSize());
    return 0;
}
static void run(bool sim, const string &base) {
    Epoch batch(sim);
    Statement src(sim);
    src.generate(91);
    for (int e = 0; e < E; e++)
        batch.blocks[e].take(src, e);
    Live live(batch.dag.m);
    // Warm shaders on a separate statement. No cached live state is reused.
    Micro warm(sim);
    Statement other(sim);
    other.generate(77);
    warm.take(other, E - 1);
    live.emit_checkpoint(warm, 0, {}, false);
    puts("FIELDS,work,epoch,trace,commit,projection_gram,bind_fold,from_WV,total");
    for (int e = 0; e < E; e++)
        @autoreleasepool {
            auto &a = batch.blocks[e];
            live.emit_checkpoint(a, e, batch.prior(e));
            batch.headers[e] = a.header;
        }
    auto receipt = batch.settle_ratchet();
    batch.save(base, receipt);
    auto &indexed = batch.blocks[11].p;
    indexed.g[1] ^= 1;
    indexed.g[K] ^= 1;
    double start = ms();
    CHECK(!batch.anchor(11));
    printf("INDEXED %s REJECT epoch=11 touched=1 checkpoint_ms=%.6f\n", src.name(), ms() - start);
    indexed.g[1] ^= 1;
    indexed.g[K] ^= 1;
    // A worker can send an inconsistent Gram *before* anchoring. Recompute
    // the entire local transcript and both public equations after changing G.
    // This must fail the exact quadratic check, independent of hash mismatch.
    auto &bad = batch.blocks[11];
    live.emit_checkpoint(bad, 11, batch.prior(11), false);
    bad.p.g[1] ^= 1;
    bad.p.g[K] ^= 1;
    Transcript tr;
    auto seed = bad.begin(tr, 11, batch.prior(11));
    batch.headers[11] = bad.bind(tr);
    bad.f.metal(live.w, bad.p.z);
    CHECK(batch.anchor(11) && validateRanges(bad.s, bad.p));
    CHECK(checkPadded(live.k, bad));
    live.j.expand(seed);
    CHECK(checkProjection(live.j, bad.p, bad.f));
    CHECK(!integerBlock(batch.dag, bad));
    puts("REJECT epoch=11 pre-anchor G fault with recomputed alpha and opening, AW JW pass, integer "
         "fails");
}
} // namespace stream
