#pragma once
#include "verifier.hpp"
#include <fstream>
#include <span>

using Bytes = vector<u8>;
using Digest = array<u8, 32>;
using Index = array<u32, 2>;
static_assert(std::endian::native == std::endian::little && sizeof(Index) == 8);

static void saveFile(const string &path, const void *p, size_t n) {
    std::ofstream out(path, std::ios::binary);
    out.write((const char *)p, n);
    out.close();
    CHECK(out);
}
static bool readFile(const string &path, void *p, size_t n) {
    std::ifstream in(path, std::ios::binary);
    return bool(in.read((char *)p, n)) && in.peek() == EOF;
}
static void encode(Proof &p, Bytes &b) {
    size_t pos = 0;
    CHECK(b.size() == p.size());
    p.fields([&](const void *src, size_t len) {
        memcpy(b.data() + pos, src, len);
        pos += len;
    });
    CHECK(pos == p.size());
}
static void printHash(const Bytes &b) {
    Hash h(PC_WIRE_PREFIX "/wire");
    h.bytes(b.data(), b.size());
    for (u8 x : h.digest())
        printf("%02x", x);
    puts("");
}
static void saveStandard(const string &path, const Statement &s, const Bytes &b) {
    saveFile(path + ".public", s.pub.data(), s.pub.size() * 8);
    saveFile(path + ".proof", b.data(), b.size());
}
static int verifyStandard(bool sim, const string &path) {
    Statement s(sim);
    Key k(s.m);
    Verifier v(s, k);
    Proof p(s);
    Bytes b(p.size());
    if (!readFile(path + ".public", s.pub.data(), s.pub.size() * 8) ||
        !readFile(path + ".proof", b.data(), b.size())) {
        puts("REJECT missing or incorrectly sized proof or public input");
        return 1;
    }
    double t = ms();
    size_t pos = 0;
    p.fields([&](void *dst, size_t len) {
        memcpy(dst, b.data() + pos, len);
        pos += len;
    });
    const char *err = v.verify(s, p, true);
    printf("STANDALONE %s %s bytes=%zu rounds=%d decode_verify_ms=%.6f %s\n", s.name(), path.c_str(),
           b.size(), s.bits, ms() - t, err ? err : "ACCEPT");
    if (err) {
        printf("REJECT %s\n", err);
        return 1;
    }
    return 0;
}

// A tile is the contiguous block of 32 ring polynomials starting at (column, ring).
// The two paths differ only at the input (one share or a signed bit difference)
// and the output (replace or add to the cached commitment).
struct Tiles {
    Shared<Index> jobs;
    Shared<u32> off{K + 1}, partial;
    explicit Tiles(int m) : jobs(K * m / 8192), partial(jobs.n * 2048) { CHECK(m % 8192 == 0); }
    void run(Key &k, Shared<u32> &w, Shared<u32> &c, int pi, Shared<u32> *old = nullptr) {
        if (!off[K])
            return;
        array<u32, 4> cfg = {k.rings, u32(pi), off[K], u32(old != nullptr)};
        Batch b;
        int count = old ? 2 : 1;
        b.run("residue_ntt", (off[K] + 3) / 4, count, 1, 128,
              {w, old ? old->b : w.b, k.key, k.tw, jobs, partial}, cfg);
        b.run("residue_reduce", 4, count, K, 256, {partial, off, c}, cfg);
        b.wait();
    }
    void all(u32 rings) {
        u32 n = 0;
        for (u32 c = 0; c < K; c++) {
            off[c] = n;
            for (u32 r = 0; r < rings; r += 32)
                jobs[n++] = {c, r};
        }
        off[K] = n;
        CHECK(n == jobs.n);
    }
};

// Reconstruct V' solely from the revealed opening and the public affine offset.
// Bound each intermediate before it is used by the next op. Also supports
// the short (4 or 16 lane) public blocks used at settlement.
static bool affineOpening(const Dag &d, const Proof &p, const PublicFold &io, const Target &goal,
                          i16 *vf) {
    constexpr int chunk = 32;
    int width = std::min(chunk, d.lanes), groups = d.lanes / width;
    vector<u8> ok(T * groups);
    par(T * groups, [&](int task) {
        int t = task / groups, start = (task % groups) * width;
        using Row = array<i32, chunk>;
        vector<Row> mem(d.size());
        mem[1].fill(goal.sigma[t]);
        for (int j = 0; j < d.inputs; j++)
            for (int k = 0; k < width; k++)
                mem[2 + j][k] = io.v[(j * d.lanes + start + k) * T + t];
        for (int j = 0; j < d.n; j++)
            for (int k = 0; k < width; k++) {
                int x = p.z[(j * d.lanes + start + k) * T + t];
                if (!d.sim && j < d.inputs && x != mem[2 + j][k])
                    return;
                mem[d.wbase + j][k] = x;
            }
        for (int j = 0; j < int(d.ops.size()); j++) {
            auto &o = d.ops[j];
            auto &dst = mem[d.base + j];
            for (int l = 0; l < o.count; l++) {
                auto &src = mem[o.src[l]];
                for (int k = 0; k < width; k++)
                    dst[k] += o.scale[l] * src[k];
            }
            for (int k = 0; k < width; k++)
                if (std::abs(dst[k]) > 32512)
                    return;
        }
        for (int j = 0; j < d.outputs; j++)
            for (int k = 0; k < width; k++)
                if (mem[d.out[j]][k] != io.v[((d.inputs + j) * d.lanes + start + k) * T + t])
                    return;
        for (int j = 0; j < d.n; j++)
            for (int k = 0; k < width; k++)
                vf[(j * d.lanes + start + k) * T + t] = mem[d.v[j]][k];
        ok[task] = 1;
    });
    return std::find(ok.begin(), ok.end(), 0) == ok.end();
}

struct Engine {
    Statement s;
    Dag d;
    Key &key;
    Commit cm;
    Projection j;
    Fold f;
    Shared<u32> w, v;
    Shared<i16> vf;
    Proof p;
    Sumcheck sc;
    Bytes wire;
    Digest previous{};
    explicit Engine(bool sim, Key &key)
        : s(sim), d(sim), key(key), cm(key), j(s.m), f(s.m), w(s.m * 8), v(w.n), vf(s.m * T), p(s),
          sc(s), wire(p.size()) {
        circuit(d, sim);
    }
    void terminal(Transcript &tr, bool fromOpening = false) {
        Target goal(p, f);
        PublicFold io(s, f);
        if (fromOpening)
            CHECK(affineOpening(d, p, io, goal, vf.p));
        else
            f.metal(v, vf);
        auto mix = tr.bindZ(p);
        F r[22];
        sc.prove(s, p, vf.p, tr, mix, goal, r);
        CHECK(transposeTie(d, mix, r, goal, io, p.z.p) == p.end);
        encode(p, wire);
    }
    // Both layers of Bin1² depend on the post-update C in this profile.
    void project(Transcript &tr, bool witnessChanged = true) {
        auto seed = tr.bindC(s, p);
        auto digest = seed.digest();
        if (witnessChanged || digest != previous) {
            j.expand(seed);
            j.gpu1(w);
            previous = digest;
        }
        j.gpu2(p.y);
    }
    void finish(Transcript &tr) {
        tr.bindYG(p, f);
        f.metal(w, p.z);
        terminal(tr);
    }
    struct Times {
        double trace, commit, gram, projection, tail, total;
    };
    Times prove_full() {
        double t = ms();
        trace(s, w, v);
        double a = ms();
        cm.run(w, p.c);
        double b = ms();
        gram(false, s.m, v, p.g);
        double c = ms();
        Transcript tr;
        project(tr);
        double e = ms();
        finish(tr);
        double h = ms();
        return {a - t, b - a, c - b, e - c, h - e, h - t};
    }
};
