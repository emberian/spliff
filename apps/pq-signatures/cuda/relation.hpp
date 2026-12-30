#pragma once
#include "layout.hpp"
#include "router.hpp"
namespace pq {
using namespace pq_circuits;
struct Router : CircuitOps<Router> {
    using X = int;
    using Word = array<X, 32>;
    using State = array<Word, 8>;
    using Block = array<Word, 16>;
    vector<Op> ops;
    vector<Call> calls;
    vector<int> w, v;
    int inputs = 0, raw = 0, wires = 2;
    X zeroVal() const { return 0; }
    X oneVal() const { return 1; }
    bool isConst0(X x) const { return x == 0; }
    bool isConst1(X x) const { return x == 1; }
    X pubInput() {
        // Some public bits are read after the layer selector's negation.
        CHECK(!raw);
        return 2 + inputs++;
    }
    explicit Router(int count) : wires(count + 2) {}
    X commit(int id) {
        w.push_back(id);
        v.push_back(id);
        return id;
    }
    X privBit() {
        ++raw;
        return commit(wires++);
    }
    X emit(int kind, X a, X b = 0, X c = 0) {
        ops.push_back({kind, wires, a, b, c});
        return wires++;
    }
    X rawNeg(X a) { return emit(Neg, a); }
    X rawDisjOr(X a, X b) { return emit(Either, a, b); }
    std::pair<X, X> rawGate3(X a, X b, X c) {
        int id = emit(Add, a, b, c);
        w.push_back(id);
        v.push_back(id + 1);
        ++wires;
        return {id, id + 1};
    }
    auto rawGate2(X a, X b) { return rawGate3(a, b, 0); }
    void rawAssertEq(X a, X b) {
        int id = emit(Check, a, b);
        v.push_back(id);
        v.push_back(wires++);
    }
    void bindLink(X slot, X value) {
        // The producer writes this private port only once. Its two signed
        // equality rows, and the separate projection check, are both needed.
        ops.push_back({Link, slot, value, 0, 0});
        rawAssertEq(slot, value);
    }
    State call(const State &cv, const Block &block, const Word &len, const Word &flags) {
        auto &c = calls.emplace_back();
        int i = 0;
        auto append = [&](const Word &word) {
            for (auto x : word) c.src[i++] = x;
        };
        for (auto &word : cv) append(word);
        for (auto &word : block) append(word);
        append(len);
        append(flags);
        c.dst = wires;
        State out;
        for (auto &word : out)
            for (int &x : word) x = commit(wires++);
        return out;
    }
    State macroSha256(const State &cv, const Block &block, int) { return call(cv, block, {}, {}); }
    State macroBlake3(const State &cv, const Block &block, const Word &len, const Word &flags, int) {
        return call(cv, block, len, flags);
    }
};

inline Kind parse(const string &name) {
    if (name == "leanxmss-blake3") return BLAKE;
    if (name == "leanxmss-sha256") return SHA64;
    if (name == "slh-dsa-64") return SHA16;
    throw std::invalid_argument("unknown profile");
}
struct Program {
    Layout l{};
    Router r;
    Dag hash;
    Digest digest;
    static int align(int x, int a) { return (x + a - 1) / a * a; }
    explicit Program(Kind kind) : r(kind == SHA16 ? 520 : 548), hash(kind) {
        bool slh = kind == SHA16;
        require(K == (slh ? 512 : 1024), "wrong arity");
        if (slh) runSlhDsaSegmentCircuit(r);
        else runLeanXmssSegmentCircuit(r, kind != BLAKE);
        circuit(hash, kind);
        l.slh = slh;
        l.blake = kind == BLAKE;
        l.count = slh ? 64 : 1408;
        l.segments = slh ? 8 : 2;
        l.copies = slh ? 1 : 3;
        l.link = slh ? 448 : 128;
        l.rawBytes = slh ? 7920 : 2468;
        l.inputs = r.inputs;
        l.wires = r.wires;
        l.calls = int(r.calls.size());
        l.gates = int(hash.v.size());
        l.rw = int(r.w.size());
        l.rv = int(r.v.size());
        CHECK(l.inputs == (slh ? 520 : 548) && l.calls == (slh ? 544 : l.blake ? 147 : 148));
        CHECK(r.raw == 2 * l.link + (slh ? 227 : 75) * 128);
        CHECK(hash.idx == hash.n && hash.out.size() == 256);
        CHECK(l.gates % 64 == 0 && l.gates < 32768);
        l.wp = align(l.rw, 64);
        l.vp = align(l.rv, 64);
        l.pitch = align(2 * H + l.copies * (l.calls * l.gates + l.wp), H);
        l.cone = align(l.copies * (l.calls * 32768 + l.vp), H);
        Hash h("spliff/pq/cuda/cone/v1");
        h.put(l);
        h.put(coneDigest(hash));
        for (int i : {K, T, H, Rank, R, r.raw}) h.put(i);
        auto send = [&](const auto &a) {
            h.put(u32(a.size()));
            h.bytes(a.data(), a.size() * sizeof(a[0]));
        };
        send(r.w);
        send(r.v);
        send(r.ops);
        send(r.calls);
        digest = h.digest();
    }
    void configure(Shape &s) const {
        s.m = s.n = l.pitch;
        s.lanes = 1;
        s.bits = std::bit_width(unsigned(l.cone - 1));
        s.inputs = l.inputs;
        s.outputs = 256;
    }
};
} // namespace pq
