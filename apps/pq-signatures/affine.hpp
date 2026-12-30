#pragma once
#include "statement.hpp"
#include <unordered_map>

namespace aggregate {
using pq_circuits::Statement, pq_circuits::WorkloadBatch, pq_circuits::CircuitKind;
using F = spliff::Fp3;
using Pair = spliff::PairFp3;
using spliff::build_eq_fp3;

// Specialize the circuit's linear map without materializing millions of
// LinearOps. A constant tag is structural, independent of its field value.
template <class Engine> struct Affine : CircuitOps<Affine<Engine>>, Engine {
    using Engine::Engine;
    using V = typename Engine::Value;
    struct X {
        V v{};
        int tag = 0;
    };
    X zeroVal() const { return {}; }
    X oneVal() const { return {this->oneWire(), 1}; }
    bool isConst0(X a) const { return a.tag == 0; }
    bool isConst1(X a) const { return a.tag == 1; }
    X pubInput() { return {this->pub(), -1}; }
    X fresh(bool row = false) { return {this->witness(row), -1}; }
    X privBit() { return fresh(true); }
    X rawNeg(X a) { return {this->linear({{this->oneWire(), 1}, {a.v, -1}}, false), -1}; }
    X rawDisjOr(X a, X b) { return {this->linear({{a.v, 1}, {b.v, 1}}, false), -1}; }
    std::pair<X, X> rawGate2(X a, X b) {
        auto w = fresh();
        return {w, {this->linear({{a.v, 1}, {b.v, 1}, {w.v, -2}}, true), -1}};
    }
    std::pair<X, X> rawGate3(X a, X b, X c) {
        auto w = fresh();
        return {w, {this->linear({{a.v, 1}, {b.v, 1}, {c.v, 1}, {w.v, -2}}, true), -1}};
    }
    array<X, 3> rawSkip7(const X a[7]) {
        auto l = fresh(true), h = fresh();
        V x = this->linear({{a[0].v, 1},
                            {a[1].v, 1},
                            {a[2].v, 1},
                            {a[3].v, 1},
                            {a[4].v, 1},
                            {a[5].v, 1},
                            {a[6].v, 1},
                            {l.v, -2},
                            {h.v, -4}},
                           true);
        return {l, h, X{x, -1}};
    }
    void rawAssertEq(X a, X b) {
        this->linear({{a.v, 1}, {b.v, -1}}, true);
        this->linear({{b.v, 1}, {a.v, -1}}, true);
    }
    void run(const WorkloadBatch &w) { runSegment(*this, w); }
};

// Bound every output row over the preceding Boolean rows, the witness,
// and the public bits. No knowledge of private values is required.
struct RowNorms {
    using Value = i64;
    i64 peak = 1, rows = 0, sum_squares = 0;
    Value oneWire() const { return 1; }
    Value pub() { return 1; }
    Value witness(bool row) {
        if (row) {
            ++rows;
            ++sum_squares;
        }
        return 1;
    }
    Value linear(std::initializer_list<std::pair<Value, int>> terms, bool row) {
        i64 norm = 0;
        for (auto [n, c] : terms)
            norm += n * std::abs(c);
        peak = std::max(peak, norm);
        if (!row)
            return norm;
        ++rows;
        sum_squares += norm * norm;
        return 1;
    }
};

// Topological tape. Keep adjoints for a moving window and only the sparse
// long edges outside it. Emit each witness coefficient exactly once.
struct Reverse {
    using Value = u32;
    // The tape is held in memory in chunks. The sweep frees each chunk as
    // it finishes reading it.
    static constexpr size_t chunk = 1 << 18;
    vector<vector<u32>> tape;
    vector<u32> words;
    // Negations may precede the last public input. Reserve the full
    // public range before allocating the first internal wire.
    int wires, nextPublic = 2;
    explicit Reverse(int count) : wires(count + 2) { words.reserve(chunk); }
    u32 oneWire() const { return 1; }
    u32 pub() { return nextPublic++; }
    void push(u32 v) {
        words.push_back(v);
        if (words.size() == chunk) {
            tape.push_back(std::move(words));
            words = {};
            words.reserve(chunk);
        }
    }
    u32 witness(bool row) {
        push(row ? 16 : 0);
        return wires++;
    }
    u32 linear(std::initializer_list<std::pair<u32, int>> src, bool row) {
        for (auto [i, d] : src)
            push(i | (u32(d == 1 ? 0 : d == -1 ? 1 : d == -2 ? 2 : 3) << 30));
        push(u32(src.size()) + (row ? 16 : 0));
        return wires++;
    }
    u32 pop() {
        if (words.empty()) {
            require(!tape.empty(), "adjoint tape");
            words = std::move(tape.back());
            tape.pop_back();
        }
        auto v = words.back();
        words.pop_back();
        return v;
    }
    vector<F> sweep(const CompiledDag &dag, std::span<const F> r, spliff::ScratchTable<F> &out) {
        constexpr int width = 1 << 18;
        vector<F> adj(width), pub(2 + dag.pub_bits);
        std::unordered_map<int, F> distant;
        int row = dag.n, w = dag.nw, base = int(pub.size());
        require(base == nextPublic, "public inputs");
        auto low = build_eq_fp3(r.first(r.size() / 2));
        auto high = build_eq_fp3(r.subspan(r.size() / 2));
        for (int dst = wires - 1; dst >= base; --dst) {
            u32 code = pop();
            F x = adj[dst % width];
            adj[dst % width] = {};
            if (auto it = distant.find(dst); it != distant.end()) {
                x = x + it->second;
                distant.erase(it);
            }
            if (code & 16) {
                --row;
                x = x + low[row % low.size()] * high[row / low.size()];
            }
            if (!(code & 15))
                out[--w] = x;
            for (int j = 0; j < int(code & 15); j++) {
                u32 part = pop();
                int i = part & 0x3fffffffu;
                F v = x;
                if (part >> 30)
                    v = x.times(-(1 << ((part >> 30) - 1)));
                if (i < base)
                    pub[i] = pub[i] + v;
                else if (dst - i < width)
                    adj[i % width] = adj[i % width] + v;
                else {
                    auto &a = distant[i];
                    a = a + v;
                }
            }
        }
        require(row == 0 && w == 0 && tape.empty() && words.empty() && distant.empty(),
                "reverse circuit dimensions");
        return pub;
    }
};

inline spliff::StreamedRelation relation(const WorkloadBatch &wb, const CompiledDag &dag) {
    Hash binding(wb.hash_test ? "spliff/pq/hash-test/v1" : "spliff/pq/segments/v1");
    binding.put(wb.ckind);
    binding.put(wb.num_sigs);
    binding.put(wb.segs_per_sig);
    binding.put(dag.nw);
    binding.put(dag.opCount);
    binding.put(dag.link_man_bits);
    spliff::bind_blob(binding, wb.context.data(), wb.context.size());
    for (auto &bits : wb.inst_pub_bits)
        binding.bytes(bits.data(), bits.size());
    for (auto links : {&wb.active_even_links, &wb.active_odd_links})
        spliff::bind_blob(binding, links->data(), links->size() * sizeof(int));
    Affine<RowNorms> norms;
    norms.run(wb);
    require(norms.rows == dag.n, "linear row count");
    spliff::StreamedRelation rel(wb.cfg.K, wb.lanes_per_col, dag.n, norms.peak, binding.digest(),
                                 [&wb, &dag](auto r, auto lane, const auto &cols, const Hash &, auto &adj) {
                                     Affine<Reverse> tape(dag.pub_bits);
                                     tape.run(wb);
                                     auto io = tape.sweep(dag, r, adj);
                                     Pair pub{};
                                     for (int a = 0; a < wb.cfg.K; ++a) {
                                         F sum{};
                                         for (int l = 0; l < wb.lanes_per_col; ++l) {
                                             auto &bits = wb.inst_pub_bits[a * wb.lanes_per_col + l];
                                             F x = io[1];
                                             for (int j = 0; j < dag.pub_bits; ++j)
                                                 if (bits[j])
                                                     x = x + io[2 + j];
                                             sum = sum + lane[l] * x;
                                         }
                                         pub = pub + cols[a] * sum;
                                     }
                                     return pub;
                                 }, spliff::StreamedRelation::V8::SharedRows);
    rel.descriptor.row_l1_squared_sum = norms.sum_squares;
    int first = 0;
    for (auto links : {&wb.active_even_links, &wb.active_odd_links}) {
        if (!links->empty()) {
            vector<int> rows(wb.link_man_rows);
            std::iota(rows.begin(), rows.end(), first);
            int port = rel.bus.port(std::move(rows));
            for (int c : *links)
                rel.bus.link(port, c, port, c + 1);
        }
        first += wb.link_man_rows;
    }
    return rel;
}
} // namespace aggregate
