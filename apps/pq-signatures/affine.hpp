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
    array<array<X, 32>, 8> macroSha256(const array<array<X, 32>, 8> &iv,
                                       const array<array<X, 32>, 16> &m_words,
                                       int out_words)
        requires requires(Engine &e, Affine &af) { e.onMacroSha256(af, iv, m_words, out_words); }
    {
        return this->onMacroSha256(*this, iv, m_words, out_words);
    }
    array<array<X, 32>, 8> macroBlake3(const array<array<X, 32>, 8> &cv,
                                       const array<array<X, 32>, 16> &m,
                                       const array<X, 32> &block_len,
                                       const array<X, 32> &flags,
                                       int out_words)
        requires requires(Engine &e, Affine &af) { e.onMacroBlake3(af, cv, m, block_len, flags, out_words); }
    {
        return this->onMacroBlake3(*this, cv, m, block_len, flags, out_words);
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

inline F scale_fp3_code(F x, u32 sc_code) {
    if (sc_code == 0) return x;
    return x.times(-(1 << (sc_code - 1)));
}

inline u64 scale_p61_code(u64 x, u32 sc_code) {
    if (x == 0 || sc_code == 0) return x;
    constexpr u64 P = spliff::PRIME61;
    if (sc_code == 1) return P - x;
    if (sc_code == 2) {
        u64 t = x + x;
        if (t >= P) t -= P;
        return t == 0 ? 0 : (P - t);
    }
    u128 t = u128(x) * 4ULL;
    u64 r = spliff::fp61_reduce(t);
    return r == 0 ? 0 : (P - r);
}

struct MacroKey {
    u8 kind = 0; // 0 = sha256 (768 in), 1 = blake3 (832 in)
    u8 out_words = 0;
    array<u8, 208> tags{}; // 2 bits per input (up to 832 inputs)

    bool operator==(const MacroKey &) const = default;
};

struct MacroKeyHash {
    size_t operator()(const MacroKey &k) const noexcept {
        u64 h = 14695981039346656037ULL;
        h = (h ^ k.kind) * 1099511628211ULL;
        h = (h ^ k.out_words) * 1099511628211ULL;
        const u64 *p = reinterpret_cast<const u64 *>(k.tags.data());
        for (size_t i = 0; i < sizeof(k.tags) / 8; ++i)
            h = (h ^ p[i]) * 1099511628211ULL;
        return size_t(h);
    }
};

struct MiniMacroCounter {
    using Value = u8;
    int n_rows = 0, n_w = 0;
    u8 oneWire() const { return 1; }
    u8 pub() {
        require(false, "unexpected pub inside macro");
        return 0;
    }
    u8 witness(bool row) {
        if (row) ++n_rows;
        ++n_w;
        return 2;
    }
    u8 linear(std::initializer_list<std::pair<u8, int>>, bool row) {
        if (row) ++n_rows;
        return 2;
    }
};

struct MacroShapeSummary {
    int n_rows = 0, n_w = 0;
    array<i8, 256> out_tag{};
};

template <class MiniAf>
inline array<array<typename MiniAf::X, 32>, 8> eval_macro_body_from_key(
    MiniAf &mini, const MacroKey &key, std::span<const typename MiniAf::X> lin) {
    using MX = typename MiniAf::X;
    if (key.kind == 0) {
        array<array<MX, 32>, 8> m_iv;
        array<array<MX, 32>, 16> m_blk;
        for (int w = 0; w < 8; ++w)
            std::copy_n(&lin[w * 32], 32, m_iv[w].data());
        for (int w = 0; w < 16; ++w)
            std::copy_n(&lin[(8 + w) * 32], 32, m_blk[w].data());
        return mini.sha256CompressBody(m_iv, m_blk, int(key.out_words));
    } else {
        array<array<MX, 32>, 8> m_cv;
        array<array<MX, 32>, 16> m_blk;
        array<MX, 32> m_len, m_fl;
        for (int w = 0; w < 8; ++w)
            std::copy_n(&lin[w * 32], 32, m_cv[w].data());
        for (int w = 0; w < 16; ++w)
            std::copy_n(&lin[(8 + w) * 32], 32, m_blk[w].data());
        std::copy_n(&lin[24 * 32], 32, m_len.data());
        std::copy_n(&lin[25 * 32], 32, m_fl.data());
        return mini.blake3CompressBody(m_cv, m_blk, m_len, m_fl, int(key.out_words));
    }
}

inline MacroShapeSummary count_macro_shape(const MacroKey &key) {
    const int n_in = (key.kind == 0) ? 768 : 832;
    Affine<MiniMacroCounter> mini;
    using MX = typename Affine<MiniMacroCounter>::X;
    array<MX, 832> loc_in{};
    for (int i = 0; i < n_in; ++i) {
        u8 t = (key.tags[i >> 2] >> ((i & 3) * 2)) & 3u;
        if (t == 0) loc_in[i] = mini.zeroVal();
        else if (t == 1) loc_in[i] = mini.oneVal();
        else loc_in[i] = {2, -1};
    }
    auto loc_out = eval_macro_body_from_key(mini, key, std::span<const MX>(loc_in.data(), n_in));
    MacroShapeSummary s;
    s.n_rows = mini.n_rows;
    s.n_w = mini.n_w;
    for (int w = 0; w < 8; ++w)
        for (int b = 0; b < 32; ++b)
            s.out_tag[w * 32 + b] = i8(loc_out[w][b].tag);
    return s;
}

// Reusable per-thread reverse builder & sweeper (`~1 MiB` per worker thread, ZERO 500-MiB cache!).
struct MiniMacroScratch {
    vector<u8> op_codes;
    vector<u32> op_edges;
    vector<F> adj;

    struct Builder {
        using Value = u32;
        u32 wires = 0;
        int n_rows = 0, n_w = 0;
        vector<u8> &op_codes;
        vector<u32> &op_edges;

        Builder(int n_in, vector<u8> &oc, vector<u32> &oe)
            : wires(u32(2 + n_in)), op_codes(oc), op_edges(oe) {
            op_codes.clear();
            op_edges.clear();
            if (op_codes.capacity() < 90000) op_codes.reserve(90000);
            if (op_edges.capacity() < 262144) op_edges.reserve(262144);
        }
        u32 oneWire() const { return 1; }
        u32 pub() {
            require(false, "unexpected pub inside macro");
            return 0;
        }
        u32 witness(bool row) {
            op_codes.push_back(row ? 16 : 0);
            if (row) ++n_rows;
            ++n_w;
            return wires++;
        }
        u32 linear(std::initializer_list<std::pair<u32, int>> src, bool row) {
            for (auto [i, d] : src)
                op_edges.push_back(i | (u32(d == 1 ? 0 : d == -1 ? 1 : d == -2 ? 2 : 3) << 30));
            op_codes.push_back(u8(src.size()) | (row ? 16 : 0));
            if (row) ++n_rows;
            return wires++;
        }
    };

    template <class OnWitness>
    void sweep_key_fp3(const MacroKey &key, int row_start, int expected_rows, int expected_w,
                       const vector<F> &low, const vector<F> &high, std::span<const F> dy,
                       F *dx_const1, F *dx_dyn_out, OnWitness &&on_witness) {
        const int n_in = (key.kind == 0) ? 768 : 832;
        const int loc_base = 2 + n_in;
        Affine<Builder> mini(n_in, op_codes, op_edges);
        using MX = typename Affine<Builder>::X;
        array<MX, 832> loc_in{};
        u16 dyn_slots[832];
        int n_din = 0;
        for (int i = 0; i < n_in; ++i) {
            u8 t = (key.tags[i >> 2] >> ((i & 3) * 2)) & 3u;
            if (t == 0) loc_in[i] = mini.zeroVal();
            else if (t == 1) loc_in[i] = mini.oneVal();
            else {
                loc_in[i] = {u32(2 + i), -1};
                dyn_slots[n_din++] = u16(i);
            }
        }
        auto loc_out = eval_macro_body_from_key(mini, key, std::span<const MX>(loc_in.data(), n_in));
        require(mini.n_rows == expected_rows && mini.n_w == expected_w, "macro replay dimensions");
        const int total_wires = int(mini.wires);
        if (int(adj.size()) < total_wires)
            adj.assign(total_wires, F::zero());
        else
            std::fill_n(adj.data(), total_wires, F::zero());

        const int n_dout = int(key.out_words) * 32;
        require(int(dy.size()) == n_dout, "macro dy count");
        for (int s = 0; s < n_dout; ++s) {
            u32 out_v = loc_out[s >> 5][s & 31].v;
            if (out_v != 0 && !(dy[s] == F::zero()))
                adj[out_v] = adj[out_v] + dy[s];
        }

        const size_t low_mask = low.size() - 1;
        const int low_shift = std::countr_zero(low.size());
        int r_cur = row_start + mini.n_rows;
        int w_cur = mini.n_w;
        size_t epos = op_edges.size();
        const int n_int = int(op_codes.size());

        for (int k = n_int - 1; k >= 0; --k) {
            u8 code = op_codes[k];
            F x = adj[loc_base + k];
            if (code & 16) {
                --r_cur;
                x = x + low[size_t(r_cur) & low_mask] * high[size_t(r_cur) >> low_shift];
            }
            int cnt = code & 15;
            if (cnt == 0) {
                --w_cur;
                on_witness(w_cur, x);
            } else {
                epos -= cnt;
                if (x == F::zero()) continue;
                for (int j = 0; j < cnt; ++j) {
                    u32 part = op_edges[epos + j];
                    u32 src = part & 0x3fffffffu;
                    adj[src] = adj[src] + scale_fp3_code(x, part >> 30);
                }
            }
        }
        require(r_cur == row_start && w_cur == 0 && epos == 0, "macro sweep cursor");
        if (dx_const1) *dx_const1 = adj[1];
        if (dx_dyn_out) {
            for (int i = 0; i < n_din; ++i)
                dx_dyn_out[i] = adj[2 + dyn_slots[i]];
        }
    }
};

// Direct stack-resident forward evaluator for Verifier (`px, py, u1` in one zero-tape pass!):
struct TripleFp3 {
    F px{}, py{}, u1{};
    TripleFp3 operator+(const TripleFp3 &o) const { return {px + o.px, py + o.py, u1 + o.u1}; }
    TripleFp3 operator-(const TripleFp3 &o) const { return {px - o.px, py - o.py, u1 - o.u1}; }
    TripleFp3 scale_code(u32 sc_code) const {
        if (sc_code == 0) return *this;
        if (sc_code == 1) return {F::zero() - px, F::zero() - py, F::zero() - u1};
        i64 f = -(1LL << (sc_code - 1));
        return {px.times(f), py.times(f), u1.times(f)};
    }
    TripleFp3 scale_int(int d) const {
        if (d == 1) return *this;
        if (d == -1) return {F::zero() - px, F::zero() - py, F::zero() - u1};
        return {px.times(d), py.times(d), u1.times(d)};
    }
};

struct BlockFactoredTripleAcc {
    const vector<F> &low;
    const vector<F> &high;
    size_t low_mask;
    int low_shift;
    int cur_hi = -1;
    TripleFp3 blk{}, tot{};

    BlockFactoredTripleAcc(const vector<F> &lo, const vector<F> &hi)
        : low(lo), high(hi), low_mask(lo.size() - 1), low_shift(std::countr_zero(lo.size())) {}

    inline void flush() {
        if (cur_hi >= 0) {
            F h = high[cur_hi];
            tot.px = tot.px + blk.px * h;
            tot.py = tot.py + blk.py * h;
            tot.u1 = tot.u1 + blk.u1 * h;
            blk = {};
            cur_hi = -1;
        }
    }
    inline void add(int r_idx, const TripleFp3 &v) {
        int hi = int(size_t(r_idx) >> low_shift);
        if (hi != cur_hi) {
            flush();
            cur_hi = hi;
        }
        F l = low[size_t(r_idx) & low_mask];
        blk.px = blk.px + v.px * l;
        blk.py = blk.py + v.py * l;
        blk.u1 = blk.u1 + v.u1 * l;
    }
    inline TripleFp3 finish() {
        flush();
        return tot;
    }
};

struct MiniForwardTripleEngine {
    using Value = TripleFp3;
    TripleFp3 one_val{};
    int r_cur = 0, w_cur = 0;
    const spliff::WitnessMleWeights &wmle;
    BlockFactoredTripleAcc acc;

    MiniForwardTripleEngine(TripleFp3 one_v, int r0, int w0,
                            const vector<F> &lo, const vector<F> &hi,
                            const spliff::WitnessMleWeights &wm)
        : one_val(one_v), r_cur(r0), w_cur(w0), wmle(wm), acc(lo, hi) {}

    TripleFp3 oneWire() const { return one_val; }
    TripleFp3 pub() {
        require(false, "unexpected pub inside macro");
        return {};
    }
    TripleFp3 witness(bool row) {
        TripleFp3 val{F::zero(), F::zero(), wmle(w_cur++)};
        if (row) acc.add(r_cur++, val);
        return val;
    }
    TripleFp3 linear(std::initializer_list<std::pair<TripleFp3, int>> src, bool row) {
        TripleFp3 val{};
        for (const auto &[v, d] : src)
            val = val + v.scale_int(d);
        if (row) acc.add(r_cur++, val);
        return val;
    }
};

struct OuterOp {
    u32 dst = 0;
    u32 edge_off = 0;
    u32 r_idx = 0;
    u32 w_idx = 0;
    u32 macros_before = 0;
    u8 code = 0;
};

struct MacroCallSpec {
    MacroKey key;
    u16 level = 0;
    u16 n_dyn_out = 0;
    u32 out_w0 = 0;
    u32 outer_r_before = 0, outer_w_before = 0;
    int row_start = 0, w_start = 0;
    int n_rows = 0, n_w = 0;
    vector<u32> dyn_in_wires;
    vector<F> dy;
};

struct OuterLevelBucket {
    vector<OuterOp> ops;
    vector<u32> edges;
    vector<int> call_ids;
};

struct OuterSkeleton {
    int total_outer_wires = 0, pub_base = 0;
    int outer_r_cnt = 0, outer_w_cnt = 0;
    vector<OuterLevelBucket> levels;
    vector<MacroCallSpec> calls;

    struct Recorder {
        using Value = u32;
        OuterSkeleton &sk;
        vector<u16> wire_lvl;
        int next_pub = 2;

        Recorder(OuterSkeleton &s, int pub_bits) : sk(s), wire_lvl(pub_bits + 2, 0) {
            sk.pub_base = pub_bits + 2;
            sk.total_outer_wires = pub_bits + 2;
            sk.levels.resize(1);
            sk.calls.reserve(600);
            wire_lvl.reserve(1 << 21);
        }
        void ensure_level(int lvl) {
            if (int(sk.levels.size()) <= lvl)
                sk.levels.resize(lvl + 1);
        }
        u32 oneWire() const { return 1; }
        u32 pub() { return u32(next_pub++); }
        u32 witness(bool row) {
            u32 dst = u32(sk.total_outer_wires++);
            wire_lvl.push_back(0);
            OuterOp op;
            op.dst = dst;
            op.code = row ? 16u : 0u;
            op.w_idx = u32(sk.outer_w_cnt++);
            if (row) op.r_idx = u32(sk.outer_r_cnt++);
            op.macros_before = u32(sk.calls.size());
            sk.levels[0].ops.push_back(op);
            return dst;
        }
        u32 linear(std::initializer_list<std::pair<u32, int>> src, bool row) {
            int lvl = 0;
            for (auto [i, d] : src) {
                (void)d;
                lvl = std::max(lvl, int(wire_lvl[i]));
            }
            ensure_level(lvl);
            auto &bkt = sk.levels[lvl];
            u32 dst = u32(sk.total_outer_wires++);
            wire_lvl.push_back(u16(lvl));
            OuterOp op;
            op.dst = dst;
            op.edge_off = u32(bkt.edges.size());
            op.code = u8(src.size()) | (row ? 16u : 0u);
            if (row) op.r_idx = u32(sk.outer_r_cnt++);
            op.macros_before = u32(sk.calls.size());
            for (auto [i, d] : src)
                bkt.edges.push_back(i | (u32(d == 1 ? 0 : d == -1 ? 1 : d == -2 ? 2 : 3) << 30));
            bkt.ops.push_back(op);
            return dst;
        }

        template <class Af>
        array<array<typename Af::X, 32>, 8> record_macro(
            u8 kind, int out_words, std::span<const typename Af::X> flat_in) {
            using X = typename Af::X;
            const int n_in = int(flat_in.size());
            MacroKey key;
            key.kind = kind;
            key.out_words = u8(out_words);
            vector<u32> dyn_in;
            dyn_in.reserve(n_in);
            int lvl = 0;
            for (int i = 0; i < n_in; ++i) {
                u8 t = (flat_in[i].tag == 0) ? 0u : (flat_in[i].tag == 1) ? 1u : 2u;
                key.tags[i >> 2] |= u8(t << ((i & 3) * 2));
                if (t == 2u) {
                    u32 w = flat_in[i].v;
                    dyn_in.push_back(w);
                    lvl = std::max(lvl, int(wire_lvl[w]));
                }
            }
            array<array<X, 32>, 8> res{};
            if (dyn_in.empty()) {
                auto sh = count_macro_shape(key);
                require(sh.n_rows == 0 && sh.n_w == 0, "constant macro rows");
                for (int w = 0; w < 8; ++w)
                    for (int b = 0; b < 32; ++b) {
                        i8 tg = sh.out_tag[w * 32 + b];
                        if (tg == 1) res[w][b] = {oneWire(), 1};
                        else res[w][b] = {};
                    }
                return res;
            }
            ensure_level(lvl + 1);
            int cid = int(sk.calls.size());
            sk.levels[lvl].call_ids.push_back(cid);
            u16 n_dout = u16(out_words * 32);
            u32 out_w0 = u32(sk.total_outer_wires);
            sk.total_outer_wires += n_dout;
            wire_lvl.insert(wire_lvl.end(), n_dout, u16(lvl + 1));

            MacroCallSpec mc;
            mc.key = key;
            mc.level = u16(lvl);
            mc.n_dyn_out = n_dout;
            mc.out_w0 = out_w0;
            mc.outer_r_before = u32(sk.outer_r_cnt);
            mc.outer_w_before = u32(sk.outer_w_cnt);
            mc.dyn_in_wires = std::move(dyn_in);
            sk.calls.push_back(std::move(mc));

            for (int w = 0; w < out_words; ++w)
                for (int b = 0; b < 32; ++b)
                    res[w][b] = {out_w0 + u32(w * 32 + b), -1};
            return res;
        }

        template <class Af>
        array<array<typename Af::X, 32>, 8> onMacroSha256(
            Af &, const array<array<typename Af::X, 32>, 8> &iv,
            const array<array<typename Af::X, 32>, 16> &m_words, int out_words) {
            using X = typename Af::X;
            array<X, 768> flat;
            for (int w = 0; w < 8; ++w)
                std::copy_n(iv[w].data(), 32, &flat[w * 32]);
            for (int w = 0; w < 16; ++w)
                std::copy_n(m_words[w].data(), 32, &flat[(8 + w) * 32]);
            return record_macro<Af>(0, out_words, flat);
        }

        template <class Af>
        array<array<typename Af::X, 32>, 8> onMacroBlake3(
            Af &, const array<array<typename Af::X, 32>, 8> &cv,
            const array<array<typename Af::X, 32>, 16> &m_words,
            const array<typename Af::X, 32> &block_len,
            const array<typename Af::X, 32> &flags, int out_words) {
            using X = typename Af::X;
            array<X, 832> flat;
            for (int w = 0; w < 8; ++w)
                std::copy_n(cv[w].data(), 32, &flat[w * 32]);
            for (int w = 0; w < 16; ++w)
                std::copy_n(m_words[w].data(), 32, &flat[(8 + w) * 32]);
            std::copy_n(block_len.data(), 32, &flat[24 * 32]);
            std::copy_n(flags.data(), 32, &flat[25 * 32]);
            return record_macro<Af>(1, out_words, flat);
        }
    };

    void build(const WorkloadBatch &wb, const CompiledDag &dag) {
        {
            Affine<Recorder> rec(*this, dag.pub_bits);
            rec.run(wb);
            require(rec.next_pub == pub_base, "macro public count");
        }
        const int M = int(calls.size());
        vector<MacroKey> uniq_keys;
        uniq_keys.reserve(M);
        std::unordered_map<MacroKey, int, MacroKeyHash> kmap;
        vector<int> call_kid(M, 0);
        for (int ci = 0; ci < M; ++ci) {
            auto [it, ins] = kmap.emplace(calls[ci].key, int(uniq_keys.size()));
            if (ins) uniq_keys.push_back(calls[ci].key);
            call_kid[ci] = it->second;
        }
        const int U = int(uniq_keys.size());
        vector<MacroShapeSummary> shapes(U);
        spliff::par_for(U, [&](int ui) {
            shapes[ui] = count_macro_shape(uniq_keys[ui]);
            int n_dout = int(uniq_keys[ui].out_words) * 32;
            for (int j = 0; j < n_dout; ++j)
                require(shapes[ui].out_tag[j] == -1, "unexpected constant active macro output");
            for (int j = n_dout; j < 256; ++j)
                require(shapes[ui].out_tag[j] == 0, "unexpected nonzero inactive macro output");
        });

        vector<u32> mr_pref(M + 1, 0), mw_pref(M + 1, 0);
        for (int ci = 0; ci < M; ++ci) {
            const auto &sh = shapes[call_kid[ci]];
            calls[ci].n_rows = sh.n_rows;
            calls[ci].n_w = sh.n_w;
            calls[ci].row_start = int(calls[ci].outer_r_before + mr_pref[ci]);
            calls[ci].w_start = int(calls[ci].outer_w_before + mw_pref[ci]);
            mr_pref[ci + 1] = mr_pref[ci] + u32(sh.n_rows);
            mw_pref[ci + 1] = mw_pref[ci] + u32(sh.n_w);
        }
        require(int(outer_r_cnt + mr_pref[M]) == dag.n &&
                    int(outer_w_cnt + mw_pref[M]) == dag.nw,
                "outer skeleton dimension mismatch");

        for (auto &bkt : levels)
            for (auto &op : bkt.ops) {
                if (op.code & 16u) op.r_idx += mr_pref[op.macros_before];
                if ((op.code & 15u) == 0u) op.w_idx += mw_pref[op.macros_before];
            }
    }
};

struct OuterWitnessSeg {
    int global_w_start = 0;
    int outer_idx_start = 0;
    int count = 0;
};

// Zero-Tape Level-Parallel Forward Verifier Evaluator (`< 4 ms` & `< 12 MiB` on `14.7M`-row SLH-DSA!):
inline spliff::StreamedVerifierClaims eval_pq_verifier_claims_forward(
    const WorkloadBatch &wb, const CompiledDag &dag, const spliff::WorkloadShape &s,
    std::span<const F> r_s1, std::span<const F> r_in, std::span<const F> r_blk,
    F scale_data1, const spliff::Int8Folder &folder,
    const vector<F> &mix_a, const vector<F> &mix_d) {

    const int lbits = std::bit_width(unsigned(s.lanes - 1));
    vector<F> eq_lane = build_eq_fp3(r_s1.first(lbits));
    eq_lane.resize(s.lanes);
    auto gates = r_s1.subspan(lbits);
    auto low = build_eq_fp3(gates.first(gates.size() / 2));
    auto high = build_eq_fp3(gates.subspan(gates.size() / 2));

    F lane_sum{};
    for (F x : eq_lane) lane_sum = lane_sum + x;
    spliff::StreamedVerifierClaims out;
    out.active_gate_sum = lane_sum * spliff::sum_active_eq_prefix(s.n, low, high);

    vector<Pair> cols(s.K);
    for (int c = 0; c < s.K; ++c)
        for (int t = 0; t < s.T; ++t)
            cols[c] = cols[c] + Pair{mix_a[t], mix_d[t]} * F::from(folder.alpha[c * s.T + t]);

    OuterSkeleton sk;
    sk.build(wb, dag);

    vector<TripleFp3> wval(sk.total_outer_wires);
    for (int a = 0; a < s.K; ++a)
        for (int l = 0; l < s.lanes; ++l) {
            Pair wt = cols[a] * eq_lane[l];
            wval[1].px = wval[1].px + wt.x;
            wval[1].py = wval[1].py + wt.y;
            const auto &bits = wb.inst_pub_bits[a * s.lanes + l];
            for (int j = 0; j < dag.pub_bits; ++j)
                if (bits[j]) {
                    wval[2 + j].px = wval[2 + j].px + wt.x;
                    wval[2 + j].py = wval[2 + j].py + wt.y;
                }
        }

    spliff::WitnessMleWeights wmle(s.lanes, s.m, eq_lane, r_in, r_blk, scale_data1);
    const TripleFp3 one_v = wval[1];
    TripleFp3 total_dot{};

    for (size_t lvl = 0; lvl < sk.levels.size(); ++lvl) {
        const auto &bkt = sk.levels[lvl];
        if (!bkt.ops.empty()) {
            const int n_ops = int(bkt.ops.size());
            // Outer ops at level `lvl` can only depend on earlier ops in `bkt.ops` or levels `< lvl`:
            BlockFactoredTripleAcc lacc(low, high);
            for (int oi = 0; oi < n_ops; ++oi) {
                const auto &op = bkt.ops[oi];
                int cnt = op.code & 15;
                TripleFp3 v{};
                if (cnt == 0) {
                    v.u1 = wmle(int(op.w_idx));
                } else {
                    const u32 *ep = bkt.edges.data() + op.edge_off;
                    for (int j = 0; j < cnt; ++j) {
                        u32 part = ep[j];
                        v = v + wval[part & 0x3fffffffu].scale_code(part >> 30);
                    }
                }
                wval[op.dst] = v;
                if (op.code & 16u)
                    lacc.add(int(op.r_idx), v);
            }
            total_dot = total_dot + lacc.finish();
        }
        if (!bkt.call_ids.empty()) {
            const int nc = int(bkt.call_ids.size());
            vector<TripleFp3> c_dots(nc);
            spliff::par_for(nc, [&](int idx) {
                const auto &mc = sk.calls[bkt.call_ids[idx]];
                const int n_in = (mc.key.kind == 0) ? 768 : 832;
                Affine<MiniForwardTripleEngine> mini(one_v, mc.row_start, mc.w_start, low, high, wmle);
                using MX = typename Affine<MiniForwardTripleEngine>::X;
                array<MX, 832> loc_in{};
                int di = 0;
                for (int i = 0; i < n_in; ++i) {
                    u8 t = (mc.key.tags[i >> 2] >> ((i & 3) * 2)) & 3u;
                    if (t == 0) loc_in[i] = mini.zeroVal();
                    else if (t == 1) loc_in[i] = mini.oneVal();
                    else loc_in[i] = {wval[mc.dyn_in_wires[di++]], -1};
                }
                require(di == int(mc.dyn_in_wires.size()), "forward macro input count");
                auto loc_out = eval_macro_body_from_key(mini, mc.key, std::span<const MX>(loc_in.data(), n_in));
                require(mini.r_cur == mc.row_start + mc.n_rows &&
                            mini.w_cur == mc.w_start + mc.n_w,
                        "forward macro cursor");
                for (int w = 0; w < int(mc.key.out_words); ++w)
                    for (int b = 0; b < 32; ++b)
                        wval[mc.out_w0 + u32(w * 32 + b)] = loc_out[w][b].v;
                c_dots[idx] = mini.acc.finish();
            });
            for (const auto &d : c_dots)
                total_dot = total_dot + d;
        }
    }

    out.pub_terms = {total_dot.px, total_dot.py};
    out.u1_mle = total_dot.u1;
    return out;
}

// Low-RAM Level-Parallel Reverse Adjoint for Prover (`0 B` stored templates!):
struct PreparedMacroAdjoint {
    int dag_n = 0, dag_nw = 0;
    vector<F> low, high;
    vector<F> pub_io;
    vector<MacroCallSpec> calls;
    vector<F> outer_w_vals;
    vector<OuterWitnessSeg> outer_segs;

    void prepare(const WorkloadBatch &wb, const CompiledDag &dag, std::span<const F> r_gate) {
        dag_n = dag.n;
        dag_nw = dag.nw;
        low = build_eq_fp3(r_gate.first(r_gate.size() / 2));
        high = build_eq_fp3(r_gate.subspan(r_gate.size() / 2));

        OuterSkeleton sk;
        sk.build(wb, dag);

        vector<F> oadj(sk.total_outer_wires, F::zero());
        vector<std::pair<int, F>> raw_ow;
        raw_ow.reserve(sk.outer_w_cnt);

        const size_t low_mask = low.size() - 1;
        const int low_shift = std::countr_zero(low.size());
        const int nt = std::max(1, std::min(12, spliff::g_max_threads));
        vector<MiniMacroScratch> scratches(nt);

        for (int lvl = int(sk.levels.size()) - 1; lvl >= 0; --lvl) {
            const auto &bkt = sk.levels[lvl];
            if (!bkt.call_ids.empty()) {
                const int nc = int(bkt.call_ids.size());
                vector<F> dc1_list(nc, F::zero());
                vector<vector<F>> din_list(nc);
                for (int idx = 0; idx < nc; ++idx) {
                    auto &mc = sk.calls[bkt.call_ids[idx]];
                    mc.dy.resize(mc.n_dyn_out);
                    for (int s = 0; s < int(mc.n_dyn_out); ++s)
                        mc.dy[s] = oadj[mc.out_w0 + u32(s)];
                    din_list[idx].assign(mc.dyn_in_wires.size(), F::zero());
                }
                int workers = std::min(nt, nc);
                spliff::par_for(workers, [&](int tid) {
                    auto &scr = scratches[tid];
                    for (int idx = nc * tid / workers; idx < nc * (tid + 1) / workers; ++idx) {
                        const auto &mc = sk.calls[bkt.call_ids[idx]];
                        scr.sweep_key_fp3(mc.key, mc.row_start, mc.n_rows, mc.n_w,
                                          low, high, mc.dy, &dc1_list[idx],
                                          din_list[idx].data(), [](int, F) {});
                    }
                });
                for (int idx = 0; idx < nc; ++idx) {
                    const auto &mc = sk.calls[bkt.call_ids[idx]];
                    oadj[1] = oadj[1] + dc1_list[idx];
                    for (size_t i = 0; i < mc.dyn_in_wires.size(); ++i) {
                        u32 iw = mc.dyn_in_wires[i];
                        oadj[iw] = oadj[iw] + din_list[idx][i];
                    }
                }
            }
            for (int oi = int(bkt.ops.size()) - 1; oi >= 0; --oi) {
                const auto &op = bkt.ops[oi];
                F x = oadj[op.dst];
                if (op.code & 16u)
                    x = x + low[size_t(op.r_idx) & low_mask] * high[size_t(op.r_idx) >> low_shift];
                int cnt = op.code & 15;
                if (cnt == 0) {
                    raw_ow.push_back({int(op.w_idx), x});
                } else {
                    if (x == F::zero()) continue;
                    const u32 *ep = bkt.edges.data() + op.edge_off;
                    for (int j = 0; j < cnt; ++j) {
                        u32 part = ep[j];
                        u32 src = part & 0x3fffffffu;
                        oadj[src] = oadj[src] + scale_fp3_code(x, part >> 30);
                    }
                }
            }
        }

        pub_io.assign(oadj.begin(), oadj.begin() + sk.pub_base);
        vector<F>().swap(oadj);

        std::sort(raw_ow.begin(), raw_ow.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        outer_w_vals.resize(raw_ow.size());
        for (size_t i = 0; i < raw_ow.size(); ++i) {
            int gw = raw_ow[i].first;
            outer_w_vals[i] = raw_ow[i].second;
            if (!outer_segs.empty() &&
                outer_segs.back().global_w_start + outer_segs.back().count == gw) {
                outer_segs.back().count += 1;
            } else {
                outer_segs.push_back({gw, int(i), 1});
            }
        }
        calls = std::move(sk.calls);
        std::sort(calls.begin(), calls.end(),
                  [](const MacroCallSpec &a, const MacroCallSpec &b) { return a.w_start < b.w_start; });
    }

    void materialize_all(spliff::ScratchTable<F> &out) const {
        for (const auto &seg : outer_segs)
            for (int i = 0; i < seg.count; ++i)
                out[seg.global_w_start + i] = outer_w_vals[seg.outer_idx_start + i];
        const int M = int(calls.size());
        const int nt = std::max(1, std::min(12, spliff::g_max_threads));
        spliff::par_for(nt, [&](int tid) {
            MiniMacroScratch scr;
            for (int ci = M * tid / nt; ci < M * (tid + 1) / nt; ++ci) {
                const auto &mc = calls[ci];
                scr.sweep_key_fp3(mc.key, mc.row_start, mc.n_rows, mc.n_w, low, high,
                                  mc.dy, nullptr, nullptr,
                                  [&](int loc_w, F val) { out[mc.w_start + loc_w] = val; });
            }
        });
    }

    void fill_block(int b, int lanes, int m_rows, const vector<F> &eq_lane,
                    F scale, std::span<F> out65536) const {
        std::fill(out65536.begin(), out65536.end(), F::zero());
        int row_lo = b * 65536;
        int row_hi = std::min({m_rows, (b + 1) * 65536, dag_nw * lanes});
        if (row_lo >= row_hi) return;
        int w_lo = row_lo / lanes, w_hi = (row_hi - 1) / lanes + 1;
        vector<F> sc_lane(lanes);
        for (int l = 0; l < lanes; ++l) sc_lane[l] = scale * eq_lane[l];

        auto scatter_w = [&](int gw, F val) {
            if (val == F::zero()) return;
            int r0 = gw * lanes;
            int l0 = std::max(0, row_lo - r0);
            int l1 = std::min(lanes, row_hi - r0);
            for (int l = l0; l < l1; ++l)
                out65536[r0 + l - row_lo] = val * sc_lane[l];
        };

        auto it_s = std::lower_bound(outer_segs.begin(), outer_segs.end(), w_lo,
                                     [](const OuterWitnessSeg &s, int w) {
                                         return s.global_w_start + s.count <= w;
                                     });
        for (; it_s != outer_segs.end() && it_s->global_w_start < w_hi; ++it_s) {
            int g0 = std::max(w_lo, it_s->global_w_start);
            int g1 = std::min(w_hi, it_s->global_w_start + it_s->count);
            for (int gw = g0; gw < g1; ++gw)
                scatter_w(gw, outer_w_vals[it_s->outer_idx_start + (gw - it_s->global_w_start)]);
        }

        auto it_c = std::lower_bound(calls.begin(), calls.end(), w_lo,
                                     [](const MacroCallSpec &c, int w) {
                                         return c.w_start + c.n_w <= w;
                                     });
        static thread_local MiniMacroScratch tl_scr;
        for (; it_c != calls.end() && it_c->w_start < w_hi; ++it_c) {
            const auto &mc = *it_c;
            tl_scr.sweep_key_fp3(mc.key, mc.row_start, mc.n_rows, mc.n_w, low, high,
                                 mc.dy, nullptr, nullptr,
                                 [&](int loc_w, F val) {
                                     int gw = mc.w_start + loc_w;
                                     if (gw >= w_lo && gw < w_hi) scatter_w(gw, val);
                                 });
        }
    }

    F eval_mle(int lanes, int m_rows, const vector<F> &eq_lane,
               std::span<const F> r_in, std::span<const F> r_blk, F scale) const {
        spliff::WitnessMleWeights wmle(lanes, m_rows, eq_lane, r_in, r_blk, scale);
        const int nt = std::max(1, std::min(12, spliff::g_max_threads));
        vector<F> parts(nt, F::zero());
        const int n_seg = int(outer_segs.size());
        spliff::par_for(nt, [&](int tid) {
            F loc = F::zero();
            for (int si = n_seg * tid / nt; si < n_seg * (tid + 1) / nt; ++si) {
                const auto &seg = outer_segs[si];
                for (int i = 0; i < seg.count; ++i) {
                    F v = outer_w_vals[seg.outer_idx_start + i];
                    if (!(v == F::zero()))
                        loc = loc + v * wmle(seg.global_w_start + i);
                }
            }
            parts[tid] = loc;
        });

        const int M = int(calls.size());
        vector<F> cparts(nt, F::zero());
        spliff::par_for(nt, [&](int tid) {
            MiniMacroScratch scr;
            F loc = F::zero();
            for (int ci = M * tid / nt; ci < M * (tid + 1) / nt; ++ci) {
                const auto &mc = calls[ci];
                scr.sweep_key_fp3(mc.key, mc.row_start, mc.n_rows, mc.n_w, low, high,
                                  mc.dy, nullptr, nullptr,
                                  [&](int loc_w, F val) {
                                      if (!(val == F::zero()))
                                          loc = loc + val * wmle(mc.w_start + loc_w);
                                  });
            }
            cparts[tid] = loc;
        });

        F total = F::zero();
        for (int t = 0; t < nt; ++t) total = total + parts[t] + cparts[t];
        return total;
    }
};

inline Pair compute_pq_public_terms(const WorkloadBatch &wb, const CompiledDag &dag,
                                    const vector<F> &io, std::span<const F> lane,
                                    const vector<Pair> &cols) {
    Pair pub{};
    for (int a = 0; a < wb.cfg.K; ++a) {
        F sum{};
        for (int l = 0; l < wb.lanes_per_col; ++l) {
            const auto &bits = wb.inst_pub_bits[a * wb.lanes_per_col + l];
            F x = io[1];
            for (int j = 0; j < dag.pub_bits; ++j)
                if (bits[j])
                    x = x + io[2 + j];
            sum = sum + lane[l] * x;
        }
        pub = pub + cols[a] * sum;
    }
    return pub;
}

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
    spliff::StreamedRelation rel(
        wb.cfg.K, wb.lanes_per_col, dag.n, norms.peak, binding.digest(),
        [&wb, &dag](auto r, auto lane, const auto &cols, const Hash &, auto &adj) {
            PreparedMacroAdjoint prep;
            prep.prepare(wb, dag, r);
            prep.materialize_all(adj);
            return compute_pq_public_terms(wb, dag, prep.pub_io, lane, cols);
        },
        spliff::StreamedRelation::V8::SharedRows);

    const auto shape_copy = rel.shape;
    rel.verifier_claims = [&wb, &dag, shape_copy](std::span<const F> r_s1, std::span<const F> r_in,
                                                  std::span<const F> r_blk, F scale_data1,
                                                  const spliff::Int8Folder &folder,
                                                  const vector<F> &a, const vector<F> &d, const Hash &) {
        return eval_pq_verifier_claims_forward(wb, dag, shape_copy, r_s1, r_in, r_blk,
                                               scale_data1, folder, a, d);
    };
    rel.streamed_adjoint = [&wb, &dag, shape_copy](std::span<const F> r, const spliff::Int8Folder &folder,
                                                   const vector<F> &a, const vector<F> &d, const Hash &) {
        spliff::StreamedAdjointEval ev;
        const auto &s = shape_copy;
        int lbits = std::bit_width(unsigned(s.lanes - 1));
        ev.eq_lane = build_eq_fp3(r.first(lbits));
        ev.eq_lane.resize(s.lanes);
        auto gates = r.subspan(lbits);

        auto prep = std::make_shared<PreparedMacroAdjoint>();
        prep->prepare(wb, dag, gates);

        F lane_sum{};
        for (F x : ev.eq_lane) lane_sum = lane_sum + x;
        ev.active_gate_sum = lane_sum * spliff::sum_active_eq_prefix(s.n, prep->low, prep->high);

        vector<Pair> cols(s.K);
        for (int c = 0; c < s.K; ++c)
            for (int t = 0; t < s.T; ++t)
                cols[c] = cols[c] + Pair{a[t], d[t]} * F::from(folder.alpha[c * s.T + t]);
        ev.pub_terms = compute_pq_public_terms(wb, dag, prep->pub_io, ev.eq_lane, cols);

        const int lanes = s.lanes, m_rows = s.m;
        const vector<F> eq_l = ev.eq_lane;
        ev.fill_block = [prep, lanes, m_rows, eq_l](int b, F scale, std::span<F> out65536) {
            prep->fill_block(b, lanes, m_rows, eq_l, scale, out65536);
        };
        ev.eval_mle = [prep, lanes, m_rows, eq_l](std::span<const F> r_in, std::span<const F> r_blk, F scale) {
            return prep->eval_mle(lanes, m_rows, eq_l, r_in, r_blk, scale);
        };
        return ev;
    };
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
