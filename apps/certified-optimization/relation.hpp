#pragma once
#include "fixtures.hpp"

namespace opt {
// W is the committed binary vector, I the public binary vector, then a constant 1.
// V consists of W, the additional cone rows, and zeros for alignment.
// Equalities are separate integer rows, checked on every folded lane.
struct Shape {
    Kind kind;
    int lanes, words, prefix, used, n, inputs, m, rows, vm, bits;
    explicit Shape(Kind k) : kind(k) {
        lanes = k == Packing ? 256 : 64;
        words = lanes / 64;
        prefix = k == Auction ? 2048 : k == Flow ? 1024 : 0;
        used = k == Auction ? 64 * 66 : k == Flow ? 32 * 69 + 16 * 18 : 4 * E + 6 * N + 9;
        inputs = k == Auction ? 64 * 16 + 16 : k == Flow ? 32 * 16 + 16 * 22 : E + N;
        int align = 8192 / lanes;
        n = (used + align - 1) / align * align;
        int extra = k == Auction ? 64 * 49 : k == Flow ? 32 * 52 : 2 * E;
        rows = (n + extra + align - 1) / align * align;
        m = n * lanes;
        vm = rows * lanes;
        bits = std::bit_width(unsigned(vm - 1));
    }
    int count() const { return lanes * 256; }
    const char *name() const { return kind == Auction ? "auction" : kind == Flow ? "flow" : "ilp"; }
    int iosize() const { return inputs * words * 256; }
};
struct Term {
    int src, scale;
};
struct Row : vector<Term> {
    void word(int src, int width, int scale = 1) {
        for (int i = 0; i < width; i++)
            push_back({src + i, scale * (1 << i)});
    }
};
struct Dag : Shape {
    vector<Row> cone, linear;
    explicit Dag(Kind k) : Shape(k) {
        if (k == Packing)
            cg();
        else
            kkt();
        for (int i = used; i < n; i++)
            linear.push_back({{{i, 1}}});
        REQUIRE(n + int(cone.size()) <= rows);
        // Bound every partial sum, including on malformed openings.
        for (auto table : {&cone, &linear})
            for (auto &eq : *table) {
                int64_t l1 = 0;
                for (auto [j, c] : eq) {
                    REQUIRE(j >= 0 && j <= n + inputs);
                    l1 += std::abs(c);
                }
                REQUIRE(l1 <= (1LL << 25));
            }
    }
    void kkt() {
        bool flow = kind == Flow;
        int edges = flow ? 32 : 64, width = flow ? 19 : 16;
        int pi = prefix + (width + 18) * edges;
        vector<Row> balance(flow ? 16 : 1);
        for (int e = 0; e < edges; e++) {
            int x = n + 16 * e, cap = 32 * e, cost = cap + 16;
            int u = prefix + e * (width + 18), z = u + 16, plus = z + width, minus = plus + 1;
            // z = signed benefit + 2^width * minus.
            Row capacity, price;
            capacity.word(x, 16);
            capacity.word(u, 16);
            capacity.word(cap, 16, -1);
            price.word(z, width, -1);
            price.word(minus, 1, 1 << width);
            if (flow) {
                price.word(cost, 16, -1);
                price.word(pi + 18 * tail(e), 18, -1);
                price.word(pi + 18 * head(e), 18);
                balance[tail(e)].word(x, 16, -1);
                balance[head(e)].word(x, 16);
            } else {
                int side = e < 32 ? 1 : -1;
                price.word(cost, 16, side);
                price.word(n + 64 * 16, 16, -side);
                balance[0].word(x, 16, side);
            }
            linear.push_back(capacity);
            linear.push_back(price);
            cone.push_back({{{plus, 1}, {minus, 1}}});
            for (int b = 0; b < 16; b++) {
                cone.push_back({{{plus, 1}, {u + b, 1}}});
                cone.push_back({{{minus, 1}, {x + b, 1}}});
            }
            for (int b = 0; b < width; b++)
                cone.push_back({{{plus, 1}, {minus, 1}, {z + b, -1}}});
        }
        if (flow)
            for (int v = 0; v < 16; v++) {
                int b = n + 512 + 22 * v;
                balance[v].word(b, 21, -1);
                balance[v].word(b + 21, 1, 1 << 21);
            }
        linear.insert(linear.end(), balance.begin(), balance.end());
    }
    void cg() {
        int one = n + inputs;
        Row sums[N + 1], gap;
        for (int i = 0; i < N; i++)
            for (int j = i + 1; j < N; j++) {
                int e = pairId(i, j), disabled = n + e, u = 4 * e + 2;
                Row primal;
                primal.word(n + E + i, 1);
                primal.word(n + E + j, 1);
                primal.word(4 * e, 2);
                primal.word(one, 1, -1);
                primal.word(disabled, 1, -1);
                linear.push_back(primal);
                // No multiplier on the redundant RHS=2 inequality.
                for (int b = 0; b < 2; b++)
                    cone.push_back({{{disabled, 1}, {u + b, 1}}});
                for (int v : {i, j, N})
                    sums[v].word(u, 2);
            }
        for (int j = 0; j <= N; j++) {
            int q = 4 * E + 6 * j, width = j == N ? 7 : 4;
            sums[j].word(q, width, -4);
            sums[j].word(q + width, 2, -1);
            linear.push_back(sums[j]);
            if (j < N) {
                Row cover;
                cover.word(q, width);
                cover.word(one, 1, -1);
                linear.push_back(cover);
                gap.word(n + E + j, 1);
            } else
                gap.word(q, width, -1);
        }
        linear.push_back(gap);
    }
    template <class Get> bool check(Get get) const {
        auto eval = [&](const Row &r) {
            int64_t y = 0;
            for (auto [j, k] : r)
                y += int64_t(k) * get(j);
            return y;
        };
        for (int j = 0; j < n + inputs; j++)
            if (unsigned(get(j)) > 1)
                return false;
        if (get(n + inputs) != 1)
            return false;
        for (auto &r : cone)
            if (uint64_t(eval(r)) > 1)
                return false;
        for (auto &r : linear)
            if (eval(r))
                return false;
        return true;
    }
};
// Identical encoding for scalar tests and packed prover. A sink writes one
// unsigned word into either the committed or public bit planes.
template <class Sink> void orders(Sink &s, const Book &b) {
    for (int i = 0; i < 64; i++) {
        s.w(16, b.q[i]);
        s.w(16, b.p[i]);
    }
}
template <class Sink> void channels(Sink &s, const Network &a) {
    for (int e = 0; e < 32; e++) {
        s.w(16, a.cap[e]);
        s.w(16, a.cost[e]);
    }
}
template <class Sink> void regime(Sink &s, int width, int cap, int x, int benefit, bool cheat) {
    s.pub(16, x);
    s.w(16, cap - x);
    // For a dishonest marginal order/edge, choose the best possible
    // complementary regime and leave just the unavoidable price residual.
    if (cheat && x > 0 && x < cap)
        benefit = 0;
    s.w(width, benefit < 0 ? benefit + (1 << width) : benefit);
    s.w(1, benefit > 0);
    s.w(1, benefit < 0);
}
template <class Sink> void encodeTrade(Sink &s, const Book &b, const Trade &t, bool cheat = false) {
    for (int i = 0; i < 64; i++)
        regime(s, 16, b.q[i], t.x[i], (i < 32 ? 1 : -1) * (b.p[i] - t.price), cheat);
    s.pub(16, t.price);
}
template <class Sink> void encodeFlow(Sink &s, const Network &a, const Route &r, bool cheat = false) {
    for (int e = 0; e < 32; e++)
        regime(s, 19, a.cap[e], r.f[e], r.pi[head(e)] - r.pi[tail(e)] - a.cost[e], cheat);
    for (int v = 0; v < 16; v++) {
        s.w(18, r.pi[v]);
        int b = v == 0 ? -a.amount : v == 15 ? a.amount : 0;
        s.pub(22, unsigned(b) & ((1u << 22) - 1));
    }
}
template <class Sink> void encodeSet(Sink &s, const Graph &g, const Set &x, const Cut &c) {
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++) {
            int e = pairId(i, j), disabled = !(g.adj[i] >> j & 1);
            s.pub(1, disabled);
            s.w(2, 1 + disabled - int(x.mask >> i & 1) - int(x.mask >> j & 1));
            s.w(2, c.u[e]);
        }
    for (int i = 0; i <= N; i++) {
        s.w(i == N ? 7 : 4, c.q[i]);
        s.w(2, c.r[i]);
    }
    s.pub(N, x.mask);
}
struct Scalar {
    vector<int> data;
    int i = 0, j;
    explicit Scalar(const Shape &s) : data(s.n + s.inputs + 1), j(s.n) { data.back() = 1; }
    void put(int &pos, int width, unsigned x) {
        REQUIRE(x < (1u << width));
        for (int k = 0; k < width; k++)
            data.at(pos++) = x >> k & 1;
    }
    void w(int width, unsigned x) { put(i, width, x); }
    void pub(int width, unsigned x) { put(j, width, x); }
    bool valid(const Dag &d) const {
        REQUIRE(i == d.used && j == d.n + d.inputs);
        return d.check([&](int k) { return data[k]; });
    }
};
} // namespace opt
