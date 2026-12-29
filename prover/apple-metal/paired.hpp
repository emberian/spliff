#pragma once
#include "../libspliff/include/spliff/stage1.hpp"
#include <limits>

namespace paired {
using namespace spliff;
using F = Fp3;
using Pair = PairFp3;
using Round = RoundFp3;
using Digest = array<u8, 32>;
using std::span;
constexpr int H = 65536, R = 256;
// Every root, hop and terminal key has rankOuter rows, and the first
// key rankFirst. The README gives the short-vector estimates behind both.
constexpr int rankOuter = 18, rankFirst = 20;
constexpr size_t wireLimit = 300000;
enum class Method : u8 { Fast = 'B', Gram = 'C' };

inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline string hex(const Digest &d) {
    string s;
    for (u8 x : d) {
        s += "0123456789abcdef"[x >> 4];
        s += "0123456789abcdef"[x & 15];
    }
    return s;
}
struct Shape {
    const ConeDesc &dag;
    int K, N, lanes, T, rank, m, blocks, rows, bits, colbits, io;
    explicit Shape(const ConeDesc &d, int k, int n)
        : dag(d), K(k), N(n), lanes(n / k), T(k == 1024 ? 19 : 18), rank(rankFirst),
          m(d.n * lanes), blocks((m + H - 1) / H), rows(blocks * H),
          bits(std::bit_width(unsigned(m - 1))), colbits(std::countr_zero(unsigned(K))),
          io(d.inputs + d.outputs) {}
    int count() const { return blocks * K; }
    int rounds(Method a) const { return bits + (a == Method::Fast ? colbits : 0); }
};

} // namespace paired
#include "statement.hpp"
namespace paired {
struct Transcript {
    Hash h{"spliff/paired/private-cone/v2"};
    Hash draw(const char *tag) const {
        Hash x(tag);
        x.put(h.digest());
        return x;
    }
    void statement(const Instance &in, Method method, const auto &parameters) {
        const auto &s = in.s;
        h.put(s.dag.cone_sha256);
        h.put(method);
        for (int v : {s.K,
                      s.N,
                      s.lanes,
                      s.T,
                      s.rank,
                      s.m,
                      s.blocks,
                      s.rows,
                      s.bits,
                      s.colbits,
                      s.io,
                      int(s.dag.n),
                      int(s.dag.inputs),
                      int(s.dag.outputs),
                      int(s.dag.ties),
                      H,
                      R,
                      256,
                      127,
                      5,
                      s.rounds(method)})
            h.put(v);
        h.put(PRIME61);
        h.put(parameters);
        bind_blob(h, in.pub.data(), in.pub.size());
    }
    Hash bindC(const auto &root) {
        h.bytes(root.data(), root.size() * sizeof(root[0]));
        return draw("spliff/paired/bin1/v1");
    }
    F challenge(int i, const Round &r) {
        h.put(i);
        h.put(r);
        return SampleFp3(draw("spliff/paired/sumcheck/v1")).field();
    }
};

inline Round add(Round a, Round b) { return {a.at0 + b.at0, a.at1 + b.at1, a.leading + b.leading}; }
inline Round products(Pair a, Pair b) { return {a.prod(), b.prod(), (b - a).prod()}; }
struct Dot {
    i128 a = 0, b = 0, c = 0;
    void add(F x, i64 k) {
        a += i128(x.a) * k;
        b += i128(x.b) * k;
        c += i128(x.c) * k;
    }
    F value() const { return {fp61_from_signed(a), fp61_from_signed(b), fp61_from_signed(c)}; }
};

struct Mix {
    vector<Pair> lambda;
    F gamma{};
    Mix(const Shape &s, Transcript &tr, Method arm) {
        if (arm == Method::Fast) {
            gamma = F::one();
            return;
        }
        SampleFp3 rng(tr.draw("spliff/paired/mix/v1"));
        for (int j = 0; j < s.T; ++j)
            lambda.push_back({rng.field(), rng.field()});
        gamma = rng.field();
    }
    vector<Pair> columns(const Shape &s, const i8 *alpha) const {
        vector<Pair> result(s.K);
        for (int c = 0; c < s.K; ++c) {
            Dot a, d;
            for (int j = 0; j < s.T; ++j) {
                a.add(lambda[j].x, alpha[c * s.T + j]);
                d.add(lambda[j].y, alpha[c * s.T + j]);
            }
            result[c] = {a.value(), d.value()};
        }
        return result;
    }
    F target(const Shape &s, const vector<Pair> &col, const u32 *gram) const {
        // (alpha a)^T G (alpha d) - gamma (alpha a)^T diag(G)
        vector<F> part(s.K);
        par_for(s.K, [&](int i) {
            Dot d;
            for (int j = 0; j < s.K; ++j)
                d.add(col[j].y, gram[i * s.K + j]);
            part[i] = col[i].x * (d.value() - gamma.times(gram[i * s.K + i]));
        });
        F result{};
        for (auto x : part)
            result = result + x;
        return result;
    }
};

// The high column bits in FastBool follow the row bits. The first eight
// coordinates come from the Hamming identity on groups of 256 columns.
constexpr int prefix = 8;
inline vector<Pair> fastWeights(const vector<F> &r, int rows, int high) {
    vector<F> col(r.begin(), r.begin() + prefix);
    if (high)
        col.insert(col.end(), r.begin() + prefix + rows, r.end());
    vector<Pair> out;
    for (F e : build_eq_fp3(col))
        out.push_back({e, e});
    return out;
}
inline Round hammingRound(const u32 *g, int K, const vector<F> &r) {
    int n = 1 << r.size(), step = 2 * n;
    auto w = build_eq_fp3(r);
    vector<Round> part(K / step);
    par_for(K / step, [&](int h) {
        Dot x, y, d;
        int off = h * step;
        for (int j = 0; j < step; ++j)
            for (int k = 0; k < j; ++k) {
                int a = off + j, b = off + k;
                i64 delta = i64(g[a * K + a]) + g[b * K + b] - 2LL * g[a * K + b];
                F t = w[j % n] * w[k % n];
                if (j < n)
                    x.add(t, -delta);
                if (k >= n)
                    y.add(t, -delta);
                d.add(t, (j < n) == (k < n) ? -delta : delta);
            }
        part[h] = {x.value(), y.value(), d.value()};
    });
    Round q{};
    for (auto p : part)
        q = add(q, p);
    return q;
}

// The decomposition of R into constants has one free sum. Move all
// constants to X_0 without changing R at any point.
inline void normalize(LibraMaskFp3 &mask) {
    for (int i = 1; i < mask.n_vars; ++i) {
        mask.coeffs[0][0] = mask.coeffs[0][0] + mask.coeffs[i][0];
        mask.coeffs[i][0] = {};
    }
}

struct Messages {
    F initial{}, claim{};
    vector<Round> rounds;
    vector<F> r;
    Transcript &tr;
    LibraMaskFp3 &mask;
    bool proving;
    Pair pads{}, shadow{};
    bool extra = false;
    Messages(Transcript &t, LibraMaskFp3 &m, bool p) : tr(t), mask(m), proving(p) {}
    void start(F target) {
        if (proving)
            initial = target + mask.hypercube_sum();
        tr.h.put(initial);
        claim = initial;
    }
    F submit(Round raw) {
        int i = int(r.size());
        // Two disjoint entries in the extra half of the cube. Their
        // product vanishes on Boolean inputs but contributes a cross
        // coefficient starting at round zero.
        if (proving && extra && i < mask.n_vars - 1) {
            if (!i)
                raw.leading = raw.leading - pads.prod();
            else
                raw = add(raw, products(shadow, {}));
        }
        if (proving)
            rounds.push_back(add(raw, mask.round_poly(i, r)));
        Round q = rounds.at(i);
        require(q.valid() && q.at0 + q.at1 == claim, "sumcheck endpoints");
        F u = tr.challenge(i, q);
        if (proving && extra && i < mask.n_vars - 1)
            shadow = i ? shadow * (F::one() - u) : Pair{pads.x * (F::one() - u), pads.y * u};
        r.push_back(u);
        claim = q.eval(u);
        return u;
    }
};
} // namespace paired
