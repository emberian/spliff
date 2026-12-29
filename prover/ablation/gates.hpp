#pragma once
#include "leaf.hpp"

// For a weighted round send h(0), h(1), [X^2] h. The cubic is
// eq(tau_<i,r_<i) eq(tau_i,X) h(X). The high-axis eq is inside h.
// Use the same encoding with the first two factors set to 1 for Fast.
static F edge(F t, F x) {
    return (ONE - t) * (ONE - x) + t * x;
}
static F bitpoly(F x) {
    return x * (x - ONE);
}
static Round terms(F x, F y) {
    return {bitpoly(x), bitpoly(y), (x - y) * (x - y)};
}
static Round operator+(Round a, Round b) {
    return {a.at0 + b.at0, a.at1 + b.at1, a.leading + b.leading};
}
static Round operator*(Round a, F t) {
    return {a.at0 * t, a.at1 * t, a.leading * t};
}

struct Gate {
    Proof &p;
    Transcript &tr;
    F tau[30] = {}, r[30] = {}, claim = {}, prefix = ONE;
    int i = 0;
    Gate(Proof &p, Transcript &tr) : p(p), tr(tr) { tr.beginGate(p, tau); }
    bool consume(Round msg) {
        if (!msg.valid())
            return false;
        F sum = p.weighted() ? (ONE - tau[i]) * msg.at0 + tau[i] * msg.at1 : msg.at0 + msg.at1;
        if (prefix * sum != claim)
            return false;
        r[i] = tr.challenge(i, msg);
        if (p.weighted())
            prefix = prefix * edge(tau[i], r[i]);
        claim = prefix * msg.eval(r[i]);
        ++i;
        return true;
    }
    void submit(Round q) {
        p.rounds[i] = q;
        CHECK(consume(q));
    }
    F terminal(int d) const {
        auto a = eq(r + d, 8);
        F res = {};
        for (int c = 0; c < K; ++c)
            res = res + a[c] * p.columns[c];
        return res;
    }
    bool replay(int d) {
        for (auto msg : p.rounds)
            if (!consume(msg))
                return false;
        for (F x : p.columns)
            if (!x.valid())
                return false;
        return claim == prefix * bitpoly(terminal(d));
    }
    // Fast folds row bits 8..15 before bits 0..7 for contiguous 256-bit slices.
    void rowPoint(F *row, int d) const {
        for (int j = 0; j < d; j++)
            row[j] = (p.weighted() || j >= 16) ? r[j] : r[j ^ 8];
    }
};

// Check all 18 coordinates, with no random batching and no new challenge.
// U[c] = V~(r*,c) is fixed before Alpha. W' lives over the integers.
static bool tieColumns(const Dag &d, const Gate &g, const Fold &f, const PublicFold &io,
                       const Target &goal) {
    F r[22];
    g.rowPoint(r, d.bits);
    int low = std::countr_zero(unsigned(d.lanes));
    auto lane = eq(r, low), adj = adjoint(d, eq(r + low, d.bits - low));
    constexpr int block = 64;
    vector<Factors> parts((d.n + block - 1) / block);
    par(parts.size(), [&](int k) {
        Dot sum[T];
        for (int j = block * k; j < std::min(d.n, block * (k + 1)); ++j) {
            F a = adj[d.wbase + j];
            for (int x = 0; x < d.lanes; ++x) {
                F w = lane[x] * a;
                auto z = g.p.z.p + (j * d.lanes + x) * T;
                for (int t = 0; t < T; ++t)
                    sum[t].add(w, z[t]);
            }
        }
        for (int t = 0; t < T; ++t)
            parts[k][t] = sum[t].sum();
    });
    Dot pub[T];
    if (d.sim)
        for (int j = 0; j < d.inputs; ++j)
            for (int x = 0; x < d.lanes; ++x) {
                F w = lane[x] * adj[2 + j];
                for (int t = 0; t < T; ++t)
                    pub[t].add(w, io.v[(j * d.lanes + x) * T + t]);
            }
    for (int t = 0; t < T; ++t) {
        Dot lhs;
        for (int c = 0; c < K; ++c)
            lhs.add(g.p.columns[c], f.alpha[c * T + t]);
        pub[t].add(adj[1], goal.sigma[t]);
        F rhs = pub[t].sum();
        for (auto &part : parts)
            rhs = rhs + part[t];
        if (lhs.sum() != rhs)
            return false;
    }
    return true;
}
