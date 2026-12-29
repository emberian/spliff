#pragma once
#include "opening.hpp"
#include <functional>
namespace paired {
#ifdef SPLIFF_ENABLE_METAL
inline F linearRounds(const System &sys, const Data &x, Messages &sc) {
    int n = sys.q.size();
    SharedBuf<F> q(n, true), point(1, true);
    memcpy(q.p, sys.q.data(), n * sizeof(F));
    SharedBuf<Pair> a(n, true), b(ceildiv(n, 2), true);
    SharedBuf<Round> parts(ceildiv(n, 256), true);
    run("linear_first", parts.n, 1, {q.mtl, x.mtl, a.mtl, parts.mtl}, {u32(n)});
    auto src = &a, dst = &b;
    for (;;) {
        Round p{};
        for (int j = 0; j < ceildiv(n, 256); ++j)
            p = add(p, parts[j]);
        F r = sc.submit(p);
        if (n < 32768) {
            while (n > 2) {
                Round next{};
                for (int j = 0; j < n; j += 2) {
                    auto v = (*src)[j];
                    (*dst)[j / 2] = v + ((j + 1 < n ? (*src)[j + 1] : Pair{}) - v) * r;
                }
                std::swap(src, dst);
                n = ceildiv(n, 2);
                for (int j = 0; j < n; j += 2)
                    next = add(next, products((*src)[j], j + 1 < n ? (*src)[j + 1] : Pair{}));
                r = sc.submit(next);
            }
            return (*src)[0].x + ((*src)[1].x - (*src)[0].x) * r;
        }
        point[0] = r;
        run("linear_next", ceildiv(n, 512), 1, {src->mtl, dst->mtl, point.mtl, parts.mtl}, {u32(n)});
        n = ceildiv(n, 2);
        std::swap(src, dst);
    }
}
inline Values evaluations(const auto &data, bool packed, int cols, const Weights &row) {
    int n = row.size() / D;
    Matrix eq(3, n);
    par_for(n, [&](int i) {
        auto q = spectra(&row[i * D]);
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 32; ++k)
                eq.a[j * n + i][k] = q[j][k].bar();
    });
    return commit(eq, data, 0, cols, packed);
}
inline void reset(const auto &data, bool packed, const Fold &c, Section z, Data &out) {
    require(z.n % 128 == 0 && z.d == 2, "reset shape");
    run(packed ? "reset_bits" : "reset_digits", z.n / 128, 1, {data.mtl, c.c.mtl, out.mtl},
        {u32(z.n), u32(c.f.size()), u32(z.off)});
}
#endif

// q is the public linear form for the previous commitment/opening.
// Before taking a random combination of its equations, fix every
// column of x by T_j=A*x_j. Sumcheck then reduces <q,x> to one MLE.
// Commit E_j = sum_i adj(eq_row[i])*x_ji (all rotations) before c.
// The next vector carries T,E,mask and the short z=sum c_j*x_j.
// Its three checks are the roots, A*z=sum c_j*T_j and the evaluated
// row/column identity, including the previous round mask.
struct Hop {
    Layout layout;
    int m, l, dim;
    Matrix &a;
    Section t, lib;
    Root pre;
    Section e;
    Root post;
    Section z;
    explicit Hop(Keys &keys, int n, int height)
        : m(ceildiv(n, height)), l(height), dim(lg(n)), a(keys.get(rankOuter, l / D)),
          t(layout.take(m * rankOuter * D)), lib(layout.take(dim * 6)), pre(keys, layout, 0),
          e(layout.take(m * 3 * D)), post(keys, layout, e.off), z(layout.take(l, 2)) {}
};
struct Hom {
    Weights u;
    vector<FR> f;
    Hom(System &s, int h) : u(s.random(h * D)), f(h) {
        for (int j = 0; j < h; ++j)
            f[j] = spectra(u.data() + D * j);
    }
    void columns(System &s, Section t, span<const Ring> c) const {
        int h = f.size();
        if (s.point) {
            for (int i = 0; i < h; ++i) {
                auto d = s.point->dual(f[i]);
                for (int j = 0; j < int(c.size()); ++j)
                    s.point->value = s.point->value - s.point->scale(t, j * h + i) * Point::dot(c[j], d);
            }
            return;
        }
        par_for(c.size(), [&](int j) {
            for (int i = 0; i < h; ++i) {
                FR r{};
                mac(r, c[j], f[i], true);
                F a[D];
                decode(r, a);
                for (int k = 0; k < D; ++k)
                    s.add(t, (j * h + i) * D + k, F{} - a[k]);
            }
        });
    }
};
struct EvalTie {
    // E is stored as three base-field rings per column. Verify all
    // rotations with independent coefficients, and consume the constant
    // coefficient in the terminal scalar relation.
    array<FR, 3> eta;
    EvalTie(System &s, Section e, const Fold &c, const Weights &col) {
        for (int u = 0; u < 3; ++u) {
            auto a = s.random(D);
            eta[u] = spectra(a.data());
            if (s.point) {
                auto d = s.point->dual(eta[u]);
                for (int j = 0; j < int(c.f.size()); ++j) {
                    F v = basis(col[j], u) * s.point->lo[0] - Point::dot(c.f[j], d);
                    s.point->value = s.point->value + s.point->scale(e, 3 * j + u) * v;
                }
                continue;
            }
            for (int j = 0; j < int(c.f.size()); ++j) {
                FR t{};
                mac(t, c.f[j], eta[u], true);
                F v[D];
                decode(t, v);
                for (int k = 0; k < D; ++k) {
                    F wt = k ? F{} : basis(col[j], u);
                    s.add(e, (3 * j + u) * D + k, wt - v[k]);
                }
            }
        }
    }
    void folded(System &s, Section z, const Weights &row, const Matrix &a, const Hom &hom,
                const Projection *j = nullptr, const Hom *projection = nullptr,
                const Tie *tie = nullptr) const {
        if (s.point) {
            s.point->key(a, z, hom.f);
            if (j)
                s.point->project(*j, z, projection->f);
            s.point->row(z, eta, row, tie);
            return;
        }
        par_for(a.n, [&](int i) {
            FR r{};
            for (int k = 0; k < a.h; ++k)
                mac(r, a.at(k, i), hom.f[k], true);
            if (j)
                for (int k = 0; k < j->h; ++k)
                    mac(r, j->at(k, i), projection->f[k], true);
            auto w = spectra(&row[D * i]);
            for (int u = 0; u < 3; ++u)
                mac(r, w[u], eta[u]);
            F p[D];
            decode(r, p);
            for (int k = 0; k < D; ++k)
                s.add(z, D * i + k, p[k]);
        });
    }
};
using Equations = std::function<void(System &)>;
void terminal(Keys &, Wire &, Transcript &, Data &, int, const Equations &);
inline Data allocate(int n, int round) {
    if (!gpu)
        return {};
    int l = round == int(std::size(heights)) ? 1 : heights[round];
    Data x(ceildiv(n, l) * l, true);
    std::fill(x.p + n, x.p + x.n, 0);
    return x;
}
inline void descend(Keys &keys, Wire &w, Transcript &tr, int round, Data &x, int n,
                    vector<double> &stages, const Equations &equations) {
    double start = now_ms();
    if (round == int(std::size(heights))) {
        terminal(keys, w, tr, x, n, equations);
        stages.push_back(now_ms() - start);
        return;
    }
    Hop h(keys, n, heights[round]);
    Data next = allocate(h.layout.size, round + 1);
    LibraMaskFp3 mask;
    Messages sc(tr, mask, gpu);
#ifdef SPLIFF_ENABLE_METAL
    require(x.n == size_t(h.l * h.m), "padded opening size");
    auto cols = commit(h.a, x, 0, h.m);
    digits(next, h.t.off, cols);
    storeMask(next, h.lib, mask, h.dim, true);
#else
    (void)x;
#endif
    h.pre.publish(next, w);
    absorb(tr, h.pre.value);
#ifdef SPLIFF_ENABLE_METAL
    System prior(n, tr);
    equations(prior);
    sc.claim = prior.rhs;
    w.field(sc.claim);
    tr.h.put(sc.claim);
    F qr = linearRounds(prior, x, sc);
    writeRounds(sc, w);
#else
    Transcript before = tr;
    w.field(sc.claim);
    F expected = sc.claim;
    tr.h.put(sc.claim);
    readRounds(sc, w, h.dim);
    Point pt(sc.r);
    System prior(n, before, &pt);
    equations(prior);
    require(prior.rhs == expected, "linear initial claim");
#endif
    require(int(sc.r.size()) == h.dim, "linear round count");
    auto row = build_eq_fp3(span(sc.r).first(lg(h.l)));
    auto col = build_eq_fp3(span(sc.r).subspan(lg(h.l)));
#ifdef SPLIFF_ENABLE_METAL
    auto ev = evaluations(x, false, h.m, row);
    digits(next, h.e.off, ev);
#endif
    h.post.publish(next, w);
    absorb(tr, h.post.value);
    Fold c(h.m, tr.draw("spliff/paired/reset/v2"));
#ifdef SPLIFF_ENABLE_METAL
    reset(x, false, c, h.z, next);
#else
    F qr = pt.value;
#endif
    // Save the residual specification for batching after the next T.
    stages.push_back(now_ms() - start);
    descend(keys, w, tr, round + 1, next, h.layout.size, stages, [&](System &s) {
        s.root(h.pre);
        s.root(h.post);
        F rho = s.rng.field();
        s.rhs = s.rhs + sc.claim * rho;
        auto coeff = zeroMaskWeights(sc.r);
        for (int i = 0; i < int(coeff.size()); ++i)
            s.ext(h.lib, i, coeff[i] * rho);
        for (auto &a : col)
            a = a * (qr * rho);
        Hom hom(s, rankOuter);
        hom.columns(s, h.t, c.f);
        EvalTie eval(s, h.e, c, col);
        eval.folded(s, h.z, row, h.a, hom);
    });
}
} // namespace paired
