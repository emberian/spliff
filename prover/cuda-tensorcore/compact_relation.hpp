#pragma once
#include "compact_tables.hpp"

namespace compact {
struct Rect {
    Vec cols, rows, outer;
    int base;
};
struct Relation {
    vector<Rect> terms;
    E target{};
    void add(Vec col, Vec row, int base = 0, bool second = false, Vec outer = {}) {
        if (second)
            col.insert(col.begin(), Arity, E{});
        col.resize(Arity * 2);
        terms.push_back({std::move(col), std::move(row), std::move(outer), base});
    }
    static E sum(const Vec &v) {
        E x{};
        for (auto y : v)
            x += y;
        return x;
    }
    static Vec expand(const Vec &a, const Vec &b) {
        Vec v(a.size() * b.size());
        par(a.size(), [&](int i) {
            for (size_t j = 0; j < b.size(); j++)
                v[size_t(i) * b.size() + j] = a[i] * b[j];
        });
        return v;
    }
    static Vec bytes(const Vec &a, int n) {
        Vec out(a.size() * n);
        for (size_t i = 0; i < a.size(); i++)
            spread(out, i * n, a[i], n);
        return out;
    }
    // Reverse one copy of the affine DAG. The other dimensions of the
    // transpose are tensor factors. No witness or folded wires are needed.
    Vec adj(const Dag &d, const Vec &weight, const Vec &outputs, E scale) {
        Vec a(d.size());
        if (!weight.empty())
            for (int j = 0; j < d.n; j++)
                a[d.v[j]] += weight[j];
        if (!outputs.empty())
            for (int j = 0; j < d.outputs; j++)
                a[d.out[j]] += outputs[j + (d.sim ? 128 : 0)];
        for (int j = int(d.ops.size()) - 1; j >= 0; j--) {
            auto &op = d.ops[j];
            for (int k = 0; k < op.count; k++)
                a[op.src[k]] += a[d.base + j].times(op.scale[k]);
        }
        target -= a[1] * scale;
        return Vec(a.begin() + d.wbase, a.begin() + d.wbase + d.n);
    }
    void io(const Public &s, const Dag &d, Stream &rnd) {
        auto col = rnd.fields(Arity), lane = rnd.fields(s.lanes), out = rnd.fields(256);
        auto weight = adj(d, {}, out, sum(col) * sum(lane));
        if (d.sim)
            for (int j = 0; j < 128; j++)
                weight[j] += out[j];
        else
            for (int j = 0; j < 768; j++)
                if (fixedRow(s.kind, j)) {
                    E v = rnd.field();
                    weight[j] += v;
                    if (fixedBit(j))
                        target += v * sum(col) * sum(lane);
                }
        vector<array<E, 256>> lut(32);
        for (int i = 0; i < 32; i++)
            for (int k = 1; k < 256; k++) {
                int j = i * 8 + std::countr_zero(unsigned(k));
                lut[i][k] = lut[i][k & (k - 1)] + out[s.kind == SHA16 || s.kind == SHA64 ? j ^ 24 : j];
            }
        Vec terms(Arity);
        par(Arity, [&](int i) {
            for (int j = 0; j < s.lanes; j++) {
                auto p = &s.bytes[(i * s.lanes + j) * 32];
                E v{};
                for (int k = 0; k < 32; k++)
                    v += lut[k][p[k]];
                terms[i] += lane[j] * v;
            }
        });
        target += dot(col, terms);
        add(std::move(col), std::move(lane), 0, false, std::move(weight));
        if (s.m() > d.n * s.lanes) {
            auto columns = rnd.fields(Arity);
            add(std::move(columns), rnd.fields(s.m() - d.n * s.lanes), d.n * s.lanes);
        }
    }
    Relation(const Hash &tr, const Tables &t, const B4 &a, const Bin1 &j, const Booleanity &bit,
             const Gram &g) {
        auto &s = t.s;
        Dag dag = descriptor(s);
        Stream rng(tr, "authenticate");
        io(s, dag, rng);

        // Both B4 limbs, all projected rows. The column and block weights
        // are shared across terms, the output weights are independent.
        Vec col = rng.fields(Arity), b = rng.fields(s.blocks);
        auto ka = rng.fields(CommitWidth), kj = rng.fields(256);
        auto va = a.adjoint(ka), vj = j.adjoint(kj);
        for (int i = 0; i < Height; i++)
            va[i] += vj[i];
        add(col, std::move(va), 0, false, b);
        for (auto &x : b)
            x = E{} - x;
        add(col, bytes(ka, 6), s.m(), false, b);
        add(col, bytes(kj, 3), 0, true, b);

        Vec mask(t.gram.end() - t.masks);
        auto tie = [&](const Leaf &leaf, Masks l, E result) {
            E start = rng.field(), finish = rng.field(), x = rng.field(), y = rng.field();
            l.base -= t.masks;
            leaf.tie(mask, l, start, finish, x, y);
            target +=
                start * leaf.initial + finish * (leaf.claim - result) + x * leaf.end.x + y * leaf.end.y;
            return array<E, 3>{start, x * leaf.data(), y * leaf.data()};
        };
        auto [zero, wx, vy] = tie(bit, t.bits, bit.result());
        auto [init, gx, gy] = tie(g, t.gram, g.end.prod());
        add(Vec{One}, std::move(mask), t.masks);
        int low = lg(s.lanes);
        auto lanes = [&](const Leaf &l) { return eqv(span(l.r).first(low)); };
        auto rows = [&](const Leaf &l) { return eqv(span(l.r).subspan(low, s.bits - low)); };
        auto bc = eqv(span(bit.r).subspan(s.bits, lg(Arity)));
        auto br = rows(bit);
        auto bw = adj(dag, br, {}, vy);
        for (int i = 0; i < s.rows; i++)
            bw[i] = wx * br[i] + vy * bw[i];
        add(bc, lanes(bit), 0, false, std::move(bw));

        // Z is the linear image W alpha of the already committed private
        // bits. Contract omega with Z by applying alpha to the mixers first.
        Vec gc(Arity);
        for (int i = 0; i < Arity; i++)
            gc[i] = gx * g.a[i] + gy * g.d[i];
        auto gr = rows(g);
        target += gy * g.gamma * sum(Vec(gr.begin(), gr.begin() + s.rows));
        auto gw = adj(dag, gr, {}, sum(gc));
        add(std::move(gc), lanes(g), 0, false, std::move(gw));

        int off = s.blocks * 768;
        Vec left = g.a;
        for (auto &x : left)
            x = x * init;
        add(left, bytes(g.d, 3), off, true);
        // The diagonal is a separate copy-free linear term, using
        // a decomposition of the diagonal into one term per column.
        diagonal.resize(Arity);
        diagBase = off;
        for (int i = 0; i < Arity; i++)
            diagonal[i] = E{} - left[i] * g.gamma;
        auto u = rng.fields(Arity), v = rng.fields(Arity);
        add(u, bytes(v, 3), off, true);
        for (auto &x : v)
            x = E{} - x;
        add(v, bytes(u, 3), off, true);
    }
    Vec diagonal;
    int diagBase;
};
} // namespace compact

namespace compact {
inline E shortDot(const i8 *x, const Vec &v) {
    i128 a = 0, b = 0, c = 0;
    for (size_t i = 0; i < v.size(); i++) {
        i64 k = x[i];
        a += i128(k) * v[i].a;
        b += i128(k) * v[i].b;
        c += i128(k) * v[i].c;
    }
    auto r = [](i128 v) { return v < 0 ? norm(Q - red(u128(-v))) : red(u128(v)); };
    return {r(a), r(b), r(c)};
}
// Fold columns first. Only the contraction against each distinct row
// is needed during those rounds, even when all the columns are private.
inline Point firstCheck(Tape &tape, Geometry geo, const Digits &x, Relation &f, const Pad &pad) {
    int n = geo.cols, nc = lg(n);
    ProductCheck sc{tape, f.target, {}, pad, geo.variables()};
    vector<Vec> left, right;
    if (tape.sending) {
        for (auto &term : f.terms) {
            if (!term.outer.empty())
                term.rows = Relation::expand(term.outer, term.rows);
            Vec v(n);
            par(n, [&](int i) { v[i] = shortDot(&x[size_t(i) * geo.width() + term.base], term.rows); });
            left.push_back(std::move(v));
            right.push_back(term.cols);
        }
        for (int k = 0; k < Arity; k++) {
            Vec v(n), w(n);
            w[Arity + k] = f.diagonal[k];
            for (int i = 0; i < n; i++) {
                auto p = &x[size_t(i) * geo.width() + f.diagBase + 3 * k];
                v[i] = {residue(i64(p[0]) + 256 * p[1] + 65536 * p[2])};
            }
            left.push_back(std::move(v));
            right.push_back(std::move(w));
        }
    }
    for (int m = n; m > 1; m /= 2) {
        E a{}, b{};
        for (size_t k = 0; k < left.size(); k++) {
            auto &u = left[k];
            auto &v = right[k];
            for (int j = 0; j < m; j += 2) {
                a += u[j] * v[j];
                b += (u[j + 1] - u[j]) * (v[j + 1] - v[j]);
            }
        }
        E t = sc.round(a, b);
        for (auto side : {&left, &right})
            for (auto &v : *side)
                for (int j = 0; j < m; j += 2)
                    v[j / 2] = v[j] + t * (v[j + 1] - v[j]);
    }
    auto col = eqv(sc.r);
    E weight{};
    if (tape.sending) {
        Vec q(size_t(1) << lg(geo.width()));
        for (auto &term : f.terms) {
            E w = dot(col, term.cols);
            for (size_t i = 0; i < term.rows.size(); i++)
                q[term.base + i] += w * term.rows[i];
        }
        for (int k = 0; k < Arity; k++)
            spread(q, f.diagBase + 3 * k, col[Arity + k] * f.diagonal[k], 3);
        Vec y(q.size());
        par((geo.width() + 1023) / 1024, [&](int chunk) {
            for (int i = 0; i < n; i++)
                for (int j = chunk * 1024; j < std::min(geo.width(), 1024 * (chunk + 1)); j++)
                    y[j] += col[i].times(x[size_t(i) * geo.width() + j]);
        });
        sc.dense(y, q);
        weight = q.front();
    } else
        for (int i = 0; i < lg(geo.width()); i++)
            sc.round({}, {});
    span<const E> r = sc.r;
    Point p{eqv(r.subspan(nc + 6)), std::move(col), eqv(r.subspan(nc, 6)), sc.claim, {}, sc.r};
    if (tape.sending) {
        p.weight = weight;
        return p;
    }
    // Contract tensor factors independently at the challenge. Six B4
    // digits per entry need a small sum of aligned power-of-two slices.
    auto coordinates = r.subspan(nc);
    auto at = [&](int index) { return p.row[index / D] * p.coeff[index % D]; };
    for (auto &term : f.terms) {
        E w{};
        if (term.outer.empty()) {
            for (int j = 0; j < int(term.rows.size()); j++)
                w += term.rows[j] * at(term.base + j);
        } else {
            int width = int(term.rows.size()), bits = std::countr_zero(unsigned(width | term.base));
            int count = 1 << bits, parts = width / count;
            Vec low = eqv(coordinates.first(bits)), high = eqv(coordinates.subspan(bits));
            for (int k = 0; k < parts; k++) {
                E u{};
                for (int j = 0; j < int(term.outer.size()); j++)
                    u += term.outer[j] * high[(term.base >> bits) + parts * j + k];
                w += u * dot(low, span(term.rows).subspan(k * count, count));
            }
        }
        p.weight += dot(p.col, term.cols) * w;
    }
    for (int k = 0; k < Arity; k++) {
        int j = f.diagBase + 3 * k;
        p.weight +=
            p.col[Arity + k] * f.diagonal[k] * (at(j) + at(j + 1).scale(256) + at(j + 2).scale(65536));
    }
    return p;
}
} // namespace compact
