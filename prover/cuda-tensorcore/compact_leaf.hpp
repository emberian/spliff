#pragma once
#include "compact_statement.hpp"

namespace compact {
struct Two {
    E x, y;
    E prod() const { return x * y; }
    Two operator+(Two v) const { return {x + v.x, y + v.y}; }
    Two operator-(Two v) const { return {x - v.x, y - v.y}; }
    Two operator*(E k) const { return {x * k, y * k}; }
};
struct Masks {
    // Each scalar is three canonical balanced-byte expansions. An independent
    // multiplier after commitment binds the mask separately from the data.
    int n, degree, base;
    Vec z;
    Masks(int n, int degree, int base) : n(n), degree(degree), base(base), z(3 + n * degree) {}
    int end() const { return base + int(z.size()) * 24; }
    void generate(Digits &x, Coins &coins) {
        Stream rnd(coins.h, "Libra");
        for (int j = 0; j < int(z.size()); j++) {
            E a = z[j] = rnd.field();
            split(a.a, &x[base + j * 24], 8);
            split(a.b, &x[base + j * 24 + 8], 8);
            split(a.c, &x[base + j * 24 + 16], 8);
        }
        coins.h.put(coins.index++);
    }
    E term(int i, E t) const {
        auto p = &z[3 + i * degree];
        return (One - t - t) * p[0] + t * (t - One) * (p[1] + (degree == 3 ? t * p[2] : E{}));
    }
};
struct Leaf {
    Vec r;
    E initial{}, claim{}, prefix{}, rho{};
    Two end{};
    void start(Tape &w, const Masks &l, E raw, E scale) {
        rho = scale;
        prefix = l.z[0];
        initial = claim = w.field(raw + rho * prefix.scale(1ull << l.n));
    }
    // q(X) = a + (b-a) X + X(X-1)(c + d X)
    E step(Tape &w, const Masks &l, E a, E b, E c, E d = {}) {
        int i = int(r.size());
        E scale = rho.scale(1ull << (l.n - i - 1));
        auto p = &l.z[3 + i * l.degree];
        a += scale * (prefix + p[0]);
        b += scale * (prefix - p[0]);
        c += scale * p[1];
        if (l.degree == 3)
            d += scale * p[2];
        if (w.sending)
            require(a + b == claim, "leaf endpoints");
        a = w.field(a);
        b = claim - a;
        c = w.field(c);
        if (l.degree == 3)
            d = w.field(d);
        E t = w.point();
        r.push_back(t);
        claim = a + t * (b - a + (t - One) * (c + d * t));
        prefix += l.term(i, t);
        return t;
    }
    void finish(Tape &w, Two v) {
        end.x = w.field(v.x);
        end.y = w.field(v.y);
    }
    E data() const { return One - r.back(); }
    E pad(int j) const {
        E k = r.back();
        for (int i = 0; i < int(r.size()) - 1; i++)
            k = k * ((j >> i) & 1 ? r[i] : One - r[i]);
        return k;
    }
    // The same committed constant occurs in the initial sum and evaluation.
    void tie(Vec &q, const Masks &l, E start, E finish, E x, E y) const {
        auto add = [&](int j, E w) {
            for (int k = 0; k < 3; k++)
                spread(q, l.base + 24 * j + k * 8, w * Basis[k]);
        };
        add(0, rho * (start.scale(1ull << l.n) + finish));
        add(1, x * pad(0));
        add(2, y * pad(l.degree == 2));
        for (int i = 0; i < l.n; i++) {
            E t = r[i], k = rho * finish;
            add(3 + i * l.degree, k * (One - t - t));
            add(4 + i * l.degree, k * t * (t - One));
            if (l.degree == 3)
                add(5 + i * l.degree, k * t * t * (t - One));
        }
    }
};
struct Booleanity : Leaf {
    E eta{}, weight = One;
    E eval(Two v) const { return v.x * (v.x - One) + eta * v.y * (v.y - One); }
    E result() const { return data() * weight * eval(end); }
    // A zero-weight second half carries two random terminal pads. Prefix
    // rounds operate on packed input bits before making an extension table.
    void run(Tape &wire, const Public &s, const Witness *wit, const Masks &l, Stream &rng) {
        Vec t = rng.fields(l.n - 1);
        eta = rng.field();
        start(wire, l, {}, rng.field());
        vector<Two> tab, tmp;
        const size_t stride = size_t(1) << s.bits;
        for (int i = 0; i < l.n - 1; i++) {
            E a{}, b{}, c{}, d{};
            size_t n = (stride * Arity) >> (i + 1);
            vector<array<E, 3>> parts;
            Vec lo, hi;
            array<E, 256> lut{};
            if (wire.sending) {
                // The first three folds read packed bit planes. A byte table
                // then takes the place of the first three extension tables.
                int split = std::min(12, int(t.size()) - i - 1);
                lo = eqv(span(t).subspan(i + 1, split));
                hi = eqv(span(t).subspan(i + 1 + split));
                if (i <= 3) {
                    auto u = eqv(r);
                    for (int k = 1; k < (1 << (1 << i)); k++)
                        lut[k] = lut[k & (k - 1)] + u[std::countr_zero(unsigned(k))];
                }
                if (i >= 3)
                    tmp.resize(n);
                parts.resize(hi.size());
            }
            auto get = [&](size_t k) -> Two {
                if (i > 3)
                    return tab[k];
                size_t bit = k << i, rem = bit % stride;
                if (rem >= size_t(s.m()))
                    return {};
                size_t p = (bit / stride) * s.m() + rem;
                int msk = (1 << (1 << i)) - 1;
                return {lut[(((u8 *)wit->w.data())[p / 8] >> (p % 8)) & msk],
                        lut[(((u8 *)wit->v.data())[p / 8] >> (p % 8)) & msk]};
            };
            par(int(parts.size()), [&](int chunk) {
                E u{}, v{}, z{};
                for (size_t j = 0; j < lo.size(); j++) {
                    size_t k = chunk * lo.size() + j;
                    Two x = get(2 * k), y = get(2 * k + 1), h = y - x;
                    u += lo[j] * eval(x);
                    v += lo[j] * eval(y);
                    z += lo[j] * (h.x * h.x + eta * h.y * h.y);
                }
                parts[chunk] = {u * hi[chunk], v * hi[chunk], z * hi[chunk]};
            });
            E u{}, v{}, z{};
            for (auto part : parts) {
                u += part[0];
                v += part[1];
                z += part[2];
            }
            E t0 = weight * (One - t[i]), t1 = weight * t[i];
            a = t0 * u;
            b = t1 * v;
            c = t0 * z + (t1 - t0) * (v - u);
            d = (t1 - t0) * z;
            E x = step(wire, l, a, b, c, d);
            weight = t0 + (t1 - t0) * x;
            if (wire.sending && i >= 3) {
                par(parts.size(), [&](int chunk) {
                    for (size_t j = chunk * lo.size(); j < (chunk + 1) * lo.size(); j++) {
                        Two a = get(2 * j), b = get(2 * j + 1);
                        tmp[j] = a + (b - a) * x;
                    }
                });
                tab.swap(tmp);
            }
        }
        E factor = One;
        for (auto v : r)
            factor = factor * (One - v);
        Two x = wire.sending ? tab[0] : Two{}, y = {l.z[1] * factor, l.z[2] * factor}, h = y - x;
        E z = h.x * h.x + eta * h.y * h.y;
        E top = step(wire, l, weight * eval(x), {}, weight * (z - eval(y) + eval(x)), E{} - weight * z);
        finish(wire, x + h * top);
        if (wire.sending)
            require(claim == result() + rho * prefix, "Boolean endpoint");
    }
};
struct Gram : Leaf {
    Vec a, d;
    E gamma;
    vector<i8> alpha;
    void run(Tape &wire, const Public &s, const Witness *wit, const Masks &l, Stream &rng,
             const vector<u32> &g) {
        alpha.resize(Arity * Folds);
        for (auto &x : alpha) {
            int y;
            do {
                y = rng.word() & 255;
            } while (y == 255);
            x = i8(y - 127);
        }
        auto left = rng.fields(Folds), right = rng.fields(Folds);
        a.resize(Arity);
        d.resize(Arity);
        gamma = rng.field();
        for (int i = 0; i < Arity; i++)
            for (int j = 0; j < Folds; j++) {
                a[i] += left[j].times(alpha[i * Folds + j]);
                d[i] += right[j].times(alpha[i * Folds + j]);
            }
        E target{};
        vector<Two> value;
        int size = 1 << s.bits;
        if (wire.sending) {
            for (int i = 0; i < Arity; i++) {
                E v{};
                for (int j = 0; j < Arity; j++)
                    v += d[j].scale(g[i * Arity + j]);
                target += a[i] * (v - gamma.scale(g[i * Arity + i]));
            }
            // Evaluate V*alpha with byte tables for groups of eight columns.
            value.resize(size);
            vector<array<Two, 256>> lut(Arity / 8);
            for (int i = 0; i < Arity / 8; i++)
                for (int k = 1; k < 256; k++) {
                    int j = i * 8 + std::countr_zero(unsigned(k));
                    lut[i][k] = lut[i][k & (k - 1)] + Two{a[j], d[j]};
                }
            par(s.m() / 64, [&](int b) {
                for (int i = 0; i < Arity / 8; i++) {
                    auto src = wit->v.data() + size_t(i) * 8 * (s.m() / 64) + b;
                    for (int j = 0; j < 8; j++) {
                        u64 w = 0;
                        for (int k = 0; k < 8; k++)
                            w |= ((src[k * (s.m() / 64)] >> j) & 0x0101010101010101ull) << k;
                        for (int k = 0; k < 8; k++) {
                            auto &v = value[64 * b + j + 8 * k];
                            v = v + lut[i][u8(w >> (8 * k))];
                        }
                    }
                }
                if (64 * b < s.rows * s.lanes)
                    for (int j = 0; j < 64; j++)
                        value[64 * b + j].y -= gamma;
            });
        }
        start(wire, l, target, rng.field());
        Two dummy{l.z[1], l.z[2]};
        for (int n = size; n > 1; n /= 2) {
            E a0{}, a1{}, c{};
            if (wire.sending) {
                for (int i = 0; i < n; i += 2) {
                    auto x = value[i], y = value[i + 1];
                    a0 += x.prod();
                    a1 += y.prod();
                    c += (y - x).prod();
                }
                if (n == size)
                    c -= dummy.prod();
                else {
                    a0 += dummy.prod();
                    c += dummy.prod();
                }
            }
            E t = step(wire, l, a0, a1, c);
            if (wire.sending) {
                for (int i = 0; i < n; i += 2)
                    value[i / 2] = value[i] + (value[i + 1] - value[i]) * t;
                dummy = {dummy.x * (One - t), dummy.y * (n == size ? t : One - t)};
            }
        }
        Two x = wire.sending ? value[0] : Two{};
        E top = step(wire, l, x.prod(), dummy.prod(), (dummy - x).prod());
        finish(wire, x + (dummy - x) * top);
        if (wire.sending)
            require(claim == end.prod() + rho * prefix, "Gram endpoint");
    }
};
} // namespace compact
