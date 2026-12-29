#pragma once
#include "slot_layout.hpp"
#include "tucked.hpp"
#include "byte_pair.hpp"

namespace slot::lookup {
using namespace paired;

// A private transcript field is sent plus a fresh pad. The pads are
// committed in the first root, before any lookup challenges. The verifier
// keeps the unmasked expressions symbolic until the outer linear check.
struct Value {
    F base{};
    vector<std::pair<int, F>> terms;
    void add(const Value &x, F scale) {
        base = base + x.base * scale;
        for (auto [i, a] : x.terms)
            terms.emplace_back(i, a * scale);
    }
    F eval(const Weights &pads) const {
        F x = base;
        for (auto [i, a] : terms)
            x = x + a * pads[i];
        return x;
    }
    void constrain(System &eq, Section pads, F scale) const {
        eq.rhs = eq.rhs - base * scale;
        for (auto [i, a] : terms)
            eq.ext(pads, i, scale * a);
    }
};

// A leaf claim is a scalar product of an evaluation row and the committed
// bit columns. Tie all 64 rotations using the same quinary reset as W.
struct Read {
    Weights row, col, repeat;
    Section e;
    int offset = 0;
    Value value;
    explicit Read(paired::Layout &layout) : e(layout.take(256 * 3 * D)) {}
    void init(int start, span<const F> point, span<const F> coeff) {
        col = build_eq_fp3(point.first(8));
        auto high = build_eq_fp3(point.subspan(8));
        row.resize(ceildiv(start + high.size() * coeff.size() * 32, H) * H);
        for (size_t i = 0; i < high.size(); ++i) {
            for (size_t j = 0; j < coeff.size(); ++j) {
                F x = high[i] * coeff[j];
                for (int b = 0; b < 32; ++b)
                    row[start + 32 * (i * coeff.size() + j) + b] = x.times(1LL << b);
            }
        }
    }
    // Keep a repeated row factored on the verifier. The prover needs
    // the dense row for evaluation against the packed bit matrix.
    void scale_groups(Weights scales) {
        require(!scales.empty() && row.size() % D == 0, "read group shape");
        if (!gpu) {
            repeat = std::move(scales);
            return;
        }
        Weights unit = std::move(row);
        row.resize(unit.size() * scales.size());
        par_for(scales.size(), [&](int i) {
            auto dst = row.data() + i * unit.size();
            for (size_t j = 0; j < unit.size(); ++j)
                dst[j] = unit[j] * scales[i];
        });
    }
    void contract(paired::Point &p, Section z, const array<FR, 3> &eta) const {
        if (repeat.empty())
            return p.row(z, eta, row, nullptr);
        const auto dual = p.dualRow(eta);
        const int rings = int(row.size()) / D;
        // rowDot is Fp-linear. Multiply by each of the three extension
        // basis vectors once, then accumulate the weighted copies.
        for (int r = 0; r < rings; ++r) {
            const F *src = row.data() + r * D;
            if (std::all_of(src, src + D, [](F a) { return a == F{}; }))
                continue;
            F basis_dot[3]{};
            for (int k = 0; k < 3; ++k) {
                F block[D];
                for (int j = 0; j < D; ++j)
                    block[j] = basis(src[j], k);
                basis_dot[k] = paired::Point::rowDot(block, dual);
            }
            for (int i = 0; i < int(repeat.size()); ++i) {
                F a = repeat[i];
                auto term = basis_dot[0].times(a.a) + basis_dot[1].times(a.b) + basis_dot[2].times(a.c);
                p.value = p.value + p.scale(z, rings * i + r) * term;
            }
        }
    }
#ifdef SPLIFF_ENABLE_METAL
    void publish(SharedBuf<u32> &tile, Data &x) const { evaluate_bits(tile, x, e, row, offset); }
#endif
    void bind(System &eq, Section pads, const Fold &beta, Section z) const {
        bind_scaled(eq, pads, beta, z, eq.rng.field());
    }
    void bind_scaled(System &eq, Section pads, const Fold &beta, Section z, F t) const {
        size_t length = row.size() * (repeat.empty() ? 1 : repeat.size());
        require(offset % D == 0 && size_t(offset) + length <= size_t(z.n), "read range");
        z.off += offset;
        Weights w = col;
        for (auto &a : w)
            a = a * t;
        value.constrain(eq, pads, F{} - t);
        EvalTie tie(eq, e, beta, w);
        z.n = int(length);
        if (eq.point)
            return contract(*eq.point, z, tie.eta);
        par_for(z.n / D, [&](int i) {
            auto a = spectra(row.data() + i * D);
            FR r{};
            for (int u = 0; u < 3; ++u)
                mac(r, a[u], tie.eta[u]);
            F b[D];
            decode(r, b);
            for (int j = 0; j < D; ++j)
                eq.add(z, D * i + j, b[j]);
        });
    }
};

inline F inverse(F x) {
    // In F_p[t]/(t^3-5), multiply by the adjugate and invert its norm.
    F y{x.a, 0, 0}, b{x.b, 0, 0}, c{x.c, 0, 0};
    F adj{(y * y - (b * c).times(5)).a, ((c * c).times(5) - y * b).a, (b * b - y * c).a};
    F norm = x * adj, inv = F::one();
    require(norm.a && !norm.b && !norm.c, "LogUp pole");
    for (u64 k = P - 2; k; k >>= 1) {
        if (k & 1)
            inv = inv * norm;
        norm = norm * norm;
    }
    return adj.times(inv.a);
}

struct Products {
    // Sum two terms per fractional gate and one per nonzero pole check.
    static constexpr int dim = 8, n = 1 << (dim - 1);
    vector<std::pair<Value, Value>> xy;
    Value total;
    std::array<Value, 4> conditions;
    LibraMaskFp3 mask;
    Section masks;
    Pair pads{};
    explicit Products(paired::Layout &layout) : masks(layout.take(3 * (3 + 2 * dim))) {}
    void init(Data &x) {
#ifdef SPLIFF_ENABLE_METAL
        Hash h("solcap/logup-disjoint/v3");
        h.put(os_urandom_32());
        SampleFp3 s(h);
        pads = {s.field(), s.field()};
        storeMask(x, masks, mask, dim, false, pads);
#else
        (void)x;
#endif
    }
    void prove(Transcript &tr, RowWire &wire, const Weights &secret) {
        require(xy.size() <= n, "LogUp batch size");
        Messages sc(tr, mask, gpu);
        Pair end{};
        if (gpu) {
            sc.extra = true;
            sc.pads = pads;
            sc.start(total.eval(secret));
            wire.field(sc.initial);
            array<Pair, n> v{};
            for (size_t i = 0; i < xy.size(); ++i)
                v[i] = {xy[i].first.eval(secret), xy[i].second.eval(secret)};
            for (int m = n; m > 1; m /= 2) {
                Round poly{};
                for (int i = 0; i < m; i += 2)
                    poly = add(poly, products(v[i], v[i + 1]));
                F r = sc.submit(poly);
                for (int i = 0; i < m / 2; ++i)
                    v[i] = v[2 * i] + (v[2 * i + 1] - v[2 * i]) * r;
            }
            F r = sc.submit(products(v[0], sc.shadow));
            end = v[0] + (sc.shadow - v[0]) * r;
            require(sc.claim == end.prod() + mask.eval_at_point(sc.r), "LogUp product terminal");
            wire.rounds(sc, dim);
        } else {
            wire.field(sc.initial);
            sc.start({});
            wire.rounds(sc, dim);
        }
        wire.field(end.x);
        wire.field(end.y);
        tr.h.put(end);
        conditions[0] = total;
        conditions[0].base = conditions[0].base - sc.initial;
        conditions[1].base = end.prod() - sc.claim;
        conditions[2].base = F{} - end.x;
        conditions[3].base = F{} - end.y;
        auto w = build_eq_fp3(sc.r);
        for (size_t i = 0; i < xy.size(); ++i) {
            conditions[2].add(xy[i].first, w[i]);
            conditions[3].add(xy[i].second, w[i]);
        }
        point = sc.r;
        shadow = {w[n], w[n + 1]};
    }
    Weights point;
    Pair shadow{};
    void bind(System &eq, Section secret) const {
        F a = eq.rng.field(), b = eq.rng.field(), u = eq.rng.field(), v = eq.rng.field();
        conditions[0].constrain(eq, secret, a);
        conditions[1].constrain(eq, secret, b);
        conditions[2].constrain(eq, secret, u);
        conditions[3].constrain(eq, secret, v);
        F half = a.times(1LL << (dim - 1));
        eq.ext(masks, 0, u * shadow.x);
        eq.ext(masks, 1, v * shadow.y);
        eq.ext(masks, 2, half + half + b);
        for (int i = 0; i < dim; ++i) {
            eq.ext(masks, 3 + 2 * i, half + b * point[i]);
            eq.ext(masks, 4 + 2 * i, half + b * point[i] * point[i]);
        }
    }
};

struct Argument {
    Transcript &tr;
    RowWire &wire;
    Section hidden;
    Products batch;
    Weights pads;
    size_t cursor = 0;
    vector<Value> checks;
    struct Gate {
        Value target, a, b, c, d;
        F scale;
    };
    vector<Gate> gates;
    static int fields(int bits) { return 2 + 4 * bits + bits * (bits - 1); }
    Argument(Transcript &tr, RowWire &wire, paired::Layout &layout, int depth)
        : tr(tr), wire(wire), hidden(layout.take(3 * (fields(depth) + fields(17)))), batch(layout),
          pads(fields(depth) + fields(17)) {}
    void init(Data &x) {
#ifdef SPLIFF_ENABLE_METAL
        Hash h("solcap/logup-pads/v3");
        h.put(os_urandom_32());
        SampleFp3 rng(h);
        for (auto &a : pads)
            a = rng.field();
        storeExt(x, hidden, pads);
#endif
        batch.init(x);
    }
    Value send(F x) {
        require(cursor < pads.size(), "LogUp pad count");
        F masked = x + pads[cursor];
        wire.field(masked);
        tr.h.put(masked);
        return {masked, {{int(cursor++), F{} - F::one()}}};
    }
    F challenge() const { return SampleFp3(tr.draw("solcap/logup-gkr/v3")).field(); }
    static F gate(Pair a, Pair b, F rho) { return a.x * b.y + a.y * (b.x + rho * b.y); }
    void tree(const slot::Layout &l, SharedBuf<u32> *w, int stride, bool bytes, Read &read) {
        int count = bytes ? 2 * H : l.ports_n, size = std::bit_ceil(unsigned(count));
        tr.h.put(count);
        SampleFp3 coins(tr.draw("solcap/logup-fingerprint/v3"));
        F beta = coins.field();
        array<F, 10> coeff;
        for (auto &a : coeff)
            a = coins.field();
        vector<Pair> nodes;
        if (gpu) {
            nodes.resize(2 * size);
            par_for(size, [&](int i) {
                auto &p = nodes[size + i];
                if (i >= count) {
                    p.y = F::one();
                    return;
                }
                int j = i / 2;
                auto base = w->p + (j % 256) * stride;
                if (bytes) {
                    auto m = base + l.bytes / 32 + 3 * (j / 256);
                    p.x = F::from(i % 2 ? -i64(m[2]) : i64(m[0]) + m[1]);
                    p.y = beta + coeff[0].times(j) + coeff[1].times(byte_pair(j));
                } else {
                    auto m = base + l.ports / 32 + 20 * (j / 256) + 10 * (i % 2);
                    p.x = F::from(i % 2 ? -1 : 1);
                    p.y = beta;
                    for (int k = 0; k < 10; ++k)
                        p.y = p.y + coeff[k].times(m[k]);
                }
            });
            for (int m = size / 2; m; m /= 2) {
                auto combine = [&](int i) {
                    auto a = nodes[2 * (m + i)], b = nodes[2 * (m + i) + 1];
                    nodes[m + i] = {a.x * b.y + a.y * b.x, a.y * b.y};
                };
                if (m >= 512)
                    par_for(m, combine);
                else
                    for (int i = 0; i < m; ++i)
                        combine(i);
            }
            require(nodes[1].x == F{}, "LogUp root numerator");
        }
        Value num, den = send(gpu ? nodes[1].y : F{});
        Value inv = send(gpu ? inverse(nodes[1].y) : F{});
        gates.push_back({{F::one(), {}}, den, inv, {}, {}, F::one()});
        Weights point;
        for (int m = 1; m < size; m *= 2) {
            F rho = challenge();
            Value target = num;
            target.add(den, rho);
            vector<Pair> v;
            if (gpu)
                v.assign(nodes.begin() + 2 * m, nodes.begin() + 4 * m);
            F eq = F::one();
            Weights next;
            for (int n = m / 2; n; n /= 2) {
                F z = point[next.size()];
                F slope{}, quadratic{};
                if (gpu) {
                    auto rest = build_eq_fp3(span(point).subspan(next.size() + 1));
                    auto chunks = ceildiv(n, 256);
                    vector<Pair> part(chunks);
                    auto reduce = [&](int k) {
                        Pair sum{};
                        for (int i = k * 256; i < std::min(n, (k + 1) * 256); ++i) {
                            auto p = v.data() + 4 * i;
                            F d = gate(p[2], p[3], rho) - gate(p[0], p[1], rho);
                            F q = gate(p[2] - p[0], p[3] - p[1], rho);
                            sum.x = sum.x + d * rest[i];
                            sum.y = sum.y + q * rest[i];
                        }
                        part[k] = sum;
                    };
                    if (chunks == 1)
                        reduce(0);
                    else
                        par_for(chunks, reduce);
                    for (auto a : part) {
                        slope = slope + a.x;
                        quadratic = quadratic + a.y;
                    }
                }
                // g(X) = eq(z,X) [target + (X-z)d + X(X-1)q].
                // This fixes g(0)+g(1) and encodes the full cubic in two fields.
                Value d = send(eq * slope), q = send(eq * quadratic);
                F r = challenge(), f = F::one() - r - z + (r * z).times(2);
                target.add(d, r - z);
                target.add(q, r * (r - F::one()));
                target.base = target.base * f;
                for (auto &term : target.terms)
                    term.second = term.second * f;
                eq = eq * f;
                next.push_back(r);
                if (gpu)
                    for (int i = 0; i < 2 * n; ++i) {
                        auto a = v[4 * (i / 2) + i % 2], b = v[4 * (i / 2) + i % 2 + 2];
                        v[i] = a + (b - a) * r;
                    }
            }
            auto a = gpu ? v[0] : Pair{}, b = gpu ? v[1] : Pair{};
            Value x = send(a.x), y = send(a.y), u = send(b.x), v1 = send(b.y);
            Value t = u;
            t.add(v1, rho);
            gates.push_back({target, x, v1, y, t, eq});
            F r = challenge();
            num = {};
            den = {};
            num.add(x, F::one() - r);
            num.add(u, r);
            den.add(y, F::one() - r);
            den.add(v1, r);
            next.insert(next.begin(), r);
            point = std::move(next);
        }
        F r = point.front();
        if (bytes) {
            auto tail = span(point).subspan(1);
            auto eq = build_eq_fp3(tail);
            DotFp3 table;
            F index{};
            for (int i = 0; i < 16; ++i)
                index = index + tail[i].times(1 << i);
            for (int i = 0; i < H; ++i)
                table.add(eq[i], byte_pair(i));
            den.base = den.base - beta - coeff[0] * index - coeff[1] * table.sum();
            checks.push_back(den);
            array<F, 3> weights{F::one() - r, F::one() - r, F{} - r};
            read.init(l.bytes, tail, weights);
            read.value = num;
        } else {
            // Prefix MLE of valid pairs, with (0,1) in all unused slots.
            F live{};
            for (size_t j = 1; j < point.size(); ++j) {
                bool bit = (count >> j) & 1;
                live = bit ? (F::one() - point[j]) + point[j] * live : (F::one() - point[j]) * live;
            }
            if (count == size)
                live = F::one();
            num.base = num.base - (F::one() - r - r) * live;
            checks.push_back(num);
            den.base = den.base - beta * live - (F::one() - live);
            std::rotate(point.begin(), point.begin() + 1, point.begin() + 9);
            read.init(l.ports, point, coeff);
            read.value = den;
        }
    }
    void finish() {
        require(cursor == pads.size(), "LogUp framing");
        SampleFp3 coins(tr.draw("solcap/logup-gates/v3"));
        for (auto &g : gates) {
            F t = coins.field();
            batch.total.add(g.target, t);
            Value x, y;
            x.add(g.a, t * g.scale);
            y.add(g.c, t * g.scale);
            batch.xy.emplace_back(x, g.b);
            batch.xy.emplace_back(y, g.d);
        }
        batch.prove(tr, wire, pads);
    }
    void bind(System &eq) const {
        for (auto &c : checks)
            c.constrain(eq, hidden, eq.rng.field());
        batch.bind(eq, hidden);
    }
};
} // namespace slot::lookup
