#pragma once
#include "slot_layout.hpp"
#include "tucked.hpp"
#include "byte_pair.hpp"
#include "memory_rows.hpp"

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
    // Keep repeated reads factored for CPU verification and CUDA tiles.
    void scale_groups(Weights scales) {
        require(!scales.empty() && row.size() % D == 0, "read group shape");
#ifdef SLOT_CUDA
        repeat = std::move(scales);
#else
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
#endif
    }
#ifdef SLOT_CUDA
    size_t size() const { return row.size() * std::max<size_t>(1, repeat.size()); }
    Ptr chunk(int start, int count) const {
        if (repeat.empty())
            return row_chunk(row, start, count);
        auto out = alloc<F>(count);
        check(cuMemsetD8(out, 0, count * sizeof(F)));
        launch("expand_plane", {ceildiv(count, 256)}, 256, out, upload(repeat.data(), repeat.size()),
               upload(row.data(), row.size()), int(row.size()), start, count);
        return out;
    }
#endif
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
            // Accumulate the three base-field coordinates before
            // multiplying by the common extension-field weights.
            const int parts = repeat.size() < 256 ? 1 : 32;
            array<F, 32> sums;
            auto reduce = [&](int part) {
                DotFp3 x, y, zc;
                for (size_t i = repeat.size() * part / parts; i < repeat.size() * (part + 1) / parts; ++i) {
                    F v = p.scale(z, rings * i + r);
                    x.add(v, repeat[i].a);
                    y.add(v, repeat[i].b);
                    zc.add(v, repeat[i].c);
                }
                sums[part] = x.sum() * basis_dot[0] + y.sum() * basis_dot[1] + zc.sum() * basis_dot[2];
            };
            if (parts == 1)
                reduce(0);
            else
                par_for(parts, reduce);
            for (int part = 0; part < parts; ++part)
                p.value = p.value + sums[part];
        }
    }
#ifdef SLOT_CUDA
    void publish(SharedBuf<u32> &tile, Data &x) const {
        if (repeat.size() < 8192 || row.size() != memory::width)
            return digits(x, e.off, bit_matrix(*this, tile, offset));
        WeightedBits product(tile);
        auto scale = upload(repeat.data(), repeat.size());
        for (int r = 0; r < memory::width; r += D) {
            auto low = span(row).subspan(r, D);
            if (std::any_of(low.begin(), low.end(), [](F v) { return v != F{}; }))
                product.add(scale, low, offset + r, int(repeat.size()), memory::width / D);
        }
        auto v = product.result();
        if (getenv("SLOT_SELF_CHECK"))
            require(v == bit_matrix(*this, tile, offset), "strided lookup evaluation");
        digits(x, e.off, v);
    }
#elif defined(SPLIFF_ENABLE_METAL)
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
#ifdef SLOT_CUDA
        eq.images.adjoint(z.off, *this, tie.eta);
#else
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
#endif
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
    static constexpr int dim = 7, n = 1 << (dim - 1);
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
    struct Gate {
        Value target, a, b, c, d;
        F scale;
    };
    vector<Gate> gates;
    static int fields(int bits) { return 2 + 4 * bits + bits * (bits - 1); }
    Argument(Transcript &tr, RowWire &wire, paired::Layout &layout, int mem_depth)
        : tr(tr), wire(wire), hidden(layout.take(3 * (fields(mem_depth)))), batch(layout),
          pads(fields(mem_depth)) {}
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
    // Place the smaller trees in two aligned subcubes following the
    // interval table. Independent offsets and numerator multipliers
    // combine three rational identities into a single masked reduction.
    void tree(const slot::Layout &l, SharedBuf<u32> *w, int stride, Read &accounts, Read &bytes,
              Read &read, const memory::Shape &mem) {
        int size = 1 << mem.depth(), account_bits = lg(l.ports_n);
        int account_start = mem.groups * 512, byte_start = account_start + 2 * H;
        require(byte_start + 2 * H == size && account_bits <= 17, "joint tree layout");
        tr.h.put(size);
        tr.h.put(account_start);
        tr.h.put(l.ports_n);
        SampleFp3 coins(tr.draw("solcap/joint-logup/v7"));
        F beta = coins.field(), account_beta = coins.field(), byte_beta = coins.field();
        F account_mix = coins.field(), byte_mix = coins.field();
        array<F, 4> coeff;
        array<F, 10> account;
        for (auto &a : coeff)
            a = coins.field();
        for (auto &a : account)
            a = coins.field();
        F byte_key = coins.field(), byte_value = coins.field();
#ifdef SLOT_CUDA
        static_assert(memory::width == 384 && H == 65536);
        FractionTree tree(size);
        {
            Frame temp;
            int count = 1 << account_bits;
            auto bits = SlotBuffers::columns(*w);
            auto packed = [&](int offset) { return bits + offset / 8; };
            launch("interval_leaves", {2 * mem.groups}, 128, packed(mem.offset),
                   tree.leaves(), upload(coeff.data(), 4), beta, stride, mem.active);
            launch("account_leaves", {2 * H / 128}, 128, packed(l.ports),
                   tree.leaves(account_start), upload(account.data(), 10), account_beta, account_mix,
                   l.ports_n, count, stride, 0);
            vector<u64> table(H);
            for (int i = 0; i < H; ++i)
                table[i] = byte_pair(i);
            launch("byte_leaves", {H / 128}, 128, packed(l.bytes), tree.leaves(byte_start),
                   upload(table.data(), H), byte_beta, byte_key, byte_value, byte_mix, stride);
        }
        auto root = tree.root();
        require(root.x == F{}, "LogUp root numerator");
        Value num, den = send(root.y);
        Value inv = send(inverse(root.y));
#else
        vector<Pair> nodes;
        if (gpu) {
            nodes.resize(2 * size);
            par_for(size, [&](int i) {
                auto &p = nodes[size + i];
                int j = i / 2;
                auto base = w->p + (j % 256) * stride;
                if (i < account_start) {
                    int group = j / 256;
                    auto m = base + (mem.offset + group * memory::width) / 32;
                    u64 key = (m[0] | (u64(m[1]) << 32)) & memory::key_mask;
                    u32 tick = i % 2 ? (group < mem.active ? j + 1 : 0) : (m[6] & 0xffffff);
                    int word = i % 2 ? 4 : 2;
                    p.x = F::from(i % 2 ? -1 : 1);
                    p.y = beta + coeff[0].times(key) + coeff[1].times(tick) +
                          coeff[2].times(m[word]) + coeff[3].times(m[word + 1]);
                } else if (i >= byte_start) {
                    j -= byte_start / 2;
                    auto m = base + l.bytes / 32 + 3 * (j / 256);
                    p.x = byte_mix.times(i % 2 ? -i64(m[2]) : i64(m[0]) + m[1]);
                    p.y = byte_beta + byte_key.times(j) + byte_value.times(byte_pair(j));
                } else if (i < account_start + (1 << account_bits)) {
                    j -= account_start / 2;
                    auto m = base + l.ports / 32 + 20 * (j / 256) + 10 * (i % 2);
                    if (i < account_start + l.ports_n)
                        p.x = account_mix.times(i % 2 ? -1 : 1);
                    p.y = account_beta;
                    for (int k = 0; k < 10; ++k)
                        p.y = p.y + account[k].times(m[k]);
                } else
                    p.y = F::one();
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
#endif
        gates.push_back({{F::one(), {}}, den, inv, {}, {}, F::one()});
        Weights point;
        for (int m = 1; m < size; m *= 2) {
            F rho = challenge();
            Value target = num;
            target.add(den, rho);
#ifdef SLOT_CUDA
            tree.begin(m);
#else
            vector<Pair> v;
            if (gpu)
                v.assign(nodes.begin() + 2 * m, nodes.begin() + 4 * m);
#endif
            F eq = F::one();
            Weights next;
            for (int n = m / 2; n; n /= 2) {
                F z = point[next.size()];
                F slope{}, quadratic{};
                if (gpu) {
#ifdef SLOT_CUDA
                    auto msg = tree.round(n, span(point).subspan(next.size() + 1), rho);
                    slope = msg.x;
                    quadratic = msg.y;
#else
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
#endif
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
#ifdef SLOT_CUDA
                tree.fold(n, r);
#else
                if (gpu)
                    for (int i = 0; i < 2 * n; ++i) {
                        auto a = v[4 * (i / 2) + i % 2], b = v[4 * (i / 2) + i % 2 + 2];
                        v[i] = a + (b - a) * r;
                    }
#endif
            }
#ifdef SLOT_CUDA
            auto v = tree.children();
#endif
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
        F r = point.front(), left = F::one() - r;
        auto subcube = [&](int start, int bits) {
            F v = F::one();
            for (int i = bits; i < int(point.size()); ++i)
                v = v * (start >> i & 1 ? point[i] : F::one() - point[i]);
            return v;
        };
        F a = subcube(account_start, account_bits), b = subcube(byte_start, 17);
        F m = F::one() - subcube(account_start, 17) - b;
        F unused = F::one() - m - a - b;
        F live{};
        for (int i = 1; i < account_bits; ++i) {
            bool bit = (l.ports_n >> i) & 1;
            live = bit ? (F::one() - point[i]) + point[i] * live : (F::one() - point[i]) * live;
        }
        if (l.ports_n == (1 << account_bits))
            live = F::one();
        num.base = num.base - (left - r) * (m + account_mix * a * live);

        auto tail = span(point).subspan(1, 16);
        auto eq = build_eq_fp3(tail);
        DotFp3 table;
        F index{};
        for (int i = 0; i < 16; ++i)
            index = index + tail[i].times(1 << i);
        for (int i = 0; i < H; ++i)
            table.add(eq[i], byte_pair(i));
        den.base = den.base - beta * m - a * account_beta - unused -
                   b * (byte_beta + byte_key * index + byte_value * table.sum());
        array<F, 3> weights{b * byte_mix * left, b * byte_mix * left, F{} - b * byte_mix * r};
        bytes.init(l.bytes, tail, weights);
        bytes.value = num;

        auto high = build_eq_fp3(span(point).subspan(9));
        high.resize(mem.groups);
        F low_tick = F::one(), tick{};
        for (int j = 0; j < 8; ++j)
            low_tick = low_tick + point[1 + j].times(1 << j);
        for (int i = 0; i < mem.active; ++i)
            tick = tick + high[i] * (low_tick + F::from(i * 256));
        den.base = den.base - coeff[1] * r * tick;
        read.offset = mem.offset;
        read.col = build_eq_fp3(span(point).subspan(1, 8));
        read.row.resize(memory::width);
        auto word = [&](int start, int n, F t) {
            for (int k = 0; k < n; ++k)
                read.row[start + k] = t.times(1LL << k);
        };
        word(0, 52, coeff[0]);
        word(memory::previous, 24, coeff[1] * left);
        for (int i = 0; i < 2; ++i) {
            word(memory::before + 32 * i, 32, coeff[2 + i] * left);
            word(memory::after + 32 * i, 32, coeff[2 + i] * r);
        }
        read.scale_groups(std::move(high));
        read.value = den;
        // The account and memory reads share the same column weights
        // and contribute to one denominator. Only the latter carries
        // the symbolic target.
        for (auto &x : account)
            x = x * a;
        std::rotate(point.begin(), point.begin() + 1, point.begin() + 9);
        accounts.init(l.ports, span(point).first(account_bits), account);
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
        batch.bind(eq, hidden);
    }
};
} // namespace slot::lookup
