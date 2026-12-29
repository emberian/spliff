#pragma once
#include "private.hpp"
#include "cap.hpp"

namespace execution {
// The reverse sweep has a single stopping rule: committed coordinates.
// For example, an ADD result or a state bus signal can be a linear
// combination of several wires. Only W coordinates survive this pass.
struct Pullback {
    const Table &t;
    V a;
    explicit Pullback(const Table &t) : t(t), a(t.c.nodes.size()) {}
    void add(const Form &form, const V &keys, F scale) {
        for (auto &p : form.parts) {
            F v = scale * keys[p.key].times(p.scale);
            for (int bit : p.bits) {
                a[bit] = a[bit] + v;
                v = v + v;
            }
        }
    }
    F attach(paired::Tensor &map, const V &lanes) {
        V w(t.c.w);
        for (int j = int(a.size()); j-- > 2;) {
            auto n = t.c.nodes[j];
            if (n.w >= 0)
                w[n.w] = a[j];
            else {
                a[n.x] = a[n.x] + a[j];
                a[n.y] = n.op == Circuit::Plus ? a[n.y] + a[j] : a[n.y] - a[j];
            }
        }
        if (!w.empty())
            map.add(t.woff, std::move(w), lanes);
        return a[1] * paired::total(lanes);
    }
};
inline F prefix(span<const F> point, int count) {
    if (count == 1 << point.size())
        return F::one();
    F v{}, weight = F::one();
    for (int i = int(point.size()); i-- > 0;) {
        if (count >> i & 1) {
            v = v + weight * (F::one() - point[i]);
            weight = weight * point[i];
        } else
            weight = weight * (F::one() - point[i]);
    }
    return v;
}
// Restrict the equality tensor to the contiguous gate interval occupied
// by this table. Tiny runs need no allocation proportional to the trace.
inline V interval(span<const F> r, int base, int size) {
    V v(size);
    for (int i = 0; i < size;) {
        int at = base + i, step = std::bit_floor(unsigned(size - i));
        if (at)
            step = std::min(step, at & -at);
        int log = paired::lg(step);
        F x = F::one();
        for (int j = log; j < int(r.size()); j++)
            x = x * ((at >> j & 1) ? r[j] : F::one() - r[j]);
        v[i] = x;
        for (int j = 0; j < log; j++)
            for (int k = i; k < i + (1 << j); k++) {
                auto product = v[k] * r[j];
                v[k + (1 << j)] = product;
                v[k] = v[k] - product;
            }
        i += step;
    }
    return v;
}
inline Pair reverse(Sheet &b, const Plan &s) {
    auto r = span(b.leaf.r).first(b.leaf.bits);
    F constant{};
    for (auto &t : s.tables)
        if (!t.c.cone.empty()) {
            int bits = paired::lg(t.lanes);
            auto lanes = build_eq_fp3(r.first(bits)),
                 gate = interval(r.subspan(bits), t.voff >> bits, t.c.cone.size());
            Pullback p(t);
            for (size_t i = 0; i < t.c.cone.size(); i++) {
                int ref = t.c.cone[i];
                p.a[ref] = p.a[ref] + gate[i];
            }
            constant = constant + p.attach(b.maps.front(), lanes);
        }
    Pair known{};
    for (auto col : b.col)
        known = known + col * constant;
    known.y = known.y - b.gamma * prefix(r, s.n);
    return known;
}
struct Bus {
    const Plan &s;
    string fault;
    Gkr gkr;
    Cap cap;
#ifndef CHECK_ONLY
    // Product pairs. Device tables write their ranges in place. The host
    // fills the cap, the GKR endpoints and the small tables.
    std::unique_ptr<Shared<Pair>> pairs;
    vector<array<size_t, 2>> deviceRanges;
    std::unique_ptr<Workspace> work;
#endif
    paired::Product product;
    V key, powers, columns, scales, lanes;
    V y = V(K), col, point;
    F z{}, combine{}, numerator{}, denominator{}, ma{}, mb{}, mc{};
    explicit Bus(const Plan &s, string fault)
        : s(s), fault(fault), gkr(s.bus * K), cap(gkr.levels, s.mul * K), product(cap.end + K) {}
    void commit(Sheet &b, Planes &planes) {
        gkr.reserve(b, cap.bits);
        product.reserve(b.g, b.w.prove);
        spliff::SampleFp3 gen(b.c.tr.draw("rv64/tuples/v7"));
        z = gen.field();
        for (int j = 0; j < 68; j++)
            key.push_back(gen.field());
        F r = gen.field(), v = F::one();
        for (int j = 0; j < 8; j++) {
            powers.push_back(v);
            v = v * r;
        }
        for (int j = 0; j < K; j++)
            columns.push_back(gen.field());
        for (int j = 0; j < s.mul; j++)
            scales.push_back(gen.field());
        for (int j = 0; j < s.tables.front().lanes; j++)
            lanes.push_back(gen.field());
#ifndef CHECK_ONLY
        {
            pairs = std::make_unique<Shared<Pair>>(cap.end + K);
#ifndef RV_DISCRETE
            std::fill_n(pairs->p, pairs->n, Pair{});
#endif
            int size = s.bus * K;
            work = std::make_unique<Workspace>(size);
            auto &ws = *work;
            if (cap.bits)
                ws.top = 2 * cap.size;
            auto leaves = ws.tree.p + size;
            bool resident=gpu && fault.empty();
            if(resident) {
                Batch batch;
                batch.run("rv_neutral",size/128,1,1,128,{ws.tree},{u32(size)});
                batch.wait();
            } else std::fill_n(leaves, size, Pair{{}, F::one()});
            for (size_t i = 0; i < s.tables.size(); i++) {
                auto &t = s.tables[i];
                auto &aux = planes.taps[i];
                int h = t.lanes;
                V coeff;
                for (size_t j = 0; j < t.ports.size(); j++)
                    for (auto &p : t.ports[j].value.parts)
                        coeff.push_back(key[p.key].times(p.scale));
                for (auto &p : t.products)
                    for (auto f : {&p.a, &p.b, &p.result})
                        for (auto &part : f->parts)
                            coeff.push_back(powers[part.key].times(part.scale));
                if(resident) {
                    using Descriptor=array<u32,4>;
                    Shared<Descriptor> ports(t.ports.size()),forms(std::max<size_t>(1,t.products.size()));
                    Shared<u32> frequency(t.kind==Bytes?2*h*K:1);
                    if(t.kind==Bytes) memcpy(frequency.p,planes.freq.data(),frequency.size());
                    else frequency[0]=0;
                    u32 off=0;
                    for(size_t j=0;j<t.ports.size();j++){
                        auto &p=t.ports[j];
                        u32 start=off;
                        off+=p.value.parts.size();
                        ports[j]={start,off,u32(aux.live),u32(p.sign)};
                    }
                    coeff.insert(coeff.begin(),z);
                    for(size_t j=0;j<t.products.size();j++){
                        auto &p=t.products[j];
                        u32 first=off;
                        off+=p.a.parts.size();
                        u32 second=off;
                        off+=p.b.parts.size();
                        forms[j]={first,second,off,u32(coeff.size())};
                        off+=p.result.parts.size();
                        coeff.push_back(scales[t.poff+j*h]);
                    }
                    u32 weight=coeff.size();
                    if(!t.products.empty()){
                        coeff.insert(coeff.end(),columns.begin(),columns.end());
                        coeff.insert(coeff.end(),lanes.begin(),lanes.begin()+h);
                    }
                    Shared<F> v(coeff.size());
                    std::copy(coeff.begin(),coeff.end(),v.p);
                    Batch batch;
                    u32 rows=K*h;
                    batch.run("rv_leaves",rows/128*ports.n,1,1,128,{*aux.data,ports,v,ws.tree,frequency},
                              {rows,u32(size+t.boff*K),u32(t.kind==Bytes)});
                    if(!t.products.empty()){
                        batch.run("rv_products",rows/128*forms.n,1,1,128,{*aux.data,forms,v,*pairs},
                                  {rows,u32(t.poff*K),weight});
                        deviceRanges.push_back({size_t(t.poff)*K,size_t(rows)*forms.n});
                    }
                    batch.wait();
                    aux.data.reset();
                    continue;
                }
                auto compute = [&](int k) {
                    for (int lane = 0; lane < h; lane++) {
                        int idx = k * h + lane, off = 0;
                        auto eval = [&](const Form &f) {
                            u128 a = 0, b = 0, c = 0;
                            for (int j = 0; j < int(f.parts.size()); j++, off++) {
                                u64 value = (*aux.data)[size_t(off) * h * K + idx];
                                auto x = coeff[off];
                                a += u128(value) * x.a;
                                b += u128(value) * x.b;
                                c += u128(value) * x.c;
                            }
                            return F{red(a), red(b), red(c)};
                        };
                        int j = t.boff + lane;
                        for (auto &p : t.ports) {
                            i64 mass = idx < aux.live ? p.sign : 0;
                            if (fault == "activity" && t.active && !t.base && !idx)
                                mass = 0;
                            if (p.frequency)
                                mass *= planes.freq[idx][(j - t.boff) / h];
                            leaves[j * K + k] = {F::from(mass), z + eval(p.value)};
                            j += h;
                        }
                        j = t.poff + lane;
                        for (auto &p : t.products) {
                            auto x = eval(p.a), y = eval(p.b);
                            off += p.result.parts.size();
                            (*pairs)[j * K + k] = {x * columns[k] * scales[j - lane] * lanes[lane], y};
                            j += h;
                        }
                    }
                };
                par(K, compute);
                aux.data.reset();
            }
            if (fault == "factor")
                leaves[0].y = leaves[0].y + F::one();
            if (fault == "mport")
                (*pairs)[0] = {};
#ifdef RV_DISCRETE
            if (resident && cap.bits) {
                ws.top = 2;
                cap.deviceTree = ws.tree.b;
                cap.devicePairs = pairs->b;
                deviceRanges.push_back({size_t(cap.base), size_t(2*cap.size)});
            } else if (!cap.bits) ws.top = 2*size;
#endif
            ws.root(size);
            if (fault == "cap") {
                require(cap.bits > 0, "control needs a tree cap");
                ws.tree[3].x = ws.tree[3].x + F::one();
            }
            cap.commit(b, ws.tree.p, gpu && fault != "cap" ? ws.tree.b : nil);
        }
#else
        (void)planes;
        cap.commit(b, nullptr);
#endif
    }
    void sumcheck(Sheet &b) {
        int n = cap.end + K;
        F actual{};
#ifndef CHECK_ONLY
        gkr.run(b, fault, [&] { cap.start(b, gkr, work->tree.p, pairs->p); }, *work);
#ifdef RV_DISCRETE
        cap.deviceTree = cap.devicePairs = nil;
#endif
        work.reset();
        for (int i = 0; i < int(gkr.products.size()); i++) {
            auto &[a, d] = gkr.products[i];
            (*pairs)[cap.end + i] = {a.apply(gkr.raw), d.apply(gkr.raw)};
        }
        bool reduced = false;
#ifdef RV_DISCRETE
        if (gpu) {
            // Only the host-written ranges cross to the device. The sum of
            // all products is the first reduction of the resident list.
            std::sort(deviceRanges.begin(), deviceRanges.end());
            size_t pos = 0;
            for (auto [off, len] : deviceRanges) {
                require(off >= pos, "overlapping product ranges");
                pairs->b->upload(pos * sizeof(Pair), (off - pos) * sizeof(Pair));
                pos = off + len;
            }
            pairs->b->upload(pos * sizeof(Pair), (n - pos) * sizeof(Pair));
            int groups = paired::ceildiv(n, 1024);
            Shared<paired::Round> partial(groups);
            Batch batch;
            batch.run("leaf_reduce", groups, 1, 1, 128, {*pairs, partial}, {u32(n / 2)});
            batch.wait();
            for (int j = 0; j < groups; j++)
                actual = actual + partial[j].at0 + partial[j].at1;
            reduced = true;
        }
#endif
        if (!reduced) {
            array<F, K> sums{};
            par(K, [&](int j) {
                for (int i = j * (n / K); i < (j + 1) * (n / K); i++)
                    sums[j] = sums[j] + (*pairs)[i].prod();
            });
            actual = paired::total(sums);
        }
        struct Load {
            Shared<Pair> &list;
            void operator()(size_t off, span<Pair> dst) const {
                std::copy_n(list.p + off, dst.size(), dst.data());
            }
            void device(Buf dst) const {
#ifdef RV_DISCRETE
                dst->prepare(false);
                driver(cuMemcpyDtoDAsync(dst->device, list.b->device, list.size(), nullptr));
#else
                memcpy(dst.contents, list.p, list.size());
#endif
            }
        };
        product.run(b.c, actual, n, Load{*pairs});
#else
        gkr.run(b, fault, [&] { cap.start(b, gkr, nullptr, nullptr); });
        product.run(b.c, actual, n, [](size_t, span<Pair>) {});
#endif
    }
    void maps(Sheet &b, const Layout &layout) {
        auto r = span(gkr.point);
        col = build_eq_fp3(r.first(8));
        auto u = span(product.r).first(product.bits);
        point = build_eq_fp3(u.first(8));
        denominator = F::one();
        combine = spliff::SampleFp3(b.c.tr.draw("rv64/fraction/terminal/v7")).field();
        spliff::SampleFp3 gen(b.c.tr.draw("rv64/pins/v7"));
        for (auto &t : s.tables) {
            int h = t.lanes, bits = paired::lg(h);
            auto l = build_eq_fp3(r.subspan(8, bits)),
                 g = interval(r.subspan(8 + bits), t.boff / h, t.ports.size());
            Pullback bus(t);
            V live(r.begin() + 8, r.begin() + 8 + bits);
            live.insert(live.end(), r.begin(), r.begin() + 8);
            auto mass = prefix(live, t.count);
            int start = 0;
            for (auto &port : t.ports) {
                auto x = g[start++];
                if (port.frequency) {
                    auto a = combine * x.times(port.sign);
                    for (int j = 0; j < 24; j++) {
                        bus.a[port.frequency + j] = bus.a[port.frequency + j] + a;
                        a = a + a;
                    }
                } else if (t.active) {
                    // A single committed bit gates every event of this instance.
                    // Matching clock endpoints telescopes to the public retired count.
                    bus.a[t.active] = bus.a[t.active] + combine * x.times(port.sign);
                } else
                    numerator = numerator + mass * x.times(port.sign);
                denominator = denominator + (z - F::one()) * x;
                bus.add(port.value, key, x);
            }
            denominator = denominator + bus.attach(b.maps[1], l);
            if (!t.products.empty()) {
                V low = build_eq_fp3(u.subspan(8, bits)),
                  high = interval(u.subspan(8 + bits), t.poff / h, t.products.size());
                V both = low, weight(lanes.begin(), lanes.begin() + h);
                for (int i = 0; i < h; i++)
                    both[i] = both[i] * weight[i];
                Pullback a(t), d(t), e(t);
                int i = t.poff;
                for (auto &p : t.products) {
                    a.add(p.a, powers, high[(i - t.poff) / h] * scales[i]);
                    d.add(p.b, powers, high[(i - t.poff) / h]);
                    e.add(p.result, powers, scales[i]);
                    i += h;
                }
                ma = ma + a.attach(b.maps[3], both);
                mb = mb + d.attach(b.maps[4], low);
                mc = mc + e.attach(b.maps[5], weight);
            }
            if (!t.pins.empty()) {
                Pullback p(t);
                V w(h);
                for (auto &a : w)
                    a = gen.field();
                for (int j = 0; j < int(t.pins.size()); j++) {
                    auto &[slot, ref] = t.pins[j];
                    V weights(64);
                    for (int bit = 0; bit < 64; bit++) {
                        weights[bit] = gen.field();
                        p.a[ref[bit]] = p.a[ref[bit]] + weights[bit];
                    }
                    for (int i = 0; i < K * h; i++) {
                        auto v = fixedValue(layout, std::min(i, t.count - 1), slot);
                        F x{};
                        while (v) {
                            x = x + weights[std::countr_zero(v)];
                            v &= v - 1;
                        }
                        y[i / h] = y[i / h] + w[i % h] * x;
                    }
                }
                F fixed = p.attach(b.maps[2], w);
                for (auto &a : y)
                    a = a - fixed;
            }
        }
    }
    void bind(paired::System &eq, vector<V> &coeff) const {
        auto [init, x, y0] = product.bind(eq);
        auto den = eq.rng.field(), num = den * combine;
        Linear terms = gkr.target * init + gkr.num * num + gkr.den * den + Linear(0) * eq.rng.field();
        terms.constant = terms.constant - num * numerator - den * denominator;
        auto r = span(product.r).first(product.bits);
        F mass = F::one();
        for (int i = 8; i < product.bits; i++)
            mass = mass * ((cap.end >> i & 1) ? r[i] : F::one() - r[i]);
        for (int i = 0; i < int(gkr.products.size()); i++) {
            auto &[a, d] = gkr.products[i];
            terms = terms + (a * x + d * y0) * (point[i] * mass);
        }
        cap.bind(eq, terms, product, init, x, y0);
        gkr.bind(eq, terms);
        for (int k = 0; k < K; k++) {
            coeff[1][k] = F{} - den * col[k];
            coeff[2][k] = eq.rng.field();
            eq.rhs = eq.rhs + coeff[2][k] * y[k];
            if (s.mul) {
                coeff[3][k] = x * point[k] * columns[k];
                coeff[4][k] = y0 * point[k];
                coeff[5][k] = init * columns[k];
                eq.rhs = eq.rhs - coeff[3][k] * ma - coeff[4][k] * mb - coeff[5][k] * mc;
            }
        }
        if (fault == "eval")
            coeff[1].front() = coeff[1].front() + F::one();
    }
};
} // namespace execution
