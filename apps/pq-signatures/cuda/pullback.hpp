#pragma once
#include "relation.hpp"
namespace pq {
// Compact representation of the transpose. Every compression contributes
// a scalar times the same carry vector. The non-repeated router is explicit.
struct Pullback {
    Layout l;
    vector<F> gate, calls, route;
    F known{};
    Pullback(const Program &p, const Statement &s, const vector<F> &r, F factor,
             const vector<F> &out, const vector<F> &col) : l(p.l) {
        auto low = eq(r.data(), 15);
        calls = eq(r.data() + 15, s.bits - 15);
        const auto &d = p.hash;
        vector<F> h(d.size());
        for (int i = 0; i < l.gates; ++i)
            h[d.v[i]] = h[d.v[i]] + low[i] * factor;
        for (int i = 0; i < 256; ++i) h[d.out[i]] = h[d.out[i]] + out[i];
        for (int i = int(d.ops.size()); i--;) {
            auto &o = d.ops[i];
            auto t = h[d.base + i];
            for (int j = 0; j < o.count; ++j) {
                auto &x = h[o.src[j]];
                x = x + t.times(o.scale[j]);
            }
        }
        gate.assign(h.begin() + d.wbase, h.begin() + d.base);
        route.resize(l.wp * l.copies);
        vector<F> sums(l.copies);
        par(l.copies, [&](int group) {
            const auto &router = p.r;
            vector<F> w(l.wires);
            F total{};
            for (int j = 0; j < l.calls; ++j) {
                const auto &c = router.calls[j];
                F t = calls[group * l.calls + j];
                total = total + t * h[1];
                for (int k = 0; k < 832; ++k) {
                    auto &a = w[c.src[k]];
                    a = a + t * h[2 + k];
                }
                for (int k = 0; k < 256; ++k) {
                    auto &a = w[c.dst + k];
                    a = a - t * out[k];
                }
            }
            for (int j = 0; j < l.rv; ++j) {
                int row = l.calls * l.copies * 32768 + group * l.vp + j;
                auto &a = w[router.v[j]];
                a = a + factor * low[row % 32768] * calls[row / 32768];
            }
            for (auto it = router.ops.rbegin(); it != router.ops.rend(); ++it) {
                const auto &o = *it;
                auto x = w[o.dst];
                switch (o.kind) {
                case Neg:
                    w[1] = w[1] + x;
                    w[o.a] = w[o.a] - x;
                    break;
                case Either:
                    w[o.a] = w[o.a] + x;
                    w[o.b] = w[o.b] + x;
                    break;
                case Add: {
                    auto t = w[o.dst + 1];
                    w[o.dst] = x - t - t;
                    w[o.a] = w[o.a] + t;
                    w[o.b] = w[o.b] + t;
                    w[o.c] = w[o.c] + t;
                    break;
                }
                case Check: {
                    auto t = x - w[o.dst + 1];
                    w[o.a] = w[o.a] + t;
                    w[o.b] = w[o.b] - t;
                    break;
                }
                case Link: break; // witness assignment only, followed by Check
                default: throw std::logic_error("router instruction");
                }
            }
            for (int i = 0; i < l.rw; ++i) route[group * l.wp + i] = w[router.w[i]];
            F offset{};
            for (int i = 0; i < K; ++i) {
                int n = K / l.segments, seg = i / n;
                auto src = s.records.data() + 68 * record(l, group, i % n);
                F x = total + w[1];
                for (int j = 0; j < l.inputs; ++j)
                    if (publicBit(l, src, seg, j)) x = x + w[2 + j];
                offset = offset + col[i] * x;
            }
            sums[group] = offset;
        });
        for (auto x : sums) known = known + x;
        calls.resize(l.calls * l.copies);
    }
    // Evaluate whole degree-64 rings. Coefficients for the two link
    // vectors are moved, never duplicated, from the local router.
    void block(int b, const vector<F> &er, pcs::Eval &dst) const {
        int first = b * H;
        for (int j = 0; j < H; j += 64) {
            int row = first + j, h = row - 2 * H;
            F a = er[j / 64];
            const F *v;
            if (b < 2) {
                if (j >= l.copies * l.link) break;
                v = route.data() + (j / l.link) * l.wp + b * l.link + j % l.link;
            } else if (h < int(calls.size()) * l.gates) {
                a = a * calls[h / l.gates];
                v = gate.data() + h % l.gates;
            } else {
                int i = h - calls.size() * l.gates;
                if (i >= int(route.size())) break;
                if (i % l.wp < 2 * l.link) continue;
                v = route.data() + i;
            }
            for (int k = 0; k < 64; ++k) dst[k] = dst[k] + a * v[k];
        }
    }
};
} // namespace pq
