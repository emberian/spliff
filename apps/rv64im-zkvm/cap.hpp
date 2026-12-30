#pragma once
#include "fraction.hpp"

namespace execution {
using paired::extensionDegree;
// The small top of the tree occupies two sets of base-field planes in the header.
// One batched quadratic relation checks all its gates, eliminating hundreds
// of small sumcheck rounds. Below the cut there is no per-node commitment.
struct Cap {
    int bits, size, base, end;
    paired::Section data{};
    V gate, edge;
    F rho{}, weight{};
    Cap(int levels, int m)
        : bits(levels >= 21   ? 15
               : levels >= 17 ? 14
               : levels >= 15 ? 13
                              : 0),
          size(bits ? 1 << bits : 0), base(bits ? (m + 2 * size - 1) & (-2 * size) : m),
          end(base + 2 * size) {}
    void commit(Sheet &b, const Pair *tree
#ifndef CHECK_ONLY
                ,
                Buf device = nil
#endif
    ) {
        if (!bits)
            return;
        if (b.w.prove)
            b.g.pad(H);
        else
            b.g.n = (b.g.n + H - 1) / H * H;
        data = b.g.take(4 * extensionDegree * size);
        if (!b.w.prove)
            return;
#ifdef RV_METAL_PROVER
        if (device) {
            Batch batch;
            batch.run("rv_capdigits", 12 * size / 128, 1, 1, 128, {device, b.g.data.buffer(b.g.n)},
                      {u32(2 * size), u32(data.off)});
            batch.wait();
            return;
        }
#endif
        vector<i16> dst(data.len());
        par(2 * extensionDegree, [&](int j) {
            for (int i = 1; i < 2 * size; i++) {
                auto f = j < extensionDegree ? tree[i].x : tree[i].y;
                i64 v = paired::component(f, j % extensionDegree);
                int p = j * 2 * size + i;
                for (int d = 0; d < 4; d++) {
                    i16 digit = i16(v);
                    dst[(p / 64 * 4 + d) * 64 + p % 64] = digit;
                    v = (v - digit) >> 16;
                }
            }
        });
        b.g.data.io(true, data.off, dst.data(), dst.size());
    }
#ifdef RV_DISCRETE
    Buf deviceTree = nil, devicePairs = nil;
    Pair startDevice() {
        int n = 256 + size/256;
        Shared<Pair> axes(n+1), partial(size/128);
        auto fill = [&](int offset, span<const F> g, span<const F> e) {
            auto w = build_eq_fp3(g), v = build_eq_fp3(e);
            for (size_t i=0; i<w.size(); ++i)
                axes[offset+i] = {w[i], v[i]};
        };
        fill(0, span(gate).first(8), span(edge).first(8));
        fill(256, span(gate).subspan(8), span(edge).subspan(8));
        axes[n] = {weight, rho};
        Batch batch;
        batch.run("rv_capstart", size/128, 1, 1, 128, {deviceTree, axes, devicePairs, partial},
                  {u32(size), u32(base), u32(n)});
        batch.wait();
        Pair at{};
        for (size_t i=0; i<partial.n; ++i)
            at = at + partial[i];
        return at;
    }
#endif
    void start(Sheet &b, Gkr &gkr, const Pair *tree, Pair *pairs) {
        if (!bits)
            return;
        spliff::SampleFp3 gen(b.c.tr.draw("rv64/fraction/cap/v7"));
        weight = gen.field();
        rho = gen.field();
        for (int j = 0; j < bits; j++) {
            gate.push_back(gen.field());
            edge.push_back(gen.field());
        }
        Pair at{};
#ifdef RV_DISCRETE
        if (deviceTree) at = startDevice();
        else
#endif
        if (b.w.prove) {
            V w = build_eq_fp3(gate), e = build_eq_fp3(edge);
            array<Pair, 32> sums{};
            par(32, [&](int j) {
                for (int i = j * size / 32; i < (j + 1) * size / 32; i++) {
                    sums[j] = sums[j] + tree[size + i] * e[i];
                    Pair a = i ? tree[2 * i] : Pair{}, d = tree[2 * i + 1];
                    F scale = weight * w[i];
                    pairs[base + 2 * i] = {a.x * scale, d.y};
                    pairs[base + 2 * i + 1] = {a.y * scale, d.x + rho * d.y};
                }
            });
            for (auto p : sums)
                at = at + p;
        }
        gkr.point = edge;
        gkr.num = gkr.send(b, at.x);
        gkr.den = gkr.send(b, at.y);
    }

    // Plane coordinates split into a 64-value ring, 256 four-digit
    // rings in a block, and whole blocks. The verifier contracts the
    // corresponding three tensors separately.
    using Axes = vector<Pair>;
    static V expand(span<const Pair> axes) {
        V v(1ull << axes.size());
        v[0] = F::one();
        int n = 1;
        for (auto [x, y] : axes) {
            for (int j = 0; j < n; j++) {
                v[n + j] = v[j] * y;
                v[j] = v[j] * x;
            }
            n *= 2;
        }
        return v;
    }
    void bind(paired::System &eq, Linear &terms, const paired::Product &product, F init, F x, F y) const {
        if (!bits)
            return;
        auto r = span(product.r).first(product.bits);
        F one = F::one(), high = one;
        for (int j = bits + 1; j < product.bits; j++)
            high = high * ((base >> j & 1) ? r[j] : one - r[j]);
        auto rootX = eq.rng.field(), rootY = eq.rng.field(), edgeX = eq.rng.field(), edgeY = eq.rng.field();
        terms = terms + Linear(0) * rootX + Linear(1) * rootY + Linear(3) * edgeX + Linear(4) * edgeY;
        // Per-node linear weights for numerator and denominator.
        bool onDevice = false;
#ifdef RV_METAL_PROVER
        onDevice = eq.deviceLinear;
        auto tensors = onDevice ? std::make_shared<Shared<Pair>>(5 * 17) : nullptr;
        u32 count = 0;
#endif
        vector<Pair> coeff(eq.point || onDevice ? 0 : 2 * size);
        auto add = [&](Axes a, Pair c) {
#ifdef RV_METAL_PROVER
            if (onDevice) {
                require(count < 5 && a.size() == size_t(bits + 1) && bits < 16, "cap tensors");
                std::copy(a.begin(), a.end(), tensors->p + 17 * count);
                (*tensors)[17 * count++ + 16] = c;
                return;
            }
#endif
            if (!eq.point) {
                auto v = expand(a);
                for (int i = 0; i < 2 * size; i++)
                    coeff[i] = coeff[i] + c * v[i];
                return;
            }
            auto p = eq.point;
            auto low = expand(span(a).first(6)), mid = expand(span(a).subspan(6, 8)),
                 hi = expand(span(a).subspan(14));
            F u{}, v{};
            for (int j = 0; j < 64; j++)
                u = u + low[j] * p->lo[j];
            for (int j = 0; j < 256; j++)
                v = v + mid[j] * p->planes[1][4 * j];
            for (int j = 0; j < 2 * extensionDegree; j++) {
                F z{};
                for (size_t k = 0; k < hi.size(); k++)
                    z = z + hi[k] * p->high[data.off / H + j * hi.size() + k];
                p->value = p->value + u * v * z * paired::basis(j < extensionDegree ? c.x : c.y, j % extensionDegree);
            }
        };
        Axes root(bits + 1, {one, {}});
        root[0] = {{}, one};
        add(root, {F{} - rootX, F{} - rootY});
        Axes parents, boundary, left{{one, {}}}, right{{{}, one}};
        for (int j = 0; j < bits; j++) {
            F a = gate[j], d = r[j + 1];
            parents.push_back({one - a, a});
            boundary.push_back({one - edge[j], edge[j]});
            left.push_back({(one - a) * (one - d), a * d});
            right.push_back({one - d, d});
        }
        parents.push_back({one, {}});
        boundary.push_back({{}, one});
        add(boundary, {F{} - edgeX, F{} - edgeY});
        add(parents, {init * weight, init * weight * rho});
        add(left, {x * high * weight * (one - r[0]), x * high * weight * r[0]});
        add(right, {y * high * r[0], y * high * (one - r[0] + rho * r[0])});
#ifdef RV_METAL_PROVER
        if (onDevice) {
            eq.deviceTerms.push_back({eq.local(data), [tensors, count, width = 2 * size, off = eq.local(data).off, n = bits + 1](Buf q) {
                                          Batch batch;
                                          batch.run("rv_capweights", width / 128, 1, 1, 128, {*tensors, q},
                                                    {u32(width), u32(off), u32(n), count});
                                          batch.wait();
                                      }});
            return;
        }
#endif
        if (!eq.point) {
            int width = 2 * size;
            eq.ringsOf(data, [width, c = std::move(coeff)](int i, F *v) {
                int plane = 64 * i / width;
                for (int k = 0; k < 64; k++) {
                    auto a = c[(64 * i + k) % width];
                    v[k] = paired::basis(plane < extensionDegree ? a.x : a.y, plane % extensionDegree);
                }
            });
        }
    }
};
} // namespace execution
