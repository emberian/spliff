#pragma once
#include "planes.hpp"

namespace execution {
#ifndef CHECK_ONLY
using Cubic = array<F, 2>;
inline Pair fraction(Pair a, Pair b) {
    return {a.x * b.y + a.y * b.x, a.y * b.y};
}
inline F gate(Pair a, Pair b, F rho) {
    return a.x * b.y + (b.x + rho * b.y) * a.y;
}
struct Workspace {
    Shared<Pair> tree, folded, temp;
    Shared<F> eq, next, challenge{1};
    Shared<Cubic> parts;
    Buf src = nil, dst = nil, weights = nil, scratch = nil;
    Pair *f = nullptr;
    F *e = nullptr;
    int offset = 0;
    // Number of upper nodes the host reads after the reduction.
    int top = 65536;
    Workspace(int n) : tree(2 * n), folded(n / 2), temp(n / 4), eq(n / 2), next(n / 4), parts(1 + n / 2048) {}
    Pair root(int n) {
        if (gpu) {
            Batch batch;
            for (int i = n / 2; i; i /= 2)
                batch.run("rv_fraction", (i + 127) / 128, 1, 1, 128, {tree}, {u32(i), u32(top)});
            batch.wait();
        } else {
            for (int i = n / 2; i; i /= 2)
                par((i + 2047) / 2048, [&](int t) {
                    for (int j = i + t * 2048; j < std::min(2 * i, i + t * 2048 + 2048); j++)
                        tree[j] = fraction(tree[2 * j], tree[2 * j + 1]);
                });
        }
        return tree[1];
    }
    void layer(int size, const V &point) {
        offset = 2 * size;
        src = tree.b;
        dst = folded.b;
        weights = eq.b;
        scratch = next.b;
        f = tree.p + offset;
        e = eq.p;
        if (!gpu || size < 2048) {
            auto v = build_eq_fp3(point);
            std::copy(v.begin(), v.end(), e);
            return;
        }
        auto lo = build_eq_fp3(span(point).first(10)), hi = build_eq_fp3(span(point).subspan(10));
        Shared<F> a(lo.size()), b(hi.size());
        std::copy(lo.begin(), lo.end(), a.p);
        std::copy(hi.begin(), hi.end(), b.p);
        Batch batch;
        batch.run("rv_equal", size / 128, 1, 1, 128, {a, b, eq}, {u32(size), 1024});
        batch.wait();
    }
    Cubic round(int n, F rho) {
        Cubic total{};
        if (gpu && n >= 1024) {
            challenge[0] = rho;
            Batch batch;
            batch.run("rv_cubic", n / 512, 1, 1, 128, {src, weights, parts, challenge},
                      {u32(n), u32(offset)});
            batch.wait();
            for (int i = 0; i < n / 512; i++)
                for (int j = 0; j < 2; j++)
                    total[j] = total[j] + parts[i][j];
        } else {
            int chunks = (n + 511) / 512;
            auto work = [&](int t) {
                Cubic p{};
                for (int i = t * 512; i < std::min(n, t * 512 + 512); i++) {
                    Pair a = f[4 * i], b = f[4 * i + 1], da = f[4 * i + 2] - a, db = f[4 * i + 3] - b;
                    auto weight = e[2 * i] + e[2 * i + 1];
                    p[0] = p[0] + gate(a, b, rho) * weight;
                    p[1] = p[1] + gate(da, db, rho) * weight;
                }
                parts[t] = p;
            };
            if (chunks == 1)
                work(0);
            else
                par(chunks, work);
            for (int j = 0; j < chunks; j++)
                for (int k = 0; k < 2; k++)
                    total[k] = total[k] + parts[j][k];
        }
        return total;
    }
    void fold(int n, F r) {
        if (gpu && n >= 1024) {
            challenge[0] = r;
            Batch batch;
            batch.run("rv_gkr_fold", n / 128, 1, 1, 128, {src, weights, dst, scratch, challenge},
                      {u32(n), u32(offset)});
            batch.wait();
            if (offset) {
                src = folded.b;
                dst = temp.b;
            } else
                std::swap(src, dst);
            offset = 0;
            std::swap(weights, scratch);
            f = (Pair *)src.contents;
            e = (F *)weights.contents;
        } else {
            for (int i = 0; i < n; i++) {
                e[i] = e[2 * i] + (e[2 * i + 1] - e[2 * i]) * r;
                for (int j = 0; j < 2; j++)
                    f[2 * i + j] = f[4 * i + j] + (f[4 * i + 2 + j] - f[4 * i + j]) * r;
            }
        }
    }
};
#endif

// Each scalar sent by GKR is one-time padded. Commit all independent
// pads in the shared header before drawing any layer challenges. The
// reader treats the underlying scalars as affine forms in those pads.
// Only two multiplications per layer remain, plus the root inverse.
// A single masked product proves those together with the M columns.
struct Linear {
    F constant{};
    vector<std::pair<int, F>> terms;
    Linear() = default;
    explicit Linear(int index) { terms.emplace_back(index, F::one()); }
    Linear operator*(F a) const {
        Linear v = *this;
        v.constant = v.constant * a;
        for (auto &e : v.terms)
            e.second = e.second * a;
        return v;
    }
    Linear operator+(const Linear &b) const {
        Linear x = *this;
        x.constant = x.constant + b.constant;
        x.terms.insert(x.terms.end(), b.terms.begin(), b.terms.end());
        return x;
    }
    F apply(const V &v) const {
        F a = constant;
        for (auto &[j, c] : terms)
            a = a + c * v[j];
        return a;
    }
};
struct Gkr {
    V pads, visible, raw, point;
    paired::Section mask{};
    vector<std::pair<Linear, Linear>> products;
    Linear target, num, den;
    int levels;
    explicit Gkr(int n) : levels(paired::lg(n)) {}
    void reserve(Sheet &b, int cut) {
        int count = 3 + 4 * (levels - cut) + levels * (levels - 1) - cut * (cut - 1) + (cut ? 2 : 0);
        mask = b.g.take(paired::extensionDegree * count);
        if (b.w.prove) {
            spliff::Hash h("rv64/fraction/pads/v7");
            h.put(spliff::os_urandom_32());
            spliff::SampleFp3 rng(h);
            for (int j = 0; j < count; j++)
                pads.push_back(rng.field());
            b.g.fields(mask, pads);
        }
    }
    Linear send(Sheet &b, F x) {
        int j = visible.size();
        F y{};
        if (b.w.prove) {
            raw.push_back(x);
            y = x + pads.at(j);
        }
        b.w.field(y);
        b.c.tr.h.put(y);
        visible.push_back(y);
        return Linear(j);
    }
    void run(Sheet &b, [[maybe_unused]] const string &fault, auto start
#ifndef CHECK_ONLY
             ,
             Workspace &ws
#endif
    ) {
        auto random = [&](const char *domain) { return spliff::SampleFp3(b.c.tr.draw(domain)).field(); };
        auto one = F::one();
        Pair root{};
        F inverse{};
#ifndef CHECK_ONLY
        root = ws.tree[1];
        inverse = paired::inverse(root.y);
#endif
        num = send(b, root.x);
        den = send(b, root.y);
        products.emplace_back(den, send(b, inverse));
        start();
        struct Check {
            Linear x, y, z;
        };
        vector<Check> checks;
        for (int level = point.size(); level < levels; level++) {
            auto rho = random("rv64/fraction/mix/v7");
            auto claim = num + den * rho;
            F eq = one;
            V next;
#ifndef CHECK_ONLY
            ws.layer(1 << level, point);
#endif
            for (int j = 0; j < level; j++) {
                array<F, 2> p{};
#ifndef CHECK_ONLY
                int n = 1 << (level - 1 - j);
                p = ws.round(n, rho);
                if (fault == "round" && level == levels - 1 && !j)
                    p[1] = p[1] + one;
#endif
                auto a = send(b, p[0]), c = send(b, p[1]);
                F r = random("rv64/fraction/round/v7");
                // g(X)=eq(z,X) P(X) is cubic. The previous claim is
                // (1-z)P(0)+zP(1), so only P(0) and [X²]P are free.
                F z = point[j], m = one - z - r + (z * r).times(2), t = r * paired::inverse(z);
                claim = (claim * t + a * (one - t) + c * (r * r - r)) * m;
                eq = eq * m;
                next.push_back(r);
#ifndef CHECK_ONLY
                ws.fold(n, r);
#endif
            }
            Pair a{}, d{};
#ifndef CHECK_ONLY
            a = ws.f[0];
            d = ws.f[1];
#endif
            auto ax = send(b, a.x), ay = send(b, a.y), dx = send(b, d.x), dy = send(b, d.y);
            checks.push_back({ax * eq, dy, claim});
            checks.push_back({ay * eq, dx + dy * rho, {}});
            auto r = random("rv64/fraction/child/v7");
            num = ax * (one - r) + dx * r;
            den = ay * (one - r) + dy * r;
            next.insert(next.begin(), r);
            point = std::move(next);
        }
        spliff::SampleFp3 rng(b.c.tr.draw("rv64/fraction/batch/v7"));
        target.constant = one;
        F w{};
        for (size_t j = 0; j < checks.size(); j++) {
            if (!(j & 1))
                w = rng.field();
            products.emplace_back(checks[j].x * w, checks[j].y);
            target = target + checks[j].z * w;
        }
    }
    // Add sum_i c_i (visible_i - pad_i) + constant = 0.
    void bind(paired::System &eq, const Linear &x) const {
        V coeff(visible.size());
        for (auto &[i, w] : x.terms)
            coeff[i] = coeff[i] - w;
        V weights(mask.n);
        for (int i = 0; i < int(coeff.size()); i++)
            for (int j = 0; j < paired::extensionDegree; j++)
                weights[paired::extensionDegree * i + j] = paired::basis(coeff[i], j);
        eq.table(mask, std::move(weights));
        eq.rhs = eq.rhs - x.apply(visible);
    }
};
} // namespace execution
