#pragma once
#include "kernels.hpp"
#include "libra.hpp"
struct Claim {
    array<i64, T> lin{};
    array<i64, T * T> gram{};
    Claim(const u32 *g, const Alpha &a, int n) {
        i64 ga[K][T] = {};
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < K; j++) {
                require(g[i * K + j] == g[j * K + i] && g[i * K + j] <= u32(n), "V2 Gram symmetry/range");
                for (int k = 0; k < T; k++)
                    ga[i][k] += i64(g[i * K + j]) * a[j * T + k];
            }
            for (int j = 0; j < T; j++) {
                lin[j] += i64(g[i * K + i]) * a[i * T + j];
                for (int k = 0; k < T; k++)
                    gram[j * T + k] += ga[i][k] * a[i * T + j];
            }
        }
    }
};
struct Vec {
    int v[T];
};
static Vec sigma(const Alpha &a) {
    Vec z{};
    for (int i = 0; i < K * T; i++)
        z.v[i % T] += a[i];
    return z;
}
// Per-opening affine evaluation with constants lifted to sigma.
static void evaluate(const Shape &s, int i, const i16 *z, Vec sig, Vec *buf) {
    buf[0] = {};
    buf[1] = sig;
    const auto &c = s.c;
    for (size_t j = 2; j < c.nodes.size(); j++) {
        auto p = c.nodes[j];
        auto t = buf[j].v;
        if (p.w >= 0) {
            auto src = z + ((i / 64 * c.w + p.w) * 64 + i % 64) * T;
            for (int k = 0; k < T; k++)
                t[k] = src[k];
        } else if (p.op == Circuit::Plus) {
            for (int k = 0; k < T; k++)
                t[k] = buf[p.x].v[k] + buf[p.y].v[k];
        } else
            for (int k = 0; k < T; k++)
                t[k] = buf[p.x].v[k] - buf[p.y].v[k];
    }
}
static void exact(const Shape &s, const Alpha &a, const i16 *z, const Claim &target) {
    struct Part {
        i64 lin[T] = {};
        i64 gram[T * T] = {};
        bool bad = false;
    };
    Vec sig = sigma(a);
    int v = s.c.cone.size();
    int tile = std::max(1, 65536 / v);
    vector<Part> parts((s.h + tile - 1) / tile);
    par(parts.size(), [&](int p) {
        int len = std::min(tile, s.h - tile * p);
        auto &res = parts[p];
        vector<Vec> buf(s.c.nodes.size());
        vector<double> x(len * v * T);
        double g[T * T];
        size_t j = 0;
        for (int i = 0; i < len; i++) {
            evaluate(s, p * tile + i, z, sig, buf.data());
            for (int id : s.c.cone)
                for (int k = 0; k < T; k++) {
                    int value = buf[id].v[k];
                    res.bad |= value < -32512 || value > 32512;
                    res.lin[k] += value;
                    x[j++] = value;
                }
        }
        if (res.bad)
            return;
        // At most 65536 terms, |term|<=32512^2. All partial sums fit 46 bits.
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, T, T, len * v, 1, x.data(), T, x.data(), T, 0, g,
                    T);
        for (int j = 0; j < T * T; j++)
            res.gram[j] = i64(g[j]);
    });
    array<i64, T> l{};
    array<i64, T * T> g{};
    for (auto &p : parts) {
        require(!p.bad, "affine range");
        for (int j = 0; j < T; j++)
            l[j] += p.lin[j];
        for (int j = 0; j < T * T; j++)
            g[j] += p.gram[j];
    }
    require(l == target.lin, "V6 affine linear term");
    require(g == target.gram, "V7 exact Gram");
}
struct Wide {
    i128 a = 0, b = 0, c = 0;
    void add(E e, i64 n) {
        a += i128(e.a) * n;
        b += i128(e.b) * n;
        c += i128(e.c) * n;
    }
    static u64 reduce(i128 x) { return fromSigned(x); }
    E finish() const { return {reduce(a), reduce(b), reduce(c)}; }
};
struct Pair {
    E l, r;
    Pair operator+(Pair b) const { return {l + b.l, r + b.r}; }
    Pair operator-(Pair b) const { return {l - b.l, r - b.r}; }
    Pair scale(E e) const { return {l * e, r * e}; }
    E product() const { return l * r; }
    bool operator==(const Pair &) const = default;
};
struct Round {
    E p0, p1, quad;
    bool valid() const { return p0.valid() && p1.valid() && quad.valid(); }
    E at(E x) const { return p0 + x * (p1 - p0 + (x - one) * quad); }
};
struct Mix {
    E a[T], b[T], gamma;
    explicit Mix(Hash h) {
        Coins c(h, "two-sided");
        for (int i = 0; i < T; i++)
            a[i] = c.next(), b[i] = c.next();
        gamma = c.next();
    }
    E start(const Claim &g) const {
        E y{};
        for (int j = 0; j < T; j++)
            for (int k = 0; k < T; k++)
                y = y + (a[j] * b[k]).signedTimes(g.gram[j * T + k]);
        for (int j = 0; j < T; ++j)
            y = y - (gamma * a[j]).signedTimes(g.lin[j]);
        return y;
    }
    E combined(Pair p) const { return p.l * (p.r - gamma); }
    template <class I> Pair dot(const I *z) const {
        Wide x, y;
        for (int j = 0; j < T; j++) {
            x.add(a[j], z[j]);
            y.add(b[j], z[j]);
        }
        return {x.finish(), y.finish()};
    }
};
static int padded(int x) {
    return std::bit_ceil(unsigned(x));
}
static E challenge(Hash &h, Round p) {
    h.bytes("quadratic", 10);
    h.put(p);
    return Coins(h, "r").next();
}
// Prove the polynomial identity for the rank-one contraction of V'^t V'.
// Layout [wire][padded row]. Implicit zero padding in the last dimension
// of the cube is handled by pairing a missing neighbor with (0,0).
static vector<Round> sumcheck(const Shape &s, const Alpha &a, const i16 *z, Hash h,
                              const Key &key, Libra<E> &mask, Libra<E>::Opening &opening) {
    Mix mix(h);
    Vec sig = sigma(a);
    int v = s.c.cone.size(), height = padded(s.h);
    int n = height * v;
    vector<Pair> cur(n), next((n + 1) / 2);
    par((s.h + 15) / 16, [&](int chunk) {
        vector<Vec> buf(s.c.nodes.size());
        for (int i = chunk * 16; i < std::min(s.h, (chunk + 1) * 16); i++) {
            evaluate(s, i, z, sig, buf.data());
            for (int j = 0; j < v; j++)
                cur[j * height + i] = mix.dot(buf[s.c.cone[j]].v);
        }
    });
    vector<Round> proof;
    vector<E> point;
    int bits = std::bit_width(unsigned(n - 1));
    while (n > 1) {
        int m = (n + 1) / 2;
        vector<Round> partial((m + 8191) / 8192);
        auto each = [&](auto f) {
            par(partial.size(), [&](int k) {
                for (int i = k * 8192; i < std::min(m, (k + 1) * 8192); i++)
                    f(k, i, cur[2 * i], 2 * i + 1 < n ? cur[2 * i + 1] : Pair{});
            });
        };
        each([&](int k, int, Pair x, Pair y) {
            auto &p = partial[k];
            p.p0 = p.p0 + mix.combined(x);
            p.p1 = p.p1 + mix.combined(y);
            p.quad = p.quad + (y - x).product();
        });
        Round p{};
        for (auto q : partial)
            p = {p.p0 + q.p0, p.p1 + q.p1, p.quad + q.quad};
        int i = proof.size();
        mask.mask(i, bits - i - 1, p.p0, p.p1, p.quad);
        proof.push_back(p);
        E r = challenge(h, p);
        point.push_back(r);
        mask.advance(i, r);
        each([&](int, int i, Pair x, Pair y) { next[i] = x + (y - x).scale(r); });
        cur.swap(next);
        n = m;
    }
    mask.open(key, h, point, opening);
    return proof;
}
static vector<E> equality(const vector<E> &r, int start, int n) {
    vector<E> v(1, one);
    while (int(v.size()) < n) {
        E x = r.at(start++);
        int m = v.size();
        v.resize(2 * m);
        for (int i = 0; i < m; i++) {
            v[m + i] = v[i] * x;
            v[i] = v[i] - v[m + i];
        }
    }
    return v;
}
static Pair transposeTie(const Shape &s, const Alpha &a, const i16 *z, const Mix &mix, const vector<E> &r) {
    auto &c = s.c;
    auto er = equality(r, 0, s.h), ev = equality(r, std::countr_zero(unsigned(padded(s.h))), c.cone.size());
    vector<E> grad(c.nodes.size()), w(c.w);
    for (size_t i = 0; i < c.cone.size(); i++)
        grad[c.cone[i]] = grad[c.cone[i]] + ev[i];
    // Affine reverse accumulation yields both L^t eq and c^t eq.
    for (int i = int(c.nodes.size()) - 1; i >= 2; i--) {
        auto n = c.nodes[i];
        if (n.w >= 0)
            w[n.w] = grad[i];
        else {
            grad[n.x] = grad[n.x] + grad[i];
            grad[n.y] = n.op == Circuit::Plus ? grad[n.y] + grad[i] : grad[n.y] - grad[i];
        }
    }
    vector<Pair> part(s.h / 64);
    par(part.size(), [&](int b) {
        Pair acc{};
        for (int j = 0; j < c.w; j++) {
            // Precontract the 64 consecutive steps before applying the wire weight.
            Wide row[T];
            auto x = z + (b * c.w + j) * 64 * T;
            for (int i = 0; i < 64; i++)
                for (int k = 0; k < T; k++)
                    row[k].add(er[b * 64 + i], x[i * T + k]);
            Pair y{};
            for (int k = 0; k < T; k++) {
                auto t = row[k].finish();
                y.l = y.l + mix.a[k] * t;
                y.r = y.r + mix.b[k] * t;
            }
            acc = acc + y.scale(w[j]);
        }
        part[b] = acc;
    });
    E sum{};
    for (int i = 0; i < s.h; i++)
        sum = sum + er[i];
    Pair total = mix.dot(sigma(a).v).scale(grad[1] * sum);
    for (auto p : part)
        total = total + p;
    return total;
}
static void verifyLeaf(const Shape &s, const Alpha &a, const i16 *z, const Claim &g, Hash h,
                       const vector<Round> &proof, const Key &key, const Libra<E>::Opening &opening) {
    Mix mix(h);
    E y = mix.start(g);
    vector<E> r;
    for (auto p : proof) {
        require(p.valid() && p.p0 + p.p1 == y, "sumcheck recurrence");
        r.push_back(challenge(h, p));
        y = p.at(r.back());
    }
    require(Libra<E>::verify(key, h, r, opening), "Libra terminal opening");
    require(y == mix.combined(transposeTie(s, a, z, mix, r)) + opening.value[0], "sumcheck L^t terminal");
}
