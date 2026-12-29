#pragma once
#include "leaf.hpp"

#include "bus_terms.hpp"

struct FoldRow {
    const Shape &s;
    const i16 *z;
    int lane, t, h;
    int operator()(int wire) const {
        if (wire < 0)
            return wire == -2 ? h : 0;
        return z[coordinate(s, lane, wire) * T + t];
    }
};

// A pair (N,D) represents N/D. Reject a zero root D, which also
// excludes every leaf pole. No committed prefix or inverse witnesses.
struct Fraction {
    E n{}, d{};
    bool valid() const { return n.valid() && d.valid(); }
    Fraction operator-(Fraction b) const { return {n - b.n, d - b.d}; }
    Fraction at(Fraction b, E t) const { return {n + t * (b.n - n), d + t * (b.d - d)}; }
    Fraction merge(Fraction b) const { return {n * b.d + d * b.n, d * b.d}; }
    E mix(E beta) const { return n + beta * d; }
};
struct Children {
    Fraction l, r;
    E eval(E beta) const { return l.merge(r).mix(beta); }
    Children at(Children b, E t) const { return {l.at(b.l, t), r.at(b.r, t)}; }
    Children operator-(Children b) const { return {l - b.l, r - b.r}; }
};
static_assert(sizeof(Children) == 96);
static E eqBit(E x, E y) { return (one - x) * (one - y) + x * y; }

struct LogUp {
    const Shape &s;
    const Ports &ports;
    Factors coeff;
    int height, bits;
    vector<E> lane, port, column;
    array<E, K> ye{};
    LogUp(const Shape &s, const Ports &p, Hash h)
        : s(s), ports(p), coeff(h), height(padded(s.h)),
          bits(std::countr_zero(unsigned(height * K * 16))) {}

    // Index order (little endian) is port, lane, column. Two dummy ports
    // and the absent lanes of the last block contribute 0/1.
    void weights(const vector<E> &point) {
        port = equality(point, 0, 16);
        lane = equality(point, 4, height);
        column = equality(point, bits - 8, K);
    }
    template <class Row> E row(Row x) const {
        E v{};
        for (size_t j = 0; j < ports.cells.size(); ++j)
            v = v + port[j] * factor(coeff, ports.cells[j], x);
        return v;
    }
    E dummy() const {
        E real{}, mass{};
        for (size_t i = 0; i < ports.cells.size(); ++i)
            real = real + port[i];
        for (int i = 0; i < s.h; ++i)
            mass = mass + lane[i];
        return one - real * mass;
    }
#ifndef CHECK_ONLY
    using Tree = vector<vector<Fraction>>;
    Tree build(const u32 *w, const string &fault) const {
        Tree layers(bits + 1);
        auto &leaves = layers[bits];
        leaves.resize(size_t(1) << bits, Fraction{{}, one});
        par(K, [&](int k) {
            auto dst = leaves.data() + k * height * 16;
            for (int l = 0; l < s.h; ++l) {
                PackedRow x{s, w, l, k};
                for (size_t j = 0; j < ports.cells.size(); ++j)
                    dst[16 * l + j] = {j & 1 ? E{} - one : one, factor(coeff, ports.cells[j], x)};
            }
        });
        if (fault == "factor")
            leaves[0].d = leaves[0].d + one;
        for (int d = bits - 1; d >= 0; --d) {
            auto &dst = layers[d], &src = layers[d + 1];
            dst.resize(1 << d);
            par((dst.size() + 4095) / 4096, [&](int b) {
                for (size_t j = b * 4096; j < std::min(dst.size(), size_t(b + 1) * 4096); ++j)
                    dst[j] = src[2 * j].merge(src[2 * j + 1]);
            });
        }
        return layers;
    }
#endif
    // The known equality polynomial is kept outside each quadratic
    // message. Prefix factors are accumulated only at the verifier.
    template <class IO> void proveOrRead(IO &f, Hash &h, const u32 *w, const string &fault) {
        Fraction root{};
#ifndef CHECK_ONLY
        Tree layers;
        if (!f.read) {
            layers = build(w, fault);
            root = layers[0][0];
        }
#else
        (void)w;
        (void)fault;
#endif
        f.item(root);
        h.put(root);
        if (f.read)
            require(root.valid() && root.d != E{} && root.n == E{}, "LogUp MemCheck balance");
        vector<E> point;
        Fraction parent = root;
        for (int d = 0; d < bits; ++d) {
            h.put(d);
            E beta = Coins(h, "logup/mix").next();
            E claim = parent.mix(beta), prefix = one;
            vector<E> r;
            Children end{};
#ifndef CHECK_ONLY
            vector<Children> cur, next;
            vector<E> suffix;
            if (!f.read) {
                auto &src = layers[d + 1];
                cur.resize(1 << d);
                for (size_t j = 0; j < cur.size(); ++j)
                    cur[j] = {src[2 * j], src[2 * j + 1]};
                vector<Fraction>().swap(src);
                next.resize(cur.size() / 2);
                // Marginalize the low bit in place after each round.
                suffix.resize(1 << d);
                suffix[0] = one;
                for (int j = d; j-- > 1;) {
                    int n = 1 << (d - 1 - j);
                    for (int i = n; i-- > 0;) {
                        E v = suffix[i];
                        suffix[2 * i + 1] = v * point[j];
                        suffix[2 * i] = v - suffix[2 * i + 1];
                    }
                }
            }
#endif
            for (int j = 0; j < d; ++j) {
                Round msg{};
#ifndef CHECK_ONLY
                int n = 1 << (d - j - 1);
                if (!f.read) {
                    vector<Round> parts((n + 2047) / 2048);
                    par(parts.size(), [&](int b) {
                        Round q{};
                        for (int i = b * 2048; i < std::min(n, (b + 1) * 2048); ++i) {
                            auto a = cur[2 * i], t = cur[2 * i + 1];
                            E scale = suffix[i];
                            q.p0 = q.p0 + scale * a.eval(beta);
                            q.p1 = q.p1 + scale * t.eval(beta);
                            q.quad = q.quad + scale * (t - a).eval(beta);
                        }
                        parts[b] = q;
                    });
                    for (auto q : parts)
                        msg = {msg.p0 + q.p0, msg.p1 + q.p1, msg.quad + q.quad};
                    for (int i = 0; i < n / 2; ++i)
                        suffix[i] = suffix[2 * i] + suffix[2 * i + 1];
                    if (fault == "round" && d == 2 && !j)
                        msg.p0 = msg.p0 + one;
                }
#endif
                f.item(msg);
                E x = point[j];
                if (f.read)
                    require(msg.valid() && claim == prefix * ((one - x) * msg.p0 + x * msg.p1),
                            "LogUp sumcheck");
                E t = challenge(h, msg);
                r.push_back(t);
                prefix = prefix * eqBit(x, t);
                claim = prefix * msg.at(t);
#ifndef CHECK_ONLY
                if (!f.read) {
                    par((n + 4095) / 4096, [&](int b) {
                        for (int i = b * 4096; i < std::min(n, (b + 1) * 4096); ++i)
                            next[i] = cur[2 * i].at(cur[2 * i + 1], t);
                    });
                    cur.swap(next);
                }
#endif
            }
#ifndef CHECK_ONLY
            if (!f.read)
                end = cur[0];
#endif
            f.item(end);
            if (f.read)
                require(end.l.valid() && end.r.valid() && claim == prefix * end.eval(beta),
                        "LogUp layer terminal");
            h.put(end);
            E t = Coins(h, "logup/child").next();
            parent = end.l.at(end.r, t);
            r.insert(r.begin(), t);
            point.swap(r);
        }
        weights(point);
        E pad = dummy();
#ifndef CHECK_ONLY
        if (!f.read) {
            par(K, [&](int k) {
                E v{};
                for (int l = 0; l < s.h; ++l)
                    v = v + lane[l] * row(PackedRow{s, w, l, k});
                ye[k] = v;
            });
            if (fault == "eval")
                ye[0] = ye[0] + one;
        }
#endif
        f.item(ye);
        h.put(ye);
        if (f.read) {
            E numerator{}, mass{}, denominator = pad;
            for (size_t j = 0; j < ports.cells.size(); j += 2)
                numerator = numerator + port[j] - port[j + 1];
            for (int l = 0; l < s.h; ++l)
                mass = mass + lane[l];
            for (int k = 0; k < K; ++k) {
                require(ye[k].valid(), "evaluation encoding");
                denominator = denominator + column[k] * ye[k];
            }
            require(parent.n == mass * numerator && parent.d == denominator, "LogUp evaluation row");
        }
    }

    // Y_E alpha = E (W alpha), including the folded constant wire.
    void verify(const Alpha &a, const i16 *z) const {
        auto sig = sigma(a);
        array<bool, T> ok{};
        par(T, [&](int t) {
            Wide rhs;
            for (int k = 0; k < K; ++k)
                rhs.add(ye[k], a[k * T + t]);
            E lhs{};
            for (int l = 0; l < s.h; ++l)
                lhs = lhs + lane[l] * row(FoldRow{s, z, l, t, sig.v[t]});
            ok[t] = lhs == rhs.finish();
        });
        for (bool valid : ok)
            require(valid, "LogUp folded evaluation");
    }
};
