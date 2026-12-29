#pragma once
#include "opening.hpp"
#include "cone.hpp"

static F inverse(F x) {
    require(x != F{}, "zero mask multiplier");
    // Invert via the norm in the base field.
    F adj{reduce(u128(x.a) * x.a + 5 * u128(prime - x.b) * x.c),
          reduce(5 * u128(x.c) * x.c + u128(prime - x.a) * x.b),
          reduce(u128(x.b) * x.b + u128(prime - x.a) * x.c)};
    u64 n = (x * adj).a, inv = 1;
    for (u64 e = prime - 2; e; e >>= 1) {
        if (e & 1)
            inv = reduce(u128(inv) * n);
        n = reduce(u128(n) * n);
    }
    return adj.times(inv);
}
struct Libra {
    vector<F> coeff;
    explicit Libra(int bits) : coeff(2 * bits + 1) {}
    void sample(Coins &coins) {
        Sample h(coins.next());
        for (auto &x : coeff)
            x = h.field();
    }
};

// Disjoint dummy rows (p,0), (0,q) have zero total product. The
// additional high coordinate masks both terminal linear evaluations.
struct Sum {
    Tape &wire;
    Libra &mask;
    vector<F> r;
    F rho, prefix, claim, initial;
    Pair dummy;
    int i = 0;
    Sum(Tape &w, Libra &m, F total, Pair pads)
        : wire(w), mask(m), r((m.coeff.size() - 1) / 2), dummy(pads) {
        w.h.put(0x53434d32u);
        rho = Sample(w.h).field();
        require(rho != F{}, "zero multiplier");
        prefix = mask.coeff[0];
        initial = claim = w.field(total + (rho * prefix).times(1ll << r.size()));
    }
    F consume(Round raw) {
        int bits = int(r.size()) - i - 1;
        CHECK(bits >= 0);
        auto x = mask.coeff[2 * i + 1], d = mask.coeff[2 * i + 2];
        if (!i)
            raw.leading = raw.leading - dummy.prod();
        else if (bits)
            raw = raw + Round{dummy.prod(), {}, dummy.prod()};
        Round q = raw + Round{prefix + x, prefix - x, d} * rho.times(1ll << bits);
        if (wire.prove)
            require(q.at0 + q.at1 == claim, "leaf recurrence");
        q.at0 = wire.field(q.at0);
        q.at1 = claim - q.at0;
        q.leading = wire.field(q.leading);
        F t = r[i++] = Sample(wire.h).field();
        prefix = prefix + Round{x, F{} - x, d}.eval(t);
        claim = q.eval(t);
        if (i == 1)
            dummy = {dummy.x * (ONE - t), dummy.y * t};
        else
            dummy = dummy * (ONE - t);
        return t;
    }
    Pair finish(Pair end) {
        if (!wire.prove)
            while (i + 1 < int(r.size()))
                consume({});
        require(i + 1 == int(r.size()), "round count");
        Pair side = dummy;
        auto t = consume({end.prod(), side.prod(), (end - side).prod()});
        Pair v = end + (side - end) * t;
        v = {wire.field(v.x), wire.field(v.y)};
        auto value = wire.field(prefix);
        require(claim == v.prod() + rho * value, "leaf terminal");
        prefix = value;
        return v;
    }
};
// FastBool's first eight rounds operate on a matrix of Hamming distances.
// At each endpoint S=sum(weights)=1. For the slope S=0. In both cases
// z(z-S)=-sum_{i<j} w_i w_j (v_i xor v_j) for z=sum_i w_i v_i.
using Lut = array<F, 8192>;
static void distances(Sum &sc, const u32 *g, Lut &table) {
    for (int round = 0; round < 8; round++) {
        auto w = eq(sc.r.data(), round);
        int n = 1 << round;
        Round q{};
        for (int h = 0; h < 256; h += 2 * n) {
            Dot x, y, d;
            for (int j = 0; j < 2 * n; j++)
                for (int k = 0; k < j; k++) {
                    int a = h + j, b = h + k;
                    i64 delta = i64(g[a * 256 + a]) + g[b * 256 + b] - 2ll * g[a * 256 + b];
                    F f = w[j % n] * w[k % n];
                    if (j < n)
                        x.add(f, -delta);
                    if (k >= n)
                        y.add(f, -delta);
                    d.add(f, (j < n) == (k < n) ? -delta : delta);
                }
            q = q + Round{x.sum(), y.sum(), d.sum()};
        }
        sc.consume(q);
    }
    auto w = eq(sc.r.data(), 8);
    for (int i = 0; i < 32; i++) {
        F *line = table.data() + 256 * i;
        line[0] = {};
        for (unsigned j = 1; j < 256; j++)
            line[j] = line[j & (j - 1)] + w[8 * i + std::countr_zero(j)];
    }
}
static void sliceCPU(const Shape &s, const u32 *v, u32 *slice) {
    size_t groups = K * s.stride() / 2048;
    par(256, [&](int i) {
        for (size_t j = 0; j < groups; j++)
            memcpy(slice + (i * groups + j) * 8, v + (j * 256 + i) * 8, 32);
    });
}
static void hammingCPU(const Shape &s, const u32 *slice, const Lut &table, Pair *dst) {
    size_t groups = K * s.stride() / 2048;
    par(groups, [&](size_t j) {
        F sum[256] = {};
        for (int i = 0; i < 32; i++) {
            auto base = slice + (j + 8 * i * groups) * 8;
            for (int k = 0; k < 8; k++)
                for (int sh = 0; sh < 8; sh++) {
                    u32 ix = 0;
                    for (int l = 0; l < 8; l++)
                        ix |= ((base[groups * 8 * l + k] >> sh) & 0x01010101u) << l;
                    for (int b = 0; b < 4; b++) {
                        F &z = sum[32 * k + 8 * b + sh];
                        z = z + table[256 * i + ((ix >> (8 * b)) & 255)];
                    }
                }
        }
        size_t offset = (j / s.blocks()) * (1u << (s.bits - 8)) + (j % s.blocks()) * 256;
        for (int i = 0; i < 256; i++)
            dst[offset + i] = {sum[i], sum[i] - ONE};
    });
}
static Pair cpuRounds(Sum &sc, vector<Pair> &a) {
    size_t len = a.size();
    vector<Pair> b(len / 2);
    Pair *in = a.data(), *out = b.data();
    constexpr int tile = 2048;
    while (len > 1) {
        len /= 2;
        int count = (len + tile - 1) / tile;
        vector<Round> part(count);
        par(count, [&](size_t j) {
            Round q{};
            for (size_t k = j * tile; k < std::min(len, (j + 1) * tile); k++) {
                Pair x = in[2 * k], y = in[2 * k + 1];
                q = q + Round{x.prod(), y.prod(), (x - y).prod()};
            }
            part[j] = q;
        });
        Round msg{};
        for (auto q : part)
            msg = msg + q;
        auto t = sc.consume(msg);
        par(count, [&](size_t j) {
            for (size_t k = j * tile; k < std::min(len, (j + 1) * tile); k++) {
                Pair x = in[2 * k], y = in[2 * k + 1];
                out[k] = x + (y - x) * t;
            }
        });
        std::swap(in, out);
    }
    return in[0];
}
