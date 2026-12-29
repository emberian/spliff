#pragma once
#include "passes.hpp"
#include "affine.hpp"
static Pair interpolate(Pair x, Pair y, F r) {
    return x + (y - x) * r;
}
static void collect(Round &a, Pair x, Pair y) {
    a.at0 = a.at0 + x.prod();
    a.at1 = a.at1 + y.prod();
    a.leading = a.leading + (y - x).prod();
}
static void merge(Round &a, Round b) {
    a.at0 = a.at0 + b.at0;
    a.at1 = a.at1 + b.at1;
    a.leading = a.leading + b.leading;
}

// For a quartet (x0,x1,y0,y1), retain the polynomials for the
// two children and their difference. All are quadratic in the first
// challenge. Only evaluate the second message after binding the first.
struct TwoRounds {
    Round x{}, y{}, diff{};
    void add(Pair a, Pair b, Pair c, Pair d) {
        collect(x, a, b);
        collect(y, c, d);
        collect(diff, c - a, d - b);
    }
    void combine(const TwoRounds &v) {
        merge(x, v.x);
        merge(y, v.y);
        merge(diff, v.diff);
    }
    Round first() const {
        Round q = x;
        merge(q, y);
        return q;
    }
    Round second(F r) const { return {x.eval(r), y.eval(r), diff.eval(r)}; }
};

// The first three quartets fit inside a lane word. At 1024 lanes,
// four consecutive words form the fourth quartet for a given gate.
struct Leaf {
    const Dimensions &s;
    Proof &p;
    Transcript &tr;
    const Mixer &mix;
    const Target &goal;
    F claim;
    F r[32] = {};
    int k;
    size_t tailBytes;
    Leaf(const Dimensions &s, Proof &p, Transcript &tr, const Mixer &mix, const Target &goal)
        : s(s), p(p), tr(tr), mix(mix), goal(goal), claim(goal.contract(mix)) {
        k = 6;
        while ((s.m >> k) > 110592)
            k += 2;
        CHECK(k <= 8 && s.lanes % (1 << k) == 0);
        tailBytes = size_t(s.m >> k) * sizeof(Pair);
    }
    void bind(int i, Round q) {
        CHECK(q.at0 + q.at1 == claim);
        p.rounds[i] = q;
        r[i] = tr.challenge(i, q);
        claim = q.eval(r[i]);
    }
    void prove(Source &source, MetalFold &fold, const Fold &f) {
        std::unique_ptr<Affine> op;
        if (source.cache)
            op = std::make_unique<Affine>(s.sim);
        vector<i16> pub(op && s.sim ? s.inputs * Slice * T : 0);
        vector<Pair> carry(k == 8 ? s.n * 3 : 0);
        vector<Pair> tail;
        for (int round = 0; round <= k; round += 2) {
            if (round == k)
                tail.resize(s.m >> k);
            TwoRounds message{};
            source.stripes(
                fold, true,
                [&](int l) {
                    if (op) {
                        if (s.sim)
                            simonInputs(s, f, l, pub.data());
                        op->begin(goal, pub.data());
                    }
                },
                [&](int l, int i, int rows, i16 *z) {
                    if (op)
                        op->run<false>(i, rows, z);
                    constexpr int step = 256;
                    array<TwoRounds, Tile / step> part{};
                    par(rows / step, [&](int b) {
                        TwoRounds q{};
                        for (int j = b * step; j < (b + 1) * step; j += Slice) {
                            int gate = (i + j) / Slice;
                            Pair a[Slice];
                            for (int t = 0; t < Slice; t++)
                                a[t] = mix.dot(z + (j + t) * T);
                            int len = Slice;
                            for (int d = 0; d < std::min(6, round); d++) {
                                len /= 2;
                                for (int t = 0; t < len; t++)
                                    a[t] = interpolate(a[2 * t], a[2 * t + 1], r[d]);
                            }
                            if (round < 6) {
                                for (int t = 0; t < len; t += 4)
                                    q.add(a[t], a[t + 1], a[t + 2], a[t + 3]);
                            } else if (k == 6) {
                                tail[gate * s.words + l] = a[0];
                            } else {
                                auto pending = carry.data() + gate * 3;
                                if (l % 4 != 3)
                                    pending[l % 4] = a[0];
                                else if (round == 6)
                                    q.add(pending[0], pending[1], pending[2], a[0]);
                                else {
                                    Pair x = interpolate(pending[0], pending[1], r[6]);
                                    Pair y = interpolate(pending[2], a[0], r[6]);
                                    tail[gate * (s.words / 4) + l / 4] = interpolate(x, y, r[7]);
                                }
                            }
                        }
                        part[b] = q;
                    });
                    for (const auto &q : part)
                        message.combine(q);
                });
            if (round < k) {
                bind(round, message.first());
                bind(round + 1, message.second(r[round]));
            }
        }
        sampleMemory();
        finish(tail);
    }
    // A missing right child is zero. Fold blocks into their own lower
    // halves in parallel, then compact left-to-right after the barrier.
    void finish(vector<Pair> &tail) {
        int len = tail.size();
        for (int d = k; d < s.bits; d++) {
            constexpr int step = 2048;
            int blocks = (len + step - 1) / step;
            vector<Round> part(blocks);
            par(blocks, [&](int b) {
                Round q{};
                for (int i = b * step; i < std::min(len, (b + 1) * step); i += 2)
                    collect(q, tail[i], i + 1 < len ? tail[i + 1] : Pair{});
                part[b] = q;
            });
            Round q{};
            for (auto t : part)
                merge(q, t);
            bind(d, q);
            par(blocks, [&](int b) {
                for (int j = b * step; j < std::min(len, (b + 1) * step); j += 2)
                    tail[(j + b * step) / 2] =
                        interpolate(tail[j], j + 1 < len ? tail[j + 1] : Pair{}, r[d]);
            });
            for (int b = 1; b < blocks; b++)
                memmove(tail.data() + b * step / 2, tail.data() + b * step,
                        (std::min(len - b * step, step) + 1) / 2 * sizeof(Pair));
            len = (len + 1) / 2;
        }
        CHECK(len == 1 && tail[0].prod() == claim);
        p.end = tail[0];
    }
};
