#pragma once
#include "logup.hpp"

// Compare adjacent rows directly on signed openings. For joins between
// columns, bind a single random linear form of the outgoing boundary to
// BOTH the previous and the next column's opening, before sampling alpha.
struct Joins {
    vector<E> out = vector<E>(K);
    vector<E> weight;
    E initial{};
    Joins(Hash seed, const Ports &p, u64 entry) {
        Coins coins(seed, "rv64/join/v2");
        u64 init[] = {entry, 1, 0};
        for (size_t j = 0; j < p.links.size(); ++j)
            for (size_t bit = 0; bit < p.links[j].first.size(); ++bit) {
                weight.push_back(coins.next());
                initial = initial + weight.back().times((init[j] >> bit) & 1);
            }
    }
    template <class Row> E fingerprint(const Ports &p, Row x, bool end) const {
        Wide hash;
        int i = 0;
        for (auto &pair : p.links)
            for (int wire : end ? pair.second : pair.first)
                hash.add(weight[i++], x(wire));

        return hash.finish();
    }
#ifndef CHECK_ONLY
    void build(const Shape &s, const Ports &p, const u32 *w) {
        for (int i = 0; i < K; ++i)
            out[i] = fingerprint(p, PackedRow{s, w, s.h - 1, i}, true);
    }
#endif
    void verify(const Shape &s, const Ports &p, const Alpha &a, const i16 *z) const {
        for (auto v : out)
            require(v.valid(), "join encoding");
        auto sig = sigma(a);
        for (int t = 0; t < T; ++t) {
            auto x = [&](int l) { return FoldRow{s, z, l, t, sig.v[t]}; };
            Wide left, right;
            for (int k = 0; k < K; ++k) {
                left.add(k ? out[k - 1] : initial, a[k * T + t]);
                right.add(out[k], a[k * T + t]);
            }
            require(left.finish() == fingerprint(p, x(0), false) &&
                        right.finish() == fingerprint(p, x(s.h - 1), true),
                    "column chaining");
            for (int l = 1; l < s.h; ++l) {
                for (auto &[start, end] : p.links)
                    for (size_t j = 0; j < start.size(); ++j)
                        require(x(l)(start[j]) == x(l - 1)(end[j]), "step chaining");
            }
        }
    }
};

// No execution schedule here. A prefix of alpha gives the live selector
// for each folded lane. Other nonconstant public data are the static table.
static void pins(const Layout &layout, const Ports &p, const Shape &s, const Alpha &a, const i16 *z) {
    for (int t = 0; t < T; ++t) {
        int prefix[K + 1] = {};
        for (int k = 0; k < K; ++k)
            prefix[k + 1] = prefix[k] + a[k * T + t];
        for (int lane = 0; lane < s.h; ++lane) {
            FoldRow x{s, z, lane, t, prefix[K]};
            for (auto &pin : p.known) {
                for (int j = 0; j < int(pin.bits.size()); ++j) {
                    int expected = 0;
                    auto &st = layout.st;
                    switch (pin.slot) {
                    case LIVE:
                        expected = prefix[(st.count + s.h - 1 - lane) / s.h];
                        break;
                    case LAST:
                        if ((st.count - 1) % s.h == u64(lane))
                            expected = a[((st.count - 1) / s.h) * T + t];
                        break;
                    case STOP_PC:
                    case HALT:
                        expected = (((pin.slot == HALT ? st.halt : st.pc) >> j) & 1) ? prefix[K] : 0;
                        break;
                    default:
                        for (size_t v = lane; v < layout.fixed.size(); v += s.h)
                            if ((layout.fixed[v][pin.slot] >> j) & 1)
                                expected += a[(v / s.h) * T + t];
                    }
                    require(x(pin.bits[j]) == expected, "public boundary");
                }
            }
        }
    }
}
