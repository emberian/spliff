#pragma once
#include "kernels.hpp"

// The bus reads the same [column][block][wire][lane] coordinates as the leaf.
static size_t coordinate(const Shape &s, int lane, int wire) {
    return s.wire(lane, wire);
}
#ifndef CHECK_ONLY
struct PackedRow {
    const Shape &s;
    const u32 *w;
    int lane, col;
    bool specialist = false;
    static constexpr int h = 1;
    int operator()(int wire) const {
        if (wire < 0)
            return wire == -2;
        size_t bit = size_t(col) * s.m + s.wire(lane, wire, specialist);
        return (w[bit / 32] >> (bit % 32)) & 1;
    }
};
#endif

template <class Row> static E factor(const Factors &g, const Ports::Tuple &p, Row x) {
    E acc = g.z.signedTimes(x.h);
    int ix = 0;
    for (auto &ref : p)
        for (int start = 0; start < int(ref.size()); start += 32) {
            i64 limb = 0;
            for (int j = std::min(start + 32, int(ref.size())); j-- > start;)
                limb = 2 * limb + x(ref[j]);
            acc = acc + g.g[ix++].signedTimes(limb);
        }
    return acc;
}
