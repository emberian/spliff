#pragma once
#include "poh.hpp"
#include "lookup.hpp"

namespace slot::poh {
using namespace paired;

inline void bind(const Shape &s, const ConeDesc &sha, SampleFp3 &coins, F *row, F &constant) {
    // As in the shred constraints, apply all linear ties after transposing
    // the cone. Otherwise a pin would act on V instead of W.
    Weights pins(s.block(s.tick + 1));
    auto fixed = [&](int i, bool one) {
        auto a = coins.field();
        pins[i] = pins[i] + a;
        if (one)
            constant = constant - a;
    };
    for (int i = 0; i <= s.tick; ++i) {
        bool tick = i == s.tick;
        Weights out(256);
        for (int j = 0; j < 256; ++j) {
            if (i % 2 == 0)
                fixed(s.block(i) + j, (shred::iv[j / 32] >> (j % 32)) & 1);
            auto tie = [&](int dst) {
                auto a = coins.field();
                out[j] = out[j] + a;
                pins[dst] = pins[dst] - a;
            };
            if (tick)
                tie(s.end + j);
            else if (i % 2 == 0)
                tie(s.block(i + 1) + j);
            else {
                tie(i + 1 == s.tick ? s.out + j : s.message(i + 1, j));
                if (i / 2 == s.last)
                    tie(s.message(s.tick, j));
            }
            if (!i) {
                auto a = coins.field();
                pins[s.in + j] = pins[s.in + j] + a;
                pins[s.message(0, j)] = pins[s.message(0, j)] - a;
            }
        }
        if (tick || i % 2)
            for (int j = tick ? 256 : 0; j < 512; ++j)
                fixed(s.message(i, j), s.pad(j, tick));
        Weights pub, w;
        F bias{};
        F *dst = row + s.block(i);
        sha.adjoint_fp3_split({dst, sha.n}, out, {}, bias, pub, w);
        std::copy(w.begin(), w.end(), dst);
        constant = constant + bias;
    }
    for (int i = 0; i < int(pins.size()); ++i)
        row[i] = row[i] + pins[i];
}

// The first input is the capture's parent checkpoint. Every other input
// equals the preceding column's output. A separate check pins the selected
// tick to the authenticated header. No intermediate hash is revealed.
struct Links {
    lookup::Read prev, next, tick;
    explicit Links(paired::Layout &l) : prev(l), next(l), tick(l) {}
    void init(const Claim &c, int offset, const Transcript &tr) {
        Shape s(c.count);
        SampleFp3 coins(tr.draw("solcap/poh-links/v6"));
        for (auto p : {&prev, &next, &tick}) {
            p->offset = offset;
            p->row.resize(H);
            p->col.resize(256);
        }
        for (int i = 0; i < s.columns; ++i) {
            prev.col[i] = coins.field();
            if (i)
                next.col[i - 1] = F{} - prev.col[i];
        }
        tick.col[s.columns - 1] = F::one();
        for (int j = 0; j < 256; ++j) {
            F a = coins.field(), b = coins.field();
            prev.row[s.in + j] = next.row[s.out + j] = a;
            tick.row[s.end + j] = b;
            if ((c.poh_start[(j / 8) ^ 3] >> (j % 8)) & 1)
                prev.value.base = prev.value.base + a * prev.col[0];
            if ((c.poh_end[(j / 8) ^ 3] >> (j % 8)) & 1)
                tick.value.base = tick.value.base + b;
        }
    }
#ifdef SPLIFF_ENABLE_METAL
    void publish(SharedBuf<u32> &w, Data &x) const {
        for (auto p : {&prev, &next, &tick})
            p->publish(w, x);
    }
#endif
    void bind(System &eq, Section pads, const Fold &beta, Section z) const {
        F scale = eq.rng.field();
        prev.bind_scaled(eq, pads, beta, z, scale);
        next.bind_scaled(eq, pads, beta, z, scale);
        tick.bind(eq, pads, beta, z);
    }
};
} // namespace slot::poh
