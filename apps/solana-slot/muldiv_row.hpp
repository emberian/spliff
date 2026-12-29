#pragma once
#include "product_sum.hpp"
#include "muldiv.hpp"

namespace slot::muldiv {
using namespace paired;
inline void constrain(int tx, SampleFp3 &coins, F *row) {
    for (int i = 0; i < rows(tx); i += stride) {
        F *p = row + i;
        for (int j = 0; j < 64; ++j) {
            F lo = p[checks + j], hi = p[checks + 64 + j];
            p[division] = p[division] + lo + hi;
            p[rem + j] = p[rem + j] - lo;
            p[result + 64 + j] = p[result + 64 + j] + hi;
            p[checks + j] = p[checks + 64 + j] = {};
        }
        // r + diff + division = y. The split prevents p61 wrap, and
        // proves r < y (including a nonzero denominator) for division.
        F a = coins.field(), b = coins.field();
        p[division] = p[division] + a;
        p[overflow] = p[overflow] + b - a.times(1LL << 32);
        for (int j = 0; j < 64; ++j) {
            F t = (j < 32 ? a : b).times(1LL << (j % 32));
            p[rem + j] = p[rem + j] + t;
            p[diff + j] = p[diff + j] + t;
            p[y + j] = p[y + j] - t;
        }
    }
}

// A random polynomial evaluation checks all eight product limbs:
// q(X)y(X) = result(X) + (65536-X)carry(X) - rem(X).
// Coefficients of each unreduced identity are smaller than 2^36.
// Use a multilinear weight over record indices and mask both terminal
// factors with disjoint entries, just as for the main Boolean sumcheck.
struct Argument : ProductSum {
    Argument(int tx, int off, Transcript &tr, Section mask_data, paired::Layout &l)
        : ProductSum(lg(count(tx)), off, tr, mask_data, l) {}

    void run(RowWire &wire, SharedBuf<u32> *w, int pitch) {
        SampleFp3 coins(sc.tr.draw("solcap/muldiv-rows/v6"));
        F at = coins.field();
        Weights index(dim - 1);
        for (auto &a : index)
            a = coins.field();
        auto powers = array<F, 8>{F::one()};
        for (int i = 1; i < 8; ++i)
            powers[i] = powers[i - 1] * at;
        int n = 1 << (dim - 1);
        F total{};
        vector<Pair> z;
        if (gpu) {
            auto eq = build_eq_fp3(index);
            z.resize(n);
            Weights sums(n / 256);
            par_for(n / 256, [&](int g) {
                F sum{};
                for (int j = 0; j < 256; ++j) {
                    int i = 256 * g + j;
                    const u32 *p = w->p + j * pitch + (offset + g * stride) / 32;
                    auto eval = [&](int start, int width, int len) {
                        F v{};
                        for (int k = 0; k < len; ++k) {
                            int b = start + width * k;
                            u64 word = p[b / 32] | (u64(p[b / 32 + 1]) << 32);
                            v = v + powers[k].times((word >> (b % 32)) & ((1u << width) - 1));
                        }
                        return v;
                    };
                    z[i] = {eval(q, 16, 4) * eq[i], eval(y, 16, 4)};
                    F t = eval(result, 16, 8) + (F::from(65536) - at) * eval(carry, 18, 7) -
                          eval(rem, 16, 4);
                    sum = sum + t * eq[i];
                }
                sums[g] = sum;
            });
            for (F t : sums)
                total = total + t;
        }
        prove(wire, z, total);
        auto columns = build_eq_fp3(span(index).first(8));
        auto groups = build_eq_fp3(span(index).subspan(8));
        auto rcol = build_eq_fp3(span(sc.r).first(8));
        auto rgroup = build_eq_fp3(span(sc.r).subspan(8, dim - 9));
        for (auto p : {&left, &right, &target}) {
            p->offset = offset;
            p->row.resize(stride);
        }
        target.col = columns;
        right.col = left.col = rcol;
        for (int i = 0; i < 256; ++i)
            left.col[i] = left.col[i] * columns[i];
        auto word = [&](lookup::Read &p, int start, int width, int len, F scale) {
            for (int k = 0; k < len; ++k) {
                F a = scale * powers[k];
                for (int j = 0; j < width; ++j)
                    p.row[start + width * k + j] = a.times(1LL << j);
            }
        };
        word(left, q, 16, 4, F::one());
        word(right, y, 16, 4, F::one());
        word(target, result, 16, 8, F::one());
        word(target, rem, 16, 4, F{} - F::one());
        word(target, carry, 18, 7, F::from(65536) - at);
        target.scale_groups(groups);
        right.scale_groups(rgroup);
        for (size_t i = 0; i < groups.size(); ++i)
            groups[i] = groups[i] * rgroup[i];
        left.scale_groups(std::move(groups));
    }
};
} // namespace slot::muldiv
