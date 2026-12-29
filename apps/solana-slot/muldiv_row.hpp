#pragma once
#include "lookup.hpp"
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
struct Argument {
    int tx, offset, dim;
    Section masks;
    LibraMaskFp3 mask;
    Pair pads{}, end{};
    Messages sc;
    lookup::Read left, right, target;

    Argument(int tx, int off, Transcript &tr, Section mask_data, paired::Layout &l)
        : tx(tx), offset(off), dim(lg(count(tx)) + 1), masks(mask_data), sc(tr, mask, gpu), left(l),
          right(l), target(l) {}

    void prepare(Data &x) {
#ifdef SPLIFF_ENABLE_METAL
        Hash seed("solcap/muldiv-pads/v6");
        seed.put(os_urandom_32());
        SampleFp3 coins(seed);
        sc.extra = true;
        sc.pads = pads = {coins.field(), coins.field()};
        storeMask(x, masks, mask, dim, false, pads);
#else
        (void)x;
#endif
    }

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
        if (gpu) {
            auto eq = build_eq_fp3(index);
            vector<Pair> z(n);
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
            F sum{};
            for (F t : sums)
                sum = sum + t;
            sc.start(sum);
            wire.field(sc.initial);
            for (int m = n; m > 1; m /= 2) {
                Round poly{};
                for (int i = 0; i < m; i += 2)
                    poly = add(poly, products(z[i], z[i + 1]));
                F r = sc.submit(poly);
                for (int i = 0; i < m / 2; ++i)
                    z[i] = z[2 * i] + (z[2 * i + 1] - z[2 * i]) * r;
            }
            auto r = sc.submit(products(z[0], sc.shadow));
            end = z[0] + (sc.shadow - z[0]) * r;
            require(sc.claim == end.prod() + mask.eval_at_point(sc.r), "MulDiv terminal");
            wire.rounds(sc, dim);
        } else {
            wire.field(sc.initial);
            sc.start({});
            wire.rounds(sc, dim);
        }
        wire.field(end.x);
        wire.field(end.y);
        sc.tr.h.put(end);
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

#ifdef SPLIFF_ENABLE_METAL
    void publish(SharedBuf<u32> &w, Data &x) const {
        for (auto p : {&left, &right, &target})
            p->publish(w, x);
    }
#endif

    void bind(System &eq, const Fold &beta, Section z) const {
        F a = eq.rng.field(), b = eq.rng.field(), u = eq.rng.field(), v = eq.rng.field();
        F top = sc.r.back(), low = F::one() - top;
        left.bind_scaled(eq, masks, beta, z, u * low);
        right.bind_scaled(eq, masks, beta, z, v * low);
        target.bind_scaled(eq, masks, beta, z, a);
        F pad = top;
        for (int i = 1; i < dim - 1; ++i)
            pad = pad * (F::one() - sc.r[i]);
        eq.ext(masks, 0, pad * (F::one() - sc.r[0]) * u);
        eq.ext(masks, 1, pad * sc.r[0] * v);
        F half = a.times(1LL << (dim - 1));
        eq.ext(masks, 2, half + half + b);
        for (int i = 0; i < dim; ++i) {
            F r = sc.r[i];
            eq.ext(masks, 3 + 2 * i, half + b * r);
            eq.ext(masks, 4 + 2 * i, half + b * r * r);
        }
        eq.rhs = eq.rhs + a * sc.initial + b * (sc.claim - end.prod()) + u * end.x + v * end.y;
    }
};
} // namespace slot::muldiv
