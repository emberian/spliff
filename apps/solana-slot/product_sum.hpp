#pragma once
#include "lookup.hpp"

namespace slot {
using namespace paired;
// Mask a sum of products of linear reads. The two factors and the
// independent target all open against the same committed rotation fold.
struct ProductSum {
    int offset, dim;
    Section masks;
    LibraMaskFp3 mask;
    Pair pads{}, end{};
    Messages sc;
    lookup::Read left, right, target;

    ProductSum(int bits, int off, Transcript &tr, Section mask_data, paired::Layout &l)
        : offset(off), dim(bits + 1), masks(mask_data), sc(tr, mask, gpu), left(l), right(l), target(l) {}

    void prepare(Data &x) {
#ifdef SPLIFF_ENABLE_METAL
        Hash seed("solcap/product-pads/v7");
        seed.put(os_urandom_32());
        SampleFp3 coins(seed);
        sc.extra = true;
        sc.pads = pads = {coins.field(), coins.field()};
        storeMask(x, masks, mask, dim, false, pads);
#else
        (void)x;
#endif
    }

    void prove(RowWire &wire, vector<Pair> &z, F sum) {
        if (gpu) {
            int n = 1 << (dim - 1);
            require(int(z.size()) == n, "product count");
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
            require(sc.claim == end.prod() + mask.eval_at_point(sc.r), "product terminal");
            wire.rounds(sc, dim);
        } else {
            wire.field(sc.initial);
            sc.start({});
            wire.rounds(sc, dim);
        }
        wire.field(end.x);
        wire.field(end.y);
        sc.tr.h.put(end);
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
} // namespace slot
