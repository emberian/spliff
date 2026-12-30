#pragma once
#include "tucked.hpp"
#include "slot_linear.hpp"

namespace slot::tucked {
// A short native reduction preserves Metal's integer decomposition and
// full-rotation opening. No p61 commitment crosses the wire.
inline Data allocate_native(int n, int round) {
    if (!gpu)
        return {};
    int h = round < depth ? heights61[round] : 1;
    Data x(ceildiv(n, h) * h, true);
    std::fill(x.p + n, x.p + x.n, 0);
    return x;
}

// Bind the ordered image pages and the initial masks before the lookup
// challenges. These are the first columns of the native opening itself.
// The remaining columns cannot be committed until after the witness fold.
// Both segments use the same key and disjoint positions in the short fold.
struct Prefix {
    paired::Layout layout;
    Matrix &key;
    int count;
    Section t;
    Phase root;
    Data data;
    Prefix(Keys &keys, int n)
        : key(keys.get(rank, fold_rows / D)), count(n / fold_rows),
          t(layout.take(count * rank * D)), root(keys, layout, 0),
          data(gpu ? layout.size : 0, gpu) {
        require(n > 0 && n % fold_rows == 0, "image page boundary");
    }
    void send(Phases &ph, Data &x, RowWire &wire, Transcript &tr) {
        tr.h.put(count);
#ifdef SPLIFF_ENABLE_METAL
        commit_pages(key, x, 0, count, data, t);
#else
        (void)x;
#endif
        root.send(ph, data, wire, tr);
    }
};

inline void reduce(Keys &keys, RowWire &wire, Transcript &tr, Phases &ph, int round, Data &x, int n,
                   const Equations &equations, Prefix *prefix = nullptr, int committed = 0) {
    require((round == 0) == bool(prefix) && (round == 1) == (committed > 0), "opening prefix");
    int l = heights61[round], m = ceildiv(n, l), dim = lg(n);
    bool last = round + 1 == depth;
    auto &a = prefix ? prefix->key : keys.get(rank, l / D);
    paired::Layout layout;
    int bound = 0;
    if (prefix) {
        layout = prefix->layout;
        bound = prefix->count;
        require(bound < m && a.n * D == l, "prefix length");
    }
    auto t = layout.take((m - bound) * rank * D);
    auto lib = layout.take(dim * 6);
    std::unique_ptr<Phase> pre, post;
    if (!last)
        pre = std::make_unique<Phase>(keys, layout, t.off);
    auto e = layout.take(m * 3 * D);
    if (!last)
        post = std::make_unique<Phase>(keys, layout, e.off);
    auto z = layout.take(l, round == 0 ? 3 : 2);
    Data next = allocate_native(layout.size, round + 1);
    LibraMaskFp3 mask;
    Messages sc(tr, mask, gpu);
#ifdef SPLIFF_ENABLE_METAL
    require(x.n == size_t(l * m), "padded column length");
    if (prefix) {
#ifdef SLOT_CUDA
        SlotBuffers::active->move_prefix(prefix->data, next, t.off);
#else
        std::copy_n(prefix->data.p, t.off, next.p);
#endif
    }
    commit_pages(a, x, bound * l, m - bound, next, t);
    storeMask(next, lib, mask, dim, true);
#else
    (void)x;
#endif
    if (last)
        ph.fields(next, {0, e.off / limbs}, wire, tr);
    else
        pre->send(ph, next, wire, tr);
    ph.start();
#ifdef SPLIFF_ENABLE_METAL
    F qr = [&] {
#ifdef SLOT_CUDA
        Frame frame;
        auto &buffers = *SlotBuffers::active;
        System prior(n, tr, nullptr, round ? committed : buffers.length, round ? 0 : buffers.w.n / 8);
#else
        System prior(n, tr);
#endif
        equations(prior);
        sc.initial = sc.claim = prior.rhs;
        wire.field(sc.initial);
        tr.h.put(sc.initial);
#ifdef SLOT_CUDA
        return linearRounds(prior, x, sc);
#else
        return round ? linearRounds(prior, x, sc) : tiled_rounds(prior, x, sc);
#endif
    }();
    wire.rounds(sc, dim);
#else
    Transcript before = tr;
    wire.field(sc.initial);
    sc.claim = sc.initial;
    tr.h.put(sc.initial);
    wire.rounds(sc, dim);
    // Avoid growing a power-of-two equality table serially on the
    // critical path. Materialize only the rings used by the adjoint.
    span<const F> r(sc.r);
    require(r.size() >= 16 && n % D == 0, "native page dimensions");
    NativePoint point(r);
    auto &within = point.within;
    auto &page = point.page;
    point.origin = round ? 0 : ph.omitted / D;
    int rings = n / D - point.origin;
    require(rings > 0 && point.origin % page_rings == 0, "native page origin");
    point.hi.resize(rings);
    par_for(ceildiv(rings, page_rings), [&](int i) {
        int base = page_rings * i, len = std::min(page_rings, rings - base);
        for (int j = 0; j < len; ++j)
            point.hi[base + j] = within[j] * page[i + point.origin / page_rings];
    });
    System prior(n, before, &point);
    equations(prior);
    ph.finish(sc.initial - prior.rhs);
    F qr = point.value;
#endif
    require(int(sc.r.size()) == dim, "linear round count");
    auto col = build_eq_fp3(span(sc.r).subspan(lg(l)));
#ifndef SPLIFF_ENABLE_METAL
    // The verifier already has the low and within-page factors.
    Weights row(l);
    auto high = build_eq_fp3(span(sc.r).subspan(6, lg(l) - 6));
    par_for(l / D, [&](int i) {
        for (int j = 0; j < D; ++j)
            row[i * D + j] = high[i] * point.lo[j];
    });
#else
    auto row = build_eq_fp3(span(sc.r).first(lg(l)));
    // All rotations share one evaluation matrix. Its columns cover
    // the 64-coefficient rings within one page.
    {
        Matrix eval(3, l / D);
        par_for(eval.n, [&](int i) {
            auto q = spectra(row.data() + i * D);
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 32; ++k)
                    eval.a[j * eval.n + i][k] = q[j][k].bar();
        });
        commit_pages(eval, x, 0, m, next, e);
    }
#endif
    if (last)
        ph.fields(next, e, wire, tr);
    else
        post->send(ph, next, wire, tr);
    Fold c(m, tr.draw("solcap/slot/reset/v4"));
#ifdef SPLIFF_ENABLE_METAL
    if (round == 0) {
        // Each dispatch overwrites a disjoint range of complete rings.
        constexpr int batch = 8192;
        for (int first = 0; first < l; first += batch)
            run("slot_reset_wide", std::min(batch, l - first) / 128, 1, {x.mtl, c.c.mtl, next.mtl},
                {u32(l), u32(m), u32(z.off), u32(first)});
    } else
        reset(x, false, c, z, next);
#endif
    auto residual = [&](System &s) {
        if (prefix)
            prefix->root.bind(ph, s);
        if (!last) {
            pre->bind(ph, s);
            post->bind(ph, s);
        }
        F rho = s.rng.field();
        s.rhs = s.rhs + sc.claim * rho;
        auto weights = zeroMaskWeights(sc.r);
        for (int i = 0; i < int(weights.size()); ++i)
            s.ext(lib, i, weights[i] * rho);
        for (auto &v : col)
            v = v * (qr * rho);
        Hom hom(s, rank);
        if (prefix) {
            auto head = span(c.f).first(bound);
#ifdef SLOT_CUDA
            s.images.transpose(head, hom.f);
#elif defined(SPLIFF_ENABLE_METAL)
            hom.columns(s, prefix->t, head);
#else
            // Rank masks and equality weights are independent of the
            // column. Sum disjoint column ranges in parallel.
            auto &p = *s.point;
            vector<FR> dual(rank);
            for (int i = 0; i < rank; ++i)
                dual[i] = p.dual(hom.f[i]);
            Weights partial(64);
            par_for(64, [&](int task) {
                F sum{};
                for (int j = bound * task / 64; j < bound * (task + 1) / 64; ++j)
                    for (int i = 0; i < rank; ++i)
                        sum = sum + p.scale(prefix->t, j * rank + i) * paired::Point::dot(head[j], dual[i]);
                partial[task] = sum;
            });
            for (auto a : partial)
                p.value = p.value - a;
#endif
        }
        hom.columns(s, t, span(c.f).subspan(bound));
        EvalTie eval(s, e, c, col);
        eval.folded(s, z, row, a, hom);
    };
    if (!last)
        return reduce(keys, wire, tr, ph, round + 1, next, layout.size, residual, nullptr,
                      prefix ? prefix->t.len() : 0);
    ph.folded(next, z, wire, tr);
    System eq(layout.size, tr);
    residual(eq);
    finish(ph, eq, z, wire, tr);
}
} // namespace slot::tucked
