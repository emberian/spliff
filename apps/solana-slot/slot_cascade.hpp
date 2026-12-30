#pragma once
#include "tucked.hpp"
#include "slot_linear.hpp"

namespace slot::tucked {
// One p61 extension-field equation is three integer congruences. Reduce
// the public coefficients of each base-85 plane modulo p61 *before*
// decomposing them into radix-4 limbs. No p61 residue is cast into Q36.
struct Exact {
    const Cap &cap;
    const Phases &ph;
    Weights coeff;
    array<u64, 3> rhs;
    Exact(const Cap &cap, const Phases &ph, System &eq, Section e, Section z)
        : cap(cap), ph(ph), coeff(cap.carries * D) {
        auto add = [&](span<const F> q, int base, int planes, F factor) {
            for (int i = 0; i < int(q.size()); ++i) {
                auto a = q[i] * factor;
                int dst = (base + i / D * planes) * D + i % D;
                for (int j = 0; j < planes; ++j) {
                    coeff[dst + j * D] = a;
                    a = a.times(85);
                }
            }
        };
        // Recomposition is valid only for a linear form on the whole
        // value. Check every limb weight before using the low weight.
        auto rebase = [&](Section src, int dst, int count) {
            Weights base(src.n);
            for (int i = 0; i < src.n; ++i) {
                int j = src.ix(i);
                F a = base[i] = eq.q[j];
                for (int k = 1; k < src.d; ++k) {
                    a = a.times(65536);
                    require(eq.q[j + k * D] == a, "terminal limb weight");
                }
            }
            add(base, dst, count, F::one());
        };
        rebase({0, e.off / limbs, limbs}, 0, planes);
        rebase(e, cap.h.r_u2_start, planes);
        rebase(z, cap.h.r_u3_start, fold_planes);
        array<bool, early> used{};
        F value = eq.rhs;
        for (auto &claim : ph.claims) {
            auto rho = eq.rng.field();
            value = value + rho * claim.target;
            require(claim.y.size() == claim.roots.size() * rank * D, "phase weights");
            for (size_t i = 0; i < claim.roots.size(); ++i) {
                int idx = claim.roots[i];
                require(idx >= 0 && idx < early && !used[idx], "phase index");
                used[idx] = true;
                add(span(claim.y).subspan(i * rank * D, rank * D), cap.images + idx * rootRings,
                    planes, rho);
            }
        }
        require(std::all_of(used.begin(), used.end(), [](bool x) { return x; }), "tucked image count");
        rhs = {value.a, value.b, value.c};
        // At most 126 per digit per limb. This also bounds the carry
        // by 42 per digit, with room for the quotient digits.
        require(coeff.size() < 1000000, "radix-4 capacity");
    }

    void carry(vector<i8> &w) const {
        array<array<i128, 60>, 3> sums{};
        for (size_t i = 0; i < coeff.size(); ++i) {
            accumulate_radix4_limbs(sums[0].data(), coeff[i].a, w[i]);
            accumulate_radix4_limbs(sums[1].data(), coeff[i].b, w[i]);
            accumulate_radix4_limbs(sums[2].data(), coeff[i].c, w[i]);
        }
        for (int k = 0; k < 3; ++k)
            pack_exact_radix4_carries(sums[k], P, rhs[k],
                                      w.data() + (cap.carries + Plan::R_CARRY_GRP * k) * D);
    }

    // Project the image equations and the three exact carry chains with
    // independent challenges from libspliff, after hop zero's pre-root.
    // In slot coordinates sum_s Psi(p)[s].c[0] = 8*p[0]. Thus for each
    // column of A, the transpose is a reversed, negated coefficient row.
    static constexpr int draws = 6 * D + early;
    array<u64, 5> weights(const ScalarBridgeChallenges &sc, ProverHop0BridgeBuf *out) const {
        array<u64, 5> target{};
        constexpr u64 p85[] = {1, 85, 7225, 614125, 52200625};
        for (int k = 0; k < 3; ++k) {
            array<array<u64, 60>, 5> lw;
            for (int r = 0; r < 5; ++r)
                lw[r] = sc.p61_limb_w[r][k];
            emit_radix4_carry_ring_weights(cap.carries + Plan::R_CARRY_GRP * k, P, rhs[k], lw, p85, target,
                                           [&](int r, int row, int j, u64 a) {
                                               if (out)
                                                   out->add_single(r, row, j, a);
                                           });
        }
        for (int rep = 0; rep < 5; ++rep) {
            const auto &rnd = sc.v5_bt[rep];
            vector<array<K0_36, 8>> alpha(6);
            for (int k = 0; k < 6; ++k)
                for (int s = 0; s < 8; ++s)
                    std::copy_n(rnd.data() + k * D + s * 8, 8, alpha[k][s].c.data());
            for (int i = 0; i < early; ++i) {
                K0_36 sum{};
                for (int k = 0; k < 6; ++k)
                    for (int s = 0; s < 8; ++s) {
                        K0_36 v;
                        std::copy_n(ph.roots[i].data() + k * D + s * 8, 8, v.c.data());
                        sum = sum + alpha[k][s] * v;
                    }
                target[rep] = q36_add(target[rep], q36_mul(sum.c[0], rnd[6 * D + i]));
            }
            if (!out)
                continue;
            vector<K0_36> q(rootRings * 8);
            ph.key.build_slot_functional(rootRings, 6, alpha, q.data());
            for (int r = 0; r < rootRings; ++r) {
                array<K0_36, 8> slots;
                std::copy_n(q.data() + r * 8, 8, slots.data());
                u64 v[D];
                ring36().k0_slots_to_poly(slots, v);
                for (int i = 0; i < early; ++i) {
                    u64 t = q36_mul(8, rnd[6 * D + i]);
                    int fr = cap.images + i * rootRings + r;
                    out->add_single(rep, fr, 0, q36_mul(t, v[0]));
                    for (int j = 1; j < D; ++j)
                        out->add_single(rep, fr, j, q36_mul(t, q36_sub(0, v[D - j])));
                }
            }
        }
        if (!out)
            return target;
        using Tables = array<Radix4ByteLut, 3>;
        vector<Tables> table(5);
        for (int rep = 0; rep < 5; ++rep)
            for (int k = 0; k < 3; ++k)
                table[rep][k].init(sc.p61_limb_w[rep][k]);
        // A worker owns a whole ring, including the dirty flag.
        par_for(cap.carries, [&](int r) {
            for (int j = 0; j < D; ++j) {
                auto a = coeff[r * D + j];
                if (a == F{})
                    continue;
                for (int rep = 0; rep < 5; ++rep) {
                    const auto &t = table[rep];
                    u64 x = t[0].eval8(a.a) + t[1].eval8(a.b) + t[2].eval8(a.c);
                    out->add_single(rep, r, j, q36_reduce(x));
                }
            }
        });
        return target;
    }

    K0_36 contract(const ScalarBridgeChallenges &sc, int height, const vector<K0_36> &col,
                   const vector<K0_36> &row, const array<array<K0_36, D>, 5> &lo) const {
        ProverHop0BridgeBuf buf(cap.h);
        weights(sc, &buf);
        array<K0_36, 64> parts{};
        par_for(parts.size(), [&](int task) {
            K0_36 acc{};
            for (int fr = task; fr < cap.h.total_rings; fr += int(parts.size())) {
                bool raw = fr < cap.h.r_u1_raw;
                int r = raw ? fr : fr - buf.r_u2_start;
                if (r < 0 || !(raw ? buf.u1_dirty : buf.dense_dirty)[r])
                    continue;
                array<u128, 8> sum{};
                for (int rep = 0; rep < 5; ++rep) {
                    auto p = &(raw ? buf.u1_w : buf.dense_w)[rep][r * D];
                    for (int j = 0; j < D; ++j)
                        for (int k = 0; k < 8; ++k)
                            sum[k] += u128(p[j]) * lo[rep][j].c[k];
                }
                K0_36 v;
                for (int k = 0; k < 8; ++k)
                    v.c[k] = q36_reduce(sum[k]);
                auto [i, j] = map_active_ring(fr, height);
                acc = acc + v * col[i] * row[j];
            }
            parts[task] = acc;
        });
        K0_36 result{};
        for (auto a : parts)
            result = result + a;
        return result;
    }

    void close(Cap &c, RowWire &wire, Transcript &tr) const {
        // The native masks already enter the exact equation. The library's
        // optional standalone cone-mask equation is empty for this adapter.
#ifdef SPLIFF_ENABLE_METAL
        carry(c.w);
        prove_hop0_and_cascade_zk(
            c.h, draws, 1, 256, c.spec, c.pk,
            [&](const auto &sc, auto &out) { out.rhs = weights(sc, &out); }, {}, 2, {}, c.masks, c.bank,
            c.w, c.seed, tr.h, c.proof);
        if (ph.self_check)
            c.check_blinding();
        c.check_units();
        c.encode(wire);
#else
        c.decode_wire(wire);
        c.check_units();
        const char *err = verify_hop0_and_cascade_zk(
            c.h, draws, 1, 256, c.spec, c.pk, [&](const auto &sc) { return weights(sc, nullptr); },
            [&](const auto &sc, int h, const auto &col, const auto &row, const auto &lo) {
                return contract(sc, h, col, row, lo);
            },
            {}, 2, {}, tr.h, c.proof);
        if (err)
            throw std::runtime_error(err);
#endif
    }
};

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
    std::unique_ptr<Cap> cap;
    if (last)
        cap = std::make_unique<Cap>(e.off, e.len(), z.len(), ph.columns);
    Data next = allocate_native(layout.size, round + 1);
    LibraMaskFp3 mask;
    Messages sc(tr, mask, gpu);
#ifdef SPLIFF_ENABLE_METAL
    require(x.n == size_t(l * m), "padded column length");
    if (prefix)
        std::copy_n(prefix->data.p, t.off, next.p);
    commit_pages(a, x, bound * l, m - bound, next, t);
    storeMask(next, lib, mask, dim, true);
#else
    (void)x;
#endif
    if (last)
        cap->pre(next, e.off, wire, tr);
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
    require(r.size() >= 17 && n % D == 0, "native page dimensions");
    NativePoint point(r);
    auto &within = point.within;
    auto &page = point.page;
    point.origin = round ? 0 : ph.omitted / D;
    int rings = n / D - point.origin;
    require(rings > 0 && point.origin % period36 == 0, "native page origin");
    point.hi.resize(rings);
    par_for(ceildiv(rings, period36), [&](int i) {
        int base = period36 * i, len = std::min(period36, rings - base);
        for (int j = 0; j < len; ++j)
            point.hi[base + j] = within[j] * page[i + point.origin / period36];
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
        cap->post(next, e, wire, tr);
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
    cap->folded(next, z, ph, wire, tr);
    System eq(layout.size, tr);
    residual(eq);
    Exact(*cap, ph, eq, e, z).close(*cap, wire, tr);
}
} // namespace slot::tucked
