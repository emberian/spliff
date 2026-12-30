#pragma once
// Only the reduced messages cross the device boundary at each Fiat-Shamir
// challenge. The scalar tail avoids dispatch latency on the last few pairs.
namespace paired::device {
// Write the equation weights of q[0, n) on the device. Only the base
// plane of each host term crosses the link. A kernel adds its digit
// expansion after the device-written sections, which must be in order.
inline void weights(Buf q, size_t n, const System &eq) {
    struct Job {
        const System::Layer *layer;
        size_t at;
        int first, count;
    };
    vector<Job> jobs;
    vector<size_t> at;
    size_t total = 0;
    for (auto &l : eq.layers) {
        at.push_back(total);
        for (int j = 0; j < l.s.n / D; j += 64)
            jobs.push_back({&l, total, j, std::min(64, l.s.n / D - j)});
        total += l.s.n;
    }
    ::Shared<F> base(std::max<size_t>(total, 1));
    par_for(jobs.size(), [&](int t) {
        auto [l, start, first, count] = jobs[t];
        for (int j = first; j < first + count; ++j)
            System::base(*l, j, base.p + start + size_t(j) * D);
    });
#ifdef RV_DISCRETE
    // Recycled device memory is cleared between the device-written sections.
    size_t pos = 0;
    for (auto &t : eq.deviceTerms) {
        require(t.s.off >= pos, "unordered device sections");
        q->zero(pos * sizeof(F), (t.s.off - pos) * sizeof(F));
        pos = t.s.off + t.s.len();
    }
    q->zero(pos * sizeof(F), (n - pos) * sizeof(F));
#else
    (void)n;
#endif
    for (auto &term : eq.deviceTerms)
        term.fill(q);
    if (total) {
        ::Batch batch;
        for (size_t i = 0; i < eq.layers.size(); ++i) {
            auto s = eq.local(eq.layers[i].s);
            batch.run("rv_limbs", ceildiv(s.n, 128), 1, 1, 128, {base, q},
                      {u32(at[i]), u32(s.d), u32(s.off), u32(s.n)});
        }
        batch.wait();
    }
    for (auto &add : eq.deviceAdds)
        add(q);
}
struct Rounds {
    Wire &wire;
    Messages &sc;
    ::Shared<Pair> a, b;
    ::Shared<Round> partial, reduced;
    ::Shared<F> point{1};
    Rounds(Wire &wire, Messages &sc, int n)
        : wire(wire), sc(sc), a(n), b((n + 1) / 2), partial(ceildiv(n, 128)),
          reduced(ceildiv(partial.n, 128)) {}

    Round reduce(int groups, const auto &issue) {
        ::slices(groups, 32768, [&](::Batch &batch, u32 start, u32 count) {
            issue(batch, start, count);
            if (start + count == u32(groups) && groups > 128)
                batch.run("rv_combine", ceildiv(groups, 128), 1, 1, 128, {partial, reduced}, {u32(groups)});
        });
        Round msg{};
        auto p = groups > 128 ? reduced.p : partial.p;
        for (int i = 0; i < (groups > 128 ? ceildiv(groups, 128) : groups); ++i)
            msg = add(msg, p[i]);
        return msg;
    }
    // On entry the round for these n values has already been absorbed.
    Pair finish(int n) {
        auto in = &a, out = &b;
        while (n > 2) {
            Round msg{};
            point[0] = sc.r.back();
            if (n >= 1024) {
                msg = reduce(ceildiv(n, 512), [&](::Batch &batch, u32 start, u32 count) {
                    batch.run("rv_next", count, 1, 1, 128, {*in, *out, point, partial},
                              {u32(n), 0, 0, start});
                });
            } else {
                auto fold = [&](int i) {
                    if (i >= n)
                        return Pair{};
                    auto x = (*in)[i], y = i + 1 < n ? (*in)[i + 1] : Pair{};
                    return x + (y - x) * point[0];
                };
                for (int i = 0; i < n; i += 4) {
                    auto x = fold(i), y = fold(i + 2);
                    (*out)[i / 2] = x;
                    if (i + 2 < n)
                        (*out)[i / 2 + 1] = y;
                    msg = add(msg, products(x, y));
                }
            }
            sendRound(wire, sc, msg);
            n = (n + 1) / 2;
            std::swap(in, out);
        }
        return (*in)[0] + ((*in)[1] - (*in)[0]) * sc.r.back();
    }
    Pair product(int n, const auto &load) {
        require(n % 256 == 0, "product tiles");
        if constexpr (requires { load.device(a.b); }) {
            load.device(a.b);
        } else {
            par_for(n / 256, [&](int i) { load(size_t(i) * 256, span<Pair>(a.p + i * 256, 256)); });
        }
        int groups = ceildiv(n, 1024);
        // leaf_reduce uses 512 pairs per group.
        ::Batch batch;
        batch.run("leaf_reduce", groups, 1, 1, 128, {a, partial}, {u32(n / 2)});
        batch.wait();
        Round msg{};
        for (int j = 0; j < groups; ++j)
            msg = add(msg, partial[j]);
        sendRound(wire, sc, msg);
        return finish(n);
    }
#ifdef RV_DISCRETE
    // For a row q and scalar b_j, each of the first six round
    // polynomials is linear in x when q is fixed. Thus the sum for
    // (q*b_j, x_j) equals the one for (q, sum_j b_j*x_j). Recover
    // the individual folded pairs before any block indices mix.
    F repeated(int n, Buf digits, const System &eq) {
        int shortN = int(n - eq.omitted());
        require(shortN % 1024 == 0 && n / 64 < shortN && eq.blockWeights.size() <= 2048,
                "block reduction shape");
        weights(b.b, shortN, eq);
        ::Shared<F> factors(eq.blockWeights.size()), low(D);
        std::copy(eq.blockWeights.begin(), eq.blockWeights.end(), factors.p);
        array<u32,4> cfg{eq.firstStride, eq.secondStride, u32(factors.n), u32(n)};
        ::Batch batch;
        batch.run("rv_contract_blocks", shortN / 128, 1, 1, 128, {b, digits, factors, a}, cfg);
        batch.wait();
        auto start = [&](int length) {
            int groups = ceildiv(length, 1024);
            ::Batch b0;
            b0.run("leaf_reduce", groups, 1, 1, 128, {a, partial}, {u32(length / 2)});
            b0.wait();
            Round result{};
            for (int i = 0; i < groups; ++i)
                result = add(result, partial[i]);
            return result;
        };
        auto first = start(shortN);
        auto actual = first.at0 + first.at1;
        wire.consistent &= sc.claim == actual;
        sc.claim = actual;
        wire.field(sc.claim);
        sc.tr.h.put(sc.claim);
        sendRound(wire, sc, first);
        auto in = &a, out = &b;
        for (int length = shortN; length > shortN / 32; length /= 2) {
            point[0] = sc.r.back();
            auto msg = reduce(ceildiv(length, 512), [&](::Batch &fold, u32 begin, u32 count) {
                fold.run("rv_next", count, 1, 1, 128, {*in, *out, point, partial},
                         {u32(length), 0, 0, begin});
            });
            sendRound(wire, sc, msg);
            std::swap(in, out);
        }
        auto row = build_eq_fp3(sc.r);
        require(row.size() == D && in == &b, "folded block row");
        std::copy(row.begin(), row.end(), low.p);
        point[0] = sc.r.back();
        ::Batch expand;
        expand.run("rv_expand_blocks", n / (4 * D), 1, 1, 128,
                   {b, digits, factors, low, point, a}, cfg);
        expand.wait();
        sendRound(wire, sc, start(n / D));
        Pair p = finish(n / D);
        require(p.prod() + sc.mask.eval_at_point(sc.r) == sc.claim, "block opening terminal");
        return p.x;
    }
#endif
    F linear(int n, Buf digits, const System &eq) {
#ifdef RV_DISCRETE
        if (eq.omitted())
            return repeated(n, digits, eq);
#endif
        require(n % D == 0, "linear tiles");
        static_assert(sizeof(Pair) == 2 * sizeof(F));
        std::optional<Span> lap;
        lap.emplace("linear.weights");
        weights(a.b, n, eq);
        lap.emplace("linear.rounds");
        auto first = reduce(ceildiv(n, 256), [&](::Batch &batch, u32 start, u32 count) {
            batch.run("rv_linear_first", count, 1, 1, 128, {a, digits, partial}, {u32(n), 0, 0, start});
        });
        auto actual = first.at0 + first.at1;
        wire.consistent &= sc.claim == actual;
        sc.claim = actual;
        wire.field(sc.claim);
        sc.tr.h.put(sc.claim);
        sendRound(wire, sc, first);
        point[0] = sc.r.back();
        auto second = reduce(ceildiv(n, 512), [&](::Batch &batch, u32 start, u32 count) {
            batch.run("rv_linear_second", count, 1, 1, 128, {a, digits, point, partial},
                      {u32(n), 0, 0, start});
        });
        sendRound(wire, sc, second);
        Pair p = finish(n / 2);
        require(p.prod() + sc.mask.eval_at_point(sc.r) == sc.claim, "opening terminal");
        return p.x;
    }
};
} // namespace paired::device
