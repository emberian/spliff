#pragma once
#include "cascade.hpp"
#ifdef RV_PM60_IMMA
#include "basis.hpp"
#include "plan.hpp"
extern "C" const char *pm60_commit(const void *, const void *, const void *, void *, int);
#endif

namespace paired {
constexpr int width = 256, folds = 18, rank = blockRank;

// A row functional is a sum of gate x lane tensors. Lanes are the
// contiguous coordinate. Sparse boundary and bus terms may overlap.
inline F inverse(F x);
struct Tensor {
    struct Term {
        int start;
        Weights gate, lane;
    };
    vector<Term> terms;
    void add(int start, Weights gate, Weights lane) {
        require(!lane.empty() && start % D == 0 && std::has_single_bit(lane.size()), "tensor layout");
        terms.push_back({start, std::move(gate), std::move(lane)});
    }
    bool ring(int i, F *w) const {
        bool nonzero = false;
        for (auto &t : terms) {
            int first = i * D - t.start, n = t.lane.size();
            if (first < 0 || size_t(first) >= t.gate.size() * n)
                continue;
            for (int k = 0; k < D && size_t(first + k) < t.gate.size() * n;) {
                F a = t.gate[(first + k) / n];
                int stop = std::min(k + n, D);
                if (a == F{}) {
                    k = stop;
                    continue;
                }
                nonzero = true;
                for (; k < stop; ++k)
                    w[k] = w[k] + a * t.lane[(first + k) % n];
            }
        }
        return nonzero;
    }
#ifdef RV_METAL_PROVER
    // One record per active ring: physical ring, gate offset, lane
    // offset, log2(lanes). Only the run compiler emits these disjoint
    // tensors. The generic overlapping path above remains available.
    struct Spectrum {
        ::Shared<array<u32, 4>> records;
        ::Shared<Ring> key;
#ifdef RV_DISCRETE
        int small = 0;
        std::unique_ptr<::Shared<array<u32, 4>>> jobs;
        std::unique_ptr<::Shared<F>> factors;
#endif
        explicit Spectrum(int n) : records(n), key(3 * n) {}
    };
    std::unique_ptr<Spectrum> resident;
    void prepare() {
        vector<array<u32, 4>> records;
#ifdef RV_DISCRETE
        vector<array<u32, 4>> jobs;
#endif
        Weights coeff;
        int end = 0;
        for (auto &term : terms) {
            int lanes = term.lane.size(), gates = term.gate.size();
            require(term.start >= end, "overlapping device tensors");
            end = term.start + lanes * gates;
            u32 gate = coeff.size();
            coeff.insert(coeff.end(), term.gate.begin(), term.gate.end());
            while ((coeff.size() - gate) % D)
                coeff.push_back({});
            u32 lane = coeff.size();
            coeff.insert(coeff.end(), term.lane.begin(), term.lane.end());
#ifdef RV_DISCRETE
            if (lanes >= D) {
                require(lanes/D <= 65535, "tensor lane pitch");
                for (int j=0; j<gates; j+=112) {
                    int n = std::min(gates-j, 112);
                    auto begin = term.gate.begin()+j;
                    if (std::all_of(begin, begin+n, [](F v){ return v == F{}; })) continue;
                    for (int i=0; i<lanes; i+=D)
                        jobs.push_back({u32((term.start+j*lanes+i)/D), gate+j, lane+i,
                                        u32(n) | (u32(lanes/D)<<16)});
                }
            }
#endif
            for (int j = 0; j < lanes * gates; j += D) {
                int start = j / lanes;
                bool any = false;
                for (int i = start; i < std::min(gates, start + std::max(1, D / lanes)); i++)
                    any |= term.gate[i] != F{};
                if (any)
                    records.push_back(
                        {u32((term.start + j) / D), gate + start, lane + u32(j % lanes), u32(lg(lanes))});
            }
        }
        if (records.empty()) {
            // A factor may be identically zero (for example MUL x0,x0,x0).
            coeff.assign(D + 1, {});
            records.push_back({0, 0, D, 0});
        }
        resident = std::make_unique<Spectrum>(records.size());
        auto &r = *resident;
#ifdef RV_DISCRETE
        // Keep the complete spectrum for the adjoint. Only the short
        // lane tensors need the general packed evaluation.
        r.small = std::partition(records.begin(), records.end(),
                                 [](auto x){return x[3] < 6;}) - records.begin();
        if (!jobs.empty()) {
            r.jobs = std::make_unique<::Shared<array<u32, 4>>>(jobs.size());
            std::copy(jobs.begin(), jobs.end(), r.jobs->p);
        }
        r.factors = std::make_unique<::Shared<F>>(coeff.size());
        auto &factors = *r.factors;
#else
        ::Shared<F> factors(coeff.size());
#endif
        std::copy(records.begin(), records.end(), r.records.p);
        std::copy(coeff.begin(), coeff.end(), factors.p);
        ::Batch batch;
        batch.run("rv_spectra", ceildiv(records.size(), 4), 1, 1, 128,
                  {r.records, factors, device::tw(), r.key}, {u32(records.size())});
        batch.wait();
    }
#endif
    void adjoint(System &s, Section z, const array<FR, extensionDegree> &eta) const {
        if (!s.point) {
#ifdef RV_METAL_PROVER
            if (resident) {
                require(z.d == 2, "fold digits");
                s.deviceAdds.push_back([this, z = s.local(z), eta](Buf q) {
                    auto &a = *resident;
                    ::Shared<FR> v(3);
                    std::copy(eta.begin(), eta.end(), v.p);
                    ::Batch batch;
                    batch.run("rv_adjoint", ceildiv(a.records.n, 4), 1, 1, 128,
                              {a.records, a.key, v, device::tw(), q}, {u32(a.records.n), u32(z.off)});
                    batch.wait();
                });
                return;
            }
#endif
            s.ringsOf(z, [this, eta](int i, F *v) {
                F w[D]{};
                if (!ring(i, w))
                    return;
                auto x = spectra(w);
                FR r{};
                for (int j = 0; j < extensionDegree; ++j)
                    mac(r, x[j], eta[j]);
                decode(r, v);
            });
            return;
        }
        Point &p = *s.point;
        auto v = p.dualRow(eta);
        for (auto &t : terms) {
            int lanes = t.lane.size(), per = std::max(1, D / lanes), stride = std::max(1, lanes / D);
            vector<array<F, extensionDegree>> table(per * stride);
            for (int j = 0; j < per * stride; ++j)
                for (int u = 0; u < extensionDegree; ++u) {
                    F b[D];
                    const int first = j % per * lanes;
                    for (int k = 0; k < std::min(lanes, D); ++k)
                        b[first + k] = basis(t.lane[j % stride * D + k], u);
                    table[j][u] = Point::rowDot(b, v, first, first + std::min(lanes, D));
                }
            // The low lane slices are aligned and share the high
            // factor for every gate. Collapse their transpose once.
            bool aligned = stride > 1 && t.start % (stride * D) == 0 && z.off % (stride * D * z.d) == 0 &&
                           stride * z.d <= 1024;
            if (aligned) {
                auto base = p.scale({0, z.n, z.d}, 0);
                if (base == F{})
                    aligned = false;
                else {
                    auto reciprocal = inverse(base);
                    array<F, extensionDegree> v{};
                    for (int j = 0; j < stride; ++j) {
                        auto x = reciprocal * p.scale({0, z.n, z.d}, j);
                        for (int u = 0; u < extensionDegree; ++u)
                            v[u] = v[u] + x * table[j][u];
                    }
                    table[0] = v;
                }
            }
            Weights part(32);
            par_for(32, [&](int b) {
                F acc{};
                for (int i = t.gate.size() * b / 32; i < int(t.gate.size() * (b + 1) / 32); ++i) {
                    F a = t.gate[i];
                    if (a == F{})
                        continue;
                    for (int j = 0; j < (aligned ? 1 : stride); ++j) {
                        auto &y = table[i % per + j];
                        acc = acc + p.scale(z, t.start / D + i / per * stride + j) *
                                        linearComponents(y.data(), a);
                    }
                }
                part[b] = acc;
            });
            for (auto x : part)
                p.value = p.value + x;
        }
    }
};
// Two independent off-cube factors, plus a committed quadratic Libra
// polynomial. Both the Boolean sum and final value enter the next layer.
struct Product {
    int bits;
    Section mask{};
    Weights r;
    F initial{}, claim{};
    Pair end{};
    LibraMaskFp3 libra;
    Pair pads{};
    explicit Product(size_t n) : bits(dimension(n)) {}
    void reserve(Grid &g, bool prove) {
        int dim = bits + 1;
        mask = g.take(extensionDegree * (3 + 2 * dim));
        if (!prove)
            return;
        libra = LibraMaskFp3(dim, os_urandom_32());
        normalize(libra);
        Hash h("spliff/outer/pads/v1");
        h.put(os_urandom_32());
        SampleFp3 rng(h);
        pads = {rng.field(), rng.field()};
        Weights v{pads.x, pads.y, libra.coeffs[0][0]};
        for (auto a : libra.coeffs) {
            v.push_back(a[1]);
            v.push_back(a[2]);
        }
        g.fields(mask, v);
    }
    void run(Cascade &c, F target, size_t n, const auto &load) {
        auto &w = c.w;
        Messages sc(c.tr, libra, w.prove);
        if (w.prove) {
            sc.pads = pads;
            sc.extra = true;
            sc.start(target);
            w.field(sc.initial);
            Pair full{};
            // The extra coordinate doubles every Libra marginal. The
            // unmasked high half is zero except for the two pads.
            openRounds(w, sc, n, c.disk, load, &full);
            sendRound(w, sc, products(full, sc.shadow));
            end = full + (sc.shadow - full) * sc.r.back();
            require(sc.claim == end.prod() + libra.eval_at_point(sc.r), "masked product");
        } else {
            w.field(sc.initial);
            sc.start({});
            for (int i = 0; i <= bits; ++i)
                sendRound(w, sc, {});
        }
        w.field(end.x);
        w.field(end.y);
        c.tr.h.put(end);
        initial = sc.initial;
        claim = sc.claim;
        r = std::move(sc.r);
    }
    struct Mix {
        F init, x, y;
    };
    Mix bind(System &s) const {
        F a = s.rng.field(), b = s.rng.field(), x = s.rng.field(), y = s.rng.field();
        F top = r.back(), low = F::one() - top, pad = top;
        for (int i = 1; i < bits; ++i)
            pad = pad * (F::one() - r[i]);
        s.ext(mask, 0, pad * (F::one() - r[0]) * x);
        s.ext(mask, 1, pad * r[0] * y);
        F half = a.times(1LL << bits);
        s.ext(mask, 2, half + half + b);
        for (int i = 0; i <= bits; ++i) {
            s.ext(mask, 3 + 2 * i, half + b * r[i]);
            s.ext(mask, 4 + 2 * i, half + b * r[i] * r[i]);
        }
        s.rhs = s.rhs + a * initial + b * (claim - end.prod()) + x * end.x + y * end.y;
        return {a, low * x, low * y};
    }
};
// A fixed bit transform table shared by all columns. In contrast to the
// circuit dimensions the table size is independent of height and count.
inline const auto &bitFFT() {
    static const auto lut = [] {
        auto table = std::make_unique<Ring[]>(2048);
        for (int i = 0; i < 8; ++i) {
            for (int j = 1; j < 256; ++j) {
                if (std::has_single_bit(unsigned(j))) {
                    Poly v{};
                    v[i * 8 + std::countr_zero(unsigned(j))] = 1;
                    table[i * 256 + j] = fft(v);
                } else {
                    auto &x = table[i * 256 + (j & (j - 1))], &y = table[i * 256 + (j & -j)];
                    for (int k = 0; k < slotCount; ++k)
                        table[i * 256 + j][k] = x[k] + y[k];
                }
            }
        }
        return table;
    }();
    return lut;
}
inline Ring packedFFT(u64 x) {
    auto &tab = bitFFT();
    Ring v = tab[x & 255];
    for (int j = 1; j < 8; ++j) {
        auto &s = tab[j * 256 + u8(x >> (j * 8))];
        for (int k = 0; k < slotCount; ++k)
            v[k] = v[k] + s[k];
    }
    return v;
}
inline void blockImage(const Matrix &key, const u64 *bits, Values &v) {
    require(key.h > 0 && key.h <= std::max(8, rank) && v.size() == size_t(width * key.h * D),
            "block image shape");
    par_for(width, [&](int j) {
        Ring out[std::max(8, rank)]{};
        for (int i = 0; i < key.n; ++i) {
            u64 x = bits[j * key.n + i];
            if (!x)
                continue;
            auto b = packedFFT(x);
            for (int k = 0; k < key.h; ++k)
                mac(out[k], key.at(k, i), b);
        }
        for (int k = 0; k < key.h; ++k) {
            auto y = ifft(out[k]);
            for (int l = 0; l < D; ++l)
                v[(j * key.h + k) * D + l] = key.h > projections || y[l] <= P / 2 ? y[l] : y[l] - P;
        }
    });
}
inline Matrix projectionKey(Hash seed) {
    Matrix key(projections, H / D);
    vector<array<u64, 2>> bits(key.a.n);
    seed.get(bits.data(), bits.size() * 16);
    par_for(key.a.n, [&](int i) {
        auto [x, y] = bits[i];
        auto a = packedFFT(x), b = packedFFT(y);
        for (int k = 0; k < slotCount; ++k)
            key.a[i][k] = a[k] - b[k];
    });
    return key;
}
// If an operator is repeated over blocks, move the block weights
// through the adjoint first. Multiplication by the matrix happens once.
#ifdef RV_METAL_PROVER
// Device form. The key is a resident ring matrix, or the two bit masks
// of a signed binary projection. No weight plane crosses from the host.
inline void repeatedDevice(System &s, Section z, int rows, Section image, const Fold &beta,
                           const Weights &block, std::function<void(::Batch &, Buf, Buf, u32)> adjoint) {
    auto f = spectraOf(s, rows);
    int n = width * rows * D;
    auto keys = std::make_shared<::Shared<FR>>(rows);
    auto challenges = std::make_shared<::Shared<Ring>>(width);
    auto blocks = std::make_shared<::Shared<F>>(block.size());
    std::copy(f.begin(), f.end(), keys->p);
    std::copy(beta.f.begin(), beta.f.end(), challenges->p);
    std::copy(block.begin(), block.end(), blocks->p);
    // C and Y are the leading two complete block arrays. Their
    // transcript and physical digit layout stay unchanged.
    auto imageFactors = blocks;
    if (!s.blockWeights.empty()) {
        require(image.n == int(block.size()) * n && block == s.blockWeights, "repeated image");
        image.off /= block.size();
        image.n = n;
        imageFactors = std::make_shared<::Shared<F>>(1);
        (*imageFactors)[0] = F::one();
    }
    z = s.local(z);
    if (!s.foldedKeys) {
        auto list = s.foldedKeys = std::make_shared<vector<std::function<void(::Batch &, Buf, u32)>>>();
        s.deviceTerms.push_back({z, [z, list, blocks](Buf q) {
                                     ::Shared<F> v(H);
                                     ::Batch batch;
                                     u32 add = 0;
                                     for (auto &term : *list)
                                         term(batch, v, add++);
                                     batch.run("rv_image_weights", z.n / 128, 1, 1, 128, {v, *blocks, q},
                                               {u32(H), u32(z.d), u32(z.off), 1});
                                     batch.wait();
                                 }});
    }
    s.foldedKeys->push_back([keys, adjoint](::Batch &b, Buf v, u32 add) { adjoint(b, *keys, v, add); });
    s.deviceTerms.push_back({image, [=](Buf q) {
                                 ::Shared<F> u(n), bias(size_t(width) * rows);
                                 std::fill_n(bias.p, bias.n, F{});
                                 ::Batch batch;
                                 // rv_hom writes the negated products.
                                 batch.run("rv_hom", ceildiv(n / D, 4), 1, 1, 128,
                                           {*keys, *challenges, bias, device::tw(), u},
                                           {u32(rows), 0, u32(n / D), 1});
                                 batch.run("rv_image_weights", image.n / 128, 1, 1, 128, {u, *imageFactors, q},
                                           {u32(n), u32(image.d), u32(image.off), 1});
                                 batch.wait();
                             }});
}
#endif
inline void repeated(System &s, Section z, const Matrix &key, Section image, const Fold &beta,
                     const Weights &block) {
    auto f = spectraOf(s, key.h);
    int n = width * key.h * D;
    if (auto p = s.point) {
        auto collapse = [&](Section t, int rings) {
            int bands = rings * t.d * D / H;
            require(t.off % H == 0 && bands * H == rings * t.d * D, "block alignment");
            Weights w(bands);
            for (int j = 0; j < int(block.size()); ++j)
                for (int i = 0; i < bands; ++i)
                    w[i] = w[i] + block[j] * p->high[t.off / H + j * bands + i];
            return w;
        };
        auto a = collapse(image, n / D), b = collapse(z, H / D);
        auto scale = [&](Section t, int r, const Weights &w) {
            int off = r * t.d;
            F v{};
            for (int l = t.d - 1; l >= 0; --l)
                v = v.times(65536) + p->mid[(off + l) % 1024];
            return v * w[off / 1024];
        };
        Weights parts(key.h);
        par_for(key.h, [&](int k) {
            auto d = p->dual(f[k]);
            F sum{};
            for (int j = 0; j < width; ++j)
                sum = sum - scale(image, j * key.h + k, a) * Point::dot(beta.f[j], d);
            for (int j = 0; j < key.n; ++j)
                sum = sum + scale(z, j, b) * Point::dot(key.at(k, j), d);
            parts[k] = sum;
        });
        for (F part : parts)
            p->value = p->value + part;
        return;
    }
    auto u = std::make_shared<Weights>(n);
    auto v = std::make_shared<Weights>(H);
    par_for(width, [&](int j) {
        for (int k = 0; k < key.h; ++k) {
            FR r{};
            mac(r, beta.f[j], f[k], true);
            decode(r, u->data() + (j * key.h + k) * D);
        }
    });
    par_for(key.n, [&](int j) {
        FR r{};
        for (int k = 0; k < key.h; ++k)
            mac(r, key.at(k, j), f[k], true);
        decode(r, v->data() + j * D);
    });
    auto repeat = [&](Section t, auto w, bool neg) {
        bool contracted = false;
#ifdef RV_CPU_ONLY
        contracted = neg && !s.blockWeights.empty();
#endif
        s.ringsOf(t, [w, neg, block, contracted](int j, F *dst) {
            auto x = contracted ? F::one() : block[j * D / w->size()];
            if (neg)
                x = F{} - x;
            auto q = w->data() + j * D % w->size();
            for (int i = 0; i < D; ++i)
                dst[i] = x * q[i];
        });
    };
    repeat(image, u, true);
    repeat(z, v, false);
}
struct Batch {
    Cascade c;
    Grid &g;
    Wire &w;
    int blocks;
    size_t rows;
    Product leaf;
    Section C{}, Y{}, G{}, E{}, Z{};
    std::unique_ptr<Fold> beta;
    vector<Tensor> maps;
    vector<Pair> mix;
    array<i8, width * folds> alpha{};
    vector<Pair> col;
    F gamma{};
    Hash proj{"empty"};
    // walk passes one H-by-K bit matrix in column order at a time.
    using Visit = std::function<void(int, const u64 *)>;
    using Walk = std::function<void(const Visit &)>;
#ifdef RV_PM60_IMMA
    const u32 *packedHost = nullptr;
#endif
    Walk walk;
#ifdef RV_METAL_PROVER
    Buf packed = nil;
    Buf lut() const { return device::bitLut(bitFFT().get()); }
    void evaluateDevice() {
        constexpr int maxParts = 64;
        int n = blocks * H / D;
        ::Shared<Ring> tmp(width * 3 * maxParts);
        device::Digits output;
        for (int m = 0; m < int(maps.size()); m++) {
            maps[m].prepare();
            auto &a = *maps[m].resident;
#ifdef RV_DISCRETE
            int jobs = a.jobs ? int(a.jobs->n) : 0;
            int parts = std::clamp(ceildiv(std::max(a.small, jobs), 4), 1, maxParts);
            ::Batch b;
            if (a.small)
                b.run("rv_evaluate", parts, width, 1, 128, {packed, a.key, lut(), a.records, tmp},
                      {u32(a.small), u32(n), 0, u32(a.records.n)});
            if (a.jobs)
                b.run("rv_gate_eval", parts, width, 1, 128, {packed, *a.jobs, *a.factors, device::tw(), tmp},
                      {u32(a.jobs->n), u32(n), u32(a.small)});
            output.store(b, tmp, g.data.buffer(g.n), parts, width*3,
                         E.off + m*width*3*D*limbs, limbs);
            b.wait();
            a.jobs.reset();
            a.factors.reset();
#else
            constexpr int parts = maxParts, tile = 16 * H / D;
            ::slices(a.records.n, tile, [&](::Batch &b, u32 start, u32 count) {
                b.run("rv_evaluate", parts, width, 1, 128, {packed, a.key, lut(), a.records, tmp},
                      {count, u32(n), start, u32(a.records.n)});
                if (start + count == a.records.n)
                    output.store(b, tmp, g.data.buffer(g.n), parts, width * 3,
                                 E.off + m * width * extensionDegree * D * limbs, limbs);
            });
#endif
        }
        output.check();
    }
#endif
    Batch(Wire &w, Digest statement, int blocks, size_t rows, Walk walk, bool disk = false)
        : c(w, statement, disk, blocks), g(c.level[0]), w(w), blocks(blocks), rows(rows), leaf(rows), walk(walk) {
        c.tr.h.put(blocks);
        c.tr.h.put(rows);
        c.tr.h.put(rank);
        c.tr.h.put(width);
        c.tr.h.put(folds);
    }
    // Give the state owner the same prefix commitment from just the
    // balance columns. No execution columns enter either digest.
    size_t bindPrefix(int stateBlocks, array<Digest, 2> *roots) {
        require(!stateBlocks || (roots && !g.data.disk && 2 * stateBlocks <= blocks), "balance layout");
        C = g.take(blocks * width * rank * D);
        if (w.prove) {
#ifdef RV_RUNS
            auto &a = publicMatrix(128, rank, H / D);
#else
            Matrix a(rank, H / D);
            a.expand(128);
#endif
#ifdef RV_PM60_IMMA
            require(packedHost && C.off == 0 && !g.data.disk, "PM60 IMMA input");
            vector<Poly> key(a.a.n);
            par_for(key.size(), [&](int i) { key[i] = ifft(a.a[i]); });
            array<u64, 729 + 24> plan{};
            blockPlan(plan);
            g.data.mem.resize(C.len());
            if (auto error = pm60_commit(key.data(), plan.data(), packedHost, g.data.mem.data(), blocks))
                throw std::runtime_error(error);
#else
#ifdef RV_METAL_PROVER
#ifdef RV_DISCRETE
            if (packed) {
#else
            if (packed && rank == 7) {
#endif
                device::matrix("rv_block", packed, lut(), {a.a.p, a.a.n}, g.data.buffer(g.n), C, H / D, rank,
                               blocks);
            } else
#endif
            {
                Values v(width * rank * D);
                walk([&](int b, const u64 *p) {
                    blockImage(a, p, v);
                    g.set(C.sub(b * v.size(), v.size()), v);
                });
            }
#endif
        }
        size_t saved = g.n;
        size_t start = C.off;
        for (int side = 0; side < 2 && stateBlocks; ++side) {
            size_t count = size_t(stateBlocks) * width * rank * D * limbs;
            g.n = start + count;
            require(g.n <= saved, "balance layout");
            Digest seed{};
            if (w.prove) {
                Hash h("spliff/state/coins/v1");
                h.bytes(g.data.mem.data() + start, count * sizeof(i16));
                seed = h.digest();
                c.stateSeed = &seed;
            }
            size_t pos = w.pos;
            c.seal(0, start);
            c.stateSeed = nullptr;
            require(w.pos - pos == splitRank * D * 8 && g.n == start + count, "balance root");
            Hash root("spliff/state/root/v1");
            root.put(side);
            root.put(stateBlocks);
            root.bytes(w.buf.data() + pos, w.pos - pos);
            auto digest = root.digest();
            if (w.prove)
                (*roots)[side] = digest;
            else
                require((*roots)[side] == digest, "balance digest");
            c.tr.h.put(digest);
            start = g.n;
        }
        g.n = saved;
        return start;
    }
    void bind(int stateBlocks = 0, array<Digest, 2> *roots = nullptr) {
        size_t start = bindPrefix(stateBlocks, roots);
        require(start < g.n, "missing execution columns");
        c.seal(0, start);
        proj = c.tr.draw("spliff/outer/Bin1/v1");
    }
    void header(const u32 *gram, const auto &aux) {
        Y = g.take(blocks * width * projections * D, 2);
        require(Y.off % H == 0, "projection alignment");
        G = g.take(width * width, 2);
        if (w.prove) {
#ifdef RV_METAL_PROVER
            if (packed) {
                device::project(packed, blocks, proj, g.data.buffer(g.n), Y);
            } else
#endif
            {
                auto a = projectionKey(proj);
                Values v(width * projections * D);
                walk([&](int b, const u64 *p) {
                    blockImage(a, p, v);
                    g.set(Y.sub(b * v.size(), v.size()), v);
                });
            }
            g.set(G, Values(gram, gram + G.n));
        }
        leaf.reserve(g, w.prove);
        aux();
        c.seal(0, Y.off);
        auto seed = c.tr.draw("spliff/outer/alpha/v1");
        array<u8, 8192> bytes;
        seed.get(bytes.data(), bytes.size());
        int j = 0;
        for (auto x : bytes)
            if (x != 255) {
                alpha[j++] = int(x) - 127;
                if (j == width * folds)
                    break;
            }
        require(j == width * folds, "alpha sampling");
        SampleFp3 rng(c.tr.draw("spliff/outer/mixer/v1"));
        for (int k = 0; k < folds; ++k)
            mix.push_back({rng.field(), rng.field()});
        gamma = rng.field();
        for (int i = 0; i < width; ++i) {
            Pair x{};
            for (int j = 0; j < folds; ++j) {
                int a = alpha[i * folds + j];
                x.x = x.x + mix[j].x.times(a);
                x.y = x.y + mix[j].y.times(a);
            }
            col.push_back(x);
        }
    }
    void sumcheck(const u32 *gram, const auto &load) {
        // V7 uses the full Gram form. For V6 the diagonal is a linear
        // form with the very same column weights as the first factor.
        // The verifier batches both and Gram symmetry in finish().
        F target{};
        if (w.prove)
            for (int i = 0; i < width; ++i) {
                Dot d;
                for (int j = 0; j < width; ++j)
                    d.add(col[j].y, gram[i * width + j]);
                target = target + col[i].x * (d.value() - gamma.times(gram[i * width + i]));
            }
        leaf.run(c, target, rows, load);
    }
    void evaluate() {
        E = g.take(maps.size() * width * extensionDegree * D);
        std::optional<Span> lap;
        lap.emplace("finish.evaluate");
#ifdef RV_METAL_PROVER
        if (packed)
            evaluateDevice();
        else
#endif
            if (w.prove) {
            vector<FR> acc(maps.size() * width);
            walk([&](int b, const u64 *p) {
                for (int m = 0; m < int(maps.size()); ++m) {
                    vector<FR> q(H / D);
                    vector<int> live;
                    for (int i = 0; i < H / D; ++i) {
                        F w[D]{};
                        if (!maps[m].ring(b * (H / D) + i, w))
                            continue;
                        live.push_back(i);
                        q[i] = spectra(w);
                    }
                    if (live.empty())
                        continue;
                    par_for(width, [&](int j) {
                        auto &r = acc[m * width + j];
                        for (int i : live) {
                            auto bits = p[j * (H / D) + i];
                            if (!bits)
                                continue;
                            auto v = packedFFT(bits);
                            for (int u = 0; u < extensionDegree; ++u)
                                mac(r[u], q[i][u], v, true);
                        }
                    });
                }
            });
            for (int m = 0; m < int(maps.size()); ++m) {
                Values v(width * extensionDegree * D);
                for (int j = 0; j < width; ++j)
                    for (int u = 0; u < extensionDegree; ++u) {
                        auto y = ifft(acc[m * width + j][u]);
                        std::copy(y.begin(), y.end(), v.begin() + (j * extensionDegree + u) * D);
                    }
                g.set(E.sub(m * v.size(), v.size()), v);
            }
        }
        lap.emplace("finish.seal");
        c.seal(0, E.off);
        lap.emplace("finish.wfold");
        beta = std::make_unique<Fold>(width, c.tr.draw("spliff/outer/witness-fold/v1"));
        Z = g.take(blocks * H, 2);
#ifdef RV_METAL_PROVER
        if (packed)
#ifdef RV_DISCRETE
        {
            ::Shared<i32> key(width * D);
            ::Shared<u32> planes(D*3*width*2);
            std::copy_n(beta->c.p, key.n, key.p);
            ::Batch b;
            b.run("rv_wkey", width*D/128, D, 1, 128, {key, planes});
            b.run("rv_wdot", Z.n/D/32, 1, 1, 256, {packed, planes, g.data.buffer(g.n)},
                  {u32(Z.n/D), u32(Z.off)});
            b.wait();
        }
#else
            device::matrix("rv_wfold", packed, lut(), beta->f, g.data.buffer(g.n), Z, width, 1,
                           blocks * H / D);
#endif
        else
#endif
            if (w.prove)
            walk([&](int b, const u64 *p) {
                Values v(H);
                par_for(H / D, [&](int i) {
                    Ring x{};
                    for (int j = 0; j < width; ++j) {
                        auto bits = p[j * (H / D) + i];
                        if (bits)
                            mac(x, packedFFT(bits), beta->f[j]);
                    }
                    auto y = ifft(x);
                    for (int k = 0; k < D; ++k)
                        v[i * D + k] = y[k] > P / 2 ? y[k] - P : y[k];
                });
                g.set(Z.sub(b * H, H), v);
            });
    }
    void finish(Pair known, const auto &aux) {
        evaluate();
        c.descend(0, [&](System &eq) {
            std::optional<Span> part;
            part.emplace("eq0.repeated");
            auto b = eq.random(blocks);
#ifdef RV_CPU_ONLY
            if (!eq.point && !g.data.disk && blocks > 24 && !C.off && Y.off == C.len() &&
                G.off == Y.off + Y.len()) {
                eq.blockWeights = b;
                eq.firstStride = C.len() / blocks;
                eq.secondStride = Y.len() / blocks;
            }
#endif
#ifdef RV_METAL_PROVER
            if (eq.deviceLinear) {
#ifdef RV_DISCRETE
                if (blocks >= 4 && !C.off && Y.off == C.len() && G.off == Y.off + Y.len()) {
                    eq.blockWeights = b;
                    eq.firstStride = C.len() / blocks;
                    eq.secondStride = Y.len() / blocks;
                }
#endif
                auto &key = publicMatrix(128, rank, H / D);
                Buf resident = device::keyBuffer({key.a.p, key.a.n});
                repeatedDevice(eq, Z, rank, C, *beta, b, [resident](::Batch &batch, Buf f, Buf v, u32 add) {
                    batch.run("rv_keyterm", ceildiv(H / D * 32, 128), 1, 1, 128, {resident, f, device::tw(), v},
                              {u32(H / D), 0, add, u32(rank)});
                });
                auto masks = std::make_shared<::Shared<array<u64, 2>>>(projections * H / D);
                proj.get(masks->p, masks->size());
                Buf table = lut();
                repeatedDevice(eq, Z, projections, Y, *beta, b, [masks, table](::Batch &batch, Buf f, Buf v, u32 add) {
                    batch.run("rv_bitkeyterm", ceildiv(H / D * 32, 128), 1, 1, 128,
                              {*masks, table, f, device::tw(), v}, {u32(H / D), 0, add, u32(projections)});
                });
            } else
#endif
            {
                {
#ifdef RV_RUNS
                    auto &key = publicMatrix(128, rank, H / D);
#else
                    Matrix key(rank, H / D);
                    key.expand(128);
#endif
                    repeated(eq, Z, key, C, *beta, b);
                }
                repeated(eq, Z, projectionKey(proj), Y, *beta, b);
            }
            part.emplace("eq0.gram");
            auto [initial, x, y] = leaf.bind(eq);
            eq.rhs = eq.rhs - x * known.x - y * known.y;
            auto u = eq.random(width), v = eq.random(width);
            if (eq.point)
                eq.point->gram(G, col, u, v, initial, gamma);
#ifdef RV_METAL_PROVER
            else if (eq.deviceLinear) {
                auto input = std::make_shared<::Shared<F>>(4 * width + 2);
                for (int j = 0; j < width; ++j) {
                    (*input)[j] = col[j].x;
                    (*input)[width + j] = col[j].y;
                    (*input)[2 * width + j] = u[j];
                    (*input)[3 * width + j] = v[j];
                }
                (*input)[4 * width] = initial;
                (*input)[4 * width + 1] = gamma;
                eq.deviceTerms.push_back({eq.local(G), [input, G = eq.local(G)](Buf q) {
                                              ::Batch batch;
                                              batch.run("rv_gramweights", width * width / 128, 1, 1, 128,
                                                        {*input, q}, {u32(width), u32(G.off), u32(G.d)});
                                              batch.wait();
                                          }});
            }
#endif
            else {
                Weights weights(G.n);
                for (int j = 0; j < width; ++j)
                    for (int k = 0; k < width; ++k)
                        weights[j * width + k] = initial * col[j].x * (j == k ? col[k].y - gamma : col[k].y) +
                                                 u[j] * v[k] - u[k] * v[j];
                eq.table(G, std::move(weights));
            }
            vector<Weights> coeff(maps.size(), Weights(width));
            for (int j = 0; j < width; ++j)
                coeff[0][j] = x * col[j].x + y * col[j].y;
            part.emplace("eq0.aux");
            aux(eq, coeff);
            part.emplace("eq0.maps");
            for (int m = 0; m < int(maps.size()); ++m) {
                auto eta = randomEta(eq);
                evals(eq, E.sub(m * width * extensionDegree * D, width * extensionDegree * D), beta->f, coeff[m], eta);
                maps[m].adjoint(eq, Z, eta);
            }
        });
        require(w.pos == w.buf.size(), "trailing proof bytes");
    }
};
inline Batch::Walk columns(const u32 *bits, int height) {
    return [=](const Batch::Visit &visit) {
        vector<u64> block(width * H / D);
        for (int b = 0; b < height / H; ++b) {
            for (int i = 0; i < width; ++i)
                memcpy(block.data() + i * (H / D), bits + (size_t(i) * height + b * H) / 32, H / 8);
            visit(b, block.data());
        }
    };
}
inline Pair contracted(const Batch &b, const i16 *z) {
    Dot a, d;
    for (int i = 0; i < folds; ++i) {
        a.add(b.mix[i].x, z[i]);
        d.add(b.mix[i].y, z[i]);
    }
    return {a.value(), d.value() - b.gamma};
}
inline F total(span<const F> v) {
    F x{};
    for (auto a : v)
        x = x + a;
    return x;
}
inline F inverse(F x) {
#ifdef RV_PM60
    return x.inverse();
#else
    F y{fp61_reduce(u128(x.a) * x.a + 5 * u128(P - x.b) * x.c),
        fp61_reduce(5 * u128(x.c) * x.c + u128(P - x.a) * x.b),
        fp61_reduce(u128(x.b) * x.b + u128(P - x.a) * x.c)};
    auto n = (x * y).a;
    require(n != 0, "zero denominator");
    u64 a = 1;
    for (u64 k = P - 2; k; k >>= 1) {
        if (k & 1)
            a = fp61_reduce(u128(a) * n);
        n = fp61_reduce(u128(n) * n);
    }
    return y.times(a);
#endif
}
} // namespace paired
