#pragma once
// The separate CUDA staging script still consumes the v4 headers.
#ifdef SPLIFF_Q36
#include "q36/cascade.hpp"
#else
#include "gaussian.hpp"
#include "contract.hpp"

namespace pcs {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
// The low log2(rows) variables select rings. Put eight consecutive
// coefficients in the lanes so those rounds never need a lane shuffle.
struct Pair8 {
    fp8::Cubic x, y;
    [[gnu::always_inline]] Pair8 fold(const Pair8 &b, const fp8::Cubic &r) const {
        return {x + (b.x - x) * r, y + (b.y - y) * r};
    }
    Pair lane(int k) const { return {x.lane(k), y.lane(k)}; }
};
using LinearEntry = Pair8;
#else
using LinearEntry = Pair;
#endif
struct LinearTable : Shared<LinearEntry> {
    int rows;
    bool base;
    LinearTable(size_t n, int rows, bool base)
        : Shared<LinearEntry>(n * sizeof(Pair) / sizeof(LinearEntry)), rows(rows), base(base) {
        CHECK(rows >= 2 && std::has_single_bit(unsigned(rows)) && n % (8 * rows) == 0);
    }
};
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
// Each worker compacts one ring-index run in place. Once the first
// message is known, fold the previous round and contract the next one
// in the same traversal. Fiat-Shamir still separates consecutive rounds.
template <class Consume>
static vector<Pair> ringRounds(LinearTable &a, Consume consume) {
    const int groups = a.n / a.rows;
    vector<Round> sums(groups);
    fp8::Cubic r{};
    for (int rows = a.rows; rows > 1; rows /= 2) {
        par(groups, [&](int g) {
            Pair8 *run = a.p + g * a.rows;
            fp8::Cubic at0{}, at1{}, lead{};
            for (int i = 0; i < rows; i += 2) {
                if (rows < a.rows) {
                    run[i] = run[2 * i].fold(run[2 * i + 1], r);
                    run[i + 1] = run[2 * i + 2].fold(run[2 * i + 3], r);
                }
                auto &x = run[i], &y = run[i + 1];
                if (a.base && rows == a.rows) {
                    // Before folding a digit is in the base field.
                    auto mul = [](fp8::V t, const fp8::Cubic &z) {
                        fp8::Product a, b, c;
                        a.mac(t, z.a);
                        b.mac(t, z.b);
                        c.mac(t, z.c);
                        return fp8::Cubic{a.value(), b.value(), c.value()};
                    };
                    at0 = at0 + mul(x.x.a, x.y);
                    at1 = at1 + mul(y.x.a, y.y);
                    lead = lead + mul((x.x - y.x).a, x.y - y.y);
                } else {
                    at0 = at0 + x.x * x.y;
                    at1 = at1 + y.x * y.y;
                    lead = lead + (x.x - y.x) * (x.y - y.y);
                }
            }
            sums[g] = {at0.sum(), at1.sum(), lead.sum()};
        });
        Round q{};
        for (auto s : sums)
            q = q + s;
        r = fp8::Cubic::splat(consume(q));
    }
    vector<Pair> end(groups * 8);
    for (int i = 0; i < groups; ++i) {
        auto p = a.p + i * a.rows;
        auto v = p[0].fold(p[1], r);
        for (int j = 0; j < 8; ++j)
            end[i * 8 + j] = v.lane(j);
    }
    return end;
}
#endif
struct Linear {
    Tape &tape;
    vector<F> mask, point;
    int rounds;
    F claim{}, prefix{};
    Linear(Tape &t, int n, F start, const F *coeff)
        : tape(t), mask(coeff, coeff + 2 * n), rounds(n), claim(start) {}
    F message(Round raw) {
        int i = point.size(), left = rounds - 1 - i;
        F x = mask[2 * i], d = mask[2 * i + 1];
        Round q = raw + Round{prefix + x, prefix - x, d} * F::from(1ll << left);
        if (tape.prove && claim != q.at0 + q.at1)
            throw std::runtime_error("linear recurrence n=" + std::to_string(rounds) +
                                     " i=" + std::to_string(i));
        q.at0 = tape.field(q.at0);
        q.at1 = claim - q.at0;
        q.leading = tape.field(q.leading);
        auto t = Sample(tape.h).field();
        point.push_back(t);
        prefix = prefix + Round{x, F{} - x, d}.eval(t);
        claim = q.eval(t);
        return t;
    }
    // A non-power-of-two tile count has implicit zero suffixes.
    // Recover the unmasked total from the first two endpoints, before
    // absorbing either. The final right operand is the folded linear form.
    template <class Start>
    vector<Pair> run(Device *gpu, int len, LinearTable &a, Start start) {
        auto consume = [&](Round raw) {
            if (point.empty())
                claim = start(raw.at0 + raw.at1);
            return message(raw);
        };
        if (!tape.prove) {
            while (int(point.size()) < rounds)
                consume({});
            return {};
        }
        vector<Pair> end;
        if (gpu) {
            end = gpu->linear(len, rounds, consume);
        } else {
            CHECK(a.size() == sizeof(Pair) * len);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            auto residual = ringRounds(a, consume);
            Pair *in = residual.data();
            size_t n = residual.size();
#else
            Pair *in = a.p;
            size_t n = a.n;
#endif
            Shared<Pair> b((n + 1) / 2);
            Pair *out = b.p;
            while (int(point.size()) < rounds) {
                constexpr int block = 1024;
                int chunks = ceildiv(n, 2 * block);
                vector<Round> sums(chunks);
                par(chunks, [&](int p) {
                    Round q{};
                    for (size_t i = p * 2 * block; i < std::min(n, size_t(p + 1) * 2 * block); i += 2) {
                        Pair x = in[i], y = i + 1 < n ? in[i + 1] : Pair{};
                        q = q + Round{x.prod(), y.prod(), (x - y).prod()};
                    }
                    sums[p] = q;
                });
                Round q{};
                for (auto s : sums)
                    q = q + s;
                auto r = consume(q);
                par(chunks, [&](int p) {
                    for (size_t i = p * 2 * block; i < std::min(n, size_t(p + 1) * 2 * block); i += 2) {
                        Pair x = in[i], y = i + 1 < n ? in[i + 1] : Pair{};
                        out[i / 2] = x + (y - x) * r;
                    }
                });
                n = (n + 1) / 2;
                std::swap(in, out);
            }
            end.assign(in, in + n);
        }
        F check = prefix;
        for (auto v : end)
            check = check + v.prod();
        require(claim == check, "linear terminal");
        return end;
    }
};
struct Layer {
    vector<Matrix> list;
    int cols = 0;
    vector<F> q;
    F target{};
    int add(int count) {
        int start = cols;
        cols += count;
        list.push_back({count, {}, {}});
        return start;
    }
};
// The column order in each layer is append-only. For each added table,
// commit the next digit table up to the blinded terminal columns before
// the caller can obtain another Fiat-Shamir challenge.
struct Cascade {
    Tape &tape;
    Engine &engine;
    Coins *coins;
    Layer layer[last + 1];
    Terminal term;
    static constexpr int bankSize = 2 * 29 + 1;
    array<F, bankSize * last> bank{}, bankWeight{};
    F bankTarget{}, priorDelta{};
    int bankCol;
    std::function<F(const Point &)> side;
    vector<F> w, y;
    F scale;
    explicit Cascade(Tape &t, Engine &e, Coins *coins)
        : tape(t), engine(e), coins(coins), term{e.keys[last]} {
        Table vals;
        if (t.prove) {
            Sample s(coins->next());
            vals.resize(bank.size() * 24);
            for (int i = 0; i < int(bank.size()); ++i) {
                bank[i] = s.field();
                encode(bank[i], 8, &vals[24 * i]);
            }
        }
        bankCol = bind(last, bank.size() * 24, std::move(vals));
    }
    int bind(int step, int len, Table v) {
        int h = height[step], n = ceildiv(len, h);
        int off = layer[step].add(n);
        auto &m = layer[step].list.back();
        if (tape.prove) {
            // The bank is the first terminal column. All later device
            // payloads are already in place, including their zero padding.
            bool resident = engine.device && !(step == last && off == 0);
            CHECK(int(v.size()) == (resident ? 0 : len));
            if (step == last) {
                m.x.resize(responseN * n);
                vector<i8> random((responseN - h) * n);
                coins->next().get(random.data(), random.size());
                for (int j = 0; j < n; ++j) {
                    i32 *dst = m.x.data() + j * responseN;
                    if (!resident)
                        std::copy_n(v.data() + j * h, std::min(h, len - j * h), dst);
                    std::copy_n(&random[(responseN - h) * j], responseN - h, dst + h);
                }
                m.cm = engine.device ? engine.device->terminal(off, n, m.x)
                                     : engine.commit(step, m.x.data(), n);
            } else if (!engine.device) {
                m.x = std::move(v);
                m.x.resize(h * n);
            }
        }
        if (step == last) {
            m.cm.resize(n);
            tape.data(m.cm.data(), n * sizeof(Image));
            for (const auto &u : m.cm)
                for (auto a : u)
                    require(a < prime, "noncanonical image");
        } else
            images(step, m.x.data(), off, n);
        return off;
    }
    int images(int step, const i32 *x, int off, int n) {
        Table v;
        int b = bits(step + 1), d = 64 / b;
        if (tape.prove) {
            if (engine.device)
                engine.device->images(step, off * height[step], n,
                                      layer[step + 1].cols * height[step + 1], x);
            else {
                auto cm = engine.commit(step, x, n, step == 0);
                v = engine.reset((const i64 *)cm.data(), n * width, b, d);
            }
        }
        return bind(step + 1, n * width * d, std::move(v));
    }
    void record(int step, const Linear &sc, F scale) {
        for (int i = 0; i < sc.rounds; i++) {
            F r = sc.point[i];
            bankWeight[step * bankSize + 2 * i] = scale * (ONE - r - r);
            bankWeight[step * bankSize + 2 * i + 1] = scale * r * (r - ONE);
        }
    }
    static void addDigits(F *q, int b, int n, F val) {
        for (int k = 0; k < n; ++k) {
            q[k] = q[k] + val;
            val = mulbase(val, 1ull << b);
        }
    }
    static void addField(F *q, int b, F val) {
        for (int j = 0; j < 3; ++j) {
            addDigits(q, b, 64 / b, val);
            q += 64 / b;
            val = {reduce(u128(val.c) * 5), val.a, val.b};
        }
    }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Pair adjacent coefficients for DPWSSD. The anti-periodic extension
    // supplies the sign of the wrap. Flush i32 partials every 128 columns
    // (128 * 32 * 8 * 32768 <= 2^30), before adding into the i64 result.
    template <class Get>
    static void combineShort(int h, const vector<Ring> &c, Get get, const u32 *packed, i64 *dst) {
        int cols = c.size();
        par(h / D, [&](int t) {
            i64 total[D]{};
            for (int first = 0; first < cols; first += 128) {
                __m512i even{}, odd{};
                for (int j = first; j < std::min(cols, first + 128); ++j) {
                    alignas(64) i16 ext[2 * D];
                    __m512i x;
                    if (packed) {
                        u32 mask = packed[size_t(j) * (H / D) + t];
                        if (!mask)
                            continue;
                        x = _mm512_maskz_set1_epi16(mask, 1);
                    } else {
                        for (int k = 0; k < D; ++k)
                            ext[D + k] = get(j, t * D + k);
                        x = _mm512_load_si512(ext + D);
                    }
                    _mm512_store_si512(ext + D, x);
                    _mm512_store_si512(ext, _mm512_sub_epi16(_mm512_setzero_si512(), x));
                    for (int k = 0; k < D; k += 2) {
                        auto a = _mm512_set1_epi32((u32(u16(c[j][k])) << 16) | u16(c[j][k + 1]));
                        even = _mm512_dpwssd_epi32(even, a, _mm512_loadu_si512(ext + D - k - 1));
                        odd = _mm512_dpwssd_epi32(odd, a, _mm512_loadu_si512(ext + D - k));
                    }
                }
                for (int i = 0; i < D / 2; ++i) {
                    total[i * 2] += ((__v16si)even)[i];
                    total[i * 2 + 1] += ((__v16si)odd)[i];
                }
            }
            std::copy_n(total, D, dst + t * D);
        });
    }
#endif
    // Carry the *same* evaluations, images and integer combination into
    // the following layer. Neither the digit fold nor its mask is public.
    template <class Get> Carry fold(int step, Linear &sc, vector<Eval> coeff, Get get, int count = 0,
                                    const u32 *packed = nullptr) {
        int h = height[step], cols = count ? count : int(coeff.size()), d = digits(step + 1),
            b = bits(step + 1);
        auto row = eq(sc.point.data(), lg(h / D));
        Table ev;
        auto dest = [&] { return layer[step + 1].cols * height[step + 1]; };
        if (engine.device)
            engine.device->openRows(step, cols, dest(), row);
        else if (tape.prove) {
            ev.resize(size_t(cols) * D * 3 * d);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            // The equality weights sum to one, including at Boolean points.
            par(cols, [&](int j) {
                for (int k = 0; k < D; k += 8) {
                    fp8::Cubic result;
                    if (packed) {
                        fp8::BitDot acc;
                        auto src = (const u8 *)(packed + size_t(j) * (H / D));
                        for (int i = 0; i < h / D; ++i)
                            acc.mac(row[i], src[i * 4 + k / 8]);
                        result = acc.value();
                    } else {
                        fp8::ShortDot acc;
                        for (int i = 0; i < h; i += D) {
                            fp8::V x;
                            for (int l = 0; l < 8; ++l)
                                x[l] = fp8::ShortDot::bias + get(j, i + k + l);
                            acc.mac(row[i / D], x);
                        }
                        result = acc.value(F::from(fp8::ShortDot::bias));
                    }
                    for (int l = 0; l < 8; ++l)
                        encode(result.lane(l), b, &ev[(j * D + k + l) * 3 * d]);
                }
            });
#else
            par(cols, [&](int j) {
                Dot sums[D];
                for (int i = 0; i < h; i += D)
                    for (int k = 0; k < D; ++k)
                        sums[k].add(row[i / D], get(j, i + k));
                for (int k = 0; k < D; ++k)
                    encode(sums[k].sum(), b, &ev[(j * D + k) * 3 * d]);
            });
#endif
        }
        int start = bind(step + 1, cols * D * 3 * d, std::move(ev));
        auto c = draw(tape.h, cols);
        Table z;
        int planes = step + 1 == last ? 5 : 3;
        if (engine.device)
            engine.device->combine(step, dest(), c);
        else if (tape.prove) {
            vector<i64> acc(h);
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            // Only the binary and K=256 first hops are known to fit
            // signed words. Later tables include the projection values.
            if (packed || (step == 0 && K == 256)) {
                combineShort(h, c, get, packed, acc.data());
            } else
#endif
            {
                par(h / D, [&](int t) {
                    i64 v[D] = {};
                    for (int j = 0; j < cols; ++j) {
                        i32 tmp[D];
                        for (int l = 0; l < D; l++)
                            tmp[l] = get(j, t * D + l);
                        shift(c[j], tmp, v);
                    }
                    std::copy_n(v, D, &acc[t * D]);
                });
            }
            z = engine.reset(acc.data(), h, b, planes);
        }
        int tail = bind(step + 1, h * planes, std::move(z));
        return {std::move(row), std::move(coeff), std::move(c), sc.claim, 0, start, tail};
    }
    // Sample fresh independent weights only after the next layer is bound.
    void equations(int step, const Carry &prev, const Fold *alpha, int blocks) {
        Layer &l = layer[step];
        int h = height[step], b = bits(step), d = 64 / b;
        int n = prev.c.size(), prior = height[step - 1];
        if (tape.prove && !engine.device)
            l.q.resize(size_t(l.cols) * h);
        tape.h.put(step);
        Sample sample(tape.h);
        w = randoms(sample, width);
        y = randoms(sample, D);
        scale = sample.field();
        recordWeight(step - 1, scale);
        l.target = l.target + scale * prev.target;
        auto &previous = bankWeight[step * bankSize - 1];
        auto accumulated = previous;
        previous = scale;
        priorDelta = accumulated;
        if (step == last)
            previous = previous + priorDelta;
        if (!tape.prove)
            return;
        if (engine.device) {
            vector<int> counts;
            for (auto &m : layer[step - 1].list)
                counts.push_back(m.count);
            engine.device->equations(step, l.cols, prev, w, y, scale, counts, bankWeight);
            return;
        }
        int planes = step == last ? 5 : 3;
        auto a = engine.keys[step - 1].transpose(w);
        par(prior / D, [&](int t) {
            for (int j = t * D; j < (t + 1) * D; ++j)
                addDigits(&l.q[prev.z * h + j * planes], b, planes, a[j] + prev.row[t] * y[j % D]);
        });
        par(n, [&](int i) {
            auto cy = act(prev.c[i], y.data(), true);
            for (int j = 0; j < D; ++j)
                addField(&l.q[prev.ev * h + (i * D + j) * d * 3], b, scale * prev.coeff[i][j] - cy[j]);
        });
        // C is column-major, then block-major. For SPLIFF apply alpha
        // transposed to the polynomial challenges before the ring action.
        int count = alpha ? blocks * K : n;
        int col = 0, cmOffset = step == last ? 1 : 0;
        for (const auto &m : layer[step - 1].list) {
            int size = m.count;
            par(size, [&](int idx) {
                int i = idx + col;
                auto dst = &l.q[(prev.cm + cmOffset) * h + idx * d * width];
                i32 poly[D] = {};
                if (alpha) {
                    for (int t = 0; t < T; ++t) {
                        int x = alpha->alpha[(i / blocks) * T + t];
                        for (int k = 0; k < D; ++k)
                            poly[k] += x * prev.c[t * blocks + i % blocks][k];
                    }
                } else
                    for (int k = 0; k < D; ++k)
                        poly[k] = prev.c[i][k];
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                // The negative transpose uses poly[k-j] with an extra
                // minus sign before wrapping. |poly| <= 19 * 127 * 8.
                alignas(64) u64 rev[2 * D];
                for (int k = 0; k < D; ++k) {
                    rev[D - 1 - k] = fp8::ShortDot::bias - poly[k];
                    rev[2 * D - 1 - k] = fp8::ShortDot::bias + poly[k];
                }
                for (int r = 0; r < width; r += D) {
                    F bias{};
                    for (int k = 0; k < D; ++k)
                        bias = bias + w[r + k];
                    bias = bias.times(fp8::ShortDot::bias);
                    for (int j = 0; j < D; j += 8) {
                        fp8::ShortDot dot;
                        for (int k = 0; k < D; ++k)
                            dot.mac(w[r + k], _mm512_loadu_si512(rev + D - 1 - k + j));
                        auto v = dot.value(bias);
                        for (int k = 0; k < 8; ++k)
                            addDigits(dst + (r + j + k) * d, b, d, v.lane(k));
                    }
                }
#else
                for (int j = 0; j < width; ++j) {
                    Dot s;
                    for (int k = 0; k < D; ++k) {
                        int z = k - j % D;
                        s.add(w[j / D * D + k], z < 0 ? poly[z + D] : -poly[z]);
                    }
                    addDigits(dst + j * d, b, d, s.sum());
                }
#endif
            });
            col += size;
            // Every child image table is aligned separately.
            cmOffset += ceildiv(size * width * d, h);
        }
        CHECK(col == count);
    }
    void recordWeight(int step, F x) {
        for (int i = 0; i < bankSize - 1; i++)
            bankWeight[step * bankSize + i] = bankWeight[step * bankSize + i] * x;
    }
    // Row variables come first. The ring coordinate and column variables
    // follow. Only the first part of the point is needed for a ring-linear
    // opening, since the other two factors are applied to the evaluations.
    int finish(Carry prev, const Fold *alpha, int blocks, const CDT *cdt) {
        Table terminalData;
        for (int step = 1; step <= last; step++) {
            auto &l = layer[step];
            equations(step, prev, step == 1 ? alpha : nullptr, blocks);
            int h = height[step], cols = l.cols;
            bool terminal = step == last;
            int rows = terminal ? active : h;
            int nr = lg(rows / D), n = nr + lg(D) + lg(cols);
            vector<const i32 *> x;
            vector<F> mix, mask;
            auto gpu = engine.device;
            if (terminal && gpu) {
                terminalData.resize(cols * responseN);
                gpu->terminalValues(terminalData);
                for (int j = 0; j < cols; ++j)
                    x.push_back(terminalData.data() + j * responseN);
            } else if (tape.prove && !gpu)
                for (auto &m : l.list)
                    for (int j = 0; j < m.count; j++)
                        x.push_back(&m.x[j * stride(step)]);
            if (terminal) {
                CHECK(n <= terms);
                if (tape.prove && !gpu)
                    for (int i = 0; i < int(bank.size()); i++)
                        addField(&l.q[bankCol * h + i * 24], 8, bankWeight[i]);
                tape.h.put(0x544d4153u);
                Sample sm(tape.h);
                mix = randoms(sm, cols * D);
                mask.resize(2 * n);
                if (tape.prove)
                    for (int k = 0; k < n * 2; ++k) {
                        Dot v;
                        for (int j = 0; j < cols; j++)
                            for (int u = 0; u < D; ++u)
                                v.add(mix[j * D + u], x[j][active + k * D + u]);
                        mask[k] = v.sum();
                    }
            }
            CHECK(terminal || 2 * n <= bankSize);
            // The previous Libra equation also contains secrets committed
            // in the bank. Bind the split with a fresh additive mask and
            // carry that difference to the terminal linear equation.
            if (terminal)
                l.target = l.target + bankTarget;
            Linear sc(tape, n, l.target, terminal ? mask.data() : &bank[step * bankSize]);
            if (!terminal)
                sc.prefix = bank[(step + 1) * bankSize - 1];
            int len = cols * D * (1 << nr);
            LinearTable pairs(tape.prove && !gpu ? len : 0, 1 << nr, true);
            if (pairs.n) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                par(len / 512, [&](int tile) {
                    int j = (tile * 512) / (D << nr);
                    int base = (tile * 512) % (D << nr);
                    for (int k = base; k < base + 512; k += 8) {
                        Pair8 p{};
                        if (k < rows) {
                            auto a = _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(x[j] + k)));
                            p.x.a = fp8::add(a, _mm512_srai_epi64(a, 63) & fp8::broadcast(prime));
                        }
                        if (k < h)
                            for (int i = 0; i < 8; ++i)
                                p.y.put(i, l.q[j * h + k + i]);
                        pairs[((j * D + k % D) / 8 << nr) + k / D] = p;
                    }
                });
#else
                par(cols, [&](int j) {
                    for (int k = 0; k < (D << nr); k++) {
                        int idx = ((j * D + k % D) << nr) + k / D;
                        pairs[idx] = {k < rows ? F::from(x[j][k]) : F{}, k < h ? l.q[j * h + k] : F{}};
                    }
                });
#endif
            }
            auto end = sc.run(gpu, len, pairs, [&](F total) {
                if (terminal)
                    return l.target;
                auto start = tape.field(total + sc.prefix.times(1ll << n));
                bankWeight[(step + 1) * bankSize - 1] = F::from(-(1ll << n));
                auto r = Sample(tape.h).field();
                tape.h.put(r);
                for (int i = 0; i < (step - 1) * bankSize; i++)
                    bankWeight[i] = bankWeight[i] * r;
                bankWeight[step * bankSize - 1] =
                    bankWeight[step * bankSize - 1] + priorDelta * (step == 1 ? ONE : r);
                bankTarget = bankTarget * r + l.target - start;
                if (tape.prove) {
                    F check{};
                    for (int j = 0; j < (step + 1) * bankSize; j++)
                        check = check + bank[j] * bankWeight[j];
                    require(bankTarget == check, "mask bank split");
                }
                return start;
            });
            vector<F> er, ec;
            if (tape.prove || terminal) {
                er = eq(sc.point.data(), nr);
                ec = eq(sc.point.data() + nr, lg(D) + lg(cols));
            }
            F value{};
            if (tape.prove) {
                CHECK(end.size() == 1);
                value = end.front().y;
                vector<F>().swap(l.q);
            } else {
                Point pt(step, sc.point, nr);
                value = pt.images(layer[step - 1], prev, w, step == 1 ? alpha : nullptr, blocks,
                                  terminal ? 1 : 0) +
                        pt.evaluations(prev, y, scale) +
                        pt.reset(engine.keys[step - 1], prev, w, y, terminal ? 5 : 3);
                if (step == 1)
                    value = value + side(pt);
                if (terminal)
                    for (int i = 0; i < int(bank.size()); ++i)
                        value = value + pt.field(bankCol * h + i * 24) * bankWeight[i];
            }
            if (!terminal) {
                // Keep the verifier's equality tensor factored. Only the
                // prover needs all columns of the integer opening.
                vector<Eval> coef(tape.prove ? cols : 1);
                if (tape.prove) {
                    for (int j = 0; j < cols * D; ++j)
                        coef[j / D][j % D] = value * ec[j];
                } else {
                    auto lane = eq(sc.point.data() + nr, lg(D));
                    for (int k = 0; k < D; ++k)
                        coef[0][k] = value * lane[k];
                }
                record(step, sc, ONE);
                prev = fold(step, sc, std::move(coef), [&](int j, int i) { return x[j][i]; }, cols);
                if (!tape.prove)
                    prev.columns = eq(sc.point.data() + nr + lg(D), lg(cols));
                for (auto &m : l.list)
                    Table().swap(m.x);
            } else {
                term.row = er;
                term.basis.resize(terms * 2);
                for (int i = 0; i < n; i++) {
                    F r = sc.point[i];
                    term.basis[2 * i] = ONE - r - r;
                    term.basis[2 * i + 1] = r * (r - ONE);
                }
                term.data = x;
                F total{};
                int j = 0;
                for (auto &m : l.list)
                    for (const auto &image : m.cm) {
                        Terminal::Opening v{image, {}, {}};
                        if (tape.prove) {
                            v.value = evaluate(x[j], term.row, active);
                            v.mask = evaluate(x[j] + active, term.basis, 2 * terms * D);
                        }
                        for (auto &f : v.value)
                            f = tape.field(f);
                        for (auto &f : v.mask)
                            f = tape.field(f);
                        term.pub.push_back(v);
                        total = total + dot(&mix[j * D], v.mask.data(), D) +
                                value * dot(&ec[j * D], v.value.data(), D);
                        ++j;
                    }
                require(total == sc.claim, "last linear equation");
                return term.finish(tape, coins, cdt);
            }
        }
        throw std::logic_error("missing terminal layer");
    }
};
} // namespace pcs
#endif
