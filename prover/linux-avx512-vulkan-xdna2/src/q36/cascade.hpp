#pragma once
#include "gaussian.hpp"
#include "contract.hpp"
#ifdef SPLIFF_Q36_CAP
#include "linux-cap.hpp"
#endif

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
template <class Consume> static vector<Pair> ringRounds(LinearTable &a, Consume consume) {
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
// The first round consumes signed base-field digits. Read them directly
// from the committed tables. Its interpolant fits in the old weight array,
// so the large layer needs no second allocation or full-table transpose.
struct DigitRows {
    const vector<const i32 *> &x;
    F *weights;
    int height;
    using Cubic = fp8::Cubic;
    static Cubic load(const F *p) {
        auto a = _mm512_loadu_si512(p);
        auto b = _mm512_loadu_si512((const u64 *)p + 8);
        auto c = _mm512_loadu_si512((const u64 *)p + 16);
        auto column = [=](int j) {
            auto ix =
                _mm512_add_epi64(_mm512_setr_epi64(0, 3, 6, 9, 12, 15, 18, 21), fp8::broadcast(j));
            return _mm512_mask_permutexvar_epi64(_mm512_permutex2var_epi64(a, ix, b),
                                                 _mm512_cmpge_epi64_mask(ix, fp8::broadcast(16)), ix,
                                                 c);
        };
        return {column(0), column(1), column(2)};
    }
    // |v| < 2^32. Negating the other factor keeps the IFMA input
    // unsigned. At most 512 products enter either limb before reduction.
    struct BaseSum {
        Cubic lo{}, hi{};
        void mac(__m512i v, Cubic y) {
            auto neg = _mm512_movepi64_mask(v);
            auto x = _mm512_abs_epi64(v);
            auto add = [&](auto &l, auto &h, auto a) {
                auto b = _mm512_mask_sub_epi64(a, neg, fp8::broadcast(prime), a);
                l = _mm512_madd52lo_epu64(l, x, b);
                h = _mm512_madd52hi_epu64(h, x, b);
                h = _mm512_madd52lo_epu64(h, x, _mm512_srli_epi64(b, 52));
            };
            add(lo.a, hi.a, y.a);
            add(lo.b, hi.b, y.b);
            add(lo.c, hi.c, y.c);
        }
        F sum() const {
            return Cubic{fp8::low(lo.a, hi.a), fp8::low(lo.b, hi.b), fp8::low(lo.c, hi.c)}.sum();
        }
    };
    static __m512i digit(const i32 *p) {
        return _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)p));
    }
    static Cubic scale(__m512i a, Cubic b) {
        BaseSum s;
        s.mac(a, b);
        return {fp8::low(s.lo.a, s.hi.a), fp8::low(s.lo.b, s.hi.b), fp8::low(s.lo.c, s.hi.c)};
    }
    template <class Consume> vector<Pair> run(Consume consume) const {
        int rows = height / D, groups = x.size() * D / 8;
        CHECK(rows >= 4 && rows <= 1024);
        vector<Round> sums(groups);
        auto challenge = [&] {
            Round total{};
            for (auto v : sums)
                total = total + v;
            return fp8::Cubic::splat(consume(total));
        };
        par(groups, [&](int g) {
            int col = g / 8, lane = g % 8 * 8;
            auto p = x[col] + lane;
            auto q = weights + col * height + lane;
            BaseSum s0, s1, lead;
            for (int i = 0; i < height; i += 2 * D) {
                auto u = digit(p + i), v = digit(p + i + D);
                auto a = load(q + i), b = load(q + i + D);
                s0.mac(u, a);
                s1.mac(v, b);
                lead.mac(fp8::sub(u, v), a - b);
            }
            sums[g] = {s0.sum(), s1.sum(), lead.sum()};
        });
        Cubic r = challenge();
        // Each worker owns one column so overwriting a pair of rows
        // cannot race another worker reading adjacent coefficients.
        par(x.size(), [&](int col) {
            auto q = weights + col * height;
            for (int i = 0; i < height; i += 2 * D) {
                Pair8 block[D / 8];
                for (int j = 0; j < D / 8; ++j) {
                    int k = i + j * 8;
                    auto u = digit(x[col] + k), v = digit(x[col] + k + D);
                    auto a = load(q + k), b = load(q + k + D);
                    auto t = scale(fp8::sub(v, u), r);
                    u = fp8::add(u, _mm512_srai_epi64(u, 63) & fp8::broadcast(prime));
                    t.a = fp8::canon(fp8::add(t.a, u));
                    block[j] = {t, a + (b - a) * r};
                }
                memcpy(q + i, block, sizeof(block));
            }
        });
        auto table = reinterpret_cast<Pair8 *>(weights);
        for (int len = rows / 2; len > 1; len /= 2) {
            par(groups, [&](int g) {
                auto p = table + g / 8 * (height / 16) + g % 8;
                Cubic s0{}, s1{}, lead{};
                for (int j = 0; j < len; j += 2) {
                    auto a = p + j * 8;
                    if (len < rows / 2) {
                        auto b = p + j * 16;
                        a[0] = b[0].fold(b[8], r);
                        a[8] = b[16].fold(b[24], r);
                    }
                    s0 = s0 + a[0].x * a[0].y;
                    s1 = s1 + a[8].x * a[8].y;
                    lead = lead + (a[0].x - a[8].x) * (a[0].y - a[8].y);
                }
                sums[g] = {s0.sum(), s1.sum(), lead.sum()};
            });
            r = challenge();
        }
        vector<Pair> end(groups * 8);
        par(groups, [&](int g) {
            auto p = table + g / 8 * (height / 16) + g % 8;
            auto v = p[0].fold(p[8], r);
            for (int j = 0; j < 8; ++j)
                end[g * 8 + j] = v.lane(j);
        });
        return end;
    }
};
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
    template <class Start> vector<Pair> run(Device *gpu, int len, LinearTable &a, Start start,
            const vector<const i32 *> *digits = nullptr, F *weights = nullptr) {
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
            CHECK(digits || a.size() == sizeof(Pair) * len);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            auto residual = digits ? DigitRows{*digits, weights, a.rows * D}.run(consume)
                                   : ringRounds(a, consume);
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
    struct Weights {
        std::unique_ptr<Shared<F>> storage;
        F *data() { return storage ? storage->p : nullptr; }
        F &operator[](size_t i) { return (*storage)[i]; }
        void resize(size_t n) {
            if (storage) {
                CHECK(storage->n == n);
                return;
            }
            storage = std::make_unique<Shared<F>>(n);
            par(ceildiv(n, 4096), [&](int i) {
                std::fill_n(data() + 4096 * i, std::min<size_t>(4096, n - 4096 * i), F{});
            });
        }
    } q;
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
#ifdef SPLIFF_Q36_CAP
    compact36::Opening cap;
#endif
    static constexpr int bankSize = 2 * (compactWire ? 28 : 29) + 1;
    array<F, bankSize * last> bank{}, bankWeight{};
    F bankTarget{}, priorDelta{};
    int bankOffset = 0;
    // The bridge runs only log2(H/D) rounds. Skip its unused pairs,
    // retaining the final prefix and every subsequent layer's masks.
    static vector<F> compactBank(const array<F, bankSize * last> &values) {
        int used = compactWire ? 2 * lg(H / D) : bankSize - 1;
        vector<F> out(values.begin(), values.begin() + used);
        out.insert(out.end(), values.begin() + bankSize - 1, values.end());
        return out;
    }
    const Fold *firstFold = nullptr;
    int firstBlocks = 0;
    std::function<F(const Point &)> side;
    vector<F> w, y;
    F scale;
    explicit Cascade(Tape &t, Engine &e, Coins *coins)
        : tape(t), engine(e), coins(coins), term{e.keys[last]} {
        if (t.prove) {
#ifdef SPLIFF_Q36_CAP
            cap.coins.seed.put(coins->next().digest());
#endif
            Sample s(coins->next());
            for (auto &v : bank)
                v = s.field();
        }
        if (!compactWire) {
            Table v(t.prove ? bank.size() * 24 : 0);
            if (t.prove)
                for (int i = 0; i < int(bank.size()); ++i)
                    encode(bank[i], 8, v.data() + i * 24);
            bind(last, bank.size() * 24, std::move(v));
        }
    }
    int bind(int step, int len, Table v, bool image = false) {
        int h = height[step], off = layer[step].cols;
        // The bank and first B4 images must both precede the projection.
        // Put their digits in one contiguous table, with one padded tail.
        int used = len;
        if (compactWire && step == last && !off) {
            bankOffset = len;
            auto values = compactBank(bank);
            len += values.size() * 24;
            if (tape.prove && !engine.device) {
                v.resize(len);
                for (int j = 0; j < int(values.size()); j++)
                    encode(values[j], 8, v.data() + used + 24 * j);
            }
        }
        int n = ceildiv(len, h);
        layer[step].add(n);
        auto &m = layer[step].list.back();
#ifdef SPLIFF_Q36_CAP
        if (step == last) {
            // Seal the used prefix (including the bank) before deriving
            // the next challenge. Zero padding is implicit in the form.
            int length = ceildiv(len, D) * D;
            if (tape.prove) {
                if (engine.device) {
                    Table raw((off+n)*responseN);
                    engine.device->terminalValues(raw);
                    v.resize(length);
                    for (int i = 0; i < used; i++)
                        v[i] = raw[(off + i / h) * responseN + i % h];
                    if (!off) {
                        auto values = compactBank(bank);
                        for (int i = 0; i < int(values.size()); i++)
                            encode(values[i], 8, v.data() + used + 24*i);
                    }
                }
                v.resize(length);
            }
            array<u8, compact36::Opening::rootBytes> bytes{};
            if (!tape.prove)
                tape.data(bytes.data(), bytes.size());
            cap.append(tape.prove, v.data(), length, off * h, image ? 512 : 128, bytes.data());
            if (tape.prove)
                tape.data(bytes.data(), bytes.size());
            return off;
        }
#endif
        if (tape.prove) {
            bool resident = engine.device && (compactWire || step != last || off);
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
#ifdef SPLIFF_Q36_V6
                // Only the first column holds the terminal mask polynomial.
                // The opening assigns zero mask evaluations to every other
                // column before drawing the independent batch multipliers.
                for (int j = off ? 0 : 1; j < n; j++)
                    std::fill_n(&m.x[j * responseN + active], 2 * terms * D, 0);
                if (resident && !off) {
                    auto values = compactBank(bank);
                    for (int j = 0; j < int(values.size()); j++) {
                        i32 digits[24];
                        encode(values[j], 8, digits);
                        for (int k = 0; k < 24; k++) {
                            int pos = used + 24 * j + k;
                            m.x[pos / h * responseN + pos % h] = digits[k];
                        }
                    }
                }
                m.cm = resident ? engine.device->terminal(off, n, m.x, used)
                                : engine.commit(step, m.x.data(), n);
#else
                m.cm = engine.device ? engine.device->terminal(off, n, m.x)
                                     : engine.commit(step, m.x.data(), n);
#endif
            } else if (!engine.device) {
                m.x = std::move(v);
                m.x.resize(h * n);
            }
        }
        if (step == last) {
            m.cm.resize(n);
            // Exactly 36 bits per canonical Q36 residue.
            vector<u8> packed(size_t(n) * width / 2 * 9);
            for (int i = 0; tape.prove && i < n; i++)
                for (int j = 0; j < width; j += 2) {
                    u128 pair = m.cm[i][j] | (u128(m.cm[i][j + 1]) << 36);
                    memcpy(packed.data() + (i * width + j) / 2 * 9, &pair, 9);
                }
            tape.data(packed.data(), packed.size());
            if (!tape.prove)
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < width; j += 2) {
                        u128 pair = 0;
                        memcpy(&pair, packed.data() + (i * width + j) / 2 * 9, 9);
                        m.cm[i][j] = u64(pair) & ((1ull << 36) - 1);
                        m.cm[i][j + 1] = pair >> 36;
                    }
            for (const auto &u : m.cm)
                for (auto a : u)
                    require(a < Q36, "noncanonical image");
        } else
            images(step, m.x.data(), off, n);
        return off;
    }
    double profileStart = ms();
    void profile(const char *tag, int step) {
        if (getenv("CONE_PROFILE"))
            fprintf(stderr, "%s step=%d ms=%.3f\n", tag, step, ms() - profileStart);
    }
    int images(int step, const i32 *x, int off, int n) {
        Table v;
        int b = imageBits(step + 1), d = imageDigits(step + 1);
#ifndef VERIFIER_ONLY
        if (tape.prove) {
            auto &cm = layer[step].list.back().cm;
            if (engine.device)
                engine.device->images(step, off * height[step], n,
                                      layer[step + 1].cols * height[step + 1], cm);
            else if (!step)
                v = engine.b4Images(x, n);
            else {
                cm = engine.commit(step, x, n);
                v = engine.reset((const i64 *)cm.data(), n * width, b, d);
            }
        }
#endif
        profile("image", step);
        return bind(step + 1, n * imageWidth(step) * d, std::move(v), true);
    }
    // Apply alpha to the challenges, preserving the separate B4
    // commitment of every (column, block) pair.
    vector<i64> combinedImages(int step, const vector<Ring> &c) {
        if (step) {
            vector<i64> out(width);
            par(rank, [&](int r) {
                int i = 0;
                for (auto &m : layer[step].list)
                    for (const auto &cm : m.cm) {
                        i64 x[D];
                        std::copy_n(cm.data() + r * D, D, x);
                        shift(c[i++], x, out.data() + r * D);
                    }
            });
            return out;
        }
        int n = K * firstBlocks;
        Table poly(n * D);
        par(n, [&](int i) {
            auto dst = poly.data() + i * D;
            if (firstFold) {
                for (int j = 0; j < T; j++) {
                    int a = firstFold->alpha[i / firstBlocks * T + j];
                    for (int k = 0; k < D; k++)
                        dst[k] += a * c[j * firstBlocks + i % firstBlocks][k];
                }
            } else
                std::copy_n(c[i].data(), D, dst);
        });
        if (engine.device)
            return engine.device->b4Sum(poly);
        auto x = layer[1].list[0].x.data();
        vector<i64> out(CW);
        par(CW / D, [&](int r) {
            for (int i = 0; i < n; i++)
                shift(poly.data() + i * D, x + i * CW + r * D, out.data() + r * D);
        });
        return out;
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
    // Rotate the challenge to avoid negating INT16_MIN in the input.
    template <class Get>
    static void combineShort(int h, const vector<Ring> &c, Get get, i64 *dst) {
        int cols = c.size();
        par(h / D, [&](int t) {
            i64 total[D]{};
            for (int first = 0; first < cols; first += 64) {
                __m512i even[2]{}, odd[2]{};
                for (int j = first; j < std::min(cols, first + 64); j++) {
                    alignas(64) i16 ext[2 * D];
                    for (int k = 0; k < D; k++) {
                        ext[k] = -c[j][k];
                        ext[k + D] = c[j][k];
                    }
                    for (int k = 0; k < D; k += 2) {
                        auto a = _mm512_set1_epi32((u32(u16(get(j, t * D + k))) << 16) |
                                                   u16(get(j, t * D + k + 1)));
                        for (int m = 0; m < 2; m++) {
                            even[m] = _mm512_dpwssd_epi32(even[m], a,
                                                          _mm512_loadu_si512(ext + D + 32 * m - k - 1));
                            odd[m] =
                                _mm512_dpwssd_epi32(odd[m], a, _mm512_loadu_si512(ext + D + 32 * m - k));
                        }
                    }
                }
                for (int i = 0; i < D / 2; i++) {
                    total[i * 2] += ((__v16si)even[i / 16])[i % 16];
                    total[i * 2 + 1] += ((__v16si)odd[i / 16])[i % 16];
                }
            }
            std::copy_n(total, D, dst + t * D);
        });
    }
#endif
    // Carry the *same* evaluations, images and integer combination into
    // the following layer. Neither the digit fold nor its mask is public.
    template <class Get>
    Carry fold(int step, Linear &sc, vector<Eval> coeff, Get get, int count = 0,
               [[maybe_unused]] const u32 *packed = nullptr) {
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
                        auto src = (const u8 *)(packed + size_t(j) * (H / 32));
                        for (int i = 0; i < h / D; ++i)
                            acc.mac(row[i], src[i * (D / 8) + k / 8]);
                        result = acc.value();
                    } else if (step == 1) {
                        fp8::Product a, b, c;
                        for (int i = 0; i < h; i += D) {
                            fp8::V v;
                            for (int l = 0; l < 8; l++)
                                v[l] = (1ll << 31) + get(j, i + k + l);
                            a.mac(v, fp8::broadcast(row[i / D].a));
                            b.mac(v, fp8::broadcast(row[i / D].b));
                            c.mac(v, fp8::broadcast(row[i / D].c));
                        }
                        result = fp8::Cubic{a.value(), b.value(), c.value()} -
                                 fp8::Cubic::splat(F::from(1ll << 31));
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
        int planes = pcs::planes(step + 1);
        vector<i64> acc(tape.prove ? h : 0);
        if (engine.device)
            engine.device->combine(step, acc, c);
        else if (tape.prove) {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            // The centered B4 images in step 1 and the larger SPLIFF
            // first fold need the signed 32-bit path.
            if (packed || (step == 0 && K == 256) || step >= 2) {
                combineShort(h, c, get, acc.data());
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
        }
        if (tape.prove) {
            // Plane-major order keeps the equality weight of a coefficient
            // identical across planes in the verifier's key contraction.
            z.resize(h * planes);
            par(h / D, [&](int t) {
                for (int j = t * D; j < (t + 1) * D; j++) {
                    i32 digit[5];
                    split(acc[j], b, planes, digit);
                    for (int l = 0; l < planes; l++)
                        z[l * h + j] = digit[l];
                }
            });
            auto sum = combinedImages(step, c);
            profile("combined", step);
            lift(engine.keys[step], acc, sum, z, engine.device);
            profile("lift", step);
            if (engine.device) {
                engine.device->uploadDigits(step + 1, dest(), z);
                z.clear();
            }
        }
        int tail = bind(step + 1, liftLength(step + 1), std::move(z));
        return {std::move(row), std::move(coeff), std::move(c), sc.claim, 0, start, tail};
    }
    // Sample fresh independent weights only after the next layer is bound.
    void equations(int step, const Carry &prev, const Fold *alpha, int blocks, F *terminal = nullptr) {
        Layer &l = layer[step];
        int h = height[step], b = bits(step), d = 64 / b;
        int n = prev.c.size(), prior = height[step - 1];
        if (!terminal && tape.prove && !engine.device)
            l.q.resize(size_t(l.cols) * h);
        tape.h.put(step);
        Sample sample(tape.h);
        int width = imageWidth(step - 1), nd = imageDigits(step);
        w = compactWire ? equationWeights(tape.h, width * limbs) : randoms(sample, width * limbs);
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
        auto gpu = engine.device;
#ifdef SPLIFF_Q36_CAP
        if (terminal)
            gpu = nullptr;
#endif
        if (!tape.prove && !terminal)
            return;
        int planes = pcs::planes(step);
        auto &key = engine.keys[step - 1];
        vector<F> tmp(gpu ? liftLength(step) : 0);
        auto q = terminal ? terminal : l.q.data();
        auto weights = gpu ? tmp.data() : q + prev.z * h;
        profile("before transpose", step);
        auto a = gpu ? gpu->transposeProducts(key.step, w) : transpose(key, w);
        profile("transpose", step);
        par(prior / D, [&](int t) {
            for (int j = t * D; j < (t + 1) * D; ++j) {
                F v = a[j] + prev.row[t] * y[j % D];
                for (int l = 0; l < planes; l++)
                    weights[l * prior + j] = mulbase(v, 1ull << (b * l));
            }
        });
        int ld = liftDigits(step);
        for (int k = 0; k < width; k++)
            for (int i = 0; i < limbs; i++)
                addDigits(weights + prior * planes + (k * limbs + i) * ld, b, ld,
                          carryWeight(key, w, k, i));
        if (gpu) {
            vector<int> counts;
            for (auto &m : layer[step - 1].list)
                counts.push_back(m.count);
#ifdef SPLIFF_Q36_V6
            auto compact = compactBank(bankWeight);
            gpu->equations(step, l.cols, prev, w, y, scale, counts, bankOffset, compact, tmp);
#else
            gpu->equations(step, l.cols, prev, w, y, scale, counts, bankWeight, tmp);
#endif
            return;
        }
        par(n, [&](int i) {
            auto cy = act(prev.c[i], y.data(), true);
            for (int j = 0; j < D; ++j)
                addField(&q[prev.ev * h + (i * D + j) * d * 3], b, scale * prev.coeff[i][j] - cy[j]);
        });
        // C is column-major, then block-major. For SPLIFF apply alpha
        // transposed to the polynomial challenges before the ring action.
        int count = alpha ? blocks * K : n;
        int col = 0, cmOffset = !compactWire && step == last, table = cmOffset;
        for (const auto &m : layer[step - 1].list) {
            int size = m.count;
            // Short terminal groups may contain only one column. Split
            // the transposed map into independent degree-64 products.
#ifdef VERIFIER_ONLY
            int groups = terminal ? width / D : 1;
#else
            constexpr int groups = 1;
#endif
            par(size * groups, [&](int task) {
                int idx = task / groups;
                int lo = (task % groups) * (width / groups), hi = lo + width / groups;
                int i = idx + col;
                auto dst = &q[(prev.cm + cmOffset) * h + idx * nd * width];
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
                for (int r = lo; r < hi; r += D) {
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
                            addDigits(dst + (r + j + k) * nd, imageBits(step), nd, v.lane(k));
                    }
                }
#else
                for (int j = lo; j < hi; ++j) {
                    Dot s;
                    for (int k = 0; k < D; ++k) {
                        int z = k - j % D;
                        s.add(w[j / D * D + k], z < 0 ? poly[z + D] : -poly[z]);
                    }
                    addDigits(dst + j * nd, imageBits(step), nd, s.sum());
                }
#endif
            });
            col += size;
            // Every child image table is aligned separately.
            cmOffset += l.list[table++].count;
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
#ifdef SPLIFF_Q36_CAP
            if (step == last) {
                if (!tape.prove) {
                    auto lanes = prev.coeff.front();
                    prev.coeff.resize(prev.c.size());
                    for (int j = 0; j < int(prev.c.size()); j++)
                        for (int k = 0; k < D; k++)
                            prev.coeff[j][k] = lanes[k] * prev.columns.at(j);
                }
                Shared<F> q(l.cols * height[last]);
                par(l.cols, [&](int i) { std::fill_n(q.p + i * height[last], height[last], F{}); });
                equations(step, prev, nullptr, blocks, q.p);
                auto weights = compactBank(bankWeight);
                for (int i = 0; i < int(weights.size()); i++)
                    addField(&q[bankOffset + i * 24], 8, weights[i]);
                auto attempts = cap.finish(tape.prove, tape.h.digest(), std::span<const F>(q.p, q.n),
                                           l.target + bankTarget, tape.buf, tape.pos);
                require(tape.pos < Tape::limit, "proof size");
                tape.end();
                return attempts;
            }
#endif
            equations(step, prev, step == 1 ? alpha : nullptr, blocks);
            profile("equations", step);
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
                if (tape.prove && !gpu) {
                    auto weights = compactBank(bankWeight);
                    for (int i = 0; i < int(weights.size()); i++)
                        addField(&l.q[bankOffset + i * 24], 8, weights[i]);
                }
                tape.h.put(0x544d4153u);
                Sample sm(tape.h);
                int masks = compactWire ? 1 : cols;
                mix = randoms(sm, masks * D);
                mask.resize(2 * n);
                if (tape.prove)
                    for (int k = 0; k < n * 2; ++k) {
                        Dot v;
                        for (int j = 0; j < masks; j++)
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
            bool direct = false;
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            direct = tape.prove && !gpu && !terminal;
#endif
            LinearTable pairs(tape.prove && !gpu && !direct ? len : 0, 1 << nr, true);
            if (pairs.n) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                par(len / 512, [&](int tile) {
                    int j = (tile * 512) / (D << nr);
                    int base = (tile * 512) % (D << nr);
                    for (int k = base; k < base + 512; k += 8) {
                        Pair8 p{};
                        if (k < rows) {
                            auto a =
                                _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(x[j] + k)));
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
            }, direct ? &x : nullptr, l.q.data());
            vector<F> er, ec;
            if (tape.prove || terminal) {
                er = eq(sc.point.data(), nr);
                ec = eq(sc.point.data() + nr, lg(D) + lg(cols));
            }
            F value{};
            if (tape.prove) {
                CHECK(end.size() == 1);
                value = end.front().y;
                l.q.storage.reset();
            } else {
                Point pt(step, sc.point, nr);
                value = pt.images(layer[step - 1], prev, w, step == 1 ? alpha : nullptr, blocks,
                                  l) +
                        pt.evaluations(prev, y, scale) +
                        pt.reset(engine.keys[step - 1], prev, w, y, planes(step));
                if (step == 1)
                    value = value + side(pt);
                if (terminal) {
                    auto weights = compactBank(bankWeight);
                    for (int i = 0; i < int(weights.size()); ++i)
                        value = value + pt.field(bankOffset + i * 24) * weights[i];
                }
            }
            profile("sumcheck", step);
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
                        if (tape.prove)
                            v.value = evaluate(x[j], term.row, active);
                        for (auto &f : v.value)
                            f = tape.field(f);
                        if (!compactWire || !j) {
                            if (tape.prove)
                                v.mask = evaluate(x[j] + active, term.basis, 2 * terms * D);
                            for (auto &f : v.mask)
                                f = tape.field(f);
                            total = total + dot(&mix[j * D], v.mask.data(), D);
                        }
                        term.pub.push_back(v);
                        total = total + value * dot(&ec[j * D], v.value.data(), D);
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
