#pragma once
// The private p61 cascade ends in signed 16-bit columns. Each contiguous
// prefix extension is split into signed bytes and committed under one
// rank-20 p61 key, immediately before the dependent challenge. A single
// amortized Gaussian response opens every column at a common row query.
// security.py derives the Module-SIS and Module-LWE estimates from the
// constants below.
namespace paired::tucked {
constexpr int rank = 20;
// Uniform signed 16-bit rows at the end of every column. Their sixty byte
// rings blind the root and the three evaluation rings.
constexpr int blindRings = 60, padRings = blindRings / 2;
constexpr int capacity = 8192;
constexpr int height = capacity + padRings * D;
// Quadratic Libra coefficients for at most 21 variables, then three
// field-valued rings that hide the non-constant mask evaluation terms.
constexpr int maskCoefficients = 2 * D * limbs, maskRows = maskCoefficients + 3 * limbs * D;
constexpr int rows = height + maskRows, stride = 2 * rows;
constexpr int noiseLevel = 13, rice = 24;
constexpr i64 infinity = 128000000;
// Every challenge difference has operator norm at most twice this bound.
constexpr int operatorBound = 24;
constexpr int keyId = 512;
static_assert(D == 64 && rank == splitRank && blindRings >= rank + 3 + 10 && shiftRatio >= 144);
static_assert(height % D == 0 && maskRows % D == 0);

// round(2^30 cos(pi j / 64)). Integer arithmetic keeps the challenge
// rejection rule identical on every host.
constexpr i64 cosine[65] = {
    1073741824, 1072448455, 1068571464, 1062120190, 1053110176, 1041563127, 1027506862, 1010975242,
    992008094,  970651112,  946955747,  920979082,  892783698,  862437520,  830013654,  795590213,
    759250125,  721080937,  681174602,  639627258,  596538995,  552013618,  506158392,  459083786,
    410903207,  361732726,  311690799,  260897982,  209476638,  157550647,  105245103,  52686014,
    0,          -52686014,  -105245103, -157550647, -209476638, -260897982, -311690799, -361732726,
    -410903207, -459083786, -506158392, -552013618, -596538995, -639627258, -681174602, -721080937,
    -759250125, -795590213, -830013654, -862437520, -892783698, -920979082, -946955747, -970651112,
    -992008094, -1010975242, -1027506862, -1041563127, -1053110176, -1062120190, -1068571464, -1072448455,
    -1073741824};
// max_k |c(zeta_k)|^2 <= bound^2 over the 32 conjugate pairs of roots of X^64+1.
inline bool shortOperator(const array<i64, D> &c) {
    i64 g[D];
    for (int i = 0; i < D; ++i) {
        i64 v = 0;
        for (int b = 0; b + i < D; ++b)
            v += c[b + i] * c[b];
        for (int b = D - i; b < D; ++b)
            v -= c[b + i - D] * c[b];
        g[i] = v;
    }
    for (int k = 0; k < D / 2; ++k) {
        i64 sum = g[0] << 30;
        for (int i = 1; i < D; ++i) {
            int j = i * (2 * k + 1) % 128;
            sum += g[i] * (j <= 64 ? cosine[j] : cosine[128 - j]);
        }
        if (sum > (i64(operatorBound) * operatorBound << 30))
            return false;
    }
    return true;
}
inline Ring challenge(const Digest &digest, int column, array<i64, D> &c) {
    Hash h("rv64/tucked/challenge/v9");
    h.put(digest);
    h.put(column);
    XofBytes next(h);
    for (;;) {
        Poly p;
        for (int j = 0; j < D; ++j) {
            u8 b;
            do
                b = next();
            while (b == 255);
            c[j] = int(b % 5) - 2;
            p[j] = fp61_from_signed(c[j]);
        }
        auto native = fft(p);
        if (Fold::unit(native) && shortOperator(c))
            return native;
    }
}
inline const Matrix &key() {
    return publicMatrix(keyId, rank, stride / D);
}
// Row t of a column occupies a low and a high byte ring.
inline int lowByte(int t) {
    return 2 * (t / D) * D + t % D;
}
struct Opening {
    size_t bound = 0;
    struct Column {
        int len;
        Values root = Values(rank * D);
    };
    vector<Column> columns;
    // Signed 16-bit rows of every column, then its byte expansion.
    vector<i16> data;
    vector<i64> x;
    LibraMaskFp3 mask;
    void parameters(Transcript &tr) {
        tr.h.put("rv64/tucked/v9");
        tr.h.put(rank);
        tr.h.put(blindRings);
        tr.h.put(capacity);
        tr.h.put(maskRows);
        tr.h.put(noiseLevel);
        tr.h.put(rice);
        tr.h.put(infinity);
        tr.h.put(operatorBound);
        tr.h.put(shiftRatio);
        tr.h.put(keyId);
    }
    // Two signed byte planes represent the full signed 16-bit domain.
    // The high digit may equal +128 when the low digit is negative.
    static void split(span<const i16> digits, int first, i64 *z) {
        for (int j = 0; j < int(digits.size()); ++j) {
            int t = lowByte(first + j);
            z[t] = i8(digits[j]);
            z[t + D] = (digits[j] - z[t]) / 256;
        }
    }
    static Values join(span<const i64> z, int first, int count) {
        Values v(count);
        for (int j = 0; j < count; ++j) {
            int t = lowByte(first + j);
            v[j] = fp61_from_signed(z[t] + 256 * z[t + D]);
        }
        return v;
    }
    static Values evaluate(const Matrix &a, span<const i64> z, int first) {
        auto v = join(z, first, a.n * D);
        // Inputs are already residues. Transform each ring only once.
        vector<Ring> f(a.n);
        par_for(a.n, [&](int i) {
            Poly p;
            std::copy_n(v.data() + i * D, D, p.begin());
            f[i] = fft(p);
        });
        Values out(3 * D);
        par_for(3, [&](int u) {
            Ring acc{};
            for (int i = 0; i < a.n; ++i)
                mac(acc, a.at(u, i), f[i]);
            auto y = ifft(acc);
            std::copy(y.begin(), y.end(), out.begin() + u * D);
        });
        return out;
    }
    void seal(Wire &w, Transcript &tr, auto &g, size_t start, bool last) {
        require(start == bound && g.n > start && !(g.n % D) && g.n <= 512 * 1024, "tucked prefix");
        bound = g.n;
        tr.h.put(start);
        tr.h.put(bound);
        tr.h.put(last);
        int total = columns.size() + ceildiv(int(bound - start), capacity);
        while (start < bound) {
            int n = std::min<size_t>(capacity, bound - start);
            auto &col = columns.emplace_back(Column{n});
            if (w.prove) {
                Span lap("tucked.publish");
                size_t off = data.size();
                data.resize(off + height);
                auto p = data.data() + off;
                g.data.io(false, start, p, n);
                Hash seed("rv64/tucked/blind/v9");
                seed.put(os_urandom_32());
                seed.get(p + capacity, (height - capacity) * sizeof(i16));
                size_t at = x.size();
                x.resize(at + stride);
                split(span<const i16>(p, height), 0, x.data() + at);
                if (last && start + n == bound)
                    split(maskDigits(total), height, x.data() + at);
                col.root = commit(std::span<const i64>(x).subspan(at, stride));
            }
            w.values(col.root);
            absorb(tr, col.root);
            start += n;
        }
    }
    // Root of one byte column under the terminal key.
    static Values commit(span<const i64> column) {
#ifdef RV_METAL_PROVER
        if (::gpu) {
            ::Shared<i16> src(stride), digits(size_t(rank) * D * limbs);
            std::copy(column.begin(), column.end(), src.p);
            device::image(src, 0, key(), digits, Section{0, rank * D, limbs});
#ifdef RV_DISCRETE
            digits.b->copy(0, digits.size());
#endif
            Values v(rank * D);
            for (int i = 0; i < rank * D; ++i) {
                i64 a = 0;
                for (int l = limbs - 1; l >= 0; --l)
                    a = a * 65536 + digits[(i / D * limbs + l) * D + i % D];
                v[i] = u64(a);
            }
            return v;
        }
#endif
        return image(key(), column.data());
    }
    // The zero-sum mask of the final sumcheck occupies dedicated rows of
    // the last column. Every other column is zero there.
    static int pitch() {
        return std::bit_ceil(unsigned(height));
    }
    vector<i16> maskDigits(int m) {
        int dim = dimension(size_t(m) * pitch());
        require(6 * dim <= maskCoefficients / limbs, "tucked mask variables");
        mask = LibraMaskFp3(dim, os_urandom_32());
        Values raw(maskRows / limbs);
        for (int j = 0; j < dim; j++) {
            auto &a = mask.coeffs[j];
            a[0] = (F{} - a[1] - a[2]).times((P + 1) / 2);
            memcpy(raw.data() + 6 * j, &a[1], sizeof(F) * 2);
        }
        Hash seed("rv64/tucked/mask-pad/v9");
        seed.put(os_urandom_32());
        SampleFp3 rng(seed);
        for (int j = 0; j < 3 * D; j++)
            if (j % D)
                raw[maskCoefficients / limbs + j] = rng.limb();
        vector<i32> d(maskRows);
        digits(d.data(), raw);
        return vector<i16>(d.begin(), d.end());
    }
    static Matrix dual(span<const F> q) {
        Matrix a(3, q.size() / D);
        par_for(a.n, [&](int i) {
            auto f = spectra(q.data() + i * D);
            for (int u = 0; u < 3; u++)
                for (int j = 0; j < 32; j++)
                    a.a[u * a.n + i][j] = f[u][j].bar();
        });
        return a;
    }
    // dst = sum_i c_i x_i over all columns. Bytes times quinary digits
    // summed over 64 terms and at most 80 columns fit 32-bit lanes.
    static void combine(span<i64> dst, span<const i64> x, span<const array<i64, D>> c) {
        int m = c.size();
        require(x.size() == dst.size() * m && dst.size() % D == 0 && m <= 80, "fold shape");
        par_for(dst.size() / D, [&](int r) {
            i32 acc[2 * D]{};
            for (int i = 0; i < m; i++) {
                auto p = x.data() + i * dst.size() + r * D;
                i32 q[D];
                bool any = false;
                for (int b = 0; b < D; b++) {
                    q[b] = i32(p[b]);
                    any |= q[b] != 0;
                }
                if (!any)
                    continue;
                for (int j = 0; j < D; j++) {
                    i32 s = i32(c[i][j]);
                    if (s)
                        for (int b = 0; b < D; b++)
                            acc[j + b] += q[b] * s;
                }
            }
            for (int b = 0; b < D; b++)
                dst[r * D + b] = acc[b] - acc[b + D];
        });
    }
    // dst -= sum_i f_i * v_i for stacked ring vectors of `count` rings.
    static void reduce(Values &dst, span<const Ring> f, const auto &source, int count) {
        par_for(count, [&](int k) {
            Ring acc{};
            for (size_t i = 0; i < f.size(); ++i) {
                const u64 *v = source(i);
                if (!v)
                    continue;
                Poly p;
                std::copy_n(v + k * D, D, p.begin());
                mac(acc, f[i], fft(p));
            }
            auto y = ifft(acc);
            for (int j = 0; j < D; ++j)
                dst[k * D + j] = fp61_canonical(dst[k * D + j] + P - y[j]);
        });
    }

    // One more p61 sumcheck converts the different public q_i into a
    // common row query. Its mask was bound with the last column.
    void finish(Wire &w, Transcript &tr, const Equations &equations) {
        int m = columns.size(), n = m * pitch();
        int dim = dimension(n);
        require(m > 0 && m <= 80 && 6 * dim <= maskCoefficients / limbs, "tucked columns");
        Span::mark("tucked.bound", bound);
        Span::mark("tucked.columns", m);
        Span::mark("wire.columns", w.pos);
        std::optional<Span> lap;
        lap.emplace("tucked.equations");
        System eq(tr);
        bool resident = false;
#ifdef RV_METAL_PROVER
        // The weights, the pairs and the rounds stay on the device.
        resident = eq.deviceLinear = ::gpu && w.prove;
#endif
        equations(eq);
        lap.emplace("tucked.fill");
        Weights q(resident ? 0 : bound);
        if (!resident)
            par_for(ceildiv(bound, 4096), [&](int j) {
                size_t off = size_t(j) * 4096;
                eq.fill(off, std::span(q).subspan(off, std::min<size_t>(4096, bound - off)));
            });
        vector<int> base(m + 1);
        for (int i = 0; i < m; i++)
            base[i + 1] = base[i] + columns[i].len;
        require(size_t(base[m]) == bound, "tucked extent");
        Messages sc(tr, mask, w.prove);
        sc.claim = eq.rhs;
        F qr{};
        lap.emplace("tucked.rounds");
#ifdef RV_METAL_PROVER
        if (resident) {
            std::sort(eq.deviceTerms.begin(), eq.deviceTerms.end(),
                      [](auto &a, auto &b) { return a.s.off < b.s.off; });
            ::Shared<F> weights(bound);
            device::weights(weights, bound, eq);
            ::Shared<i16> digits(data.size());
            ::Shared<array<u32, 4>> cols(m);
            std::copy(data.begin(), data.end(), digits.p);
            for (int i = 0; i < m; i++)
                cols[i] = {u32(columns[i].len), u32(base[i]), 0, 0};
            device::Rounds rounds(w, sc, n);
            {
                ::Batch b;
                b.run("rv_tuckpairs", n / 128, 1, 1, 128, {weights, digits, cols, rounds.a},
                      {u32(pitch()), u32(m), u32(height)});
                b.wait();
            }
            qr = rounds.open(n);
        } else
#endif
        if (w.prove) {
            qr = openRounds(w, sc, n, false, [&](size_t off, std::span<Pair> a) {
                for (size_t i = 0; i < a.size(); i++) {
                    int col = (off + i) / pitch(), j = (off + i) % pitch();
                    a[i] = {j < columns[col].len ? q[base[col] + j] : F{},
                            j < height ? F::from(data[col * height + j]) : F{}};
                }
            });
        } else {
            w.field(sc.claim);
            require(sc.claim == eq.rhs, "tucked initial claim");
            tr.h.put(sc.claim);
            for (int j = 0; j < dim; j++)
                sendRound(w, sc, {});
        }
        Span::mark("wire.tucked_rounds", w.pos);
        lap.emplace("tucked.evals");
        auto row = build_eq_fp3(std::span(sc.r).first(lg(pitch())));
        auto col = build_eq_fp3(std::span(sc.r).subspan(lg(pitch())));
        if (!w.prove) {
            Weights sums(m);
            par_for(m, [&](int i) {
                for (int j = 0; j < columns[i].len; j++)
                    sums[i] = sums[i] + q[base[i] + j] * row[j];
            });
            for (int i = 0; i < m; i++)
                qr = qr + col[i] * sums[i];
        }
        auto a = dual(std::span(row).first(height));
        vector<Values> e(m, Values(3 * D));
        F at{};
        if (w.prove)
            par_for(m, [&](int i) { e[i] = image(a, data.data() + i * height); });
        for (int i = 0; i < m; i++) {
            w.values(e[i]);
            absorb(tr, e[i]);
            at = at + col[i] * F{e[i][0], e[i][D], e[i][2 * D]};
        }
        Span::mark("wire.tucked_evals", w.pos);
        // The mask evaluation is a second functional on the last column.
        System mix(tr);
        Section lib{0, maskCoefficients / limbs, limbs};
        for (int j = 0; j < dim; j++) {
            auto r = sc.r[j], half = F::from((P + 1) / 2);
            mix.ext(lib, 2 * j, r - half);
            mix.ext(lib, 2 * j + 1, r * r - half);
        }
        Weights b(maskRows);
        mix.fill(0, b);
        auto pad = mix.random(3);
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < limbs; j++)
                b[maskCoefficients + (k * limbs + j) * D] = pad[k].times(1ll << (16 * j));
        auto maskKey = dual(b);
        Values maskEval(3 * D);
        if (w.prove)
            maskEval = evaluate(maskKey, std::span(x).subspan(size_t(m - 1) * stride, stride), height);
        F target = sc.claim - qr * at;
        for (int i = 0; i < 3 * D; i++) {
            if (i % D)
                w.binary(maskEval[i], 61);
            else {
                auto rhs = i == 0 ? target.a : i == D ? target.b : target.c;
                require(!w.prove || maskEval[i] == rhs, "tucked mask value");
                maskEval[i] = rhs;
            }
            require(maskEval[i] < P, "mask evaluation");
        }
        absorb(tr, maskEval);
        w.flush();
        Span::mark("wire.tucked_mask", w.pos);
        Span::mark("tucked.length", stride);
        // The nonce images are never sent. Both sides hash
        // A z - sum c_i U_i and the two evaluation functionals of the same
        // combination. The challenges are derived from that digest.
        auto digest = [&](std::span<const i64> v, const vector<Ring> *c) {
            Hash h = tr.draw("rv64/tucked/implicit-y/v9");
            auto y = image(key(), v.data());
            auto u = evaluate(a, v, 0), s = evaluate(maskKey, v, height);
            if (c) {
                reduce(y, *c, [&](size_t i) { return columns[i].root.data(); }, rank);
                reduce(u, *c, [&](size_t i) { return e[i].data(); }, 3);
                reduce(s, *c, [&](size_t i) { return int(i) == m - 1 ? maskEval.data() : nullptr; }, 3);
            }
            h.bytes(y.data(), y.size() * 8);
            h.bytes(u.data(), u.size() * 8);
            h.bytes(s.data(), s.size() * 8);
            return h.digest();
        };
        auto variance = CdtGaussianSampler::variance_for_level(noiseLevel);
        auto valid = [&](std::span<const i64> z) {
            return bounded(z, infinity, u128(variance) * z.size() * 135 / 100);
        };
        vector<i64> z(stride);
        auto code = [&](Digest &d) {
            w.data(d.data(), d.size());
            for (auto &v : z) {
                u64 a = (u64(v) << 1) ^ u64(v >> 63), high = 0;
                for (;;) {
                    u64 more = high < (a >> rice);
                    w.binary(more, 1);
                    if (!more)
                        break;
                    require(++high <= u64(2 * infinity >> rice), "response quotient");
                }
                u64 low = a & ((1ull << rice) - 1);
                w.binary(low, rice);
                v = i64(((high << rice) | low) >> 1) ^ -i64(low & 1);
            }
            w.flush();
            require(valid(z), "tucked response bounds");
        };
        vector<Ring> native(m);
        vector<array<i64, D>> c(m);
        auto challenges = [&](const Digest &d) {
            par_for(m, [&](int i) { native[i] = challenge(d, i, c[i]); });
        };
        if (!w.prove) {
            Digest d;
            code(d);
            challenges(d);
            require(d == digest(z, &native), "tucked Schnorr challenge");
            return;
        }
        lap.emplace("tucked.schnorr");
        vector<i64> shift(stride);
        for (int retry = 0; retry < 128; retry++) {
            Hash seed("rv64/tucked/noise/v9");
            seed.put(os_urandom_32());
            {
                Span sample("schnorr.sample");
                par_for(64, [&](int j) {
                    auto h = seed;
                    h.put(j);
                    int lo = j * stride / 64, hi = (j + 1) * stride / 64;
                    CdtGaussianSampler(h.digest()).fill_gaussian(z.data() + lo, hi - lo, noiseLevel);
                });
            }
            Span::add("schnorr.attempts", 1);
            std::optional<Span> part;
            part.emplace("schnorr.digest");
            auto d = digest(z, nullptr);
            part.emplace("schnorr.challenge");
            challenges(d);
            part.emplace("schnorr.shift");
            combine(shift, x, c);
            part.reset();
            if (!bounded(shift, infinity, variance / shiftRatio))
                continue;
            for (int i = 0; i < stride; i++)
                z[i] += shift[i];
            CdtGaussianSampler reject(os_urandom_32());
            if (valid(z) && reject.accept_shifted(z.data(), shift.data(), stride, variance)) {
                code(d);
                return;
            }
        }
        throw std::runtime_error("tucked rejection limit");
    }
};
} // namespace paired::tucked
