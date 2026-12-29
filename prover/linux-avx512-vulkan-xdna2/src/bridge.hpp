#pragma once
#include "cascade.hpp"
#include "adjoint.hpp"
namespace pcs {
// Rows in the first hop are H consecutive coordinates of a column.
// Lane weights factor from the gate adjoint, including the separate output
// equation. No public file is ever converted into a trace by the reader.
struct Bridge {
    const Statement &s;
    const Dag &dag;
    Cascade &outer;
    bool fast;
    int B, cols, aux, rounds, ny, ng;
    vector<F> col, original;
    Bridge(const Statement &s, const Dag &dag, Cascade &o, bool fast)
        : s(s), dag(dag), outer(o), fast(fast), B(s.blocks()), cols(fast ? K : T),
          rounds(s.bits + (fast ? lg(K) : 0) + 1), ny(B * K * R), ng(fast ? 0 : K * K) {}
    const u32 *bits = nullptr;
    Hash first(const i32 *packed) {
        bits = reinterpret_cast<const u32 *>(packed);
        outer.layer[0].add(K * B);
        outer.images(0, packed, 0, K * B);
        Hash h("spliff/private/bin1");
        h.put(outer.tape.h.digest());
        return h;
    }
    void second(const i32 *y, const u32 *g, const Libra &m, Pair pad) {
        int len = ny + 2 * ng + 12 * (2 * rounds + 3);
        Table v;
        if (outer.tape.prove) {
            auto gpu = outer.engine.device;
            v.resize(gpu ? len - ny - 2 * ng : len);
            if (!gpu) {
                CHECK(y && g);
                std::copy_n(y, ny, v.data());
                par(ceildiv(ng, 1024), [&](int j) {
                    for (int i = j * 1024; i < std::min(ng, (j + 1) * 1024); i++)
                        split(g[i], 16, 2, &v[ny + 2 * i]);
                });
            }
            int off = gpu ? 0 : ny + 2 * ng;
            for (auto x : m.coeff) {
                encode(x, 16, &v[off]);
                off += 12;
            }
            encode(pad.x, 16, &v[off]);
            encode(pad.y, 16, &v[off + 12]);
            if (gpu) {
                gpu->auxiliary(outer.layer[1].cols * H, ng, v);
                v.clear();
            }
        }
        aux = outer.bind(1, len, std::move(v));
    }
    // Public-input/output evaluation in bit slices. The bit order within
    // SHA words is little-endian after decoding the standard octet digest.
    F io(const vector<F> &a, const vector<F> &out, const vector<F> &lane) {
        vector<F> lut(32 * 256);
        for (int byte = 0; byte < 32; ++byte) {
            int j = s.sim || s.blake ? byte : byte ^ 3;
            for (unsigned m = 1; m < 256; ++m) {
                int bit = j * 8 + std::countr_zero(m);
                F v = s.sim && bit < 128 ? a[2 + bit] : F{} - out[bit - (s.sim ? 128 : 0)];
                lut[byte * 256 + m] = lut[byte * 256 + (m & (m - 1))] + v;
            }
        }
        vector<F> part(K);
        par(K, [&](int c) {
            F acc{};
            for (int l = 0; l < s.lanes; ++l) {
                auto p = s.records.data() + (c * s.lanes + l) * 32;
                F x = a[1];
#ifdef __AVX512F__
                // Eight canonical residues fit in one unsigned sum.
                for (int j = 0; j < 32; j += 8) {
                    u64 u = 0, v = 0, w = 0;
                    for (int k = j; k < j + 8; ++k) {
                        auto t = lut[k * 256 + p[k]];
                        u += t.a;
                        v += t.b;
                        w += t.c;
                    }
                    x = x + F{canonical((u & prime) + (u >> 61)), canonical((v & prime) + (v >> 61)),
                              canonical((w & prime) + (w >> 61))};
                }
#else
                for (int j = 0; j < 32; ++j)
                    x = x + lut[j * 256 + p[j]];
#endif
                acc = acc + lane[l] * x;
            }
            part[c] = original[c] * acc;
        });
        F v{};
        for (auto f : part)
            v = v + f;
        return v;
    }
    // Pull the Bin1 rows back exactly. Skip coordinates where the two
    // binary planes have identical bits.
    static vector<F> projection(const Projection &j, const vector<F> &w) {
        vector<F> a(H);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
        par(H / 512, [&](int h) {
            for (int k = 0; k < 512; k += 8) {
                fp8::BitDot pos, neg;
                auto src = (const u8 *)j.raw.p + h * 64 + k / 8;
                for (int r = 0; r < R; ++r) {
                    pos.mac(w[r], src[2 * r * (H / 8)]);
                    neg.mac(w[r], src[(2 * r + 1) * (H / 8)]);
                }
                auto v = pos.value() - neg.value();
                for (int i = 0; i < 8; ++i)
                    a[h * 512 + k + i] = v.lane(i);
            }
        });
#else
        par(H / 512, [&](int h) {
            for (int r = 0; r < R; r++) {
                const u64 *p = (const u64 *)j.raw.p + 2 * r * (H / 64) + h * 8;
                for (int k = 0; k < 8; k++) {
                    auto plus = p[k], minus = p[k + H / 64];
                    for (u64 m = plus ^ minus; m; m &= m - 1) {
                        auto &x = a[h * 512 + 64 * k + std::countr_zero(m)];
                        x = (plus & m & -m) ? x + w[r] : x - w[r];
                    }
                }
            }
        });
#endif
        return a;
    }
    // The lowest six row coordinates address 64 rings. Reuse
    // eight subset tables across every projection and both signs.
    static Eval projectAt(const Projection &j, const vector<F> &y,
#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)
                          const std::function<void()> &reverse,
#endif
                          const vector<F> &point) {
        auto low = eq(point.data(), 6),
             high = eq(point.data() + 6, std::countr_zero(unsigned(H / D)) - 6);
        vector<F> tab(8 * 256);
        for (int b = 0; b < 8; b++)
            for (unsigned k = 1; k < 256; k++)
                tab[b * 256 + k] = tab[b * 256 + (k & (k - 1))] + low[b * 8 + std::countr_zero(k)];
        vector<Eval> parts(R);
        auto project = [&](int g) {
            Eval s{};
#ifdef VERIFIER_ONLY
            alignas(32) u32 masks[4096];
            j.key.get(masks, sizeof(masks), size_t(g) * sizeof(masks));
#else
            auto masks = j.raw.p + g * 4096;
#endif
#ifdef SPLIFF_Q36
            for (int r = 0; r < H / (D * 64); r++) {
                u64 sums[D][3]{}, neg[D][3]{};
                for (int z = 0; z < 2; z++)
                    for (int i = 0; i < 8; i++) {
                        auto p = masks + z * (H / 32) + (r * 64 + i * 8) * (D / 32);
#if defined(__GFNI__) && defined(__AVX2__)
                        // Transpose eight 64-bit rows in parallel. The
                        // resulting bytes index one subset table per row.
                        alignas(64) u8 index[64];
#if defined(__AVX512F__) && defined(__AVX512VBMI__)
                        alignas(64) static constexpr auto order = [] {
                            array<u8, 64> idx{};
                            for (int b = 0; b < 64; b++)
                                idx[b] = b / 8 + (7 - b % 8) * 8;
                            return idx;
                        }();
                        auto matrix = _mm512_permutexvar_epi8(_mm512_load_si512(order.data()),
                                                              _mm512_loadu_si512(p));
                        _mm512_store_si512(index,
                                           _mm512_gf2p8affine_epi64_epi8(
                                               _mm512_set1_epi64(0x8040201008040201ull), matrix, 0));
#else
                        // Shuffle four rows in each register. Interleave
                        // corresponding bytes before the bit transpose.
                        auto order = _mm256_setr_epi8(
                            8,0,9,1,10,2,11,3,12,4,13,5,14,6,15,7,
                            8,0,9,1,10,2,11,3,12,4,13,5,14,6,15,7);
                        auto gather = [&](int off) {
                            auto r = _mm256_shuffle_epi8(
                                _mm256_loadu_si256((const __m256i *)(p + off)), order);
                            return _mm256_permute4x64_epi64(r, _MM_SHUFFLE(1,3,0,2));
                        };
                        auto a = gather(0), b = gather(8);
                        auto rows = [&](auto x) {
                            return _mm256_unpacklo_epi16(x, _mm256_srli_si256(x, 8));
                        };
                        auto lower = rows(a), upper = rows(b);
                        auto save = [&](int off, auto x) {
                            auto y = _mm256_gf2p8affine_epi64_epi8(
                                _mm256_set1_epi64x(0x8040201008040201ull), x, 0);
                            _mm_store_si128((__m128i *)(index + off), _mm256_castsi256_si128(y));
                            _mm_store_si128((__m128i *)(index + off + 32),
                                            _mm256_extracti128_si256(y, 1));
                        };
                        save(0, _mm256_unpacklo_epi32(upper, lower));
                        save(16, _mm256_unpackhi_epi32(upper, lower));
#endif
                        for (int k = 0; k < D; k++) {
                            auto v = tab[i * 256 + index[k]];
                            auto dst = z ? neg[k] : sums[k];
                            dst[0] += v.a;
                            dst[1] += v.b;
                            dst[2] += v.c;
                        }
#else
                        for (int half = 0; half < D / 32; half++) {
                            auto t = tab.data() + i * 256;
                            for (int k = 0; k < 8; k++) {
                                u32 w = 0;
                                for (int j = 0; j < 8; j++)
                                    w |= ((p[(D / 32) * j + half] >> k) & 0x01010101u) << j;
                                for (int j = 0; j < 4; j++) {
                                    auto v = t[(w >> (j * 8)) & 255];
                                    int ix = half * 32 + j * 8 + k;
                                    auto dst = z ? neg[ix] : sums[ix];
                                    dst[0] += v.a;
                                    dst[1] += v.b;
                                    dst[2] += v.c;
                                }
                            }
                        }
#endif
                    }
#else
            for (int r = 0; r < 32; r++) {
                u64 sums[D][3] = {}, neg[D][3] = {};
#if defined(__AVX512F__) && defined(__AVX512VBMI__) && defined(__GFNI__)
                // Two sets of eight projection words per GFNI operation.
                // Byte k of each half is the subset index for coefficient k.
                alignas(64) static constexpr auto order = [] {
                    array<u8, 64> perm{};
                    for (int i = 0; i < 64; ++i)
                        perm[i] = (i & 32) + (i % 32) / 8 + (7 - i % 8) * 4;
                    return perm;
                }();
                for (int z = 0; z < 2; ++z) {
                    auto dst = z ? neg : sums;
                    for (int i = 0; i < 8; i += 2) {
                        auto p = masks + z * (H / D) + r * 64 + 8 * i;
                        auto matrix = _mm512_permutexvar_epi8(_mm512_load_si512(order.data()),
                                                               _mm512_loadu_si512(p));
                        alignas(64) u8 index[64];
                        _mm512_store_si512(index, _mm512_gf2p8affine_epi64_epi8(
                            _mm512_set1_epi64(0x8040201008040201ull), matrix, 0));
                        for (int k = 0; k < D; ++k) {
                            auto a = tab[256 * i + index[k]], b = tab[256 * (i + 1) + index[D + k]];
                            dst[k][0] += a.a + b.a;
                            dst[k][1] += a.b + b.b;
                            dst[k][2] += a.c + b.c;
                        }
                    }
                }
#else
                for (int z = 0; z < 2; z++)
                    for (int i = 0; i < 8; i++) {
                        auto p = masks + z * (H / D) + r * 64 + 8 * i;
                        auto t = tab.data() + i * 256;
#ifdef __AVX2__
                        // Each 128-bit half contains four rings. Collect the
                        // low and high nibbles of four byte indices together.
                        auto order = _mm256_setr_epi8(
                            0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15,
                            0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15);
                        auto q = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)p), order);
#endif
                        for (int k = 7; k >= 0; k--) {
#ifdef __AVX2__
                            u32 mask = _mm256_movemask_epi8(q);
                            q = _mm256_add_epi8(q, q);
                            for (int b = 0; b < 4; b++) {
                                auto v = t[((mask >> (4*b)) & 15) | ((mask >> (12+4*b)) & 240)];
#else
                            u32 w = 0;
                            for (int a = 0; a < 8; a++)
                                w |= ((p[a] >> k) & 0x01010101u) << a;
                            for (int b = 0; b < 4; b++) {
                                auto v = t[(w >> (8 * b)) & 255];
#endif
                                auto u = z ? neg[k + 8 * b] : sums[k + 8 * b];
                                u[0] += v.a;
                                u[1] += v.b;
                                u[2] += v.c;
                            }
                        }
                    }
#endif
#endif
                for (int k = 0; k < D; k++) {
                    auto f = [&](int l) {
                        return canonical(canonical((sums[k][l] & prime) + (sums[k][l] >> 61)) + prime -
                                         canonical((neg[k][l] & prime) + (neg[k][l] >> 61)));
                    };
                    s[k] = s[k] + high[r] * F{f(0), f(1), f(2)};
                }
            }
            for (int k = 0; k < D; k++)
                parts[g][k] = s[k] * y[g];
        };
#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)
#pragma omp parallel
        {
#pragma omp master
            { reverse(); }
#pragma omp for schedule(dynamic, 1)
            for (int g = 0; g < R; ++g)
                project(g);
        }
#else
        par(R, project);
#endif
        Eval v{};
        for (auto &t : parts)
            for (int i = 0; i < D; i++)
                v[i] = v[i] + t[i];
        return v;
    }
    template <class Read>
    Carry open(const Projection &proj, const Fold &fold, const Mixer &mix, Sum &sc, Pair v, Read get) {
        auto &tape = outer.tape;
        tape.h.put(0x42524734u);
        Sample sm(tape.h);
        F mx = sm.field(), my = sm.field(), maskWt = sm.field(), targetWt = sm.field();
        auto out = randoms(sm, s.outputs), wj = randoms(sm, R), block = randoms(sm, B);
        auto r = sc.r;
        if (fast)
            for (int i = 0; i < 8; i++)
                std::swap(r[i], r[i + 8]);
        F top = r.back(), factor = ONE - top;
        F p = top, q = top;
        for (int i = 0; i < rounds - 1; i++) {
            p = p * (ONE - sc.r[i]);
            q = q * (i ? ONE - sc.r[i] : sc.r[i]);
        }
        int lo = lg(s.lanes);
        auto lane = eq(r.data(), lo);
#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)
        std::function<void(vector<F> &)> reverse;
        auto a = adjoint(dag, s, r, lo, factor, reverse, out);
#else
        auto a = adjoint(dag, s, r, lo, factor, out);
#endif
        col.resize(cols);
        vector<F> aa(K), dd(K);
        if (fast) {
            auto e = eq(&r[s.bits], lg(K));
            for (int i = 0; i < K; ++i)
                col[i] = (mx + my) * e[i];
            original = col;
        } else {
            for (int i = 0; i < T; i++)
                col[i] = mx * mix.a[i] + my * mix.d[i];
            original.resize(K);
            for (int i = 0; i < K; ++i) {
                auto u = mix.dot(&fold.alpha[i * T]);
                aa[i] = u.x;
                dd[i] = u.y;
                original[i] = mx * u.x + my * u.y;
            }
        }
        F rhs = mx * v.x + my * v.y + my * factor * (fast ? ONE : mix.gamma);
#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)
        // The public I/O term uses the reverse pass below.
        rhs = rhs + maskWt * sc.prefix + targetWt * sc.initial;
#else
        rhs = rhs - io(a, out, lane) + maskWt * sc.prefix + targetWt * sc.initial;
#endif
        auto gpu = outer.engine.device;
        LinearTable pairs(tape.prove && !gpu ? B * H : 0, H / D, false);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
        // Save the folded columns while the row-major input is hot.
        // Both the opening and the negacyclic combination reuse them.
        Shared<Folded> columns(pairs.n && !fast ? size_t(T) * B * H : 0);
#endif
        if (gpu) {
            gpu->bridge(wj, block, lane, a.data() + dag.wbase, col, fast);
        } else if (tape.prove) {
            auto signs = projection(proj, wj);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
            F correction{};
            for (auto f : col)
                correction = correction + f;
            correction = correction.times(fp8::ShortDot::bias);
            par(B * H / 512, [&](int l) {
                for (int i = l * 512; i < (l + 1) * 512; i += 8) {
                    Pair8 pair{};
                    if (fast) {
                        fp8::BitDot dot;
                        auto src = (const u8 *)bits + i / 8;
                        for (int c = 0; c < K; ++c)
                            dot.mac(col[c], src[size_t(c) * B * (H / 8)]);
                        pair.x = dot.value();
                    } else {
                        fp8::ShortDot dot;
                        for (int c = 0; c < T; ++c) {
                            fp8::V x;
                            for (int j = 0; j < 8; ++j) {
                                auto v = get(c * B + i / H, i % H + j);
                                columns[size_t(c) * B * H + i + j] = v;
                                x[j] = fp8::ShortDot::bias + v;
                            }
                            dot.mac(col[c], x);
                        }
                        pair.x = dot.value(correction);
                    }
                    fp8::Cubic sign{}, lanes{};
                    for (int k = 0; k < 8; ++k) {
                        sign.put(k, signs[i % H + k]);
                        lanes.put(k, lane[i % s.lanes + k]);
                    }
                    pair.y = fp8::Cubic::splat(block[i / H]) * sign;
                    if (i < s.m)
                        pair.y = pair.y + lanes * fp8::Cubic::splat(a[dag.wbase + i / s.lanes]);
                    pairs[((i / H) * D + i % D) / 8 * (H / D) + (i % H) / D] = pair;
                }
            });
#else
            par(B * H / 512, [&](int l) {
                for (int i = l * 512; i < (l + 1) * 512; ++i) {
                    F w = block[i / H] * signs[i % H];
                    if (i < s.m)
                        w = w + lane[i % s.lanes] * a[dag.wbase + i / s.lanes];
                    Dot d;
                    for (int c = 0; c < cols; c++)
                        d.add(col[c], get(c * B + i / H, i % H));
                    pairs[(i / H) * H + (i % D) * (H / D) + (i % H) / D] = {d.sum(), w};
                }
            });
#endif
        }
        // Sumcheck over the ring index only. D coefficients and B
        // blocks remain independent summands at the final row point.
        constexpr int n = std::countr_zero(unsigned(H / D));
        static_assert((H / D) == (1 << n));
        F start{};
        Linear lin(tape, n, {}, outer.bank.data());
        lin.prefix = outer.bank[Cascade::bankSize - 1];
        auto end = lin.run(gpu, B * H, pairs, [&](F total) {
            start = tape.field(total + lin.prefix.times(H / D));
            return start;
        });
        outer.record(0, lin, ONE);
        vector<Eval> evals;
        if (tape.prove) {
            CHECK(int(end.size()) == B * D);
            // Preserve the factored form on the device path. Expanding
            // FastBool here would transfer K*B*D full extension values.
            if (gpu) {
                evals.resize(B);
                for (int i = 0; i < B * D; ++i)
                    evals[i / D][i % D] = end[i].y;
            } else {
                evals.resize(cols * B);
                par(cols * B, [&](int j) {
                    for (int k = 0; k < D; k++)
                        evals[j][k] = col[j / B] * end[(j % B) * D + k].y;
                });
            }
        } else {
            auto er = eq(lin.point.data(), n);
            vector<Eval> w(B);
            // Pull the inner row point across J and the gate-lane product.
            // Each ring spans D / 32 consecutive projection words.
#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)
            Eval pulled = projectAt(proj, wj, [&] { reverse(a); }, lin.point);
            rhs = rhs - io(a, out, lane);
#else
            Eval pulled = projectAt(proj, wj, lin.point);
#endif
            par(B, [&](int j) {
                int count = H / s.lanes;
                if (s.lanes >= D) {
                    int m = s.lanes / D;
                    auto high = eq(lin.point.data() + lg(m), n - lg(m));
                    auto low = eq(lin.point.data(), lg(m));
                    F v{};
                    for (int i = 0; i < count && i + j * count < s.n; i++)
                        v = v + high[i] * a[dag.wbase + j * count + i];
                    for (int k = 0; k < D; ++k) {
                        F y{};
                        for (int i = 0; i < m; ++i)
                            y = y + low[i] * lane[i * D + k];
                        w[j][k] = y * v + block[j] * pulled[k];
                    }
                } else {
                    for (int z = 0; z < D / s.lanes; z++) {
                        F v{};
                        for (int i = z; i < count && j * count + i < s.n; i += D / s.lanes)
                            v = v + er[i / (D / s.lanes)] * a[dag.wbase + j * count + i];
                        for (int k = 0; k < s.lanes; ++k)
                            w[j][s.lanes * z + k] = lane[k] * v + block[j] * pulled[s.lanes * z + k];
                    }
                }
            });
            evals = std::move(w);
        }
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
        // Packed FastBool is read directly by fold and combineShort.
        auto read = [&](int j, int i) {
            return fast ? get(j, i) : int(columns[size_t(j) * H + i]);
        };
#else
        auto &read = get;
#endif
#ifdef SPLIFF_Q36
        outer.firstFold = fast ? nullptr : &fold;
        outer.firstBlocks = B;
#endif
        Carry carry = outer.fold(0, lin, std::move(evals), read, cols * B, fast ? bits : nullptr);
        auto &l = outer.layer[1];
        F beta = Sample(tape.h).field();
        tape.h.put(beta);
        outer.bankWeight[Cascade::bankSize - 1] = F{} - beta.times(H / D);
        l.target = beta * (rhs - start);
        if (!tape.prove || gpu)
            carry.columns = col;
        if (!tape.prove) {
            outer.side = [=, this](const Point &pt) {
                Point::Tile tile(pt, R);
                F yr = dot(tile.lo.data(), wj.data(), R);
                vector<F> yc(K);
                par(K, [&](int i) {
                    F acc{};
                    for (int j = 0; j < B; ++j)
                        acc = acc + block[j] * tile.high(aux, i * B + j);
                    yc[i] = original[i] * acc;
                });
                F yt{};
                for (auto v : yc)
                    yt = yt + v;
                F total = F{} - yr * yt;
                if (!fast) {
                    Point::Tile g(pt, 2 * K);
                    F u{}, v{}, diag{};
                    for (int j = 0; j < K; j++) {
                        F t = g.lo[2 * j] + g.lo[2 * j + 1].times(65536);
                        F x = g.high(aux + ny / H, j) * aa[j];
                        u = u + x;
                        v = v + t * dd[j];
                        diag = diag + t * x;
                    }
                    total = total + targetWt * (u * v - mix.gamma * diag);
                }
                int off = aux * H + ny + ng * 2;
                auto put = [&](F x) {
                    total = total + pt.field(off) * x;
                    off += 12;
                };
                put(maskWt + targetWt * sc.rho.times(1ll << rounds));
                for (F t : sc.r) {
                    put(maskWt * (ONE - t - t));
                    put(maskWt * t * (t - ONE));
                }
                put(mx * p);
                put(my * q);
                return total * beta;
            };
            return carry;
        }
        // Keep only the short public factors on the host. The device
        // expands their tensor products and the V6 diagonal in place.
        vector<F> wt;
        F *dst;
        if (gpu) {
            wt.reserve(3 * K + B + R + 2 + 12 * (2 * rounds + 3));
            for (auto v : original)
                wt.push_back(F{} - beta * v);
            for (auto *v : {&block, &wj, &aa, &dd})
                wt.insert(wt.end(), v->begin(), v->end());
            wt.push_back(beta * targetWt);
            wt.push_back(mix.gamma);
            int off = wt.size();
            wt.resize(off + 12 * (2 * rounds + 3));
            dst = wt.data() + off;
        } else {
            l.q.resize(size_t(l.cols) * height[1]);
            dst = &l.q[aux * height[1]];
            par(K, [&](int i) {
                for (int j = 0; j < B; ++j) {
                    F x = F{} - beta * original[i] * block[j];
                    for (int k = 0; k < R; k++)
                        dst[(i * B + j) * R + k] = x * wj[k];
                }
                if (!fast) {
                    for (int j = 0; j < K; j++) {
                        F w = aa[i] * dd[j];
                        if (i == j)
                            w = w - mix.gamma * aa[i];
                        Cascade::addDigits(dst + ny + 2 * (i * K + j), 16, 2, beta * targetWt * w);
                    }
                }
            });
            dst += ny + 2 * ng;
        }
        auto put = [&](F v) {
            Cascade::addField(dst, 16, beta * v);
            dst += 12;
        };
        put(maskWt + targetWt * sc.rho.times(1ll << rounds));
        for (F t : sc.r) {
            put(maskWt * (ONE - t - t));
            put(maskWt * t * (t - ONE));
        }
        put(mx * p);
        put(my * q);
        F expected = l.target - outer.bankWeight[Cascade::bankSize - 1] *
                                    outer.bank[Cascade::bankSize - 1];
        if (gpu) {
            gpu->sideWeights(aux * H, wt, ng, expected);
        } else {
            const auto &data = l.list[1].x;
            vector<F> sums(ceildiv(data.size(), 2048));
            par(sums.size(), [&](int j) {
                Dot t;
                for (size_t i = j * 2048; i < std::min(data.size(), size_t(j + 1) * 2048); ++i)
                    t.add(l.q[aux * H + i], data[i]);
                sums[j] = t.sum();
            });
            F total{};
            for (auto v : sums)
                total = total + v;
            require(total == expected, "aux check");
        }
        return carry;
    }
};
} // namespace pcs
