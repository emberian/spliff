#pragma once
#include "gates.hpp"

// The only dense long-lived tables are the two most recent folds. Rows
// beyond N have zero value, including in each tail polynomial.
struct Engine {
    const Shape &s;
    bool cpu, weighted;
    Shared<F> a, b, weights, lut, point{1};
    Shared<Round> table, part;
    Shared<u32> slices, dist;
    vector<F> col;
    double early = 0, late = 0;
    Engine(const Shape &s, bool cpu, bool weighted)
        : s(s), cpu(cpu), weighted(weighted), a(weighted ? s.m * 8 : s.m), b(a.n / 2),
          weights(weighted ? 1 << (s.bits - 3) : 1), lut(weighted ? 65536 : 8192),
          table(weighted ? 65536 : 1), part(K * ((s.m / 16 + 255) / 256)),
          slices(weighted ? 1 : s.m * 8), dist(weighted ? 1 : K * K) {}

    // Per-column equality factors stay outside every long reduction.
    void rowEq(const Gate &g, int skip) {
        auto w = eq(g.tau + skip, s.bits - skip);
        CHECK(w.size() <= weights.n);
        memcpy(weights.p, w.data(), w.size() * sizeof(F));
    }
    Round combine(int count) const {
        CHECK(size_t(count * K) <= part.n);
        array<Round, K> sums;
        par(K, [&](int c) {
            Round q = {};
            for (int j = 0; j < count; ++j)
                q = q + part[c * count + j];
            sums[c] = weighted ? q * col[c] : q;
        });
        Round q = {};
        for (auto x : sums)
            q = q + x;
        return q;
    }
    // Evaluate the residual polynomial on every possible 8- or 16-bit
    // slice. Suffix bits inside each slice still carry their eq weights.
    void patternTable(const Gate &g, int bits) {
        const int size = 1 << g.i, patterns = 1 << size, groups = bits / (2 * size);
        auto left = eq(g.r, g.i), right = eq(g.tau + g.i + 1, std::countr_zero(unsigned(groups)));
        vector<F> values(patterns);
        for (int x = 1; x < patterns; ++x)
            values[x] = values[x & (x - 1)] + left[std::countr_zero(unsigned(x))];
        par((1 << bits) / 256, [&](int t) {
            for (int x = 256 * t; x < 256 * (t + 1); ++x) {
                Round q = {};
                for (int j = 0; j < groups; ++j) {
                    int k = x >> (2 * size * j);
                    q = q + terms(values[k & (patterns - 1)], values[(k >> size) & (patterns - 1)]) *
                                right[j];
                }
                table[x] = q;
            }
        });
    }
    static inline uint64x2_t plus2(uint64x2_t x, uint64x2_t y) {
        auto z = x + y;
        auto p = vdupq_n_u64(prime);
        return z - (vcgeq_u64(z, p) & p);
    }
    // Direct: stream the weighted cubic in 32-byte tiles. The low five
    // suffix coordinates are absorbed into the table, not multiplied at
    // every gate. Re-scan the actual packed trace after each challenge.
    Round directBytes(const Gate &g, Shared<u32> &v) {
        auto lo = eq(g.tau + 3, 5);
        par(32, [&](int j) {
            for (int x = 0; x < 256; x++)
                table[256 + 256 * j + x] = table[x] * lo[j];
        });
        int n = s.m / 256;
        if (!cpu) {
            Batch batch;
            batch.run("direct_bytes", (n + 31) / 32, K, 1, 128, {v, table, weights, part},
                      {u32(n), 0, 0, 0});
            batch.wait();
            return combine((n + 31) / 32);
        }
        int blocks = (n + 127) / 128;
        par(K * blocks, [&](int task) {
            int c = task / blocks, start = (task % blocks) * 128;
            auto src = (const u8 *)v.p + c * (s.m / 8);
            Round total = {};
            for (int j = start; j < std::min(n, start + 128); ++j) {
                uint64x2_t sum[4] = {};
                u64 ninth = 0;
                for (int h = 0; h < 32; ++h) {
                    auto x = (const u64 *)&table[256 + 256 * h + src[32 * j + h]];
                    for (int k = 0; k < 4; ++k)
                        sum[k] = plus2(sum[k], vld1q_u64(x + k * 2));
                    ninth = canonical(ninth + x[8]);
                }
                Round z;
                for (int k = 0; k < 4; ++k)
                    vst1q_u64((u64 *)&z + 2 * k, sum[k]);
                z.leading.c = ninth;
                total = total + z * weights[j];
            }
            part[task] = total;
        });
        return combine(blocks);
    }
    // Weighted packed variant (FastBool §4.1 conventional prover).
    // P and 1-P have the same defect, hence complementary patterns
    // share one of 32768 buckets. Split the suffix by four columns to
    // reuse row weights. Histogram entries are exact reduced limb sums.
    void packedWords(Gate &g, Shared<u32> &v) {
        constexpr int buckets = 32768, groups = 64;
        int n = s.m / 16;
        auto low = eq(g.tau + s.bits, 2), high = eq(g.tau + s.bits + 2, 6);
        auto rows = eq(g.tau + 4, s.bits - 4);
        vector<F> inner(4 * n), hist(groups * buckets);
        par(64, [&](int t) {
            for (int j = t * (n / 16); j < (t + 1) * (n / 16); ++j)
                inner[j] = rows[j % n] * low[j / n];
        });
        par(groups, [&](int c) {
            auto src = (const u16 *)v.p + c * 4 * n;
            F *h = hist.data() + c * buckets;
            for (int i = 0; i < 4 * n; ++i) {
                u32 j = src[i];
                F &y = h[std::min(j, j ^ 65535u)];
                F x = inner[i];
                vst1q_u64(&y.a, plus2(vld1q_u64(&y.a), vld1q_u64(&x.a)));
                y.c = canonical(y.c + x.c);
            }
        });
        vector<F> all(buckets);
        par(128, [&](int t) {
            for (int c = 0; c < groups; ++c)
                for (int j = t * 256; j < (t + 1) * 256; ++j)
                    all[j] = all[j] + high[c] * hist[c * buckets + j];
        });
        for (int i = 0; i < 4; ++i) {
            patternTable(g, 16);
            par(128, [&](int t) {
                Round m = {};
                for (int j = t * 256; j < (t + 1) * 256; ++j)
                    m = m + table[j] * all[j];
                part[t] = m;
            });
            Round q = {};
            for (int t = 0; t < 128; ++t)
                q = q + part[t];
            g.submit(q);
        }
    }
    void weightedStart(Gate &g, Shared<u32> &v) {
        col = eq(g.tau + s.bits, 8);
        if (g.p.arm == Arm::Packed)
            packedWords(g, v);
        else {
            rowEq(g, 8);
            for (int i = 0; i < 3; ++i) {
                patternTable(g, 8);
                g.submit(directBytes(g, v));
            }
            patternTable(g, 16);
            rowEq(g, 4);
            g.submit(collect(0, v, a, s.m / 8));
        }
        auto w = eq(g.r, 4);
        lut[0] = {};
        for (unsigned m = 1; m < 65536; ++m)
            lut[m] = lut[m & (m - 1)] + w[std::countr_zero(m)];
    }
    // Permute [column][upper row][slice][low row] to 256 long slices.
    // The existing triangular popcount kernel supplies all distances
    // D(i,j) = Gii+Gjj-2Gij. This matrix never crosses the wire.
    void hamming(Gate &g, Shared<u32> &v) {
        int groups = s.m / 256;
        if (cpu) {
            par(256, [&](int i) {
                for (int j = 0; j < groups; j++)
                    memcpy(slices.p + (i * groups + j) * 8, v.p + (j * 256 + i) * 8, 32);
            });
        } else {
            Batch batch;
            batch.run("slice_rows", s.m / 32, 1, 1, 256, {v, slices}, {u32(groups), 0, 0, 0});
            batch.wait();
        }
        gram(cpu, s.m, slices, dist);
        // For b_i in {0,1}, S=sum w_i, z=sum w_i b_i:
        // z(z-S) = -sum_{i<j} w_i w_j (b_i xor b_j).
        // S is one at the endpoints and zero for the slope.
        for (int i = 0; i < 8; ++i) {
            auto w = eq(g.r, i);
            int n = 1 << i, step = n * 2;
            vector<Round> per(K / step);
            par(K / step, [&](int h) {
                Dot x, y, d;
                int off = step * h;
                for (int j = 0; j < step; ++j)
                    for (int k = 0; k < j; ++k) {
                        int a = off + j, b = off + k;
                        int delta =
                            int(dist[a * K + a]) + int(dist[b * K + b]) - 2 * int(dist[a * K + b]);
                        F f = w[j % n] * w[k % n];
                        if (j < n)
                            x.add(f, -delta);
                        if (k >= n)
                            y.add(f, -delta);
                        d.add(f, (j < n) == (k < n) ? -delta : delta);
                    }
                per[h] = {x.sum(), y.sum(), d.sum()};
            });
            Round msg = {};
            for (auto x : per)
                msg = msg + x;
            g.submit(msg);
        }
        auto w = eq(g.r, 8);
        for (int i = 0; i < 32; ++i) {
            auto row = lut.p + i * 256;
            row[0] = {};
            for (unsigned j = 1; j < 256; ++j)
                row[j] = row[j & (j - 1)] + w[i * 8 + std::countr_zero(j)];
        }
        if (cpu) {
            par(groups, [&](int j) {
                F sum[256] = {};
                for (int i = 0; i < 32; ++i) {
                    auto base = v.p + (j * 256 + i * 8) * 8;
                    for (int k = 0; k < 8; ++k)
                        for (int sh = 0; sh < 8; ++sh) {
                            u32 ix = 0;
                            for (int l = 0; l < 8; ++l)
                                ix |= ((base[l * 8 + k] >> sh) & 0x01010101u) << l;
                            for (int b = 0; b < 4; ++b) {
                                auto &z = sum[32 * k + 8 * b + sh];
                                z = z + lut[256 * i + ((ix >> (8 * b)) & 255)];
                            }
                        }
                }
                memcpy(a.p + j * 256, sum, sizeof(sum));
            });
        } else {
            Batch batch;
            batch.run("hamming_fold", groups, 1, 1, 256, {v, lut, a});
            batch.wait();
        }
    }

    // mode 0: contribution LUT on 16 packed bits. 1: pair of LUT
    // evaluations. 2: actual cubic-extension values. 3: unweighted.
    Round collect(int mode, Shared<u32> &v, Shared<F> &in, int n) {
        int pairs = (n + 1) / 2;
        if (!cpu && pairs >= 256) {
            int blocks = (pairs + 255) / 256;
            Batch batch;
            batch.run("reduce_pairs", blocks, K, 1, 128, {v, table, lut, in, weights, part},
                      {u32(n), u32(mode), 0, 0});
            batch.wait();
            return combine(blocks);
        }
        const int block = 1024;
        int blocks = (pairs + block - 1) / block;
        auto ix = (const u16 *)v.p;
        par(K * blocks, [&](int task) {
            int c = task / blocks, start = (task % blocks) * block;
            int end = std::min(pairs, start + block);
            Round sum = {};
            for (int j = start; j < end; j++) {
                int k = c * n + 2 * j;
                Round q;
                if (mode == 0)
                    q = table[ix[c * pairs + j]];
                else if (mode == 1)
                    q = terms(lut[ix[k]], lut[ix[k + 1]]);
                else
                    q = terms(in[k], 2 * j + 1 < n ? in[k + 1] : F{});
                sum = sum + (weighted ? q * weights[j] : q);
            }
            part[task] = sum;
        });
        return combine(blocks);
    }
    void fold(Shared<u32> &v, Shared<F> &in, Shared<F> &out, int n, F r, bool lookup) {
        int pairs = (n + 1) / 2;
        CHECK(out.n >= size_t(K * pairs));
        if (!cpu && pairs >= 128) {
            point[0] = r;
            Batch batch;
            batch.run("fold_pairs", (pairs + 127) / 128, K, 1, 128, {v, lut, in, out, point},
                      {u32(n), u32(lookup), 0, 0});
            batch.wait();
            return;
        }
        auto ix = (const u16 *)v.p;
        int blocks = (pairs + 1023) / 1024;
        par(K * blocks, [&](int task) {
            int c = task / blocks, start = (task % blocks) * 1024;
            for (int j = start; j < std::min(pairs, start + 1024); ++j) {
                int k = c * n + 2 * j;
                F x = lookup ? lut[ix[k]] : in[k];
                F y = lookup ? lut[ix[k + 1]] : (2 * j + 1 < n ? in[k + 1] : F{});
                out[c * pairs + j] = x + (y - x) * r;
            }
        });
    }
    void prove(Gate &g, Shared<u32> &v) {
        double t = ms();
        if (weighted)
            weightedStart(g, v);
        else
            hamming(g, v);
        double e = ms();
        int n = s.m >> g.i;
        auto in = weighted ? &b : &a, out = weighted ? &a : &b;
        while (g.i < s.bits) {
            int i = g.i;
            if (weighted)
                rowEq(g, i + 1);
            bool lookup = (i == 4);
            g.submit(collect(lookup ? 1 : weighted ? 2 : 3, v, *in, n));
            fold(v, *in, *out, n, g.r[i], lookup);
            std::swap(in, out);
            n = (n + 1) / 2;
        }
        CHECK(n == 1);
        std::copy_n(in->p, K, g.p.columns.begin());
        auto z = g.p.columns;
        for (int len = K; len > 1; len /= 2) {
            auto suffix = eq(g.tau + g.i + 1, std::countr_zero(unsigned(len)) - 1);
            Round q = {};
            for (int j = 0; j < len / 2; ++j) {
                Round piece = terms(z[j * 2], z[j * 2 + 1]);
                q = q + (weighted ? piece * suffix[j] : piece);
            }
            g.submit(q);
            for (int j = 0; j < len / 2; ++j)
                z[j] = z[2 * j] + (z[2 * j + 1] - z[2 * j]) * g.r[g.i - 1];
        }
        CHECK(z[0] == g.terminal(s.bits));
        CHECK(g.claim == g.prefix * bitpoly(z[0]));
        early = e - t;
        late = ms() - e;
    }
};
