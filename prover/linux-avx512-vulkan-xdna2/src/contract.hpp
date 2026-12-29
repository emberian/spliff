#pragma once
#include "ring.hpp"
#include <functional>

namespace pcs {
struct Carry {
    vector<F> row;
    vector<Eval> coeff;
    vector<Ring> c;
    F target;
    int cm, ev, z;
    vector<F> columns;
};
// The prover uses row-major ring digits. Sumcheck visits the ring number,
// then the coefficient, then the column. For each power-of-two aligned
// run the low and high equality factors separate exactly, including for
// the last, partially occupied, column.
// Both operands are bounded. Each accumulator fits in 71 bits.
struct ShortDot {
    static F apply(const F *f, const Ring &r) {
        i128 a = 0, b = 0, c = 0;
        for (int j = 0; j < D; ++j) {
            i128 x = r[j];
            a += x * f[j].a;
            b += x * f[j].b;
            c += x * f[j].c;
        }
        return {fromSigned(a), fromSigned(b), fromSigned(c)};
    }
};
struct Point {
    int h, b, d;
    vector<F> lane, row, col;
    Point(int step, const vector<F> &r, int nr)
        : h(height[step]), b(bits(step)), d(digits(step)), lane(eq(r.data() + nr, 5)),
          row(eq(r.data(), nr)), col(eq(r.data() + nr + 5, r.size() - nr - 5)) {}
    F at(int j) const { return lane[j % D] * row[(j % h) / D] * col[j / h]; }
    F field(int j) const {
        F v{};
        for (int k = 3 * d; k-- > 0;) {
            F t = at(j + k);
            for (int m = 0; m < k / d; m++)
                t = {reduce(u128(t.c) * 5), t.a, t.b};
            v = v + mulbase(t, (1ull << ((k % d) * b)));
        }
        return v;
    }
    struct Tile {
        int n, span;
        vector<F> lo, hi;
        const vector<F> &col;
        Tile(const Point &p, int span) : n(p.h / span), span(span), lo(span), hi(n), col(p.col) {
            // Extract row products without division, also at Boolean points.
            for (int i = 0; i < span; i += D) {
                F v{};
                for (int j = i / D; j < int(p.row.size()); j += span / D)
                    v = v + p.row[j];
                for (int k = 0; k < D; ++k)
                    lo[i + k] = p.lane[k] * v;
            }
            for (int i = 0; i < n; i++)
                for (int j = 0; j < span / D; j++)
                    hi[i] = hi[i] + p.row[i * (span / D) + j];
        }
        F high(int offset, int i) const { return hi[i % n] * col[offset + i / n]; }
    };
    // Recombine the radix weights before applying the public ring map.
    F reset(const KeyMap &key, const Carry &prev, const vector<F> &w, const vector<F> &y,
            int planes) const {
        Tile tile(*this, D);
        vector<Eval> low(planes);
        for (int j = 0; j < D * planes; j++)
            low[j / D][j / planes] =
                low[j / D][j / planes] + mulbase(tile.lo[j % D], 1ull << (b * (j % planes)));
        vector<array<F, width>> dual(planes);
        vector<F> yy(planes);
        for (int l = 0; l < planes; l++)
            yy[l] = dot(low[l].data(), y.data(), D);
        par(planes * rank, [&](int t) {
            int l = t / rank;
            for (int k = (t % rank) * D; k < (t % rank + 1) * D; k++) {
                F v{};
                for (int j = 0; j < D; j++) {
                    F t = low[l][j] * w[k / D * D + (k + j) % D];
                    v = j + k % D >= D ? v - t : v + t;
                }
                dual[l][k] = v;
            }
        });
        vector<F> parts(ceildiv(key.n / D, 64));
        par(parts.size(), [&](int chunk) {
            F tot{};
            for (int i = chunk * 64; i < std::min((chunk + 1) * 64, key.n / D); ++i) {
                for (int l = 0; l < planes; l++) {
                    u128 a = 0, bc = 0, c = 0;
                    for (int k = 0; k < width; k++) {
                        if (k == 64) {
                            a = reduce(a);
                            bc = reduce(bc);
                            c = reduce(c);
                        }
                        u128 x = key.a[i * width + k];
                        F v = dual[l][k];
                        a += x * v.a;
                        bc += x * v.b;
                        c += x * v.c;
                    }
                    F t = {reduce(a), reduce(bc), reduce(c)};
                    tot = tot + tile.high(prev.z, i * planes + l) * (t + yy[l] * prev.row[i]);
                }
            }
            parts[chunk] = tot;
        });
        F sum{};
        for (auto x : parts)
            sum = sum + x;
        return sum;
    }
    // The per-column image is width*d aligned. Move its low equality
    // factors across the convolution once, independent of the column.
    template <class Layers>
    F images(const Layers &before, const Carry &prev, const vector<F> &w, const Fold *alpha, int blocks,
             int offset) const {
        Tile tile(*this, width * d);
        F dual[D] = {};
        for (int j = 0; j < width; ++j) {
            F z{};
            for (int k = 0; k < d; k++)
                z = z + mulbase(tile.lo[j * d + k], 1ull << (b * k));
            for (int k = 0; k < D; k++) {
                auto v = z * w[j / D * D + (j + k) % D];
                dual[k] = j % D + k >= D ? dual[k] - v : dual[k] + v;
            }
        }
        vector<F> wc;
        if (alpha) {
            wc.resize(prev.c.size());
            for (size_t i = 0; i < prev.c.size(); ++i)
                wc[i] = ShortDot::apply(dual, prev.c[i]);
        }
        int colIdx = 0;
        F total{};
        for (auto &m : before.list) {
            vector<F> part(ceildiv(m.count, 256));
            par(part.size(), [&](int k) {
                F t{};
                for (int i = k * 256; i < std::min(m.count, (k + 1) * 256); ++i) {
                    F v{};
                    if (alpha) {
                        Dot acc;
                        for (int j = 0; j < T; ++j)
                            acc.add(wc[j * blocks + (i % blocks)], alpha->alpha[i / blocks * T + j]);
                        v = acc.sum();
                    } else
                        v = ShortDot::apply(dual, prev.c[colIdx + i]);
                    t = t + tile.high(offset, i) * v;
                }
                part[k] = t;
            });
            for (auto v : part)
                total = total - v;
            colIdx += m.count;
            offset += ceildiv(m.count * width * d, h);
        }
        return total;
    }
    F evaluations(const Carry &prev, const vector<F> &y, F scale) const {
        Tile tile(*this, D * d);
        // Three aligned runs per column, one per D*d consecutive digits.
        array<Eval, 3> low{}, cy{};
        for (int j = 0; j < 3 * D; ++j) {
            F v{};
            for (int k = 0; k < d; k++)
                v = v + mulbase(tile.lo[(j % D) * d + k], 1ull << (b * k));
            for (int k = 0; k < j % 3; k++)
                v = {reduce(u128(v.c) * 5), v.a, v.b};
            auto &dst = low[j / D][j / 3];
            dst = dst + v;
        }
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < D; k++)
                for (int j = 0; j < D; ++j) {
                    auto v = low[i][j] * y[(k + j) % D];
                    cy[i][k] = k + j < D ? cy[i][k] + v : cy[i][k] - v;
                }
        int n = prev.c.size(), m = prev.coeff.size();
        vector<array<F, 3>> pre(m);
        par(ceildiv(m, 8), [&](int t) {
            for (int j = t * 8; j < std::min(t * 8 + 8, m); j++)
                for (int i = 0; i < 3; i++)
                    pre[j][i] = scale * dot(low[i].data(), prev.coeff[j].data(), D);
        });
        vector<F> part(ceildiv(n, 64));
        par(part.size(), [&](int t) {
            F s{};
            for (int j = t * 64; j < std::min(n, (t + 1) * 64); j++)
                for (int i = 0; i < 3; i++) {
                    F d = ShortDot::apply(cy[i].data(), prev.c[j]);
                    F v = pre[j % m][i];
                    if (!prev.columns.empty())
                        v = v * prev.columns[j / m];
                    s = s + tile.high(prev.ev, 3 * j + i) * (v - d);
                }
            part[t] = s;
        });
        F total{};
        for (auto v : part)
            total = total + v;
        return total;
    }
};
} // namespace pcs
