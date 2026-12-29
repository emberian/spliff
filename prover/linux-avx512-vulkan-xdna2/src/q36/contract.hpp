#pragma once
#include "lift.hpp"
#include <functional>
#include <numeric>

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
#ifdef __AVX2__
    alignas(32) u32 split[3][2][D];
    explicit ShortDot(const F *f) {
        for (int j = 0; j < D; ++j) {
            int i = 0;
            for (u64 x : {f[j].a, f[j].b, f[j].c}) {
                split[i][0][j] = x & 0x7fffffff;
                split[i++][1][j] = x >> 31;
            }
        }
    }
    F operator()(const Ring &r) const {
        __m256i acc[3][2]{};
        for (int k = 0; k < D; k += 8) {
            auto x = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r.data() + k)));
            auto y = _mm256_srli_epi64(x, 32);
            for (int i = 0; i < 3; i++)
                for (int l = 0; l < 2; l++) {
                    auto f = _mm256_load_si256((const __m256i *)(split[i][l] + k));
                    auto a = _mm256_mul_epi32(f, x), b = _mm256_mul_epi32(_mm256_srli_epi64(f, 32), y);
                    acc[i][l] = _mm256_add_epi64(acc[i][l], _mm256_add_epi64(a, b));
                }
        }
        auto sum = [](__m256i x) { return x[0] + x[1] + x[2] + x[3]; };
        auto join = [&](int i) {
            return fromSigned(sum(acc[i][0]) + i128(sum(acc[i][1])) * (1ll << 31));
        };
        return {join(0), join(1), join(2)};
    }
#else
    const F *f;
    explicit ShortDot(const F *f) : f(f) {}
    F operator()(const Ring &r) const {
        i128 a = 0, b = 0, c = 0;
        for (int j = 0; j < D; ++j) {
            i128 x = r[j];
            a += x * f[j].a;
            b += x * f[j].b;
            c += x * f[j].c;
        }
        return {fromSigned(a), fromSigned(b), fromSigned(c)};
    }
#endif
};
// Output k is <p[j], w[j+k]> with a negacyclic wrap. A block of
// sixteen products has at most 48 base-field terms per accumulator.
// Reduce the factors of five before the multiply to stay below 2^128.
inline void correlate(const F *p, const F *w, F *out) {
    F ext[2 * D], scaled[D];
    for (int j = 0; j < D; j++) {
        ext[j] = w[j];
        ext[j + D] = F{} - w[j];
        scaled[j] = p[j].times(5);
    }
#ifdef __AVX512IFMA__
    alignas(64) u64 cols[3][2 * D];
    for (int i = 0; i < 2 * D; i++) {
        cols[0][i] = ext[i].a;
        cols[1][i] = ext[i].b;
        cols[2][i] = ext[i].c;
    }
    for (int k = 0; k < D; k += 8) {
        fp8::Product a, b, c;
        for (int j = 0; j < D; j++) {
            auto x = _mm512_loadu_si512(cols[0] + j + k), y = _mm512_loadu_si512(cols[1] + j + k);
            auto z = _mm512_loadu_si512(cols[2] + j + k);
            auto u = fp8::broadcast(p[j].a), v = fp8::broadcast(p[j].b), m = fp8::broadcast(p[j].c);
            a.mac(x, u);
            a.mac(y, fp8::broadcast(scaled[j].c));
            a.mac(z, fp8::broadcast(scaled[j].b));
            b.mac(x, v);
            b.mac(y, u);
            b.mac(z, fp8::broadcast(scaled[j].c));
            c.mac(x, m);
            c.mac(y, v);
            c.mac(z, u);
        }
        fp8::Cubic t{a.value(), b.value(), c.value()};
        for (int i = 0; i < 8; i++)
            out[k + i] = t.lane(i);
    }
#else
    for (int k = 0; k < D; k++) {
        F total{};
        for (int start = 0; start < D; start += 16) {
            u128 a = 0, b = 0, c = 0;
            for (int j = start; j < start + 16; j++) {
                auto w = ext[k + j];
                u128 x = w.a, y = w.b, z = w.c;
                a += x * p[j].a + y * scaled[j].c + z * scaled[j].b;
                b += x * p[j].b + y * p[j].a + z * scaled[j].c;
                c += x * p[j].c + y * p[j].b + z * p[j].a;
            }
            total = total + F{reduce(a), reduce(b), reduce(c)};
        }
        out[k] = total;
    }
#endif
}
struct Point {
    int h, b, d;
    vector<F> lane, row, col;
    Point(int step, const vector<F> &r, int nr)
        : h(height[step]), b(bits(step)), d(digits(step)), lane(eq(r.data() + nr, lg(D))),
          row(eq(r.data(), nr)), col(eq(r.data() + nr + lg(D), r.size() - nr - lg(D))) {}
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
        const int size = key.cols;
        // Split a field limb at bit 31. Even 3*4096 products with
        // a 12-bit key limb fit in one unsigned 64-bit accumulator.
        struct alignas(64) Block {
            u64 digit[6][8];
        };
        vector<Block> dual(limbs * size / 8);
        F yy = dot(tile.lo.data(), y.data(), D);
        par(size * limbs / D, [&](int t) {
            Eval corr;
            correlate(w.data() + t * D, tile.lo.data(), corr.data());
            // Swap the operands and reverse the index for the transpose.
            for (int k = t * D; k < (t + 1) * D; k++) {
                F v = k % D ? F{} - corr[D - k % D] : corr[0];
                int l = 0;
                for (u64 x : {v.a, v.b, v.c}) {
                    dual[k / 8].digit[l++][k % 8] = x & 0x7fffffff;
                    dual[k / 8].digit[l++][k % 8] = x >> 31;
                }
            }
        });
        vector<F> parts(ceildiv(key.n / D, 32));
        par(parts.size(), [&](int chunk) {
            F total{};
            for (int i = chunk * 32; i < std::min((chunk + 1) * 32, key.n / D); i++) {
                auto src = key.a.data() + i * size;
                u64 r[6]{};
#ifdef __AVX512IFMA__
                __m512i acc[6]{};
                for (int k = 0; k < size; k += 8) {
                    auto word = _mm512_loadu_si512(src + k);
#pragma GCC unroll 3
                    for (int j = 0; j < limbs; j++) {
                        auto x = word & _mm512_set1_epi64(radix - 1);
                        word = _mm512_srli_epi64(word, 12);
                        auto &z = dual[(j * size + k) / 8];
#pragma GCC unroll 6
                        for (int l = 0; l < 6; l++)
                            acc[l] = _mm512_madd52lo_epu64(acc[l], x, _mm512_load_si512(z.digit[l]));
                    }
                }
                for (int l = 0; l < 6; l++)
                    r[l] = _mm512_reduce_add_epi64(acc[l]);
#elif defined(__AVX2__)
                __m256i acc[6]{};
                for(int k=0;k<size;k+=4) {
                    auto word=_mm256_loadu_si256((const __m256i *)(src+k));
#pragma GCC unroll 3
                    for(int j=0;j<limbs;j++) {
                        auto x=word&_mm256_set1_epi64x(radix-1);
                        word=_mm256_srli_epi64(word,12);
                        auto &z=dual[(j*size+k)/8];
#pragma GCC unroll 6
                        for(int l=0;l<6;l++) {
                            auto y=_mm256_load_si256((const __m256i *)(z.digit[l]+k%8));
                            acc[l]=_mm256_add_epi64(acc[l],_mm256_mul_epu32(x,y));
                        }
                    }
                }
                for(int l=0;l<6;l++) for(int j=0;j<4;j++) r[l]+=acc[l][j];
#else
                for(int k=0;k<size;k++)
                    for(int j=0;j<limbs;j++)
                        for(int l=0;l<6;l++)
                            r[l]+=limb(src[k],j)*dual[(j*size+k)/8].digit[l][k%8];
#endif
                auto join = [&](int j) { return reduce(r[j] + (u128(r[j + 1]) << 31)); };
                F value{join(0), join(2), join(4)}, wt{};
                for (int j = 0; j < planes; j++)
                    wt = wt + mulbase(tile.high(prev.z, j * (key.n / D) + i), 1ull << (b * j));
                total = total + wt * (value + yy * prev.row[i]);
            }
            parts[chunk] = total;
        });
        // A carry occupies four words or six bytes. Split at
        // coefficient D, so only boundary digits use two row weights.
        int off = key.n * planes / D, nd = liftDigits(key.step + 1);
        Eval lo{}, hi{};
        for (int i = 0; i < D; i += std::gcd(nd, D))
            for (int j = 0; j < nd; j++) {
                auto &v = i + j < D ? lo[i] : hi[i];
                v = v + mulbase(tile.lo[(i + j) % D], 1ull << (b * j));
            }
        vector<F> carries(size / D);
        par(size / D, [&](int t) {
            F total{};
            for (int r = 0; r < limbs * nd; r++) {
                int start = (t * limbs * nd + r) * D;
                F subtotal{};
                for (int u = ceildiv(start, nd); u * nd < start + D; u++) {
                    int k = u * nd - start;
                    F weight = carryWeight(key, w, u / limbs, u % limbs);
                    subtotal = subtotal + lo[k] * weight;
                    if (k + nd > D)
                        total = total + hi[k] * weight * tile.high(prev.z, off + start / D + 1);
                }
                total = total + subtotal * tile.high(prev.z, off + start / D);
            }
            carries[t] = total;
        });
        F sum{};
        for (auto x : parts)
            sum = sum + x;
        for (auto x : carries)
            sum = sum + x;
        return sum;
    }
    // Factor at the largest power-of-two shared by the image stride
    // and the height. Rank 7 and rank 20 both require multiple tiles.
    template <class Layers>
    F images(const Layers &before, const Carry &prev, const vector<F> &w, const Fold *alpha, int blocks,
             int offset) const {
        int size = int(w.size()) / limbs;
        int nd = size == CW ? 1 : b == 8 ? 5 : 3;
        int span = 1 << std::countr_zero(unsigned(size * nd));
        Tile tile(*this, span);
        int runs = size * nd / span;
        vector<Eval> dual(runs);
        // Divide the tiles into complete D-coefficient rings and sum
        // their independent contributions after the parallel pass.
        int n = ceildiv(span, D * nd) + 1;
        vector<Eval> part(runs * n);
        par(runs * n, [&](int task) {
            int l = task / n;
            int base = l * span, start = (base / (nd * D) + task % n) * D;
            if (start * nd >= base + span)
                return;
            Eval z{};
            for (int j = std::max(base, start * nd); j < std::min(base + span, (start + D) * nd); j++)
                z[j / nd - start] =
                    z[j / nd - start] + mulbase(tile.lo[j - base], 1ull << (b * (j % nd)));
            correlate(z.data(), w.data() + start, part[task].data());
        });
        for (int i = 0; i < runs * n; i++)
            for (int k = 0; k < D; k++)
                dual[i / n][k] = dual[i / n][k] + part[i][k];
        vector<ShortDot> imageDot;
        imageDot.reserve(runs);
        for (auto &v : dual)
            imageDot.emplace_back(v.data());
        vector<F> wc;
        if (alpha) {
            wc.resize(prev.c.size() * runs);
            par(prev.c.size(), [&](int j) {
                for (int l = 0; l < runs; l++)
                    wc[j * runs + l] = imageDot[l](prev.c[j]);
            });
        }
        int colIdx = 0;
        F total{};
        for (auto &m : before.list) {
            vector<F> part(ceildiv(m.count, 64));
            par(part.size(), [&](int job) {
                F t{};
                for (int i = job * 64; i < std::min(m.count, (job + 1) * 64); i++) {
                    for (int l = 0; l < runs; l++) {
                        F v{};
                        if (alpha) {
                            Dot acc;
                            for (int j = 0; j < T; j++)
                                acc.add(wc[(j * blocks + i % blocks) * runs + l],
                                        alpha->alpha[i / blocks * T + j]);
                            v = acc.sum();
                        } else
                            v = imageDot[l](prev.c[colIdx + i]);
                        t = t + tile.high(offset, i * runs + l) * v;
                    }
                }
                part[job] = t;
            });
            for (auto v : part)
                total = total - v;
            colIdx += m.count;
            offset += ceildiv(m.count * size * nd, h);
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
            correlate(low[i].data(), y.data(), cy[i].data());
        int n = prev.c.size(), m = prev.coeff.size();
        ShortDot evalDot[]{ShortDot(cy[0].data()), ShortDot(cy[1].data()), ShortDot(cy[2].data())};
        vector<array<F, 3>> pre(m);
        par(ceildiv(m, 8), [&](int t) {
            for (int j = t * 8; j < std::min(t * 8 + 8, m); j++)
                for (int i = 0; i < 3; i++) {
                    int first = i * D / 3, end = ceildiv((i + 1) * D, 3);
                    pre[j][i] =
                        scale * dot(low[i].data() + first, prev.coeff[j].data() + first, end - first);
                }
        });
        vector<F> part(ceildiv(n, 64));
        par(part.size(), [&](int t) {
            F s{};
            for (int j = t * 64; j < std::min(n, (t + 1) * 64); j++)
                for (int i = 0; i < 3; i++) {
                    F d = evalDot[i](prev.c[j]);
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
