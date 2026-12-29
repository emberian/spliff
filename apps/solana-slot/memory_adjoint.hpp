#pragma once
#include "memory_rows.hpp"

namespace slot::memory {
using namespace paired;
// Per-ring contributions are linear over the base field. Keep one
// template per source and destination ring, independent of the number
// of accesses. This covers both the virtual bits and the affine pins.
struct Adjoint {
    using Block = array<F, D>;
    struct Term {
        int dst;
        Block bits{};
        const Weights *scales;
        int first;
        int count, stride;
    };
    Shape shape;
    Weights clock, sorted, bucket;
    vector<Term> terms;
    Adjoint(const Shape &s, const Weights &lo, const Weights &hi, SampleFp3 &coins, Weights &rhs)
        : shape(s), clock(s.active), sorted(s.groups - s.active), bucket(sorted.size()) {
        for (int i = 0; i < s.active; ++i)
            clock[i] = coins.field();
        F base{}, slope{}, col{};
        for (int i = 0; i < s.active; ++i) {
            base = base + clock[i].times(i * 256);
            slope = slope + clock[i];
        }
        for (size_t i = 0; i < sorted.size(); ++i) {
            sorted[i] = coins.field();
            bucket[i] = coins.field();
            base = base + sorted[i];
            col = col + bucket[i];
        }
        for (int j = 0; j < 256; ++j)
            rhs[j] = rhs[j] + base + (slope + col).times(j);

        enum Pin { time_pin = -1, current_key = -2, next_key = -3, bucket_pin = -4 };
        auto add = [&](int dst, int src, F a) {
            // The virtual row at src constrains W[dst]. Negative src
            // selects a random linear pin instead of an equality bit.
            auto *scale = src >= 0                                ? &hi
                          : src == time_pin                       ? &clock
                          : src == current_key || src == next_key ? &sorted
                                                                  : &bucket;
            int first = src >= 0 ? src / D : src == next_key ? 1 : 0;
            int begin = src >= time_pin ? 0 : s.active;
            int n = src >= time_pin ? s.active : s.groups - s.active - (src == next_key);
            int out = begin * 6 + dst / D;
            auto it = std::find_if(terms.begin(), terms.end(), [&](const Term &term) {
                return term.dst == out && term.scales == scale && term.first == first;
            });
            if (it == terms.end()) {
                terms.push_back({out, {}, scale, first, n, src >= 0 ? 6 : 1});
                it = terms.end() - 1;
            }
            auto &b = it->bits[dst % D];
            b = b + (src < 0 ? a : a * lo[src % D]);
        };
        auto edge = [&](int dst, int src, int sign = 1) { add(dst, src, F::from(sign)); };
        // Retain ordinary identity rows for all inputs. On boundary
        // rows all six rings are ordinary bits.
        for (int j = 0; j < 240; ++j)
            edge(j, j);
        for (int j = 0; j < 6; ++j) {
            Block b;
            std::copy_n(lo.begin(), D, b.begin());
            terms.push_back(
                {6 * s.active + j, b, &hi, 6 * s.active + j, s.groups - s.active, 6});
        }
        // Regions 0 and 1 are read-only, and 5, 6, 7 are forbidden.
        edge(30, 248);
        edge(31, 248);
        edge(29, 249);
        edge(31, 249);
        for (int i = 0; i < 8; ++i) {
            edge(30, 240 + i);
            edge(31, 240 + i);
            edge(mask + i, 240 + i, -1);
        }
        // The low bit of before + after is their XOR. A changed bit
        // requires a write enable for its byte.
        for (int j = 0; j < 64; ++j) {
            edge(mask + j / 8, guard + j);
            for (auto [dst, scale] : {std::pair{before + j, 1}, {after + j, 1}, {carry + j, -2}}) {
                edge(dst, carry + j, scale);
                edge(dst, guard + j, -scale);
            }
        }
        for (int j = 0; j < 24; ++j) {
            add(previous + j, time_pin, F::from(1LL << j));
            add(gap + j, time_pin, F::from(1LL << j));
        }
        // Strict increase in each bucket, with implicit predecessor 0.
        for (int j = 0; j < 52; ++j) {
            add(j, current_key, F::from(1LL << j));
            add(gap + j, current_key, F::from(-(1LL << j)));
            add(j, next_key, F::from(-(1LL << j)));
        }
        for (int j = 0; j < 8; ++j) {
            add(j, bucket_pin, F::from(1 << j));
            add(j + 32, bucket_pin, F::from(1 << j));
        }
        add(52, bucket_pin, F::from(-256));
    }
    static F scale(const Term &term, int i) { return (*term.scales)[term.first + i * term.stride]; }
    void expand(Weights &row) const {
        par_for(128, [&](int t) {
            // Disjoint destination groups, including the one-row shift
            // in the sorted-key difference.
            for (auto &term : terms) {
                int first = term.dst / 6;
                int lo = std::max(0, t * shape.groups / 128 - first);
                int hi = std::min(term.count, (t + 1) * shape.groups / 128 - first);
                for (int i = lo; i < hi; ++i) {
                    auto a = scale(term, i);
                    auto dst = row.data() + shape.offset + D * (term.dst + i * 6);
                    for (int j = 0; j < D; ++j)
                        dst[j] = dst[j] + term.bits[j] * a;
                }
            }
        });
    }
#ifdef SPLIFF_ENABLE_METAL
    // Independently evaluate the virtual rows and linear pins in each
    // column and compare against the transposed coefficients on W.
    void check(const SharedBuf<u32> &w, const SharedBuf<u32> &v, int rows, const Weights &row,
               span<const F> hi, span<const F> lo) const {
        const auto &mem = shape;
        std::atomic<int> err{};
        par_for(256, [&](int col) {
            for (int i = 0; i < mem.groups; ++i) {
                int base = mem.offset + i * memory::width;
                auto in = reinterpret_cast<const u64 *>(w.p) + col * (rows / 64) + base / 64;
                auto out = reinterpret_cast<const u64 *>(v.p) + col * (rows / 64) + base / 64;
                F a{}, b{};
                for (int k = 0; k < 6; ++k) {
                    for (auto x = in[k]; x; x &= x - 1)
                        a = a + row[base + k * 64 + std::countr_zero(x)];
                    F t{};
                    for (auto x = out[k]; x; x &= x - 1)
                        t = t + lo[std::countr_zero(x)];
                    b = b + t * hi[i * 6 + k];
                }
                if (i < mem.active)
                    b = b + clock[i].times(i * 256 + col);
                else {
                    int j = i - mem.active;
                    b = b + sorted[j] + bucket[j].times(col);
                    if (j)
                        b = b + sorted[j].times(in[-6] & memory::key_mask);
                    if (i + 1 < mem.groups)
                        b = b - sorted[j + 1].times(in[0] & memory::key_mask);
                }
                if (!(a == b)) {
                    if (!err++)
                        fprintf(stderr, "bad memory adjoint %d %d\n", col, i);
                    break;
                }
            }
        });
        require(!err, "memory transpose");
    }
#endif
    void contract(paired::Point &p, Section z, const array<Weights, 3> &dual) const {
        Weights sums(terms.size());
        par_for(terms.size(), [&](int i) {
            auto &term = terms[i];
            F factor[3]{};
            for (int k = 0; k < 3; ++k) {
                F bits[D];
                for (int j = 0; j < D; ++j)
                    bits[j] = basis(term.bits[j], k);
                factor[k] = paired::Point::rowDot(bits, dual);
            }
            DotFp3 x, y, zc;
            for (int j = 0; j < term.count; ++j) {
                auto a = scale(term, j);
                auto v = p.scale(z, shape.offset / D + term.dst + j * 6);
                x.add(v, a.a);
                y.add(v, a.b);
                zc.add(v, a.c);
            }
            sums[i] = x.sum() * factor[0] + y.sum() * factor[1] + zc.sum() * factor[2];
        });
        for (F x : sums)
            p.value = p.value + x;
    }
};
} // namespace slot::memory
