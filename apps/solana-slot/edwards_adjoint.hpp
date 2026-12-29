#pragma once
#include "edwards_rows.hpp"
#include "product_sum.hpp"

namespace slot::curve {
using namespace paired;
// Tie y to its existing canonical encoding and require positive
// decompression for the last two points per transaction signature.
inline void constrain(const Claim &c, const slot::Layout &l, SampleFp3 &coins, F *row, F *prior,
                      Weights &rhs) {
    require(2 * c.sigs <= u64(l.points), "signature point count");
    for (int g = 0; g < slots / 256; ++g) {
        F *p = row + g * stride;
        auto unit = coins.field(), sig = coins.field();
        p[one] = p[one] + unit;
        p[required] = p[required] + sig - p[guard];
        p[on] = p[on] + p[guard];
        p[guard] = {};
        for (int col = 0; col < 256; ++col) {
            int i = 256 * g + col;
            rhs[col] = rhs[col] + unit;
            if (i >= l.points - int(2 * c.sigs) && i < l.points)
                rhs[col] = rhs[col] + sig;
        }
        if (256 * g >= l.points)
            continue;
        F classification = coins.field();
        auto &flag = prior[l.restored + 32 + g];
        flag = flag - classification;
        p[on] = p[on] + classification;
        for (int k = 0; k < 255; ++k) {
            F a = coins.field();
            auto &v = prior[l.ed + 512 * g + k];
            v = v - a;
            p[k] = p[k] + a;
        }
    }
}

struct Argument : ProductSum {
    static constexpr int bits = 15;
    Argument(int off, Transcript &tr, Section masks, paired::Layout &l)
        : ProductSum(bits, off, tr, masks, l) {}

    // Given the weights on the eight identity slots, transpose the
    // evaluated product polynomials into the three linear reads.
    struct Forms {
        Weights l, r, t;
        Forms() : l(stride), r(stride), t(stride) {}
        void build(F at, span<const F> a, span<const F> b, span<const F> c) {
            array<F, 34> power{F::one()};
            for (int k = 1; k < 34; ++k)
                power[k] = power[k - 1] * at;
            F prime{}, coeff{};
            for (int k = 0; k < limbs; ++k) {
                prime = prime + power[k].times(mod(k));
                coeff = coeff + power[k].times(d[k]);
            }
            auto word = [](Weights &dst, int start, int n, F v, bool sign = false) {
                for (int k = 0; k < n; ++k)
                    dst[start + k] = v.times((sign && k + 1 == n ? -1LL : 1LL) * (1LL << k));
            };
            for (int i = 0; i < fields + 2; ++i) {
                array<F, fields> v{};
                if (i < fields)
                    v[i] = F::one();
                auto eq = equations(i == fields ? F::one() : F{}, i == fields + 1 ? F::one() : F{},
                                    i == fields ? coeff : F{}, v);
                F u{}, w{}, z{};
                for (int k = 0; k < 7; ++k) {
                    u = u + eq[k].l * a[k];
                    w = w + eq[k].r * b[k];
                    z = z + eq[k].target * c[k];
                }
                if (i >= fields) {
                    int j = one + i - fields;
                    l[j] = u;
                    r[j] = w;
                    t[j] = z;
                    continue;
                }
                for (int j = 0; j < limbs; ++j) {
                    int pos = i * 256 + j * width;
                    word(l, pos, width, u * power[j]);
                    word(r, pos, width, w * power[j]);
                    word(t, pos, width, z * power[j]);
                }
            }
            // Each convolution coefficient is below 2^39 in magnitude,
            // including the two signed 22-bit carry terms.
            for (int i = 0; i < 7; ++i) {
                F q = prime * c[i], h = (F::from(radix) - at) * c[i];
                for (int k = 0; k < limbs; ++k)
                    word(t, quotient(i) + width * k, width, q * power[k]);
                t[quotient(i) + 255] = F{} - q * power[17];
                for (int k = 0; k < 33; ++k)
                    word(t, carry(i) + carry_bits * k, carry_bits, h * power[k], true);
            }
        }
    };

    void run(RowWire &wire, SharedBuf<u32> *w, int pitch) {
        SampleFp3 coins(sc.tr.draw("solcap/edwards-products/v7"));
        F at = coins.field();
        Weights index(bits);
        for (auto &a : index)
            a = coins.field();
        vector<Pair> z;
        F total{};
        if (gpu) {
            auto eq = build_eq_fp3(index);
            z.resize(1 << bits);
            array<Forms, 7> form;
            for (int k = 0; k < 7; ++k) {
                array<F, 8> unit{};
                unit[k] = F::one();
                form[k].build(at, unit, unit, unit);
            }
            Weights sums(slots);
            par_for(slots, [&](int i) {
                auto p = w->p + (i % 256) * pitch + (offset + (i / 256) * stride) / 32;
                auto add = [&](int k, int bit) {
                    int j = i + slots * k;
                    z[j].x = z[j].x + form[k].l[bit];
                    z[j].y = z[j].y + form[k].r[bit];
                };
                F target[7]{};
                for (int j = 0; j < stride / 32; ++j)
                    for (u32 word = p[j]; word; word &= word - 1) {
                        int bit = 32 * j + std::countr_zero(word);
                        if (bit < quotient(0))
                            for (int k = 0; k < 7; ++k) {
                                add(k, bit);
                                target[k] = target[k] + form[k].t[bit];
                            }
                        else if (bit < quotient(7)) {
                            int k = (bit - quotient(0)) / 1024;
                            target[k] = target[k] + form[k].t[bit];
                        }
                    }
                for (int k = 0; k < 7; ++k) {
                    int j = i + slots * k;
                    z[j].x = z[j].x * eq[j];
                    sums[i] = sums[i] + target[k] * eq[j];
                }
            });
            for (F x : sums)
                total = total + x;
        }
        prove(wire, z, total);
        auto slices = [&](int pos, int n, auto consume) {
            auto a = build_eq_fp3(span(index).subspan(pos, n));
            auto b = build_eq_fp3(span(sc.r).subspan(pos, n));
            Weights ab(a.size());
            for (size_t i = 0; i < a.size(); ++i)
                ab[i] = a[i] * b[i];
            consume(std::move(ab), std::move(b), std::move(a));
        };
        left.offset = right.offset = target.offset = offset;
        slices(12, 3, [&](Weights a, Weights b, Weights c) {
            Forms form;
            form.build(at, a, b, c);
            left.row = std::move(form.l);
            right.row = std::move(form.r);
            target.row = std::move(form.t);
        });
        slices(8, 4, [&](Weights a, Weights b, Weights c) {
            left.scale_groups(std::move(a));
            right.scale_groups(std::move(b));
            target.scale_groups(std::move(c));
        });
        slices(0, 8, [&](Weights a, Weights b, Weights c) {
            left.col = std::move(a);
            right.col = std::move(b);
            target.col = std::move(c);
        });
    }
};
} // namespace slot::curve
