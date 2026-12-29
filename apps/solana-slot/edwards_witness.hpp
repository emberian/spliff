#pragma once
#include "edwards_rows.hpp"
#include "edwards.hpp"

namespace slot::curve {
using edwards::Z;
inline void pack(const auto &job, const edwards::Cell *cells, u32 *w, u32 *v, int pitch,
                 std::string_view fault) {
    const auto &p = edwards::prime;
    static const Z sqrt_minus_one = edwards::power(2, (edwards::prime - 1) / 4);
    std::atomic<bool> valid = true;
    par_for(slots, [&](int i) {
        auto dst = w + (i % 256) * pitch + (i / 256) * (stride / 32);
        // The existing canonicality table has zero y on the ragged tail.
        size_t j = i < int(job.points_n) ? i : 0;
        bool flag = job.points[j][32] != 0;
        bool must = i < int(job.points_n) && i >= int(job.points_n - 2 * job.claim->sigs);
        array<Z, fields> a{};
        // The first MAC of every limb in the two squares contains
        // that limb of the base. Use exactly the device inputs.
        for (auto f : {y, x}) {
            auto mul = cells + j * edwards::per + (f == y ? 0 : 2 * 17 * 17);
            for (int k = 16; k >= 0; --k)
                a[f] = (a[f] << 15) + int(mul[17 * k].in[0] & 32767);
        }
        if (i >= int(job.points_n)) {
            a[y] = 0;
            a[x] = sqrt_minus_one;
            flag = true;
        }
        a[yy] = a[y] * a[y] % p;
        a[xx] = a[x] * a[x] % p;
        a[den] = (edwards::d * a[yy] + 1) % p;
        a[num] = a[xx] * a[den] % p;
        Z ym1 = a[yy] - 1;
        if (!mpz_invert(a[inv_den].get_mpz_t(), a[den].get_mpz_t(), p.get_mpz_t()) ||
            (!flag && !mpz_invert(a[inv_y].get_mpz_t(), ym1.get_mpz_t(), p.get_mpz_t()))) {
            valid = false;
            return;
        }
        auto put = [&](int bit, int n, i64 z) {
            u64 b = (u64(z) & ((1ULL << n) - 1)) << (bit % 32);
            dst[bit / 32] |= u32(b);
            if (bit % 32 + n > 32)
                dst[bit / 32 + 1] |= u32(b >> 32);
        };
        put(one, 3, 1 + 2 * flag + 4 * must);
        array<array<u16, limbs>, fields> words;
        for (int f = 0; f < fields; ++f) {
            words[f] = edwards::limbs(a[f]);
            for (int k = 0; k < limbs; ++k)
                put(256 * f + width * k, width, words[f][k]);
        }
        auto products = equations<Z>(1, int(flag), edwards::d, a);
        array<array<i64, limbs>, 7> left{}, right{}, target{};
        for (int k = 0; k < limbs; ++k) {
            array<i64, fields> col;
            for (int f = 0; f < fields; ++f)
                col[f] = words[f][k];
            auto eq = equations<i64>(!k, flag && !k, d[k], col);
            for (int t = 0; t < 7; ++t) {
                left[t][k] = eq[t].l;
                right[t][k] = eq[t].r;
                target[t][k] = eq[t].target;
            }
        }
        for (int t = 0; t < 7; ++t) {
            auto &e = products[t];
            Z q = e.l * e.r - e.target;
            if (!mpz_divisible_p(q.get_mpz_t(), p.get_mpz_t())) {
                valid = false;
                return;
            }
            q /= p;
            // Signed 256-bit quotient with one high sign coefficient.
            bool negative = q < 0;
            if (negative)
                q += Z(1) << 255;
            if (q < 0 || q >= (Z(1) << 255)) {
                valid = false;
                return;
            }
            auto qw = edwards::limbs(q);
            for (int k = 0; k < limbs; ++k)
                put(quotient(t) + width * k, width, qw[k]);
            put(quotient(t) + 255, 1, negative);
            i64 acc = 0;
            for (int k = 0; k <= 33; ++k) {
                if (k < limbs)
                    acc -= target[t][k];
                for (int h = 0; h < limbs; ++h) {
                    int l = k - h;
                    if (l >= 0 && l < limbs)
                        acc += left[t][l] * right[t][h] - i64(qw[l]) * mod(h);
                    if (l == limbs && negative)
                        acc += mod(h);
                }
                if (acc % radix)
                    valid = false;
                acc /= radix;
                if (acc < -(1 << 21) || acc >= (1 << 21))
                    valid = false;
                if (k < 33)
                    put(carry(t) + carry_bits * k, carry_bits, acc);
            }
            if (acc)
                valid = false;
        }
        if (!i && fault == "ed_product")
            dst[carry(3) / 32] ^= 1;
        auto out = v + (dst - w);
        std::copy_n(dst, stride / 32, out);
        out[guard / 32] |= u32(flag != must) << (guard % 32);
    });
    require(valid, "Edwards integer lift");
}
} // namespace slot::curve
