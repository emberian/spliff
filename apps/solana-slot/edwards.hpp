#pragma once
#include "native.hpp"
#include <gmpxx.h>

namespace edwards {
using Z = mpz_class;
using Point = std::array<u8, 33>; // compressed bytes and the decompression result
using Cell = IO<2, 1>;
inline const Z prime = (Z(1) << 255) - 19;
inline const Z d("37095705934669439343138083508754565189542113879843219016388785533085940283555");

inline Z power(const Z &value, const Z &exponent) {
    Z out;
    mpz_powm(out.get_mpz_t(), value.get_mpz_t(), exponent.get_mpz_t(), prime.get_mpz_t());
    return out;
}
inline std::array<u16, 17> limbs(const Z &z) {
    std::array<u16, 17> words{};
    size_t n = 0;
    mpz_export(words.data(), &n, -1, 2, 0, 1, z.get_mpz_t());
    return words;
}

// Fold high products using 2^255 = 19. The carry propagation is checked in
// integers, and each MAC has its own 40-bit overflow guard in the descriptor.
inline Z product(const Z &x, const Z &y, Cell *&out) {
    auto a = limbs(x), b = limbs(y);
    u64 acc[17]{};
    for (int i = 0; i < 17; i++)
        for (int j = 0; j < 17; j++) {
            u64 wrap = i + j >= 17;
            u64 &s = acc[(i + j) % 17];
            u64 lo = a[i] | (u64(b[j]) << 15) | (wrap << 30) | (s << 31);
            u64 hi = s >> 33;
            s += u64(a[i]) * b[j] * (wrap ? 19 : 1);
            *out++ = {{lo, hi}, {s | (1ULL << 40)}};
        }
    Z v = 0;
    for (int i = 16; i >= 0; i--)
        v = (v << 15) + static_cast<unsigned long>(acc[i]);
    return v % prime;
}

inline constexpr size_t per = 4 * 17 * 17;
inline void check(std::span<const Point> points, string_view fault, Cell *cells) {
    static const Z sqrt_minus_one = power(2, (prime - 1) / 4);
    constexpr size_t batch = 512;
    for (size_t start = 0; start < points.size(); start += batch) {
        size_t count = std::min(batch, points.size() - start);
        std::atomic<bool> good = true;
        par_for(count, [&](int i) {
            auto point = points[start + i];
            bool on = point[32];
            if (start == 0 && i == 0 && fault == "pda")
                on = !on;
            point[31] &= 127;
            Z y;
            mpz_import(y.get_mpz_t(), 32, -1, 1, 0, 0, point.data());
            if (y >= prime) {
                good = false;
                return;
            }
            auto cell = cells + (start + i) * per;
            Z yy = product(y, y, cell);
            Z num = (yy + prime - 1) % prime;
            Z den = (product(d, yy, cell) + 1) % prime;
            // For a nonsquare ratio, twice the ratio is a square in this field.
            // A zero numerator only admits the on-curve case.
            if (!on)
                num = (num * 2) % prime;
            Z inv;
            if ((!on && num == 0) || !mpz_invert(inv.get_mpz_t(), den.get_mpz_t(), prime.get_mpz_t())) {
                good = false;
                return;
            }
            Z ratio = (num * inv) % prime;
            Z x = power(ratio, (prime + 3) / 8);
            if ((x * x) % prime != ratio)
                x = x * sqrt_minus_one % prime;
            Z xx = product(x, x, cell);
            if (product(xx, den, cell) != num)
                good = false;
        });
        require(good, "Edwards curve membership");
    }
}
} // namespace edwards
