#pragma once
#include "slot_layout.hpp"

namespace slot::curve {
// All 4,096 records use the same seven products. Read this table by
// column, stripe, then equation. Index 7 is a zero product for padding.
constexpr int slots = 4096, stride = 16384, rows = slots / 256 * stride;
constexpr int radix = 32768, limbs = 17, width = 15, carry_bits = 22;
constexpr int d[limbs] = {30883, 9906,  14120, 12122, 2743,  10299, 4944,  14341, 6144,
                          29649, 26077, 14851, 14540, 32718, 2779,  13943, 20995};
constexpr int mod(int k) {
    return radix - (k ? 1 : 19);
}
enum Field { y, x, yy, xx, den, num, inv_y, inv_den, fields };
constexpr int one = fields * 256, on = one + 1, required = on + 1, guard = required + 1;
constexpr int quotient(int k) {
    return one + 64 + k * 1024;
}
constexpr int carry(int k) {
    return quotient(k) + 256;
}
static_assert(carry(6) + 33 * carry_bits <= stride);

// One description of L * R = target (mod 2^255 - 19), used for
// coefficient-space carries and both sides of the product opening.
template <class T> auto equations(T unit, T flag, T coeff, const array<T, fields> &v) {
    struct Product {
        T l, r, target;
    };
    T factor = unit + unit - flag;
    return array<Product, 8>{{
        {v[y], v[y], v[yy]},
        {v[x], v[x], v[xx]},
        {coeff, v[yy], v[den] - unit},
        {v[xx], v[den], v[num]},
        {factor, v[yy], v[num] + factor},
        {v[inv_y], v[yy] - unit, unit - flag},
        {v[inv_den], v[den], unit},
        {},
    }};
}
} // namespace slot::curve
