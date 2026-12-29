#pragma once
#include "ring.hpp"

namespace pcs {
// In Z = X^4, split at Z^4 and evaluate the two cubics at
// 0, infinity, 1, -1, 2, -2, 1/2. Keep the two low bits in a
// Karatsuba basis. This takes 3 * 7 * 9 byte dot products.
struct BinaryPlan {
    static_assert(H == 2048 * D && D == 32 && rank == 4);
    static constexpr int factors = 3 * 7, products = factors * 9;
    // Header offsets in uint32 words, shared with image.glsl. Each product
    // stores 2048 public inputs for four polynomials, eight byte planes each.
    static constexpr int header = 2048, words = 512 * 32;
    static_assert(512 + products * rank * 2 <= header);
    vector<u32> data;
    explicit BinaryPlan(const KeyMap &key) : data(header + products * words) {
        CHECK(key.n == H);
        par(factors, [&](int high) {
            constexpr int p[] = {0, 1, 1, -1, 2, -2, 1};
            constexpr int q[] = {1, 0, 1, 1, 1, 1, 2};
            int t = high % 7, d = high / 7;
            int a[7] = {1}, n = 0, denominator = 1;
            // Lagrange numerator and denominator for homogeneous cubics.
            for (int i = 0; i < 7; ++i) {
                if (i == t)
                    continue;
                denominator *= p[t] * q[i] - p[i] * q[t];
                for (int k = ++n; k >= 0; --k)
                    a[k] = (k ? a[k - 1] * q[i] : 0) - a[k] * p[i];
            }
            u64 inverse = 1, b = fromSigned(denominator);
            for (u64 e = prime - 2; e; e >>= 1) {
                if (e & 1)
                    inverse = reduce(u128(inverse) * b);
                b = reduce(u128(b) * b);
            }
            // Interpolate the high bit with 1-Z^4, -1-Z^4, Z^4.
            int basis[8] = {};
            for (int i = 0; i < 7; ++i) {
                if (d != 2)
                    basis[i] += d == 0 ? a[i] : -a[i];
                basis[(i + 4) % 8] += ((i >= 4) ^ (d != 2)) ? -a[i] : a[i];
            }
            for (int i = 0; i < 8; ++i)
                data[64 + 32 * i + high] = basis[i];
            const int f = p[t], g = q[t];
            int weights[] = {g * g * g, f * g * g, f * f * g, f * f * f};
            // Complement bits with negative weights so that all packed dots
            // are unsigned. The key-dependent correction removes the offset.
            int coeff[8] = {}, offset = 0;
            for (int j = 0; j < 8; ++j) {
                coeff[j] = d == 2 || j / 4 == d ? weights[j % 4] : 0;
                if (coeff[j])
                    data[high] |= 15u << (4 * j);
                if (coeff[j] < 0) {
                    data[32 + high] |= 15u << (4 * j);
                    offset -= coeff[j];
                }
            }
            constexpr u32 lo[] = {5, 10, 15}, hi[] = {3, 12, 15};
            for (int low = 0; low < 9; ++low) {
                u32 select = lo[low % 3] & hi[low / 3];
                auto dst = data.data() + header + (high * 9 + low) * words;
                u64 correction[rank] = {};
                for (int r = 0; r < 2048; ++r)
                    for (int j = 0; j < rank; ++j) {
                        auto x = &key.a[r * width + j * D];
                        i128 sum = 0;
                        for (int k = 0; k < 8; ++k)
                            for (u32 m = select; m; m &= m - 1)
                                sum += i128(coeff[k]) * x[4 * k + std::countr_zero(m)];
                        u64 y = reduce(u128(fromSigned(sum)) * inverse);
                        correction[j] = canonical(correction[j] + y);
                        for (int b = 0; b < 8; ++b)
                            dst[r / 16 * 128 + (b * 4 + j) * 4 + r / 4 % 4] |=
                                u32((y >> (8 * b)) & 255) << (8 * (r % 4));
                    }
                for (int j = 0; j < rank; ++j) {
                    u64 v = reduce(u128(correction[j]) * offset * std::popcount(select));
                    int at = 512 + ((high * 9 + low) * 4 + j) * 2;
                    data[at] = u32(v);
                    data[at + 1] = u32(v >> 32);
                }
            }
        });
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < factors; ++j)
                if (data[64 + 32 * i + j])
                    data[320 + i] |= 1u << j;
    }
};
} // namespace pcs
