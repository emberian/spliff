#pragma once
#include "native.hpp"
// Small endian base 2^16. A, B, Q, R occupy the first 24 64-bit words.
// 46 biased signed carries start at bit 1536. The top coefficient has
// implicit outgoing carry zero, since deg(A B - Q p - R) <= 46.
namespace radix384 {
constexpr u64 prime[6] = {0xb9feffffffffaaabULL, 0x1eabfffeb153ffffULL, 0x6730d2a0f6b0f624ULL,
                          0x64774b84f38512bfULL, 0x4b1ba7b6434bacd7ULL, 0x1a0111ea397fe69aULL};
constexpr i64 bias = 1 << 21;
using Coeff = array<i64, 47>;
inline i64 limb(const u64 *p, int i) {
    return u16(p[i / 4] >> (16 * (i % 4)));
}
inline Coeff polynomial(const Inputs &w) {
    Coeff d{};
    for (int i = 0; i < 24; i++) {
        i64 a = limb(w.data(), i), q = limb(w.data() + 12, i);
        d[i] -= limb(w.data() + 18, i);
        for (int j = 0; j < 24; j++)
            d[i + j] += a * limb(w.data() + 6, j) - q * limb(prime, j);
    }
    return d;
}
inline void carry(Inputs &w) {
    auto d = polynomial(w);
    i64 prev = 0;
    std::fill(w.begin() + 24, w.end(), 0);
    for (int k = 0; k < 46; k++) {
        i64 n = d[k] + prev;
        require(n % 65536 == 0, "Mul384 non-integral carry");
        prev = n / 65536;
        require(prev >= -bias && prev < bias, "Mul384 carry bound");
        u64 digit = prev + bias;
        int pos = 22 * k, j = 24 + pos / 64, r = pos % 64;
        w[j] |= digit << r;
        if (r > 42)
            w[j + 1] |= digit >> (64 - r);
    }
    require(d[46] + prev == 0, "Mul384 terminal carry");
}
inline i64 unpack(const Inputs &w, int k) {
    int pos = 22 * k, j = 24 + pos / 64, r = pos % 64;
    u64 d = w[j] >> r;
    if (r > 42)
        d |= w[j + 1] << (64 - r);
    return i64(d & 0x3fffff) - bias;
}
} // namespace radix384
