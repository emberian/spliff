#pragma once
#include "compact_field.hpp"
namespace compact {
#include "../streaming-low-ram/cdt.hpp"
// Same integer convolution and rejection rule as streaming-low-ram/opening.hpp.
// Base width 8. Ten radix-three convolutions give Variance. All comparisons
// are against integer thresholds. The acceptance coin is independent of the
// sign bits and the proposal samples.
class Gaussian {
    Hash h{"spliff/cap/gaussian/v1"};
    array<u128, 256> buf;
    size_t pos = buf.size();
    u64 seek = 0, signs = 0;
    int left = 0;
    u128 coin() {
        if (pos == buf.size()) {
            h.get(buf.data(), sizeof(buf), seek);
            seek += sizeof(buf);
            pos = 0;
        }
        return buf[pos++];
    }

  public:
    Gaussian() { h.put(randomSeed()); }
    i32 base() {
        if (!left) {
            signs = u64(coin());
            left = 64;
        }
        u128 x = coin();
        i32 m = 0;
        for (auto cut : Cuts)
            m += x >= cut;
        i32 sign = -i32(signs & 1);
        signs >>= 1;
        --left;
        return (m ^ sign) - sign;
    }
    i32 proposal() {
        i32 x = base();
        for (int i = 0; i < 10; ++i)
            x = 3 * x + base();
        return x;
    }
    // min(1, exp(-1 + (||y||^2 - ||z||^2)/(2*Variance))).
    bool accept(i64 delta) {
        i64 exponent = 2 * i64(Variance) + delta;
        if (exponent <= 0)
            return true;
        if (exponent >= (1LL << 48))
            return false;
        array<u64, 3> a{};
        bool first = true;
        for (int k = 0; exponent; ++k, exponent >>= 1) {
            if (!(exponent & 1))
                continue;
            if (first) {
                a = Factors192[k];
                first = false;
                continue;
            }
            u64 prod[6]{};
            for (int i = 0; i < 3; ++i) {
                u128 carry = 0;
                for (int j = 0; j < 3; ++j) {
                    u128 s = u128(a[i]) * Factors192[k][j] + prod[i + j] + carry;
                    prod[i + j] = u64(s);
                    carry = s >> 64;
                }
                prod[i + 3] = u64(carry);
            }
            std::copy_n(prod + 3, 3, a.data());
        }
        return coin() < ((u128(a[2]) << 64) | a[1]);
    }
};

} // namespace compact
