#pragma once
#include "base.hpp"
#include "common.h"
#include "cdt.inc"
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>

inline Digest entropy() {
    Digest d;
    check(!BCryptGenRandom(nullptr, d.data(), 32, BCRYPT_USE_SYSTEM_PREFERRED_RNG), "OS entropy");
    return d;
}
#else
#include <sys/random.h>
#include <cerrno>

inline Digest entropy() {
    Digest a;
    size_t n = 0;
    while (n < a.size()) {
        ssize_t got = getrandom(a.data() + n, a.size() - n, 0);
        if (got < 0 && errno == EINTR)
            continue;
        check(got > 0, "entropy");
        n += got;
    }
    return a;
}
#endif
struct Gaussian {
    Coins rng;
    u64 signs = 0;
    int left = 0;
    explicit Gaussian(Digest seed) : rng("noise", seed) {}
    static constexpr u128 variance = u128(65536) * ((u128(1) << 70) - 1) / 1023;
    using Words = array<u64, 3>;
    static bool less(const Words &a, const Words &b) {
        for (int i = 2; i >= 0; i--)
            if (a[i] != b[i])
                return a[i] < b[i];
        return false;
    }
    template <size_t N> int sample(const Words (&table)[N]) {
        Words r{rng.next(), rng.next(), rng.next()};
        int m = std::upper_bound(table, table + N, r, less) - table;
        if (!left) {
            signs = rng.next();
            left = 64;
        }
        int v = (signs & 1) ? m : -m;
        signs >>= 1;
        --left;
        return v;
    }
    i64 wide() {
        i64 r = 0;
        for (int i = 0; i < 7; i++)
            r = 32 * r + sample(wide_cdf);
        return r;
    }
    bool accept(i128 delta) {
        i128 x = delta + i128(2 * variance + variance / 400);
        if (x <= 0)
            return true;
        if (x >= (i128(1) << 86))
            return false;
        Words v{};
        bool first = true;
        for (int i = 0; x; i++, x >>= 1)
            if (x & 1) {
                if (first) {
                    v = bernoulli[i];
                    first = false;
                    continue;
                }
                u64 p[6]{};
                for (int k = 0; k < 3; k++) {
                    u128 carry = 0;
                    for (int j = 0; j < 3; j++) {
                        u128 a = u128(v[k]) * bernoulli[i][j] + carry + p[k + j];
                        p[k + j] = u64(a);
                        carry = a >> 64;
                    }
                    p[k + 3] = u64(carry);
                }
                std::copy_n(p + 3, 3, v.begin());
            }
        return less({rng.next(), rng.next(), rng.next()}, v);
    }
};
