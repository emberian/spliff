// Standalone arithmetic checks, no slot data and no files.
#include "statement.hpp"
#include "rice.hpp"
#include <cassert>
#include <cstdio>
#include <random>

static std::mt19937_64 gen(123);
static Key60 key;

int main() {
    assert(powp(ZETA16, 8) == P60 - 1);
    for (int j = 0; j < 1024; j++) {
        u128 a = (u128(gen()) << 64) | gen();
        assert(reduce60(a) == a % P60);
    }
    fill_key(&key);
    std::vector<i64> a(WIDE), b(WIDE);
    for (auto &x : a)
        x = i64(gen() % 65536) - 32768;
    int8_t c[64];
    unit_poly(Seed{}, 37, c);
    Ring mult;
    for (int i = 0; i < 64; i++) {
        assert(-2 <= c[i] && c[i] <= 2);
        mult.a[i] = residue(c[i]);
    }
    transform(&mult, 0);
    for (int i = 0; i < WIDE; i += 64)
        for (int j = 0; j < 64; j++)
            for (int k = 0; k < 64; k++)
                b[i + ((j + k) % 64)] += a[i + j] * c[k] * (j + k < 64 ? 1 : -1);
    auto x = receipt::apply(key, a.data()), y = receipt::apply(key, b.data());
    for (size_t i = 0; i < x.size(); i++) {
        Ring got{};
        ring_mac(&got, &mult, &x[i]);
        assert(!memcmp(&got, &y[i], sizeof got));
    }
    // Independently contract the first and last image rows in coefficient
    // order, including the identity error block.
    for (int j : {0, 19}) {
        i128 acc[64]{};
        for (int k = 0; k < 64; k++)
            acc[k] = a[WIDE - RANK * 64 + 64 * j + k];
        for (int h = 0; h < L + PAD + SECRET; h++) {
            Ring r = key.v[j][h];
            transform(&r, 1);
            for (int t = 0; t < 64; t++)
                for (int k = 0; k < 64; k++)
                    acc[(t + k) % 64] += i128(a[64 * h + k]) * r.a[t] * (t + k < 64 ? 1 : -1);
        }
        transform(&x[j], 1);
        for (int k = 0; k < 64; k++)
            assert(signed60(acc[k]) == x[j].a[k]);
    }
    std::vector<u8> encoded(WIDE * (RICE + 1) / 8);
    assert(unpack(encoded.data(), encoded.size(), b.data()));
    encoded.push_back(0);
    assert(!unpack(encoded.data(), encoded.size(), b.data()));
    assert(!unpack(encoded.data(), encoded.size() - 2, b.data()));
    puts("PM60 reduction, ring action, aggregate equations and response framing passed");
}
