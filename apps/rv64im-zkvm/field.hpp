#pragma once
#include "vm.hpp"
// q = 2^61 - 1, u^3=5. The product of two canonical residues fits 122 bits.
constexpr u64 q61 = (1ull << 61) - 1;
static inline u64 red(u128 n) {
    n = (n & q61) + (n >> 61);
    u64 x = (u64(n) & q61) + u64(n >> 61);
    x = (x & q61) + (x >> 61);
    return x >= q61 ? x - q61 : x;
}
static inline u64 plusq(u64 x, u64 y) {
    x += y;
    return x >= q61 ? x - q61 : x;
}
static inline u64 subq(u64 x, u64 y) {
    return x < y ? x + q61 - y : x - y;
}
static inline u64 fromSigned(i128 x) {
    return x < 0 ? subq(0, red(0 - u128(x))) : red(u128(x));
}
struct E {
    u64 a = 0, b = 0, c = 0;
    E operator+(E y) const { return {plusq(a, y.a), plusq(b, y.b), plusq(c, y.c)}; }
    E operator-(E y) const { return {subq(a, y.a), subq(b, y.b), subq(c, y.c)}; }
    E operator*(E y) const {
        u128 A = a, B = b, C = c;
        // Max numerator <11q^2, hence n>>61 can exceed 64 bits.

        return {red(A * y.a + 5 * (B * y.c + C * y.b)), red(A * y.b + B * y.a + 5 * C * y.c),
                red(A * y.c + B * y.b + C * y.a)};
    }
    E times(u64 n) const { return {red(u128(n) * a), red(u128(n) * b), red(u128(n) * c)}; }
    E signedTimes(i64 n) const { return times(fromSigned(n)); }
    bool operator==(const E &) const = default;
    bool valid() const { return a < q61 && b < q61 && c < q61; }
};
static constexpr E one{1};
struct Coins {
    Hash h;
    u64 ix = 0;
    Coins(Hash transcript, const char *tag) : h(transcript) { h.bytes(tag, strlen(tag) + 1); }
    u64 sample() {
        for (;;) {
            u64 x;
            h.get(&x, 8, ix);
            ix += 8;
            x &= q61;
            if (x < q61)
                return x;
        }
    }
    E next() { return {sample(), sample(), sample()}; }
};
static Digest tree(const void *data, size_t n) {
    constexpr size_t chunk = 1 << 18;
    vector<Digest> leaves((n + chunk - 1) / chunk);
    par(leaves.size(), [&](int j) {
        size_t i = j * chunk;
        Hash h("rv/leaf");
        h.bytes((const u8 *)data + i, std::min(n - i, chunk));
        leaves[j] = h.digest();
    });
    Hash root("rv/tree");
    root.put(n);
    root.bytes(leaves.data(), leaves.size() * 32);
    return root.digest();
}
// Random linear compression with separate 32-bit limbs for 64-bit words.
struct Factors {
    E z, g[7];
    explicit Factors(Hash h) {
        Coins r(h,"rv64/cell/v3");
        z=r.next();
        for(auto &v:g) v=r.next();
    }
};
