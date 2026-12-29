#pragma once
#include "circuit.hpp"
struct Projection {
    int m, blocks, len;
    Shared<u32> nz{K * 128}, neg{K * 128}, raw{2 * 128 * K}, j2;
    Shared<i32> base{K};
    Shared<i16> u;
    explicit Projection(int m) : m(m), blocks(m / 4096), len(blocks * K), j2(K * len / 16), u(K * len) {
        CHECK(m % 4096 == 0);
    }
    void expand(const Hash &h) {
        h.get(raw.p, raw.size());
        par(K, [&](int r) {
            int cnt = 0;
            for (int i = r * 128; i < (r + 1) * 128; i++) {
                u32 x = raw[i * 2], y = raw[i * 2 + 1];
                nz[i] = x ^ y;
                neg[i] = y & ~x;
                cnt += std::popcount(neg[i]);
            }
            base[r] = cnt;
        });
        Hash h2 = h;
        h2.put(2u);
        h2.expand(j2.p, j2.size());
    }
};
struct Fold {
    int m;
    Shared<i8> alpha{K * T};
    explicit Fold(int m) : m(m) {}
    void sample(const Hash &h) {
        u8 x[8192];
        h.get(x, sizeof(x));
        int n = 0;
        for (auto a : x)
            if (a != 255) {
                alpha[n++] = int(a) - 127;
                if (n == K * T)
                    return;
            }
        CHECK(false);
    }
    void cpu(const u32 *w, i16 *z, int rows) const;
};
