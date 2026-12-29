#pragma once
#include "circuit.hpp"
#ifdef ARITY
struct Projection {
    // Per row two independent bit planes. Their difference is Bin1.
#ifdef VERIFIER_ONLY
    // Expand one projection row per worker, immediately before contraction.
    Hash key{"spliff/private/bin1"};
    Shared<u32> raw{0};
    void expand(const Hash &seed) { key = seed; }
#else
    Shared<u32> raw{R * H / 16};
    void expand(const Hash &seed) { seed.expand(raw.p, raw.size()); }
#endif
};
#else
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
#endif
struct Fold {
    int m;
    Shared<i8> alpha{K * T};
    explicit Fold(int m) : m(m) {}
    void sample(const Hash &h) {
        u8 x[4096];
        int n = 0;
        for (u64 seek = 0;; seek += sizeof(x)) {
            h.get(x, sizeof(x), seek);
            for (auto a : x)
                if (a != 255) {
                    alpha[n++] = int(a) - 127;
                    if (n == K * T)
                        return;
                }
        }
    }
    void cpu(const u32 *w, Folded *z, size_t rows, size_t stride = 0) const;
};
