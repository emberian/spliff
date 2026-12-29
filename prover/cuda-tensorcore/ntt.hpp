#pragma once
#include "common.hpp"
static u32 power(u64 a, u32 e, u32 p) {
    u64 x = 1;
    while (e) {
        if (e & 1)
            x = x * a % p;
        a = a * a % p;
        e >>= 1;
    }
    return x;
}
struct Shoup {
    u32 w, s;
};
static Shoup shoup(u32 x, u32 p) {
    return {x, u32((u64(x) << 32) / p)};
}
struct NTT {
    u32 p, root;
    Shoup z[256];
    NTT(u32 p) : p(p) {
        for (u32 g = 2;; g++) {
            root = power(g, (p - 1) / 512, p);
            if (power(root, 256, p) == p - 1)
                break;
        }
        for (unsigned i = 0; i < 256; i++)
            z[i] = shoup(power(root, rev8(i), p), p);
    }
    void ntt(u32 *x) const {
        int k = 1;
        for (int d = 128; d; d /= 2)
            for (int b = 0; b < 256; b += 2 * d) {
                u32 w = z[k++].w;
                for (int j = b; j < b + d; j++) {
                    u32 a = x[j], t = u64(w) * x[j + d] % p;
                    x[j] = a + t >= p ? a + t - p : a + t;
                    x[j + d] = a >= t ? a - t : a + p - t;
                }
            }
    }
};
struct Key {
    u32 rings;
    NTT n[2] = {P[0], P[1]};
    vector<u32> coeff, freq;

    Shared<Shoup> tw{512};
    Shared<u32> compressed;
    Shared<u32> lut{2 * 32 * 1024};
    static void sampleCoefficients(u32 k, u32 p, u32 *out) {
        Hash h(PC_WIRE_PREFIX "/B4/coeff/v1");
        h.put(k);
        u32 a[PrimeWidth + 32];
        h.get(a, sizeof(a));
        int b = 0;
        for (int j = 0; j < PrimeWidth; j++) {
            u32 x;
            do {
                CHECK(b < PrimeWidth + 32);
                x = a[b++] & 0x7fffffff;
            } while (x >= p);
            out[j] = x;
        }
    }
    explicit Key(u32 m) : rings(m / 256), coeff(2 * Rank * m), freq(2 * Rank * m), compressed(2 * Rank * m) {
        CHECK(rings % 32 == 0);
        for (int i = 0; i < 2; i++) {
            std::copy_n(n[i].z, 256, tw.p + i * 256);
            // x^(8) = psi^(8*(1+2*rev5(f))) at the leaves of this subtree.
            for (unsigned f = 0; f < 32; f++) {
                u32 p = P[i], y = power(n[i].root, 8 + rev8(f) * 2, p), a = 1;
                for (int h = 0; h < 32; h++) {
                    auto row = lut.p + (i * 32 + f) * 1024 + h % 4 * 256;
                    if (h < 4)
                        std::fill_n(row, 256, 0);
                    for (int b = 0; b < 256; b++)
                        if (b & (1 << (h / 4)))
                            row[b] = (row[b] + a) % p;
                    a = u64(a) * y % p;
                }
            }
        }
        par(2 * rings, [&](u32 k) {
            u32 i = k / rings, r = k % rings, p = P[i];
            sampleCoefficients(k, p, &coeff[k * PrimeWidth]);
            std::copy_n(&coeff[k * PrimeWidth], PrimeWidth, &freq[k * PrimeWidth]);
            for (int j = 0; j < Rank; j++) {
                auto x = &freq[k * PrimeWidth + j * 256];
                n[i].ntt(x);
                for (int f = 0; f < 256; f++) {
                    u32 ix = ((i * 32 + f / 8) * rings + r) * (8 * Rank) + f % 8 * Rank + j;
                    compressed[ix] = shoup(x[f], p).s;
                }
            }
        });
    }
};
