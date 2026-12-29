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
static Shoup shoup(u32 x, u32 p) { return {x, u32((u64(x) << 32) / p)}; }
struct NTT {
    u32 p, root;
    Shoup z[256];
#ifdef SPLIFF_Q36
    Shoup inv[256];
#endif
    NTT(u32 p) : p(p) {
        for (u32 g = 2;; g++) {
            root = power(g, (p - 1) / 512, p);
            if (power(root, 256, p) == p - 1)
                break;
        }
        for (unsigned i = 0; i < 256; i++)
            z[i] = shoup(power(root, rev8(i), p), p);
#ifdef SPLIFF_Q36
        inv[0] = shoup(p - (p - 1) / 256, p);
        for (int i = 1; i < 256; i++)
            inv[i] = shoup(power(z[i].w, p - 2, p), p);
#endif
    }
#ifdef SPLIFF_Q36
    // Inverse butterflies visit the same tree in reverse. Shoup
    // multiplication accepts the unreduced difference in [0, 2p).
    void inverse(u32 *x) const {
        auto mul = [&](u32 a, Shoup b) {
            u32 q = (u64(a) * b.s) >> 32;
            u32 v = a * b.w - q * p;
            return std::min(v, v - p);
        };
        int k = 255;
        for (int d = 1; d < 256; d *= 2)
            for (int b = 256 - 2 * d; b >= 0; b -= 2 * d) {
                Shoup w = inv[k--];
                for (int j = b; j < b + d; j++) {
                    u32 a = x[j], t = x[j + d];
                    x[j] = std::min(a + t, a + t - p);
                    x[j + d] = mul(a + p - t, w);
                }
            }
        for (int i = 0; i < 256; i++)
            x[i] = mul(x[i], inv[0]);
    }
#endif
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
    Shared<Shoup> key, tw{512};
    Shared<u32> compressed;
    Shared<u32> lut{2 * 32 * 1024};
    explicit Key(u32 m)
        : rings(m / 256),
#if !defined(ARITY) || defined(SPLIFF_Q36)
          coeff(size_t(2) * Rank * m),
#endif
          freq(size_t(2) * Rank * m), key(size_t(2) * Rank * m), compressed(size_t(2) * Rank * m) {
        CHECK(m % 256 == 0 && rings % 32 == 0);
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
            Hash h(PC_WIRE_PREFIX "/B4/coeff/v1");
            h.put(k);
            u32 a[Row + 32];
            int j = 0;
            for (u64 seek = 0; j < Row; seek += sizeof(a)) {
                h.get(a, sizeof(a), seek);
                for (u32 x : a) {
                    x &= 0x7fffffff;
                    if (x >= p)
                        continue;
                    size_t ix = size_t(k) * Row + j;
#if !defined(ARITY) || defined(SPLIFF_Q36)
                    coeff[ix] = x;
#endif
                    freq[ix] = x;
                    if (++j == Row)
                        break;
                }
            }
            for (int row = 0; row < Rank; row++) {
                auto x = freq.data() + size_t(k) * Row + row * 256;
                n[i].ntt(x);
                for (int f = 0; f < 256; f++) {
                    size_t ix = ((i * 32 + f / 8) * size_t(rings) + r) * (8 * Rank) + f % 8 * Rank + row;
                    auto twiddle = shoup(x[f], p);
                    key[ix] = twiddle;
                    compressed[ix] = twiddle.s;
                }
            }
        });
    }
};
