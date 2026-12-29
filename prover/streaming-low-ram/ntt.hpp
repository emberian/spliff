// Scalar transform from ../ablation/ntt.hpp.
#pragma once
#include "core.hpp"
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
            z[i] = shoup(power(root, __builtin_bitreverse8(i), p), p);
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
// The second prime starts after all rings, not after this tile.
struct RingKey {
    NTT n[2] = {P[0], P[1]};
    void frequencies(u32 *out, int prime, int ring, int total) const {
        Hash h(PC_WIRE_PREFIX "/B4/coeff/v1");
        h.put(u32(prime * total + ring));
        u32 tmp[1056];
        h.get(tmp, sizeof tmp);
        int j = 0;
        for (int k = 0; k < 1024; k++) {
            u32 x;
            do {
                CHECK(j < 1056);
                x = tmp[j++] & 0x7fffffff;
            } while (x >= P[prime]);
            out[k] = x;
        }
        for (int j = 0; j < 4; ++j)
            n[prime].ntt(out + 256 * j);
    }
};

struct Commit : RingKey {
    static constexpr int R = Tile / 256;
    Shared<Shoup> tw{512};
    Shared<u32> compressed{8 * Tile}, wt{8 * Tile}, lut{2 * 32 * 1024};
    Commit() {
        for (int i = 0; i < 2; i++) {
            std::copy_n(n[i].z, 256, tw.p + i * 256);
            // x^(8) = psi^(8*(1+2*rev5(f))) at the leaves of this subtree.
            for (unsigned f = 0; f < 32; f++) {
                u32 p = P[i], y = power(n[i].root, 8 + __builtin_bitreverse8(f) * 2, p), a = 1;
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
    }
    void update(int row, int height, Shared<u32> &w, Shared<u32> &v, Proof &p) {
        par(2 * R, [&](int k) {
            int i = k / R, r = k % R;
            u32 a[1024];
            frequencies(a, i, row / 256 + r, height / 256);
            for (int h = 0; h < 4; h++)
                for (int f = 0; f < 256; f++) {
                    int ix = ((i * 32 + f / 8) * R + r) * 32 + f % 8 * 4 + h;
                    compressed[ix] = shoup(a[256 * h + f], P[i]).s;
                }
        });
        @autoreleasepool {
            Batch b;
            b.run("swizzle", R / 32, 32, 1, 256, {w, wt}, {R, R, 1, 0});
            b.run("compact8", 32, 2, 1, 256, {wt, compressed, lut, tw, p.c}, {R, R, 1, 0});
            b.run("gram", 528, 1, 1, 128, {v, p.g}, {Tile / 128, 1, 0, 0});
            b.wait();
            sampleMemory();
        }
    }
};
