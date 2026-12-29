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
struct Key {
    u32 rings;
    NTT n[2] = {P[0], P[1]};
    vector<u32> freq;
    vector<Shoup> factors;

    Shared<Shoup> tw{512};
    Shared<u32> compressed;
    Shared<u32> lut{2 * 32 * 1024};
    explicit Key(u32 m, bool prover = true)
        : rings(m / 256), freq(8 * m), factors(gpu || !prover ? 0 : 8 * m), compressed(gpu ? 8 * m : 1) {
        CHECK(rings % 32 == 0);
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
        par(2 * rings, [&](u32 k) {
            u32 i = k / rings, r = k % rings, p = P[i];
            Hash h(PC_WIRE_PREFIX "/B4/coeff/v1");
            h.put(k);
            u32 a[1056];
            h.get(a, sizeof(a));
            int b = 0;
            for (int j = 0; j < 1024; j++) {
                u32 x;
                do {
                    CHECK(b < 1056);
                    x = a[b++] & 0x7fffffff;
                } while (x >= p);
                freq[k * 1024 + j] = x;
            }
            for (int j = 0; j < 4; j++) {
                auto x = &freq[k * 1024 + j * 256];
                n[i].ntt(x);
                for (int f = 0; f < 256; f++) {
                    u32 ix = ((i * 32 + f / 8) * rings + r) * 32 + f % 8 * 4 + j;

                    if (gpu)
                        compressed[ix] = shoup(x[f], p).s;
                    else if (prover)
                        factors[k * 1024 + j * 256 + f] = shoup(x[f], p);
                }
            }
        });
    }
};
struct Commit {
    Key &k;
    Shared<u32> wt, part;
    Commit(Key &k) : k(k), wt(k.rings * 8 * K), part(2048 * K * ((k.rings + 127) / 128)) {}
    void run(Shared<u32> &w, Shared<u32> &c) {
        u32 chunk = 128, r = k.rings, tiles = (r + chunk - 1) / chunk;
        CHECK(chunk >= 32 && chunk % 8 == 0);
        array<u32, 4> cfg = {r, chunk, tiles, 0};
        {
            Batch b;
            b.run("swizzle", r / 32, 32, 1, 256, {w, wt}, cfg);
            b.wait();
        }
        slices(tiles, 16, [&](Batch &b, u32 start, u32 count) {
            b.run("compact8", 32, 2, count, 256, {wt, k.compressed, k.lut, k.tw, part},
                  {r, chunk, tiles, start});
        });
        Batch b;
        b.run("combine", 2048, 1, 1, 256, {part, c}, cfg);
        b.wait();
    }
};
// Four independent CPU columns per vector. Compute all 8 transform levels
// from the input bits. The checker separately uses scalar modular NTTs.
using V4 = uint32x4_t;
static inline V4 red4(V4 a, u32 p) {
    return vminq_u32(a, a - p);
}
static inline V4 mul4(V4 x, Shoup t, u32 p) {
    auto lo = vmull_n_u32(vget_low_u32(x), t.s);
    auto hi = vmull_high_n_u32(x, t.s);
    V4 q = vuzp2q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
    return red4(x * t.w - q * p, p);
}
[[maybe_unused]] static void cpuCommit(const Key &key, const u32 *w, u32 *out) {
    par(K / 4 * 2, [&](int task) {
        unsigned col = 4 * (task / 2), i = task % 2;
        u32 p = P[i];
        V4 acc[1024] = {};
        for (unsigned b = 0; b < key.rings; b++) {
            V4 x[256];
            for (int h = 0; h < 8; h++) {
                V4 a;
                for (int j = 0; j < 4; j++)
                    a[j] = w[((col + j) * key.rings + b) * 8 + h];
                for (int j = 0; j < 32; j++) {
                    x[32 * h + j] = a & 1;
                    a >>= 1;
                }
            }
            int k = 1;
            for (int d = 128; d; d /= 2)
                for (int j = 0; j < 256; j += 2 * d) {
                    Shoup t = key.n[i].z[k++];
                    for (int h = j; h < j + d; h++) {
                        auto a = red4(x[h], p), v = mul4(x[h + d], t, p);
                        x[h] = a + v;
                        x[h + d] = a + p - v;
                    }
                }
            auto a = key.factors.data() + (i * key.rings + b) * 1024;
            for (int j = 0; j < 1024; j++)
                acc[j] = red4(acc[j] + mul4(x[j % 256], a[j], p), p);
        }
        for (int j = 0; j < 1024; j++)
            for (int h = 0; h < 4; h++)
                out[(col + h) * 2048 + i * 1024 + j] = acc[j][h];
    });
}
