#pragma once
#include "common.hpp"
extern "C" void *init_key(size_t, const u32 *);
extern "C" void drop_key(void *);
extern "C" void rust_commit(void *, const u32 *, u32 *);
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
    vector<u32> coeff, freq;
    void *rust = nullptr;
    Shared<Shoup> key, tw{512};
    Shared<u32> compressed;
    Shared<u32> lut{2 * 32 * 1024};
    explicit Key(u32 m) : rings(m / 256), coeff(8 * m), freq(8 * m), key(8 * m), compressed(8 * m) {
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
                coeff[k * 1024 + j] = freq[k * 1024 + j] = x;
            }
            for (int j = 0; j < 4; j++) {
                auto x = &freq[k * 1024 + j * 256];
                n[i].ntt(x);
                for (int f = 0; f < 256; f++) {
                    u32 ix = ((i * 32 + f / 8) * rings + r) * 32 + f % 8 * 4 + j;
                    key[ix] = shoup(x[f], p);
                    compressed[ix] = key[ix].s;
                }
            }
        });
#ifndef VERIFY_ONLY
        rust = init_key(rings, freq.data());
#endif
    }
#ifndef VERIFY_ONLY
    ~Key() { drop_key(rust); }
#endif
};
#ifndef VERIFY_ONLY
struct Commit {
    Key &k;
    Shared<u32> wt, part;
    Commit(Key &k) : k(k), wt(k.rings * 8 * K), part(2048 * K * ((k.rings + 31) / 32)) {}
    void run(Shared<u32> &w, Shared<u32> &c, u32 chunk = 128, const char *name = "compact8") {
        u32 r = k.rings, tiles = (r + chunk - 1) / chunk;
        CHECK(chunk >= 32 && chunk % 8 == 0);
        array<u32, 4> cfg = {r, chunk, tiles, 0};
        Batch b;
        b.run("swizzle", r / 32, 32, 1, 256, {w, wt}, cfg);
        Buf buf = !strcmp(name, "compact8") ? k.compressed.b : k.key.b;
        b.run(name, 32, 2, tiles, 256, {wt, buf, k.lut, k.tw, part}, cfg);
        b.run("combine", 2048, 1, 1, 256, {part, c}, cfg);
        b.wait();
    }
};

#endif
