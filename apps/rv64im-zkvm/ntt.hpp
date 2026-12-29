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
extern "C" void rust_folded(void *, const i16 *, u32 *);
// Sample in frequency coordinates (the NTT is bijective). The ring index
// is independent of the length, so every job uses a prefix of one key.
struct Key {
    u32 rings;
    void *rust = nullptr;
    Shared<Shoup> key, tw;
    Shared<u32> lut;
    explicit Key(u32 m, bool metal) : rings(m / 256), key(metal ? 8 * m : 1), tw(512), lut(2 * 32 * 1024) {
        CHECK(rings % 32 == 0);
        if (metal)
            for (int i = 0; i < 2; i++) {
                NTT n(P[i]);
                std::copy_n(n.z, 256, tw.p + i * 256);
                for (unsigned f = 0; f < 32; f++) {
                    u32 p = P[i], y = power(n.root, 8 + __builtin_bitreverse8(f) * 2, p), a = 1;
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
        vector<u32> freq(metal ? 0 : 8 * m);
        par(2 * rings, [&](u32 k) {
            u32 i = k / rings, r = k % rings, p = P[i];
            Hash h("rv/B4-frequency/v1");
            h.put(i);
            h.put(r);
            u32 a[1056];
            h.get(a, sizeof(a));
            int b = 0;
            for (int j = 0; j < 1024; j++) {
                u32 x;
                do {
                    CHECK(b < 1056);
                    x = a[b++] & 0x7fffffff;
                } while (x >= p);
                if (metal) {
                    int f = j % 256;
                    key[((i * 32 + f / 8) * rings + r) * 32 + f % 8 * 4 + j / 256] = shoup(x, p);
                } else
                    freq[k * 1024 + j] = x;
            }
        });
        if (!metal)
            rust = init_key(rings, freq.data());
    }
    ~Key() {
        if (rust)
            drop_key(rust);
    }
    void commit(Shared<u32> &w, Shared<u32> &c) {
        if (rust) {
            rust_commit(rust, w.p, c.p);
            return;
        }
        u32 chunk = 256, tiles = (rings + chunk - 1) / chunk;
        Shared<u32> wt(rings * 8 * K), part(size_t(2048) * K * tiles);
        array<u32, 4> cfg = {rings, chunk, tiles, 0};
        {
            Batch b;
            b.run("swizzle", rings / 32, 32, 1, 256, {w, wt}, cfg);
            b.wait();
        }
        slices(tiles, 6, [&](Batch &b, u32 start, u32 count) {
            b.run("commit8", 32, 2, count, 256, {wt, key, lut, tw, part}, {rings, chunk, tiles, start});
        });
        Batch b;
        b.run("combine", 2048, 1, 1, 256, {part, c}, cfg);
        b.wait();
    }
};
