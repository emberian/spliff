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
    Shared<Shoup> tw{512};
    Shared<u32> compressed;
    Shared<u32> lut{2 * 32 * 1024};
    explicit Key(u32 m) : rings(m / 256), freq(8 * m), compressed(8 * m) {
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
                    compressed[ix] = shoup(x[f], p).s;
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
        Batch b;
        b.run("swizzle", r / 32, 32, 1, 256, {w, wt}, cfg);
        b.run("compact8", 32, 2, tiles, 256, {wt, k.compressed, k.lut, k.tw, part}, cfg);
        b.run("combine", 2048, 1, 1, 256, {part, c}, cfg);
        b.wait();
    }
    // CPU compact8. Each vector spans four columns. The same Shoup quotients
    // as on Metal are decoded once per ring, subtree and column tile.
    using V = uint32x4_t;
    static inline V red(V x, V p) { return vminq_u32(x, x - p); }
    static inline V mul(V x, Shoup a, V p) {
        auto l = vmull_n_u32(vget_low_u32(x), a.s);
        auto h = vmull_high_n_u32(x, a.s);
        V hi = vuzp2q_u32(vreinterpretq_u32_u64(l), vreinterpretq_u32_u64(h));
        return red(vmlsq_u32(vmulq_n_u32(x, a.w), hi, p), p);
    }
    void cpu(Shared<u32> &w, Shared<u32> &c) {
        const int rings = k.rings;
        par(K / 4, [&](int j) {
            for (int b = 0; b < rings; ++b) {
                V x[8];
                for (int i = 0; i < 8; ++i)
                    for (int h = 0; h < 4; ++h)
                        x[i][h] = w[((4 * j + h) * rings + b) * 8 + i];
                for (int i = 0; i < 8; ++i) {
                    V a = {};
                    for (int h = 0; h < 8; ++h)
                        a |= (x[h] & vdupq_n_u32(0x01010101u)) << h;
                    vst1q_u32(wt.p + (b * 8 + i) * K + 4 * j, a);
                    for (auto &e : x)
                        e >>= 1;
                }
            }
        });
        constexpr int tile = 32;
        par(64 * (K / tile), [&](int id) {
            int f = id % 32, i = (id / 32) % 2, start = (id / 64) * tile;
            u32 mod = P[i];
            V p = vdupq_n_u32(mod);
            auto l = k.lut.p + (i * 32 + f) * 1024;
            V acc[tile / 4][8][4] = {};
            for (int b = 0; b < rings; ++b) {
                Shoup a[8][4];
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < 4; ++h) {
                        u32 s = k.compressed[((i * 32 + f) * rings + b) * 32 + 4 * j + h];
                        a[j][h] = {u32((u64(s) * mod) >> 32) + u32(s != 0), s};
                    }
                for (int t = 0; t < tile / 4; ++t) {
                    V v[8];
                    for (int j = 0; j < 8; ++j) {
                        auto ix = (u8 *)(wt.p + (b * 8 + j) * K + start + 4 * t);
                        V x, y, z, d;
                        for (int e = 0; e < 4; ++e) {
                            x[e] = l[ix[e * 4]];
                            y[e] = l[256 + ix[e * 4 + 1]];
                            z[e] = l[512 + ix[e * 4 + 2]];
                            d[e] = l[768 + ix[e * 4 + 3]];
                        }
                        v[j] = red(x + y, p) + red(z + d, p);
                    }
                    for (int len = 4; len; len /= 2)
                        for (int j = 0; j < 8; j += 2 * len) {
                            Shoup tw = k.n[i].z[(256 + f * 8 + j) / (2 * len)];
                            for (int s = j; s < j + len; ++s) {
                                V x = red(v[s], p), y = mul(v[s + len], tw, p);
                                v[s] = x + y;
                                v[s + len] = x + p - y;
                            }
                        }
                    for (int j = 0; j < 8; ++j)
                        for (int h = 0; h < 4; ++h)
                            acc[t][j][h] = red(acc[t][j][h] + mul(v[j], a[j][h], p), p);
                }
            }
            for (int t = 0; t < tile / 4; ++t)
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < 4; ++h)
                        for (int e = 0; e < 4; ++e)
                            c[(start + 4 * t + e) * 2048 + i * 1024 + h * 256 + f * 8 + j] =
                                acc[t][j][h][e];
        });
    }
};
