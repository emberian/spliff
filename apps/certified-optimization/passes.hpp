#pragma once
#include "circuit.hpp"
struct Projection {
    int m, blocks, len;
    Shared<u32> nz{K * 128}, neg{K * 128}, raw{2 * 128 * K}, j2;
    Shared<i32> base{K};
    Shared<float> u, j, striped, partial;
    explicit Projection(int m)
        : m(m), blocks(m / 4096), len(blocks * K), j2(K * len / 16), u(K * len), j(K * len),
          striped(K * len), partial(((len + 4095) / 4096) * K * K) {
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
#ifndef VERIFY_ONLY
    void gpu1(Shared<u32> &w) {
        Batch b;
        b.run("project1", 16, K * blocks / 4, 1, 128, {w, nz, neg, base, u});
        b.wait();
    }
    void gpu2(Shared<i32> &y) {
        Batch b;
        u32 tiles = (len + 4095) / 4096;
        array<u32, 4> cfg = {u32(len), tiles, 0, 0};
        b.run("stripe", K * len / 256, 1, 1, 256, {u, j2, striped, j}, cfg);
        b.run("j2small", 16, 16, tiles, 32, {striped, j, partial}, cfg);
        b.run("project_sum", 256, 1, 1, 256, {partial, y}, cfg);
        b.wait();
    }
    void neon(Shared<u32> &w) {
        par(K, [&](int col) {
            for (int blk = 0; blk < blocks; blk++) {
                auto src = w.p + (col * blocks + blk) * 128;
                for (int r = 0; r < K; r++) {
                    uint8x16_t a = {}, b = {};
                    for (int i = 0; i < 32; i++) {
                        auto pos = r * 128 + i * 4;
                        auto x = veorq_u32(vandq_u32(vld1q_u32(src + i * 4), vld1q_u32(nz.p + pos)),
                                           vld1q_u32(neg.p + pos));
                        auto pc = vcntq_u8(vreinterpretq_u8_u32(x));
                        if (i < 16)
                            a += pc;
                        else
                            b += pc;
                    }
                    u[(col * blocks + blk) * K + r] = int(vaddlvq_u8(a)) + int(vaddlvq_u8(b)) - base[r];
                }
            }
        });
    }
    void accelerate(Shared<i32> &y) {
        par(K, [&](int r) {
            for (int i = r * len; i < (r + 1) * len; i += 32) {
                auto a = j2[i / 16], b = j2[i / 16 + 1];
                for (int k = 0; k < 32; k++)
                    j[i + k] = int((a >> k) & 1) - int((b >> k) & 1);
            }
        });
        std::fill_n(y.p, y.n, 0);
        for (int k = 0; k < len; k += 4096) {
            int tile = std::min(4096, len - k);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, K, tile, 1, u.p + k, len, j.p + k,
                        len, 0, partial.p, K);
            for (int i = 0; i < K * K; i++)
                y[i] += i32(partial[i]);
        }
    }
#endif
};
#ifndef VERIFY_ONLY
static void gram(bool cpu, int m, Shared<u32> &v, Shared<u32> &g) {
    memset(g.p, 0, g.size());
    if (cpu) {
        par(K, [&](int a) {
            for (int b = a; b < K; b++) {
                uint32x4_t acc = {};
                for (int i = 0; i < m / 32; i += 64) {
                    uint8x16_t s = {};
#pragma clang loop unroll(full)
                    for (int k = 0; k < 64; k += 4) {
                        auto x = vandq_u32(vld1q_u32(v.p + a * (m / 32) + i + k),
                                           vld1q_u32(v.p + b * (m / 32) + i + k));
                        s += vcntq_u8(vreinterpretq_u8_u32(x));
                    }
                    acc = vpadalq_u16(acc, vpaddlq_u8(s));
                }
                g[a * K + b] = vaddvq_u32(acc);
            }
        });
    } else {
        Batch b;
        b.run("gram", 528, 12, 1, 128, {v, g}, {u32(m / 128), 12, 0, 0});
        b.wait();
    }
    for (int a = 0; a < K; a++)
        for (int b = 0; b < a; b++)
            g[a * K + b] = g[b * K + a];
}
#endif
struct Fold {
    int m;
    Shared<i8> alpha{K * T};
    Shared<u32> lut{32 * 256 * 9};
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
#ifndef VERIFY_ONLY
    void metal(Shared<u32> &w, Shared<i16> &z, int rows) {
        Batch b;
        b.run("fold_lut", 32, 1, 1, 256, {alpha, lut});
        b.run("fold", rows / 256, 1, 1, 256, {w, lut, z}, {u32(rows / 32), 0, 0, 0});
        b.wait();
    }
#endif
    void cpu(const u32 *w, i16 *z, int rows) const {
        // Byte tables for groups of eight columns. A small transpose
        // converts packed witness words into 8-column indices.
        vector<array<i16, T>> t(32 * 256);
        for (int i = 0; i < 32; i++)
            for (int j = 1; j < 256; j++) {
                auto &l = t[i * 256 + j];
                auto &prev = t[i * 256 + (j & (j - 1))];
                for (int h = 0; h < T; h++)
                    l[h] = prev[h] + alpha[(i * 8 + std::countr_zero(unsigned(j))) * T + h];
            }
        par((rows + 1023) / 1024, [&](int task) {
            int start = task * 1024;
            for (int b = start; b < std::min(rows, start + 1024); b += 32) {
                u8 ix[32][32];
                for (int i = 0; i < 32; i++) {
                    u32 a[8];
                    for (int k = 0; k < 8; k++)
                        a[k] = w[(8 * i + k) * (rows / 32) + b / 32];
                    for (int s = 0; s < 8; s++) {
                        u32 x = 0;
                        for (int k = 0; k < 8; k++)
                            x |= ((a[k] >> s) & 0x01010101) << k;
                        for (int h = 0; h < 4; h++)
                            ix[h * 8 + s][i] = x >> (h * 8);
                    }
                }
                for (int j = 0; j < 32; j++) {
                    int16x8_t a = {}, d = {};
                    int16x4_t e = {};
                    for (int i = 0; i < 32; i++) {
                        auto p = t[256 * i + ix[j][i]].data();
                        a += vld1q_s16(p);
                        d += vld1q_s16(p + 8);
                        e += vld1_s16(p + 14);
                    }
                    auto p = z + (b + j) * T;
                    vst1q_s16(p, a);
                    vst1q_s16(p + 8, d);
                    vst1_s16(p + 14, e);
                }
            }
        });
    }
};
