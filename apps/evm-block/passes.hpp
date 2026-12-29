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
    void encodeGpu1(Batch &b, Shared<u32> &w) {
        b.run("project1", 16, K * blocks / 4, 1, 128, {w, nz, neg, base, u});
    }
    void encodeGpu2(Batch &b, Shared<i32> &y) {
        u32 tiles = (len + 4095) / 4096;
        array<u32, 4> cfg = {u32(len), tiles, 0, 0};
        b.run("stripe", K * len / 256, 1, 1, 256, {u, j2, striped, j}, cfg);
        b.run("j2small", 16, 16, tiles, 32, {striped, j, partial}, cfg);
        b.run("project_sum", 256, 1, 1, 256, {partial, y}, cfg);
    }
    void gpu1(Shared<u32> &w) {
        Batch b;
        encodeGpu1(b, w);
        b.wait();
    }
    void gpu2(Shared<i32> &y) {
        Batch b;
        encodeGpu2(b, y);
        b.wait();
    }
    // Apple AMX (`Accelerate` cblas_sgemm) exact FP32 4096-tile collapse for J2!
    void amx2(Shared<i32> &y) {
        // u from project1 is laid out as u[(col * blocks + blk) * K + r] (shape len x K),
        // transpose to u_row[r * len + (col * blocks + blk)] (shape K x len) while unpacking j2!
        par(K, [&](int r) {
            float *uRow = striped.p + r * len;
            for (int idx = 0; idx < len; idx++)
                uRow[idx] = u[idx * K + r];
            float *jRow = j.p + r * len;
            for (int i = 0; i < len; i += 32) {
                int pos = (r * len + i) / 16;
                u32 a = j2[pos], b = j2[pos + 1];
                for (int k = 0; k < 32; k++)
                    jRow[i + k] = float(int((a >> k) & 1) - int((b >> k) & 1));
            }
        });
        std::fill_n(y.p, y.n, 0);
        // The first pass stores U[c, block, row]. Flattening the last two axes
        // gives K rows of length len. The second pass computes U times J2ᵀ.
        for (int k = 0; k < len; k += 4096) {
            int tile = std::min(4096, len - k);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, K, tile, 1.0f, u.p + k, len,
                        j.p + k, len, 0.0f, partial.p, K);
            for (int i = 0; i < K * K; i++)
                y[i] += i32(partial[i]);
        }
    }
    void amx2Fast(Shared<i32> &y) {
        // Unpack j2 into j (K x len floats) in parallel across 12 cores using NEON, then Apple AMX sgemm!
        par(K, [&](int r) {
            float *jRow = j.p + r * len;
            const u32 *src = j2.p + (r * len) / 16;
            for (int i = 0; i < len; i += 32) {
                u32 a = src[i / 16], b = src[i / 16 + 1];
                for (int k = 0; k < 32; k++)
                    jRow[i + k] = float(int((a >> k) & 1) - int((b >> k) & 1));
            }
        });
        std::fill_n(y.p, y.n, 0);
        for (int k = 0; k < len; k += 4096) {
            int tile = std::min(4096, len - k);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, K, tile, 1.0f, u.p + k, len,
                        j.p + k, len, 0.0f, partial.p, K);
            for (int i = 0; i < K * K; i++)
                y[i] += i32(partial[i]);
        }
    }
};

// 12-core ARM64 NEON 4x4 register-tiled upper-triangular popcount Gram!
// Computes G = V^T V (256 x 256) on CPU concurrently while Metal 4 GPU computes B4 compact8!
// 64x4 = 256: 64 row blocks of 4 columns, upper triangle has 64 * 65 / 2 = 2,080 tiles of 4x4!
// Each tile loads 4+4 = 8 vectors (vs 32 loads for 16 scalar pairs = 4x memory bandwidth reduction!)
static void gramNeonTiled(int m, const u32 *vp, u32 *gp) {
    memset(gp, 0, K * K * sizeof(u32));
    constexpr int NB = K / 4; // 64 blocks of 4
    constexpr int nTiles = NB * (NB + 1) / 2; // 2080 tiles
    const int words = m / 32; // u32 words per column (65536 for m=2^21, 4096 for m=2^17)
    par(nTiles, [&](int tid) {
        // Map tid -> upper-triangular (bi, bj) with 0 <= bi <= bj < 64
        int bi = 0, rem = tid;
        while (rem >= NB - bi) {
            rem -= NB - bi;
            bi++;
        }
        int bj = bi + rem;
        const u32 *A0 = vp + (bi * 4 + 0) * words;
        const u32 *A1 = vp + (bi * 4 + 1) * words;
        const u32 *A2 = vp + (bi * 4 + 2) * words;
        const u32 *A3 = vp + (bi * 4 + 3) * words;
        const u32 *B0 = vp + (bj * 4 + 0) * words;
        const u32 *B1 = vp + (bj * 4 + 1) * words;
        const u32 *B2 = vp + (bj * 4 + 2) * words;
        const u32 *B3 = vp + (bj * 4 + 3) * words;
        uint32x4_t acc[4][4] = {};
        // Accumulate 64 words in each chunk.
        for (int i = 0; i < words; i += 64) {
            uint8x16_t s00 = {}, s01 = {}, s02 = {}, s03 = {};
            uint8x16_t s10 = {}, s11 = {}, s12 = {}, s13 = {};
            uint8x16_t s20 = {}, s21 = {}, s22 = {}, s23 = {};
            uint8x16_t s30 = {}, s31 = {}, s32 = {}, s33 = {};
            // Sixteen vectors contribute at most 128 bits per byte lane.
            // Widen before adding pairs of lanes.
            for (int k = 0; k < 64; k += 4) {
                uint8x16_t a0 = vreinterpretq_u8_u32(vld1q_u32(A0 + i + k));
                uint8x16_t a1 = vreinterpretq_u8_u32(vld1q_u32(A1 + i + k));
                uint8x16_t a2 = vreinterpretq_u8_u32(vld1q_u32(A2 + i + k));
                uint8x16_t a3 = vreinterpretq_u8_u32(vld1q_u32(A3 + i + k));
                uint8x16_t b0 = vreinterpretq_u8_u32(vld1q_u32(B0 + i + k));
                uint8x16_t b1 = vreinterpretq_u8_u32(vld1q_u32(B1 + i + k));
                uint8x16_t b2 = vreinterpretq_u8_u32(vld1q_u32(B2 + i + k));
                uint8x16_t b3 = vreinterpretq_u8_u32(vld1q_u32(B3 + i + k));
                s00 = vaddq_u8(s00, vcntq_u8(vandq_u8(a0, b0)));
                s01 = vaddq_u8(s01, vcntq_u8(vandq_u8(a0, b1)));
                s02 = vaddq_u8(s02, vcntq_u8(vandq_u8(a0, b2)));
                s03 = vaddq_u8(s03, vcntq_u8(vandq_u8(a0, b3)));
                s10 = vaddq_u8(s10, vcntq_u8(vandq_u8(a1, b0)));
                s11 = vaddq_u8(s11, vcntq_u8(vandq_u8(a1, b1)));
                s12 = vaddq_u8(s12, vcntq_u8(vandq_u8(a1, b2)));
                s13 = vaddq_u8(s13, vcntq_u8(vandq_u8(a1, b3)));
                s20 = vaddq_u8(s20, vcntq_u8(vandq_u8(a2, b0)));
                s21 = vaddq_u8(s21, vcntq_u8(vandq_u8(a2, b1)));
                s22 = vaddq_u8(s22, vcntq_u8(vandq_u8(a2, b2)));
                s23 = vaddq_u8(s23, vcntq_u8(vandq_u8(a2, b3)));
                s30 = vaddq_u8(s30, vcntq_u8(vandq_u8(a3, b0)));
                s31 = vaddq_u8(s31, vcntq_u8(vandq_u8(a3, b1)));
                s32 = vaddq_u8(s32, vcntq_u8(vandq_u8(a3, b2)));
                s33 = vaddq_u8(s33, vcntq_u8(vandq_u8(a3, b3)));
            }
            acc[0][0] = vpadalq_u16(acc[0][0], vpaddlq_u8(s00));
            acc[0][1] = vpadalq_u16(acc[0][1], vpaddlq_u8(s01));
            acc[0][2] = vpadalq_u16(acc[0][2], vpaddlq_u8(s02));
            acc[0][3] = vpadalq_u16(acc[0][3], vpaddlq_u8(s03));
            acc[1][0] = vpadalq_u16(acc[1][0], vpaddlq_u8(s10));
            acc[1][1] = vpadalq_u16(acc[1][1], vpaddlq_u8(s11));
            acc[1][2] = vpadalq_u16(acc[1][2], vpaddlq_u8(s12));
            acc[1][3] = vpadalq_u16(acc[1][3], vpaddlq_u8(s13));
            acc[2][0] = vpadalq_u16(acc[2][0], vpaddlq_u8(s20));
            acc[2][1] = vpadalq_u16(acc[2][1], vpaddlq_u8(s21));
            acc[2][2] = vpadalq_u16(acc[2][2], vpaddlq_u8(s22));
            acc[2][3] = vpadalq_u16(acc[2][3], vpaddlq_u8(s23));
            acc[3][0] = vpadalq_u16(acc[3][0], vpaddlq_u8(s30));
            acc[3][1] = vpadalq_u16(acc[3][1], vpaddlq_u8(s31));
            acc[3][2] = vpadalq_u16(acc[3][2], vpaddlq_u8(s32));
            acc[3][3] = vpadalq_u16(acc[3][3], vpaddlq_u8(s33));
        }
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) {
                int gr = bi * 4 + r, gc = bj * 4 + c;
                if (gr <= gc) {
                    u32 val = vaddvq_u32(acc[r][c]);
                    gp[gr * K + gc] = val;
                    gp[gc * K + gr] = val;
                }
            }
    });
}

static void gram(bool cpu, int m, Shared<u32> &v, Shared<u32> &g) {
    if (cpu) {
        gramNeonTiled(m, v.p, g.p);
        return;
    }
    memset(g.p, 0, g.size());
    Batch b;
    b.run("gram", 528, 12, 1, 128, {v, g}, {u32(m / 128), 12, 0, 0});
    b.wait();
    for (int a = 0; a < K; a++)
        for (int b = 0; b < a; b++)
            g[a * K + b] = g[b * K + a];
}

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
    void encodeMetal(Batch &b, Shared<u32> &w, Shared<i16> &z, bool buildLut = true) {
        if (buildLut)
            b.run("fold_lut", 32, 1, 1, 256, {alpha, lut});
        b.run("fold", m / 256, 1, 1, 256, {w, lut, z}, {u32(m / 32), 0, 0, 0});
    }
    void metal(Shared<u32> &w, Shared<i16> &z) {
        Batch b;
        encodeMetal(b, w, z, true);
        b.wait();
    }
    void metalBoth(Shared<u32> &w, Shared<i16> &zw, Shared<u32> &v, Shared<i16> &zv) {
        // Compute fold_lut ONCE for alpha, then fold both W and V in a single Metal command buffer!
        Batch b;
        b.run("fold_lut", 32, 1, 1, 256, {alpha, lut});
        b.run("fold", m / 256, 1, 1, 256, {w, lut, zw}, {u32(m / 32), 0, 0, 0});
        b.run("fold", m / 256, 1, 1, 256, {v, lut, zv}, {u32(m / 32), 0, 0, 0});
        b.wait();
    }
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
