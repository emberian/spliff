#pragma once
#include "cone.hpp"
#include "field.hpp"
#include "ntt.hpp"
struct Shape {
    const Circuit &c;
    bool mul;
    int h, m, n; // steps, W bits, V bits per column
    Shape(const Circuit &c, bool mul, size_t rows) : c(c), mul(mul) {
        h = ((rows + K * 64 - 1) / (K * 64)) * 64;
        m = (h * c.w + 8191) & ~8191;
        n = (h * int(c.cone.size()) + 127) & ~127;
    }
};
static void transpose(u64 *a) {
    // Transpose a 64x64 bit matrix, low bit and low index first.
    for (int j = 32; j; j /= 2) {
        u64 mask = ~0ull / ((1ull << j) + 1);
        for (int i = 0; i < 64; i = (i + j + 1) & ~j) {
            u64 t = ((a[i] >> j) ^ a[i + j]) & mask;
            a[i] ^= t << j;
            a[i + j] ^= t;
        }
    }
}
static void pack(const Shape &s, const Log &l, u32 *w, u32 *v, bool corrupt = false) {
    const auto &c = s.c;
    int h = s.h / 64;
    int stride = v ? s.m / 64 : h * c.pub;
    int nf = s.mul ? (v ? MFIELDS : 4) : int(IFIELDS);
    u64 *ww = (u64 *)w;
    u64 *vv = (u64 *)v;
    par(K, [&](int j) {
        vector<u64> bits(c.nodes.size());
        bits[1] = ~0ull;
        u64 a[MFIELDS][64];
        for (int k = 0; k < h; k++) {
            for (int i = 0; i < 64; i++) {
                size_t row = (j * h + k) * 64 + i;
                auto src = s.mul ? openM(l, row, v != nullptr, corrupt && row == 0) : openI(l, row);
                for (int f = 0; f < nf; f++)
                    a[f][i] = src[f];
            }
            for (int f = 0; f < nf; f++)
                transpose(a[f]);
            auto out = ww + j * stride + k * (v ? c.w : c.pub);
            if (!v) {
                for (int i = 0; i < c.pub; i++) {
                    auto n = c.nodes[i + 2];
                    out[i] = a[n.x][n.y];
                }
                continue;
            }
            for (size_t i = 2; i < c.nodes.size(); i++) {
                auto n = c.nodes[i];
                u64 val;
                if (n.op == Circuit::Raw)
                    val = a[n.x][n.y];
                else if (n.op == Circuit::Carry) {
                    u64 x = bits[n.x], y = bits[n.y];
                    val = (x & y) | ((x ^ y) & bits[n.z]);
                } else
                    val = bits[n.x] ^ bits[n.y]; // parity of an affine row
                bits[i] = val;
                if (n.w >= 0)
                    out[n.w] = val;
            }
            auto dest = vv + j * (s.n / 64) + k * c.cone.size();
            for (size_t i = 0; i < c.cone.size(); i++)
                dest[i] = bits[c.cone[i]];
        }
    });
}
using Alpha = array<i8, K * T>;
static Alpha sampleAlpha(Hash h) {
    Alpha a;
    u8 buf[8192];
    h.bytes("alpha", 6);
    h.get(buf, sizeof(buf));
    size_t j = 0;
    for (auto &x : a) {
        while (j < sizeof(buf) && buf[j] == 255)
            j++;
        CHECK(j < sizeof(buf));
        x = int(buf[j++]) - 127;
    }
    return a;
}
static void foldCPU(const u32 *w, int m, const Alpha &a, i16 *out) {
    struct Sum {
        i16 x[T];
    };
    vector<Sum> lut(32 * 256);
    for (int i = 0; i < 32; i++)
        for (int b = 1; b < 256; b++)
            for (int j = 0; j < T; j++)
                lut[i * 256 + b].x[j] =
                    lut[i * 256 + (b & (b - 1))].x[j] + a[(i * 8 + __builtin_ctz(b)) * T + j];
    par((m + 4095) / 4096, [&](int p) {
        for (int k = p * 64; k < std::min(m / 64, p * 64 + 64); k++) {
            u64 r[4][64];
            for (int g = 0; g < 4; g++) {
                for (int i = 0; i < 64; i++)
                    r[g][i] = ((const u64 *)w)[(g * 64 + i) * (m / 64) + k];
                transpose(r[g]);
            }
            for (int i = 0; i < 64; i++) {
                int16x8_t u = {}, v = {};
                int t = 0, z = 0;
                for (int j = 0; j < 32; j++) {
                    auto l = lut[j * 256 + u8(r[j / 8][i] >> (8 * (j % 8)))].x;
                    u = vaddq_s16(u, vld1q_s16(l));
                    v = vaddq_s16(v, vld1q_s16(l + 8));
                    t += l[16];
                    z += l[17];
                }
                auto dst = out + (k * 64 + i) * T;
                vst1q_s16(dst, u);
                vst1q_s16(dst + 8, v);
                dst[16] = t;
                dst[17] = z;
            }
        }
    });
}
static void fold(Shared<u32> &w, int m, const Alpha &a, Shared<i16> &out) {
    if (!gpu) {
        foldCPU(w.p, m, a, out.p);
        return;
    }
    Shared<i8> alpha(K * T);
    memcpy(alpha.p, a.data(), a.size());
    Shared<u32> tab(32 * 9 * 256);
    slices(m / 256, 4096, [&](Batch &b, u32 start, u32 count) {
        if (!start)
            b.run("fold_lut", 32, 1, 1, 256, {alpha, tab});
        b.run("fold", count, 1, 1, 256, {w, tab, out}, {u32(m / 32), 0, 0, start * 256});
    });
}
static void gram(Shared<u32> &v, int n, Shared<u32> &out) {
    memset(out.p, 0, out.size());
    if (gpu) {
        slices(528, 32, [&](Batch &b, u32 start, u32 count) {
            b.run("gram", count, 32, 1, 128, {v, out}, {u32(n / 128), 32, 0, start});
        });
    } else
        par(K, [&](int a) {
            for (int b = a; b < K; b++) {
                auto x = (const uint8x16_t *)v.p + a * (n / 128), y = (const uint8x16_t *)v.p + b * (n / 128);
                uint32x4_t sum = {};
                for (int i = 0; i < n / 128;) {
                    uint16x8_t u = {};
                    int end = std::min(n / 128, i + 1024);
                    for (; i < end; i++)
                        u = vpadalq_u8(u, vcntq_u8(vandq_u8(x[i], y[i])));
                    sum = vpadalq_u16(sum, u);
                }
                out[a * K + b] = vaddvq_u32(sum);
            }
        });
    for (int j = 0; j < K; j++)
        for (int i = 0; i < j; i++)
            out[j * K + i] = out[i * K + j];
}
// J1 is shared across disjoint 4096-bit blocks. J2 has independent
// coefficients at every position. Each coefficient is Bernoulli - Bernoulli.
struct Projection {
    int m, blocks, d;
    Shared<u64> nz, neg;
    Shared<int> bias;
    vector<u64> j2;
    Projection(Hash seed, int m)
        : m(m), blocks(m / 4096), d(blocks * 256), nz(256 * 64), neg(256 * 64), bias(256), j2(size_t(d) * 8) {
        seed.bytes("J1", 3);
        seed.get(nz.p, nz.size());
        seed.get(neg.p, neg.size(), nz.size());
        for (int i = 0; i < 256; i++) {
            bias[i] = 0;
            for (int j = i * 64; j < (i + 1) * 64; j++) {
                nz[j] ^= neg[j];
                neg[j] &= nz[j];
                bias[i] += __builtin_popcountll(neg[j]);
            }
        }
        seed.bytes("J2", 3);
        seed.expand(j2.data(), j2.size() * 8);
    }
    template <typename F> void tile(int k, int len, F *b) {
        par(256, [&](int j) {
            auto a = &j2[(j * d + k) / 32];
            for (int i = 0; i < len / 32; i++)
                for (int t = 0; t < 32; t++)
                    b[j * len + 32 * i + t] = int((a[i] >> t) & 1) - int((a[i] >> (32 + t)) & 1);
        });
    }
    void project(Shared<u32> &w, i64 *y) {
        Shared<float> u(size_t(K) * d);
        if (gpu) {
            u32 nt = (d + 4095) / 4096;
            Shared<u64> masks(j2.size());
            memcpy(masks.p, j2.data(), masks.size());
            Shared<float> dense(size_t(d) * 256), partial(size_t(nt) * K * 256);
            slices(K * blocks / 4, 16384, [&](Batch &b, u32 start, u32 count) {
                b.run("project1", 16, count, 1, 128, {w, nz, neg, bias, u}, {0, 0, 0, start});
            });
            {
                Batch b;
                b.run("decode2", d, 1, 1, 256, {masks, dense});
                b.wait();
            }
            slices(nt, 4, [&](Batch &b, u32 start, u32 count) {
                b.run("project2", 8, 8, count, 32, {u, dense, partial}, {u32(d), 0, 0, start});
            });
            std::fill_n(y, K * 256, 0);
            for (u32 t = 0; t < nt; t++)
                for (int i = 0; i < K * 256; i++)
                    y[i] += i64(partial[t * K * 256 + i]);
            return;
        } else
            par(K * blocks, [&](int i) {
                auto a = (const uint8x16_t *)w.p + i * 32;
                for (int r = 0; r < 256; r++) {
                    auto n = (const uint8x16_t *)nz.p + r * 32, h = (const uint8x16_t *)neg.p + r * 32;
                    uint16x8_t acc = {};
                    for (int j = 0; j < 32; j++)
                        acc = vpadalq_u8(acc, vcntq_u8(veorq_u8(vandq_u8(a[j], n[j]), h[j])));
                    u[i * 256 + r] = int(vaddvq_u16(acc)) - bias[r];
                }
            });
        vector<float> b(4096 * 256), r(K * 256);
        std::fill_n(y, K * 256, 0);
        for (int j = 0; j < d; j += 4096) {
            int len = std::min(4096, d - j);
            tile(j, len, b.data());
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, 256, len, 1, u.p + j, d, b.data(), len, 0,
                        r.data(), 256);
            for (int i = 0; i < K * 256; i++)
                y[i] += i64(r[i]);
        }
    }
    // For signed openings the first map no longer fits the FP32 bound.
    // Use exact binary64 tiles for both maps, reduce into i64.
    void signedMap(const i16 *col, i64 *y) {
        vector<double> mask(4096 * 256), left(4096 * 256), u(size_t(T) * d), b(4096 * 256), r(T * 256);
        for (int i = 0; i < 256 * 4096; i++)
            mask[i] = int((nz[i / 64] >> (i % 64)) & 1) - 2 * int((neg[i / 64] >> (i % 64)) & 1);
        for (int i = 0; i < T * blocks; i += 256) {
            int len = std::min(T * blocks - i, 256);
            for (int j = 0; j < len * 4096; j++)
                left[j] = col[i * 4096 + j];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, len, 256, 4096, 1, left.data(), 4096,
                        mask.data(), 4096, 0, u.data() + i * 256, 256);
        }
        std::fill_n(y, T * 256, 0);
        for (int j = 0; j < d; j += 4096) {
            int len = std::min(4096, d - j);
            tile(j, len, b.data());
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, 256, len, 1, u.data() + j, d, b.data(),
                        len, 0, r.data(), 256);
            for (int i = 0; i < T * 256; i++)
                y[i] += i64(r[i]);
        }
    }
};
