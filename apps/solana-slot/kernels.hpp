#pragma once
#include "cone.hpp"
#include "field.hpp"
#include "ntt.hpp"
struct Shape {
    const Circuit &c;
    Tbl tag;
    int woff = 0, voff = 0;
    int h, m, n; // steps, W bits, V bits per column
    Shape(const Circuit &c, Tbl tag, size_t rows) : c(c), tag(tag) {
        h = ((rows + K * 64 - 1) / (K * 64)) * 64;
        m = h * c.w;
        n = h * int(c.cone.size());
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
extern void (*const evaluator[])(const u64 (*)[64], u64 *, u64 *);
static void pack(const Shape &s, const vector<Row> &l, u32 *w, u32 *v, bool corrupt = false, int M = 0,
                 int N = 0) {
    const auto &c = s.c;
    int h = s.h / 64;
    int stride = v ? M / 64 : h * c.pub;
    int nf = s.tag == MulDiv64 ? (v ? MFIELDS : 6) : 6;
    u64 *ww = (u64 *)w;
    u64 *vv = (u64 *)v;
    par(K, [&](int j) {
        u64 a[MFIELDS][64];
        for (int k = 0; k < h; k++) {
            for (int i = 0; i < 64; i++) {
                size_t row = (j * h + k) * 64 + i;
                auto &r = l[row < l.size() ? row : 0];
                if (s.tag == MulDiv64) {
                    auto src = openRow(s.tag, r, v != nullptr, corrupt && row == 0);
                    for (int f = 0; f < nf; f++)
                        a[f][i] = src[f];
                } else {
                    for (int f = 0; f < nf; f++)
                        a[f][i] = r[f];
                }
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
            auto dest = vv + j * (N / 64) + k * c.cone.size();
            evaluator[s.tag](a, out, dest);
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

struct Slab {
    array<Circuit, TableCount> dag;
    vector<Shape> shapes;
    int m = 0, n = 0, used = 0;
    // Allocation profile in blocks of 64 rows per column. This fixes
    // capacities only. The statement, event counts and contents come from
    // the new slot, and the verifier constructs the shape from its walk.
    static constexpr int capacity[TableCount] = {136, 36, 15, 9, 15, 45, 10, 3, 1, 6, 1,
                                                 1,   1,  1,  4, 1,  9,  1,  0, 0, 1};
    Slab(const Tables *t) {
        for (int q = 0; q < TableCount; q++) {
            auto tag = Tbl(q);
            size_t count = t ? t->rows[q].size() : capacity[q] * K * 64;
            if (!count)
                continue;
            dag[q] = makeCircuit(tag);
            Shape &s = shapes.emplace_back(dag[q], tag, count);
            s.woff = m;
            s.voff = n;
            require(s.m > 0 && s.m <= (1 << 25) - m && s.n > 0 && s.n <= (1 << 26) - n, "slab capacity");
            m += s.m;
            n += s.n;
        }
        used = m;
        m = (m + 8191) & ~8191;
        n = (n + 255) & ~255;
    }
    void validate(const Tables &t) const {
        for (int q = 0; q < TableCount; q++)
            require((dag[q].w == 0) == t.rows[q].empty(), "table shape changed");
        for (auto &s : shapes)
            require(s.h == int((t.rows[s.tag].size() + 16383) / 16384) * 64, "slab shape changed");
    }
    void bind(const Tables &t, Hash &h) const {
        h.put(m);
        h.put(n);
        for (auto &s : shapes) {
            auto &c = s.c;
            h.put(s.tag);
            h.put(u64(t.rows[s.tag].size()));
            h.put(s.h);
            h.put(s.m);
            h.put(s.n);
            h.put(tree(c.nodes.data(), c.nodes.size() * sizeof(Circuit::Node)));
            h.put(tree(c.cone.data(), c.cone.size() * sizeof(int)));
        }
    }
    void fill(const Tables &t, u32 *w, u32 *v, bool corrupt) const {
        int end = 0;
        for (auto &s : shapes) {
            pack(s, t.rows[s.tag], w + s.woff / 32, v + s.voff / 32, corrupt && s.tag == MulDiv64, m, n);
            end = s.voff + s.n;
        }
        for (int k = 0; k < K; k++) {
            memset(w + (size_t(k) * m + used) / 32, 0, (m - used) / 8);
            memset(v + (size_t(k) * n + end) / 32, 0, (n - end) / 8);
        }
    }
};
static void gramCPU(Shared<u32> &v, int n, Shared<u32> &out) {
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
    Shared<u64> nz{256 * 64}, neg{256 * 64}, j2;
    Shared<int> bias{K}, ys;
    Shared<i16> u16s;
    Shared<float> partial;
    explicit Projection(int m, bool prover)
        : m(m), blocks(m / 4096), d(blocks * 256), j2(size_t(d) * 8), ys(K * K),
          u16s(gpu && prover ? size_t(K) * d : 1),
          partial(gpu && prover ? size_t((d + 4095) / 4096) * K * K : 1) {}
    void seed1(Hash seed) {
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
    }
    void seed2(Hash seed) {
        seed.bytes("J1", 3);
        seed.bytes("J2", 3);
        seed.expand(j2.p, j2.size());
    }
    template <typename F> void tile(int k, int len, F *b) {
        par(256, [&](int j) {
            auto a = &j2[(j * d + k) / 32];
            for (int i = 0; i < len / 32; i++)
                for (int t = 0; t < 32; t++)
                    b[j * len + 32 * i + t] = int((a[i] >> t) & 1) - int((a[i] >> (32 + t)) & 1);
        });
    }
    void gpu1(Batch &b, Shared<u32> &w) {
        b.run("project1", 16, K * blocks / 4, 1, 128, {w, nz, neg, bias, u16s});
    }
    void gpu2(Batch &b) {
        u32 tiles = (d + 4095) / 4096;
        array<u32, 4> cfg = {u32(d), tiles, 0, 0};
        b.run("j2packed", 16, 8, tiles, 32, {u16s, j2, partial}, cfg);
        b.run("project_sum", 256, 1, 1, 256, {partial, ys}, cfg);
    }
    void project(Shared<u32> &w, i64 *y) {
        Shared<float> u(size_t(K) * d);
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
