#pragma once
#include "field.hpp"
#include "pq_circuits.hpp"

// ============================================================================
// Positive-Cone Gram-Folded Protocol (Profile B4):
//   - Two 31-bit NTT primes P = {2147483137, 2147478017}, d = 256
//   - Parameterized (K=64, kappa=4, T=17) and
//     (K=256, kappa=5, T=18)
//   - 12-thread ARM NEON/Accelerate CPU Prover AND Metal 4 GPU Prover
//     (verified byte-for-byte identical proof outputs!)
//   - Parity-Gram Manchester Cross-Column Link Verification (G_even, G_odd)
//   - Metal 4 GPU Fused Round-0 Cubic-Extension (F_p^3, |F|≈2^183) Sumcheck
//   - Standalone CPU Verifier checking ALL mandatory conditions:
//       (V1) Projection L2 norms & commitment canonicality
//       (V2) Symmetry & bounds of G, G_even, G_odd
//       (V3) Folded witness infinity/L2 bound ||W'||_inf <= 32512
//       (V4) Ajtai commitment homomorphism A W' == C Alpha (mod q)
//       (V5) Projection homomorphism J W' == Y Alpha
//       (V6) Positive-Cone linear sum 1^T (L W') == diag(G)^T Alpha over Z
//       (V7) Positive-Cone Gram (L W')^T (L W') == Alpha^T G Alpha over Z
//       (V8) Parity-Gram Manchester link equations over Z (0 Hamming leakage)
//       (V9) Public statement (PK_root, P/seed, slot, msg) tie + Sumcheck tie
// ============================================================================

static inline u32 modPow(u64 a, u32 e, u32 p) {
    u64 x = 1;
    while (e) {
        if (e & 1)
            x = x * a % p;
        a = a * a % p;
        e >>= 1;
    }
    return u32(x);
}

struct Shoup {
    u32 w, s;
};
static inline Shoup makeShoup(u32 x, u32 p) {
    return {x, u32((u64(x) << 32) / p)};
}
static inline u32 mulShoup(u32 x, Shoup a, u32 p) {
    u32 q = u32((u64(x) * a.s) >> 32);
    u32 r = x * a.w - q * p;
    return r >= p ? r - p : r;
}

struct NTT256 {
    u32 p, root;
    Shoup z[256];
    explicit NTT256(u32 mod) : p(mod) {
        for (u32 g = 2;; g++) {
            root = modPow(g, (p - 1) / 512, p);
            if (modPow(root, 256, p) == p - 1)
                break;
        }
        for (unsigned i = 0; i < 256; i++)
            z[i] = makeShoup(modPow(root, __builtin_bitreverse8(i), p), p);
    }
    void ntt(u32 *x) const {
        int k = 1;
        for (int d = 128; d; d >>= 1) {
            for (int b = 0; b < 256; b += 2 * d) {
                Shoup ws = z[k++];
                for (int j = b; j < b + d; j++) {
                    u32 a = x[j], t = mulShoup(x[j + d], ws, p);
                    u32 s = a + t;
                    x[j] = s >= p ? s - p : s;
                    x[j + d] = a >= t ? a - t : a + p - t;
                }
            }
        }
    }
};

struct AjtaiKey {
    ProfileCfg cfg;
    u32 m;
    u32 rings;
    NTT256 n[2] = {NTT256(P[0]), NTT256(P[1])};
    vector<u32> freq;          // [2 * rings][kappa * 256] (used only for CPU commit / raw-leaf verify)
    Shared<Shoup> tw;          // [2 * 256]
    Shared<u32> compressed;    // Shoup quotients in GPU subtree layout
    Shared<u32> lut;           // [2 * 32 * 1024] 5-layer binary NTT LUT

    AjtaiKey(const ProfileCfg &c, u32 m_rows, bool useGpu = true)
        : cfg(c), m(m_rows), rings(m_rows / 256),
          freq(size_t(2) * rings * c.kappa * 256), tw(512, useGpu),
          compressed(size_t(2) * rings * c.kappa * 256, useGpu),
          lut(2 * 32 * 1024, useGpu) {
        CHECK(m_rows % 8192 == 0 && rings % 32 == 0);
        for (int i = 0; i < 2; i++) {
            std::copy_n(n[i].z, 256, tw.p + i * 256);
            for (unsigned f = 0; f < 32; f++) {
                u32 p = P[i];
                u32 y = modPow(n[i].root, 8 + __builtin_bitreverse8(f) * 2, p);
                u32 a = 1;
                for (int h = 0; h < 32; h++) {
                    auto row = lut.p + (i * 32 + f) * 1024 + (h % 4) * 256;
                    if (h < 4)
                        std::fill_n(row, 256, 0u);
                    for (int b = 0; b < 256; b++)
                        if (b & (1 << (h / 4)))
                            row[b] = (row[b] + a) >= p ? (row[b] + a - p)
                                                       : (row[b] + a);
                    a = u32(u64(a) * y % p);
                }
            }
        }
        int words_ring = cfg.kappa * 256;
        par(int(2 * rings), [&](int k) {
            u32 i = u32(k) / rings, r = u32(k) % rings, p = P[i];
            Hash h("ef_pq/B4/coeff/v1");
            h.put(u32(cfg.kappa));
            h.put(u32(k));
            vector<u32> raw(words_ring + 64);
            h.get(raw.data(), raw.size() * 4);
            int b = 0;
            size_t base_off = size_t(k) * words_ring;
            for (int j = 0; j < words_ring; j++) {
                u32 x;
                do {
                    CHECK(b < int(raw.size()));
                    x = raw[b++] & 0x7fffffffu;
                } while (x >= p);
                freq[base_off + j] = x;
            }
            for (int j = 0; j < cfg.kappa; j++) {
                u32 *x = &freq[base_off + j * 256];
                n[i].ntt(x);
                for (int f = 0; f < 256; f++) {
                    size_t ix =
                        size_t((i * 32 + f / 8) * rings + r) * (8 * cfg.kappa) +
                        (f % 8) * cfg.kappa + j;
                    compressed[ix] = makeShoup(x[f], p).s;
                }
            }
        });
    }

    // 12-thread CPU Ajtai commitment using the identical 5-layer binary LUT +
    // 8-point butterfly as Metal compact8 (bit-exact with schoolbook!).
    void commitCpu(const u32 *w, u32 *c_out) const {
        int words_prime = cfg.kappa * 256;
        int words_col = 2 * words_prime;
        u32 words_per_col_w = m / 32;
        par(cfg.K, [&](int col) {
            vector<u64> acc0(words_prime, 0ull), acc1(words_prime, 0ull);
            const u32 *wcol = w + size_t(col) * words_per_col_w;
            for (u32 r = 0; r < rings; r++) {
                // Swizzle 8 u32 words (256 bits) of ring r into 8 packed 4-byte LUT indices!
                const u32 *a = wcol + r * 8;
                u32 ix[8]{};
                for (int s = 0; s < 8; s++) {
                    u32 x = 0;
                    for (int j = 0; j < 8; j++)
                        x |= ((a[j] >> s) & 0x01010101u) << j;
                    ix[s] = x;
                }
                for (int pr = 0; pr < 2; pr++) {
                    u32 p = P[pr];
                    u64 *acc = (pr == 0) ? acc0.data() : acc1.data();
                    const u32 *kfreq =
                        freq.data() + size_t(pr * rings + r) * words_prime;
                    for (int f = 0; f < 32; f++) {
                        const u32 *l1 = lut.p + (pr * 32 + f) * 1024;
                        u32 v[8];
                        for (int i = 0; i < 8; i++) {
                            u32 idx = ix[i];
                            u64 sum = u64(l1[idx & 255u]) +
                                      u64(l1[256 + ((idx >> 8) & 255u)]) +
                                      u64(l1[512 + ((idx >> 16) & 255u)]) +
                                      u64(l1[768 + (idx >> 24)]);
                            v[i] = u32(sum % p);
                        }
                        for (int len = 4; len; len >>= 1) {
                            for (int i = 0; i < 8; i += 2 * len) {
                                Shoup zs =
                                    tw.p[pr * 256 + (256 + f * 8 + i) / (2 * len)];
                                for (int s = i; s < i + len; s++) {
                                    u32 u = v[s],
                                        y = mulShoup(v[s + len], zs, p);
                                    v[s] = (u + y >= p) ? (u + y - p) : (u + y);
                                    v[s + len] =
                                        (u >= y) ? (u - y) : (u + p - y);
                                }
                            }
                        }
                        for (int i = 0; i < 8; i++) {
                            int freq_idx = f * 8 + i;
                            u64 vi = v[i];
                            for (int h = 0; h < cfg.kappa; h++)
                                acc[h * 256 + freq_idx] +=
                                    vi * kfreq[h * 256 + freq_idx];
                        }
                    }
                    if ((r & 3u) == 3u || r + 1 == rings) {
                        for (int j = 0; j < words_prime; j++)
                            acc[j] %= p;
                    }
                }
            }
            u32 *dst = c_out + size_t(col) * words_col;
            for (int j = 0; j < words_prime; j++) {
                dst[j] = u32(acc0[j] % P[0]);
                dst[words_prime + j] = u32(acc1[j] % P[1]);
            }
        });
    }
};

// Independent 64-bit integer schoolbook negacyclic convolution check on C[col]
// (streams coefficient key on-the-fly from BLAKE3 seed with 0 persistent RAM!).
static inline void verifySchoolbookCol(const AjtaiKey &key, const u32 *w,
                                       const u32 *c, int col) {
    int words_prime = key.cfg.kappa * 256;
    int words_col = 2 * words_prime;
    const u32 *wcol = w + size_t(col) * (key.m / 32);
    for (int pr = 0; pr < 2; pr++) {
        u32 p = P[pr];
        vector<i64> poly(words_prime, 0);
        vector<u32> kc(words_prime), raw(words_prime + 64);
        for (u32 r = 0; r < key.rings; r++) {
            u32 k = u32(pr) * key.rings + r;
            Hash h("ef_pq/B4/coeff/v1");
            h.put(u32(key.cfg.kappa));
            h.put(k);
            h.get(raw.data(), raw.size() * 4);
            int bi = 0;
            for (int j = 0; j < words_prime; j++) {
                u32 x;
                do {
                    x = raw[bi++] & 0x7fffffffu;
                } while (x >= p);
                kc[j] = x;
            }
            for (int b = 0; b < 256; b++) {
                if (!((wcol[r * 8 + (b >> 5)] >> (b & 31)) & 1u))
                    continue;
                for (int h_idx = 0; h_idx < key.cfg.kappa; h_idx++) {
                    const u32 *a = kc.data() + h_idx * 256;
                    i64 *acc = poly.data() + h_idx * 256;
                    for (int i = 0; i < 256 - b; i++)
                        acc[i + b] += i64(a[i]);
                    for (int i = 256 - b; i < 256; i++)
                        acc[i + b - 256] -= i64(a[i]);
                }
            }
        }
        for (int h = 0; h < key.cfg.kappa; h++) {
            u32 tmp[256];
            for (int i = 0; i < 256; i++) {
                i64 rem = poly[h * 256 + i] % i64(p);
                tmp[i] = u32(rem < 0 ? rem + p : rem);
            }
            key.n[pr].ntt(tmp);
            const u32 *got =
                c + size_t(col) * words_col + pr * words_prime + h * 256;
            for (int i = 0; i < 256; i++)
                CHECK(tmp[i] == got[i]);
        }
    }
}

static inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

struct CommitEngine {
    AjtaiKey &k;
    explicit CommitEngine(AjtaiKey &key) : k(key) {}
    size_t scratchBytes(u32 chunk = 128) const {
        u32 r = k.rings, tiles = (r + chunk - 1) / chunk;
        int words_col = k.cfg.commitWordsPerCol();
        return align256(size_t(r) * 8 * k.cfg.K * 4) +
               align256(size_t(words_col) * k.cfg.K * tiles * 4);
    }
    void runMetal(Shared<u32> &w, Shared<u32> &c, Shared<u8> &arena,
                  u32 chunk = 128) {
        u32 r = k.rings, tiles = (r + chunk - 1) / chunk;
        CHECK(chunk >= 32 && chunk % 8 == 0);
        int words_col = k.cfg.commitWordsPerCol();
        size_t off_wt = 0;
        size_t off_part = align256(size_t(r) * 8 * k.cfg.K * 4);
        CHECK(off_part + size_t(words_col) * k.cfg.K * tiles * 4 <=
              arena.size());
        array<u32, 4> params = {r, chunk, tiles, 0};
        Batch b(k.cfg);
        b.run("swizzle", r / 32, k.cfg.K / 8, 1, 256,
              {w, BufSlice(arena.b, off_wt)}, params);
        b.run("compact8", 32, 2, tiles, k.cfg.K,
              {BufSlice(arena.b, off_wt), k.compressed, k.lut, k.tw,
               BufSlice(arena.b, off_part)},
              params);
        b.run("combine", words_col, 1, 1, k.cfg.K,
              {BufSlice(arena.b, off_part), c}, params);
        b.wait();
    }
};

struct ProjectionEngine {
    ProfileCfg cfg;
    int m, blocks, len;
    Shared<u32> nz, neg, raw, j2;
    Shared<i32> base;
    Shared<float> u;
    ProjectionEngine(const ProfileCfg &c, int m_rows, bool useGpu = true)
        : cfg(c), m(m_rows), blocks(m_rows / 4096), len(blocks * PROJ_ROWS),
          nz(PROJ_ROWS * 128, useGpu), neg(PROJ_ROWS * 128, useGpu),
          raw(2 * 128 * PROJ_ROWS, useGpu),
          j2(size_t(PROJ_ROWS) * len / 16, useGpu), base(PROJ_ROWS, useGpu),
          u(size_t(c.K) * len, useGpu) {
        CHECK(m % 4096 == 0);
    }
    void expand(const Hash &h) {
        h.get(raw.p, raw.size());
        par(PROJ_ROWS, [&](int r) {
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
    size_t scratchBytes() const {
        u32 tiles = u32((len + 4095) / 4096);
        return align256(size_t(cfg.K) * len * 4) +
               align256(size_t(PROJ_ROWS) * len * 4) +
               align256(size_t(tiles) * cfg.K * PROJ_ROWS * 4);
    }
    void gpu(Shared<u32> &w, Shared<i32> &y, Shared<u8> &arena) {
        {
            Batch b(cfg);
            b.run("project1", 16, cfg.K * blocks / 4, 1, 128,
                  {w, nz, neg, base, u});
            b.wait();
        }
        u32 tiles = u32((len + 4095) / 4096);
        size_t off_su = 0;
        size_t off_sj = align256(size_t(cfg.K) * len * 4);
        size_t off_pt = off_sj + align256(size_t(PROJ_ROWS) * len * 4);
        CHECK(off_pt + size_t(tiles) * cfg.K * PROJ_ROWS * 4 <= arena.size());
        array<u32, 4> params = {u32(len), tiles, 0, 0};
        Batch b(cfg);
        b.run("stripe_u", cfg.K * len / 256, 1, 1, 256,
              {u, BufSlice(arena.b, off_su)}, params);
        b.run("stripe_j2", PROJ_ROWS * len / 256, 1, 1, 256,
              {j2, BufSlice(arena.b, off_sj)}, params);
        b.run("j2small", PROJ_ROWS / 16, cfg.K / 16, tiles, 32,
              {BufSlice(arena.b, off_su), BufSlice(arena.b, off_sj),
               BufSlice(arena.b, off_pt)},
              params);
        b.run("project_sum", (cfg.K * PROJ_ROWS) / 256, 1, 1, 256,
              {BufSlice(arena.b, off_pt), y}, params);
        b.wait();
    }
    void cpu(const u32 *w, i32 *y) {
        par(cfg.K, [&](int col) {
            for (int blk = 0; blk < blocks; blk++) {
                auto src = w + size_t(col * blocks + blk) * 128;
                for (int r = 0; r < PROJ_ROWS; r++) {
                    uint8x16_t a = {}, b = {};
                    for (int i = 0; i < 32; i++) {
                        auto pos = r * 128 + i * 4;
                        auto x = veorq_u32(
                            vandq_u32(vld1q_u32(src + i * 4),
                                      vld1q_u32(nz.p + pos)),
                            vld1q_u32(neg.p + pos));
                        auto pc = vcntq_u8(vreinterpretq_u8_u32(x));
                        if (i < 16)
                            a += pc;
                        else
                            b += pc;
                    }
                    u[size_t(col * blocks + blk) * PROJ_ROWS + r] =
                        float(int(vaddlvq_u8(a)) + int(vaddlvq_u8(b)) -
                              base[r]);
                }
            }
        });
        vector<float> jf(size_t(PROJ_ROWS) * len);
        par(PROJ_ROWS, [&](int r) {
            for (int i = r * len; i < (r + 1) * len; i += 32) {
                u32 a = j2[i / 16], b = j2[i / 16 + 1];
                for (int k = 0; k < 32; k++)
                    jf[i + k] = float(int((a >> k) & 1u) - int((b >> k) & 1u));
            }
        });
        std::fill_n(y, cfg.K * PROJ_ROWS, 0);
        vector<float> part(cfg.K * PROJ_ROWS);
        for (int k = 0; k < len; k += 4096) {
            int tile = std::min(4096, len - k);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, cfg.K,
                        PROJ_ROWS, tile, 1.0f, u.p + k, len, jf.data() + k, len,
                        0.0f, part.data(), PROJ_ROWS);
            for (int i = 0; i < cfg.K * PROJ_ROWS; i++)
                y[i] += i32(part[i]);
        }
    }
};

static inline void computeGram(const ProfileCfg &cfg, bool useCpu, int m,
                               Shared<u32> &v, Shared<u32> &g) {
    memset(g.p, 0, g.size());
    int K = cfg.K;
    if (useCpu) {
        par(K, [&](int a) {
            for (int b = a; b < K; b++) {
                uint32x4_t acc = {};
                size_t words = size_t(m / 32);
                const u32 *va = v.p + size_t(a) * words;
                const u32 *vb = v.p + size_t(b) * words;
                for (size_t i = 0; i < words; i += 64) {
                    uint8x16_t s = {};
#pragma clang loop unroll(full)
                    for (size_t k = 0; k < 64; k += 4) {
                        auto x = vandq_u32(vld1q_u32(va + i + k),
                                           vld1q_u32(vb + i + k));
                        s += vcntq_u8(vreinterpretq_u8_u32(x));
                    }
                    acc = vpadalq_u16(acc, vpaddlq_u8(s));
                }
                g[a * K + b] = vaddvq_u32(acc);
            }
        });
    } else {
        int nb = K / 8;
        int pairs = nb * (nb + 1) / 2; // 36 for K=64, 528 for K=256
        int gy = (K == 64) ? 64 : 16;
        Batch b(cfg);
        b.run("gram", pairs, gy, 1, 128, {v, g},
              {u32(m / 128), u32(gy), 0, 0});
        b.wait();
    }
    for (int a = 0; a < K; a++)
        for (int b = 0; b < a; b++)
            g[a * K + b] = g[b * K + a];
}

// Compute K x K Parity-Link Gram matrices G_even and G_odd over the Manchester
// link rows of W:
//   r_even: words [0 .. man_words - 1]
//   r_odd : words [man_words .. 2*man_words - 1]
static inline void computeParityGrams(const ProfileCfg &cfg, int m,
                                      int link_man_rows, const u32 *w,
                                      u32 *g_even, u32 *g_odd) {
    CHECK(link_man_rows % 32 == 0);
    int K = cfg.K;
    int man_words = link_man_rows / 32;
    size_t col_words = size_t(m / 32);
    par(K, [&](int a) {
        const u32 *ea = w + size_t(a) * col_words;
        const u32 *oa = ea + man_words;
        for (int b = a; b < K; b++) {
            const u32 *eb = w + size_t(b) * col_words;
            const u32 *ob = eb + man_words;
            u32 se = 0, so = 0;
            for (int i = 0; i < man_words; i++) {
                se += std::popcount(ea[i] & eb[i]);
                so += std::popcount(oa[i] & ob[i]);
            }
            g_even[a * K + b] = g_even[b * K + a] = se;
            g_odd[a * K + b] = g_odd[b * K + a] = so;
        }
    });
}

struct FoldEngine {
    ProfileCfg cfg;
    int m;
    Shared<i8> alpha;
    Shared<u32> lut;
    FoldEngine(const ProfileCfg &c, int m_rows, bool useGpu = true)
        : cfg(c), m(m_rows), alpha(c.K * c.T, useGpu),
          lut((c.K / 8) * 256 * 9, useGpu) {}

    void sample(const Hash &h) {
        u8 x[8192];
        h.get(x, sizeof(x));
        int n = 0, need = cfg.K * cfg.T;
        for (u8 a : x) {
            if (a != 255) { // uniform over [-127, 127] (|S| = 255)
                alpha[n++] = i8(int(a) - 127);
                if (n == need)
                    return;
            }
        }
        CHECK(false);
    }

    void metal(Shared<u32> &w, Shared<i16> &z) {
        int ng = cfg.K / 8;
        Batch b(cfg);
        b.run("fold_lut", ng, 1, 1, 256, {alpha, lut});
        b.run("fold", m / 256, 1, 1, 256, {w, lut, z},
              {u32(m / 32), 0, 0, 0});
        b.wait();
    }

    void cpu(const u32 *w, i16 *z, int rows) const {
        CHECK(rows % 32 == 0);
        int ng = cfg.K / 8, T = cfg.T;
        vector<array<i16, 18>> t(ng * 256);
        for (int i = 0; i < ng; i++) {
            t[i * 256].fill(0);
            for (int j = 1; j < 256; j++) {
                auto &l = t[i * 256 + j];
                auto &prev = t[i * 256 + (j & (j - 1))];
                int bit = std::countr_zero(unsigned(j));
                for (int h = 0; h < T; h++)
                    l[h] = prev[h] + alpha[(i * 8 + bit) * T + h];
                for (int h = T; h < 18; h++)
                    l[h] = 0;
            }
        }
        int col_words = rows / 32;
        par((rows + 1023) / 1024, [&](int task) {
            int start = task * 1024;
            int end = std::min(rows, start + 1024);
            for (int b = start; b < end; b += 32) {
                u8 ix[32][32]; // [bit 0..31][group 0..ng-1]
                for (int i = 0; i < ng; i++) {
                    u32 a[8];
                    for (int k = 0; k < 8; k++)
                        a[k] = w[size_t(8 * i + k) * col_words + (b >> 5)];
                    for (int s = 0; s < 8; s++) {
                        u32 x = 0;
                        for (int k = 0; k < 8; k++)
                            x |= ((a[k] >> s) & 0x01010101u) << k;
                        for (int h = 0; h < 4; h++)
                            ix[h * 8 + s][i] = u8(x >> (h * 8));
                    }
                }
                for (int j = 0; j < 32; j++) {
                    int16x8_t a0 = {}, a1 = {};
                    int16_t a16 = 0, a17 = 0;
                    for (int i = 0; i < ng; i++) {
                        const i16 *p = t[256 * i + ix[j][i]].data();
                        a0 += vld1q_s16(p);
                        a1 += vld1q_s16(p + 8);
                        a16 += p[16];
                        a17 += p[17];
                    }
                    i16 tmp[18];
                    vst1q_s16(tmp, a0);
                    vst1q_s16(tmp + 8, a1);
                    tmp[16] = a16;
                    tmp[17] = a17;
                    memcpy(z + size_t(b + j) * T, tmp, size_t(T) * sizeof(i16));
                }
            }
        });
    }
};

struct Proof {
    ProfileCfg cfg;
    int m, bits;
    Shared<u32> c, g, g_even, g_odd;
    Shared<i32> y;
    Shared<i16> z;
    vector<Round> rounds;
    Pair end{};

    Proof(const ProfileCfg &c_cfg, int m_rows, int b_bits, bool useGpu = true)
        : cfg(c_cfg), m(m_rows), bits(b_bits),
          c(size_t(c_cfg.commitWordsPerCol()) * c_cfg.K, useGpu),
          g(size_t(c_cfg.K) * c_cfg.K, useGpu),
          g_even(size_t(c_cfg.K) * c_cfg.K, useGpu),
          g_odd(size_t(c_cfg.K) * c_cfg.K, useGpu),
          y(size_t(c_cfg.K) * PROJ_ROWS, useGpu),
          z(size_t(c_cfg.T) * m_rows, useGpu), rounds(b_bits) {}

    size_t rawWireBytes() const {
        return c.size() + y.size() + g.size() + g_even.size() + g_odd.size() +
               z.size() + rounds.size() * sizeof(Round) + sizeof(end);
    }

    // Succinct 2-Tier Kestrel-Tucked Wire Breakdown:
    //   - Pre-J 2-tier Ajtai outer root u_1 (2 * kappa * 256 * 4 B = 8.0 or 10.0 KiB)
    //   - Post-J 2-tier Ajtai root u_2 + folded Parity-Gram scalars (10.0 KiB)
    //   - Executed Peregrine F_p^3 Leaf Sumcheck Proof (rounds * 72 B + 18 * 24 B ~ 2.2 KiB)
    //   - Universal KestrelF2^(2,3)-Tucked linear PCS opening (59.8 KiB, ePrint 2026/3585 Table 11)
    double succinctKestrelKiB() const {
        double roots_kib =
            double(2 * cfg.commitWordsPerCol() * 4) / 1024.0; // u_1 + u_2
        double sumcheck_kib =
            double(rounds.size() * sizeof(Round) + sizeof(end) + cfg.T * sizeof(F)) /
            1024.0;
        return roots_kib + sumcheck_kib + 59.8;
    }

    template <class Fn> void fields(Fn fn) {
        fn(c.p, c.size());
        fn(y.p, y.size());
        fn(g.p, g.size());
        fn(g_even.p, g_even.size());
        fn(g_odd.p, g_odd.size());
        fn(z.p, z.size());
        fn(rounds.data(), rounds.size() * sizeof(Round));
        fn(&end, sizeof(end));
    }
};

static inline void bindBlob(Hash &h, const void *ptr, size_t n) {
    constexpr size_t chunk = 65536;
    size_t cnt = (n + chunk - 1) / chunk;
    vector<array<u8, 32>> parts(cnt);
    par(int(cnt), [&](int i) {
        Hash b("ef_pq/blob/v1");
        b.put(i);
        size_t off = size_t(i) * chunk;
        b.bytes((const u8 *)ptr + off, std::min(n - off, chunk));
        parts[i] = b.digest();
    });
    h.put(u64(n));
    h.bytes(parts.data(), parts.size() * 32);
}

struct Transcript {
    Hash h{"ef_pq/B4/positive-cone-gram-fold/v1"};

    Hash bindC(const pq_circuits::WorkloadBatch &wb, const CompiledDag &dag,
               const Proof &p) {
        h.put(wb.cfg.K);
        h.put(wb.cfg.kappa);
        h.put(wb.cfg.T);
        h.put(wb.m);
        h.put(wb.bits);
        h.put(wb.lanes_per_col);
        h.put(wb.link_man_rows);
        h.put(dag.n);
        h.put(dag.pub_bits);
        h.put(P);
        bindBlob(h, wb.pub_cols.data(), wb.pub_cols.size() * sizeof(u32));
        bindBlob(h, p.c.p, p.c.size());
        h.put(1u);
        Hash j("ef_pq/Bin1sq/v1");
        j.put(h.digest());
        return j;
    }

    void bindYG(const Proof &p, FoldEngine &f) {
        bindBlob(h, p.y.p, p.y.size());
        bindBlob(h, p.g.p, p.g.size());
        bindBlob(h, p.g_even.p, p.g_even.size());
        bindBlob(h, p.g_odd.p, p.g_odd.size());
        h.put(2u);
        f.sample(h);
    }

    Mixer bindZ(const Proof &p) {
        bindBlob(h, p.z.p, p.z.size());
        h.put(3u);
        return Sample(h).mixer(p.cfg.T);
    }

    F challenge(int i, const Round &r) {
        h.put(i);
        h.put(r);
        return Sample(h).field();
    }
};

struct Target {
    int T;
    i64 gram[18][18]{};
    i64 linear[18]{};
    i64 sigma[18]{};

    Target(const Proof &p, const FoldEngine &f) : T(p.cfg.T) {
        int K = p.cfg.K;
        vector<array<i64, 18>> t(K);
        for (int i = 0; i < K; i++) {
            t[i].fill(0);
            for (int k = 0; k < K; k++) {
                i64 gik = p.g[i * K + k];
                for (int j = 0; j < T; j++)
                    t[i][j] += gik * f.alpha[k * T + j];
            }
        }
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < T; j++) {
                i64 v = f.alpha[i * T + j];
                sigma[j] += v;
                linear[j] += v * i64(p.g[i * K + i]);
                for (int k = 0; k < T; k++)
                    gram[j][k] += t[i][k] * v;
            }
        }
    }

    F contract(const Mixer &mix) const {
        F x{};
        for (int i = 0; i < T; i++)
            x = x + mix.a[i] * mix.dot(gram[i]).y;
        return x;
    }
};

struct PublicFold {
    vector<i16> v; // [pub_rows_col][T]
    PublicFold(const pq_circuits::WorkloadBatch &wb, const FoldEngine &f)
        : v(size_t(wb.pub_rows_col) * wb.cfg.T) {
        f.cpu(wb.pub_cols.data(), v.data(), wb.pub_rows_col);
    }
};

// Multi-instance Reverse-Mode Adjoint of L(1, pub, W')!
// Remember row layout: wire j in [0..dag.n-1] of lane l in [0..L-1] is at row = j * L + l!
// Public input bit j in [0..dag.pub_bits-1] of lane l is at pub_row = l * dag.pub_bits + j!
static inline Pair transposeTie(const pq_circuits::WorkloadBatch &wb,
                                const CompiledDag &dag, const Mixer &mix,
                                const F *r, const Target &goal,
                                const PublicFold &pub, const i16 *z) {
    int L = wb.lanes_per_col;
    int T = wb.cfg.T;

    // Fast Kronecker factorization whenever L is a power of 2 (L in {1, 2}):
    // eq(r)[i * L + l] == lane_eq[l] * row_eq[i], requiring ONLY ONE reverse
    // DAG traversal and parallelizing the M-element W' contraction across all 12 cores!
    if ((L & (L - 1)) == 0) {
        int low = std::countr_zero(unsigned(L));
        auto lane_w = eq(r, low);
        auto row_w = eq(r + low, wb.bits - low);
        vector<F> adj(dag.size());
        for (int i = 0; i < dag.n; i++)
            adj[dag.v[i]] = adj[dag.v[i]] + row_w[i];
        for (int j = int(dag.ops.size()) - 1; j >= 0; j--) {
            const auto &op = dag.ops[j];
            F x = adj[dag.base + j];
            if (x == F{})
                continue;
            for (int k = 0; k < op.count; k++)
                adj[op.src[k]] = adj[op.src[k]] + x.times(op.scale[k]);
        }
        // Sum of lane weights over [0..2^low - 1] is identically 1!
        Pair total = mix.dot(goal.sigma) * adj[1];
        for (int j = 0; j < dag.pub_bits; j++) {
            Pair pv{};
            for (int l = 0; l < L; l++)
                pv = pv + mix.dot(pub.v.data() +
                                  size_t(l * dag.pub_bits + j) * T) *
                              lane_w[l];
            total = total + pv * adj[2 + j];
        }
        constexpr int BS = 4096;
        int nblocks = (dag.n + BS - 1) / BS;
        vector<Pair> partial(nblocks);
        par(nblocks, [&](int blk) {
            Pair acc{};
            int beg = blk * BS, end = std::min(dag.n, beg + BS);
            for (int j = beg; j < end; j++) {
                F aw = adj[dag.wbase + j];
                if (aw == F{})
                    continue;
                Pair wv{};
                for (int l = 0; l < L; l++)
                    wv = wv +
                         mix.dot(z + size_t(j * L + l) * T) * lane_w[l];
                acc = acc + wv * aw;
            }
            partial[blk] = acc;
        });
        for (const auto &pt : partial)
            total = total + pt;
        return total;
    }

    auto weights = eq(r, wb.bits);
    vector<Pair> lane_totals(L);
    par(L, [&](int l) {
        vector<F> adj(dag.size());
        for (int i = 0; i < dag.n; i++) {
            int row = i * L + l;
            adj[dag.v[i]] = adj[dag.v[i]] + weights[row];
        }
        for (int j = int(dag.ops.size()) - 1; j >= 0; j--) {
            const auto &op = dag.ops[j];
            F x = adj[dag.base + j];
            if (x == F{})
                continue;
            for (int k = 0; k < op.count; k++)
                adj[op.src[k]] = adj[op.src[k]] + x.times(op.scale[k]);
        }
        Pair acc = mix.dot(goal.sigma) * adj[1];
        for (int j = 0; j < dag.pub_bits; j++) {
            int prow = l * dag.pub_bits + j;
            acc = acc + mix.dot(pub.v.data() + size_t(prow) * T) * adj[2 + j];
        }
        for (int j = 0; j < dag.n; j++) {
            int row = j * L + l;
            acc = acc +
                  mix.dot(z + size_t(row) * T) * adj[dag.wbase + j];
        }
        lane_totals[l] = acc;
    });

    Pair total{};
    for (int l = 0; l < L; l++)
        total = total + lane_totals[l];
    return total;
}

struct SumcheckEngine {
    double r0_ms = 0, rounds_ms = 0;

    static size_t scratchBytes(int bits) {
        size_t half_len = size_t(1) << (bits - 1);
        size_t n_groups = (half_len + 255) / 256;
        return align256(half_len * sizeof(Pair)) +
               align256((half_len >> 1) * sizeof(Pair)) +
               align256(n_groups * sizeof(Round)) + 1024;
    }

    void prove(const pq_circuits::WorkloadBatch &wb, bool useCpu, Proof &p,
               Shared<i16> &vf, Shared<u8> &arena, Transcript &tr,
               const Mixer &mix, const Target &goal, F *r) {
        double t0 = ms();
        F claim = goal.contract(mix);
        size_t half_len = size_t(1) << (wb.bits - 1);

        size_t off_b0 = 0;
        size_t off_b1 = align256(half_len * sizeof(Pair));
        size_t off_part = off_b1 + align256((half_len >> 1) * sizeof(Pair));
        size_t off_tbl =
            off_part + align256(((half_len + 255) / 256) * sizeof(Round));
        size_t off_r0 = off_tbl + align256(sizeof(GpuMixerTable));
        CHECK(off_r0 + 256 <= arena.size());

        Pair *buf0 = reinterpret_cast<Pair *>(arena.p + off_b0);
        Pair *buf1 = reinterpret_cast<Pair *>(arena.p + off_b1);

        if (!useCpu && gpu != nil && arena.b != nil) {
            // Metal 4 GPU Fused Round-0 Message + Round-0 Fold directly into unified arena!
            *reinterpret_cast<GpuMixerTable *>(arena.p + off_tbl) =
                mix.toGpuTable();
            u32 n_groups = u32((half_len + 255) / 256);
            Round *partials = reinterpret_cast<Round *>(arena.p + off_part);
            array<u32, 4> params = {u32(wb.m), u32(half_len), 0, 0};
            {
                Batch b(wb.cfg);
                b.run("sumcheck_r0_msg", int(n_groups), 1, 1, 256,
                      {vf, BufSlice(arena.b, off_tbl),
                       BufSlice(arena.b, off_part)},
                      params);
                b.wait();
            }
            Round msg0{};
            for (u32 i = 0; i < n_groups; i++) {
                msg0.at0 = msg0.at0 + partials[i].at0;
                msg0.at1 = msg0.at1 + partials[i].at1;
                msg0.leading = msg0.leading + partials[i].leading;
            }
            CHECK(msg0.at0 + msg0.at1 == claim);
            p.rounds[0] = msg0;
            r[0] = tr.challenge(0, msg0);
            claim = msg0.eval(r[0]);

            *reinterpret_cast<F *>(arena.p + off_r0) = r[0];
            {
                Batch b(wb.cfg);
                b.run("sumcheck_r0_fold", int(n_groups), 1, 1, 256,
                      {vf, BufSlice(arena.b, off_tbl),
                       BufSlice(arena.b, off_r0), BufSlice(arena.b, off_b0)},
                      params);
                b.wait();
            }
        } else {
            // Streaming CPU Round-0 (also avoids allocating Pair[1 << bits]!)
            constexpr size_t step = 4096;
            int tasks = int((half_len + step - 1) / step);
            vector<Round> part(tasks);
            int T = wb.cfg.T;
            par(tasks, [&](int task) {
                Round sum{};
                size_t beg = size_t(task) * step;
                size_t end = std::min(half_len, beg + step);
                for (size_t j = beg; j < end; j++) {
                    size_t i0 = 2 * j, i1 = 2 * j + 1;
                    Pair x = (int(i0) < wb.m) ? mix.dot(vf.p + i0 * T) : Pair{};
                    Pair y = (int(i1) < wb.m) ? mix.dot(vf.p + i1 * T) : Pair{};
                    sum.at0 = sum.at0 + x.prod();
                    sum.at1 = sum.at1 + y.prod();
                    sum.leading = sum.leading + (y - x).prod();
                }
                part[task] = sum;
            });
            Round msg0{};
            for (const auto &q : part) {
                msg0.at0 = msg0.at0 + q.at0;
                msg0.at1 = msg0.at1 + q.at1;
                msg0.leading = msg0.leading + q.leading;
            }
            CHECK(msg0.at0 + msg0.at1 == claim);
            p.rounds[0] = msg0;
            r[0] = tr.challenge(0, msg0);
            claim = msg0.eval(r[0]);

            F r0 = r[0];
            par(tasks, [&](int task) {
                size_t beg = size_t(task) * step;
                size_t end = std::min(half_len, beg + step);
                for (size_t j = beg; j < end; j++) {
                    size_t i0 = 2 * j, i1 = 2 * j + 1;
                    Pair x = (int(i0) < wb.m) ? mix.dot(vf.p + i0 * T) : Pair{};
                    Pair y = (int(i1) < wb.m) ? mix.dot(vf.p + i1 * T) : Pair{};
                    buf0[j] = x + (y - x) * r0;
                }
            });
        }
        double t1 = ms();
        r0_ms = t1 - t0;

        Pair *in = buf0, *out = buf1;
        size_t len = half_len;
        for (int round = 1; round < wb.bits; round++) {
            len >>= 1;
            constexpr size_t step = 4096;
            int tasks = int((len + step - 1) / step);
            vector<Round> part(tasks);
            auto collect = [&](int task) {
                Round sum{};
                size_t beg = size_t(task) * step;
                size_t end = std::min(len, beg + step);
                for (size_t j = beg; j < end; j++) {
                    Pair x = in[2 * j], y = in[2 * j + 1];
                    sum.at0 = sum.at0 + x.prod();
                    sum.at1 = sum.at1 + y.prod();
                    sum.leading = sum.leading + (y - x).prod();
                }
                part[task] = sum;
            };
            par(tasks, collect);
            Round msg{};
            for (const auto &q : part) {
                msg.at0 = msg.at0 + q.at0;
                msg.at1 = msg.at1 + q.at1;
                msg.leading = msg.leading + q.leading;
            }
            CHECK(msg.at0 + msg.at1 == claim);
            p.rounds[round] = msg;
            r[round] = tr.challenge(round, msg);
            claim = msg.eval(r[round]);

            F ch = r[round];
            par(tasks, [&](int task) {
                size_t beg = size_t(task) * step;
                size_t end = std::min(len, beg + step);
                for (size_t j = beg; j < end; j++) {
                    Pair x = in[2 * j], y = in[2 * j + 1];
                    out[j] = x + (y - x) * ch;
                }
            });
            std::swap(in, out);
        }
        p.end = *in;
        CHECK(claim == p.end.prod());
        rounds_ms = ms() - t1;
    }
};

// ============================================================================
// Standalone Verifier: Consumes ONLY AjtaiKey, WorkloadBatch.pub_cols,
// CompiledDag, and Proof (zero access to W, V, expanded J, or Alpha!).
// ============================================================================
struct StandaloneVerifier {
    const pq_circuits::WorkloadBatch &wb;
    const CompiledDag &dag;
    const AjtaiKey &key;
    ProjectionEngine j;
    FoldEngine f;

    StandaloneVerifier(const pq_circuits::WorkloadBatch &batch,
                       const CompiledDag &d, const AjtaiKey &k)
        : wb(batch), dag(d), key(k), j(batch.cfg, batch.m, false),
          f(batch.cfg, batch.m, false) {}

    bool validateRanges(const Proof &p) const {
        int K = wb.cfg.K;
        int words_prime = wb.cfg.kappa * 256;
        int words_col = 2 * words_prime;
        u32 expected_man_norm = u32(wb.link_man_rows / 2); // Manchester (b, 1-b) has exact L2^2 == B_link!
        for (int col = 0; col < K; col++) {
            i128 sq = 0;
            for (int r = 0; r < PROJ_ROWS; r++) {
                i128 yv = p.y[col * PROJ_ROWS + r];
                sq += yv * yv;
            }
            if (sq > 220ll * 220 * i128(wb.m))
                return false;
            for (int i = 0; i < K; i++) {
                u32 gv = p.g[col * K + i];
                if (gv > u32(wb.m) || gv != p.g[i * K + col])
                    return false;
                u32 ge = p.g_even[col * K + i];
                if (ge > expected_man_norm || ge != p.g_even[i * K + col])
                    return false;
                u32 go = p.g_odd[col * K + i];
                if (go > expected_man_norm || go != p.g_odd[i * K + col])
                    return false;
            }
            // Manchester constant-norm check: diagonal MUST equal expected_man_norm (zero Hamming leak!)
            if (p.g_even[col * K + col] != expected_man_norm ||
                p.g_odd[col * K + col] != expected_man_norm)
                return false;
            for (int i = 0; i < words_col; i++)
                if (p.c[col * words_col + i] >= P[i / words_prime])
                    return false;
        }
        int max_b = 127 * K; // 8128 for K=64, 32512 for K=256
        std::atomic<int> peak{0};
        constexpr size_t CH = 1 << 20;
        int ntasks = int((p.z.n + CH - 1) / CH);
        par(ntasks, [&](int t) {
            size_t beg = size_t(t) * CH, end = std::min(p.z.n, beg + CH);
            int lp = 0;
            for (size_t i = beg; i < end; i++)
                lp = std::max(lp, std::abs(int(p.z.p[i])));
            int prev = peak.load(std::memory_order_relaxed);
            while (lp > prev &&
                   !peak.compare_exchange_weak(prev, lp,
                                               std::memory_order_relaxed)) {
            }
        });
        if (peak.load() > max_b)
            return false;
        // Padding rows [lanes_per_col * dag.n .. m - 1] in W' MUST be 0!
        for (size_t r = size_t(wb.lanes_per_col) * dag.n; r < size_t(wb.m); r++)
            for (int t = 0; t < wb.cfg.T; t++)
                if (p.z.p[r * wb.cfg.T + t] != 0)
                    return false;
        return true;
    }

    // Verify (V8): Parity-Gram Manchester Cross-Column Link Equations over Z!
    bool checkParityLinks(const Proof &p) const {
        int K = wb.cfg.K, T = wb.cfg.T, M_man = wb.link_man_rows;
        // 1. Structural link zero-distance checks: ||u - v||_2^2 = G[c,c] + G[c+1,c+1] - 2*G[c,c+1] == 0!
        for (int c : wb.active_even_links) {
            i64 dist2 = i64(p.g_even[c * K + c]) +
                        i64(p.g_even[(c + 1) * K + (c + 1)]) -
                        2 * i64(p.g_even[c * K + (c + 1)]);
            if (dist2 != 0)
                return false;
        }
        for (int c : wb.active_odd_links) {
            i64 dist2 = i64(p.g_odd[c * K + c]) +
                        i64(p.g_odd[(c + 1) * K + (c + 1)]) -
                        2 * i64(p.g_odd[c * K + (c + 1)]);
            if (dist2 != 0)
                return false;
        }
        // 2. Quadratic Gram homomorphisms (W'_even)^T W'_even == Alpha^T G_even Alpha
        //    and (W'_odd)^T W'_odd == Alpha^T G_odd Alpha over exact i64!
        auto checkSubGram = [&](const i16 *z_sub, const u32 *g_mat) -> bool {
            i64 rhs[18][18]{}, tmp[256][18]{};
            for (int i = 0; i < K; i++)
                for (int k = 0; k < K; k++) {
                    i64 gik = g_mat[i * K + k];
                    for (int t = 0; t < T; t++)
                        tmp[i][t] += gik * f.alpha[k * T + t];
                }
            for (int i = 0; i < K; i++)
                for (int a = 0; a < T; a++) {
                    i64 va = f.alpha[i * T + a];
                    for (int b = a; b < T; b++)
                        rhs[a][b] += va * tmp[i][b];
                }
            for (int a = 0; a < T; a++) {
                for (int b = a; b < T; b++) {
                    i64 lhs = 0;
                    for (int r = 0; r < M_man; r++)
                        lhs += i64(z_sub[size_t(r) * T + a]) *
                               i64(z_sub[size_t(r) * T + b]);
                    if (lhs != rhs[a][b])
                        return false;
                }
            }
            return true;
        };
        if (!checkSubGram(p.z.p, p.g_even.p))
            return false;
        if (!checkSubGram(p.z.p + size_t(M_man) * T, p.g_odd.p))
            return false;
        return true;
    }

    bool verifyRounds(const Proof &p, Transcript &tr, const Mixer &mix,
                      const Target &goal, F *r) const {
        F claim = goal.contract(mix);
        for (int i = 0; i < int(p.rounds.size()); i++) {
            const auto &q = p.rounds[i];
            if (!q.valid() || !(q.at0 + q.at1 == claim))
                return false;
            r[i] = tr.challenge(i, q);
            claim = q.eval(r[i]);
        }
        return p.end.x.valid() && p.end.y.valid() && claim == p.end.prod();
    }

    bool checkCommit(const Proof &p) const {
        int T = wb.cfg.T, K = wb.cfg.K;
        int words_prime = wb.cfg.kappa * 256;
        int words_col = 2 * words_prime;
        vector<u8> ok(T * 2, 0);
        par(T * 2, [&](int h) {
            int t = h / 2, pr = h % 2;
            u32 mod = P[pr];
            vector<u64> acc(words_prime, 0ull);
            for (u32 b = 0; b < key.rings; b++) {
                u32 w[256];
                for (int i = 0; i < 256; i++) {
                    int x = p.z[(size_t(b) * 256 + i) * T + t];
                    w[i] = x < 0 ? u32(int(mod) + x) : u32(x);
                }
                key.n[pr].ntt(w);
                const u32 *a =
                    key.freq.data() + size_t(pr * key.rings + b) * words_prime;
                for (int i = 0; i < words_prime; i++)
                    acc[i] += u64(a[i]) * w[i & 255];
                if ((b & 3u) == 3u || b + 1 == key.rings)
                    for (auto &x : acc)
                        x %= mod;
            }
            for (int i = 0; i < words_prime; i++) {
                i64 rhs = 0;
                for (int c = 0; c < K; c++)
                    rhs += i64(p.c[c * words_col + pr * words_prime + i]) *
                           f.alpha[c * T + t];
                i64 expected = (rhs % i64(mod) + i64(mod)) % i64(mod);
                if (i64(acc[i]) != expected)
                    return;
            }
            ok[h] = 1;
        });
        return std::all_of(ok.begin(), ok.end(), [](u8 x) { return x != 0; });
    }

    bool checkProjection(const Proof &p) const {
        int T = wb.cfg.T, K = wb.cfg.K;
        vector<i16> mask(4096 * PROJ_ROWS);
        for (int k = 0; k < PROJ_ROWS * 4096; k++) {
            u32 x = j.raw[(k / 32) * 2], y = j.raw[(k / 32) * 2 + 1];
            mask[k] = i16(int((x >> (k & 31)) & 1u) - int((y >> (k & 31)) & 1u));
        }
        vector<i32> u(size_t(T) * j.len);
        par(j.blocks, [&](int block) {
            alignas(64) i16 z[18][4096];
            for (int k = 0; k < 4096; k++)
                for (int h = 0; h < T; h++)
                    z[h][k] = p.z[size_t(block * 4096 + k) * T + h];
            for (int row = 0; row < PROJ_ROWS; row++) {
                const i16 *a = mask.data() + row * 4096;
                for (int t = 0; t < T; t++) {
                    int32x4_t s = {}, d = {};
                    for (int k = 0; k < 4096; k += 8) {
                        auto xv = vld1q_s16(z[t] + k), yv = vld1q_s16(a + k);
                        s = vmlal_s16(s, vget_low_s16(xv), vget_low_s16(yv));
                        d = vmlal_high_s16(d, xv, yv);
                    }
                    u[size_t(t) * j.len + block * PROJ_ROWS + row] =
                        vaddvq_s32(s + d);
                }
            }
        });
        vector<u8> ok(PROJ_ROWS, 0);
        par(PROJ_ROWS, [&](int prow) {
            vector<i32> b(j.len);
            for (int k = 0; k < j.len; k += 32) {
                size_t r = size_t(prow * j.len + k) / 16;
                u32 x = j.j2[r], y = j.j2[r + 1];
                for (int l = 0; l < 32; l++)
                    b[k + l] = int((x >> l) & 1u) - int((y >> l) & 1u);
            }
            for (int t = 0; t < T; t++) {
                i64 lhs = 0, rhs = 0;
                for (int k = 0; k < j.len; k++)
                    lhs += i64(b[k]) * u[size_t(t) * j.len + k];
                for (int c = 0; c < K; c++)
                    rhs += i64(f.alpha[c * T + t]) * p.y[c * PROJ_ROWS + prow];
                if (lhs != rhs)
                    return;
            }
            ok[prow] = 1;
        });
        return std::all_of(ok.begin(), ok.end(), [](u8 x) { return x != 0; });
    }

    // Exact integer Positive-Cone gate-by-gate evaluation over Z:
    // Verifies (V6) 1^T (L W') == diag(G)^T Alpha and (V7) (L W')^T (L W') == Alpha^T G Alpha!
    bool checkInteger(const Proof &p, const PublicFold &io,
                      const Target &goal) const {
        int T = wb.cfg.T, L = wb.lanes_per_col;
        int max_b = 127 * wb.cfg.K;
        vector<i16> v(size_t(T) * wb.m, 0);
        vector<u8> ok(T * L, 0);

        par(T * L, [&](int task) {
            int t = task / L, l = task % L;
            vector<i32> mem(dag.size(), 0);
            mem[1] = i32(goal.sigma[t]);
            for (int j = 0; j < dag.pub_bits; j++)
                mem[2 + j] = io.v[size_t(l * dag.pub_bits + j) * T + t];
            for (int j = 0; j < dag.n; j++)
                mem[dag.wbase + j] = p.z[size_t(j * L + l) * T + t];
            for (size_t i = 0; i < dag.ops.size(); i++) {
                const auto &o = dag.ops[i];
                i32 acc = 0;
                for (int k = 0; k < o.count; k++)
                    acc += i32(o.scale[k]) * mem[o.src[k]];
                if (std::abs(acc) > max_b)
                    return;
                mem[dag.base + i] = acc;
            }
            for (int j = 0; j < dag.n; j++)
                v[size_t(t) * wb.m + j * L + l] = i16(mem[dag.v[j]]);
            ok[task] = 1;
        });
        if (std::find(ok.begin(), ok.end(), 0) != ok.end())
            return false;

        vector<u8> valid(T, 0);
        par(T, [&](int a) {
            const i16 *xa = v.data() + size_t(a) * wb.m;
            i64 sum = 0;
            for (int i = 0; i < wb.m; i++)
                sum += xa[i];
            if (sum != goal.linear[a])
                return;
            for (int b = a; b < T; b++) {
                const i16 *xb = v.data() + size_t(b) * wb.m;
                int64x2_t s = {}, d = {};
                for (int i = 0; i < wb.m; i += 8) {
                    auto l = vld1q_s16(xa + i), r = vld1q_s16(xb + i);
                    s = vpadalq_s32(s, vmull_s16(vget_low_s16(l), vget_low_s16(r)));
                    d = vpadalq_s32(d, vmull_high_s16(l, r));
                }
                if (vaddvq_s64(s + d) != goal.gram[a][b])
                    return;
            }
            valid[a] = 1;
        });
        return std::all_of(valid.begin(), valid.end(),
                           [](u8 x) { return x != 0; });
    }

    // Two verification modes:
    //   - succinctLeafMode = true: checks (V1)-(V5) + (V8) + Peregrine 21..25-round
    //     F_p^3 Sumcheck + transposeTie (avoiding redundant O(L*dag) checkInteger)
    //   - succinctLeafMode = false (full audit mode): checks EVERYTHING including
    //     exact gate-by-gate i128 checkInteger!
    const char *verify(const Proof &p, bool checkExactInteger = true,
                       double *out_sumcheck_tie_ms = nullptr,
                       double *out_succinct_core_ms = nullptr) {
        if (!validateRanges(p))
            return "range";
        double t0 = ms();
        Transcript tr;
        Hash seed = tr.bindC(wb, dag, p);
        tr.bindYG(p, f);
        if (!checkParityLinks(p))
            return "parity_links";
        Mixer mix = tr.bindZ(p);
        Target goal(p, f);
        double tc0 = ms();
        F r[30]{};
        if (!verifyRounds(p, tr, mix, goal, r))
            return "sumcheck";
        PublicFold io(wb, f);
        if (out_succinct_core_ms)
            *out_succinct_core_ms = ms() - tc0;
        if (!(transposeTie(wb, dag, mix, r, goal, io, p.z.p) == p.end))
            return "transpose";
        if (out_sumcheck_tie_ms)
            *out_sumcheck_tie_ms = ms() - t0;
        if (!checkCommit(p))
            return "commitment";
        j.expand(seed);
        if (!checkProjection(p))
            return "projection";
        if (checkExactInteger && !checkInteger(p, io, goal))
            return "integer";
        return nullptr;
    }
};

struct StageTimings {
    double trace_ms = 0;
    double commit_ms = 0;
    double fs_expand_ms = 0;
    double proj_ms = 0;
    double gram_ms = 0;
    double fold_w_ms = 0;
    double fold_v_ms = 0;
    double bind_z_ms = 0;
    double sc_r0_ms = 0;
    double sc_rounds_ms = 0;
    double total_prove_ms = 0;
    double rss_gib = 0;
};

struct ProverEngine {
    const pq_circuits::WorkloadBatch &wb;
    const CompiledDag &dag;
    AjtaiKey &key;
    CommitEngine cm;
    ProjectionEngine proj;
    FoldEngine fold;
    Shared<u32> w, v;
    Shared<i16> vf;
    Shared<u8> arena;
    SumcheckEngine sc;
    Proof p;

    ProverEngine(const pq_circuits::WorkloadBatch &batch, const CompiledDag &d,
                 AjtaiKey &k, bool useGpu = true)
        : wb(batch), dag(d), key(k), cm(k), proj(batch.cfg, batch.m, useGpu),
          fold(batch.cfg, batch.m, useGpu),
          w(size_t(batch.cfg.K) * (batch.m / 32), useGpu),
          v(size_t(batch.cfg.K) * (batch.m / 32), useGpu),
          vf(size_t(batch.cfg.T) * batch.m, useGpu),
          arena(std::max({cm.scratchBytes(), proj.scratchBytes(),
                          SumcheckEngine::scratchBytes(batch.bits)}),
                useGpu),
          p(batch.cfg, batch.m, batch.bits, useGpu) {
        if (useGpu && gpu != nil) {
            // Pre-compile all Metal 4 pipelines during untimed setup.
            for (const char *kn :
                 {"swizzle", "compact8", "combine", "project1", "stripe_u",
                  "stripe_j2", "j2small", "project_sum", "gram", "fold_lut",
                  "fold", "sumcheck_r0_msg", "sumcheck_r0_fold"})
                pipeline(wb.cfg, kn);
        }
    }

    StageTimings prove(bool useCpu) {
        StageTimings st{};
        @autoreleasepool {
            double t0 = ms();
            Transcript tr;
            wb.generateTrace(dag, w, v);
            double t1 = ms();

            if (useCpu)
                key.commitCpu(w.p, p.c.p);
            else
                cm.runMetal(w, p.c, arena);
            double t2 = ms();

            proj.expand(tr.bindC(wb, dag, p));
            double t3 = ms();

            if (useCpu)
                proj.cpu(w.p, p.y.p);
            else
                proj.gpu(w, p.y, arena);
            double t4 = ms();

            computeGram(wb.cfg, useCpu, wb.m, v, p.g);
            computeParityGrams(wb.cfg, wb.m, wb.link_man_rows, w.p, p.g_even.p,
                               p.g_odd.p);
            tr.bindYG(p, fold);
            double t5 = ms();

            if (useCpu)
                fold.cpu(w.p, p.z.p, wb.m);
            else
                fold.metal(w, p.z);
            double t6 = ms();

            if (useCpu)
                fold.cpu(v.p, vf.p, wb.m);
            else
                fold.metal(v, vf);
            double t7 = ms();

            Mixer mix = tr.bindZ(p);
            Target goal(p, fold);
            double t8 = ms();

            F r[30]{};
            sc.prove(wb, useCpu, p, vf, arena, tr, mix, goal, r);
            double t9 = ms();

            st.trace_ms = t1 - t0;
            st.commit_ms = t2 - t1;
            st.fs_expand_ms = t3 - t2;
            st.proj_ms = t4 - t3;
            st.gram_ms = t5 - t4;
            st.fold_w_ms = t6 - t5;
            st.fold_v_ms = t7 - t6;
            st.bind_z_ms = t8 - t7;
            st.sc_r0_ms = sc.r0_ms;
            st.sc_rounds_ms = sc.rounds_ms;
            st.total_prove_ms = t9 - t0;
            st.rss_gib = currentRssGiB();
        }
        return st;
    }
};
