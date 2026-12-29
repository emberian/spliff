#pragma once
#include "engine.hpp"
#include <CommonCrypto/CommonCryptor.h>

constexpr u32 mod1 = P[0];
static u32 addMod(u32 a, u32 b, u32 m = mod1) {
    return std::min(a + b, a + b - m);
}
static i32 lift(u32 x) {
    return x > mod1 / 2 ? i32(x) - i32(mod1) : i32(x);
}
static u32 signedMod(i64 x) {
    x %= mod1;
    return x < 0 ? u32(x + mod1) : u32(x);
}

// The worker interface has no access to clear W, another worker's output,
// or the missing mask. The seeded variant expands the same stream at either
// endpoint. In tape mode no message contains a seed.
// Use CommonCrypto's hardware-backed AES-256 CTR expansion for seeded
// transport. Counter prefixes separate the share and CRT component.
struct MaskStream {
    static constexpr size_t batch = 16384;
    CCCryptorRef ctr = nullptr;
    u32 p;
    array<u32, batch> buf;
    size_t cursor = batch;
    MaskStream(int pi, int id, const Digest &seed, bool tape) : p(P[pi]) {
        if (!tape) {
            u8 iv[16] = {u8(id), u8(pi)};
            CHECK(CCCryptorCreateWithMode(kCCEncrypt, kCCModeCTR, kCCAlgorithmAES, ccNoPadding, iv,
                                          seed.data(), seed.size(), nullptr, 0, 0, kCCModeOptionCTR_BE,
                                          &ctr) == kCCSuccess);
        }
    }
    MaskStream(const MaskStream &) = delete;
    ~MaskStream() {
        if (ctr)
            CCCryptorRelease(ctr);
    }
    void read(u32 *dst, size_t n) {
        static constexpr array<u32, batch> zeros{};
        while (n) {
            if (cursor == batch) {
                if (!ctr)
                    arc4random_buf(buf.data(), sizeof(buf));
                else {
                    size_t written = 0;
                    CHECK(CCCryptorUpdate(ctr, zeros.data(), sizeof(zeros), buf.data(), sizeof(buf),
                                          &written) == kCCSuccess &&
                          written == sizeof(buf));
                }
                cursor = 0;
            }
            // Fast vector path only for blocks with no rejected residues.
            while (n >= 16 && cursor + 16 <= batch) {
                uint32x4_t x[4], mx = {};
                for (int i = 0; i < 4; i++) {
                    x[i] = vandq_u32(vld1q_u32(buf.data() + cursor + 4 * i), vdupq_n_u32(0x7fffffff));
                    mx = vmaxq_u32(mx, x[i]);
                }
                if (vmaxvq_u32(mx) >= p)
                    break;
                for (int i = 0; i < 4; i++)
                    vst1q_u32(dst + 4 * i, x[i]);
                cursor += 16;
                dst += 16;
                n -= 16;
            }
            if (n && cursor < batch) {
                u32 x = buf[cursor++] & 0x7fffffff;
                if (x < p) {
                    *dst++ = x;
                    --n;
                }
            }
        }
    }
};
struct Share {
    int id;
    Digest seed{};
    array<std::unique_ptr<Shared<u32>>, 2> data;
    explicit Share(int id) : id(id) {}
    void allocate(int m) {
        for (auto &a : data)
            a = std::make_unique<Shared<u32>>(size_t(m) * K);
    }
    Shared<u32> expand(int pi, int m) const {
        if (data[pi])
            return *data[pi];
        CHECK(id != 3);
        Shared<u32> a(size_t(m) * K);
        MaskStream(pi, id, seed, false).read(a.p, a.n);
        return a;
    }
};

struct Dealer {
    Share first{1}, second{2}, third{3};
    bool tape;
    explicit Dealer(bool tape) : tape(tape) {}
    void split(const Shared<u32> &bits, int m) {
        third.allocate(m);
        if (tape) {
            first.allocate(m);
            second.allocate(m);
        } else {
            arc4random_buf(first.seed.data(), 32);
            arc4random_buf(second.seed.data(), 32);
        }
        for (int pi = 0; pi < 2; pi++)
            @autoreleasepool {
                auto &c = *third.data[pi];
                MaskStream left(pi, 1, first.seed, tape), right(pi, 2, second.seed, tape);
                constexpr size_t tile = 16384;
                array<u32, tile> tmp1, tmp2;
                CHECK(c.n % tile == 0);
                u32 p = P[pi];
                for (size_t pos = 0; pos < c.n; pos += tile) {
                    auto a = tape ? first.data[pi]->p + pos : tmp1.data();
                    auto b = tape ? second.data[pi]->p + pos : tmp2.data();
                    left.read(a, tile);
                    right.read(b, tile);
                    for (size_t i = 0; i < tile; i++) {
                        u32 bit = (bits[(pos + i) / 32] >> (i % 32)) & 1;
                        c[pos + i] = addMod(bit, p - addMod(a[i], b[i], p), p);
                    }
                }
            }
    }
};

// Evaluate both DAGs locally. Only the third source owns sigma and public P.
// All op scales belong to {1,-1,-2,-4}. Canonical inputs keep each vector
// addition below 2p. No circuit products are performed on secret wires.
static void shareAffine(const Dag &d, const Statement &s, const u32 *w, bool constant, u32 *out) {
    par(K, [&](int col) {
        int n = d.lanes;
        vector<u32> mem(size_t(d.size()) * n);
        auto ptr = [&](int j) { return mem.data() + j * n; };
        auto src = s.pub.data() + col * (s.inputs + s.outputs) * s.words;
        if (constant) {
            std::fill_n(ptr(1), n, 1);
            for (int j = 0; j < d.inputs; j++)
                for (int k = 0; k < n; k++)
                    ptr(2 + j)[k] = (src[j * s.words + k / 64] >> (k % 64)) & 1;
        }
        memcpy(ptr(d.wbase), w + size_t(col) * s.m, 4 * s.m);
        uint32x4_t p = vdupq_n_u32(mod1);
        auto add = [&](uint32x4_t a, uint32x4_t b) { return vminq_u32(a + b, a + b - p); };
        for (int j = 0; j < int(d.ops.size()); j++) {
            auto &op = d.ops[j];
            auto dst = ptr(d.base + j);
            for (int q = 0; q < op.count; q++) {
                auto a = ptr(op.src[q]);
                int scale = op.scale[q];
                for (int k = 0; k < n; k += 4) {
                    auto x = vld1q_u32(a + k);
                    if (scale <= -2)
                        x = add(x, x);
                    if (scale == -4)
                        x = add(x, x);
                    if (scale < 0)
                        x = p - x;
                    vst1q_u32(dst + k, add(vld1q_u32(dst + k), x));
                }
            }
        }
        for (int j = 0; j < d.n; j++)
            memcpy(out + size_t(col) * s.m + j * n, ptr(d.v[j]), n * 4);
    });
}

// D = X + 2Y. Compute H = X^T D exactly and return (H + H^T)/2 in F_p.
static void replicatedGram(const Dag &d, const Statement &s, const Shared<u32> &w,
                           const Shared<u32> &other, int id, Shared<u32> &g) {
    Shared<u32> x(w.n), y(w.n);
    Shared<Shoup> factor(w.n);
    shareAffine(d, s, w.p, id == 3, x.p);
    shareAffine(d, s, other.p, id == 2, y.p);
    par(K, [&](int c) {
        for (int i = c * s.m; i < (c + 1) * s.m; i++)
            factor[i] = shoup(addMod(x[i], addMod(y[i], y[i])), mod1);
    });
    u32 parts = (s.m + 8191) / 8192;
    Shared<u32> partial(parts * K * K);
    for (u32 first = 0; first < parts; first += 16)
        @autoreleasepool {
            Batch cmd;
            cmd.run("cross_gram", 64, 64, std::min(16u, parts - first), 32, {x, factor, partial},
                    {u32(s.m), first, 0, 0});
            cmd.wait();
        }
    vector<u32> h(K * K);
    par(K, [&](int r) {
        for (u32 k = 0; k < parts; k++)
            for (int j = r * K; j < (r + 1) * K; j++)
                h[j] = addMod(h[j], partial[k * K * K + j]);
    });
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++) {
            u32 t = addMod(h[i * K + j], h[j * K + i]);
            g[i * K + j] = (t + ((t & 1) ? mod1 : 0)) / 2;
        }
}

// Exact dense Bin1². Split residues into base-2048 limbs. Every partial
// SGEMM has depth <=4096 and absolute sum <=4096*2047 < 2^24.
// Recombine in signed 64 bits, reducing between the two projections.
static void residueProjection(const Projection &j, const u32 *w, u32 *y) {
    auto unpack = [](float *dst, const u32 *bits, int n) {
        par(K, [&](int row) {
            for (int k = row * n; k < (row + 1) * n; k += 32) {
                u32 x = bits[k / 16], b = bits[k / 16 + 1];
                for (int l = 0; l < 32; l++)
                    dst[k + l] = int((x >> l) & 1) - int((b >> l) & 1);
            }
        });
    };
    constexpr int slab = 4096;
    vector<float> mask(K * 4096), limbs(slab * 4096), prod(slab * K);
    vector<i64> acc(slab * K);
    vector<u32> u(size_t(K) * j.len);
    unpack(mask.data(), j.raw.p, 4096);
    for (int row = 0; row < j.len; row += slab) {
        int rows = std::min(slab, j.len - row);
        std::fill_n(acc.data(), rows * K, 0);
        for (int shift : {0, 11, 22}) {
            par(rows, [&](int r) {
                for (int i = r * 4096; i < (r + 1) * 4096; i++)
                    limbs[i] = (w[row * 4096 + i] >> shift) & 2047;
            });
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, K, 4096, 1, limbs.data(), 4096,
                        mask.data(), 4096, 0, prod.data(), K);
            for (int i = 0; i < rows * K; i++)
                acc[i] += i64(prod[i]) * (1LL << shift);
        }
        for (int i = 0; i < rows * K; i++)
            u[row * K + i] = signedMod(acc[i]);
    }
    mask.resize(size_t(K) * j.len);
    unpack(mask.data(), j.j2.p, j.len);
    std::fill_n(acc.data(), K * K, 0);
    for (int start = 0; start < j.len; start += 4096) {
        int n = std::min(4096, j.len - start);
        for (int shift : {0, 11, 22}) {
            par(K, [&](int c) {
                for (int i = 0; i < n; i++)
                    limbs[c * n + i] = (u[c * j.len + start + i] >> shift) & 2047;
            });
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, K, n, 1, limbs.data(), n,
                        mask.data() + start, j.len, 0, prod.data(), K);
            for (int i = 0; i < K * K; i++)
                acc[i] += i64(prod[i]) * (1LL << shift);
        }
    }
    for (int i = 0; i < K * K; i++)
        y[i] = signedMod(acc[i]);
}

struct Worker {
    int id;
    Tiles tiles;
    Shared<u32> w, c{K * 2048}, g{K * K}, y{K * K}, z;
    double setup = 0, commit = 0, gramTime = 0, project = 0, fold = 0;
    Worker(int id, int m) : id(id), tiles(m), w(1), z(m * T) { tiles.all(m / 256); }
    void first(const Statement &s, const Dag &d, Key &k, const Share &a, const Share &b) {
        CHECK(id == a.id && b.id == id % 3 + 1);
        double t = ms();
        w = a.expand(0, s.m);
        auto other = b.expand(0, s.m);
        auto second = a.expand(1, s.m);
        double u = ms();
        tiles.run(k, w, c, 0);
        tiles.run(k, second, c, 1);
        double v = ms();
        replicatedGram(d, s, w, other, id, g);
        setup = u - t;
        commit = v - u;
        gramTime = ms() - v;
    }
    void second(const Digest &challenge, int m) {
        double t = ms();
        Hash seed(PC_WIRE_PREFIX "/Bin1sq/v1");
        seed.put(challenge);
        Projection j(m);
        j.expand(seed);
        residueProjection(j, w.p, y.p);
        project = ms() - t;
    }
    void third(const Shared<i8> &alpha, int m) {
        double t = ms();
        Batch cmd;
        cmd.run("residue_fold", m / 256, 1, 1, 256, {w, alpha, z}, {u32(m), 0, 0, 0});
        cmd.wait();
        fold = ms() - t;
    }
    double total() const { return setup + commit + gramTime + project + fold; }
};
