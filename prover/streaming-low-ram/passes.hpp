#pragma once
#include "trace.hpp"
#include "ntt.hpp"

constexpr int Blocks = Tile / 4096, Terms = Blocks * K;
static void j2row(const Hash &j2, int height, int row, int r, u32 *buf) {
    // Row-major XOF. One pair of words gives 32 coefficients.
    j2.get(buf, Terms / 4, (u64(r) * height / 16 + row / 16) / 4);
}
struct Project {
    Shared<u32> nz{K * 128}, neg{K * 128};
    Shared<i32> base{K};
    Shared<float> u{K * Terms};
    static constexpr int panel = 64;
    vector<float> j = vector<float>(panel * Terms), part = vector<float>(K * panel);
    vector<i64> y = vector<i64>(K * K);
    Hash h;
    explicit Project(Hash seed) : h(seed) {
        h.put(2u);
        par(K, [&](int r) {
            u32 b[256];
            seed.get(b, sizeof b, sizeof b * r);
            int count = 0;
            for (int i = 0; i < 128; i++) {
                u32 x = b[2 * i], y = b[2 * i + 1];
                nz[r * 128 + i] = x ^ y;
                neg[r * 128 + i] = y & ~x;
                count += std::popcount(y & ~x);
            }
            base[r] = count;
        });
    }
    void update(int row, int height, Shared<u32> &w) {
        @autoreleasepool {
            Batch b;
            b.run("project1", 16, K * Blocks / 4, 1, 128, {w, nz, neg, base, u});
            b.wait();
            sampleMemory();
        }
        for (int off = 0; off < K; off += panel) {
            par(panel, [&](int r) {
                u32 buf[Terms / 16];
                j2row(h, height, row, off + r, buf);
                for (int k = 0; k < Terms; k += 32) {
                    u32 a = buf[k / 16], b = buf[k / 16 + 1];
                    for (int t = 0; t < 32; t++)
                        j[r * Terms + k + t] = int((a >> t) & 1) - int((b >> t) & 1);
                }
            });
            // Exact: at most 2048 products of magnitude <=4096 before the
            // integer accumulation. Never sum a full column in float.
            static_assert(Terms * 4096 <= (1 << 24));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, K, panel, Terms, 1, u.p, Terms,
                        j.data(), Terms, 0, part.data(), panel);
            for (int c = 0; c < K; c++)
                for (int k = 0; k < panel; k++)
                    y[c * K + off + k] += i32(part[c * panel + k]);
        }
    }
    void finish(Proof &p) {
        for (int k = 0; k < K * K; k++) {
            CHECK(y[k] >= INT32_MIN && y[k] <= INT32_MAX);
            p.y[k] = i32(y[k]);
        }
    }
};

struct MetalFold {
    Shared<i8> alpha{K * T};
    Shared<u32> lut{32 * 256 * 9};
    Shared<i16> z{Tile * T};
    MetalFold(const Fold &f) {
        memcpy(alpha.p, f.alpha, alpha.size());
        @autoreleasepool {
            Batch b;
            b.run("fold_lut", 32, 1, 1, 256, {alpha, lut});
            b.wait();
            sampleMemory();
        }
    }
    i16 *apply(Shared<u32> &w, int rows = Tile) {
        @autoreleasepool {
            Batch b;
            b.run("fold", rows / 256, 1, 1, 256, {w, lut, z}, {u32(rows / 32), 0, 0, 0});
            b.wait();
            sampleMemory();
        }
        return z.p;
    }
};

// Only Compact allocates the backing store. Store gate-major, column-minor
// 64-lane words in column slabs for both contiguous and strided replays.
struct Source {
    const Dimensions &s;
    std::unique_ptr<u64[]> cache;
    Shared<u32> w{Tile * 8}, v{Tile * 8};
    int traversals = 0;
    Source(const Dimensions &s, bool compact) : s(s) {
        if (compact)
            cache = std::make_unique_for_overwrite<u64[]>(size_t(K) * s.m / 64);
    }
    template <class Fn> void walk(bool first, Fn fn) {
        std::unique_ptr<Trace> live;
        if (first || !cache) {
            live = std::make_unique<Trace>(s);
            ++traversals;
        }
        for (int row = 0; row < s.m; row += Tile) {
            if (live)
                live->tile(row, Tile, w.p, v.p);
            if (cache)
                par(K, [&](int c) {
                    auto z = cache.get() + (size_t(c) * s.m + row) / 64;
                    auto dst = (u64 *)w.p + c * (Tile / 64);
                    if (first)
                        memcpy(z, dst, Tile / 8);
                    else
                        memcpy(dst, z, Tile / 8);
                });
            fn(row);
        }
    }
    // A complete traversal in [lane word][gate][lane] order.
    template <class Start, class Fn> void stripes(MetalFold &fold, bool values, Start start, Fn fn) {
        if (!cache)
            ++traversals;
        for (int l = 0; l < s.words; l++) {
            std::unique_ptr<Trace> live;
            if (!cache)
                live = std::make_unique<Trace>(s, l);
            start(l);
            for (int i = 0; i < s.n * Slice; i += Tile) {
                int rows = std::min(Tile, s.n * Slice - i);
                if (live)
                    live->tile(i, rows, w.p, v.p);
                else
                    par(K, [&](int c) {
                        auto src = cache.get() + size_t(c) * (s.m / 64) + i / 64 * s.words + l;
                        auto dst = (u64 *)w.p + c * (rows / 64);
                        for (int j = 0; j < rows / 64; j++)
                            dst[j] = src[j * s.words];
                    });
                auto z = fold.apply(!cache && values ? v : w, rows);
                fn(l, i, rows, z);
            }
        }
    }
};
