#pragma once
#include "paired.hpp"
#include <CommonCrypto/CommonCryptor.h>

namespace paired {
#ifdef SPLIFF_ENABLE_METAL
using Buffer = id<MTLBuffer>;
// keyOffset is a byte offset into the second buffer, which holds the key
// rows in every matrix kernel.
inline id<MTLCommandBuffer> submit(const char *name, int x, int y, std::initializer_list<Buffer> buffers,
                                   array<u32, 4> cfg = {}, size_t keyOffset = 0) {
    auto &gpu = metal_ctx();
    auto cb = [gpu.queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:gpu.pipeline(name)];
    int i = 0;
    for (auto b : buffers) {
        [enc setBuffer:b offset:(i == 1 ? keyOffset : 0) atIndex:i];
        ++i;
    }
    [enc setBytes:cfg.data() length:16 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    return cb;
}
inline void complete(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "Metal dispatch failed");
}
inline void run(const char *name, int x, int y, std::initializer_list<Buffer> buffers,
                array<u32, 4> cfg = {}) {
    complete(submit(name, x, y, buffers, cfg));
}
constexpr bool gpu = true;

// For K=1024 FastBool only needs four diagonal 256x256 tiles.
inline void gramTable(const Shape &s, SharedBuf<u32> &v, SharedBuf<u32> &g, bool fast) {
    if (!fast || s.K == 256) {
        compute_gram(v, s.rows, s.K, g, !gpu);
        return;
    }
    std::fill_n(g.p, g.n, 0u);
    SharedBuf<u32> tiles(s.K * 256, gpu);
    std::fill_n(tiles.p, tiles.n, 0u);
    auto &ctx = metal_ctx();
    auto cb = [ctx.queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx.pipeline("gram_popcnt")];
    array<u32, 4> cfg = {u32(s.rows / 128), 12, 256, 0};
    [enc setBytes:cfg.data() length:16 atIndex:10];
    for (int j = 0; j < s.K; j += 256) {
        [enc setBuffer:v.mtl offset:size_t(j) * (s.rows / 8) atIndex:0];
        [enc setBuffer:tiles.mtl offset:size_t(j) * 256 * 4 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(528, 12, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "Hamming Gram");
    for (int j = 0; j < s.K; ++j)
        for (int i = j % 256; i < 256; ++i) {
            int k = (j / 256) * 256 + i;
            g[j * s.K + k] = g[k * s.K + j] = tiles[j * 256 + i];
        }
}

// The prover sends the first
// several rounds to Metal and moves the tail to CPU once dispatch dominates.
struct Leaf {
    int width, height, size;
    SharedBuf<Pair> lut, a, b;
    SharedBuf<F> point{1, gpu};
    SharedBuf<Round> part;
    Leaf(const Shape &s, bool fast)
        : width(fast ? 256 : s.K), height(1 << s.bits), size(height * (s.K / width)),
          lut(width * 32, gpu), a(size, gpu), b(size / 2, gpu), part(size / 256, gpu) {}
    void initLut(const vector<Pair> &lambda) {
        par_for(width / 8, [&](int j) {
            Pair *row = lut.p + 256 * j;
            row[0] = {};
            for (int m = 1; m < 256; ++m)
                row[m] = row[m & (m - 1)] + lambda[j * 8 + std::countr_zero(unsigned(m))];
        });
    }
    Pair sumcheck(const Shape &s, SharedBuf<u32> &v, Messages &msg, F gamma, bool fast) {
        int n = size;
        auto in = &a, out = &b;
        point[0] = gamma;
        run("paired_first", size / 256, 1, {v.mtl, lut.mtl, point.mtl, a.mtl, part.mtl},
            {u32(s.m), u32(s.rows / 32), u32(width), u32(height / 128 + fast)});
        while (true) {
            Round q{};
            for (int j = 0; j < n / 256; ++j)
                q = add(q, part[j]);
            F r = msg.submit(q);
            n /= 2;
            if (n < 32768) {
                for (int j = 0; j < n; ++j) {
                    auto x = (*in)[2 * j], y = (*in)[2 * j + 1];
                    (*out)[j] = x + (y - x) * r;
                }
                std::swap(in, out);
                break;
            }
            point[0] = r;
            run("paired_next", n / 256, 1, {in->mtl, out->mtl, point.mtl, part.mtl});
            std::swap(in, out);
        }
        while (n > 1) {
            n /= 2;
            int chunks = (n + 2047) / 2048;
            auto tasks = [&](auto fn) {
                if (chunks == 1)
                    fn(0);
                else
                    par_for(chunks, fn);
            };
            tasks([&](int k) {
                Round q{};
                for (int j = k * 2048; j < std::min(n, (k + 1) * 2048); ++j)
                    q = add(q, products((*in)[2 * j], (*in)[2 * j + 1]));
                part[k] = q;
            });
            Round q{};
            for (int k = 0; k < chunks; ++k)
                q = add(q, part[k]);
            F r = msg.submit(q);
            tasks([&](int k) {
                for (int j = k * 2048; j < std::min(n, (k + 1) * 2048); ++j) {
                    auto x = (*in)[2 * j], y = (*in)[2 * j + 1];
                    (*out)[j] = x + (y - x) * r;
                }
            });
            std::swap(in, out);
        }
        return (*in)[0];
    }
};
#else
constexpr bool gpu = false;
#endif
} // namespace paired
