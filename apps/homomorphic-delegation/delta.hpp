#pragma once
#include "engine.hpp"
struct Delta : Engine {
    Tiles tiles;
    Shared<u32> changed;
    Shared<Index> pairs{K * (K + 1) / 2};
    u32 pairCount = 0;
    Delta(bool sim, Key &k) : Engine(sim, k), tiles(s.m), changed(w.n) {}
    // The caller supplies a set of replacement public columns. All other
    // statement columns remain owned by the cache, as do their packed traces.
    Times prove_incremental_delta(const Statement &patch, std::span<const int> cols) {
        double start = ms();
        auto stride = s.iosize() / K;
        int words = s.m / 32;
        array<bool, K> dirty{};
        CHECK(patch.sim == s.sim);
        for (int c : cols) {
            CHECK(c >= 0 && c < K && !dirty[c]);
            dirty[c] = true;
        }
        par(cols.size(), [&](int ix) {
            int c = cols[ix];
            auto pub = s.pub.data() + c * stride;
            std::copy_n(patch.pub.data() + c * stride, stride, pub);
            for (int i = 0; i < s.words; i++) {
                Packed b{pub + i, (u64 *)(changed.p + c * words) + i, (u64 *)(v.p + c * words) + i,
                         s.words};
                circuit(b, s.sim);
            }
        });
        double a = ms();
        u32 n = 0;
        for (u32 c = 0; c < K; c++) {
            tiles.off[c] = n;
            if (dirty[c])
                for (u32 r = 0; r < key.rings; r += 32) {
                    int offset = c * words + r * 8;
                    if (memcmp(w.p + offset, changed.p + offset, 1024))
                        tiles.jobs[n++] = {c, r};
                }
        }
        tiles.off[K] = n;
        tiles.run(key, changed, p.c, 0, &w);
        par(cols.size(), [&](int ix) {
            int offset = cols[ix] * words;
            memcpy(w.p + offset, changed.p + offset, words * 4);
        });
        double b = ms();
        pairCount = 0;
        for (u32 c : cols)
            for (u32 k = 0; k < K; k++)
                if (!dirty[k] || c <= k)
                    pairs[pairCount++] = {c, k};
        CHECK(pairCount == cols.size() * (2 * K - cols.size() + 1) / 2);
        if (pairCount) {
            Batch cmd;
            cmd.run("dirty_gram", pairCount, 1, 1, 256, {v, pairs, p.g}, {u32(s.m / 128), 0, 0, 0});
            cmd.wait();
        }
        double g = ms();
        Transcript tr;
        // On a real update even clean columns need a new J1. Only reuse U
        // when both its seed and the underlying packed W are unchanged.
        project(tr, n != 0);
        double e = ms();
        finish(tr);
        double h = ms();
        return {a - start, b - a, g - b, e - g, h - e, h - start};
    }
};

static void runDelta(bool sim, int reps, const string &base) {
    Key k(Shape(sim).m);
    Delta cache(sim, k);
    Engine cold(sim, k);
    Statement patch(sim);
    cache.s.generate(17);
    cache.prove_full();
    cold.s = cache.s;
    cold.prove_full();
    CHECK(cold.wire == cache.wire);
    int step = 0;
    puts("FIELDS,work,rep,dirty,engine,trace,commit,gram,projection,tail,total,tiles,pairs");
    for (int rep = 0; rep <= reps; rep++) {
        for (int count : {256, 64, 16, 4, 1})
            @autoreleasepool {
                patch.generate(1000 + step);
                vector<int> cols(count);
                for (int i = 0; i < count; i++) {
                    int c = cols[i] = (step * 13 + i * 73) % K;
                    int n = patch.iosize() / K;
                    std::copy_n(patch.pub.data() + c * n, n, cold.s.pub.data() + c * n);
                }
                Engine::Times inc{}, full{};
                auto oldSeed = cache.previous;
                for (int i = 0; i < 2; i++) {
                    if ((step + i) % 2)
                        full = cold.prove_full();
                    else
                        inc = cache.prove_incremental_delta(patch, cols);
                }
                CHECK(oldSeed != cache.previous && cache.previous == cold.previous);
                CHECK(cache.wire == cold.wire && cache.s.pub == cold.s.pub);
                CHECK(!memcmp(cache.j.u.p, cold.j.u.p, cold.j.u.size()));
                CHECK(!memcmp(cache.w.p, cold.w.p, cold.w.size()));
                CHECK(!memcmp(cache.v.p, cold.v.p, cold.v.size()));
                auto timing = [&](const char *name, Engine::Times x, int tiles, int pairs) {
                    printf("DELTA,%s,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d\n", cache.s.name(),
                           rep, count, name, x.trace, x.commit, x.gram, x.projection, x.tail, x.total,
                           tiles, pairs);
                };
                timing("cold", full, cache.tiles.jobs.n, K * (K + 1) / 2);
                timing("inc", inc, cache.tiles.off[K], cache.pairCount);
                printf("PASS %s step=%d dirty=%d bytes=%zu fresh_J1 U W V wire=equal digest=",
                       cache.s.name(), step, count, cache.wire.size());
                printHash(cache.wire);
                if (rep == reps)
                    saveStandard(base + "-" + std::to_string(count), cache.s, cache.wire);
                step++;
            }
    }
    cache.prove_incremental_delta(cache.s, {});
    CHECK(!cache.tiles.off[K] && !cache.pairCount && cache.wire == cold.wire);
    puts("PASS empty update cached U no tiles no pairs wire=equal");
    // A single changed record with a second, over-reported dirty column.
    // This also exercises a list whose tile count need not be a multiple of four.
    int c = 41;
    auto &s = cold.s;
    u64 *io = s.pub.data() + c * (s.iosize() / K);
    io[(s.inputs - 1) * s.words] ^= 1;
    alignas(8) u32 input[24] = {}, output[8] = {};
    for (int bit = 0; bit < s.inputs; bit++)
        input[bit / 32] |= u32(io[bit * s.words] & 1) << (bit % 32);
    if (sim)
        simon((u64 *)input, (u64 *)output);
    else
        sha(input, output);
    for (int bit = 0; bit < s.outputs; bit++) {
        auto &word = io[(s.inputs + bit) * s.words];
        word = (word & ~1ull) | ((output[bit / 32] >> (bit % 32)) & 1);
    }
    cold.prove_full();
    cache.prove_incremental_delta(s, array<int, 2>{c, 199});
    CHECK(cache.wire == cold.wire && cache.tiles.off[K] > 0 && cache.tiles.off[K] <= k.rings / 32);
    CHECK(cache.tiles.off[200] == cache.tiles.off[199]);
    printf("PASS one record, second column unchanged, dispatched %u/%u tiles, wire=equal\n",
           cache.tiles.off[K], 2 * k.rings / 32);
}
