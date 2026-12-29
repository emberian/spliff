#pragma once
#include "leaf.hpp"

static void statement(const Dimensions &s, Channel &out, Transcript &tr) {
    Blob b(tr.h, s.iosize() * 8);
    constexpr int block = 8;
    vector<u64> data(block * s.colBytes() / 8);
    for (int c = 0; c < K; c += block) {
        par(block, [&](int j) { publicColumn(s, c + j, data.data() + j * s.colBytes() / 8); });
        out.send(data.data(), block * s.colBytes());
        b.feed(data.data(), block * s.colBytes());
    }
    b.finish();
}

static void prove(const Dimensions &s, bool compact, Channel &pub, Channel &out) {
    Transcript tr(s);
    statement(s, pub, tr);
    double start = ms();
    checkpoint("start");
    Proof p(s);
    Source source(s, compact);
    memset(p.c.p, 0, p.c.size());
    memset(p.g.p, 0, p.g.size());
    @autoreleasepool {
        Commit commitment;
        source.walk(true, [&](int row) { commitment.update(row, s.m, source.w, source.v, p); });
        for (int a = 0; a < K; a++)
            for (int b = 0; b < a; b++)
                p.g[a * K + b] = p.g[b * K + a];
    }
    double committed = ms();
    checkpoint("committed");
    @autoreleasepool {
        Project proj(tr.bindC(p));
        source.walk(false, [&](int row) { proj.update(row, s.m, source.w); });
        proj.finish(p);
    }
    double projected = ms();
    checkpoint("projected");
    p.head([&](void *x, size_t n) { out.send(x, n); });
    Fold f;
    tr.bindYG(p, f);
    Target goal(p, f);
    // The header and its allocation can retire once bound and emitted.
    auto release = [](auto &x) {
        x.b = nil;
        x.p = nullptr;
        x.n = 0;
    };
    release(p.c);
    release(p.y);
    release(p.g);
    MetalFold fold(f);
    Blob bind(tr.h, s.opening());
    source.walk(false, [&](int) {
        auto z = fold.apply(source.w);
        bind.feed(z, Tile * RowBytes);
        out.send(z, Tile * RowBytes);
    });
    bind.finish();
    Mixer mix = tr.afterZ();
    double opened = ms();
    checkpoint("opened");
    Leaf leaf(s, p, tr, mix, goal);
    leaf.prove(source, fold, f);
    p.tail([&](void *x, size_t n) { out.send(x, n); });
    CHECK(out.bytes == s.wire());
    double checked = ms();
    checkpoint("checked");
    Tie tie(s, mix, leaf.r, goal);
    vector<i16> io(s.sim ? s.inputs * Slice * T : 0);
    source.stripes(
        fold, false,
        [&](int l) {
            // The verifier receives the public statement once in canonical
            // order, then one 64-lane slice before each W' replay stripe.
            if (pub.pipe) {
                int n = s.inputs + s.outputs;
                constexpr int batch = 8;
                vector<u64> data(batch * n);
                for (int c = 0; c < K; c += batch) {
                    par(batch, [&](int j) {
                        u64 col[1024 * 16];
                        publicColumn(s, c + j, col, l);
                        for (int i = 0; i < n; i++)
                            data[j * n + i] = col[i * s.words + l];
                    });
                    pub.send(data.data(), data.size() * 8, false);
                }
            }
            if (s.sim) {
                simonInputs(s, f, l, io.data());
                tie.update(l, 0, s.inputs * Slice, io.data(), true);
            }
        },
        [&](int l, int i, int rows, i16 *z) {
            tie.update(l, i, rows, z);
            if (out.pipe)
                out.send(z, rows * RowBytes, false);
        });
    CHECK(tie.total == p.end);
    CHECK(source.traversals == (compact ? 1 : 5 + leaf.k / 2));
    printf("PROVE trace_passes=%d prefix=%d tail=%zu cache=%zu commit_gram=%.3f project=%.3f open=%.3f "
           "leaf=%.3f tie=%.3f\n",
           source.traversals, leaf.k, leaf.tailBytes, compact ? size_t(s.m) * K / 8 : 0,
           committed - start, projected - committed, opened - projected, checked - opened,
           ms() - checked);
}
