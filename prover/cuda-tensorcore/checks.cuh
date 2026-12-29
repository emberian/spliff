#pragma once
#include "matrices.cuh"
// Independent CPU checks on complete post-transcript folds and Y. The
// standalone verifier also computes both levels afresh on the signed leaf.
static void cross(const Statement &s, const TraceGPU &t, const Fold &f, const Project &proj,
                  const Proof &p, const Dev<i16> &vf) {
    vector<u32> packed(t.w.n);
    vector<i16> x(p.z.n), y(p.z.n);
    t.w.get(packed.data());
    f.cpu(packed.data(), x.data(), s.m);
    CHECK(!memcmp(x.data(), p.z.p, p.z.size()));
    t.v.get(packed.data());
    f.cpu(packed.data(), x.data(), s.m);
    vf.get(y.data());
    CHECK(x == y);
    const auto &j = proj.j;
    vector<i32> u(proj.u.n);
    proj.u.get(u.data());
    par(K, [&](int row) {
        i64 a[K] = {};
        for (int i = 0; i < j.len; i++) {
            int pos = 2 * ((row * j.len + i) / 32);
            int b = int((j.j2[pos] >> (i % 32)) & 1) - int((j.j2[pos + 1] >> (i % 32)) & 1);
            auto src = u.data() + i / K * K * K + i % K;
            for (int c = 0; c < K; c++)
                a[c] += i64(b) * src[c * K];
        }
        for (int c = 0; c < K; c++)
            CHECK(a[c] == p.y[c * K + row]);
    });
    printf("CROSS %s %s folds=%zu Y=%d\n", s.name(), p.plain ? "B" : "A", 2 * x.size(), K * K);
}
// Exercise a partial vector group and a partial CTA stripe on either side
// of the boundary. Reference each entry to scalar AND/popcount.
static void gramTails() {
    for (int words : {3, 4, 1028, 2044, 2048, 2049, 2052}) {
        Gram gram(32 * words);
        vector<u32> data(K * words), expected(K * K), got(K * K);
        Hash(PC_WIRE_PREFIX "/gram-tail").expand(data.data(), data.size() * 4);
        Dev<u32> v(data.size());
        v.put(data.data());
        par(K, [&](int a) {
            for (int b = 0; b < K; ++b)
                for (int j = 0; j < words; ++j)
                    expected[a * K + b] += __builtin_popcount(data[a * words + j] & data[b * words + j]);
        });
        for (int mode = 0; mode < 5; ++mode) {
            gram.run(v.p, mode);
            gram.g.get(got.data());
            CHECK(expected == got);
        }
    }
    puts("Gram tail checks passed");
}
static void small() {
    gramTails();
    int m = 1 << 18;
    Dev<u32> w(m * 8), c(K * CommitWidth);
    Dev<i8> scratch(BatchSize * K * L);
    vector<u32> x(w.n);
    Hash(PC_WIRE_PREFIX "/micro").expand(x.data(), w.size());
    w.put(x.data());
    B4 a(m);
    Plain b(m);
    for (int i = 0; i < 150; i++)
        a.run<64>(w.p, c.p);
    syncGPU();
    timeCase("67M", "B4_64", [&] { a.run<64>(w.p, c.p); }, 9);
    timeCase("67M", "B4_128", [&] { a.run<128>(w.p, c.p); }, 9);
    a.test("67M", w.p, c);
    timeCase("67M", "plain", [&] { b.run(w.p, scratch.p, c.p); }, 9);
}
