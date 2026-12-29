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
static void small() {
    int m = 1 << 18;
    Dev<u32> w(m * 8), c(K * 2048);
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
