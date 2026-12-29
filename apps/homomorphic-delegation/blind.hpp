#pragma once
#include "worker.hpp"

// Same byte framing as the reference bindBlob but no dispatch_apply on the client.
static void serialBlob(Hash &h, const void *src, size_t len) {
    constexpr size_t step = 65536;
    h.put(u64(len));
    for (size_t i = 0; i < len; i += step) {
        Hash b(PC_WIRE_PREFIX "/blob/v1");
        b.put(int(i / step));
        b.bytes((const u8 *)src + i, std::min(step, len - i));
        h.put(b.digest());
    }
}
static Digest clientCommit(Transcript &tr, const Statement &s, Proof &p) {
    auto &h = tr.h;
    h.put(s.n);
    h.put(s.lanes);
    h.put(s.bits);
    h.put(P);
    h.put(K);
    h.put(T);
    serialBlob(h, s.pub.data(), s.pub.size() * 8);
    serialBlob(h, p.c.p, p.c.size());
    h.put(1u);
    return h.digest();
}
static void clientAlpha(Transcript &tr, Proof &p, Fold &f) {
    serialBlob(tr.h, p.y.p, p.y.size());
    serialBlob(tr.h, p.g.p, p.g.size());
    tr.h.put(2u);
    f.sample(tr.h);
}
static void distribution() {
    // Exhaust all 2-coordinate binary secrets and all masks over Z3 x Z5.
    // Pack the CRT pair as an element of Z15 and two coordinates in radix 15.
    constexpr int q = 15, n = q * q;
    for (int w : {0, 1, q, q + 1}) {
        array<vector<int>, 3> hist;
        for (auto &x : hist)
            x.resize(n * n);
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++) {
                int c = (w % q + 2 * q - a % q - b % q) % q + q * ((w / q + 2 * q - a / q - b / q) % q);
                hist[0][a * n + b]++;
                hist[1][b * n + c]++;
                hist[2][c * n + a]++;
            }
        for (auto &h : hist)
            for (int x : h)
                CHECK(x == 1);
    }
    puts("PASS exact input-pair law q=3*5 coordinates=2 secrets=4 pairs=3 bins=50625 each=1");
}
using Trio = array<Worker, 3>;
static u32 sum3(u32 a, u32 b, u32 c, u32 p = mod1) {
    return addMod(addMod(a, b, p), c, p);
}
static bool assembleZ(const Trio &ws, Proof &p) {
    unsigned peak = 0;
    for (size_t i = 0; i < p.z.n; i++) {
        auto z = lift(sum3(ws[0].z[i], ws[1].z[i], ws[2].z[i]));
        peak = std::max(peak, unsigned(std::abs(z)));
        p.z[i] = i16(z);
    }
    return peak <= 32512;
}

static void runBlind(bool sim, bool tape, const string &path) {
    distribution();
    Key k(Shape(sim).m);
    Engine ref(sim, k), job(sim, k);
    auto &s = job.s;
    s.generate(17);
    ref.s = s;
    ref.prove_full();
    auto local = ref.prove_full();
    int m = s.m;
    CHECK(4 * m < int(mod1) && i64(m) * K < mod1 / 2 && K * 127 == 32512);
    printf("HEADROOM %s M=%d worst_Y=%d half_p1=%u max_fold=32512\n", s.name(), m, m * K, mod1 / 2);
    printf("LOCAL %s through_encode_ms=%.6f bytes=%zu digest=", s.name(), local.total, ref.wire.size());
    printHash(ref.wire);
    for (auto name : {"residue_ntt", "residue_reduce", "cross_gram", "residue_fold"})
        pipeline(name);
    Trio ws = {Worker(1, m), Worker(2, m), Worker(3, m)};
    Dealer client(tape);
    double t = ms();
    client.split(ref.w, m);
    double split = ms() - t;
    printf("DEALER %s mode=%s one_thread_ms=%.6f crt_share_bytes=%zu\n", s.name(),
           tape ? "tape" : "seed", split, size_t(m) * K * 8);
    array<Share *, 3> sources = {&client.first, &client.second, &client.third};
    for (int i = 0; i < 3; i++)
        @autoreleasepool {
            ws[i].first(s, job.d, k, *sources[i], *sources[(i + 1) % 3]);
            printf("FIRST worker=%d expand=%.3f commit=%.3f affine_gram=%.3f\n", i + 1, ws[i].setup,
                   ws[i].commit, ws[i].gramTime);
        }
    auto &p = job.p;
    auto &[a, b, c] = ws;
    Transcript tr;
    t = ms();
    for (size_t i = 0; i < p.c.n; i++)
        p.c[i] = sum3(a.c[i], b.c[i], c.c[i], P[(i / 1024) % 2]);
    for (size_t i = 0; i < p.g.n; i++)
        p.g[i] = sum3(a.g[i], b.g[i], c.g[i]);
    double cg = ms() - t;
    t = ms();
    auto seed = clientCommit(tr, s, p);
    double fs1 = ms() - t;
    CHECK(!memcmp(p.c.p, ref.p.c.p, p.c.size()));
    CHECK(!memcmp(p.g.p, ref.p.g.p, p.g.size()));
    puts("PASS C both primes and all G entries equal");
    for (auto &w : ws)
        @autoreleasepool {
            w.second(seed, m);
            printf("SECOND worker=%d projection=%.3f\n", w.id, w.project);
        }
    t = ms();
    for (size_t i = 0; i < p.y.n; i++)
        p.y[i] = lift(sum3(a.y[i], b.y[i], c.y[i]));
    double y = ms() - t;
    t = ms();
    clientAlpha(tr, p, job.f);
    double fs2 = ms() - t;
    CHECK(!memcmp(p.y.p, ref.p.y.p, p.y.size()));
    CHECK(!memcmp(job.f.alpha.p, ref.f.alpha.p, job.f.alpha.size()));
    puts("PASS Y and alpha equal");
    double work = 0;
    for (auto &w : ws)
        @autoreleasepool {
            w.third(job.f.alpha, m);
            work += w.total();
            printf("WORKER,%s,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", s.name(), tape ? "tape" : "seed",
                   w.id, w.setup, w.commit, w.gramTime, w.project, w.fold, w.total());
        }
    t = ms();
    CHECK(assembleZ(ws, p));
    double z = ms() - t;
    CHECK(!memcmp(p.z.p, ref.p.z.p, p.z.size()));
    t = ms();
    job.terminal(tr, true);
    double leaf = ms() - t;
    CHECK(ref.wire == job.wire);
    double cpu = split + cg + y + fs1 + fs2 + z;
    printf("BLIND,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", s.name(),
           tape ? "tape" : "seed", split, cg + y, fs1 + fs2, z, cpu, work, leaf, local.total,
           local.total / cpu);
    printf("PASS standard bytes=%zu Wprime and whole proof equal digest=", p.size());
    printHash(job.wire);
    saveStandard(path, s, job.wire);
    // Perturb a response, then feed the new assembly through both a direct
    // A Z = C alpha check and the intact standalone verifier.
    b.z[137] = addMod(b.z[137], 1);
    CHECK(assembleZ(ws, p));
    CHECK(!checkCommit(k, p, job.f));
    Verifier verifier(s, k);
    auto err = verifier.verify(s, p);
    CHECK(err);
    printf("REJECT worker=2 z[137]+=1 isolated=commitment verifier=%s\n", err);
    encode(p, job.wire);
    saveFile(path + ".bad", job.wire.data(), job.wire.size());
}
