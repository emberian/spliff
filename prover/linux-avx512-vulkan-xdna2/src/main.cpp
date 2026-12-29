#include "zen.hpp"
#include "driver.inc"
#ifdef VULKAN
#include "gpu.hpp"
#endif

// Collect load outside the wall interval. Keep each uptime stamp in the log.
static void stamp() {
    fflush(stdout);
    CHECK(system("uptime") == 0);
}
static void checkGram(int m, const u32 *v, const u32 *g) {
    par(K, [&](int a) {
        for (int b = 0; b < K; b++) {
            u32 x = 0;
            for (int i = 0; i < m / 32; i++)
                x += std::popcount(v[a * (m / 32) + i] & v[b * (m / 32) + i]);
            CHECK(g[a * K + b] == x);
        }
    });
    puts("PASS independent full Gram 65536 entries");
}
#ifdef ZEN
static void plain(int d, const u32 *w, int runs) {
    constexpr int n = 1536;
    Dense key(n, d);
    Hash(PC_WIRE_PREFIX "/plain-int8/packed/v1").expand(key.b.p, key.b.size());
    Shared<u8> a(size_t(K) * d);
    Shared<i32> y(n * K);
    Shared<u64> residues(n * K);
    constexpr u64 q = UINT64_MAX - 58;
    for (int trial = 0; trial <= runs; trial++) {
        stamp();
        double t = ms();
        unpack(w, a.p, a.n);
        double u = ms();
        key.multiply<false>(K, a.p, y.p);
        for (size_t i = 0; i < y.n; i++)
            residues[i] = y[i] < 0 ? q + y[i] : u64(y[i]);
        double e = ms();
        printf("PLAIN,%d,%d,%.6f,%.6f,%.6f\n", d, trial, u - t, e - u, e - t);
    }
    // A separate column-major scalar definition, using the original packed bits.
    par(n, [&](int r) {
        vector<i8> b(d);
        for (int j = 0; j < d; j++)
            b[j] = key.at(r, j);
        for (int c = 0; c < K; c++) {
            i64 z = 0;
            for (int j = 0; j < d; j++)
                z += i64(b[j]) * ((w[(c * d + j) / 32] >> (j % 32)) & 1u);
            CHECK(y[c * n + r] == z && residues[c * n + r] == (z < 0 ? q + z : u64(z)));
        }
    });
    puts("PASS plain 393216 canonical residues vs packed-bit scalar definition");
}
#endif
// An inherited local socketpair is used only in the XDNA experiment.
// The NPU worker receives packed V, then returns the entire 256 x 256 G.
static void transferGram(bool sendData, void *ptr, size_t n) {
    const char *env = getenv("GRAM_FD");
    CHECK(env);
    int fd = atoi(env);
    CHECK(fd >= 3);
    auto p = (u8 *)ptr;
    while (n) {
        ssize_t step = sendData ? write(fd, p, n) : read(fd, p, n);
        if (step < 0 && errno == EINTR)
            continue;
        CHECK(step > 0);
        p += step;
        n -= step;
    }
}
struct Prover {
    const Statement &s;
    Dag dag;
    Key &key;
    Projection proj;
    Fold fold;
    Shared<u32> w, v;
    Shared<i16> vf;
    Sumcheck sc;
    Proof p;
    Bytes wire;
#ifdef ZEN
    ZenCommit cm;
#endif
#ifdef VULKAN
    std::unique_ptr<Gpu> gpu;
#endif
    Prover(const Statement &s, Key &k, bool usegpu)
        : s(s), dag(s.sim), key(k), proj(s.m), fold(s.m), w(s.m * 8), v(s.m * 8), vf(s.m * T), sc(s),
          p(s), wire(p.size())
#ifdef ZEN
          ,
          cm(k)
#endif
    {
        circuit(dag, s.sim);
#ifdef VULKAN
        if (usegpu)
            gpu = std::make_unique<Gpu>(k, proj);
#else
        CHECK(!usegpu);
#endif
    }
    void run(string engine, int trial) {
        bool vk = engine == "vk", hybrid = engine == "hybrid", split = engine == "split",
             npu = engine == "npu";
        stamp();
        double start = ms();
        Transcript tr;
        trace(s, w, v);
        double a = ms();
#ifdef VULKAN
        if (vk || hybrid || split || npu) {
            gpu->startCommit(w);
#ifdef ZEN
            if (split)
                gram512(s.m, v.p, p.g.p);
            if (npu)
                transferGram(true, v.p, v.size());
#endif
            gpu->endCommit(p.c);
        } else
#endif
        {
#ifdef ZEN
            cm.run(w.p, p.c.p);
#else
            CHECK(false);
#endif
        }
        double b = ms();
#ifdef VULKAN
        if (hybrid)
            gpu->startGram(v);
#endif
        proj.expand(tr.bindC(s, p));
        double c = ms(), d, e;
#ifdef VULKAN
        if (vk) {
            gpu->first(proj);
            d = ms();
            gpu->second(proj, p.y);
            e = ms();
            gpu->startGram(v);
            gpu->endGram(p.g);
        } else
#endif
        {
#ifdef ZEN
            firstPop(proj, w.p);
            d = ms();
            secondVnni(proj, p.y.p);
            e = ms();
#ifdef VULKAN
            if (hybrid)
                gpu->endGram(p.g);
            else
#endif
                if (npu)
                transferGram(false, p.g.p, p.g.size());
            else if (!split)
                gram512(s.m, v.p, p.g.p);
#else
            CHECK(false);
#endif
        }
        double f = ms();
        tr.bindYG(p, fold);
        double g = ms(), h;
#ifdef VULKAN
        if (vk) {
            gpu->fold(fold, false, p.z);
            h = ms();
            gpu->fold(fold, true, vf);
        } else
#endif
        {
            fold.cpu(w.p, p.z.p, s.m);
            h = ms();
            fold.cpu(v.p, vf.p, s.m);
        }
        double j = ms();
        Mixer mix = tr.bindZ(p);
        Target goal(p, fold);
        PublicFold pub(s, fold);
        double l = ms();
        F r[22];
        sc.prove(s, p, vf.p, tr, mix, goal, r);
        double n = ms();
        CHECK(transposeTie(dag, mix, r, goal, pub, p.z.p) == p.end);
        double q = ms();
        encode(p, wire);
        double end = ms();
        printf("RUN,%s,%s,%d", s.name(), engine.c_str(), trial);
        for (double x : {a - start, b - a, c - b, d - c, e - d, f - e, g - f, h - g, h - start, j - h,
                         l - j, sc.init, sc.round, q - n, end - q, q - start, end - start})
            printf(",%.6f", x);
        puts("");
    }
};
#include "validate.inc"
int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    CHECK(argc == 4);
    string mode = argv[1], work = argv[2];
    int n = atoi(argv[3]);
    CHECK(n >= 0 && n <= 99 && (work == "sha" || work == "simon"));
#ifndef ZEN
    if (mode != "vk" && mode != "audit-vk" && mode != "verify") {
        fprintf(stderr, "This schedule requires AVX-512 VNNI and VPOPCNTDQ at compile time.\n");
        return 2;
    }
#endif
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
#pragma omp parallel
    {
#pragma omp critical
        CPU_SET(sched_getcpu(), &cpuset);
    }
    printf("TEAM n=%d cpus=", omp_get_max_threads());
    for (int i = 0; i < CPU_SETSIZE; i++)
        if (CPU_ISSET(i, &cpuset))
            printf("%d.", i);
    puts("");
    knownAnswers();
    bool sim = work == "simon";
    if (mode == "verify")
        return standalone(sim, n);
    Statement s(sim);
    s.generate(17);
#ifdef ZEN
    if (mode == "plain") {
        Shared<u32> w(s.m * 8), v(s.m * 8);
        trace(s, w, v);
        plain(s.m, w.p, n);
        return 0;
    }
#endif
    Key k(s.m);
    bool audit = (mode == "audit" || mode == "audit-vk" || mode == "audit-cpu");
    bool needsGpu = mode != "cpu" && mode != "audit-cpu";
    Prover job(s, k, needsGpu);
    printf("SETUP %s m=%d rounds=%d proof_bytes=%zu\n", s.name(), s.m, s.bits, job.p.size());
    puts("FIELDS,work,engine,trial,trace,commit,fs1,j1,j2,gram,fs2,fold,stage1,vfold,bind,contract,"
         "rounds,tie,encode,prove,total");
    vector<string> modes;
    if (mode == "audit" || mode == "all")
        modes = {"cpu", "vk", "hybrid", "split"};
    else if (mode == "npu")
        modes = {"npu"};
    else if (mode == "audit-cpu" || mode == "cpu")
        modes = {"cpu"};
    else if (mode == "audit-vk" || mode == "vk")
        modes = {"vk"};
    else if (mode == "hybrid" || mode == "split")
        modes = {mode};
    else
        return 2;
    Bytes base;
    vector<i16> vf, u;
    for (int t = 0; t <= n; t++)
        for (size_t j = 0; j < modes.size(); j++) {
            const auto &engine = modes[(j + t) % modes.size()];
            job.run(engine, t);
            if (base.empty()) {
                base = job.wire;
                u.assign(job.proj.u.p, job.proj.u.p + job.proj.u.n);
                vf.assign(job.vf.p, job.vf.p + job.vf.n);
            } else {
                CHECK(base == job.wire);
                CHECK(!memcmp(vf.data(), job.vf.p, job.vf.size()));
                CHECK(!memcmp(u.data(), job.proj.u.p, job.proj.u.size()));
            }
        }
    printf("PASS %s %zu wire/U/Vprime checked runs hash=", s.name(), (n + 1) * modes.size());
    printDigest(PC_WIRE_PREFIX "/wire", base.data(), base.size());
    puts("");
    if (audit) {
        stamp();
        checkGram(s.m, job.v.p, job.p.g.p);
        Verifier ver(s, k);
        validate(job, ver, s);
    }
#ifdef ZEN
    if (mode == "cpu" || mode == "audit") {
        Shared<i16> alt(job.proj.u.n);
        for (int i = 0; i <= (audit ? 0 : n); i++) {
            stamp();
            double t = ms();
            firstVnni(job.proj, job.w.p, alt.p);
            printf("J1VNNI,%s,%d,%.6f\n", s.name(), i, ms() - t);
            CHECK(!memcmp(u.data(), alt.p, alt.size()));
        }
        puts("PASS J1 VNNI full equality");
    }
#endif
    save(work + ".public", s.pub.data(), s.pub.size() * 8);
    save(work + ".proof", base.data(), base.size());
}
