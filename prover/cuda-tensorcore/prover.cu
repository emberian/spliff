#include "matrices.cuh"
#include "trace.cuh"
#include "b4.cuh"
#include "kat.hpp"
#include "sumcheck.cuh"
#include "blob.cuh"

#include "checks.cuh"
#include "compact_gpu.cuh"
struct Prover {
    Statement &s;
    TraceGPU traceGPU;
    Gram gram;
    Project proj;
    Fold f;
    Folds folds;
    Dev<u32> c{CommitWidth * K}, pub;
    Dev<i8> scratch{BatchSize * K * L};
    Dev<i16> z, vf, io;
    SumGPU sc;
    TieGPU tie;
    int tile = 128;
    explicit Prover(Statement &s)
        : s(s), traceGPU(s), gram(s.m), proj(s.m), f(s.m), pub(s.iosize() * 2), z(s.m * T), vf(s.m * T),
          io((s.inputs + s.outputs) * s.lanes * T), sc(s.bits), tie(s.kind) {
        pub.put((const u32 *)s.pub.data());
    }
    void prepare() {
        for (int i = 0; i < 5; i++)
            traceGPU.run();
        syncGPU();
        traceGPU.check();
        // Hold fixed work long enough for the T4 to leave its idle clock.
        for (int i = 0; i < 100; i++)
            gram.run(traceGPU.v.p, 1);
        syncGPU();
        gram.tune(s.name(), traceGPU.v.p);
        proj.tune(s.name(), traceGPU.w.p, scratch.p);
    }
    void bench(bool plain, int trials, bool test, bool compare) {
        auto name = s.name();
        const char *mode = plain ? "B" : "A";
        double setup = ms();
        std::unique_ptr<B4> a;
        std::unique_ptr<Plain> b;
        Proof p(s, plain);
        GPUBlob blob(p.z.size());
        vector<u8> wire;
        {
            // Free the original buffer before allocating the raw wire. DMA
            // into its Z field.
            p.z.mem.reset();
            wire.resize(p.size());
            p.z.p = (i16 *)(wire.data() + p.c.size() + p.y.size() + p.g.size());
        }
        CU(cudaHostRegister(p.z.p, p.z.size(), cudaHostRegisterDefault));
        if (plain)
            b.reset(new Plain(s.m));
        else
            a.reset(new B4(s.m));
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        printf("SETUP %s %s %.3f freeMiB=%zu\n", name, mode, ms() - setup, free >> 20);
        auto w = traceGPU.w.p, v = traceGPU.v.p;
        if (!plain) {
            double t64 = timeCase(name, "B4_64", [&] { a->run<64>(w, c.p); });
            c.get(p.c.p);
            double t128 = timeCase(name, "B4_128", [&] { a->run<128>(w, c.p); });
            vector<u32> ref(c.n);
            c.get(ref.data());
            CHECK(!memcmp(ref.data(), p.c.p, c.size()));
            double t256 = timeCase(name, "B4_256", [&] { a->run<256>(w, c.p); });
            c.get(ref.data());
            CHECK(!memcmp(ref.data(), p.c.p, c.size()));
            tile = t64 < t128 && t64 < t256 ? 64 : t128 < t256 ? 128 : 256;
            printf("TILE %s %d\n", name, tile);
            if (test)
                a->test(name, w, c);
        }
        vector<u8> prev(wire.size());
        for (int i = -2; i <= trials; i++) {
            double start = ms(), last = start;
            vector<double> times;
            auto mark = [&] {
                syncGPU();
                double now = ms();
                times.push_back(now - last);
                last = now;
            };
            traceGPU.run();
            mark();
            if (plain)
                b->run(w, scratch.p, c.p);
            else if (tile == 64)
                a->run<64>(w, c.p);
            else if (tile == 128)
                a->run<128>(w, c.p);
            else
                a->run<256>(w, c.p);
            mark();
            c.get(p.c.p, p.c.n);
            Transcript tr;
            Hash h = tr.bindC(s, p);
            proj.expand(h);
            mark();
            proj.one(w, scratch.p);
            mark();
            proj.two();
            mark();
            gram.run(v, gram.choice);
            mark();
            gram.g.get(p.g.p);
            proj.y.get(p.y.p);
            tr.bindYG(p, f);
            folds.load(f);
            mark();
            folds.run(w, z.p, s.m);
            mark();
            double through = last - start;
            blob.start(z, p);
            folds.run(v, vf.p, s.m);
            folds.run(pub.p, io.p, (s.inputs + s.outputs) * s.lanes);
            Mixer mix = blob.bind(tr, p);
            Target goal(p, f);
            auto tick = [&] {
                double now = ms();
                times.push_back(now - last);
                last = now;
            };
            tick();
            std::vector<F> r(s.bits);
            sc.prove(p, vf.p, tr, mix, goal, r.data());
            tick();
            Pair end = tie.check(r.data(), mix, goal, z.p, io.p);
            CHECK(end == p.end);
            tick();
            blob.wait();
            mark();
            transfer(p, wire.data(), true);
            mark();
            printf("RUN %s %s %d", name, mode, i);
            for (auto t : times)
                printf(" %.5f", t);
            printf(" %.5f %.5f\n", through, last - start);
            if (i == -2)
                prev = wire;
            else
                CHECK(prev == wire);
        }
        if (test)
            cross(s, traceGPU, f, proj, p, vf);
        CU(cudaHostUnregister(p.z.p));
        if (compare) {
            readFile(file(s, plain), prev.data(), prev.size());
            CHECK(wire == prev);
            printf("IDENTICAL %s %s %zu bytes\n", name, mode, wire.size());
        } else
            writeFile(file(s, plain), wire.data(), wire.size());
        printf("WIRE %s %s %zu %s rounds=%d\n", name, mode, wire.size(), fingerprint(wire).c_str(),
               s.bits);
    }
};
int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    CHECK(argc >= 4);
    if (argc > 4 && string(argv[4]) == "zk") {
        try {
            int kind = std::stoi(argv[1]);
            compact::require(kind >= 0 && kind < 4 && string(argv[2]) == "A" && argc <= 6,
                             "usage: prover 0..3 A 1 zk [input]");
            compact::generate(Kind(kind), argc == 6 ? argv[5] : nullptr, compact::deviceTables);
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "FAIL %s\n", e.what());
            return 1;
        }
    }
    knownAnswers();
    printf("FIELDS shape mode trial trace AW bindCJ J1 J2 gram bindYG foldW foldVIO_hashZ SC tie drain "
           "encode throughW total\n");
    if (!strcmp(argv[1], "small")) {
        small();
        return 0;
    }
    int k = atoi(argv[1]), trials = atoi(argv[3]);
    CHECK(k >= 0 && k < 4);
    Statement s{Kind(k)};
    s.generate(1234);
    bool compare = argc > 4 && string(argv[4]) == "compare";
    if (compare) {
        vector<u64> original(s.pub.size());
        readFile(string(s.name()) + ".public", original.data(), original.size() * 8);
        CHECK(original == s.pub);
    } else
        writeFile(string(s.name()) + ".public", s.pub.data(), s.pub.size() * 8);
    Prover prover(s);
    prover.prepare();
    if (strchr(argv[2], 'A'))
        prover.bench(false, trials, argc < 5, compare);
    if (strchr(argv[2], 'B'))
        prover.bench(true, trials, argc < 5, compare);
}
