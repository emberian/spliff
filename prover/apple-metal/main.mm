#include "checks.hpp"
#include <fstream>
using Bytes = vector<u8>;
static void encode(Proof &p, Bytes &wire) {
    size_t n = 0;
    CHECK(wire.size() == p.size());
    p.fields([&](const void *src, size_t len) {
        memcpy(wire.data() + n, src, len);
        n += len;
    });
    CHECK(n == wire.size());
}
static bool decode(Proof &p, const Bytes &wire) {
    if (wire.size() != p.size())
        return false;
    size_t n = 0;
    p.fields([&](void *dst, size_t len) {
        memcpy(dst, wire.data() + n, len);
        n += len;
    });
    return n == wire.size();
}
static void save(const string &name, const void *p, size_t n) {
    std::ofstream out(name, std::ios::binary);
    out.write((const char *)p, n);
    out.close();
    CHECK(out);
}
static bool load(const string &name, void *p, size_t n) {
    std::ifstream in(name, std::ios::binary);
    return bool(in.read((char *)p, n)) && in.peek() == EOF;
}
static void printDigest(const char *domain, const void *p, size_t n) {
    Hash h(domain);
    h.bytes(p, n);
    for (auto x : h.digest())
        printf("%02x", x);
}
struct Prover {
    const Statement &s;
    Dag dag;
    Key &key;
    Commit cm;
    Projection proj;
    Fold fold;
    Shared<u32> w, v;
    Shared<i16> vf;
    Sumcheck sc;
    Proof p;
    Bytes wire;
    Prover(const Statement &s, Key &k)
        : s(s), dag(s.sim), key(k), cm(k), proj(s.m), fold(s.m), w(s.m * 8), v(s.m * 8), vf(s.m * T),
          sc(s), p(s), wire(p.size()) {
        circuit(dag, s.sim);
    }
    void run(bool cpu, int trial) {
        @autoreleasepool {
            double start = ms();
            Transcript tr;
            trace(s, w, v);
            double a = ms();
            if (cpu)
                rust_commit(key.rust, w.p, p.c.p);
            else
                cm.run(w, p.c);
            double b = ms();
            proj.expand(tr.bindC(s, p));
            double c = ms();
            if (cpu)
                proj.neon(w);
            else
                proj.gpu1(w);
            double d = ms();
            if (cpu)
                proj.accelerate(p.y);
            else
                proj.gpu2(p.y);
            double e = ms();
            gram(cpu, s.m, v, p.g);
            double f = ms();
            tr.bindYG(p, fold);
            double g = ms();
            if (cpu)
                fold.cpu(w.p, p.z.p, s.m);
            else
                fold.metal(w, p.z);
            double h = ms();
            if (cpu)
                fold.cpu(v.p, vf.p, s.m);
            else
                fold.metal(v, vf);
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
            printf("RUN,%s,%s,%d", s.name(), cpu ? "cpu" : "metal", trial);
            for (double x : {a - start, b - a, c - b, d - c, e - d, f - e, g - f, h - g, h - start,
                             j - h, l - j, sc.init, sc.round, q - n, end - q, q - start, end - start})
                printf(",%.6f", x);
            puts("");
        }
    }
};
static void validate(Prover &job, Verifier &ver, Statement &s) {
    double start = ms();
    auto &p = job.p;
    printf("CHECK %s C=", s.name());
    printDigest(PC_WIRE_PREFIX "/checked/C", p.c.p, p.c.size());
    puts("");
    schoolbook(job.key, job.w.p, p.c.p);
    printf("PASS %s %zu schoolbook residues %.3f ms\n", s.name(), p.c.n, ms() - start);
    checkTrace(s, job.dag, job.w.p, job.v.p);
    checkJ(job.proj, job.w.p, p);
    checkFolds(job.fold, job.w.p, p.z.p);
    checkFolds(job.fold, job.v.p, job.vf.p);
    printf("PASS %s W,V=%d bits each, J1=%zu J2=%zu Wprime,Vprime=%zu each\n", s.name(), K * s.m,
           job.proj.u.n, p.y.n, p.z.n);
    negative(s, p, ver);
    Bytes shortProof(17);
    CHECK(!decode(p, shortProof));
    job.wire.push_back(1);
    CHECK(!decode(p, job.wire));
    job.wire.pop_back();
    printf("REJECT %s short and trailing bytes\n", s.name());
    CHECK(decode(p, job.wire) && !ver.verify(s, p));
}
static void runBatch(bool sim, int runs, bool exhaustive) {
    double start = ms();
    Statement s(sim);
    s.generate(17);
    double a = ms();
    Key k(s.m);
    double b = ms();
    Prover job(s, k);
    Verifier ver(s, k);
    Proof copy(s);
    Bytes first(job.wire.size());
    vector<i16> vf(job.vf.n);
    vector<float> u(job.proj.u.n);
    printf("SETUP %s statement=%.3f key=%.3f workspace=%.3f m=%d rounds=%d proof_bytes=%zu "
           "statement_bytes=%zu\n",
           s.name(), a - start, b - a, ms() - b, s.m, s.bits, first.size(), s.pub.size() * 8);
    printf("FIELDS,work,engine,trial,trace,commit,fs1,j1,j2,gram,fs2,fold,stage1,vfold,bind,contract,"
           "rounds,tie,encode,prove,total\n");
    for (int i = 0; i <= runs; i++) {
        for (int order = 0; order < 2; order++) {
            bool cpu = ((i + order + int(!exhaustive)) % 2 == 0);
            job.run(cpu, i);
            if (!order) {
                first = job.wire;
                memcpy(vf.data(), job.vf.p, job.vf.size());
                memcpy(u.data(), job.proj.u.p, job.proj.u.size());
            } else {
                CHECK(first == job.wire);
                CHECK(!memcmp(vf.data(), job.vf.p, job.vf.size()));
                CHECK(!memcmp(u.data(), job.proj.u.p, job.proj.u.size()));
            }
        }
        double t = ms();
        CHECK(decode(copy, job.wire));
        double d = ms();
        auto err = ver.verify(s, copy);
        double v = ms();
        if (err)
            printf("verifier error %s\n", err);
        CHECK(!err);
        printf("VERIFY,%s,%d,%.6f,%.6f,%.6f\n", s.name(), i, d - t, v - d, v - t);
    }
    printf("PASS %s %d identical CPU/Metal proofs, J1 and Vprime pairs. Proof hash=", s.name(),
           runs + 1);
    printDigest(PC_WIRE_PREFIX "/wire", job.wire.data(), job.wire.size());
    puts("");
    if (exhaustive) {
        save(string(s.name()) + ".public", s.pub.data(), s.pub.size() * 8);
        save(string(s.name()) + ".proof", job.wire.data(), job.wire.size());
    } else {
        CHECK(load(string(s.name()) + ".proof", first.data(), first.size()));
        CHECK(job.wire == first);
    }
    // Consecutive GPU-only prover invocations, reported separately from the pairs.
    for (int i = 0; i <= runs; i++) {
        job.run(false, -i - 2);
        CHECK(job.wire == first);
    }
    if (exhaustive) {
        validate(job, ver, s);
    }
}
static int standalone(bool sim, int runs) {
    Statement s(sim);
    Key k(s.m);
    Verifier v(s, k);
    Proof proof(s);
    Bytes wire(proof.size());
    if (!load(string(s.name()) + ".public", s.pub.data(), s.pub.size() * 8) ||
        !load(string(s.name()) + ".proof", wire.data(), wire.size())) {
        puts("REJECT missing file or incorrect byte length");
        return 1;
    }
    for (int i = 0; i <= runs; i++) {
        double start = ms();
        if (!decode(proof, wire))
            return 1;
        double d = ms();
        auto err = v.verify(s, proof, i == runs);
        double t = ms();
        if (err) {
            printf("REJECT %s\n", err);
            return 1;
        }
        printf("STANDALONE,%s,%d,%.6f,%.6f,%.6f\n", s.name(), i, d - start, t - d, t - start);
    }
    printf("ACCEPT %s %zu bytes\n", s.name(), proof.size());
    return 0;
}
// Compare the exact same batch height as the earlier 29,696-bit schedule.
// Only the commitment is timed here.
static void legacy(int runs) {
    Statement s(false);
    s.generate(17);
    constexpr int m = 29696 * 64;
    Key k(m);
    Commit job(k);
    Shared<u32> w(m * 8), v(m * 8), c(K * 2048);
    vector<u32> ref(c.n);
    par(K, [&](int i) {
        Packed builder{s.pub.data() + i * 1024, (u64 *)w.p + i * 29696, (u64 *)v.p + i * 29696, 1};
        circuit(builder, false, true);
    });
    for (int trial = 0; trial <= runs; trial++) {
        for (int j = 0; j < 5; j++) {
            int variant = (j + trial) % 5;
            const char *name =
                array<const char *, 5>{"rust", "commit8", "lazyLocal8", "lazy8", "compact8"}[variant];
            double t = ms();
            if (variant == 0)
                rust_commit(k.rust, w.p, ref.data());
            else
                job.run(w, c, 128, name);
            double end = ms();
            if (variant)
                CHECK(!memcmp(ref.data(), c.p, c.size()));
            printf("LEGACY,%d,%s,%.6f\n", trial, name, end - t);
        }
    }
    // Also time the two endpoints directly, with alternating order.
    for (int trial = 0; trial <= runs; trial++)
        for (int j = 0; j < 2; j++) {
            bool cpu = (trial + j) % 2 == 0;
            double t = ms();
            if (cpu)
                rust_commit(k.rust, w.p, ref.data());
            else
                job.run(w, c);
            double end = ms();
            if (!cpu)
                CHECK(!memcmp(ref.data(), c.p, c.size()));
            printf("DIRECT,%d,%s,%.6f\n", trial, cpu ? "rust" : "compact8", end - t);
        }
    double t = ms();
    schoolbook(k, w.p, ref.data());
    printf("PASS legacy SHA %d bits, %zu schoolbook residues in %.3f ms\n", m * K, c.n, ms() - t);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout, nullptr);
        checkLock();
        if (argc < 2) {
            puts("use python3 ../../scripts/locked.py ./bench sha|simon|legacy|verify-sha|verify-simon [warm runs]");
            return 2;
        }
        string mode = argv[1];
        int n = argc > 2 ? atoi(argv[2]) : 5;
        CHECK(n >= 1 && n <= 99);
        knownAnswers();
        if (mode == "verify-sha" || mode == "verify-simon")
            return standalone(mode == "verify-simon", n);
        metalInit();
        if (mode == "legacy")
            legacy(n);
        else if (mode == "reverse-sha" || mode == "reverse-simon")
            runBatch(mode == "reverse-simon", n, false);
        else if (mode == "sha" || mode == "simon")
            runBatch(mode == "simon", n, true);
        else
            return 2;
        return 0;
    }
}
