#include "verifier.hpp"
[[maybe_unused]] static void save(const string &path, const void *p, size_t len) {
    std::ofstream o(path, std::ios::binary);
    o.write((const char *)p, len);
    o.close();
    require(bool(o), "file write");
}
static void load(const string &path, void *p, size_t len) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read((char *)p, len)) && in.peek() == EOF, "wire length");
}
static void codec(Proof &p, Bytes &b, bool decode) {
    size_t off = 0;
    CHECK(p.size() == b.size());
    p.fields([&](void *f, size_t n) {
        if (decode)
            memcpy(f, b.data() + off, n);
        else
            memcpy(b.data() + off, f, n);
        off += n;
    });
    CHECK(off == b.size());
}
#ifndef CHECKER_ONLY
// Changes are made *before* commitment. Expected-invalid runs still produce
// complete transcripts, including all quadratic messages and the terminal.
static void inject(Statement &s, string fault) {
    auto r = s.row(0);
    if (fault == "none" || fault == "alias")
        return;
    if (s.mode == Mode::Sem) {
        if (fault == "conservation")
            r[5] ^= 1;
        else if (fault == "product")
            r[10]++, r[2]--;
        else if (fault == "fuel")
            r[1] = r[10], r[2] = 0;
        else if (fault == "arena")
            r[25] ^= 1;
        else if (fault == "digest")
            r[21] ^= 1, r[29] ^= 1;
        else
            CHECK(false);
    } else if (s.mode == Mode::Spl) {
        if (fault == "underflow") {
            r[9] = r[104] = r[83] - 1;
            r[102] = r[106] = ~0ull;
        } else if (fault == "overflow") {
            r[61] = r[105] = ~0ull;
            r[103] = r[107] = r[83] - 1;
        } else if (fault == "decimals")
            r[84] ^= 1;
        else if (fault == "owner")
            r[23] ^= 1;
        else if (fault == "signer")
            r[94] ^= 256;
        else if (fault == "meter")
            r[100] = 104, r[101] = ~0ull;
        else
            CHECK(false);
    } else {
        if (fault == "slot")
            r[44] ^= 1;
        else if (fault == "key")
            r[44] ^= 1, r[20] ^= 1;
        else if (fault == "selector")
            r[16] ^= 1;
        else if (fault == "value")
            r[12] = 1;
        else if (fault == "gas")
            r[17]--, r[18] = ~0ull;
        else if (fault == "underflow") {
            r[28] = r[52] = r[68] = r[8] - 1;
            transfer(r);
        } else if (fault == "overflow") {
            for (int j = 0; j < 4; j++)
                r[32 + j] = r[56 + j] = ~0ull;
            transfer(r);
        } else if (fault == "second")
            r[68] ^= 1;
        else
            CHECK(false);
    }
}
struct Prover {
    Statement &s;
    Key &key;
    Commit cm;
    Projection proj;
    Fold fold;
    Shared<u32> w, v;
    Shared<i16> vf;
    Sumcheck sc;
    Proof p;
    Bytes wire;
    Prover(Statement &s, Key &key)
        : s(s), key(key), cm(key), proj(s.m), w(8 * s.m), v(8 * s.vm), vf(T * s.vm), sc(s), p(s),
          wire(p.size()) {}
    void run(bool cpu, int trial, string fault) {
        @autoreleasepool {
            bool invalid = fault != "none" && fault != "alias";
            double start = ms();
            gpuMS = 0;
            maxGPU = 0;
            Transcript tr;
            s.run();
            inject(s, fault);
            double exec = ms();
            s.pack();
            bool ok = trace(s, w, v);
            double a = ms();
            if (cpu)
                cpuCommit(key, w.p, p.c.p);
            else
                cm.run(w, p.c);
            double b = ms();
            auto h = tr.bindC(s, p);
            bool balanced;
            p.bus = memcheck(s, h, balanced);
            double bus = ms();
            proj.expand(tr.bindBus(p));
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
            gram(cpu, s.vm, v, p.g);
            double f = ms();
            tr.bindYG(p, fold);
            if (cpu)
                fold.cpu(w.p, p.z.p, s.m);
            else
                fold.metal(w, p.z, s.m);
            double g = ms();
            if (cpu)
                fold.cpu(v.p, vf.p, s.vm);
            else
                fold.metal(v, vf, s.vm);
            double j = ms();
            Mixer mix = tr.bindZ(p);
            Target goal(p, fold);
            PublicFold pub(s, fold);
            double l = ms();
            F r[32];
            sc.prove(s, p, vf.p, tr, mix, goal, r);
            double n = ms();
            bool tied = transposeTie(s, mix, r, goal, pub, p.z.p) == p.end;
            double q = ms();
            codec(p, wire, false);
            double end = ms();
            printf("RUN,%s,%s,%d", s.name(), cpu ? "cpu" : "metal", trial);
            for (double x :
                 {exec - start, a - exec, b - a, bus - b, c - bus, d - c, e - d, f - e, g - f, j - g,
                  l - j, sc.init, sc.round, q - n, end - q, end - start, gpuMS, maxGPU})
                printf(",%.6f", x);
            printf(",%d,%d,%d\n", ok, balanced, tied);
            fflush(stdout);
            require((ok && balanced && tied) != invalid, "unexpected statement or tie result");
        }
    }
};
#endif
static Mode parse(string w) {
    for (int i = 0; i < 4; i++)
        if (w == names[i])
            return Mode(i);
    throw std::runtime_error("mode");
}
static int command(int argc, char **argv) {
    checkLock();
    require(argc == 7 || argc == 8,
            "usage: wordcone cpu|metal|verify sem|spl|evm|core lanes reps statement proof [fault]");
    string action = argv[1], fault = argc == 8 ? argv[7] : "none";
    Mode mode = parse(argv[2]);
    int l = std::stoi(argv[3]), trials = std::stoi(argv[4]);
    require(trials >= 0 && trials <= 100 && l >= 8 &&
                l <= (mode == Mode::Full  ? 16
                      : mode == Mode::Sem ? 128
                                          : 512) &&
                std::has_single_bit(unsigned(l)),
            "size");
    double start = ms();
    Statement s(mode, l);
#ifdef CHECKER_ONLY
    require(action == "verify", "CPU checker accepts verify only");
#else
    if (action == "metal")
        metalInit();
#endif
    Key key(s.m, action != "verify");
    printf("SHAPE,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu\n", s.name(), l, s.count(), s.n, s.rows,
           s.d.hashBits, s.d.sops, s.m, s.vm, s.bits, s.words, s.raw.size() * 8);
    if (action == "verify") {
        Proof p(s);
        Bytes b(p.size());
        Verifier ver(s, key);
        double setup = ms();
        load(argv[5], s.raw.data(), s.raw.size() * 8);
        load(argv[6], b.data(), b.size());
        double disk = ms();
        printf("CHECK_SETUP,%.6f,%.6f\n", setup - start, disk - setup);
        for (int trial = 0; trial <= trials; trial++) {
            double a = ms();
            codec(p, b, true);
            s.pack();
            double x = ms();
            auto err = ver.verify(s, p);
            double y = ms();
            if (err)
                throw std::runtime_error(err);
            printf("ACCEPT,%s,%d,%.6f,%.6f,%.6f,%.6f\n", s.name(), trial, x - a, y - x, y - a,
                   y - start);
        }
        return 0;
    }
#ifdef CHECKER_ONLY
    throw std::runtime_error("CPU checker accepts verify only");
#else
    require(action == "metal" || action == "cpu", "engine");
    s.generate();
    if (fault == "alias") {
        CHECK(mode == Mode::Spl);
        std::copy_n(s.row(0) + 27, 4, s.row(0) + 79);
    }
    Prover prover(s, key);
    printf("FIELDS,mode,engine,trial,execute,pack_trace,B4,bind_bus,expand,J1,J2,Gram,alpha_foldW,foldV,"
           "bind_public,contract,rounds,tie,encode,total,gpu,maxgpu,traceOK,busOK,tieOK\n");
    double setup = ms();
    Bytes reference;
    for (int trial = 0; trial <= trials; trial++) {
        prover.run(action == "cpu", trial, fault);
        if (!trial) {
            save(argv[5], s.raw.data(), s.raw.size() * 8);
            save(argv[6], prover.wire.data(), prover.wire.size());
            double end = ms();
            printf("COLD,%.6f,%.6f,%zu\n", setup - start, end - start, prover.wire.size());
        }
        if (trial)
            require(prover.wire == reference, "repeat byte mismatch");
        else if (trials)
            reference = prover.wire;
    }
    printf("REPEAT_MATCH,%d\n", trials);
    return 0;
#endif
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            return command(argc, argv);
        } catch (std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 2;
        }
    }
}
