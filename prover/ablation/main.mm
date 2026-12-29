#include "verifier.hpp"
#include "engines.hpp"
#include "checks.hpp"
#include "wire.hpp"
#include <sys/resource.h>
#include <mach/mach.h>
#include <iostream>

static void memory() {
    rusage usage = {};
    CHECK(getrusage(RUSAGE_SELF, &usage) == 0);
    task_vm_info_data_t vm = {};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    CHECK(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &n) == KERN_SUCCESS);
    printf(",%ld,%llu,%llu,%llu", usage.ru_maxrss, (u64)vm.resident_size_peak,
           (u64)vm.ledger_phys_footprint_peak, (u64)(gpu ? gpu.currentAllocatedSize : 0));
}

struct Prover {
    const Statement &s;
    bool cpu;
    Dag dag;
    Commit cm;
    Projection proj;
    Fold fold;
    Shared<u32> w, v;
    Proof p;
    Bytes wire;
    std::unique_ptr<Sumcheck> sc;
    std::unique_ptr<Shared<i16>> vf;
    std::unique_ptr<Engine> engine;
    Prover(const Statement &s, Key &key, Arm arm, bool cpu)
        : s(s), cpu(cpu), dag(s.sim), cm(key), proj(s.m), fold(s.m), w(s.m * 8), v(s.m * 8), p(s, arm),
          wire(p.size()) {
        circuit(dag, s.sim);
        if (p.gram()) {
            sc = std::make_unique<Sumcheck>(s);
            vf = std::make_unique<Shared<i16>>(s.m * T);
        } else
            engine = std::make_unique<Engine>(s, cpu, p.weighted());
    }
    void run(int trial, const string &file) {
        bool fault = trial < 0;
        double t0 = ms();
        Transcript tr;
        trace(s, w, v);
        double t1 = ms();
        if (cpu)
            cm.cpu(w, p.c);
        else
            cm.run(w, p.c);
        double t2 = ms();
        proj.expand(tr.bindC(s, p));
        if (cpu) {
            proj.neon(w);
            proj.accelerate(p.y);
        } else {
            proj.gpu1(w);
            proj.gpu2(p.y);
        }
        double t3 = ms();
        // Flip an internal gate in column 17 without touching C, Y, W, or
        // the public I/O. Generate every subsequent message from this V.
        if (fault)
            v[(17 * s.m + 1001 * s.lanes + 13) / 32] ^= 1u << 13;
        bool tied;
        double t4, t5, t6, early, late;
        auto opening = [&] {
            t4 = ms();
            if (cpu)
                fold.cpu(w.p, p.z.p, s.m);
            else
                fold.metal(w, p.z);
            t5 = ms();
        };
        if (p.gram()) {
            gram(cpu, s.m, v, p.g);
            tr.bindYG(p, fold);
            opening();
            if (cpu)
                fold.cpu(v.p, vf->p, s.m);
            else
                fold.metal(v, *vf);
            Mixer mix = tr.bindZ(p);
            Target goal(p, fold);
            PublicFold pub(s, fold);
            F r[22];
            sc->prove(s, p, vf->p, tr, mix, goal, r);
            t6 = ms();
            early = t4 - t3;
            late = t6 - t5;
            tied = (transposeTie(dag, mix, r, goal, pub, p.z.p) == p.end);
        } else {
            Gate gate(p, tr);
            engine->prove(gate, v);
            tr.bindColumns(p, fold);
            opening();
            Target goal(p, fold);
            PublicFold pub(s, fold);
            t6 = ms();
            early = engine->early;
            late = engine->late;
            tied = tieColumns(dag, gate, fold, pub, goal);
        }
        double t7 = ms();
        encode(p, wire);
        double t8 = ms();
        CHECK(tied != fault);
        printf("PROVE,%d,%zu", trial, wire.size());
        for (double t : {t1 - t0, t2 - t1, t3 - t2, t3 - t0, early, late, t5 - t4, t7 - t6, t7 - t3,
                         t8 - t7, t8 - t0})
            printf(",%.6f", t);
        memory();
        printf(",");
        printDigest(PC_WIRE_PREFIX "/checked/C", p.c.p, p.c.size());
        printf(",");
        printDigest(PC_WIRE_PREFIX "/checked/Y", p.y.p, p.y.size());
        printf(",");
        printDigest(PC_WIRE_PREFIX "/wire", wire.data(), wire.size());
        printf(",%d\n", int(tied));
        save(file, wire.data(), wire.size());
    }
};

static Arm parse(const string &x) {
    if (x == "A")
        return Arm::Direct;
    if (x == "B")
        return Arm::Fast;
    if (x == "BW")
        return Arm::Packed;
    CHECK(x == "C");
    return Arm::Gram;
}
static int verify(const Statement &s, Verifier &ver, Proof &p, Bytes &wire, const string &file,
                  int trial) {
    if (!load(file, wire.data(), wire.size())) {
        puts("REJECT,length");
        return 1;
    }
    double t0 = ms();
    CHECK(decode(p, wire));
    double t1 = ms();
    const char *err = ver.verify(s, p);
    double t2 = ms();
    printf("VERIFY,%d,%s,%.6f,%.6f,%.6f,", trial, err ? err : "ACCEPT", t1 - t0, t2 - t1, t2 - t0);
    printDigest(PC_WIRE_PREFIX "/wire", wire.data(), wire.size());
    puts("");
    return err ? 1 : 0;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        checkLock();
        setbuf(stdout, nullptr);
        if (argc < 2) {
            fprintf(stderr,
                    "Run test, prove WORK ARM cpu|metal, or verify WORK ARM FILE under ../../scripts/locked.py\n");
            return 2;
        }
        string cmd = argv[1];
        if (cmd == "fixtures") {
            for (bool sim : {false, true}) {
                Statement s(sim);
                s.generate(17);
                save(string(s.name()) + ".public", s.pub.data(), s.pub.size() * 8);
            }
            return 0;
        }
        if (cmd == "test") {
            knownAnswers();
            for (bool sim : {false, true}) {
                Statement s(sim), reference(sim);
                CHECK(load(string(s.name()) + ".public", s.pub.data(), s.pub.size() * 8));
                Dag dag(sim);
                circuit(dag, sim);
                Shared<u32> w(s.m * 8), v(s.m * 8);
                trace(s, w, v);
                reference.generate(17);
                CHECK(s.pub == reference.pub);
                checkTrace(s, dag, w.p, v.p);
                printf("TRACE,%s,%d,checked\n", s.name(), s.m * K);
            }

            for (bool cpu : {true, false}) {
                if (!cpu)
                    metalInit();
                for (Arm a : {Arm::Direct, Arm::Packed, Arm::Fast})
                    denseCheck(a, cpu);
            }
            return 0;
        }
        CHECK(argc >= 5);
        string work = argv[2], arm = argv[3];
        CHECK(work == "sha" || work == "simon");
        bool prover = cmd == "prove", cpu = string(argv[4]) == "cpu";
        double t = ms();
        if (prover && !cpu) {
            CHECK(string(argv[4]) == "metal");
            metalInit();
        }
        Statement s(work == "simon");
        CHECK(load(work + ".public", s.pub.data(), s.pub.size() * 8));
        Key key(s.m);
        double k = ms();
        int trial;
        string path;
        if (prover) {
            Prover job(s, key, parse(arm), cpu);
            printf("SETUP,%.6f,%.6f\nREADY\n", k - t, ms() - k);
            while (std::cin >> trial >> path) {
                @autoreleasepool {
                    job.run(trial, path);
                }
                puts("DONE");
            }
        } else {
            Verifier v(s, key);
            Proof p(s, parse(arm));
            Bytes wire(p.size());
            if (cmd == "verify")
                return verify(s, v, p, wire, argv[4], 0);
            CHECK(cmd == "receiver");
            printf("SETUP,%.6f,%.6f\nREADY\n", k - t, ms() - k);
            while (std::cin >> trial >> path) {
                @autoreleasepool {
                    verify(s, v, p, wire, path, trial);
                }
                puts("DONE");
            }
        }
    }
}
