#include "batch.hpp"
static void save(const string &name, const Bytes &wire) {
    std::ofstream out(name, std::ios::binary);
    out.write((const char *)wire.data(), wire.size());
    out.close();
    CHECK(out);
}
struct Prover {
    Statement s;
    Jobs jobs;
    Dag dag;
    Key key;
    Commit cm;
    std::unique_ptr<Key> prefix;
    std::unique_ptr<Commit> cmInput;
    Projection proj;
    Fold fold;
    Shared<u32> raw, anchor, w, v;
    Shared<i16> vf;
    Sumcheck sc;
    Proof p;
    Bytes wire;
    explicit Prover(Kind kind)
        : s(kind), jobs(kind), dag(kind), key(s.m), cm(key), proj(s.m), fold(s.m),
          raw(std::max(1, s.prefix * s.lanes * 8)), anchor(2048 * K), w(s.m * 8), v(s.vm * 8),
          vf(s.vm * T), sc(s), p(s), wire(p.size()) {
        if (s.prefix) {
            prefix = std::make_unique<Key>(s.prefix * s.lanes);
            cmInput = std::make_unique<Commit>(*prefix);
        }
    }
    void run(bool cpu, int trial, Fault fault = Fault::Honest) {
        @autoreleasepool {
            double start = ms();
            Transcript tr;
            if (prefix) {
                jobs.packInputs(raw);
                if (cpu)
                    rust_commit(prefix->rust, raw.p, anchor.p);
                else
                    cmInput->run(raw, anchor);
                memcpy(s.anchor.data(), anchor.p, anchor.size());
                if (fault == Fault::Rebind)
                    s.anchor[0] ^= 1;
            }
            double input = ms();
            jobs.solve(fault);
            double solve = ms();
            jobs.trace(s, dag, raw, w, v, fault);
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
            gram(cpu, s.vm, v, p.g);
            double f = ms();
            tr.bindYG(p, fold);
            double g = ms();
            if (cpu)
                fold.cpu(w.p, p.z.p, s.m);
            else
                fold.metal(w, p.z, s.m);
            double h = ms();
            if (cpu)
                fold.cpu(v.p, vf.p, s.vm);
            else
                fold.metal(v, vf, s.vm);
            double j = ms();
            Mixer mix = tr.bindZ(p);
            Target goal(p, fold);
            PublicFold pub(s, fold);
            double l = ms();
            F r[22];
            sc.prove(s, p, vf.p, tr, mix, goal, r);
            double n = ms();
            bool tie = transposeTie(dag, mix, r, goal, pub, p.z.p) == p.end;
            CHECK(tie == (fault != Fault::Regime || s.kind == opt::Packing));
            double q = ms();
            encode(p, wire);
            double end = ms();
            if (fault == Fault::Honest) {
                printf("RUN,%s,%s,%d", s.name(), cpu ? "cpu" : "metal", trial);
                for (double x :
                     {input - start, solve - input, a - solve, b - a, c - b, d - c, e - d, f - e, g - f,
                      h - g, j - h, l - j, sc.init, sc.round, q - n, end - q, end - input, end - start})
                    printf(",%.6f", x);
                puts("");
            }
        }
    }
    void write(const string &base) {
        save(base + ".public", statement(s));
        save(base + ".proof", wire);
    }
};
// Outside the timings, decode each packed lane and check it over Z before
// folding. Validate all actual Gram input bits, including both padding regions.
static void checkPacked(const Prover &job) {
    const auto &d = job.dag;
    par(K, [&](int col) {
        vector<int> x(d.n + d.inputs + 1);
        x.back() = 1;
        for (int lane = 0; lane < d.lanes; lane++) {
            auto bit = [&](const u64 *p, int rows, int j) {
                return int((p[(col * rows + j) * d.words + lane / 64] >> (lane % 64)) & 1);
            };
            auto vb = [&](int j) { return bit((const u64 *)job.v.p, d.rows, j); };
            for (int j = 0; j < d.n; j++) {
                x[j] = bit((const u64 *)job.w.p, d.n, j);
                CHECK(x[j] == vb(j));
            }
            for (int j = 0; j < d.inputs; j++)
                x[d.n + j] = bit(job.s.pub.data(), d.inputs, j);
            CHECK(d.check([&](int j) { return x[j]; }));
            int j = d.n;
            for (auto &row : d.cone) {
                int y = 0;
                for (auto [i, c] : row)
                    y += c * x[i];
                CHECK(y == vb(j));
                j++;
            }
            for (; j < d.rows; j++)
                CHECK(vb(j) == 0);
        }
    });
    printf("PASS %s packed integer equations and all %d Gram input bits\n", d.name(), K * d.vm);
}
static void wireTests(Verifier &v, Prover &job) {
    auto &s = job.s;
    auto &p = job.p;
    auto flip = [&](const char *what, auto &x) {
        x ^= 1;
        auto err = v.verify(s, p);
        CHECK(err);
        x ^= 1;
        printf("REJECT %s %s at %s\n", s.name(), what, err);
    };
    flip("C", p.c[1028]);
    flip("Y", p.y[K + 7]);
    flip("G", p.g[K + 1]);
    flip("Wprime", p.z[p.z.n / 2]);
    flip("public", s.pub[0]);
    flip("public-last", s.pub.back());
    if (s.prefix)
        flip("anchor", s.anchor[0]);
    flip("round", p.rounds[7].at1.c);
    flip("last", p.rounds.back().leading.b);
    flip("end", p.end.x.c);
    std::swap(p.end.x, p.end.y);
    CHECK(!strcmp(v.verify(s, p), "transpose"));
    std::swap(p.end.x, p.end.y);
    auto old = p.rounds[0].at0.c;
    p.rounds[0].at0.c = prime;
    CHECK(v.verify(s, p));
    p.rounds[0].at0.c = old;
    i16 z = p.z[0];
    p.z[0] = -32768;
    CHECK(!strcmp(v.verify(s, p), "range"));
    p.z[0] = z;
    CHECK(!decode(p, Bytes(3)));
    job.wire.push_back(0);
    CHECK(!decode(p, job.wire));
    job.wire.pop_back();
    Transcript tr;
    v.j.expand(tr.bindC(s, p));
    tr.bindYG(p, v.f);
    PublicFold pub(s, v.f);
    Target goal(p, v.f);
    p.c[0] ^= 1;
    CHECK(!checkCommit(v.key, p, v.f, p.c.p));
    p.c[0] ^= 1;
    p.y[0] ^= 1;
    CHECK(!checkProjection(v.j, p, v.f));
    p.y[0] ^= 1;
    goal.gram[0][1]++;
    CHECK(!strcmp(checkInteger(v.dag, p, pub, goal), "integer-Gram"));
    printf("REJECT %s swapped factors, noncanonical, range, lengths, isolated AW JW Gram\n", s.name());
}
static void run(Kind k, int runs, const string &base) {
    Prover job(k);
    auto &s = job.s;
    Verifier ver(s, job.key);
    Proof check(s);
    Bytes first, pub;
    vector<i16> vf(job.vf.n);
    vector<float> u(job.proj.u.n);
    printf("SETUP %s count=%d used=%d committed=%d rows=%d linear=%zu cone=%zu rounds=%d proof=%zu "
           "statement=%zu\n",
           s.name(), s.count(), s.used, s.n, s.rows, job.dag.linear.size(), job.dag.cone.size(), s.bits,
           job.wire.size(), statement(s).size());
    puts("FIELDS,work,engine,trial,input,solve,trace,commit,fs1,j1,j2,gram,fs2,fold,vfold,bind,contract,"
         "rounds,tie,encode,online,total");
    for (int i = 0; i <= runs; i++) {
        for (int order = 0; order < 2; order++) {
            job.run((order + i) % 2 == 0, i);
            if (!order) {
                if (!i) {
                    first = job.wire;
                    pub = statement(s);
                }
                memcpy(vf.data(), job.vf.p, job.vf.size());
                memcpy(u.data(), job.proj.u.p, job.proj.u.size());
            } else {
                CHECK(!memcmp(vf.data(), job.vf.p, job.vf.size()) &&
                      !memcmp(u.data(), job.proj.u.p, job.proj.u.size()));
            }
            CHECK(job.wire == first && pub == statement(s));
        }
        CHECK(decode(check, job.wire));
        auto err = ver.verify(s, check);
        if (err)
            printf("unexpected %s\n", err);
        CHECK(!err);
    }
    printf("PASS %s %d CPU==Metal statements, proofs, J1, Vprime pairs hash=", s.name(), runs + 1);
    printDigest(job.wire);
    printf(" statement=");
    printDigest(pub);
    puts("");
    checkPacked(job);
    job.write(base);
    wireTests(ver, job);
    for (auto fault : {Fault::One, Fault::All, Fault::Regime, Fault::Rebind}) {
        if (fault == Fault::Rebind && !s.prefix)
            continue;
        job.run(false, -1, fault);
        auto err = ver.verify(s, job.p);
        const char *expected = fault == Fault::Rebind                        ? "input-commitment"
                               : fault == Fault::Regime && k != opt::Packing ? "transpose"
                                                                             : "integer-rows";
        CHECK(err && !strcmp(err, expected));
        string tag = fault == Fault::One      ? "one"
                     : fault == Fault::All    ? "all"
                     : fault == Fault::Regime ? "regime"
                                              : "rebind";
        if (fault != Fault::Rebind && s.prefix)
            CHECK(!memcmp(pub.data(), s.anchor.data(), s.anchor.size() * 4));
        printf("REJECT %s regenerated %s at %s\n", s.name(), tag.c_str(), err);
        job.write(base + "-" + tag);
    }
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout, nullptr);
        checkLock();
        if (argc != 4) {
            puts("use python3 ../../scripts/locked.py ./bench auction|flow|ilp trials local-file-prefix");
            return 2;
        }
        int runs = atoi(argv[2]);
        CHECK(runs > 0 && runs <= 99);
        metalInit();
        run(parse(argv[1]), runs, argv[3]);
    }
}
