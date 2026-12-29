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
        stamp();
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
