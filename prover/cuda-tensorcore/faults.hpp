#pragma once
#include "verifier.hpp"
static void negative(Statement &s, Proof &p, Verifier &v) {
    auto reject = [&](const char *what, const char *reason = nullptr) {
        auto err = v.verify(s, p);
        CHECK(err);
        if (reason)
            CHECK(!strcmp(reason, err));
        printf("REJECT %s %s at %s\n", s.name(), what, err);
    };
    p.c[1028] ^= 1;
    reject("C");
    p.c[1028] ^= 1;
    p.y[K + 7] ^= 1;
    reject("Y");
    p.y[K + 7] ^= 1;
    p.g[K + 2] ^= 1;
    p.g[2 * K + 1] ^= 1;
    reject("G");
    p.g[K + 2] ^= 1;
    p.g[2 * K + 1] ^= 1;
    p.z[p.z.n / 2] ^= 1;
    reject("Wprime");
    p.z[p.z.n / 2] ^= 1;
    s.pub[0] ^= 1;
    reject("public-input");
    s.pub[0] ^= 1;
    s.pub.back() ^= 1;
    reject("public-output");
    s.pub.back() ^= 1;
    auto &msg = p.rounds.back();
    msg.leading.b ^= 1;
    reject("last-leading", "sumcheck");
    msg.leading.b ^= 1;
    auto saved = p.rounds[0].at0.c;
    p.rounds[0].at0.c = prime;
    reject("noncanonical", "sumcheck");
    p.rounds[0].at0.c = saved;
    p.rounds[7].at1.a ^= 1;
    reject("interior-round", "sumcheck");
    p.rounds[7].at1.a ^= 1;
    std::swap(p.end.x, p.end.y);
    reject("product-preserving-swap", "transpose");
    std::swap(p.end.x, p.end.y);
    i16 old = p.z[0];
    p.z[0] = -32768;
    reject("bound", "range");
    p.z[0] = old;
    // Explicitly exercise each later verifier independently of transcript rejection.
    Transcript tr;
    v.j.expand(tr.bindC(s, p));
    tr.bindYG(p, v.f);
    PublicFold pub(s, v.f);
    Target goal(p, v.f);
    p.c[0] ^= 1;
    CHECK(p.plain ? !checkPlain(p, v.f) : !checkCommit(*v.key, p, v.f));
    p.c[0] ^= 1;
    p.y[0] ^= 1;
    CHECK(!checkProjection(v.j, p, v.f));
    p.y[0] ^= 1;
    pub.v.back() ^= 1;
    CHECK(!checkInteger(v.dag, p, pub, goal));
    pub.v.back() ^= 1;
    goal.linear[0]++;
    CHECK(!checkInteger(v.dag, p, pub, goal));
    goal.linear[0]--;
    goal.gram[0][1]++;
    CHECK(!checkInteger(v.dag, p, pub, goal));
    printf("REJECT %s isolated AW, JW, public output, integer sum and integer Gram faults\n", s.name());
}
