// Focused tests of V4--V7 on the full SHA16 fixture. Each test starts
// from the accepted inner data; discarded outer rounds are never reused.
#include "io.hpp"
#include "verifier.hpp"
static void reproject(const u32 *w, Projection &j, Proof &p) {
    vector<i8> j2(j.len * K);
    expandSigns(j.j2, j2.data());
    par(K, [&](int col) {
        vector<i32> u(j.len);
        for (int t = 0; t < j.blocks; t++)
            for (int r = 0; r < K; r++) {
                int sum = 0;
                const auto x = w + (col * j.blocks + t) * (L / 32);
                const auto a = j.raw.p + 2 * r * (L / 32);
                for (int k = 0; k < L / 32; k++)
                    sum += __builtin_popcount(x[k] & a[2 * k]) - __builtin_popcount(x[k] & a[2 * k + 1]);
                u[t * K + r] = sum;
            }
        for (int r = 0; r < K; r++) {
            i64 sum = 0;
            for (int i = 0; i < j.len; i++)
                sum += i64(j2[r * j.len + i]) * u[i];
            CHECK(sum >= INT32_MIN && sum <= INT32_MAX);
            p.y[col * K + r] = sum;
        }
    });
}
int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    CHECK(argc == 2);
    Statement s(SHA16);
    bool b = argv[1][0] == 'B';
    readFile("sha16.public", s.pub.data(), 8 * s.pub.size());
    Proof p(s, b);
    vector<u8> wire(p.size());
    readFile(file(s, b), wire.data(), wire.size());
    transfer(p, wire.data(), false);
    std::unique_ptr<Key> key;
    if (!b)
        key.reset(new Key(s.m));
    Dag dag(s.kind);
    circuit(dag, s.kind);
    Fold f(s.m);
    Projection j(s.m);
    Transcript tr;
    j.expand(tr.bindC(s, p));
    tr.bindYG(p, f);
    auto commitOK = [&]() { return b ? checkPlain(p, f) : checkCommit(*key, p, f); };
    auto relation = [&]() { return integerRelation(dag, p, PublicFold(s, f), Target(p, f)); };
    CHECK(relation() == Relation::Good);
    p.z[1337 * T] ^= 1;
    CHECK(!commitOK() && !checkProjection(j, p, f));
    printf("INNER %s 1 Wprime REJECT V4+V5\n", argv[1]);
    p.z[1337 * T] ^= 1;
    Shared<u32> w(s.m * 8), v(s.m * 8);
    trace(s, w, v);
    // Last feed-forward carry only changes the final sum row (-2).
    // The integer verifier reports the moment failures before V8.
    int col = 7, row = (s.n - 1) * s.lanes;
    int at = col * (s.m / 32) + row / 32, delta = 1 - 2 * int(w[at] & 1);
    w[at] ^= 1;
    // Apply the one-bit linear update to C, then derive a fresh J.
    if (b) {
        auto h = plainKey();
        for (int r = 0; r < AROWS; r++) {
            i8 x;
            h.get(&x, 1, (size_t(row / L) * AROWS + r) * L + row % L);
            p.c[col * AROWS + r] += int(x) * delta;
        }
    } else {
        for (int i = 0; i < 2; i++) {
            u32 a[256] = {};
            a[row % 256] = delta > 0 ? 1 : P[i] - 1;
            key->n[i].ntt(a);
            for (int r = 0; r < 1024; r++) {
                auto &x = p.c[col * 2048 + i * 1024 + r];
                x = (x + u64(a[r % 256]) * key->freq[(i * key->rings + row / 256) * 1024 + r]) % P[i];
            }
        }
    }
    Transcript changed;
    j.expand(changed.bindC(s, p));
    reproject(w.p, j, p);
    int dv = -2 * delta;
    u32 oldDiag = p.g[col * K + col];
    for (int c = 0; c < K; c++) {
        int x = v[c * (s.m / 32) + row / 32] & 1;
        p.g[col * K + c] += c == col ? 2 * x * dv + dv * dv : x * dv;
        p.g[c * K + col] = p.g[col * K + c];
    }
    auto refold = [&](Transcript tx) {
        tx.bindYG(p, f);
        f.cpu(w.p, p.z.p, s.m);
        CHECK(validateRanges(s, p) && commitOK() && checkProjection(j, p, f));
    };
    refold(changed);
    CHECK(relation() == Relation::Sum);
    printf("INNER %s 2 carry with updated C,Y,G,Wprime PASS V4+V5 REJECT V6\n", argv[1]);
    p.g[col * K + col] = oldDiag + dv;
    refold(changed);
    CHECK(relation() == Relation::Gram);
    printf("INNER %s 3 carry with changed diagonal PASS V4+V5+V6 REJECT V7\n", argv[1]);
    transfer(p, wire.data(), false);
    w[at] ^= 1;
    Transcript baseline;
    j.expand(baseline.bindC(s, p));
    p.g[3 * K + 19]++;
    p.g[19 * K + 3]++;
    refold(baseline);
    CHECK(relation() == Relation::Gram);
    printf("INNER %s 4 symmetric off-diagonal PASS V4+V5+V6 REJECT V7\n", argv[1]);
}
