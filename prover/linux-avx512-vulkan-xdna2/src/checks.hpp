#pragma once
#include "verifier.hpp"
#include "school.hpp"
static void knownAnswers() {
    u32 in[24] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f,
                  0x9b05688c, 0x1f83d9ab, 0x5be0cd19, 0x61626380},
        out[8];
    in[23] = 24;
    sha(in, out);
    u32 abc[] = {0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223,
                 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad};
    CHECK(!memcmp(out, abc, sizeof(out)));
    u64 xy[] = {0x6373656420737265, 0x6c6c657661727420}, rs[2];
    simon(xy, rs);
    CHECK(rs[0] == 0x49681b1e1e54fe3f && rs[1] == 0x65aa832af84e0bbc);
    blake3_hasher h;
    blake3_hasher_init(&h);
    u8 hash[32], empty[] = {0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d,
                            0xea, 0x36, 0xdc, 0xc9, 0x49, 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1,
                            0x12, 0xb7, 0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62};
    blake3_hasher_finalize(&h, hash, 32);
    CHECK(!memcmp(hash, empty, 32));
    u64 e = (prime - 1) / 3, base = 5, res = 1;
    for (; e; e /= 2) {
        if (e & 1)
            res = u128(base) * res % prime;
        base = u128(base) * base % prime;
    }
    CHECK(res != 1);
    Sample s(Hash(PC_WIRE_PREFIX "/fieldTest"));
    for (int i = 0; i < 4096; i++) {
        F x = s.field(), y = s.field(), z = x * y;
        array<u64, 3> a = {x.a, x.b, x.c}, b = {y.a, y.b, y.c}, c = {};
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                c[(j + k) % 3] = (c[(j + k) % 3] + u128(a[j]) * b[k] * (j + k >= 3 ? 5 : 1)) % prime;
        CHECK(z.a == c[0] && z.b == c[1] && z.c == c[2]);
    }
    puts("PASS SHA-256(abc), SIMON128/128, BLAKE3(empty), field products and cubic non-residue");
}
// Validate every packed cone bit via the integer equations, including
// all primary sources and the low/high carry dependencies.
static void checkTrace(const Statement &s, const Dag &d, const u32 *w, const u32 *v) {
    par(K, [&](int col) {
        using Block = array<i16, 64>;
        vector<Block> wires(d.size());
        wires[1].fill(1);
        for (int q = 0; q < d.words; q++) {
            auto read = [&](const u64 *p, int j, int stride) {
                return p[(col * stride + j) * d.words + q];
            };
            for (int j = 0; j < d.inputs; j++) {
                u64 x = read(s.pub.data(), j, d.inputs + d.outputs);
                for (int k = 0; k < 64; k++)
                    wires[2 + j][k] = (x >> k) & 1;
            }
            for (int j = 0; j < d.n; j++) {
                u64 x = read((const u64 *)w, j, d.n);
                if (!d.sim && j < d.inputs)
                    CHECK(x == read(s.pub.data(), j, d.inputs + d.outputs));
                for (int k = 0; k < 64; k++)
                    wires[d.wbase + j][k] = (x >> k) & 1;
            }
            for (int i = 0; i < int(d.ops.size()); i++) {
                auto &op = d.ops[i];
                auto &a = wires[d.base + i];
                a.fill(0);
                for (int j = 0; j < op.count; j++)
                    for (int k = 0; k < 64; k++)
                        a[k] += op.scale[j] * wires[op.src[j]][k];
                for (auto x : a)
                    CHECK(x == 0 || x == 1);
            }
            for (int j = 0; j < d.n; j++) {
                u64 x = read((const u64 *)v, j, d.n);
                for (int k = 0; k < 64; k++)
                    CHECK(wires[d.v[j]][k] == int((x >> k) & 1));
            }
            for (int j = 0; j < d.outputs; j++) {
                u64 x = read(s.pub.data(), j + d.inputs, d.inputs + d.outputs);
                for (int k = 0; k < 64; k++)
                    CHECK(wires[d.out[j]][k] == int((x >> k) & 1));
            }
        }
    });
}
static void checkJ(const Projection &j, const u32 *w, const Proof &p) {
    par(K, [&](int col) {
        vector<i32> u(j.len);
        for (int h = 0; h < j.blocks; h++)
            for (int i = 0; i < K; i++) {
                int z = 0;
                for (int k = 0; k < 128; k++) {
                    u32 word = w[(col * j.blocks + h) * 128 + k];
                    int pos = 2 * (128 * i + k);
                    z += std::popcount(j.raw[pos] & word) - std::popcount(j.raw[pos + 1] & word);
                }
                CHECK(j.u[col * j.len + h * K + i] == float(z));
                u[h * K + i] = z;
            }
        for (int i = 0; i < K; i++) {
            i64 a = 0;
            for (int k = 0; k < j.len; k += 32) {
                int pos = (i * j.len + k) / 16;
                u32 x = j.j2[pos], y = j.j2[pos + 1];
                for (int l = 0; l < 32; l++)
                    a += i64(u[k + l]) * (int((x >> l) & 1) - int((y >> l) & 1));
            }
            CHECK(a == p.y[col * K + i]);
        }
    });
}
static void checkFolds(const Fold &f, const u32 *w, const i16 *z) {
    par(256, [&](int task) {
        for (int i = task * (f.m / 256); i < (task + 1) * (f.m / 256); i++) {
            i16 sum[T] = {};
            for (int j = 0; j < K; j++)
                if ((w[j * (f.m / 32) + i / 32] >> (i % 32)) & 1)
                    for (int l = 0; l < T; l++)
                        sum[l] += f.alpha[T * j + l];
            CHECK(!memcmp(sum, z + i * T, sizeof(sum)));
        }
    });
}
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
    CHECK(!checkCommit(v.key, p, v.f));
    p.c[0] ^= 1;
    p.y[0] ^= 1;
    CHECK(!checkProjection(v.j, p, v.f));
    p.y[0] ^= 1;
    pub.v.back() ^= 1;
    CHECK(!checkInteger(v.dag, p, pub, goal));
    pub.v.back() ^= 1;
    goal.gram[0][1]++;
    CHECK(!checkInteger(v.dag, p, pub, goal));
    printf("REJECT %s isolated AW, JW, public output and integer Gram faults\n", s.name());
}
