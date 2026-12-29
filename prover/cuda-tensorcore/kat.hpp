#pragma once
#include "leaf.hpp"
static void knownAnswers() {
    u32 in[24] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f,
                  0x9b05688c, 0x1f83d9ab, 0x5be0cd19, 0x61626380},
        out[8];
    in[23] = 24;
    sha(in, out);
    u32 abc[] = {0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223,
                 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad};
    CHECK(!memcmp(out, abc, sizeof(out)));
    in[8] = 0x80000000;
    in[23] = 0;
    sha(in, out);
    u32 zero[8] = {0xe3b0c442, 0x98fc1c14, 0x9afbf4c8, 0x996fb924,
                   0x27ae41e4, 0x649b934c, 0xa495991b, 0x7852b855};
    CHECK(!memcmp(out, zero, sizeof(out)));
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
    puts("PASS SHA-256(abc/empty), SIMON128/128, BLAKE3(empty), field products and cubic non-residue");
}
