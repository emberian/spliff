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
// A small, genuinely dense extension-field oracle, with only three nonzero
// columns. Recompute at t=0,1,2, plus every fold, without any pattern LUT.
static void denseCheck(Arm arm, bool cpu) {
    Shape s(false);
    s.m = 65536;
    s.bits = 16;
    Proof p(s, arm);
    memset(p.y.p, 0, p.y.size());
    Shared<u32> v(s.m * 8);
    memset(v.p, 0, v.size());
    Hash("ablation/dense-oracle").get(v.p, 3 * s.m / 8);
    Transcript tr;
    Gate g(p, tr);
    Engine engine(s, cpu, p.weighted());
    engine.prove(g, v);
    auto columns = eq(g.tau + s.bits, 8);
    vector<F> a(3 * s.m);
    for (int c = 0; c < 3; ++c)
        for (int j = 0; j < s.m; ++j) {
            int orig = p.weighted() ? j : (j >> 8) | ((j & 255) << 8);
            a[c * s.m + j] = F::from((v[(c * s.m + orig) / 32] >> (orig % 32)) & 1);
        }
    int n = s.m;
    for (int i = 0; i < s.bits + 8; ++i) {
        bool row = i < s.bits;
        if (i == s.bits) {
            for (int c = 0; c < K; ++c)
                CHECK(p.columns[c] == (c < 3 ? a[c] : F{}));
            n = K;
            a.resize(K);
        }
        auto suffix = eq(g.tau + i + 1, (row ? s.bits : s.bits + 8) - i - 1);
        F sums[3] = {};
        for (int c = 0; c < (row ? 3 : 1); ++c)
            for (int j = 0; j < n / 2; ++j) {
                F x = a[c * n + 2 * j], y = a[c * n + 2 * j + 1];
                F w = p.weighted() ? suffix[j] * (row ? columns[c] : ONE) : ONE;
                for (int m = 0; m < 3; ++m) {
                    F z = x + (y - x) * F::from(m);
                    sums[m] = sums[m] + w * z * (z - ONE);
                }
                a[c * (n / 2) + j] = x + (y - x) * g.r[i];
            }
        for (int m = 0; m < 3; ++m)
            CHECK(sums[m] == p.rounds[i].eval(F::from(m)));
        n /= 2;
        a.resize(n * (row ? 3 : 1));
    }
    CHECK(g.terminal(s.bits) == a[0]);
    printf("DENSE,%s,%s,24,ACCEPT\n", cpu ? "cpu" : "metal",
           arm == Arm::Fast     ? "B"
           : arm == Arm::Direct ? "A"
                                : "BW");
}
