#include "field.hpp"
#include "execution.hpp"
#include <random>
static bool validate(const Dag &d, const u64 *r) {
    vector<u64> in(d.inputs), mem(d.sz), w(d.n);
    for (int j = 0; j < d.inputs; j++)
        in[j] = 0 - ((r[j / 64] >> (j % 64)) & 1);
    return d.run(in.data(), mem.data(), w.data()) && d.checkProducts(r);
}
static void arithmetic() {
    Dag d(20);
    Word a = d.input(0), b = d.input(1);
    auto z = d.mul64x64_128(a, b, 0);
    d.same(z[0], d.input(2));
    d.same(z[1], d.input(3));
    int n = d.n;
    auto x = d.add64(a, b);
    CHECK(d.n - n == 64);
    d.same(x, d.input(4));
    n = d.n;
    auto y = d.sub64(a, b);
    CHECK(d.n - n == 64);
    d.same(y, d.input(5));
    n = d.n;
    int t = d.lt64(a, b);
    CHECK(d.n - n == 64);
    d.same(d.input(6)[0], t);
    auto ab = d.and64(a, b);
    n = d.n;
    auto o = d.or64(a, b, ab);
    CHECK(d.n == n);
    d.same(o, d.input(7));
    d.same(d.xor64(a, b), d.input(8));
    d.same(ab, d.input(9));
    d.same(d.mux64(t, a, b), d.input(10));
    n = d.n;
    d.same(Dag::rsm(a, 32, 32, {6, 0, 63}), d.input(11));
    d.same(Dag::shifted(a, 5, 13), d.input(12));
    d.same(Dag::rsm(a, 0, 0, {3, 6, 3}), d.input(13));
    d.same(Dag::shifted(a, 1, 64), Word{});
    d.same(Dag::shifted(a, 6, 3), d.input(14));
    d.same(Dag::shifted(a, 2, 23), d.input(15));
    CHECK(d.n == n);
    n = d.n;
    auto p = d.u256_add(d.wide(0), d.wide(4));
    CHECK(d.n - n == 256);
    n = d.n;
    d.same(d.u256_sub(p, d.wide(4)), d.wide(0));
    CHECK(d.n - n == 256);
    n = d.n;
    auto lt = d.u256_lt(d.wide(0), d.wide(4));
    CHECK(d.n - n == 256);
    d.same(lt, d.input(16)[0]);
    std::mt19937_64 gen(402);
    for (int i = 0; i < 1024; i++) {
        u64 a = gen(), b = gen();
        if (i < 16) {
            u64 v[] = {0, 1, 1ull << 63, ~0ull};
            a = v[i / 4];
            b = v[i % 4];
        }
        u128 m = u128(a) * b;
        u64 w[20] = {a,
                     b,
                     u64(m),
                     u64(m >> 64),
                     a + b,
                     a - b,
                     a < b,
                     a | b,
                     a ^ b,
                     a & b,
                     std::min(a, b),
                     u64(i64(i32(a))),
                     std::rotr(a, 13),
                     a & 0xc3c3c3c3c3c3c3c3ull,
                     (a << 3) & 0xfffffff8fffffff8ull,
                     a >> 23};
        for (int j = 3; j >= 0; j--)
            if (w[j] != w[4 + j]) {
                w[16] = w[j] < w[4 + j];
                break;
            }
        CHECK(validate(d, w));
        w[3] ^= 1;
        CHECK(!validate(d, w));
    }
    puts("PASS 1024 arithmetic/shift rows, high-half product mutations, 64 and 256-bit counts");
}
static void known() {
    CHECK(weth.size() == 3124);
    CHECK(keccak(weth) ==
          big(unhex("d0a06b12ac47863b5c7be4185c2deaad1c61557033f56c7d4ea74429cbb25e23")));
    CHECK(keccak({}) == big(unhex("c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470")));
    Dag d(72);
    frame(d, false);
    u64 r[108] = {};
    prepare(Mode::Full, 0, r);
    execute(Mode::Full, r);
    auto k1 = big(unhex("c651ee22c6951bb8b5bd29e8210fb394645a94315fe10eff2cc73de1aa75c137"));
    auto k2 = big(unhex("9c35da83f88043b3115f30d93beacec49ca14b6238430bdff196a249c29baa80"));
    CHECK(eq4(r + 44, k1.data()) && eq4(r + 48, k2.data()) && !r[18] && r[19] == 1);
    CHECK(r[36] == 0x30927f74c9de0000 && r[40] == 0x22b1c8c1227a0000 && validate(d, r));
    r[44] ^= 1;
    CHECK(!validate(d, r));
    puts("PASS deployed WETH9 code hash, Anvil addresses, mapping slots, final balances, gas, RETURN, "
         "bad key");
    Dag c(108);
    checked(c);
    prepare(Mode::Spl, 0, r);
    execute(Mode::Spl, r);
    CHECK(validate(c, r));
    for (int i : {0,  1,  5,  14, 23, 31, 37, 44, 48, 52, 53, 66, 75,  83,  84,
                  85, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 101, 102, 103}) {
        u64 prev = r[i];
        r[i] = i == 0 || i == 31 || i == 52    ? 0
               : i == 14 || i == 66 || i == 37 ? prev ^ (1ull << 32)
               : i == 89                       ? 355
                                               : prev ^ 1;
        CHECK(!validate(c, r));
        r[i] = prev;
    }
    std::copy_n(r + 27, 4, r + 79);
    execute(Mode::Spl, r);
    CHECK(validate(c, r) && r[102] == r[9] && r[103] == r[9]);
    puts("PASS ELF writeback and 31 negative header, mint, program, balance and signer checks, "
         "duplicate no-op");
    Dag q(33);
    payment(q);
    for (int i = 0; i < 512; i++) {
        prepare(Mode::Sem, i, r);
        execute(Mode::Sem, r);
        CHECK(validate(q, r));
        r[21] ^= 1;
        CHECK(!validate(q, r));
    }
    prepare(Mode::Sem, 0, r);
    execute(Mode::Sem, r);
    r[3] = r[4] = 1ull << 63;
    r[5] = r[6] = r[7] = 0;
    CHECK(!paymentBook.run(r));
    CHECK(!validate(q, r));
    puts("PASS 512 BLAKE3 one-block references, digest mutations and 2^64 conservation discrepancy");
}
// Independently populate all 180 WPRG words and check literal unfused
// WordAndRows beside the recovered add/sub circuits. No alias in this set.
static void rows() {
    WordRegion program(wprg);
    Dag d(180);
    vector<Word> words(180);
    for (int i = 0; i < 180; i++)
        words[i] = d.input(i);
    program.lower(d, words, -1, false);
    auto keep = file("fixtures/spl_token_transfer_checked_elim.keep");
    WordRegion slab(file("fixtures/spl_token_transfer_checked_elim.slbc"));
    CHECK(slab.words == 86 && slab.ands == 37 && keep.size() == 344);
    Dag reduced(180);
    vector<Word> kept, pins;
    for (int i = 0; i < slab.words; i++)
        kept.push_back(reduced.input(readLE<u32>(&keep[4 * i])));
    for (int i = 0; i < 90; i++)
        pins.push_back(reduced.input(i));
    for (int i = 94; i < 177; i++)
        pins.push_back(reduced.input(i));
    pins.push_back(Dag::constant(1));
    slab.lower(reduced, kept, -1, false);
    slab.tiePorts(reduced, kept, pins);
    Dag fused(108);
    checked(fused);
    u64 raw[108], w[180] = {};
    for (int i = 0; i < 256; i++) {
        prepare(Mode::Spl, i, raw);
        execute(Mode::Spl, raw);
        std::copy_n(raw, 90, w);
        w[90] = 1;
        w[91] = w[83] - 1;
        w[92] = w[89] ^ 355;
        w[93] = w[92] - 1;
        std::copy_n(w, 83, w + 94);
        w[103] = raw[102];
        w[155] = raw[103];
        w[177] = w[0] - 1;
        w[178] = w[31] - 1;
        w[179] = w[52] - 1;
        CHECK(validate(d, w) && validate(reduced, w) && validate(fused, raw));
        w[155] ^= 1;
        raw[103] ^= 1;
        CHECK(!validate(d, w) && !validate(reduced, w) && !validate(fused, raw));
        w[155] ^= 1;
        raw[103] ^= 1;
        w[84] ^= 1;
        raw[84] ^= 1;
        CHECK(!validate(d, w) && !validate(reduced, w) && !validate(fused, raw));
    }
    puts("PASS 256 ELF executions against all 131 literal WPRG, 37 SLBC and fused rows, 512 paired "
         "mutations");
}
static void fieldCheck() {
    u64 p = prime;
    auto power = [&](u64 x, u64 n) {
        u64 y = 1;
        while (n) {
            if (n & 1)
                y = u128(y) * x % p;
            x = u128(x) * x % p;
            n >>= 1;
        }
        return y;
    };
    CHECK(power(5, (p - 1) / 3) != 1);
    F a{p - 1, p - 2, p - 3};
    F x{0, 1, 0};
    CHECK(x * x * x == F::from(5));
    for (int v : {1, 2, 4, 8, -1, -2, -4, -8})
        CHECK(a.times(v) == a * F::from(v));
    puts("PASS cubic field parameter and signed transpose coefficients");
}

// Untimed export of the deterministic public records for crosscheck.py.
int main(int argc, char **argv) {
    if (argc == 4 && string(argv[1]) == "records") {
        int count = std::stoi(argv[3]);
        CHECK(count > 0 && count <= 131072);
        for (int i = 0; i < 4; i++)
            if (string(argv[2]) == names[i]) {
                Mode m = Mode(i);
                vector<u64> r(slots(m));
                for (int t = 0; t < count; t++) {
                    prepare(m, t, r.data());
                    execute(m, r.data());
                    CHECK(fwrite(r.data(), 8, r.size(), stdout) == r.size());
                }
                return 0;
            }
        return 1;
    }
    CHECK(argc == 1);
    fieldCheck();
    rows();
    arithmetic();
    known();
}
