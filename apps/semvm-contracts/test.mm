#include "state.hpp"
#include <random>
static bool validate(const Dag &d, const u64 *r) {
    vector<u64> mem(d.sz);
    for (int j = 0; j < d.inputs; j++)
        mem[2 + j] = 0 - ((r[j / 64] >> (j % 64)) & 1);
    return d.evaluate(mem.data());
}
static void arithmetic() {
    Dag d(20);
    Word a = d.input(0), b = d.input(1);
    auto z = d.mul64x64_128(a, b, 0);
    CHECK(d.n == 256 + 2 * 64 * 64);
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
        if (i == 15) {
            for (int bit = 0; bit < 256; ++bit) {
                w[bit / 64] ^= 1ull << (bit % 64);
                CHECK(!validate(d, w));
                w[bit / 64] ^= 1ull << (bit % 64);
            }
        }
        w[3] ^= 1;
        CHECK(!validate(d, w));
    }
    puts("PASS 1024 arithmetic/shift rows, high-half mutations, all 256 product and operand bits, 64 and "
         "256-bit counts");
}
static void known() {
    CHECK(weth.size() == 3124);
    CHECK(keccak(weth) == big(unhex("d0a06b12ac47863b5c7be4185c2deaad1c61557033f56c7d4ea74429cbb25e23")));
    CHECK(keccak({}) == big(unhex("c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470")));
    Dag d(72);
    frame(d);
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
    for (Mode mode : {Mode::Full, Mode::Core}) {
        Dag frameDag(72);
        if (mode == Mode::Core) {
            paymentCore(frameDag);
            CHECK(!frameDag.hashBits && !frameDag.sops);
        } else {
            frame(frameDag);
            CHECK(frameDag.hashBits == 2 * 104992);
        }
        for (int side : {0, 4}) {
            prepare(mode, 0, r);
            execute(mode, r);
            u64 other[4] = {0x12345678};
            put4(r + 20 + side, accountKey(mode, other));
            put4(r + 44 + side, accountKey(mode, other));
            r[28 + side] = r[52 + side] = ~0ull;
            if (!side)
                r[68] = r[52];
            transfer(r);
            CHECK(!validate(frameDag, r));
        }
        prepare(mode, 0, r);
        std::fill_n(r + 32, 4, ~0ull);
        execute(mode, r);
        CHECK(r[40] == r[8] - 1 && !r[41] && !r[42] && !r[43] && validate(frameDag, r));
        r[8] = 1;
        execute(mode, r);
        CHECK(!r[40] && !r[41] && !r[42] && !r[43] && validate(frameDag, r));
        r[64] = 1;
        CHECK(!validate(frameDag, r));
    }
    puts("PASS WETH9 and direct Core reject victim and recipient substitution, accept wrapping ADD");
    if (getenv("SPL_TOKEN_ELF")) {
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
    } else
        puts("SKIP SPL Token ELF tests (set SPL_TOKEN_ELF)");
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
static void thetaCounts() {
    Dag d(1);
    Word bits = d.input(0);
    for (int n : {5, 10})
        d.parity(std::span(bits).first(n));
    vector<u64> mem(d.sz);
    auto ids = d.witnessRows();
    for (unsigned base = 0; base < 1024; base += 64) {
        array<u64, 64> in{};
        for (int bit = 0; bit < 10; ++bit)
            for (int lane = 0; lane < 64; ++lane)
                in[bit] |= u64(((base + lane) >> bit) & 1) << lane;
        std::copy(in.begin(), in.end(), mem.begin() + 2);
        CHECK(d.evaluate(mem.data()));
        for (auto op : d.ops) {
            for (int j = 1; j <= op.width; ++j)
                CHECK(mem[ids[op.w + j - 1]] == mem[op.out + j]);
            for (int lane = 0; lane < 64; ++lane) {
                int count = 0;
                for (int j = 0; j <= op.width; ++j)
                    count |= ((mem[op.out + j] >> lane) & 1) << j;
                CHECK(count == std::popcount((base + lane) & ((1u << op.count) - 1)));
            }
        }
    }
    puts("PASS 5- and 10-input bit-sliced counts and carries across 1,024 inputs");
}
static void wordGuards() {
    for (auto tag : {SemProgram::Trap, SemProgram::Not, SemProgram::HashRead, SemProgram::HashAlloc}) {
        SemProgram book;
        book.code.clear();
        book.next = 17;
        book.fuel = 1;
        int dst = book.emit(tag, 3, 12);
        if (tag == SemProgram::Not)
            book.emit(SemProgram::Trap, dst);
        Dag d(33);
        book.lower(d);
        for (u64 a : {0ull, 1ull, 2ull, 1ull << 63, ~1ull, ~0ull}) {
            u64 r[33] = {};
            r[3] = a;
            bool ok = book.run(r);
            CHECK(validate(d, r) == ok);
        }
    }
    puts("PASS SemVM full-width Not, Trap and hash handles");
}
static void fieldCheck() {
    using F = spliff::Fp3;
    constexpr auto prime = spliff::PRIME61;
    for (i128 v : {std::numeric_limits<i128>::min(), std::numeric_limits<i128>::max(), -i128(prime), i128(0),
                   i128(-1), i128(prime) * prime + 1}) {
        i128 residue = v % prime;
        CHECK(spliff::fp61_from_signed(v) == u64(residue < 0 ? residue + prime : residue));
    }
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

// Independently pack the ordered balance vectors from a stream of
// little-endian pre/post word pairs. No circuit execution or proof input.
static void balanceRoots(Mode mode, int count) {
    int words = mode == Mode::Sem || mode == Mode::Spl ? 2 : 8;
    int lanes = count / K;
    CHECK(count == K * lanes && std::has_single_bit(unsigned(lanes)) && lanes >= 8 && lanes <= 512);
    int blocks = (lanes * words * 64 + H - 1) / H;
    int height = 2 * blocks * H;
    vector<u32> packed(size_t(height) * K / 32);
    for (int row = 0; row < count; ++row) {
        for (int side = 0; side < 2; ++side) {
            size_t first = size_t(row / lanes) * height + side * blocks * H + row % lanes;
            for (int j = 0; j < words; ++j) {
                u64 amount;
                CHECK(fread(&amount, sizeof(amount), 1, stdin) == 1);
                for (int i = 0; i < 64; ++i) {
                    size_t k = first + (64 * j + i) * lanes;
                    packed[k / 32] |= u32((amount >> i) & 1) << (k % 32);
                }
            }
        }
    }
    CHECK(getchar() == EOF);
    spliff::SharedBlockB4Key key(7, false);
    Shared<u32> w(K * H / 32), wt(w.n), c(K * 512 * 7);
    spliff::B4Prefix prefix;
    vector<i64> coins(K * 14 * 256);
    vector<i32> noise(coins.size());
    for (int b = 0; b < 2 * blocks; ++b) {
        for (int a = 0; a < K; ++a)
            std::copy_n(&packed[(size_t(a) * height + b * H) / 32], H / 32, &w[a * H / 32]);
        key.commit_blocks(w, K, c, true, wt);
        spliff::CdtGaussianSampler cdt(contract::stateCoins(b, {w.p, w.n}));
        cdt.fill_gaussian(coins.data(), coins.size(), 7);
        std::copy(coins.begin(), coins.end(), noise.begin());
        for (int a = 0; a < K; ++a)
            key.add_mlwe_blinding(&noise[a * 14 * 256], &c[a * 512 * 7]);
        prefix.images.insert(prefix.images.end(), c.p, c.p + c.n);
    }
    auto roots = contract::stateRoots(prefix, lanes);
    CHECK(fwrite(roots.data(), 1, 64, stdout) == 64);
    CHECK(fwrite(prefix.images.data(), 4, prefix.images.size(), stdout) == prefix.images.size());
}

// Check sampled executions across both block and column boundaries,
// including every zero-padded row, against direct single-record inputs.
static void checkPacking(const Statement &s, Trace &data) {
    vector<u32> band(Trace::bandBytes / sizeof(u32));
    CHECK(data.scratch.size() * sizeof(u64) <= Trace::scratchLimit);
    // Keep just the sampled reference evaluations. Poison the caller's
    // buffer between visits to detect reads that rely on fresh zeroes.
    const int records[] = {0, s.lanes - 1, s.lanes, 63, 64, s.count() - 1};
    vector<vector<u64>> refs;
    for (int record : records) {
        auto &mem = refs.emplace_back(s.d.sz);
        for (int j = 0; j < s.inputs; ++j)
            mem[2 + j] = 0 - ((s.row(record)[j / 64] >> (j % 64)) & 1);
        CHECK(s.d.evaluate(mem.data()));
    }
    for (bool v : {true, false}) {
        const auto &ids = v ? s.d.v : data.witness;
        Hash first("test/trace");
        for (int b = 0; b < data.blocks; ++b) {
            std::fill(band.begin(), band.end(), ~0u);
            data(v, b, band);
            if (!b) first.bytes(band.data(), Trace::bandBytes);
            for (size_t i = 0; i < refs.size(); ++i) {
                int record = records[i];
                for (int j = 0; j < data.rowsPerBlock; ++j) {
                    int row = b * data.rowsPerBlock + j;
                    int pos = record / s.lanes * H + j * s.lanes + record % s.lanes;
                    u32 bit = (band[pos / 32] >> (pos % 32)) & 1;
                    CHECK(bit == (row < int(ids.size()) ? refs[i][ids[row]] & 1 : 0));
                }
            }
        }
        std::fill(band.begin(), band.end(), 0);
        data(v, 0, band);
        Hash repeat("test/trace");
        repeat.bytes(band.data(), Trace::bandBytes);
        CHECK(first.digest() == repeat.digest());
    }
}

// The packed SPL relation can be tested with independent arithmetic
// even when the separate ELF execution fixture is unavailable.
static void splPacking() {
    Statement s(Mode::Spl, 256);
    s.generate();
    par(K, [&](int col) {
        for (int j = 0; j < s.lanes; ++j) {
            u64 *r = s.row(col * s.lanes + j);
            bool alias = j % 2;
            if (alias) std::copy_n(r + 27, 4, r + 79);
            auto &b = serializeAccounts(r, alias);
            if (j < 4) {
                Buffer fresh;
                fresh.encode(r, alias);
                CHECK(fresh.b == b.b);
            }
            b.parse(r);
            r[101] = r[100] - 105;
            r[102] = r[106] = alias ? r[9] : r[9] - r[83];
            r[103] = r[107] = alias ? r[9] : r[61] + r[83];
            r[104] = r[9];
            r[105] = r[61];
            if (!alias) {
                b.set(160, r[102]);
                b.set(21088, r[103]);
            }
        }
    });
    Trace data(s);
    checkPacking(s, data);
    puts("PASS SPL packing with 65,536 arithmetic and duplicate-account records");
}

// Native fixture records for the independent arithmetic audit only.
int main(int argc, char **argv) {
    if (argc == 2 && string(argv[1]) == "spl-packing") {
        splPacking();
        return 0;
    }
    if (argc == 4 && string(argv[1]) == "trace") {
        for (int i = 0; i < 4; ++i) {
            if (argv[2] != string(names[i])) continue;
            Statement s(Mode(i), std::stoi(argv[3]));
            s.generate();
            s.run();
            contract::Public pub(s);
            pub.pack();
            pub.memory();
            for (int i = 0; i < s.words; ++i)
                if (!s.hidden(i))
                    for (int t = 0; t < s.count(); ++t)
                        CHECK(pub.get(i, t) == s.row(t)[i]);
            auto rel = contract::relation(pub, pub.digest());
            Trace data(s);
            CHECK(data.blocks == rel.shape.B_blks);
            checkPacking(s, data);
            size_t bytes = Trace::bandBytes + data.scratch.capacity() * sizeof(u64)
                         + data.witness.capacity() * sizeof(int) + data.needed.capacity()
                         + data.selected.capacity() * sizeof(Dag::Op);
            CHECK(bytes <= (24u << 20));
            printf("PASS trace %s count=%d blocks=%d band_bytes=%zu trace_bytes=%zu digits_bytes=%zu\n",
                   s.name(), s.count(), rel.shape.B_blks, Trace::bandBytes, bytes, rel.witness_digit_bytes());
            return 0;
        }
        return 1;
    }
    if (argc == 4 && (string(argv[1]) == "records" || string(argv[1]) == "roots")) {
        int count = std::stoi(argv[3]);
        CHECK(count > 0 && count <= 131072);
        for (int i = 0; i < 4; i++)
            if (string(argv[2]) == names[i]) {
                Mode m = Mode(i);
                if (string(argv[1]) == "roots") {
                    balanceRoots(m, count);
                    return 0;
                }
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
#ifdef __linux__
    // Alternate tiny and full batches to exercise worker handoff.
    for (int round = 0; round < 10000; ++round) {
        int n = round % 2 ? 24 : 2;
        array<std::atomic<int>, 24> calls{};
        par(n, [&](int i) { CHECK(0 <= i && i < n); ++calls[i]; });
        for (int i = 0; i < n; ++i) CHECK(calls[i] == 1);
    }
    puts("PASS 10,000 alternating short and full worker batches");
#endif
    fieldCheck();
    thetaCounts();
    wordGuards();
    if (getenv("SPL_TOKEN_ELF"))
        rows();
    arithmetic();
    known();
}
