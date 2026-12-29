#include "compact_verify.hpp"
static void checkCompact() {
    using namespace compact;
    CHECK(powq(Psi, 256) == Q - 1 && powq(3, (Q - 1) / 3) != 1);
    CHECK(red(~u128(0)) == (~u128(0)) % Q);
    for (Kind kind : {SHA16, SHA64, BLAKE, SIMON}) {
        Public s(kind);
        descriptor(s);
        CHECK(wireBytes(s) < Limit);
        printf("%s public=%zu proof=%zu\n", s.stem().c_str(), s.bytes.size(), wireBytes(s));
        if (kind == SHA64)
            continue;
        vector<u8> raw(s.bytes.size() * (kind == BLAKE ? 2 : 1));
        if (kind == SIMON) {
            u64 plain[] = {0x6373656420737265, 0x6c6c657661727420, 0x0706050403020100ull,
                           0x0f0e0d0c0b0a0908ull};
            memcpy(raw.data(), plain, 32);
        }
        Witness witness(s, raw);
        if (kind == SHA16) {
            const u8 answer[] = {0x66, 0x68, 0x7a, 0xad, 0xf8, 0x62, 0xbd, 0x77, 0x6c, 0x8f, 0xc1,
                                 0x8b, 0x8e, 0x9f, 0x8e, 0x20, 0x08, 0x97, 0x14, 0x85, 0x6e, 0xe2,
                                 0x33, 0xb3, 0x90, 0x2a, 0x59, 0x1d, 0x0d, 0x5f, 0x29, 0x25};
            CHECK(!memcmp(s.bytes.data(), answer, 32));
        } else if (kind == BLAKE) {
            u8 answer[32];
            blake3_hasher h;
            blake3_hasher_init(&h);
            blake3_hasher_update(&h, raw.data(), 64);
            blake3_hasher_finalize(&h, answer, 32);
            CHECK(!memcmp(s.bytes.data(), answer, 32));
        } else {
            u64 ct[] = {0x49681b1e1e54fe3f, 0x65aa832af84e0bbc};
            CHECK(!memcmp(s.bytes.data(), raw.data(), 16) && !memcmp(s.bytes.data() + 16, ct, 16));
        }
    }
    // Check the lifted B4 product independently against both 31-bit NTTs.
    Key key(Height);
    Digits x(Height), digits(6 * CommitWidth);
    Hash(PC_WIRE_PREFIX "/cuda/compact-kat").get(x.data(), x.size());
    for (auto &v : x)
        v &= 1;
    B4().apply(x.data(), digits.data());
    for (int i = 0; i < 2; i++) {
        vector<u32> expected(PrimeWidth);
        for (int r = 0; r < 256; r++) {
            u32 f[256];
            std::copy_n(&x[r * 256], 256, f);
            key.n[i].ntt(f);
            for (int j = 0; j < PrimeWidth; j++)
                expected[j] =
                    (expected[j] + u64(f[j % 256]) * key.freq[(i * 256 + r) * PrimeWidth + j]) % P[i];
        }
        for (int j = 0; j < PrimeWidth; j += 256) {
            u32 f[256];
            for (int k = 0; k < 256; k++) {
                i64 v = 0;
                for (int u = 5; u >= 0; u--)
                    v = 256 * v + digits[(i * PrimeWidth + j + k) * 6 + u];
                f[k] = (v % P[i] + P[i]) % P[i];
            }
            key.n[i].ntt(f);
            CHECK(std::equal(f, f + 256, expected.begin() + j));
        }
    }
    puts("PASS compact circuit vectors, wire sizes and B4 limbs");
}

int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    try {
        if (argc == 2 && string(argv[1]) == "--check") {
            checkCompact();
            return 0;
        }
        int k = argc > 1 ? std::stoi(argv[1]) : 0;
        compact::require(k >= 0 && k < 4 && argc <= 4 && (argc <= 2 || string(argv[2]) == "A"),
                         "usage: compact_test [0..3 [A [input]]]");
        compact::generate(Kind(k), argc > 3 ? argv[3] : nullptr);
        compact::verifyFiles(Kind(k));
        compact::Public s{Kind(k)};
        s.bytes = compact::read(s.stem() + ".public", s.bytes.size());
        auto proof = compact::read(s.stem() + ".proof", compact::Limit - 1);
        proof[proof.size() - 3] ^= 1;
        try {
            compact::verifyCompact(s, std::move(proof));
        } catch (const std::runtime_error &e) {
            compact::require(string(e.what()) == "Gaussian opening", "wrong rejection");
            puts("Rejected altered terminal response");
            return 0;
        }
        return 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
