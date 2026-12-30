#include "cone.hpp"
#include "commit.hpp"
#include <memory>
// Same vectors as prover/circuit-certificate. Lane zero carries
// the known answer, the remaining lanes exercise independent inputs.
static void known_answer(const string &name, const Cone &cone) {
    vector<u64> words, expected;
    auto bits = [](vector<u64> &v, u64 x, int n) {
        for (int i = 0; i < n; i++)
            v.push_back(x >> i & 1);
    };
    if (name == "sha256" || name == "blake3") {
        for (u32 a : {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                      0x1f83d9abu, 0x5be0cd19u})
            bits(words, a, 32);
        if (name == "sha256") {
            bits(words, 0x61626380, 32);
            words.resize(736);
            bits(words, 24, 32);
            for (u32 a : {0xba7816bfu, 0x8f01cfeau, 0x414140deu, 0x5dae2223u, 0xb00361a3u, 0x96177a9cu,
                          0xb410ff61u, 0xf20015adu})
                bits(expected, a, 32);
        } else {
            for (int j = 0; j < 64; j++)
                bits(words, j, 8);
            for (u64 x :
                 {0xd45c4aea4171ed4eULL, 0xe2463fd26b6088b7ULL, 0x7ddcacebac9caf12ULL, 0x981b51f2c76d4c1fULL})
                bits(expected, x, 64);
        }
    } else if (name == "simon128") {
        bits(words, 0x6373656420737265ULL, 64);
        bits(words, 0x6c6c657661727420ULL, 64);
        bits(expected, 0x49681b1e1e54fe3fULL, 64);
        bits(expected, 0x65aa832af84e0bbcULL, 64);
    } else {
        u64 x = ~u64(0), y = 0x123456789abcdefULL, z = 0x7777777777777777ULL;
        bits(words, x, 64);
        bits(words, y, 64);
        bits(words, z, 64);
        bits(expected, (x * y + z) ^ y, 64);
    }
    check(int(words.size()) == cone.inputs && expected.size() == cone.outputs.size(), "known answer shape");
    Coins coins("lanes", cone.id);
    for (auto &x : words)
        x |= coins.next() & ~u64(1);
    vector<u64> w(cone.rows), v(cone.rows), out(expected.size()), scratch;
    cone.eval64(words.data(), w.data(), v.data(), 0, cone.rows, out.data(), scratch);
    for (size_t j = 0; j < out.size(); j++)
        check((out[j] & 1) == expected[j], "known answer");
    for (int i = 0; i < cone.ties; i++)
        check(w[i] == words[i], "public tie");
}
int main() {
    check(powp(ZETA16, 8) == P60 - 1, "root");
    Coins c("tests", {});
    for (int i = 0; i < 5000; i++) {
        u128 x = i ? (u128(c.next()) << 64) | c.next() : ~u128(0);
        check(reduce60(x) == x % P60, "full width");
    }
    Ring x{};
    for (auto &v : x.a)
        v = c.field();
    Ring copy = x;
    transform(&copy, 0);
    transform(&copy, 1);
    check(!memcmp(&copy, &x, sizeof x), "butterfly round trip");
    array<u64, L> left{}, right{};
    for (int j = 0; j < 8; j++) {
        u64 ref = 0;
        for (int i = 0; i < L; i++) {
            left[i] = j ? c.field() : P60 - 1;
            right[i] = j ? c.field() : P60 - 1;
            ref = (ref + u128(left[i]) * right[i]) % P60;
        }
        check(CpuCommit::dot(left.data(), right.data()) == ref, "full dot");
    }
    auto a = block_key();
    vector<u64> w(L * PANEL), v(L * PANEL);
    for (string name : {"sha256", "blake3", "rv64im", "simon128"}) {
        Cone cone("../cones/" + name + ".cone");
        known_answer(name, cone);
        cone.tile(16, 0, 0, Hash("fixture"), w.data(), v.data(), nullptr);
        printf("%s %d rows\n", cone.name.c_str(), cone.rows);
    }
#ifdef USE_GPU
    std::unique_ptr<Backend> backend(make_gpu(a));
#else
    auto backend = std::make_unique<Host>(a);
#endif
    vector<Image> out(PANEL);
    vector<u32> counts(PANEL * PANEL);
    for (int i = 0; i < 3; i++) {
        double t = now();
        backend->commit(w.data(), out.data());
        double u = now();
        backend->counts(v.data(), PANEL, v.data(), PANEL, counts.data(), true);
        printf("commit %.2f ms, counts %.2f ms\n", u - t, now() - u);
    }
    for (int col : {0, 127, 255}) {
        vector<i32> bits(H);
        for (int r = 0; r < H; r++)
            bits[r] = w[col * L + r / 64] >> (r % 64) & 1;
        auto ref = action(a, bits.data());
        check(!memcmp(&ref, &out[col], sizeof ref), "reference commit");
    }
    for (int i = 0; i < PANEL; i += 17)
        for (int j = 0; j < PANEL; j += 7) {
            unsigned sum = 0;
            for (int l = 0; l < L; l++)
                sum += std::popcount(v[i * L + l] & v[j * L + l]);
            check(sum == counts[i * PANEL + j], "Gram");
        }
    puts("ok");
}
