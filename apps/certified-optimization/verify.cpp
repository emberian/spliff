#include "wire.hpp"

static bool load(const string &path, Bytes &b) {
    std::ifstream f(path, std::ios::binary);
    return bool(f.read((char *)b.data(), b.size())) && f.peek() == EOF;
}
int main(int argc, char **argv) {
    if (argc < 4 || argc > 5) {
        puts("verify auction|flow|ilp path.public path.proof [timed trials under ../../scripts/locked.py]");
        return 2;
    }
    setbuf(stdout, nullptr);
    int runs = argc == 5 ? atoi(argv[4]) : 0;
    if (argc == 5) {
        checkLock();
        CHECK(runs >= 1 && runs <= 99);
    }
    Statement s(parse(argv[1]));
    Proof proof(s);
    Bytes pub = statement(s), wire(proof.size());
    if (!load(argv[2], pub) || !load(argv[3], wire)) {
        puts("REJECT missing or incorrect byte length");
        return 1;
    }
    if (s.prefix)
        memcpy(s.anchor.data(), pub.data(), s.anchor.size() * 4);
    memcpy(s.pub.data(), pub.data() + s.anchor.size() * 4, s.pub.size() * 8);
    Key k(s.m);
    Verifier v(s, k);
    for (int i = 0; i <= runs; i++) {
        double start = ms();
        if (!decode(proof, wire))
            return 1;
        double d = ms();
        auto e = v.verify(s, proof, runs && i == runs);
        double t = ms();
        if (e) {
            printf("REJECT %s %s\n", s.name(), e);
            return 1;
        }
        if (runs)
            printf("STANDALONE,%s,%d,%.6f,%.6f,%.6f\n", s.name(), i, d - start, t - d, t - start);
    }
    printf("ACCEPT %s bytes=%zu digest=", s.name(), wire.size());
    printDigest(wire);
    puts("");
}
