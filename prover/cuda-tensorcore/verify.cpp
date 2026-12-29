#include "io.hpp"
#include "faults.hpp"
#include "kat.hpp"
int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    CHECK(argc >= 4);
    knownAnswers();
    int k = atoi(argv[1]), trials = atoi(argv[3]);
    CHECK(k >= 0 && k < 4);
    Statement s{Kind(k)};
    bool b = argv[2][0] == 'B';
    readFile(string(s.name()) + ".public", s.pub.data(), 8 * s.pub.size());
    Proof p(s, b);
    vector<u8> wire(p.size());
    readFile(file(s, b), wire.data(), wire.size());
    printf("READ %s %s %zu %s\n", s.name(), argv[2], wire.size(), fingerprint(wire).c_str());
    std::unique_ptr<Key> key;
    if (!b)
        key.reset(new Key(s.m));
    Verifier v(s, key.get());
    for (int i = 0; i <= trials; i++) {
        double start = ms();
        transfer(p, wire.data(), false);
        double d = ms();
        auto err = v.verify(s, p);
        if (err)
            fprintf(stderr, "Verifier failed at %s\n", err);
        CHECK(!err);
        printf("VERIFY %s %s %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", s.name(), argv[2], i, d - start,
               v.times[0], v.times[1], v.times[2], v.times[3], v.times[4], ms() - start);
    }
    if (argc < 5)
        negative(s, p, v);
    puts("VERIFIED");
}
