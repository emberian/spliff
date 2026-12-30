#include "prover.hpp"
#include <sys/resource.h>
#include <unistd.h>
struct PublicFixture {
    u64 fixture_id;
    Digest output;
};
static_assert(sizeof(PublicFixture) == 40);
int main(int argc, char **argv) try {
    check(argc == 6 || argc == 7, "pm60 cone instances K trials|replay output-prefix [resident]");
    bool resident = argc == 7 && string(argv[6]) == "resident";
    check(argc == 6 || resident, "unknown mode");
    bool replay = string(argv[4]) == "replay";
    Cone cone(argv[1]);
    Shape shape(cone, atoi(argv[2]), atoi(argv[3]));
    int trials = atoi(argv[4]);
    string path = argv[5];
    check(replay || (trials > 0 && trials <= 100), "trials");
    Key a = block_key();
#ifdef USE_GPU
    std::unique_ptr<Backend> backend(make_gpu(a));
#else
    std::unique_ptr<Backend> backend(new Host(a));
#endif
    auto p = std::make_unique<Params>();
    params(p.get());
    const bool controlled = getenv("PM60_CONTROL") != nullptr;
    for (int i = 0; controlled || i <= trials; i++) {
        int run = i;
        if (controlled) {
            if (scanf("%d", &run) != 1 || run < -1 || run > trials)
                return 2;
            if (run == -1)
                break;
        }
        double start = now();
        PublicFixture statement{u64(run), {}};
        Digest salt{}, secret{};
        if (replay) {
            auto pub = readfile(path + ".public"), audit = readfile(path + ".audit");
            check(pub.size() == sizeof statement && audit.size() == 32, "audit length");
            memcpy(&statement, pub.data(), pub.size());
            memcpy(salt.data(), audit.data(), 32);
        } else {
            check(getrandom(salt.data(), 32, 0) == 32 && getrandom(secret.data(), 32, 0) == 32, "random");
        }
        Stage stage(cone, shape, *backend, a, statement.fixture_id);
        Coins rng("mask", salt), response("response", secret), blinds("blinds", salt);
        Tape proof;
        Tail tail{};
        blake3_hasher tr;
        double leaf_start;
        {
            std::unique_ptr<Spool> table;
            if (!resident)
                table = std::make_unique<Spool>();
            auto leaf = stage.run(table.get());
            leaf_start = now();
            sumcheck(table.get(), stage, leaf, rng, proof, tr, tail.last);
        }
        double outer = now();
        Column x = cascade(*p, stage, tr, tail, blinds);
        Digest anchor;
        commit_tail(&tr, &tail, anchor.data());
        proof.put(tail);
        if (replay) {
            auto raw = readfile(path + ".proof");
            check(statement.output == stage.output_hash, "output mismatch");
            check(raw.size() > proof.data.size() &&
                      std::equal(proof.data.begin(), proof.data.end(), raw.begin()),
                  "replayed transcript mismatch");
            check(verify(p.get(), anchor.data(), raw.data(), raw.size()), "replayed terminal opening");
            puts("public fixture replay OK");
            return 0;
        }
        int tries = respond(*p, x, anchor, proof, response);
        double finish = now();
        auto &raw = proof.data;
        check(verify(p.get(), anchor.data(), raw.data(), raw.size()), "opening");
        double verified = now();
        for (int j = 0; j < 25; j++) {
            auto &b = raw[(raw.size() - 1) * j / 24];
            b ^= 1 << (j % 8);
            check(!verify(p.get(), anchor.data(), raw.data(), raw.size()), "mutation");
            b ^= 1 << (j % 8);
        }
        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
        if (run) {
            string file = path + "-" + std::to_string(run);
            statement.output = stage.output_hash;
            writefile(file + ".public", &statement, sizeof statement);
            writefile(file + ".audit", salt.data(), 32);
            writefile(file + ".pin", anchor.data(), 32);
            writefile(file + ".proof", raw.data(), raw.size());
        }
        printf("%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%ld,%zu,%d,25\n", run, stage.commit_ms, stage.counts_ms,
               stage.fold_ms, outer - leaf_start, finish - outer, finish - start, verified - finish,
               usage.ru_maxrss, raw.size(), tries);
        fflush(stdout);
    }
    return 0;
} catch (std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
