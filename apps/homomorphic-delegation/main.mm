#include "blind.hpp"
#include "delta.hpp"
#include "ratchet.hpp"
#ifdef __linux__
#include "../semvm-contracts/cpu.hpp"
#endif
using namespace delegation;

static Profile parse(int argc, char **argv) {
    require(argc == 4 || argc == 6, "usage: suite seed|tape|delta|stream|all sha|simon PREFIX [t n]");
    string mode = argv[1], circuit = argv[2];
    require(circuit == "sha" || circuit == "simon", "circuit");
    Profile p{Seed, circuit == "simon"};
    if (mode == "seed" || mode == "tape") {
        p.mode = mode == "seed" ? Seed : Tape;
        p.t = p.mode == Seed ? 2 : 3;
        if (argc == 6) {
            require((string(argv[4]) == "2" && string(argv[5]) == "3") ||
                    (string(argv[4]) == "3" && string(argv[5]) == "5"), "threshold");
            p.t = argv[4][0] - '0';
        }
        p.n = 2 * p.t - 1;
    } else {
        require(argc == 4 && (mode == "delta" || mode == "stream"), "mode");
        p.mode = mode == "delta" ? Delta : Stream;
    }
    return p;
}

static void prove(Job &job, ProverWorkspace &ws, const string &prefix) {
    auto p = job.profile;
    auto witness = job.inputs();
    vector<u64> old;
    if (p.mode == Delta) old = edit(job, witness);
    Bytes statement_bytes;
    auto publish = [&](auto &shape, auto c, auto bits, auto blind) {
        job.pins = extract_prefix(shape, c, 1);
        if (p.blind()) share(job, ws.b4_key, bits, blind);
        if (p.mode == Delta) update(job, ws.b4_key, old, bits, blind);
        if (p.mode == Stream) job.extra = checkpoints(job);
        statement_bytes = job.encode();
        return std::move(job.pins);
    };
    auto wire = spliff::prove_cone_zk(ws, job.pub, witness, 0, os_urandom_32(), nullptr, publish);
    save(prefix, std::move(statement_bytes), wire);
}

int main(int argc, char **argv) {
#ifdef SPLIFF_ENABLE_METAL
    @autoreleasepool
#endif
    {
        return run([&] {
            bool all = argc == 4 && string(argv[1]) == "all";
            if (all) require(string(argv[2]) == "sha" || string(argv[2]) == "simon", "circuit");
            Job job(all ? Profile{Seed, string(argv[2]) == "simon", 2, 3} : parse(argc, argv));
            ProverWorkspace ws(job.cone, K, job.pub.shape.total_instances, init_backend(argv[0]));
            if (!all) return prove(job, ws, argv[3]);
            string prefix = argv[3];
            bool sim = job.profile.sim;
            prove(job, ws, prefix + ".seed");
            job.reset({Tape, sim, 3, 5});
            prove(job, ws, prefix + ".tape");
            job.reset({Delta, sim});
            prove(job, ws, prefix + ".delta");
            job.reset({Stream, sim});
            prove(job, ws, prefix + ".stream");
        });
    }
}
