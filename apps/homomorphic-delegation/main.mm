#include "blind.hpp"
#include "delta.hpp"
#include "ratchet.hpp"
using namespace delegation;

static Profile parse(int argc, char **argv) {
    require(argc == 4 || argc == 6, "usage: suite seed|tape|delta|stream sha|simon PREFIX [t n]");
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

int main(int argc, char **argv) {
    @autoreleasepool {
        return run([&] {
            auto p = parse(argc, argv);
            Job job(p);
            auto witness = job.inputs();
            WitnessInputs old;
            if (p.mode == Delta) {
                old = witness;
                int dirty = arc4random_uniform(K);
                job.extra[0] = dirty;
                auto src = witness.priv_in.data() + dirty * job.cone.inputs;
                src[0] ^= 1;
                auto dst = p.sim ? src + job.native.inputs : job.pub.pub.data() + dirty * job.cone.outputs;
                vector<u64> scratch;
                job.native.eval_64lanes(src, 1, nullptr, nullptr, 0, dst, scratch);
            }
            ProverWorkspace ws(job.cone, K, job.pub.shape.total_instances, init_backend(argv[0]));
            Bytes statement_bytes;
            auto publish = [&](auto &shape, auto c, auto bits, auto blind) {
                job.pins = extract_prefix(shape, c, 1);
                if (p.blind()) share(job, ws.b4_key, bits, blind);
                if (p.mode == Delta) update(job, ws.b4_key, old, bits, blind);
                if (p.mode == Stream) job.extra = checkpoints(job);
                statement_bytes = job.encode();
                return job.pins;
            };
            auto wire = spliff::prove_cone_zk(ws, job.pub, witness, 0, os_urandom_32(), nullptr, publish);
            save(argv[3], std::move(statement_bytes), wire);
        });
    }
}
