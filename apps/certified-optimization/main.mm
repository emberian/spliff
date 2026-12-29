#include "batch.hpp"
using namespace opt;

int main(int argc, char **argv) {
    @autoreleasepool {
        return run([&] {
            if (argc == 2 && string(argv[1]) == "controls") {
                for (auto k : {Auction, Flow, Packing}) test_circuit(Job(k));
                std::puts("PASS all three CONE1 relations and fault masks");
                return;
            }
            require(argc == 3, "usage: bench auction|flow|ilp PREFIX");
            Job job(parse(argv[1]));
            test_circuit(job);
            auto witness = batch(job);
            auto &s = job.pub.shape;
            ProverWorkspace ws(job.circuit.cone, s.K, s.total_instances, init_backend(argv[0]));
            B4PrefixBuilder pins;
            if (job.blocks()) pins = [&](auto &shape, auto c, auto, auto) {
                job.pin = extract_prefix(shape, c, job.blocks());
                return job.pin;
            };
            auto proof = spliff::prove_cone_zk(ws, job.pub, witness, 0, os_urandom_32(), nullptr, pins);
            write_binary_file(string(argv[2]) + ".cone", job.circuit.bytes);
            save(argv[2], job.encode(), proof);
        });
    }
}
