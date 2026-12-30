#include "circuit.hpp"
using namespace opt;
int main(int argc, char **argv) {
    spliff::g_max_threads = 1;
    return run([&] {
        require(argc == 3 || (argc == 4 && string(argv[3]) == "controls"),
                "usage: verify PUBLIC PROOF [controls]");
        Files files(argv[1], argv[2]);
        require(files.pub.size() >= 5 && files.pub[4] <= Packing && files.proof[5] == 0, "profile");
        Job job(Kind(files.pub[4]));
        job.decode(files.pub);
        auto &s = job.pub.shape;
        VerifierWorkspace ws(job.circuit.cone, s.K, s.total_instances);
        auto verify = [&] {
            return spliff::verify_cone_zk(ws, job.pub, files.proof, nullptr, job.blocks() ? &job.pin : nullptr);
        };
        check(verify());
        if (argc == 4) {
            controls(files.proof, verify);
            job.pub.pub[0] ^= 1;
            require(verify() != nullptr, "changed solution");
            job.pub.pub[0] ^= 1;
            if (job.blocks()) {
                job.pin.images[0] ^= 1;
                require(verify() != nullptr, "changed problem");
            }
        }
        std::printf("ACCEPT %s instances=%d\n", job.dag.name(), s.total_instances);
    });
}
