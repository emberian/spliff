#include "blind.hpp"
#include "delta.hpp"
#include "ratchet.hpp"
using namespace delegation;

static bool consistent(const Job &job) {
    if (job.profile.blind()) return honest(job);
    if (job.profile.mode == Delta) return changed_one(job);
    return job.extra == checkpoints(job);
}

int main(int argc, char **argv) {
    spliff::g_max_threads = 1;
    return run([&] {
        require(argc == 3 || (argc == 4 && string(argv[3]) == "controls"),
                "usage: verify PUBLIC PROOF [controls]");
        Files files(argv[1], argv[2]);
        BitReader reader(files.pub.data(), files.pub.size());
        Job job(Profile::read(reader));
        job.read(reader, files.pub);
        require(files.proof[5] == 0 && consistent(job), "delegation statement");
        VerifierWorkspace ws(job.cone, K, job.pub.shape.total_instances);
        auto verify = [&] { return spliff::verify_cone_zk(ws, job.pub, files.proof, nullptr, &job.pins); };
        check(verify());
        if (argc == 4) {
            controls(files.proof, verify);
            job.pins.images[0] ^= 1;
            require(verify() != nullptr, "changed commitment");
            job.pins.images[0] ^= 1;
            if (job.profile.blind()) {
                for (int i = 0; i < job.profile.n; ++i) {
                    auto &v = job.extra[i * job.words() + (i % 2) * job.cw() / 2];
                    v ^= 1;
                    require(!consistent(job), "worker control");
                    v ^= 1;
                }
                job.extra.resize((job.profile.t - 1) * job.words());
                require(!consistent(job), "insufficient quorum");
            } else if (job.profile.mode == Stream) {
                for (int i = 1; i < epochs; ++i) {
                    auto left = job.extra.begin() + (i - 1) * 8;
                    std::swap_ranges(left, left + 8, left + 8);
                    require(!consistent(job), "epoch order");
                    std::swap_ranges(left, left + 8, left + 8);
                }
            } else {
                job.pins.images[((job.extra[0] + 1) % K) * job.cw()] ^= 1;
                require(!consistent(job), "second dirty column");
            }
            std::puts("PASS delegation controls");
        }
        std::printf("ACCEPT %s mode=%u t=%u n=%u\n", job.cone.key.c_str(),
                    job.profile.mode, job.profile.t, job.profile.n);
    });
}
