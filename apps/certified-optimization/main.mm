#include "batch.hpp"
#ifdef __linux__
#include "../semvm-contracts/cpu.hpp"
#endif
using namespace opt;

// All three workloads use one arity, rank and backend. A workspace holds
// a reference to its descriptor, so keep that object at a stable address.
// Recompute the layout for every relation. The public keys depend on the
// number of hops, while the transcript and the masking seed are per proof.
class BatchProver {
    bool metal;
    ConeDesc cone;
    std::optional<ProverWorkspace> ws;

    void configure(ConeDesc &&next, const WorkloadShape &s) {
        cone = std::move(next);
        if (!ws || ws->shape.Rank != s.Rank || ws->shape.K != s.K) {
            ws.emplace(cone, s.K, s.total_instances, metal);
            return;
        }
        ws->shape = s;
        auto spec = make_planar_cascade_spec(PlanarHop0Layout(s, 0), s.K, s.bits + 1, 2);
        if (spec.steps.size() != ws->spec_spliff.steps.size())
            ws->pk_spliff = OuterPublicKeys(spec.steps.size(), metal);
        ws->spec_spliff = std::move(spec);
    }

  public:
    explicit BatchProver(bool metal) : metal(metal) {}

    void prove(Kind kind, const string &prefix) {
        Job job(kind);
        auto witness = batch(job);
        configure(std::move(job.circuit.cone), job.pub.shape);
        Bytes statement_bytes;
        B4PrefixBuilder pins;
        if (job.blocks()) pins = [&](auto &shape, auto c, auto, auto) {
            job.pin = extract_prefix(shape, c, job.blocks());
            statement_bytes = job.encode();
            return std::move(job.pin);
        };
        auto proof = spliff::prove_cone_zk(*ws, job.pub, witness, 0, os_urandom_32(), nullptr, pins);
        write_binary_file(prefix + ".cone", job.circuit.bytes);
        if (!job.blocks()) statement_bytes = job.encode();
        save(prefix, std::move(statement_bytes), proof);
    }
};

int main(int argc, char **argv) {
#ifdef SPLIFF_ENABLE_METAL
    @autoreleasepool
#endif
    {
        return run([&] {
            if (argc == 2 && string(argv[1]) == "controls") {
                for (auto k : {Auction, Flow, Packing}) test_circuit(Job(k));
                std::puts("PASS all three CONE1 relations and fault masks");
                return;
            }
            require(argc == 3, "usage: bench auction|flow|ilp|all PREFIX");
            BatchProver prover(init_backend(argv[0]));
            if (string(argv[1]) == "all") {
                for (auto k : {Auction, Flow, Packing})
                    prover.prove(k, string(argv[2]) + "." + Shape(k).name());
            } else {
                prover.prove(parse(argv[1]), argv[2]);
            }
        });
    }
}
