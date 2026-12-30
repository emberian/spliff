// The first opening must not depend on how its tables are held. Prove the
// hash-test relation with a fixed seed three ways: bridge weights for every
// ring at once, tiles of 4,096 rings, and tiles of 64 rings with nine
// sumcheck rounds answered from tiles. All three proofs must be identical.
#include "affine.hpp"
#include "stream.hpp"

int main(int argc, char **argv) try {
    using namespace aggregate;
    require(argc == 2, "test_tiles LANES");
    int lanes = atoi(argv[1]);
    require(lanes >= 1 && lanes <= 30, "lanes");
    CompiledDag dag;
    pq_circuits::WorkloadBatch batch;
    {
        Symbolic<Record::Count> count;
        runHashTest(count);
        dag = count.finalize();
        dag.link_man_bits = 256;
    }
    batch.hash_test = true;
    batch.name = "tiles";
    batch.cfg = {64, 7, 17};
    batch.lanes_per_col = lanes;
    batch.initDims(dag, true);
    Hash stream("spliff/pq/test-tiles/v1");
    stream.put(lanes);
    u64 at = 0;
    auto draw = [&] {
        array<u8, 32> x;
        stream.get(x.data(), 32, at);
        at += 32;
        return x;
    };
    // Adjacent columns share a private message in every lane.
    vector<array<u8, 32>> msg(lanes);
    for (int c = 0; c < 64; ++c) {
        if (!(c % 2))
            batch.active_even_links.push_back(c);
        for (int l = 0; l < lanes; ++l) {
            if (!(c % 2))
                msg[l] = draw();
            array<u8, 32> data{};
            auto seed = draw();
            std::copy_n(seed.data(), 16, data.begin());
            pq_native::lx_th(false, data.data(), nullptr, {}, msg[l].data(), 32, data.data() + 16);
            pq_circuits::putBytes(batch.inst_priv_bits[c * lanes + l].data(), 0, msg[l].data(), 32);
            pq_circuits::putBytes(batch.inst_pub_bits[c * lanes + l].data(), 0, data.data(), 32);
        }
    }
    auto rel = relation(batch, dag);
    auto seed = draw();
    vector<u8> first;
    const int settings[3][2] = {{0, 0}, {4096, 0}, {64, 9}};
    for (const auto &[tile, rounds] : settings) SPLIFF_AUTORELEASEPOOL {
        bool metal = false;
#ifdef SPLIFF_ENABLE_METAL
        metal = tile == 64 && !getenv("SPLIFF_CPU");
        if (metal) spliff::metal_ctx().init("../../prover/libspliff/kernels.metal");
#endif
        bands::Reader trace(batch, dag);
        spliff::ProverWorkspace ws(rel, metal);
        ws.compact_digits = tile != 0;
        ws.opening_tile_rings = tile;
        ws.opening_rounds = rounds;
        auto proof = spliff::prove_streamed_zk(ws, std::ref(trace), nullptr, nullptr, seed).serialize();
        trace.finish();
        require(trace.generations >= 5, "trace generations");
        spliff::VerifierWorkspace checker(rel);
        if (auto err = spliff::verify_streamed_zk(checker, proof))
            throw std::runtime_error(err);
        if (first.empty())
            first = proof;
        require(proof == first, "proof depends on the tile size");
    }
    printf("PASS tiles lanes=%d blocks=%d peak_MiB=%.3f\n", lanes, rel.shape.B_blks,
           peakRssGiB() * 1024);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
