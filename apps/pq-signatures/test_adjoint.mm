// Compare the verifier's public linear map with two real packed segments.
// This test needs neither the outer proof nor the prover's dense tables.
#include "affine.hpp"
#include "stream.hpp"

int main(int argc, char **argv) try {
    using namespace aggregate;
    require(argc == 2, "test_adjoint PROFILE");
    Fixture fixture(argv[1], false, 32);
    const auto &batch = fixture.batch;
    const auto &dag = fixture.dag;
    auto rel = relation(batch, dag);
    const int k = rel.shape.K, lanes = rel.shape.lanes;
    bands::Reader trace(batch, dag);

    Hash seed("spliff/pq/test-adjoint/v1");
    seed.put(rel.descriptor.cone_sha256);
    vector<F> point(std::bit_width(unsigned(dag.n - 1)));
    for (size_t i = 0; i < point.size(); ++i) {
        array<u64, 3> raw;
        seed.get(raw.data(), sizeof(raw), i * sizeof(raw));
        point[i] = {raw[0] % spliff::PRIME61, raw[1] % spliff::PRIME61, raw[2] % spliff::PRIME61};
    }
    vector<Pair> cols(k);
    cols.front().x = cols.back().y = F::one();
    vector<F> lane(lanes);
    lane.back() = F::one();
    spliff::ScratchTable<F> adj;
    adj.zero(dag.n, true);
    Pair expected = rel.transpose(point, lane, cols, seed, adj), actual{};
    auto r = std::span<const F>(point);
    auto lo = build_eq_fp3(r.first(r.size() / 2));
    auto hi = build_eq_fp3(r.subspan(r.size() / 2));
    vector<u32> w(k * BLOCK_BITS / 32), v(w.size());
    for (int b = 0; b < rel.shape.B_blks; ++b) {
        trace(false, b, w);
        trace(true, b, v);
        int start = b * BLOCK_BITS;
        for (int row = start / lanes; row < dag.n; ++row) {
            int bit = row * lanes + lanes - 1 - start;
            if (bit >= BLOCK_BITS)
                break;
            int first = bit / 32, last = first + (k - 1) * (BLOCK_BITS / 32);
            u32 mask = 1u << (bit % 32);
            if (w[first] & mask)
                expected.x = expected.x + adj[row];
            if (w[last] & mask)
                expected.y = expected.y + adj[row];
            F weight = lo[row % lo.size()] * hi[row / lo.size()];
            if (v[first] & mask)
                actual.x = actual.x + weight;
            if (v[last] & mask)
                actual.y = actual.y + weight;
        }
    }
    trace.finish();
    require(expected == actual, "packed V disagrees with the public linear map on W");
    printf("PASS adjoint %s rows=%d peak_MiB=%.3f\n", batch.name.c_str(), dag.n, peakRssGiB() * 1024);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
