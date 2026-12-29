#include "affine.hpp"
#ifndef CHECK_ONLY
#include "stream.hpp"
#endif
#include <spliff/public_wire.hpp>

namespace aggregate {
#ifdef CHECK_ONLY
static void verify(const WorkloadBatch &batch, const CompiledDag &dag, const string &path) {
    require(std::filesystem::file_size(path) <= 1 << 24, "proof size");
    auto proof = spliff::read_binary_file(path);
    auto rel = relation(batch, dag);
    spliff::VerifierWorkspace ws(rel);
    spliff::VerifyTimings tm{};
    if (auto err = spliff::verify_streamed_zk(ws, proof, &tm))
        throw std::runtime_error(err);
    printf("PASS %s verify_ms=%.3f public_replay=0 peak_MiB=%.3f\n", batch.name.c_str(),
           tm.total_verify_ms, peakRssGiB() * 1024);
}
#else
// Standalone trace check. It never emits a proof or calls a verifier.
// The four sweeps follow the prover's order of visits: W for the
// commitment, W for the projection, V for the Gram matrix, then W and V
// together for the fold. Every visit must return the same bits.
static void checkTrace(const Fixture &fixture) {
    auto &wb = fixture.batch;
    auto rel = relation(wb, fixture.dag);
    bands::Reader trace(wb, fixture.dag);
    vector<u32> block(wb.cfg.K * BLOCK_BITS / 32);
    require(2 * wb.link_man_rows <= BLOCK_BITS, "link block");
    auto bit = [&](int a, int r) { return (block[a * (BLOCK_BITS / 32) + r / 32] >> (r % 32)) & 1; };
    array<array<u8, 32>, 2> seen{};
    array<double, 4> sweep_ms{};
    for (int sweep = 0; sweep < 4; ++sweep) {
        double start = ms();
        Hash digest[2] = {Hash("spliff/pq/trace-check/v1"), Hash("spliff/pq/trace-check/v1")};
        for (int b = 0; b < rel.shape.B_blks; ++b)
            for (int v = 0; v < 2; ++v) {
                if (sweep < 3 && v != (sweep == 2))
                    continue;
                trace(v, b, block);
                digest[v].bytes(block.data(), block.size() * sizeof(u32));
                if (sweep == 0) {
                    int lanes = wb.lanes_per_col;
                    int lo = b * BLOCK_BITS;
                    int hi = std::min(lo + BLOCK_BITS, lanes * fixture.dag.priv_bits);
                    for (int a = 0; a < wb.cfg.K; ++a)
                        for (int i = lo; i < hi; ++i)
                            require(bit(a, i - lo) == wb.privateBit(a * lanes + i % lanes, i / lanes),
                                    "packed private input");
                }
                if (sweep == 0 && b == 0)
                    for (auto [p, a, q, c] : rel.bus.links) {
                        auto &src = rel.bus.rows.at(p);
                        auto &dst = rel.bus.rows.at(q);
                        for (size_t i = 0; i < src.size(); ++i)
                            require(bit(a, src[i]) == bit(c, dst[i]), "private chain link");
                    }
            }
        for (int v = 0; v < 2; ++v) {
            if (sweep < 3 && v != (sweep == 2))
                continue;
            if (sweep == 0 || sweep == 2)
                seen[v] = digest[v].digest();
            require(seen[v] == digest[v].digest(), "packed trace differs between passes");
        }
        sweep_ms[sweep] = ms() - start;
    }
    trace.finish();
    require(trace.generations == 1, "trace generations");
    printf("PASS trace %s rows=%d blocks=%d trace_generations=%d trace_ms=%.3f "
           "sweep_ms=%.0f,%.0f,%.0f,%.0f trace_scratch_bytes=0 peak_MiB=%.3f\n",
           wb.name.c_str(), fixture.dag.n, rel.shape.B_blks, trace.generations, trace.generation_ms,
           sweep_ms[0], sweep_ms[1], sweep_ms[2], sweep_ms[3], peakRssGiB() * 1024);
}

static void checkShapes() {
    for (auto kind :
         {CircuitKind::SLH_DSA_SHA2_128S, CircuitKind::LEANXMSS_BLAKE3, CircuitKind::LEANXMSS_SHA256}) {
        auto dag = dimensions(kind);
        for (int n : {8, 64, 1408}) {
            if ((kind == CircuitKind::SLH_DSA_SHA2_128S) != (n != 1408))
                continue;
            Statement s{};
            s.kind = kind;
            s.records.resize(n);
            WorkloadBatch wb(s, dag);
            auto rel = relation(wb, dag);
            auto sp = rel.spec();
            require(rel.shape.m_padded == wb.m && rel.shape.bits == wb.bits &&
                        rel.shape.Rank == wb.cfg.kappa && sp.kb_leaf == 20,
                    "profile shape");
            for (size_t i = 0; i < sp.steps.size(); ++i) {
                auto &step = sp.steps[i];
                int vars =
                    3 + std::bit_width(unsigned(step.r_col - 1)) + std::bit_width(unsigned(step.m_cols - 1));
                require(vars <= spliff::PlanarLibraBankLayout::capacity(i), "mask bank capacity");
            }
            auto h = rel.layout();
            printf("PASS shape %s rows=%d lanes=%d blocks=%d leaf=%d hop0_rings=%d c_rings=%d z_rings=%d "
                   "hop0_vars=%d witness_digit_bytes=%zu packed_bytes=%zu\n",
                   wb.name.c_str(), dag.n, wb.lanes_per_col, rel.shape.B_blks, sp.kb_leaf, h.total_rings,
                   h.r_u1_c, h.r_z,
                   3 + std::bit_width(unsigned(sp.steps[0].r_col - 1)) +
                       std::bit_width(unsigned(sp.steps[0].m_cols - 1)),
                   rel.witness_digit_bytes(), bands::Reader::bytes(wb));
        }
    }
}

// The prover holds the digits of the first opening table in memory for the
// whole proof. Refuse a profile that needs more than the limit, which
// PQ_RAM_LIMIT_GIB changes.
static void requireMemoryBudget(const spliff::StreamedRelation &rel) {
    const char *text = getenv("PQ_RAM_LIMIT_GIB");
    double limit = text ? atof(text) : 8.0;
    double need = double(rel.witness_digit_bytes()) / double(1ull << 30);
    if (need > limit)
        throw std::runtime_error("first opening table needs " + std::to_string(need) +
                                 " GiB of memory, above the " + std::to_string(limit) +
                                 " GiB limit (PQ_RAM_LIMIT_GIB)");
}

static void prove(const WorkloadBatch &batch, const CompiledDag &dag, const string &path) {
    auto rel = relation(batch, dag);
    requireMemoryBudget(rel);
    double start = ms();
    bool metal = !batch.hash_test && !getenv("SPLIFF_CPU");
    if (metal)
        spliff::metal_ctx().init("../../prover/libspliff/kernels.metal");
    bands::Reader trace(batch, dag, metal);
    // The public transpose starts after the last Stage 1 sweep. Drop
    // both banks before allocating the reverse tape and opening tables.
    auto transpose = std::move(rel.transpose);
    rel.transpose = [&](auto r, auto lane, const auto &cols, const Hash &h, auto &adj) {
        trace.release();
        return transpose(r, lane, cols, h, adj);
    };
    spliff::ProverWorkspace ws(rel, metal);
    spliff::StageTimings tm{};
    auto proof = spliff::prove_streamed_zk(ws, std::ref(trace), &tm).serialize();
    trace.finish();
    require(trace.generations == 1, "trace generations");
    printf("trace_ms=%.3f packed_bytes=%zu trace_scratch_bytes=0 commit_ms=%.3f proj_ms=%.3f "
           "gram_ms=%.3f fold_ms=%.3f sumcheck_ms=%.3f tie_ms=%.3f outer_cap_ms=%.3f\n",
           trace.generation_ms, trace.bytes(batch), tm.commit_ms, tm.proj_ms, tm.gram_ms,
           tm.fold_ms, tm.sumcheck_ms, tm.tie_ms, tm.outer_cap_ms);
    wire::Output out(path);
    out.bytes(proof.data(), proof.size());
    require(out.finish() == proof.size(), "incomplete proof write");
    printf("PASS %s prove_ms=%.3f trace_generations=%d peak_MiB=%.3f\n", batch.name.c_str(),
           ms() - start, trace.generations, peakRssGiB() * 1024);
}
#endif
} // namespace aggregate

int main(int argc, char **argv) try {
    using namespace aggregate;
    @autoreleasepool {
#ifdef CHECK_ONLY
        if (argc == 4 && string(argv[1]) == "--hash-test") {
            HashTest test;
            require(std::filesystem::file_size(argv[2]) == sizeof(test.data), "hash test size");
            auto bytes = spliff::read_binary_file(argv[2]);
            memcpy(test.data.data(), bytes.data(), bytes.size());
            test.init(false);
            verify(test.batch, test.dag, argv[3]);
        } else {
            require(argc == 3, "pq_verify [--hash-test] PUBLIC PROOF");
            auto statement = wire::readStatement(argv[1]);
            auto dag = dimensions(statement.kind, statement.context);
            WorkloadBatch batch(statement, dag);
            verify(batch, dag, argv[2]);
        }
#else
        if (argc == 2 && string(argv[1]) == "--check-shapes") {
            checkShapes();
            return 0;
        }
        require(argc == 3, "pq_prove PROFILE PROOF");
        if (string(argv[1]) == "--check-lean32") {
            require(string(argv[2]) == "leanxmss-blake3" || string(argv[2]) == "leanxmss-sha256",
                    "expected a leanXMSS profile");
            checkTrace(Fixture(argv[2], false, 32));
            return 0;
        }
        if (string(argv[1]) == "--check-trace") {
            checkTrace(Fixture(argv[2], false));
            return 0;
        }
        if (string(argv[1]) == "--hash-test") {
            HashTest test;
            test.init(true);
            prove(test.batch, test.dag, argv[2]);
            wire::Output out(string(argv[2]) + ".public");
            out.put(test.data);
            out.finish();
        } else {
            Fixture fixture(argv[1], false);
            prove(fixture.batch, fixture.dag, argv[2]);
            wire::saveStatement(argv[2], fixture.statement);
        }
#endif
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "REJECT %s\n", e.what());
    return 1;
}
