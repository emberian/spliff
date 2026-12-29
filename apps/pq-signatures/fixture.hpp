#pragma once
#include "pq_circuits.hpp"

// The aggregate binds the circuit version, shape and context. All gate
// weights are derived from the compiled-in circuit. No host DAG is shipped.
inline CompiledDag dimensions(pq_circuits::CircuitKind kind, pq_native::Context ctx = {}) {
    Symbolic<Record::Count> count;
    using namespace pq_circuits;
    if (kind == CircuitKind::SLH_DSA_SHA2_128S) {
        count.link_man_bits = SlhCircuitLayout::LINK_MAN_BITS;
        runSlhDsaSegmentCircuit(count, ctx);
    } else {
        count.link_man_bits = LeanXmssCircuitLayout::LINK_MAN_BITS;
        runLeanXmssSegmentCircuit(count, kind == CircuitKind::LEANXMSS_SHA256);
    }
    return count.finalize();
}

struct Fixture {
    pq_circuits::Statement statement;
    pq_circuits::WorkloadBatch batch;
    CompiledDag dag;

    explicit Fixture(const string &mode, bool hashDag = true, int leanCount = 1408) {
        using namespace pq_circuits;
        auto shape = [&](CircuitKind c) { return hashDag ? descriptor(c) : dimensions(c); };
        if (mode == "leanxmss-blake3" || mode == "leanxmss-sha256") {
            bool sha = mode == "leanxmss-sha256";
            dag = shape(sha ? CircuitKind::LEANXMSS_SHA256 : CircuitKind::LEANXMSS_BLAKE3);
            vector<pq_native::LeanXmssPk> pks;
            vector<array<u8, 32>> msgs;
            vector<pq_native::LeanXmssSig> sigs;
            statement = populateLeanXmssBatch(sha, dag, batch, pks, msgs, sigs, leanCount);
        } else if (mode == "slh-dsa-8" || mode == "slh-dsa-64") {
            int n = mode == "slh-dsa-8" ? 8 : 64;
            dag = shape(CircuitKind::SLH_DSA_SHA2_128S);
            vector<pq_native::SlhPk> pks;
            vector<array<u8, 32>> msgs;
            vector<pq_native::SlhSig> sigs;
            vector<int> comps;
            statement = populateSlhDsaBatch(n, dag, batch, pks, msgs, sigs, comps);
        } else
            throw std::invalid_argument("unknown workload");
    }
};

// A separate test relation exercises one real leanXMSS Th operation
// per segment and a private message copy across each pair. It has a
// separate CLI, public encoding and transcript domain.
template <class B> void runHashTest(B &ir) {
    using X = typename B::X;
    array<X, 128> seed, addr, digest;
    array<X, 256> msg;
    for (auto &x : seed)
        x = ir.pubInput();
    for (auto &x : digest)
        x = ir.pubInput();
    addr.fill(ir.zero());
    for (auto &x : msg)
        x = ir.privBit();
    auto out = pq_circuits::lxThCircuit256(ir, false, seed, {}, addr, msg);
    for (int i = 0; i < 128; ++i)
        ir.assertEq(out[i], digest[i]);
}

template <class B> void runSegment(B &ir, const pq_circuits::WorkloadBatch &batch) {
    using namespace pq_circuits;
    if (batch.hash_test)
        runHashTest(ir);
    else if (batch.ckind == CircuitKind::SLH_DSA_SHA2_128S)
        runSlhDsaSegmentCircuit(ir, batch.context);
    else
        runLeanXmssSegmentCircuit(ir, batch.ckind == CircuitKind::LEANXMSS_SHA256);
}

struct HashTest {
    CompiledDag dag;
    pq_circuits::WorkloadBatch batch;
    array<array<u8, 32>, 64> data{};
    void init(bool prove) {
        Symbolic<Record::Count> count;
        runHashTest(count);
        dag = count.finalize();
        dag.link_man_bits = 256;
        batch.hash_test = true;
        batch.name = "leanXMSS-Th-test";
        batch.cfg = {64, 7, 17};
        batch.initDims(dag, prove);
        array<u8, 32> msg{};
        for (int c = 0; c < 64; ++c) {
            if (!(c % 2)) {
                batch.active_even_links.push_back(c);
                if (prove)
                    msg = spliff::os_urandom_32();
            }
            if (prove) {
                auto seed = spliff::os_urandom_32();
                std::copy_n(seed.data(), 16, data[c].begin());
                pq_native::lx_th(false, data[c].data(), nullptr, {}, msg.data(), msg.size(),
                                 data[c].data() + 16);
                pq_circuits::putBytes(batch.inst_priv_bits[c].data(), 0, msg.data(), 32);
            }
            pq_circuits::putBytes(batch.inst_pub_bits[c].data(), 0, data[c].data(), 32);
        }
    }
};
