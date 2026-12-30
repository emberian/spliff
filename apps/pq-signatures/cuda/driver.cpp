#include "zen.hpp"
#include "bridge.hpp"
#ifndef VERIFIER_ONLY
#include "gpu_cuda.hpp"
#include <psapi.h>
#endif

static void readFile(const char *path, vector<u8> &v) {
    std::ifstream in(path, std::ios::binary);
    require(in.read(reinterpret_cast<char *>(v.data()), v.size()) &&
                in.peek() == EOF && !in.bad(), "wrong input length");
}
static Digest bindStatement(Tape &t, const Statement &s, const pq::Program &program) {
    static_assert(std::endian::native == std::endian::little);
    auto l = program.l;
    Hash h("spliff/pq/cuda/public/v1");
    h.put(int(s.kind));
    h.put(l.count);
    h.bytes(s.records.data(), s.records.size());
    // Bind the endpoint expansion independently of the raw record encoding.
    Hash endpoints("spliff/pq/cuda/endpoints/v1");
    for (int seg = 0; seg < l.segments; ++seg)
        for (int i = 0; i < l.count; ++i) {
            auto p = s.records.data() + i * 68;
            if (l.slh) require(!(p[64] | p[65] | p[66] | p[67]), "SLH slot");
            array<u8, 69> bits{};
            for (int j = 0; j < l.inputs; ++j)
                bits[j / 8] |= pq::publicBit(l, p, seg, j) << (j % 8);
            endpoints.put(bits);
        }
    t.h.put(program.digest);
    t.h.put(h.digest());
    t.h.put(endpoints.digest());
    t.h.put(P);
    t.h.put(prime);
    t.h.put(pcs::height);
    t.h.put(pcs::rank);
    t.h.put(pcs::Q36);
    auto digest = t.h.digest(), sent = digest;
    t.data(sent.data(), sent.size());
    require(sent == digest, "statement binding");
    return digest;
}

#ifdef VERIFIER_ONLY
int main(int argc, char **argv) try {
    double start = ms();
    require(argc == 4, "pq_cuda_verify PROFILE BATCH.public BATCH.proof");
    omp_set_num_threads(1);
    Kind kind = pq::parse(argv[1]);
    Statement s(kind);
    readFile(argv[2], s.records);
    Tape t(false, argv[3]);
    pq::Program p(kind);
    p.configure(s);
    bindStatement(t, s, p);
    pcs::Engine engine;
    pcs::Cascade outer(t, engine, nullptr);
    pcs::Bridge bridge(s, p, outer, false);
    Projection j;
    j.expand(bridge.first(nullptr));
    Libra mask(bridge.rounds);
    bridge.second(nullptr, nullptr, mask, {});
    Fold fold(s.m);
    fold.sample(t.h);
    t.h.put(0x4d495834u);
    auto mix = Sample(t.h).mixer();
    Sum sc(t, mask, {}, {});
    auto end = sc.finish({});
    auto carry = bridge.open(j, fold, mix, sc, end, [](int, int) { return 0; });
    outer.finish(std::move(carry), &fold, s.blocks(), nullptr);
    printf("ACCEPT,%s,%.6f\n", argv[1], ms() - start);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "REJECT %s\n", e.what());
    return 1;
}
#else
#include "prove.inc"
#endif
