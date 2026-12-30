#include "zen.hpp"
#include "bridge.hpp"
#include "target.hpp"
#ifndef VERIFIER_ONLY
#include "gpu_cuda.hpp"
#endif
static const char *arm(bool fast) { return fast ? "fastbool" : "spliff"; }
static void readExact(const string &path, vector<u8> &v) {
    std::ifstream in(path, std::ios::binary);
    require(in.read((char *)v.data(), v.size()) && in.peek() == EOF && !in.bad(), "input length");
}
#ifndef VERIFIER_ONLY
static void writeExact(const string &path, const vector<u8> &v) {
    auto file = fopen(path.c_str(), "wbx");
    require(file != nullptr, "fresh output");
    auto n = fwrite(v.data(), 1, v.size(), file);
    require(!fclose(file) && n == v.size(), "fixture write");
}
static void prepare(Statement &s, const string &prefix, bool kat, const char *pub,
                    const char *priv) {
    vector<u8> secret(size_t(s.count()) * s.secretBytes());
    if (pub) {
        readExact(pub, s.records);
        readExact(priv, secret);
    } else if (kat) {
        Hash h("spliff/private/kat/input");
        h.put(s.kind);
        if (!secret.empty())
            h.expand(secret.data(), secret.size());
        if (s.sim) {
            h.put(1);
            h.expand(s.records.data(), s.records.size());
        }
    } else {
        if (!secret.empty())
            require(RAND_priv_bytes(secret.data(), secret.size()) == 1, "witness entropy");
        if (s.sim)
            require(RAND_priv_bytes(s.records.data(), s.records.size()) == 1, "plaintext entropy");
    }
    s.prepare(secret, !pub);
    if (!secret.empty())
        OPENSSL_cleanse(secret.data(), secret.size());
    if (!pub)
        writeExact(prefix + ".public", s.records);
}

#endif
#if defined(_WIN32)
extern "C" size_t public_prefix(blake3_hasher *, const u8 *);
extern "C" void public_tile(const blake3_hasher *, const u8 *, size_t, u8 *);
extern "C" void public_merge(blake3_hasher *, u8 *);
static void absorbPublic(Hash &hash, const u8 *src, size_t len) {
    // Only use aligned, complete subtrees. Leave the final short suffix
    // to the streaming API so the transcript remains appendable.
    constexpr size_t tile = 65536;
    auto &h = hash.h;
    require(len >= tile && h.chunk.chunk_counter == 0, "statement hash prefix");
    size_t off = public_prefix(&h, src);
    require(off && h.chunk.chunk_counter == 64 && !h.chunk.buf_len && !h.chunk.blocks_compressed,
            "statement hash alignment");
    vector<array<u8, 64>> cvs((len - off) / tile);
    par(cvs.size(), [&](int i) { public_tile(&h, src + off + i * tile, i, cvs[i].data()); });
    for (auto &cv : cvs)
        public_merge(&h, cv.data());
    off += tile * cvs.size();
    hash.bytes(src + off, len - off);
}
#else
static void absorbPublic(Hash &hash, const u8 *src, size_t len) { hash.bytes(src, len); }
#endif
static Digest statement(Tape &t, const Statement &s, const Dag &d, bool fast, bool kat,
                        const Digest *cone = nullptr) {
#ifdef VERIFIER_ONLY
    t.h.bytes(pcs::public_parameters + 4 * int(s.kind), 32);
#else
    t.h.put(cone ? *cone : coneDigest(d));
#endif
    for (int x : {int(s.kind), s.n, s.lanes, s.inputs, s.outputs, K, T, H, R, s.blocks(), int(fast),
                  int(kat), pcs::D, pcs::rank, pcs::responseN, Sigma})
        t.h.put(x);
    t.h.put(pcs::height);
    t.h.put(prime);
    t.h.put(P);
    t.h.put(Rank);
    t.h.put(pcs::Q36);
    t.h.put(5u);
    absorbPublic(t.h, s.records.data(), s.records.size());
    auto expected = t.h.digest(), sent = expected;
    t.data(&sent, sizeof(sent));
    require(sent == expected, "wrong circuit, public instance, arm or mode");
    return expected;
}

static void verify(Kind k, bool fast, bool kat, const string &file, const string &pub) {
    double start = ms();
#if defined(_WIN32) && defined(VERIFIER_ONLY)
    team();
#endif
    Statement s(k);
    readExact(pub, s.records);
    Tape t(false, file.c_str());
    Dag dag(k);
#ifndef VERIFIER_ONLY
    loadCircuit(dag, k);
#endif
    statement(t, s, dag, fast, kat);
    pcs::Engine engine;
    pcs::Cascade outer(t, engine, nullptr);
    pcs::Bridge bridge(s, dag, outer, fast);
    Projection j;
    j.expand(bridge.first(nullptr));
    Libra mask(bridge.rounds);
    bridge.second(nullptr, nullptr, mask, {});
    Fold fold(s.m);
    if (!fast)
        fold.sample(t.h);
    t.h.put(0x4d495834u);
    auto mix = Sample(t.h).mixer();
    Sum sc(t, mask, {}, {});
    auto v = sc.finish({});
    auto carry = bridge.open(j, fold, mix, sc, v, [](int, int) { return 0; });
    outer.finish(std::move(carry), fast ? nullptr : &fold, s.blocks(), nullptr);
    printf("ACCEPT,%s,%d,%s,%.4f\n", s.name(), K, arm(fast), ms() - start);
}
#ifndef VERIFIER_ONLY
struct Job {
    Statement s;
    Dag dag;
    Digest cone;
    pcs::Engine engine;
    Projection proj;
    Fold fold;
    Shared<u32> g{K * K};
    CDT cdt;
    std::unique_ptr<Gpu> gpu;
    explicit Job(Kind k) : s(k), dag(k), fold(s.m) {
        loadCircuit(dag, k);
        cone = coneDigest(dag);
        gpu = std::make_unique<Gpu>(dag, engine.keys);
        engine.device = gpu.get();
    }
    double device() { return gpu->elapsed(); }
    void run(bool fast, const string &path, int trial, bool kat) {
        double start = ms();
        gpu->stagePlanes(s);
        Tape tape(true);
        Coins coins(statement(tape, s, dag, fast, kat, &cone), kat);
        pcs::Cascade outer(tape, engine, &coins);
        pcs::Bridge bridge(s, dag, outer, fast);
        Libra mask(bridge.rounds);
        mask.sample(coins);
        Sample sm(coins.next());
        Pair dummy{sm.field(), sm.field()};
        double traceGPU = gpu->traceDevice(s);
        double t1 = ms();
        auto seed = bridge.first(nullptr);
        double commit = device(), t2 = ms();
        bool check = kat && !fast && getenv("SPLIFF_CHECK_TRACE");
        if (check)
            gpu->checkTrace(dag, s, engine);
        gpu->project(seed);
        double bin = device();
        if (check) {
            proj.expand(seed);
            gpu->checkProjection(proj);
        }
        double t3 = ms();
        int n = fast ? 256 : K;
        gpu->gram(n, g.p, fast);
        const i32 *projection = nullptr;
        double gram = device();
        bridge.second(projection, g.p, mask, dummy);
        double roots = device(), t4 = ms();
        if (!fast) {
            fold.sample(tape.h);
            gpu->fold(fold, false);
        }
        double foldGPU = device(), t5 = ms();
        tape.h.put(0x4d495834u);
        auto mix = Sample(tape.h).mixer();
        F target = fast ? F{} : gpu->target(fold, mix);
        double contractGPU = device();
        Sum sc(tape, mask, target, dummy);
        size_t len = (1u << s.bits) * (fast ? K / 256 : 1);
        Lut table;
        if (fast)
            distances(sc, g.p, table);
        Pair end;
        if (fast)
            gpu->hamming(table.data());
        else {
            gpu->fold(fold, true);
            foldGPU += device();
            gpu->contract(mix, mix.gamma);
        }
        contractGPU += device();
        end = gpu->rounds(len, [&](Round q) { return sc.consume(q); });
        double roundsGPU = device();
        Pair ends = sc.finish(end);
        double t6 = ms();
        int blocks = s.blocks();
        auto get = [](int, int) -> int { throw std::logic_error("device witness on host"); };
        auto carry = bridge.open(proj, fold, mix, sc, ends, get);
        double bridgeGPU = device(), t7 = ms();
        int tries = outer.finish(std::move(carry), fast ? nullptr : &fold, blocks, &cdt);
        auto bytes = tape.write(path);
        double done = ms();
        printf("DEVICE,%zu,%zu\n", gpu->allocated, gpu->deviceBytes());
        printf("RUN,%s,%d,%s,%d,%zu,%d", s.name(), K, arm(fast), trial, bytes, tries);
        for (double x : {t1 - start, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6,
                         done - t7, done - start, traceGPU, commit, bin, gram, roots, foldGPU,
                         contractGPU, roundsGPU, bridgeGPU, device()})
            printf(",%.6f", x);
        puts("");
    }
};
#endif
int main(int argc, char **argv) try {
    setbuf(stdout, nullptr);
#ifdef VERIFIER_ONLY
    if (!getenv("OMP_NUM_THREADS"))
        omp_set_num_threads(std::min(8, omp_get_max_threads()));
#endif
    require(argc >= 6 && argc <= 8, "usage: MODE WORK ARM TRIALS PREFIX [PUBLIC [WITNESS]]");
    string mode = argv[1], work = argv[2], which = argv[3], prefix = argv[5];
    Kind k = SHA16;
    for (int i = 0; i < workCount; ++i)
        if (work == workloads[i].name)
            k = Kind(i);
    require(work == Shape(k).name(), "workload");
    require(which == "spliff" || which == "fastbool" || which == "both", "arm");
    bool kat = mode == "kat" || mode == "verify-kat";
    size_t used = 0;
    int trials = std::stoi(argv[4], &used);
    require(used == strlen(argv[4]) && trials >= 0 && trials < 100, "trials");
    if (mode == "verify" || mode == "verify-kat" || mode == "check" || mode == "check-kat") {
        bool exact = mode == "check" || mode == "check-kat";
        require(!trials && argc <= 7 && (!exact || (argc == 7 && which != "both")),
                "verifier arguments");
        for (bool fast : {false, true})
            if (which == "both" || which == arm(fast))
                verify(k, fast, kat || mode == "check-kat",
                       exact ? prefix : prefix + "." + arm(fast) + ".proof",
                       argc == 7 ? string(argv[6]) : prefix + ".public");
        return 0;
    }
#ifdef VERIFIER_ONLY
    require(false, "verifier mode");
#else
    require((mode == "prove" && (argc == 6 || argc == 8) && !trials) ||
                (mode == "kat" && argc == 6 && !trials) ||
                (mode == "bench" && argc == 6 && trials > 0 && which == "both"),
            "prover arguments");
    Job job(k);
    puts("FIELDS,work,K,arm,trial,bytes,attempts,trace,commit,projection,gram,fold,leaf,bridge,"
         "outer,"
         "total,gpu_trace,gpu_commit,gpu_bin1,gpu_gram,gpu_aux,gpu_fold,gpu_init,gpu_rounds,gpu_"
         "bridge,gpu_outer");
    // A deterministic warm-up gives a byte-level regression on each
    // platform. Every measured sample uses fresh coins, in a separate domain.
    for (int t = 0; t <= trials; t++) {
        bool warm = mode == "bench" && t == 0;
        string stem = warm ? prefix + "-kat" : prefix;
        if (t <= 1)
            prepare(job.s, stem, warm || kat, argc == 8 ? argv[6] : nullptr,
                    argc == 8 ? argv[7] : nullptr);
        if (t > 0)
            stem += "-" + std::to_string(t);
        for (int j = 0; j < 2; j++) {
            bool fast = (t + j) % 2;
            if (which == "both" || which == arm(fast))
                job.run(fast, stem + "." + arm(fast) + ".proof", t, kat || warm);
        }
    }
#endif
} catch (const std::exception &e) {
    fprintf(stderr, "REJECT %s\n", e.what());
    return 1;
}
