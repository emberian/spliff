#include "zen.hpp"
#include "bridge.hpp"
#include "target.hpp"
#include "gram_socket.hpp"
#ifdef VULKAN
#include "gpu.hpp"
#endif
#include <fcntl.h>

static const char *arm(bool fast) { return fast ? "fastbool" : "spliff"; }
static void readExact(const string &path, vector<u8> &v) {
    std::ifstream in(path, std::ios::binary);
    require(in.read((char *)v.data(), v.size()) && in.peek() == EOF && !in.bad(), "input length");
}
#ifndef VERIFIER_ONLY
static void writeExact(const string &path, const vector<u8> &v, bool secret = false) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, secret ? 0600 : 0644);
    require(fd >= 0, "create fresh fixture");
    ssize_t n = write(fd, v.data(), v.size());
    require(close(fd) == 0 && n == ssize_t(v.size()), "fixture write");
}
static void prepare(Statement &s, const string &prefix, bool kat, const char *pub, const char *priv,
                    bool fixture) {
    vector<u8> secret(size_t(s.count()) * s.secretBytes());
    if (pub) {
        readExact(pub, s.records);
        readExact(priv, secret);
    } else if (kat) {
        Hash h("spliff/private/kat/input");
        h.put(s.kind);
        h.expand(secret.data(), secret.size());
        if (s.sim) {
            h.put(1);
            h.expand(s.records.data(), s.records.size());
        }
    } else {
        require(RAND_priv_bytes(secret.data(), secret.size()) == 1, "witness entropy");
        if (s.sim)
            require(RAND_bytes(s.records.data(), s.records.size()) == 1, "plaintext entropy");
    }
    s.prepare(secret, !pub);
    if (fixture)
        writeExact(prefix + ".witness", secret, true);
    OPENSSL_cleanse(secret.data(), secret.size());
    if (!pub)
        writeExact(prefix + ".public", s.records);
}

#endif
static Digest statement(Tape &t, const Statement &s, const Dag &d, bool fast, bool kat,
                        const Digest *precomputed = nullptr) {
#ifdef VERIFIER_ONLY
    t.h.bytes(pcs::public_parameters + 4 * int(s.kind), 32);
#else
    t.h.put(precomputed ? *precomputed : coneDigest(d));
#endif
    for (int x : {int(s.kind), s.n, s.lanes, s.inputs, s.outputs, K, T, H, R, s.blocks(), int(fast),
                  int(kat), pcs::D, pcs::rank, pcs::responseN, Sigma})
        t.h.put(x);
    t.h.put(pcs::height);
    t.h.put(prime);
    t.h.put(P);
    t.h.put(Rank);
    t.h.put(pcs::Q36);
#ifdef SPLIFF_Q36_V6
#ifdef SPLIFF_Q36_CAP
    t.h.put(8u);
    t.h.put(compact36::cols);
    t.h.put(compact36::ranks);
    t.h.put(compact36::planes);
    t.h.put(compact36::LeafRank);
    t.h.put(compact36::LeafBlind);
    t.h.put(compact36::Wide);
#else
    t.h.put(6u);
#endif
    t.h.put(pcs::variance);
    t.h.put(pcs::imageBits(pcs::last));
    t.h.put(pcs::Cascade::bankSize);
    bindBlob(t.h, s.records.data(), s.records.size());
#else
    t.h.put(5u);
    t.h.bytes(s.records.data(), s.records.size());
#endif
    auto expected = t.h.digest(), sent = expected;
    t.data(&sent, sizeof(sent));
    require(sent == expected, "wrong circuit, public instance, arm or mode");
    return expected;
}

static void verify(Kind k, bool fast, bool kat, const string &file, const string &pub) {
    double start = ms();
    Statement s(k);
    readExact(pub, s.records);
    Tape t(false, file.c_str());
    Dag dag(k);
#ifndef VERIFIER_ONLY
    circuit(dag, k);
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
    Digest circuitDigest;
    pcs::Engine engine;
    Projection proj;
    Fold fold;
    Shared<u32> g{K * K};
    CDT cdt;
#ifdef VULKAN
    std::unique_ptr<Gpu> gpu;
#else
    Shared<u32> w{K * s.stride()}, v{w.n};
    Shared<i32> y{size_t(K) * s.blocks() * R};
    Shared<Folded> z{size_t(T) * s.m};
#endif
    explicit Job(Kind k) : s(k), dag(k), fold(s.m) {
        circuit(dag, k);
        circuitDigest = coneDigest(dag);
#ifdef VULKAN
        gpu = std::make_unique<Gpu>(dag, engine.keys);
        engine.device = gpu.get();
#endif
    }
    double device() {
#ifdef VULKAN
        return std::exchange(gpu->dispatchMs, 0.);
#else
        return 0.;
#endif
    }
    void run(bool fast, const string &path, int trial, bool kat, [[maybe_unused]] bool npu) {
        stamp();
        double start = ms();
        Tape tape(true);
        Coins coins(statement(tape, s, dag, fast, kat, &circuitDigest), kat);
        pcs::Cascade outer(tape, engine, &coins);
        double bankGPU = device();
        pcs::Bridge bridge(s, dag, outer, fast);
        Libra mask(bridge.rounds);
        mask.sample(coins);
        Sample sm(coins.next());
        Pair dummy{sm.field(), sm.field()};
#ifdef VULKAN
        gpu->traceDevice(s);
        const i32 *packed = nullptr;
#else
        trace(s, w, v);
        auto packed = reinterpret_cast<const i32 *>(w.p);
#endif
        double traceGPU = device(), t1 = ms();
        proj.expand(bridge.first(packed));
        double commit = bankGPU + device(), t2 = ms();
#ifdef VULKAN
        gpu->project(proj);
        double bin = device();
#else
        projectCPU(proj, w.p, y.p, s.blocks());
        double bin = device();
        int bad = 0;
#pragma omp parallel for reduction(| : bad)
        for (int j = 0; j < s.blocks() * K; j++) {
            u64 sq = 0;
            for (int k = 0; k < R; k++) {
                i64 x = y[j * R + k];
                sq += x * x;
            }
            bad |= sq > B_proj_sq;
        }
        require(!bad, "projection norm");
#endif
        double t3 = ms();
        int n = fast ? 256 : K;
#ifdef VULKAN
        gpu->gram(n, g.p, fast);
        const i32 *projection = nullptr;
#else
        const i32 *projection = y.p;
        std::unique_ptr<Shared<u32>> slices;
        {
            auto data = v.p;
            if (fast) {
                slices = std::make_unique<Shared<u32>>(v.n);
                sliceCPU(s, v.p, slices->p);
                data = slices->p;
            }
            if (npu) {
                transferGram(true, data, v.size());
                transferGram(false, g.p, n * n * sizeof(u32));
            } else
                gramCPU(n, v.n / n, data, g.p);
        }
#endif
        double gram = device();
        bridge.second(projection, g.p, mask, dummy);
        double roots = device(), t4 = ms();
        if (!fast) {
            fold.sample(tape.h);
#ifdef VULKAN
            gpu->fold(fold, false);
#else
            fold.cpu(w.p, z.p, s.m, s.stride());
#endif
        }
        double foldGPU = device(), t5 = ms();
        tape.h.put(0x4d495834u);
        auto mix = Sample(tape.h).mixer();
#ifdef VULKAN
        F target = fast ? F{} : gpu->target(fold, mix);
        double contractGPU = device();
#else
        F target = fast ? F{} : Target(g.p, fold).contract(mix);
        double contractGPU = 0;
#endif
        Sum sc(tape, mask, target, dummy);
        size_t len = (1u << s.bits) * (fast ? K / 256 : 1);
        Lut table;
        if (fast)
            distances(sc, g.p, table);
        Pair end;
#ifdef VULKAN
        if (fast)
            gpu->hamming(table.data());
        else {
            gpu->fold(fold, true);
            foldGPU += device();
            gpu->contract(mix, mix.gamma);
        }
        contractGPU += device();
        end = gpu->rounds(len, [&](Round q) { return sc.consume(q); });
#else
        {
            vector<Pair> a(len);
            if (fast) {
                for (auto &x : a)
                    x.y = F{} - ONE;
                hammingCPU(s, slices->p, table, a.data());
            } else {
                Shared<Folded> vf(z.n);
                fold.cpu(v.p, vf.p, s.m, s.stride());
                par((s.m + 1023) / 1024, [&](int h) {
                    for (int i = h * 1024; i < std::min(s.m, (h + 1) * 1024); i++) {
                        a[i] = mix.dot(vf.p + size_t(i) * T);
                        a[i].y = a[i].y - mix.gamma;
                    }
                });
                for (size_t i = s.m; i < len; i++)
                    a[i].y = F{} - mix.gamma;
            }
            end = cpuRounds(sc, a);
        }
#endif
        double roundsGPU = device();
        Pair ends = sc.finish(end);
        double t6 = ms();
        int blocks = s.blocks();
#ifdef VULKAN
        auto get = [](int, int) -> int { throw std::logic_error("device witness on host"); };
#else
        auto get = [&](int j, int i) {
            if (fast)
                return int((w[size_t(j) * (H / 32) + i / 32] >> (i % 32)) & 1);
            int row = (j % blocks) * H + i;
            return row < s.m ? int(z[size_t(row) * T + j / blocks]) : 0;
        };
#endif
        auto carry = bridge.open(proj, fold, mix, sc, ends, get);
        double bridgeGPU = device(), t7 = ms();
        int tries = outer.finish(std::move(carry), fast ? nullptr : &fold, blocks, &cdt);
        auto bytes = tape.write(path);
        double done = ms();
        printf("RUN,%s,%d,%s,%d,%zu,%d", s.name(), K, arm(fast), trial, bytes, tries);
        for (double x :
             {t1 - start, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6, done - t7, done - start,
              traceGPU, commit, bin, gram, roots, foldGPU, contractGPU, roundsGPU, bridgeGPU, device()})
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
    for (auto x : {SHA16, SHA64, SIMON, BLAKE})
        if (work == Shape(x).name())
            k = x;
    require(work == Shape(k).name(), "workload");
    require(which == "spliff" || which == "fastbool" || which == "both", "arm");
    bool npu = mode == "npu-kat", kat = npu || mode == "kat" || mode == "verify-kat";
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
    if (mode == "fixture") {
        require(argc == 6 && !trials, "fixture arguments");
        Statement s(k);
        prepare(s, prefix, false, nullptr, nullptr, true);
        return 0;
    }
    require((mode == "prove" && (argc == 6 || argc == 8)) || (kat && argc == 6), "prover arguments");
    Job job(k);
    prepare(job.s, prefix, kat, argc == 8 ? argv[6] : nullptr, argc == 8 ? argv[7] : nullptr, false);
    puts("FIELDS,work,K,arm,trial,bytes,attempts,trace,commit,projection,gram,fold,leaf,bridge,outer,"
         "total,gpu_trace,gpu_commit,gpu_bin1,gpu_gram,gpu_aux,gpu_fold,gpu_init,gpu_rounds,gpu_bridge,"
         "gpu_outer");
    for (int t = 0; t <= trials; t++)
        for (int j = 0; j < 2; j++) {
            bool fast = (t + j) % 2;
            if (which == "both" || which == arm(fast))
                job.run(fast, prefix + "." + arm(fast) + ".proof", t, kat, npu);
        }
#endif
} catch (const std::exception &e) {
    fprintf(stderr, "REJECT %s\n", e.what());
    return 1;
}
