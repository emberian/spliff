#pragma once
#include "public_wire.hpp"

// Shared measurement loop for the thin drivers in prover/apple-metal (Metal 4
// against CPU) and prover/ablation (Arm B against Arm C). Each driver names its
// configurations; this proves, verifies and reports them under one statement.
namespace spliff::measure {

struct Options {
    std::filesystem::path cone = "../cones/sha256.cone";
    std::filesystem::path out_dir; // empty: keep nothing on disk
    int k = 256, instances = 16384, trials = 3;
    u32 seed = 17;
    bool fixed_zk_seed = false, json = false, warmup = true;
};

// Consumes one common flag at argv[i]. Returns false when the flag is not one of ours.
inline bool parse_common(Options &o, int argc, char **argv, int &i) {
    string a = argv[i];
    auto next = [&]() -> const char * {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value\n", a.c_str());
            std::exit(2);
        }
        return argv[++i];
    };
    if (a == "--cone") o.cone = next();
    else if (a == "--out") o.out_dir = next();
    else if (a == "--k") o.k = std::atoi(next());
    else if (a == "--instances") o.instances = std::atoi(next());
    else if (a == "--trials") o.trials = std::max(1, std::atoi(next()));
    else if (a == "--seed") o.seed = u32(std::strtoul(next(), nullptr, 10));
    else if (a == "--fixed-zk-seed") o.fixed_zk_seed = true;
    else if (a == "--json") o.json = true;
    else if (a == "--no-warmup") o.warmup = false;
    else return false;
    return true;
}

constexpr const char *COMMON_USAGE =
    "[--cone ../cones/sha256.cone] [--k 64|256|1024] [--instances N] [--trials N] [--seed N]\n"
    "    [--fixed-zk-seed] [--no-warmup] [--out DIR] [--json]";

// prover/libspliff/kernels.metal, found from a binary in <driver>/tmp or from the driver directory.
inline std::filesystem::path kernels_path(const char *argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path exe = fs::canonical(fs::path(argv0), ec);
    vector<fs::path> tries;
    if (!ec)
        for (fs::path d = exe.parent_path(); d != d.root_path(); d = d.parent_path())
            tries.push_back(d / "libspliff" / "kernels.metal");
    tries.push_back("../libspliff/kernels.metal");
    tries.push_back("prover/libspliff/kernels.metal");
    for (const auto &p : tries)
        if (fs::exists(p))
            return p;
    throw std::runtime_error("Cannot locate prover/libspliff/kernels.metal");
}

struct Case {
    Options opt;
    vector<u8> raw_cone;
    ConeDesc cone;
    PublicStatement stmt;
    WitnessInputs wit;
    string name; // e.g. sha256-16384-K256

    explicit Case(const Options &o) : opt(o), raw_cone(read_binary_file(o.cone)), cone(ConeDesc::from_bytes(raw_cone)) {
        generate_instance_and_witness(cone, o.k, o.instances, o.seed, stmt, wit);
        name = o.cone.stem().string() + "-" + std::to_string(o.instances) + "-K" + std::to_string(o.k);
    }
    vector<u8> public_bytes() const { return serialize_single_public_bundle(raw_cone, cone.pub_in_bits, stmt); }
};

struct Config {
    string label;        // file suffix and report key, e.g. "B", "C", "metal", "cpu"
    ProverWorkspace *ws; // selects the backend
    u8 arm_mode;         // 0 = Arm C (ZK-SPLIFF), 1 = Arm B (ZK-FastBool)
};

struct Report {
    Config cfg;
    StageTimings prove;   // the trial with the median total
    VerifyTimings verify; // the trial with the median total
    double prove_min_ms = 0, prove_max_ms = 0;
    vector<u8> proof; // last trial
};

inline const char *arm_name(u8 arm_mode) { return arm_mode == 0 ? "ZK-SPLIFF" : "ZK-FastBool"; }

// One untimed pass per configuration (unless --no-warmup), then `trials` timed passes with the order
// reversed on odd passes. Every proof is checked by the CPU verifier. Under a
// fixed ZK seed all trials of one configuration must be byte-identical.
inline vector<Report> run(const Case &c, std::span<const Config> cfgs, VerifierWorkspace &vws) {
    const int n = int(cfgs.size()), trials = c.opt.trials;
    array<u8, 32> fixed{};
    if (c.opt.fixed_zk_seed) {
        Hash hs("libspliff/measure_fixed_zk_seed/v1");
        hs.put(c.opt.seed);
        hs.put(c.opt.k);
        hs.put(c.opt.instances);
        fixed = hs.digest();
    }
    vector<vector<StageTimings>> pt(n);
    vector<vector<VerifyTimings>> vt(n);
    vector<Report> out(n);
    for (int pass = c.opt.warmup ? -1 : 0; pass < trials; ++pass)
        for (int j = 0; j < n; ++j) {
            int i = (pass & 1) ? n - 1 - j : j;
            StageTimings tm{};
            VerifyTimings tv{};
            auto proof = prove_cone_zk(*cfgs[i].ws, c.stmt, c.wit, cfgs[i].arm_mode,
                                       c.opt.fixed_zk_seed ? fixed : os_urandom_32(), &tm)
                             .serialize();
            const char *err = verify_cone_zk(vws, c.stmt, proof, &tv);
            if (err) {
                std::fprintf(stderr, "REJECT %s %s reason=%s\n", c.name.c_str(), cfgs[i].label.c_str(), err);
                std::exit(1);
            }
            if (pass < 0)
                continue;
            SPLIFF_CHECK(!c.opt.fixed_zk_seed || pass == 0 || proof == out[i].proof);
            pt[i].push_back(tm);
            vt[i].push_back(tv);
            out[i].proof = std::move(proof);
        }
    for (int i = 0; i < n; ++i) {
        std::sort(pt[i].begin(), pt[i].end(),
                  [](const auto &a, const auto &b) { return a.total_prove_ms < b.total_prove_ms; });
        std::sort(vt[i].begin(), vt[i].end(),
                  [](const auto &a, const auto &b) { return a.total_verify_ms < b.total_verify_ms; });
        out[i].cfg = cfgs[i];
        out[i].prove = pt[i][(trials - 1) / 2];
        out[i].verify = vt[i][(trials - 1) / 2];
        out[i].prove_min_ms = pt[i].front().total_prove_ms;
        out[i].prove_max_ms = pt[i].back().total_prove_ms;
    }
    return out;
}

// <out>/<case>.public and <out>/<case>-<label>.spliff, the pair prover/libspliff/spliff_verify.cpp reads.
inline void write_files(const Case &c, std::span<const Report> reports) {
    if (c.opt.out_dir.empty())
        return;
    write_binary_file(c.opt.out_dir / (c.name + ".public"), c.public_bytes());
    for (const auto &r : reports)
        write_binary_file(c.opt.out_dir / (c.name + "-" + r.cfg.label + ".spliff"), r.proof);
}

inline void print(const Case &c, std::span<const Report> reports) {
    for (const auto &r : reports) {
        const auto &ws = *r.cfg.ws;
        const auto &p = r.prove;
        size_t b4_key = sizeof(u32) * 2 * SharedBlockB4Key::RINGS_BLK * size_t(ws.b4_key.row_elems);
        if (c.opt.json)
            std::printf(
                "{\"case\":\"%s\",\"config\":\"%s\",\"arm\":\"%s\",\"backend\":\"%s\",\"k\":%d,\"instances\":%d,"
                "\"rank\":%d,\"b4_key_bytes\":%zu,\"trials\":%d,\"fixed_zk_seed\":%s,\"proof_bytes\":%zu,"
                "\"prove_ms\":{\"trace\":%.3f,\"commit\":%.3f,\"proj\":%.3f,\"gram\":%.3f,\"fold\":%.3f,"
                "\"sumcheck\":%.3f,\"tie\":%.3f,\"outer\":%.3f,\"total\":%.3f,\"min\":%.3f,\"max\":%.3f},"
                "\"verify_ms\":{\"pub_fold\":%.3f,\"core\":%.3f,\"total\":%.3f}}\n",
                c.name.c_str(), r.cfg.label.c_str(), arm_name(r.cfg.arm_mode), ws.use_metal ? "metal" : "cpu",
                ws.shape.K, ws.shape.total_instances, ws.shape.Rank, b4_key, c.opt.trials,
                c.opt.fixed_zk_seed ? "true" : "false", r.proof.size(), p.trace_ms, p.commit_ms, p.proj_ms,
                p.gram_ms, p.fold_ms, p.sumcheck_ms, p.tie_ms, p.outer_cap_ms, p.total_prove_ms,
                r.prove_min_ms, r.prove_max_ms, r.verify.pub_fold_ms, r.verify.core_verify_ms,
                r.verify.total_verify_ms);
        else
            std::printf(
                "%-22s %-5s %-11s %-5s rank=%d key=%.2fMiB proof=%zuB | trace %.1f commit %.1f proj %.1f "
                "gram %.1f fold %.1f sumcheck %.1f tie %.1f outer %.1f | prove %.1f ms [%.1f..%.1f] | "
                "verify %.2f ms\n",
                c.name.c_str(), r.cfg.label.c_str(), arm_name(r.cfg.arm_mode), ws.use_metal ? "metal" : "cpu",
                ws.shape.Rank, b4_key / 1048576.0, r.proof.size(), p.trace_ms, p.commit_ms, p.proj_ms,
                p.gram_ms, p.fold_ms, p.sumcheck_ms, p.tie_ms, p.outer_cap_ms, p.total_prove_ms,
                r.prove_min_ms, r.prove_max_ms, r.verify.total_verify_ms);
    }
}

} // namespace spliff::measure
