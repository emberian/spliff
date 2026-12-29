#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <spliff/public_wire.hpp>

int main(int argc, char **argv) {
    int threads = 12;
    int reps = 1;
    bool quiet = false;
    std::vector<std::string> pos_args;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) {
            threads = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--reps" && i + 1 < argc) {
            reps = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--quiet" || a == "-q") {
            quiet = true;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr,
                         "Usage: %s [--threads N] [--reps R] [--quiet] <public_file> <proof_file>\n",
                         argv[0]);
            return 2;
        } else {
            pos_args.push_back(a);
        }
    }

    if (pos_args.size() != 2) {
        std::fprintf(stderr,
                     "Usage: %s [--threads N] [--reps R] [--quiet] <public_file> <proof_file>\n",
                     argv[0]);
        return 2;
    }

    spliff::g_max_threads = threads;

    std::vector<spliff::u8> raw_pub, raw_proof;
    try {
        raw_pub = spliff::read_binary_file(pos_args[0]);
        raw_proof = spliff::read_binary_file(pos_args[1]);
    } catch (const std::exception &ex) {
        if (!quiet)
            std::fprintf(stderr, "REJECT reason=io_error detail=\"%s\"\n", ex.what());
        return 1;
    }

    if (raw_pub.size() < 6 || raw_proof.size() < 64) {
        if (!quiet)
            std::fprintf(stderr, "REJECT reason=truncated_file\n");
        return 1;
    }

    spliff::u8 pub_kind = raw_pub[5];
    std::vector<double> pub_ms_v, core_ms_v, tot_ms_v;
    pub_ms_v.reserve(reps);
    core_ms_v.reserve(reps);
    tot_ms_v.reserve(reps);

    if (pub_kind == 0) {
        spliff::ConeDesc cone;
        spliff::PublicStatement stmt;
        if (!spliff::deserialize_single_public_bundle(raw_pub, cone, stmt)) {
            if (!quiet)
                std::fprintf(stderr, "REJECT reason=invalid_single_public_bundle\n");
            return 1;
        }
        spliff::VerifierWorkspace vws(cone, stmt.shape.K, stmt.shape.total_instances);
        for (int r = 0; r < reps; ++r) {
            spliff::VerifyTimings vt{};
            const char *err = spliff::verify_cone_zk(vws, stmt, raw_proof, &vt);
            if (err != nullptr) {
                if (!quiet)
                    std::fprintf(stderr, "REJECT reason=%s\n", err);
                return 1;
            }
            pub_ms_v.push_back(vt.pub_fold_ms);
            core_ms_v.push_back(vt.core_verify_ms);
            tot_ms_v.push_back(vt.total_verify_ms);
        }
    } else if (pub_kind == 1) {
        int arity_k = 0;
        std::vector<spliff::DagNodePublic> nodes;
        std::vector<spliff::DagEdgeTie> edges;
        if (!spliff::deserialize_dag_public_bundle(raw_pub, arity_k, nodes, edges)) {
            if (!quiet)
                std::fprintf(stderr, "REJECT reason=invalid_dag_public_bundle\n");
            return 1;
        }
        spliff::HeterogeneousDagVerifier dver(arity_k);
        for (int r = 0; r < reps; ++r) {
            spliff::VerifyTimings vt{};
            const char *err = dver.verify(nodes, edges, raw_proof, &vt);
            if (err != nullptr) {
                if (!quiet)
                    std::fprintf(stderr, "REJECT reason=%s\n", err);
                return 1;
            }
            pub_ms_v.push_back(vt.pub_fold_ms);
            core_ms_v.push_back(vt.core_verify_ms);
            tot_ms_v.push_back(vt.total_verify_ms);
        }
    } else {
        if (!quiet)
            std::fprintf(stderr, "REJECT reason=unknown_public_bundle_kind\n");
        return 1;
    }

    std::sort(pub_ms_v.begin(), pub_ms_v.end());
    std::sort(core_ms_v.begin(), core_ms_v.end());
    std::sort(tot_ms_v.begin(), tot_ms_v.end());
    size_t mid = reps / 2;

    if (!quiet) {
        std::printf(
            "ACCEPT kind=%s threads=%d reps=%d proof_bytes=%zu pub_fold_ms=%.3f core_verify_ms=%.3f total_verify_ms=%.3f\n",
            pub_kind == 0 ? "single" : "dag", threads, reps, raw_proof.size(),
            pub_ms_v[mid], core_ms_v[mid], tot_ms_v[mid]);
    }
    return 0;
}
