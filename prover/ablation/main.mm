// Arm B (ZK-FastBool) against Arm C (ZK-SPLIFF) on one statement, one witness,
// one backend and one set of keys. Both arms are spliff::prove_cone_zk.
#include <spliff/measure.hpp>

int main(int argc, char **argv) {
    using namespace spliff;
    measure::Options opt;
    bool metal = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (measure::parse_common(opt, argc, argv, i))
            continue;
        if (a == "--backend" && i + 1 < argc && (std::string(argv[i + 1]) == "metal" || std::string(argv[i + 1]) == "cpu")) {
            metal = std::string(argv[++i]) == "metal";
        } else {
            std::fprintf(stderr, "Usage: %s [--backend metal|cpu] %s\n", argv[0], measure::COMMON_USAGE);
            return 2;
        }
    }
    if (metal)
        metal_ctx().init(measure::kernels_path(argv[0]));

    measure::Case c(opt);
    ProverWorkspace ws(c.cone, opt.k, opt.instances, metal);
    VerifierWorkspace vws(c.cone, opt.k, opt.instances);
    const measure::Config arms[] = {{"B", &ws, 1}, {"C", &ws, 0}};
    auto reports = measure::run(c, arms, vws);
    measure::write_files(c, reports);
    measure::print(c, reports);

    const auto &b = reports[0], &cc = reports[1];
    if (opt.json)
        std::printf("{\"case\":\"%s\",\"b_over_c_prove\":%.4f,\"b_over_c_verify\":%.4f,\"b_minus_c_proof_bytes\":%td}\n",
                    c.name.c_str(), b.prove.total_prove_ms / cc.prove.total_prove_ms,
                    b.verify.total_verify_ms / cc.verify.total_verify_ms,
                    ptrdiff_t(b.proof.size()) - ptrdiff_t(cc.proof.size()));
    else
        std::printf("%-22s B/C prove %.3f, B/C verify %.3f, B-C proof %+td B (%d trial%s per arm)\n",
                    c.name.c_str(), b.prove.total_prove_ms / cc.prove.total_prove_ms,
                    b.verify.total_verify_ms / cc.verify.total_verify_ms,
                    ptrdiff_t(b.proof.size()) - ptrdiff_t(cc.proof.size()), opt.trials, opt.trials == 1 ? "" : "s");
    return 0;
}
