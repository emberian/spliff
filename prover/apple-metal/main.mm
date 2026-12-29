// Metal 4 driver for spliff::prove_cone_zk. With --cpu the same statement is
// also proved on the CPU backend, and under --fixed-zk-seed the two proofs must
// be byte-identical.
#include <spliff/measure.hpp>

int main(int argc, char **argv) {
    using namespace spliff;
    measure::Options opt;
    u8 arm_mode = 0;
    bool with_cpu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (measure::parse_common(opt, argc, argv, i))
            continue;
        if (a == "--cpu") {
            with_cpu = true;
        } else if (a == "--arm" && i + 1 < argc && (std::string(argv[i + 1]) == "spliff" || std::string(argv[i + 1]) == "fastbool")) {
            arm_mode = std::string(argv[++i]) == "fastbool" ? 1 : 0;
        } else {
            std::fprintf(stderr, "Usage: %s [--arm spliff|fastbool] [--cpu] %s\n", argv[0], measure::COMMON_USAGE);
            return 2;
        }
    }
    metal_ctx().init(measure::kernels_path(argv[0]));

    measure::Case c(opt);
    ProverWorkspace gpu(c.cone, opt.k, opt.instances, true);
    std::unique_ptr<ProverWorkspace> cpu;
    std::vector<measure::Config> backends = {{"metal", &gpu, arm_mode}};
    if (with_cpu) {
        cpu = std::make_unique<ProverWorkspace>(c.cone, opt.k, opt.instances, false);
        backends.push_back({"cpu", cpu.get(), arm_mode});
    }
    VerifierWorkspace vws(c.cone, opt.k, opt.instances);
    auto reports = measure::run(c, backends, vws);
    measure::write_files(c, reports);
    measure::print(c, reports);

    if (with_cpu) {
        double ratio = reports[1].prove.total_prove_ms / reports[0].prove.total_prove_ms;
        if (opt.fixed_zk_seed && reports[0].proof != reports[1].proof) {
            std::fprintf(stderr, "FAIL %s Metal and CPU proofs differ under one ZK seed\n", c.name.c_str());
            return 1;
        }
        const char *same = opt.fixed_zk_seed ? "true" : "null";
        if (opt.json)
            std::printf("{\"case\":\"%s\",\"cpu_over_metal_prove\":%.4f,\"metal_equals_cpu_bytes\":%s}\n",
                        c.name.c_str(), ratio, same);
        else
            std::printf("%-22s CPU/Metal prove %.3f%s\n", c.name.c_str(), ratio,
                        opt.fixed_zk_seed ? ", Metal and CPU proofs byte-identical" : "");
    }
    return 0;
}
