#include "fold_diagnostic.hpp"
#include "image_pass.hpp"
#include "witness_gen.hpp"
#include <future>

using namespace zkevm;

extern "C" int RunBlock(void *p, size_t n);

static array<vector<u8>, 11> gGoSections;

extern "C" void collect(uint32_t id, void *p, size_t n) {
    if (id < gGoSections.size()) {
        const auto *bytes = static_cast<const u8 *>(p);
        gGoSections[id].assign(bytes, bytes + n);
    }
}

static void writeBinaryFile(const string &path, const void *data, size_t len) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(bool(f), "cannot open output file: " + path);
    if (len > 0)
        require(bool(f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len))),
                "write failed: " + path);
}

static vector<u8> packEthcapBundle(const std::filesystem::path &ethcapDir, string &blockJsonOut) {
    static constexpr const char *kFiles[4] = {"block.json", "codes.bin", "pre.nodes", "post.nodes"};
    vector<u8> bundle;
    for (int i = 0; i < 4; i++) {
        auto p = ethcapDir / kFiles[i];
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        require(bool(f), "cannot open ethcap file: " + p.string());
        auto sz = f.tellg();
        require(sz >= 0, "tellg failed: " + p.string());
        u64 n = static_cast<u64>(sz);
        size_t off = bundle.size();
        bundle.resize(off + 8 + size_t(n));
        memcpy(bundle.data() + off, &n, 8);
        f.seekg(0);
        if (n > 0)
            require(bool(f.read(reinterpret_cast<char *>(bundle.data() + off + 8), sz)),
                    "read failed: " + p.string());
        if (i == 0)
            blockJsonOut.assign(reinterpret_cast<const char *>(bundle.data() + off + 8), size_t(n));
    }
    return bundle;
}

static string hexDigest(const Digest &d) {
    static constexpr char kHex[] = "0123456789abcdef";
    string s = "0x";
    s.reserve(66);
    for (u8 b : d) {
        s.push_back(kHex[b >> 4]);
        s.push_back(kHex[b & 0xf]);
    }
    return s;
}

int main(int argc, char **argv) {
    try {
        bool checkFold = argc == 4 && string(argv[3]) == "--check-fold";
        bool checkOnly = checkFold || (argc == 4 && string(argv[3]) == "--check-witness");
        if (argc < 5 && !checkOnly) {
            fprintf(stderr,
                    "usage: prove_evm_block <emitted_vk_dir> <ethcap_dir> <out_pub_96B> <out_proof.spliff> "
                    "[--cpu] [--accelerate] [--warm N] [--images <file>] [--fault <mode>]\n"
                    "       prove_evm_block <emitted_vk_dir> <ethcap_dir> --prepare-images <file>\n"
                    "       prove_evm_block <emitted_vk_dir> <ethcap_dir> --check-witness|--check-fold\n");
            return 1;
        }

        const string vkDir = argv[1];
        const string ethcapDir = argv[2];
        const string outPubPath = argv[3];
        const string outProofPath = checkOnly ? "" : argv[4];

#ifdef SPLIFF_ENABLE_METAL
        bool useMetal = true, useBlas = false;
#else
        bool useMetal = false, useBlas = false;
#endif
        int warmIters = 0;
        string faultMode, images;
        for (int i = 5; i < argc; i++) {
            string arg = argv[i];
#ifdef OSAKA_CUDA
            require(arg != "--cpu" && arg != "--accelerate", "CUDA build requires the CUDA backend");
#endif
            if (arg == "--cpu") {
                useMetal = false;
            } else if (arg == "--accelerate") {
#ifdef __APPLE__
                useBlas = true;
#else
                throw std::runtime_error("--accelerate requires Apple Accelerate");
#endif
            } else if (arg == "--warm" && i + 1 < argc) {
                warmIters = std::stoi(argv[++i]);
            } else if (arg == "--images" && i + 1 < argc) {
                images = argv[++i];
            } else if (arg == "--fault" && i + 1 < argc) {
                faultMode = argv[++i];
            } else {
                throw std::runtime_error("unknown flag: " + arg);
            }
        }

        double t0 = nowMs();
        OsakaVk vk;
        vk.loadAll(vkDir);
        double tVk = nowMs();

        // Precompute the host key during replay. Device-backed Metal buffers
        // still require the context initialized in the proving entry point.
        std::future<void> setup;
        if (!checkOnly && !useMetal)
            setup = std::async(std::launch::async, [] { (void)publicB4Key(false); });

        string blockJsonStr;
        vector<u8> bundle = packEthcapBundle(ethcapDir, blockJsonStr);
        for (auto &sec : gGoSections)
            sec.clear();
        double tReplay0 = nowMs();
        int okRun = RunBlock(bundle.data(), bundle.size());
        require(okRun != 0, "RunBlock failed on ethcap bundle");
        vector<u8>().swap(bundle);
        double tReplay1 = nowMs();

        PublicStatement96 pub{};
        array<TableRowBuffer, OsakaVk::NUM_TABLES> rowBufs;
        {
            OsakaWitnessBuilder wb(vk);
            wb.buildAll(gGoSections, blockJsonStr, faultMode, pub, rowBufs);
        }
        for (auto &sec : gGoSections)
            vector<u8>().swap(sec);
        if (setup.valid()) setup.get();
        double tWit1 = nowMs();

        size_t totalRows = 0;
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
            totalRows += rowBufs[t].numRows;

        fprintf(stderr, "WITNESS rows=%zu vk_load_ms=%.3f go_replay_ms=%.3f witness_build_ms=%.3f\n",
                totalRows, tVk - t0, tReplay1 - tReplay0, tWit1 - tReplay1);
        if (checkFold) {
            checkSharedFold(vk, pub, rowBufs);
            printf("FOLD_CHECK_MS %.3f\n", nowMs() - tWit1);
            return 0;
        }
        if (checkOnly) {
            checkWitnessTables(vk, pub, rowBufs);
            printf("WITNESS_CHECK_OK tables=%d channels=28 check_ms=%.3f\n",
                   OsakaVk::NUM_TABLES, nowMs() - tWit1);
            return 0;
        }
        if (outPubPath == "--prepare-images") {
            require(faultMode.empty() && images.empty() && !warmIters,"image preparation flags");
            prepareBlockImages(vk,pub,rowBufs,outProofPath,useMetal);
            printf("IMAGES_READY prepare_ms=%.3f\n",nowMs()-tWit1);
            return 0;
        }
        ProverStageTimings coldTm{};
        vector<u8> proofBytes = proveOsakaTables(vk, pub, rowBufs, AdversarialFaultConfig{faultMode},
                                                 useMetal, &coldTm, useBlas, images, warmIters == 0);

        ProverStageTimings bestWarmTm = coldTm;
        for (int w = 0; w < warmIters; w++) {
            ProverStageTimings wTm{};
            vector<u8> wBytes = proveOsakaTables(vk, pub, rowBufs, AdversarialFaultConfig{faultMode},
                                                 useMetal, &wTm, useBlas, {}, w+1 == warmIters);
            if (w == 0 || wTm.totalProveMs < bestWarmTm.totalProveMs) {
                bestWarmTm = wTm;
                proofBytes = std::move(wBytes);
            }
        }

        string verErr;
        double tVer0 = nowMs();
        bool verOk = verifyOsakaProof(vk, pub, proofBytes.data(), proofBytes.size(), &verErr);
        double tVer1 = nowMs();

        if (faultMode.empty())
            require(verOk, "honest proof failed self-verification: " + verErr);
        writeBinaryFile(outPubPath, &pub, sizeof(pub));
        writeBinaryFile(outProofPath, proofBytes.data(), proofBytes.size());

        if (faultMode.empty()) {
            printf("PROVED_AND_VERIFIED proof_bytes=%zu total_table_rows=%zu backend=%s%s\n",
                   proofBytes.size(), totalRows,
#ifdef SPLIFF_ENABLE_METAL
                   useMetal ? "Metal4+NEON" : "CPU-NEON",
                   useBlas ? "+Accelerate" : "");
#elif defined(OSAKA_CUDA)
                   "CUDA-sm86", "");
#else
                   "CPU-AVX512", "");
#endif
            printf("PUBLIC cfg=%s parent=%s block=%s\n", hexDigest(pub.cfgDigest).c_str(),
                   hexDigest(pub.parentHash).c_str(), hexDigest(pub.blockHash).c_str());
            printf("TIMINGS_MS vk_load=%.2f go_replay=%.2f witness_build=%.2f cold_prove=%.2f "
                   "warm_prove=%.2f pure_verify=%.3f\n",
                   tVk - t0, tReplay1 - tReplay0, tWit1 - tReplay1, coldTm.totalProveMs,
                   bestWarmTm.totalProveMs, tVer1 - tVer0);
            printf("PROVE_STAGES_MS trace_eval=%.2f commit_u1=%.2f logup_poly_sc=%.2f "
                   "proj_gram_ye_u2=%.2f fold_leaf_sc=%.2f block_sc=%.2f shared_fold=%.2f outer_cascade=%.2f\n",
                   bestWarmTm.traceEvalMs, bestWarmTm.commitU1Ms, bestWarmTm.logupPolyScMs,
                   bestWarmTm.projGramYeU2Ms, bestWarmTm.foldLeafScMs, bestWarmTm.blockScMs,
                   bestWarmTm.sharedFoldMs, bestWarmTm.outerCascadeMs);
            return 0;
        } else {
            if (verOk) {
                fprintf(stderr, "FATAL: dishonest-prover fault '%s' FALSELY VERIFIED!\n",
                        faultMode.c_str());
                return 2;
            }
            printf("DISHONEST_FAULT_REJECTED fault=%s proof_bytes=%zu verify_ms=%.3f reason=\"%s\"\n",
                   faultMode.c_str(), proofBytes.size(), tVer1 - tVer0, verErr.c_str());
            return 0;
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
