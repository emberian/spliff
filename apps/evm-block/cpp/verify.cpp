#include "protocol_engine.hpp"
#include <charconv>

using namespace zkevm;

static Digest parseHex32(string s) {
    if (s.starts_with("0x") || s.starts_with("0X"))
        s = s.substr(2);
    require(s.size() == 64, "expected 64-hex-char 32-byte digest");
    Digest d{};
    for (int i = 0; i < 32; i++) {
        unsigned v = 0;
        const char *p = s.data() + i * 2;
        auto [end, ec] = std::from_chars(p, p + 2, v, 16);
        require(ec == std::errc{} && end == p + 2, "invalid hex byte in digest");
        d[i] = u8(v);
    }
    return d;
}

static vector<u8> readAllBytes(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(bool(f), string("cannot open file: ") + path);
    auto sz = f.tellg();
    require(sz >= 0 && sz <= (16 << 20), "file size out of bounds");
    vector<u8> out(static_cast<size_t>(sz));
    f.seekg(0);
    if (sz > 0)
        require(bool(f.read(reinterpret_cast<char *>(out.data()), sz)), "read failed");
    return out;
}

int main(int argc, char **argv) {
    try {
        // Supports BOTH:
        //   1. `verify_evm_block <emitted_vk_dir> <public_96B_file> <proof.spliff>`
        //      (for `scripts/test_proof_tampering.py --public <pub> --proof <proof>`)
        //   2. `verify_evm_block <emitted_vk_dir> <proof.spliff> <cfg_digest_hex> <parent_hash_hex> <block_hash_hex>`
        //      (direct header-only hex CLI!)
        require(argc == 4 || argc == 6,
                "usage:\n"
                "  verify_evm_block <emitted_vk_dir> <public_96B_file> <proof.spliff>\n"
                "  verify_evm_block <emitted_vk_dir> <proof.spliff> <cfg_digest_hex> <parent_hash_hex> <block_hash_hex>");

        double t0 = nowMs();
        OsakaVk vk;
        vk.loadAll(argv[1]);
        double tVk = nowMs();

        PublicStatement96 pub{};
        vector<u8> proofBytes;
        if (argc == 4) {
            auto pubRaw = readAllBytes(argv[2]);
            require(pubRaw.size() == sizeof(PublicStatement96),
                    "public statement file must be exact 96 bytes (cfg_digest || parent_hash || block_hash)");
            memcpy(&pub, pubRaw.data(), sizeof(pub));
            proofBytes = readAllBytes(argv[3]);
        } else {
            proofBytes = readAllBytes(argv[2]);
            pub.cfgDigest = parseHex32(argv[3]);
            pub.parentHash = parseHex32(argv[4]);
            pub.blockHash = parseHex32(argv[5]);
        }

        string err;
        double tVerStart = nowMs();
        bool ok = verifyOsakaProof(vk, pub, proofBytes.data(), proofBytes.size(), &err);
        double tDone = nowMs();

        if (!ok) {
            fprintf(stderr, "REJECT %s\n", err.c_str());
            return 2;
        }
        printf("ACCEPT proof_bytes=%zu pure_verify_ms=%.3f total_ms=%.3f vk_load_ms=%.3f\n",
               proofBytes.size(), tDone - tVerStart, tDone - t0, tVk - t0);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "REJECT %s\n", e.what());
        return 2;
    }
}
