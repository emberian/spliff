#pragma once
#include <spliff/public_wire.hpp>

namespace receipt {
using namespace spliff;
using Bytes = vector<u8>;
using Digest = array<u8, 32>;
using View = std::span<const u8>;

inline void require(bool ok, const char *error) {
    if (!ok) throw std::runtime_error(error);
}
inline void check(const char *error) {
    if (error) throw std::runtime_error(error);
}
template<class Fn> int run(Fn fn) {
    try {
        fn();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "REJECT %s\n", e.what());
        return 1;
    }
}

#ifdef SPLIFF_ENABLE_METAL
inline bool init_backend(const char *executable) {
    if (auto s = std::getenv("SPLIFF_CPU"); s && string(s) == "1") return false;
    auto root = std::filesystem::canonical(executable).parent_path().parent_path().parent_path();
    metal_ctx().init(root / "prover/libspliff/kernels.metal");
    return true;
}
#endif

// Leave SPLF untouched. The public file ends in a pair ID to catch storage
// corruption or mismatched downloads before expensive replay. This checksum
// is unkeyed. Acceptance always requires the library verifier.
inline Digest pair_id(View statement, View proof) {
    Hash h("spliff/apps/pair/v1");
    h.put(u64(statement.size()));
    h.bytes(statement.data(), statement.size());
    h.bytes(proof.data(), proof.size());
    return h.digest();
}
inline void save(const string &prefix, Bytes statement, const SuccinctProofWire &wire) {
    auto proof = wire.serialize();
    Digest id = pair_id(statement, proof);
    statement.insert(statement.end(), id.begin(), id.end());
    write_binary_file(prefix + ".public", statement);
    write_binary_file(prefix + ".proof", proof);
    std::printf("PROVED %s public=%zu proof=%zu\n", prefix.c_str(), statement.size(), proof.size());
}
inline Bytes load_file(const char *path, size_t limit) {
    auto n = std::filesystem::file_size(path);
    require(n > 0 && n <= limit, "file size");
    return read_binary_file(path);
}
struct Files {
    Bytes pub, proof;
    Files(const char *statement, const char *wire)
        : pub(load_file(statement, 64u << 20)), proof(load_file(wire, 1u << 20)) {
        require(pub.size() > 32 && proof.size() >= 64, "truncated receipt");
        auto id = pair_id(View(pub).first(pub.size() - 32), proof);
        require(std::equal(id.begin(), id.end(), pub.end() - 32), "receipt pair ID");
        pub.resize(pub.size() - 32);
    }
};

inline PublicStatement statement(const ConeDesc &cone, int k = 64, int lanes = 64) {
    PublicStatement s;
    s.shape = WorkloadShape(cone, k, k * lanes);
    s.pub.resize(s.shape.pub_u64_count());
    return s;
}
inline void read_planes(BitReader &br, PublicStatement &s) {
    require(br.get_bytes(s.pub.data(), s.pub.size() * sizeof(u64)), "public planes");
}
inline void write_planes(BitWriter &bw, const PublicStatement &s) {
    bw.put_bytes(reinterpret_cast<const u8 *>(s.pub.data()), s.pub.size() * sizeof(u64));
}

// Exercise actual proof checks independently of the file checksum.
template<class Verify> void controls(Bytes &proof, Verify verify) {
    for (size_t off : {size_t(44), proof.size() / 2, proof.size() - 9}) {
        proof[off] ^= 1;
        require(verify() != nullptr, "accepted changed proof");
        proof[off] ^= 1;
    }
    std::puts("PASS raw proof controls");
}
} // namespace receipt
