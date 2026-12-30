#include "slot_outer.hpp"
namespace {
using namespace paired;
void lap(const char *stage) {
    if (!getenv("SLOT_PROFILE"))
        return;
    static double start = now_ms();
    double stop = now_ms();
    fprintf(stderr, "%s %.2f ms\n", stage, stop - start);
    start = stop;
}
#include "local.hpp"

vector<u8> load(const string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    auto size = f.tellg();
    require(size > 0 && size < 2000000, "input length");
    vector<u8> bytes(size);
    f.seekg(0);
    require(bool(f.read((char *)bytes.data(), size)), "file read");
    return bytes;
}
void save(const string &path, span<const u8> a, span<const u8> b = {}) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write((const char *)a.data(), a.size());
    if (b.size())
        f.write((const char *)b.data(), b.size());
    f.close();
}
// Hashes of all 64 words from the native ARM implementation at (3,123).
// Also exercise a partial final column at the largest cap rank.
void check_backend() {
    auto &pk = slot::tucked::Cap::public_keys(3);
    const char *expected[] = {"26f1d5009890a2ba0e666426d4321de7fc5c640496bf10b90b8999ca81afce5d",
                              "7bc4b369dc7d9574499bf8e74cafd6aecef7fe55981045e6648695b65d3ff546",
                              "bfe38a370b7ba987a7192ee544af1f4ffef5c6c57882cb9ff846abc6c1735610"};
    int i = 0;
    for (auto *key : {&pk.root_ulibra, &pk.hop_keys.at(0), &pk.leaf_key}) {
        u64 data[64];
        key->expand_poly(3, 123, data);
        Hash h("matrix-test");
        h.put(data);
        require(hex(h.digest()) == expected[i++], "ARM matrix parity");
        vector<i8> w(17 * 64, -7);
        vector<u64> cpu, gpu;
        key->commit_cols_scalar_ref(w, w.size(), 2, 9, 22, cpu);
        key->commit_cols_fast_slots(w, w.size(), 2, 9, 22, gpu);
        require(cpu == gpu, "K0 cap parity");
    }
    slot::blocks::Key key;
    slot::blocks::check_separation(key);
    paired::Layout layout;
    slot::blocks::Commitments c((2048 + 19) * 64, layout);
    SharedBuf<u32> w(size_t(c.n) * 256 * 2, true);
    Hash("slot/test/block").get(w.p, w.byte_size(), 0);
    Data x(layout.size, true);
    c.send(key, w, x);
    c.check(key, w, x);
    fprintf(stderr, "Matrix, cap and block checks passed.\n");
}

void prove(const string &base, int warm, const string &dest) {
    lap("start");
    auto header = load(base + ".header"), prefix = load(base + ".prefix");
    require(header.size() == 193 && prefix.size() > 4104 && !memcmp(prefix.data(), "SLDGR\x08\0\0", 8),
            "SLDGR v8");
    std::ifstream f(base + ".witness", std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    auto get = [&](void *p, size_t n) {
        while (n) {
            auto m = std::min(n, size_t(1) << 28);
            f.read((char *)p, m);
            p = (char *)p + m;
            n -= m;
        }
    };
    char magic[8];
    get(magic, 8);
    require(!memcmp(magic, "SLCUDA08", 8), "witness version");
    u64 meta[8];
    get(meta, sizeof(meta));
    slot::Claim c{};
    c.count = meta[0];
    c.cu = meta[1];
    c.sigs = meta[2];
    c.slot = meta[3];
    c.parent = meta[4];
    bool small = c.count == 533;
    require((small && c.slot == 482658242) || (c.count == 557 && c.slot == 482653434), "capture");
    require(meta[7] == (small ? 53936128 : 101646336) && meta[5] > 0 && meta[5] <= 65536 &&
                meta[6] == (small ? 16744 : 8372) && prefix.size() == (small ? 12432 : 7980),
            "v8 dimensions");
    get(c.binding.data(), 32);
    get(c.first_chain.data(), 32);
    get(c.poh_start.data(), 32);
    get(c.poh_end.data(), 32);
    blake3_hasher hash;
    blake3_hasher_init_derive_key(&hash, "solcap/ledger/inclusion/v8");
    blake3_hasher_update(&hash, header.data(), header.size());
    u64 len = prefix.size();
    blake3_hasher_update(&hash, &len, 8);
    blake3_hasher_update(&hash, prefix.data(), prefix.size());
    Digest binding;
    blake3_hasher_finalize(&hash, binding.data(), 32);
    require(binding == c.binding, "slab binding");
    c.roots = prefix.data() + 10;
    c.pre = prefix.data() + len - 4096;
    c.post = c.pre + 2048;
    auto fee = load("cones/fee_rollback.cone"), sha = load("cones/sha256.cone"),
         swap = load("cones/shred_merkle_step.cone"), ed = load("cones/ed25519_canon255.cone"),
         blake = load("cones/blake3_g.cone");
    c.fee_cone = fee.data();
    c.fee_len = fee.size();
    c.sha = {sha.data(), sha.size()};
    c.swap = {swap.data(), swap.size()};
    c.ed = {ed.data(), ed.size()};
    c.blake = {blake.data(), blake.size()};
    lap("prefix");
    PackedLeaf leaf(c, meta[5], meta[6]);
    int rows = int(meta[7]);
    SharedBuf<u32> w(size_t(rows) * 8), v(w.n);
    lap("init");
    get(w.p, w.byte_size());
    get(v.p, v.byte_size());
    get(leaf.v.p, leaf.v.byte_size());
    require(f.peek() == EOF, "trailing slab");
    for (int k = 0; k < 256; k++)
        std::copy_n(w.p + k * (rows / 32), leaf.rows / 32, leaf.w.p + k * (leaf.rows / 32));
    lap("read");
    auto &gpu = dev::device();
    Frame job;
    leaf.prepare_bridge();
    for (int i = 0; i <= warm; i++) {
        lap("begin");
        double start = now_ms(), local;
        auto digest = [&] {
            Frame local_buffers;
            auto digest = leaf.run();
            lap("stage 1");
            local = now_ms();
            leaf.bridge(digest, w, v);
            return digest;
        }();
        lap("lift");
        double bridge = now_ms();
        slot::RowWire wire;
        slot::prove_or_verify(c, wire, rows, digest, &w, &v, &leaf.g);
        check(cuCtxSynchronize());
        double end = now_ms();
        auto stem = dest + "-" + std::to_string(i);
        save(stem + ".header", header);
        save(stem + ".spliff", prefix, wire.buf);
        double written = now_ms();
        double kernels = gpu.elapsed();
        printf("%llu,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%zu\n", c.slot, i, local - start, bridge - local,
               end - bridge, kernels, end - start, written - start, slot_attempts,
               prefix.size() + wire.pos);
        fflush(stdout);
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--check") {
            check_backend();
            return 0;
        }
        if (argc != 4)
            throw std::runtime_error("prove_cuda SLOT WARM OUTPUT_STEM");
        int n = std::stoi(argv[2]);
        paired::require(n >= 0 && n <= 100, "warm count");
        prove(argv[1], n, argv[3]);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "slot: %s\n", e.what());
        return 1;
    }
}
