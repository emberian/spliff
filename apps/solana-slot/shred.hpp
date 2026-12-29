#pragma once
#include "slot_layout.hpp"

// A stripe contains 256 independent paths. All links stay in the same
// column, so the outer row and its full-rotation opening suffice.
namespace slot::shred {
constexpr char leaf_domain[] = "\0SOLANA_MERKLE_SHREDS_LEAF";
constexpr char node_domain[] = "\1SOLANA_MERKLE_SHREDS_NODE";
constexpr u32 iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
constexpr int tag = sizeof(leaf_domain) - 1, packet_bytes = 1205, payload = 963;
static_assert(tag == 26 && sizeof(node_domain) == tag + 1);
constexpr int leaf_len = tag + 1019, node_len = tag + 40;
constexpr int compression = 27648, route = 1024, stages = 6;
constexpr int leaf_blocks = 17, path = leaf_blocks * compression;
constexpr int mask = path + stages * (route + 2 * compression);
constexpr int prefix = 1024, differences = 1024, guard = 7744;
constexpr int stride = mask + prefix + differences + guard;
static_assert(stride % 64 == 0 && payload * 8 <= guard);

inline int stripes(int tx) { return tx == 557 ? 3 : 4; }
inline int packets(int tx) { return tx == 557 ? 768 : 896; }
inline int index(int tx, int group, int col) { return std::min(256 * group + col, packets(tx) - 1); }
inline int rows(int tx) { return ((stride * stripes(tx) + 65535) / 65536) * 65536; }
inline int step(int i) { return path + i * (route + 2 * compression); }
// SHA words and chaining values are numeric u32, while Merkle nodes use
// big-endian digest bytes and the routing descriptor uses byte order.
inline int bit(int byte, int b) { return 8 * (byte ^ 3) + b; }
inline int message(int base, int byte, int b) {
    return base + (byte / 64) * compression + 256 + bit(byte % 64, b);
}
inline u8 fixed_byte(bool leaf, int offset) {
    int length = leaf ? leaf_len : node_len;
    int padded = leaf ? leaf_blocks * 64 : 128;
    if (offset < tag)
        return u8(leaf ? leaf_domain[offset] : node_domain[offset]);
    if (offset == length)
        return 0x80;
    if (offset >= padded - 2)
        return u8(length * 8 >> (8 * (padded - 1 - offset)));
    return 0;
}

struct Cones {
    ConeDesc sha, swap;
    explicit Cones(const Claim &c)
        : sha(ConeDesc::from_bytes({c.sha.data, c.sha.len}).with_pub_inputs(0)),
          swap(ConeDesc::from_bytes({c.swap.data, c.swap.len}).with_pub_inputs(0)) {
        if (sha.n != compression || sha.inputs != 768 || sha.ties != 768 || sha.outputs != 256 ||
            swap.n != 961 || swap.inputs != 321 || swap.ties != 321 || swap.outputs != 320)
            throw std::runtime_error("shred descriptors");
    }
};
} // namespace slot::shred
