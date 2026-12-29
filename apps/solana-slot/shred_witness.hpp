#pragma once
#include "shred.hpp"

// Bit-slice 64 packets per worker. Inputs to the next compression come
// directly from the emitted circuit, including at every Merkle level.
namespace slot::shred {
inline void pack(const Claim &c, const u8 *packets_in, u32 *w, u32 *v, int pitch,
                 std::string_view fault) {
    Cones cones(c);
    par_for(stripes(c.count) * 4, [&](int worker) {
        int group = worker / 4, first = worker % 4 * 64;
        const u8 *p[64];
        for (int i = 0; i < 64; ++i)
            p[i] = packets_in + packet_bytes * index(c.count, group, first + i) + 66;
        auto plane = [&](int byte, int b) {
            u64 x = 0;
            for (int i = 0; i < 64; ++i)
                x |= u64((p[i][byte] >> b) & 1) << i;
            return x;
        };
        auto store = [&](u32 *dst, int start, const u64 *src, int n) {
            for (int j = 0; j < n; j += 64) {
                u64 block[64]{};
                std::copy_n(src + j, std::min(64, n - j), block);
                transpose64(block);
                for (int i = 0; i < 64; ++i)
                    memcpy(dst + (first + i) * pitch + (group * stride + start + j) / 32, &block[i], 8);
            }
        };
        vector<u64> scratch;
        auto cone = [&](const ConeDesc &d, int start, u64 *in, u64 *out) {
            d.eval_64lanes(in, 1, nullptr, nullptr, 1, out, scratch);
            store(w, start, scratch.data() + d.wbase, d.n);
            thread_local u64 bits[compression];
            for (u32 i = 0; i < d.n; ++i)
                bits[i] = scratch[d.v_rows[i]];
            store(v, start, bits, d.n);
        };
        u64 cv[256], node[320]{};
        for (int level = -1; level < stages; ++level) {
            bool leaf = level < 0;
            if (!leaf) {
                u64 in[321];
                for (int k = 0; k < 160; ++k) {
                    in[k] = cv[bit(k / 8, k % 8)];
                    in[160 + k] = plane(1019 + 20 * level + k / 8, k % 8);
                }
                in[320] = 0;
                for (int i = 0; i < 64; ++i)
                    in[320] |= (u64(((index(c.count, group, first + i) % 32) >> level) & 1) << i);
                if (!worker && !level && fault == "path_swap")
                    in[320] ^= 1;
                cone(cones.swap, step(level), in, node);
            }
            for (int k = 0; k < 256; ++k)
                cv[k] = -u64((iv[k / 32] >> (k % 32)) & 1);
            int start = leaf ? 0 : step(level) + route;
            for (int block = 0; block < (leaf ? leaf_blocks : 2); ++block) {
                u64 in[768];
                std::copy_n(cv, 256, in);
                for (int j = 0; j < 64; ++j) {
                    int at = 64 * block + j;
                    for (int b = 0; b < 8; ++b) {
                        u64 x = -u64((fixed_byte(leaf, at) >> b) & 1);
                        if (at >= tag && at < (leaf ? leaf_len : node_len))
                            x = leaf ? plane(at - tag, b) : node[8 * (at - tag) + b];
                        if (leaf && !worker && at == tag + 24 && !b && fault == "shred_payload")
                            x ^= 1ULL << 32;
                        in[256 + bit(j, b)] = x;
                    }
                }
                cone(cones.sha, start + block * compression, in, cv);
            }
        }
        u64 active[prefix]{}, diff[differences]{}, allowed[guard]{};
        for (int i = 0; i < 64; ++i) {
            int size = (p[i][22] | int(p[i][23]) << 8) - 88;
            for (int j = 0; j < size; ++j)
                active[j] |= 1ULL << i;
        }
        for (int j = 0; j < payload; ++j) {
            diff[j] = active[j] ^ active[j + 1];
            for (int b = 0; b < 8; ++b)
                allowed[8 * j + b] = active[j] ^ plane(24 + j, b);
            if (!worker && !j && fault == "shred_payload")
                allowed[0] ^= 1ULL << 32;
        }
        store(w, mask, active, prefix);
        store(v, mask, active, prefix);
        store(v, mask + prefix, diff, differences);
        store(v, mask + prefix + differences, allowed, guard);
    });
}
} // namespace slot::shred
