#pragma once
#include "poh.hpp"

namespace slot::poh {
using Entry = array<u8, 64>;

inline void pack(const Claim &c, const Entry *preimages, size_t count, u32 *w, u32 *v, int pitch,
                 std::string_view fault) {
    Shape s(c.count);
    require(count == size_t(s.entries), "PoH entry count");
    auto sha = ConeDesc::from_bytes({c.sha.data, c.sha.len});
    par_for(4, [&](int worker) {
        auto put = [&](u32 *dst, int start, const u64 *src, int n) {
            for (int j = 0; j < n; j += 64) {
                u64 words[64];
                std::copy_n(src + j, 64, words);
                transpose64(words);
                for (int k = 0; k < 64; ++k)
                    memcpy(dst + (64 * worker + k) * pitch + (start + j) / 32, &words[k], 8);
            }
        };
        auto boundary = [&](int off, const u64 *p) {
            put(w, off, p, 256);
            put(v, off, p, 256);
        };
        vector<u64> scratch, bits(sha.n);
        u64 input[768], cv[256], tick[256];
        auto compress = [&](int index) {
            sha.eval_64lanes(input, 1, nullptr, nullptr, 1, cv, scratch);
            put(w, s.block(index), scratch.data() + sha.wbase, sha.n);
            for (u32 j = 0; j < sha.n; ++j)
                bits[j] = scratch[sha.v_rows[j]];
            put(v, s.block(index), bits.data(), sha.n);
        };
        auto iv = [&]() {
            for (int j = 0; j < 256; ++j)
                input[j] = -u64((shred::iv[j / 32] >> (j % 32)) & 1);
        };
        for (int step = 0; step < s.length; ++step) {
            iv();
            for (int j = 0; j < 512; ++j) {
                u64 x = 0;
                for (int k = 0; k < 64; ++k) {
                    int ix = (worker * 64 + k) * s.length + step;
                    if (ix < s.entries)
                        x |= u64((preimages[ix][(j / 8) ^ 3] >> (j % 8)) & 1) << k;
                }
                input[256 + j] = step && j < 256 ? cv[j] : x;
            }
            // Change the previous hash of column one and recompute
            // all its gates, leaving only the column links inconsistent.
            if (!worker && !step && fault == "poh_link")
                input[256] ^= 2;
            if (!step)
                boundary(s.in, input + 256);
            compress(2 * step);
            std::copy_n(cv, 256, input);
            for (int j = 0; j < 512; ++j)
                input[256 + j] = -u64(s.pad(j, false));
            compress(2 * step + 1);
            if (step == s.last)
                std::copy_n(cv, 256, tick);
        }
        boundary(s.out, cv);
        iv();
        std::copy_n(tick, 256, input + 256);
        for (int j = 256; j < 512; ++j)
            input[256 + j] = -u64(s.pad(j, true));
        compress(s.tick);
        boundary(s.end, cv);
    });
}
} // namespace slot::poh
