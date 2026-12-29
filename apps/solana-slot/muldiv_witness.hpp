#pragma once
#include "muldiv.hpp"

namespace slot::muldiv {
inline void pack(const auto &extra, int tx, u32 *w, u32 *v, int pitch, std::string_view fault) {
    vector<int> base;
    int n = 0;
    for (auto &t : extra.tx) {
        base.push_back(n);
        n += t.mul.size();
    }
    require(n == count(tx), "MulDiv size");
    par_for(base.size(), [&](int t) {
        int i = base[t];
        for (auto [x, b, z, op] : extra.tx[t].mul) {
            const bool narrow = (op & 7) == 4;
            if (narrow) {
                x = u32(x);
                b = u32(b);
            }
            const int kind = op >> 4;
            const bool div = kind != 2;
            // The interpreter and device checks precede this normalization.
            u64 a = div ? (kind == 3 ? z : x / b) : x;
            u64 r = div ? (kind == 9 ? z : x % b) : 0;
            u64 d = b - r - div;
            u128 product = u128(a) * b;
            u128 out = div ? x : product;
            if (!div) {
                u64 mask = narrow ? UINT32_MAX : UINT64_MAX;
                out = (out & ~u128(mask)) | (z & mask);
            }
            u128 carries = 0;
            u64 c = 0;
            for (int k = 0; k < 7; ++k) {
                if (k < 4)
                    c += u16(r >> (16 * k));
                for (int j = 0; j < 4; ++j)
                    if (j <= k && k - j < 4)
                        c += u64(u16(a >> (16 * j))) * u16(b >> (16 * (k - j)));
                c >>= 16;
                carries |= u128(c) << (18 * k);
            }
            carries |= u128(div) << 126;
            carries |= u128((u64(u32(r)) + u32(d) + div) >> 32) << 127;
            if (!i && fault == "muldiv_opening")
                carries ^= 1;
            u64 words[] = {a, b, r, u64(out), u64(out >> 64), u64(carries), u64(carries >> 64), d};
            int pos = (i % 256) * pitch + (i / 256) * (stride / 32);
            memcpy(w + pos, words, sizeof words);
            memcpy(v + pos, words, sizeof words);
            // Extra Boolean rows require rem <= division bitwise and
            // result.high <= 1 - division bitwise.
            u64 flags[] = {r ^ (0 - u64(div)), u64(out >> 64) ^ (0 - u64(div))};
            memcpy(v + pos + checks / 32, flags, sizeof flags);
            ++i;
        }
    });
}
} // namespace slot::muldiv
