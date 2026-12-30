#pragma once
#include "commit.hpp"
struct PackedCommit : Backend {
    // For a fixed output monomial, reverse the witness bits and
    // negate the wrapped terms. The 8 key byte planes stay unsigned.
    static vector<u32> pack_key(const Key &key) {
        vector<u32> packed(RANK * L * 8 * 16);
        par(RANK * L, [&](int i) {
            for (int plane = 0; plane < 8; plane++)
                for (int j = 0; j < 16; j++) {
                    u32 v = 0;
                    for (int k = 0; k < 4; k++)
                        v |= u32(u8(key[i].a[4 * j + k] >> (8 * plane))) << (8 * k);
                    packed[(i * 8 + plane) * 16 + j] = v;
                }
        });
        return packed;
    }
    static void combine(const i32 *planes, Image *out) {
        par(PANEL, [&](int col) {
            for (int j = 0; j < RANK; j++)
                for (int d = 0; d < D; d++) {
                    const i32 *a = planes + ((col * RANK + j) * D + d) * 8;
                    i128 v = 0;
                    for (int r = 7; r >= 0; r--)
                        v = v * 256 + a[r];
                    out[col][j].a[d] = signed60(v);
                }
        });
    }
};
