#pragma once
#include "ntt.hpp"
#include "circuit.hpp"
// Exact schoolbook binary negacyclic convolution. Each set input bit selects
// one signed rotation of the coefficient-domain key. No transform for the
// multiply. Direct Horner evaluation converts only the final output for comparison.
static void schoolbook(const Key &key, const u32 *w, const u32 *expected) {
    constexpr int group = 8;
    par(2 * K / group, [&](int task) {
        int i = task % 2, c0 = task / 2 * group;
        u32 p = P[i];
        alignas(64) i64 acc[group][4][256] = {};
        alignas(64) i32 pair[4][512];
        for (u32 r = 0; r < key.rings; r++) {
            auto a = key.coeff.data() + (i * key.rings + r) * 1024;
            for (int row = 0; row < 4; row++)
                for (int j = 0; j < 256; j++) {
                    i32 x = a[row * 256 + j];
                    pair[row][j] = -x;
                    pair[row][256 + j] = x;
                }
            for (int c = 0; c < group; c++) {
                auto src = w + ((c0 + c) * key.rings + r) * 8;
                for (int t = 0; t < 8; t++)
                    for (u32 bits = src[t]; bits; bits &= bits - 1) {
                        int off = 256 - 32 * t - std::countr_zero(bits);
                        for (int row = 0; row < 4; row++) {
                            auto to = acc[c][row];
                            auto from = pair[row] + off;
#pragma clang loop unroll_count(4)
                            for (int j = 0; j < 256; j += 4) {
                                auto v = vld1q_s32(from + j);
                                vst1q_s64(to + j, vaddw_s32(vld1q_s64(to + j), vget_low_s32(v)));
                                vst1q_s64(to + j + 2, vaddw_high_s32(vld1q_s64(to + j + 2), v));
                            }
                        }
                    }
            }
        }
        for (int c = 0; c < group; c++)
            for (int row = 0; row < 4; row++) {
                u32 coef[256];
                for (int j = 0; j < 256; j++)
                    coef[j] = (acc[c][row][j] % p + p) % p;
                for (int j = 0; j < 256; j++) {
                    u64 x = power(key.n[i].root, 1 + 2 * __builtin_bitreverse8(j), p), y = 0;
                    for (int t = 255; t >= 0; t--)
                        y = (y * x + coef[t]) % p;
                    CHECK(y == expected[(c0 + c) * 2048 + i * 1024 + row * 256 + j]);
                }
            }
    });
}
