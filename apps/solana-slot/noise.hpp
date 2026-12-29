#pragma once
#include <spliff/zk_gaussian.hpp>
namespace noise {
using namespace spliff;
constexpr u128 cuts[] = {
#include "build/cdt.inc"
};

// Independent 128-bit magnitude draws and one sign bit per lane. Scan
// every threshold, including those above eight standard deviations.
inline void draw(const Hash &source, i32 *out, size_t n) {
    constexpr size_t batch = 512;
    SPLIFF_CHECK(n % 8 == 0);
    u128 uniform[batch];
    u8 sign[batch / 8];
    for (size_t pos = 0; pos < n; pos += batch) {
        size_t m = std::min(batch, n - pos);
        source.get(uniform, m * 16, pos * 16);
        source.get(sign, m / 8, n * 16 + pos / 8);
        for (size_t i = 0; i < m; i += 8) {
            uint64x2x2_t x[4];
            uint64x2_t counts[4]{};
            for (int j = 0; j < 4; j++)
                x[j] = vld2q_u64(reinterpret_cast<const u64 *>(uniform + i + 2 * j));
            for (u128 cut : cuts) {
                auto hi = vdupq_n_u64(u64(cut >> 64)), lo = vdupq_n_u64(u64(cut));
                for (int j = 0; j < 4; j++) {
                    auto low = vcgeq_u64(x[j].val[0], lo);
                    auto high = x[j].val[1];
                    counts[j] -= vcgtq_u64(high, hi) | (vceqq_u64(high, hi) & low);
                }
            }
            for (int j = 0; j < 8; j++) {
                i32 mag = counts[j / 2][j % 2];
                out[pos + i + j] = ((sign[i / 8] >> j) & 1) ? -mag : mag;
            }
        }
    }
}
} // namespace noise
