#pragma once
// Optional CPU share of the local Bin1 projection. SLOT_ACCELERATE=1 sends
// the last `tail` blocks through cblas_sgemm while Metal covers the rest.
namespace accelerate {
constexpr int tail = 256;
inline bool enabled() {
    auto value = getenv("SLOT_ACCELERATE");
    return value && !strcmp(value, "1");
}

// Every operand is -1, 0 or 1 and a row has 65,536 terms, so each partial
// sum is an integer of magnitude <= 2^16 and float32 arithmetic is exact
// in any summation order.
inline void project(const SharedBlockBin1 &key, const u32 *w, int count, i32 *out) {
    constexpr int n = SharedBlockBin1::H_BLK, m = SharedBlockBin1::R_ROWS;
    static_assert(n <= (1 << 24));
    vector<float> a(size_t(count) * n), b(size_t(m) * n), y(size_t(count) * m);
    par_for(count + m, [&](int row) {
        bool data = row < count;
        auto src = data ? w + size_t(row) * (n / 32) : key.raw.p + size_t(row - count) * (n / 16);
        auto dst = data ? a.data() + size_t(row) * n : b.data() + size_t(row - count) * n;
        for (int i = 0; i < n / 32; ++i) {
            u32 x = src[i], d = data ? 0 : src[i + n / 32];
            for (int k = 0; k < 32; ++k)
                dst[i * 32 + k] = float(int((x >> k) & 1) - int((d >> k) & 1));
        }
    });
    amx_sgemm_row_major(false, true, count, m, n, 1, a.data(), n, b.data(), n, 0, y.data(), m);
    for (size_t i = 0; i < y.size(); ++i)
        out[i] = i32(y[i]);
}
} // namespace accelerate
