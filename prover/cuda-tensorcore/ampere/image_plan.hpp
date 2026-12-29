#pragma once
// Multilinear Karatsuba on the five bits of a coefficient index.
// A digit selects coefficients with that bit clear, set, or either.
// The corresponding interpolation factors in z = X^(2^bit) are
// 1-z, z^2-z and z. The same mask is applied to both operands.
namespace image_plan {
inline u32 mask(int term) {
    u32 bits = ~0u;
    for (int j = 0; j < 5; ++j, term /= 3) {
        if (term % 3 == 2)
            continue;
        for (int k = 0; k < 32; ++k)
            if (((k >> j) & 1) != term % 3)
                bits &= ~(1u << k);
    }
    return bits;
}
// The high three index bits form a polynomial in Z = X^4, Z^8 = -1.
// The low two are ordinary polynomial products of degree at most six.
inline int weight(int term, int bits, int i) {
    if (!bits)
        return int(i == 0);
    int d = 1 << (bits - 1), t = term % 3;
    int a = weight(term / 3, bits - 1, i - d);
    return t == 2 ? a : weight(term / 3, bits - 1, i - 2 * d * t) - a;
}
inline int basis(int term, int n, int i) {
    // weight takes the most significant split first.
    int rev = 0;
    for (int k = 0; k < n; ++k, term /= 3)
        rev = 3 * rev + term % 3;
    return weight(rev, n, i);
}
inline vector<u32> expand(const pcs::KeyMap &key) {
    constexpr int words = 2048 * 4 * 2;
    vector<u32> data(512 + 243 * words);
    for (int k = 0; k < 8; ++k)
        for (int i = 0; i < 27; ++i) {
            int c = basis(i, 3, k) - basis(i, 3, k + 8);
            CHECK(std::abs(c) <= 1);
            if (c)
                data[2 * k + (c < 0)] |= 1u << i;
        }
    par(243, [&](int job) {
        int group = job / 27, high = job % 27;
        u32 m = mask(group + 9 * high);
        data[128 + job] = m;
        auto dst = data.data() + 512 + job * words;
        for (int r = 0; r < 2048; ++r)
            for (int j = 0; j < 4; ++j) {
                u64 y = 0;
                for (u32 x = m; x; x &= x - 1)
                    y = canonical(y + key.a[r * 128 + j * 32 + std::countr_zero(x)]);
                for (int b = 0; b < 8; ++b) {
                    // One aligned uint4 holds the two k halves of two ranks.
                    int lane = b * 4 + r / 4 % 4;
                    int index = r / 32 * 256 + j / 2 * 128 + lane * 4 + j % 2 * 2 + r / 16 % 2;
                    dst[index] |= ((y >> (8 * b)) & 255) << (8 * (r % 4));
                }
            }
    });
    return data;
}
} // namespace image_plan
