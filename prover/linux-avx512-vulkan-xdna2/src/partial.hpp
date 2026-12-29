#pragma once
#include "ring.hpp"

namespace pcs {
// In Fp[i], i^2 = -1, X^32+1 splits into conjugate root pairs.
// Store one evaluation per pair. X^16 = i at each of these 16 roots,
// so the upper half of a real polynomial provides the imaginary part.
struct Quadratic {
    u64 a, b;
    Quadratic operator+(Quadratic y) const { return {canonical(a + y.a), canonical(b + y.b)}; }
    Quadratic operator-(Quadratic y) const {
        return {canonical(a + prime - y.a), canonical(b + prime - y.b)};
    }
    Quadratic operator*(Quadratic y) const {
        return {canonical(reduce(u128(a) * y.a) + prime - reduce(u128(b) * y.b)),
                reduce(u128(a) * y.b + u128(b) * y.a)};
    }
    bool operator==(const Quadratic &) const = default;
};
static_assert(sizeof(Quadratic) == 16);
struct PartialNTT {
    static constexpr int N = D / 2, lutSize = N * 4 * 16;
    // The shader takes a nibble expansion table and inverse transform,
    // followed by the frequency-major rows of the public key.
    vector<Quadratic> data;
    Quadratic forward[N][N];
    PartialNTT() : data(lutSize + N * N) {
        const Quadratic root{1256665153847200707ull, 833621311517414879ull};
        const Quadratic invN{(prime + 1) / N, 0};
        Quadratic powers[64] = {{1, 0}};
        for (int i = 1; i < 64; i++)
            powers[i] = powers[i - 1] * root;
        CHECK((powers[16] == Quadratic{0, 1}));
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < N; j++) {
                int index = (4 * k + 1) * j % 64;
                forward[k][j] = powers[index];
                data[lutSize + j * N + k] = invN * powers[(64 - index) % 64];
            }
            for (int plane = 0; plane < 4; plane++)
                for (unsigned m = 1; m < 16; m++)
                    data[(plane * 16 + m) * N + k] = data[(plane * 16 + (m & (m - 1))) * N + k] +
                                                     forward[k][plane * 4 + std::countr_zero(m)];
        }
    }
    explicit PartialNTT(const KeyMap &key) : PartialNTT() {
        data.resize(lutSize + N * N + key.n * rank / 2);
        par(key.n / D * rank, [&](int i) {
            for (int k = 0; k < N; k++) {
                Quadratic v{};
                for (int j = 0; j < N; j++)
                    v = v + forward[k][j] * Quadratic{key.a[i * D + j], key.a[i * D + j + N]};
                data[lutSize + N * N + i * N + k] = v;
            }
        });
    }
};
// The free suffix affects only the image. Check all quadratic factors of
// X^32+1 using the same real/imaginary packing as the binary commitment.
// Eliminate without division. A nonzero pivot is a unit in each factor.
inline bool blindOnto(const KeyMap &key) {
    CHECK(key.n == responseN);
    PartialNTT plan;
    for (auto &powers : plan.forward) {
        Quadratic basis[rank][rank]{};
        int pivots = 0;
        for (int i = responseN - blind; i < responseN && pivots < rank; i += D) {
            Quadratic v[rank]{};
            for (int j = 0; j < rank; ++j) {
                auto p = key.a.data() + i * rank + j * D;
                for (int k = 0; k < D / 2; ++k)
                    v[j] = v[j] + powers[k] * Quadratic{p[k], p[k + D / 2]};
            }
            for (int j = 0; j < rank; ++j) {
                if (v[j] == Quadratic{})
                    continue;
                if (basis[j][j] == Quadratic{}) {
                    std::copy_n(v, rank, basis[j]);
                    ++pivots;
                    break;
                }
                for (int k = j + 1; k < rank; ++k)
                    v[k] = basis[j][j] * v[k] - v[j] * basis[j][k];
            }
        }
        if (pivots != rank)
            return false;
    }
    return true;
}
} // namespace pcs
