#pragma once
#include <spliff/cone.hpp>
#include <array>
#include <string_view>
#include <stdexcept>
#include <span>
using namespace spliff;
using Inputs = std::array<u64, 40>;
using Row = std::array<u64, 4>;
using std::string_view;
inline void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

struct Tables {
    std::vector<Inputs> wide;
    std::vector<Row> selects;
};
// Transpose a batch of 64 little-endian machine words to bit planes.
inline void transpose64(u64 *p) {
    u64 mask = 0x00000000ffffffffULL;
    for (unsigned shift = 32; shift; shift >>= 1, mask ^= mask << shift) {
        for (unsigned i = 0; i < 64; i = (i + shift + 1) & ~shift) {
            u64 change = ((p[i] >> shift) ^ p[i + shift]) & mask;
            p[i] ^= change << shift;
            p[i + shift] ^= change;
        }
    }
}
template <size_t N, size_t M> struct IO {
    std::array<u64, N> in{};
    std::array<u64, M> out{};
};
template <size_t N, size_t M, typename Generate>
inline bool evaluate(const ConeDesc &d, size_t n, Generate gen, u64 *packedW = nullptr,
                     u64 *packedV = nullptr, size_t pitch = 0, size_t offset = 0) {
    require(d.inputs <= N * 64 && d.outputs <= M * 64, "cone geometry");
    std::atomic<bool> valid = true;
    par_for((n + 63) / 64, [&](int group) {
        thread_local std::vector<u64> scratch;
        u64 in[N * 64]{}, expected[M * 64]{}, out[M * 64]{};
        size_t first = size_t(group) * 64;
        size_t count = std::min(n - first, size_t(64));
        // The bit-sliced evaluator checks every lane, including padding.
        // Duplicate a valid instance for cones that reject zero inputs.
        for (size_t i = 0; i < 64; ++i) {
            auto row = gen(first + (i < count ? i : 0));
            for (size_t j = 0; j < N; ++j)
                in[64 * j + i] = row.in[j];
            for (size_t j = 0; j < M; ++j)
                expected[64 * j + i] = row.out[j];
        }
        for (size_t j = 0; j < N; ++j)
            transpose64(in + 64 * j);
        d.eval_64lanes(in, 1, nullptr, nullptr, 1, out, scratch);
        for (size_t j = 0; j < M; ++j)
            transpose64(out + 64 * j);
        for (size_t j = 0; j < M; ++j)
            for (size_t i = 0; i < count; ++i)
                if (expected[64 * j + i] != out[64 * j + i])
                    valid = false;
        if (packedW) {
            auto off = offset + size_t(group / 4) * ((d.n + 63) / 64);
            for (unsigned b = 0; b < d.n; b += 64) {
                u64 w[64]{}, v[64]{};
                for (unsigned j = 0; j < 64 && b + j < d.n; j++) {
                    w[j] = scratch[d.wbase + b + j];
                    v[j] = scratch[d.v_rows[b + j]];
                }
                transpose64(w);
                transpose64(v);
                for (unsigned j = 0; j < count; j++) {
                    auto index = (first % 256 + j) * pitch + off + b / 64;
                    packedW[index] = w[j];
                    packedV[index] = v[j];
                }
            }
        }
    });
    return valid;
}
inline ConeDesc load_cone(const char *name) {
    auto d = ConeDesc::load(std::filesystem::path("cones") / (std::string(name) + ".cone"));
    require(d.key == name, "cone key");
    return d;
}
