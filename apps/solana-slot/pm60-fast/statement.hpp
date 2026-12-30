#pragma once
#include "common.h"
#include <array>
#include <vector>

// The aggregate relation is R-linear, so the verifier can reconstruct
// the Schnorr nonce for every equation with the same ring challenge.
// Suffix layout, in rings after the H data coefficients:
//   0..17     CU and signature counts, 9 rings each
//   18..49    signed LtHash deltas and wrap counts, 16 rings each
//   50..61    sums of four radix-65536 limbs of (before,fee,after)
//   62..64    carry between consecutive aggregate payer limbs
//   65..87    reserved
//   88..127   rank-20 secret and error
namespace receipt {
constexpr int equations = 22;
using Actions = std::array<Ring, RANK + equations>;
struct Frame {
    Seed panels;
    u32 sums[2][64];
    Ring root[RANK];
};
static_assert(sizeof(Frame) == 32 + 512 + RANK * 512 && PAD == 88);
inline u64 load64(const u8 *p) {
    u64 x;
    memcpy(&x, p, 8);
    return x;
}
inline int load16(const u8 *p) { return p[0] + 256 * p[1]; }

inline Seed statement(const u8 *header, const u8 *prefix, size_t n, const Frame &f) {
    blake3_hasher h;
    init_hash(&h, "slot/aggregate/v1");
    blake3_hasher_update(&h, header, 193);
    blake3_hasher_update(&h, &n, 8);
    blake3_hasher_update(&h, prefix, n);
    blake3_hasher_update(&h, &f, sizeof f);
    return finish_hash(&h);
}
inline Seed challenge(Seed transcript, const Actions &nonce) {
    blake3_hasher h;
    init_hash(&h, "slot/response/v1");
    blake3_hasher_update(&h, &transcript, 32);
    blake3_hasher_update(&h, nonce.data(), sizeof nonce);
    return finish_hash(&h);
}
inline Actions targets(const Frame &f, const u8 *post) {
    Actions t{};
    memcpy(t.data(), f.root, sizeof f.root);
    for (int j = 0; j < 2; j++)
        for (int k = 0; k < 64; k++)
            t[RANK + j].a[k] = f.sums[j][k];
    for (int j = 0; j < 1024; j++)
        t[RANK + 2 + j / 64].a[j % 64] = residue(load16(post + 2 * j) - load16(post - 2048 + 2 * j));
    for (int j = RANK; j < int(t.size()); j++)
        transform(&t[j], 0);
    return t;
}

inline Actions apply(const Key60 &key, const i64 *z) {
    Actions result{};
    std::vector<Ring> freq(WIDE / D);
#ifdef SLOT_WRITER
#pragma omp parallel for num_threads(8)
#endif
    for (int i = 0; i < WIDE / D; i++)
        freq[i] = ring_residues(z + i * D);
#ifdef SLOT_WRITER
#pragma omp parallel for num_threads(8)
#endif
    for (int j = 0; j < RANK; j++)
        key_row(&key, freq.data(), 0, j, &result[j]);
    auto p = z + H;
    for (int k = 0; k < D; k++) {
        for (int t = 0; t < 2; t++) {
            i64 sum = 0;
            for (int i = 0; i < 9; i++)
                sum += p[(t * 9 + i) * 64 + k];
            result[RANK + t].a[k] = signed60(sum);
        }
        for (int i = 0; i < 16; i++)
            result[RANK + 2 + i].a[k] =
                signed60(i128(p[(18 + i) * 64 + k]) - 65536 * i128(p[(34 + i) * 64 + k]));
        for (int i = 0; i < 4; i++) {
            i128 diff = i128(p[(50 + i) * 64 + k]) - p[(54 + i) * 64 + k] - p[(58 + i) * 64 + k];
            if (i)
                diff += p[(61 + i) * 64 + k];
            if (i < 3)
                diff -= 65536 * i128(p[(62 + i) * 64 + k]);
            result[RANK + 18 + i].a[k] = signed60(diff);
        }
    }
    for (int j = RANK; j < int(result.size()); j++)
        transform(&result[j], 0);
    return result;
}
} // namespace receipt
