// Arithmetic adapted from the local Alpenglow reference. The Miller line
// formulas and exponent chain follow blst, Copyright Supranational LLC,
// Apache-2.0. This translation records canonical base-field products.
#include "pairing.hpp"
#include <algorithm>
#include <cstdio>

static void check_stake(const Tables &t, const u64 *stakes, u64 expected, IO<5, 3> *rows, size_t voters) {
    require(t.selects.size() == 13 * voters, "quorum dimensions");
    std::vector<u64> prefix{0};
    u128 total = 0;
    for (size_t i = 0; i < t.selects.size() / 13; i++) {
        total += stakes[i];
        u128 sum = u128(prefix.back()) + stakes[i] * t.selects[13 * i][3];
        require(sum <= UINT64_MAX, "stake overflow");
        prefix.push_back(u64(sum));
    }
    require(total <= UINT64_MAX && prefix.back() == expected && 5 * u128(expected) >= 4 * total,
            "stake quorum");
    for (size_t i = 0; i < t.selects.size(); i++) {
        auto [a, b, z, sel] = t.selects[i];
        size_t j = i / 13;
        rows[i] = {{prefix[j], stakes[j], sel | (a << 1), (a >> 63) | (b << 1), b >> 63},
                   {prefix[j + 1], z, 1}};
    }
}

extern "C" size_t slot_pairing(const u8 *keys, const u64 *stakes, const u8 *selected, size_t voters,
                               const u8 *msg, const u8 *sig, const u8 *aggregate, u64 expected, Inputs *dst,
                               size_t capacity, IO<5, 3> *quorum, const char *mutation) {
    try {
        Tables t;
        t.wide.reserve(capacity);
        bls::Capture capture(&t);
        bls::G1 sum;
        for (size_t i = 0; i < voters; i++) {
            blst_p1_affine pt;
            require(blst_p1_uncompress(&pt, keys + 48 * i) == BLST_SUCCESS && selected[i] <= 1, "BLS key");
            sum.conditional(bls::G1(pt), selected[i]);
        }
        check_stake(t, stakes, expected, quorum, voters);
        blst_p1_affine pk;
        require(blst_p1_uncompress(&pk, aggregate) == BLST_SUCCESS && !sum.inf && sum.x == bls::F(pk.x) &&
                    sum.y == bls::F(pk.y),
                "G1 aggregate");
        blst_p2_affine signature, h;
        require(blst_p2_uncompress(&signature, sig) == BLST_SUCCESS, "G2 signature");
        blst_p2 hash;
        static constexpr char dst_pop[] = "BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_";
        blst_hash_to_g2(&hash, msg, 43, (const u8 *)dst_pop, sizeof(dst_pop) - 1, nullptr, 0);
        blst_p2_to_affine(&h, &hash);
        bls::pairing(pk, signature, h);
        require(t.wide.size() <= capacity, "Mul384 capacity");
        // Preserve AB=Qp+R while making only the canonicality predicate false.
        if (string_view(mutation) == "noncanonical") {
            auto &row = t.wide[0];
            require(std::any_of(row.begin() + 12, row.begin() + 18, [](auto x) { return x != 0; }),
                    "nonzero quotient");
            for (int j = 12; j < 18; j++)
                if (row[j]-- != 0)
                    break;
            u128 carry = 0;
            for (int j = 0; j < 6; j++) {
                carry += u128(row[18 + j]) + radix384::prime[j];
                row[18 + j] = u64(carry);
                carry >>= 64;
            }
        }
        std::atomic<bool> good = true;
        par_for((t.wide.size() + 127) / 128, [&](int g) {
            try {
                for (size_t i = g * 128; i < std::min(t.wide.size(), size_t(g + 1) * 128); ++i) {
                    radix384::carry(t.wide[i]);
                    dst[i] = t.wide[i];
                }
            } catch (...) {
                good = false;
            }
        });
        require(good, "Mul384 polynomial carry");
        if (string_view(mutation) == "mul384_carry")
            dst[0][24] ^= 1;
        return t.wide.size();
    } catch (const std::exception &e) {
        fprintf(stderr, "pairing: %s\n", e.what());
        return 0;
    }
}
