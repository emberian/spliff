#pragma once
#include "slot_layout.hpp"

// Fold the B4 blocks of each column with the same signed weights for both
// primes. The outer witness includes r, e, C and the exact signed quotient
// of A W + A' r + e - C by the corresponding prime, in coefficient order.
namespace slot::bridge {
constexpr int size = 256, rank = 7, secrets = 14, width = size * rank;
constexpr int noise = (secrets + rank) * size, inputs = size + secrets;
constexpr int residue = 16 * noise, quotient = residue + 2 * width * 32;
constexpr int extra = 5 * 65536;
static_assert(quotient + 2 * width * 32 <= extra);
// With binary inputs, signed 16-bit masks and a signed 30-bit quotient,
// even a worst-case lifted equation is strictly smaller than p61.
static_assert((256LL * 65536 + secrets * 256LL * 32768 + 32768 + 1 + (1LL << 29)) * (1LL << 31) <
              PRIME61);
inline vector<int> signs(const array<u8, 32> &leaf, int blocks) {
    Hash h("solcap/b4-block-fold/v3");
    h.put(leaf);
    h.put(blocks);
    array<u8, 32> bytes;
    h.get(bytes.data(), bytes.size());
    vector<int> out(blocks);
    for (int i = 0; i < blocks; ++i)
        out[i] = (bytes[i / 8] >> (i % 8) & 1) ? -1 : 1;
    return out;
}
struct Inverse {
    u32 p, tw[256], inv;
    explicit Inverse(const NTT256 &n) : p(n.p), inv(mod_pow31(256, p - 2, p)) {
        for (int i = 1; i < 256; ++i)
            tw[i] = mod_pow31(n.z[i].w, p - 2, p);
    }
    void apply(u32 *x) const {
        for (int d = 1; d < 256; d *= 2)
            for (int b = 0; b < 256; b += 2 * d) {
                u32 w = tw[(256 + b) / (2 * d)];
                for (int j = b; j < b + d; ++j) {
                    u32 a = x[j], t = x[j + d];
                    x[j] = a + t >= p ? a + t - p : a + t;
                    x[j + d] = u64(a + p - t) * w % p;
                }
            }
        for (int j = 0; j < 256; ++j)
            x[j] = u64(x[j]) * inv % p;
    }
};

struct PublicKey {
    Inverse inv[2];
    vector<u32> coeff;
    explicit PublicKey(const SharedBlockB4Key &key)
        : inv{Inverse(key.ntt[0]), Inverse(key.ntt[1])}, coeff(2 * inputs * width) {
        par_for(2 * inputs, [&](int k) {
            int a = k / inputs, j = k % inputs;
            auto src = j < size ? key.freq.data() + (a * size + j) * width
                                : key.blind_freq.data() + (a * secrets + j - size) * width;
            auto dest = coeff.data() + k * width;
            std::copy_n(src, width, dest);
            for (int i = 0; i < rank; ++i)
                inv[a].apply(dest + i * size);
        });
    }
};

#ifdef SPLIFF_ENABLE_METAL
// Compute the small quotient modulo the *other* CRT prime. Its magnitude
// bound makes the centered lift unique. The outer equation uses the
// original integer coefficients and checks the quotient independently.
struct Lift : PublicKey {
    vector<u32> cross;
    u32 divide[2];
    explicit Lift(const SharedBlockB4Key &key) : PublicKey(key), cross(coeff) {
        for (int a = 0; a < 2; ++a) {
            u32 p = P_B4[1 - a];
            divide[a] = mod_pow31(P_B4[a], p - 2, p);
        }
        par_for(2 * inputs * rank, [&](int i) {
            auto &ntt = key.ntt[1 - i / (inputs * rank)];
            u32 *x = cross.data() + i * size;
            for (int j = 0; j < size; ++j)
                if (x[j] >= ntt.p)
                    x[j] -= ntt.p;
            ntt.forward(x);
        });
    }
    bool column(const SharedBlockB4Key &key, const vector<int> &weight, const u32 *w,
                const i8 *mask, const u32 *c, u32 *out) const {
        vector<i16> z(inputs * size + width);
        for (int b = 0; b < int(weight.size()); ++b) {
            for (int j = 0; j < 65536; ++j)
                z[j] += weight[b] * int((w[b * 2048 + j / 32] >> (j % 32)) & 1u);
            for (int j = 0; j < noise; ++j)
                z[65536 + j] += weight[b] * mask[b * noise + j];
        }
        std::fill_n(out, extra / 32, 0u);
        memcpy(out, z.data() + 65536, noise * sizeof(i16));
        for (int a = 0; a < 2; ++a) {
            u32 p = P_B4[a], q = P_B4[1 - a];
            auto *y = out + residue / 32 + a * width;
            auto *carry = out + quotient / 32 + a * width;
            i64 acc[width]{};
            for (int b = 0; b < int(weight.size()); ++b)
                for (int j = 0; j < width; ++j)
                    acc[j] += i64(weight[b]) * c[(2 * b + a) * width + j];
            for (int j = 0; j < width; ++j)
                y[j] = (acc[j] % p + p) % p;
            vector<u128> sum(width);
            for (int i = 0; i < inputs; ++i) {
                u32 x[size];
                for (int j = 0; j < size; ++j) {
                    int v = z[i * size + j];
                    x[j] = v < 0 ? q + v : v;
                }
                key.ntt[1 - a].forward(x);
                auto row = cross.data() + (a * inputs + i) * width;
                for (int j = 0; j < width; ++j)
                    sum[j] += u64(x[j % size]) * row[j];
            }
            for (int i = 0; i < width; ++i)
                carry[i] = sum[i] % q;
            for (int i = 0; i < rank; ++i) {
                inv[a].apply(y + i * size);
                inv[1 - a].apply(carry + i * size);
            }
            for (int i = 0; i < width; ++i) {
                i64 diff = i64(carry[i]) + z[inputs * size + i] - y[i];
                i64 v = u64((diff % q + q) % q) * divide[a] % q;
                if (v > q / 2)
                    v -= q;
                if (v < -(1LL << 29) || v >= (1LL << 29))
                    return false;
                carry[i] = u32(v) & ((1u << 30) - 1);
            }
        }
        return true;
    }
};
#endif
} // namespace slot::bridge
