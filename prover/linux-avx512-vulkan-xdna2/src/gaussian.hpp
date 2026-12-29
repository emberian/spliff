#pragma once
#include "partial.hpp"
namespace pcs {
// Compare in the integer domain before the Q192 acceptance draw.
inline bool allowedShift(i128 squared) {
    return squared >= 0 && squared <= variance / 144;
}
// The pad and mask rings act on disjoint sets of coordinates. Each
// evaluation must span all three base-field limbs of the cubic field.
inline bool spansCubic(std::span<const F> weights) {
    u64 basis[3][3]{};
    int pivots = 0;
    for (auto f : weights) {
        u64 v[] = {f.a, f.b, f.c};
        for (int j = 0; j < 3; ++j) {
            if (!v[j])
                continue;
            if (!basis[j][j]) {
                std::copy_n(v, 3, basis[j]);
                if (++pivots == 3)
                    return true;
                break;
            }
            for (int k = j + 1; k < 3; ++k)
                v[k] = fromSigned(i128(basis[j][j]) * v[k] - i128(v[j]) * basis[j][k]);
        }
    }
    return false;
}
// A single Fiat-Shamir challenge covers all three equations in every column.
struct Terminal {
    struct Opening {
        Image u;
        Eval value, mask;
    };
    const KeyMap &key;
    vector<F> row, basis;
    vector<Opening> pub;
    vector<const i32 *> data;
    Opening image(const i32 *x) const {
        Opening u{};
        par(10, [&](int job) {
            if (job == 8)
                u.value = evaluate(x, row, active);
            else if (job == 9)
                u.mask = evaluate(x + active, basis, 2 * terms * D);
            else
                for (int j = job * 16; j < (job + 1) * 16; j++) {
                    i128 acc = 0;
                    for (int i = 0; i < key.n; i += D) {
                        auto a = &key.a[i * rank + j / D * D];
                        for (int k = 0; k <= j % D; k++)
                            acc += i128(x[i + k]) * a[j % D - k];
                        for (int k = j % D + 1; k < D; k++)
                            acc -= i128(x[i + k]) * a[D + j % D - k];
                    }
                    u.u[j] = fromSigned(acc);
                }
        });
        return u;
    }
    Digest challenge(Hash h, const Opening &v) const {
        h.put(v.u);
        h.put(v.value);
        h.put(v.mask);
        return h.digest();
    }
    void subtract(Opening &v, const vector<Ring> &c) const {
        for (size_t i = 0; i < pub.size(); i++) {
            i128 t[width] = {};
            for (int k = 0; k < width; k += D)
                for (int a = 0; a < D; a++)
                    for (int j = 0; j < D; j++)
                        t[k + (a + j) % D] += i128(a + j < D ? c[i][a] : -c[i][a]) * pub[i].u[k + j];
            for (int j = 0; j < width; ++j)
                v.u[j] = fromSigned(i128(v.u[j]) - t[j]);
            auto x = act(c[i], pub[i].value.data(), false), m = act(c[i], pub[i].mask.data(), false);
            for (int j = 0; j < D; j++) {
                v.value[j] = v.value[j] - x[j];
                v.mask[j] = v.mask[j] - m[j];
            }
        }
    }
    int finish(Tape &tape, Coins *coins, const CDT *cdt) {
        require(blindOnto(key) && spansCubic(std::span(row).subspan(height[last] / D, pad / D)) &&
                    spansCubic(basis),
                "terminal blinding rank");
        Hash prefix = tape.h;
        prefix.put(variance);
        prefix.put(responseN);
        auto challenges = [&](Digest seed) {
            Hash h("spliff/private/terminal");
            h.put(seed);
            return draw(h, pub.size());
        };
        Digest seed{};
        int tries = 0;
        Short z(responseN);
        if (tape.prove) {
            Short a(responseN), b(responseN);
            vector<i64> shiftSum(responseN);
            for (;;) {
                require(++tries <= 256, "Gaussian retry limit");
                // Convolve two independent integer CDT samples. The variance
                // and the Q192 rejection factors include both components.
                cdt->draw(a, *coins);
                cdt->draw(b, *coins);
                for (int i = 0; i < responseN; ++i)
                    a[i] = 512 * a[i] + b[i];
                seed = challenge(prefix, image(a.data()));
                auto c = challenges(seed);
                par(responseN / D, [&](int ring) {
                    i64 sum[D]{};
                    for (size_t j = 0; j < data.size(); j++)
                        shift(c[j], data[j] + ring * D, sum);
                    std::copy_n(sum, D, shiftSum.data() + ring * D);
                });
                i128 norm = 0;
                for (auto t : shiftSum)
                    norm += i128(t) * t;
                if (!allowedShift(norm))
                    continue;
                i128 delta = 0;
                for (int i = 0; i < responseN; ++i) {
                    i64 t = a[i] + shiftSum[i];
                    require(std::abs(t) < (1ll << 27), "Gaussian range");
                    z[i] = t;
                    delta += i128(t) * t - i128(a[i]) * a[i];
                }
                // D(z)/(e D(y)), with delta = ||z||^2 - ||y||^2.
                const i128 exponent = 2 * variance + delta;
                if (exponent < (i128(1) << 54) &&
                    cdt->accept(exponent <= 0 ? 0 : i64(exponent), *coins))
                    break;
            }
            OPENSSL_cleanse(a.data(), a.size() * 4);
            OPENSSL_cleanse(b.data(), b.size() * 4);
            OPENSSL_cleanse(shiftSum.data(), shiftSum.size() * 8);
        }
        tape.data(&seed, sizeof(seed));
        constexpr i64 bias = 1 << 27;
        vector<u8> packed(responseN / 2 * 7);
        if (tape.prove)
            for (int i = 0; i < responseN; i += 2) {
                u64 w = (z[i] + bias) | ((z[i + 1] + bias) << 28);
                memcpy(&packed[i / 2 * 7], &w, 7);
            }
        tape.data(packed.data(), packed.size());
        tape.end();
        if (!tape.prove) {
            i128 sq = 0;
            for (int i = 0; i < responseN; i += 2) {
                u64 w = 0;
                memcpy(&w, &packed[i / 2 * 7], 7);
                for (int j = i; j <= i + 1; j++, w >>= 28) {
                    i64 t = z[j] = i64(w & (2 * bias - 1)) - bias;
                    require(t * t <= 196 * variance, "response bound");
                    sq += t * t;
                }
            }
            require(3 * sq <= 4 * i128(variance) * responseN, "response norm");
            auto nonce = image(z.data());
            subtract(nonce, challenges(seed));
            require(challenge(prefix, nonce) == seed, "terminal response");
        }
        return tries;
    }
};
} // namespace pcs
