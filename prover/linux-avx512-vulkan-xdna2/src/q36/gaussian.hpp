#pragma once
#include "ring.hpp"
namespace pcs {
// Compare in the integer domain before the Q192 acceptance draw.
constexpr bool allowedShift(i128 squared) { return squared >= 0 && squared <= shiftLimit; }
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
// Test the blind-only suffix separately in every degree-eight factor.
inline bool blindOnto(const KeyMap &key) {
    Slot basis[slots][rank][rank]{};
    int pivots[slots]{};
    for (int r = (key.n - blind) / D; r < key.n / D; r++) {
        Image a;
        std::copy_n(key.a.data() + r * width, width, a.data());
        for (int k = 0; k < width; k += D)
            transform(a.data() + k);
        for (int s = 0; s < slots; s++) {
            if (pivots[s] == rank)
                continue;
            Slot v[rank];
            for (int j = 0; j < rank; j++)
                std::copy_n(a.data() + j * D + s * 8, 8, v[j].c);
            for (int j = 0; j < rank; j++) {
                if (v[j] == Slot{})
                    continue;
                auto p = basis[s][j];
                if (p[j] == Slot{}) {
                    std::copy_n(v, rank, p);
                    ++pivots[s];
                    break;
                }
                for (int k = j + 1; k < rank; k++)
                    v[k] = v[k].mul(p[j], s) - v[j].mul(p[k], s);
            }
        }
    }
    return std::all_of(pivots, pivots + slots, [](int x) { return x == rank; });
}
inline Ring sampleUnit(Hash &h) {
    Ring c{};
    do {
        array<u8, 128> bytes;
        h.get(bytes.data(), bytes.size());
        h.put(1u);
        int k = 0;
        for (u8 x : bytes)
            if (x < 255) {
                c[k++] = i8(int(x % 5) - 2);
                if (k == D)
                    break;
            }
        if (k == D && unit(c))
            return c;
    } while (true);
}
// Batch the column openings after the final evaluation. The Schnorr
// relation has a single witness, commitment and unit challenge.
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
        return {key.apply(x), evaluate(x, row, active), evaluate(x + active, basis, 2 * terms * D)};
    }
    Digest challenge(Hash h, const Opening &v) const {
        h.put(v.u);
        h.put(v.value);
        h.put(v.mask);
        return h.digest();
    }
    static void add(Opening &dst, const Opening &u, const Ring &c) {
        for (int k = 0; k < width; k += D) {
            i64 v[D]{}, x[D];
            std::copy_n(u.u.data() + k, D, x);
            shift(c, x, v);
            for (int i = 0; i < D; i++)
                dst.u[k + i] = qadd(dst.u[k + i], qfrom(v[i]));
        }
        auto x = act(c, u.value.data(), false), m = act(c, u.mask.data(), false);
        for (int j = 0; j < D; j++) {
            dst.value[j] = dst.value[j] + x[j];
            dst.mask[j] = dst.mask[j] + m[j];
        }
    }
    int finish(Tape &tape, Coins *coins, const CDT *cdt) {
        require(spansCubic(std::span(row).subspan(height[last] / D, pad / D)) && spansCubic(basis),
                "terminal blinding rank");
        Hash prefix = tape.h;
        prefix.put(variance);
        prefix.put(responseN);
        Hash batch = prefix;
        batch.put(compactWire ? 0x42415436u : 0x42415435u);
        vector<Ring> coeff(pub.size());
        Opening leaf{};
        for (auto &c : coeff)
            c = sampleUnit(batch);
        vector<Opening> scaled(pub.size());
        par(pub.size(), [&](int i) { add(scaled[i], pub[i], coeff[i]); });
        for (auto &v : scaled) {
            for (int k = 0; k < width; k++)
                leaf.u[k] = qadd(leaf.u[k], v.u[k]);
            for (int k = 0; k < D; k++) {
                leaf.value[k] = leaf.value[k] + v.value[k];
                leaf.mask[k] = leaf.mask[k] + v.mask[k];
            }
        }
        prefix.put(challenge(prefix, leaf));
        auto challengeUnit = [&](Digest seed) {
            Hash h("spliff/private/terminal");
            h.put(seed);
            return sampleUnit(h);
        };
        Digest seed{};
        int tries = 0;
        Short z(responseN);
        if (tape.prove) {
            Short a(responseN), b(responseN);
            vector<i64> shiftSum(responseN);
            Short witness(responseN);
            par(responseN / D, [&](int r) {
                i64 v[D]{};
                for (size_t i = 0; i < data.size(); i++)
                    shift(coeff[i], data[i] + r * D, v);
                for (int k = 0; k < D; k++) {
                    CHECK(v[k] >= INT32_MIN && v[k] <= INT32_MAX);
                    witness[r * D + k] = v[k];
                }
            });
            for (;;) {
                require(++tries <= 256, "Gaussian retry limit");
                // Convolve two independent integer CDT samples. The variance
                // and the Q192 rejection factors include both components.
                cdt->draw(a, *coins);
                cdt->draw(b, *coins);
                for (int i = 0; i < responseN; ++i)
                    a[i] = sampleScale * a[i] + b[i];
                seed = challenge(prefix, image(a.data()));
                auto c = challengeUnit(seed);
                par(responseN / D, [&](int ring) {
                    i64 sum[D]{};
                    shift(c, witness.data() + ring * D, sum);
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
                    require(std::abs(t) < (1ll << 31), "Gaussian range");
                    z[i] = t;
                    delta += i128(t) * t - i128(a[i]) * a[i];
                }
                // D(z)/(e D(y)), with delta = ||z||^2 - ||y||^2.
                const i128 exponent = 2 * variance + delta;
                if (exponent < (i128(1) << 58) && cdt->accept(exponent <= 0 ? 0 : i64(exponent), *coins))
                    break;
            }
            OPENSSL_cleanse(witness.data(), witness.size() * 4);
            OPENSSL_cleanse(a.data(), a.size() * 4);
            OPENSSL_cleanse(b.data(), b.size() * 4);
            OPENSSL_cleanse(shiftSum.data(), shiftSum.size() * 8);
        }
        tape.data(&seed, sizeof(seed));
        tape.data(z.data(), z.size() * sizeof(i32));
        tape.end();
        if (!tape.prove) {
            i128 sq = 0;
            for (i64 t : z) {
                require(t * t <= coordinateLimit2, "response bound");
                sq += t * t;
            }
            require(sq <= responseLimit2, "response norm");
            auto nonce = image(z.data());
            auto c = challengeUnit(seed);
            for (auto &x : c)
                x = -x;
            add(nonce, leaf, c);
            require(challenge(prefix, nonce) == seed, "terminal response");
        }
        return tries;
    }
};
} // namespace pcs
