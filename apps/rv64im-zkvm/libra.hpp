#pragma once

// Libra mask R(X) = sum_i u_i (2X_i - 1) + v_i (X_i^2 - X_i).
// Each summand has zero Boolean sum. Pack u,v as two length-256
// polynomials over Fp3. The extra coefficients are independently random.
// Thus coefficient zero of sum_i X^(-i) ((2r_i-1)u + r_i(r_i-1)v)
// is precisely R(r). Use the same negacyclic ring for the mask opening.
template <class Fp> struct Libra {
    static constexpr int degree = 256, rings = 2 * 3 * 8, count = degree * rings + CW;
    static constexpr int level = 11;
    using Poly = array<Fp, degree>;
    using Commitment = array<u32, CW>;
    using Digits = array<i32, count>;
    using Seed = array<u8, 32>;
    using Challenge = array<int, degree>;
    static constexpr Fp unit{1, 0, 0};
    struct Opening {
        Commitment u2;
        Poly value;
        Seed challenge;
        Digits z;
    };
    static_assert(sizeof(Opening) == CW * 4 + degree * sizeof(Fp) + 32 + count * 4);
    Digits secret{};
    Poly u{}, v{};
    Fp prefix{};
    static Seed randomSeed() {
        Seed seed;
        arc4random_buf(seed.data(), seed.size());
        return seed;
    }
    static Commitment commit(const Key &key, const Digits &a) {
        Commitment c{};
        key.accumulate(c.data(), a.data(), a.data() + degree * rings, 1, rings);
        return c;
    }
    // Use signed base-256 digits with a positive high digit. Decoding
    // arbitrary responses is a linear map in Fp, including negative lifts.
    static Fp decode(const Digits &a, int pos) {
        u64 limb[3];
        for (int j = 0; j < 3; ++j) {
            i128 x = 0;
            for (int k = 7; k >= 0; --k)
                x = x * 256 + a[pos + (8 * j + k) * degree];
            limb[j] = fromSigned(x);
        }
        return Fp{limb[0], limb[1], limb[2]};
    }
    void init(const Key &key, Opening &proof) {
        Hash h("apps/Libra/coefficients/v1");
        h.put(randomSeed());
        u64 offset = 0;
        auto draw = [&](int pos) {
            for (int j = 0; j < 3; ++j) {
                u64 a;
                do {
                    h.get(&a, sizeof(a), offset);
                    offset += sizeof(a);
                    a &= (1ull << 61) - 1;
                } while (a == (1ull << 61) - 1);
                for (int k = 0; k < 8; ++k) {
                    int digit = int(a & 255) - 256 * int((a & 255) >= 128);
                    a = (a - digit) >> 8;
                    secret[pos + (8 * j + k) * degree] = digit;
                }
            }
            return decode(secret, pos);
        };
        for (int j = 0; j < degree; ++j) {
            u[j] = draw(j);
            v[j] = draw(j + 24 * degree);
        }
        Hash noise("apps/Libra/noise/v1");
        noise.put(randomSeed());
        i8 r[CW];
        Blind::sample(noise, r);
        std::copy_n(r, CW, secret.begin() + rings * degree);
        proof.u2 = commit(key, secret);
    }
    void mask(int i, int remaining, Fp &p0, Fp &p1, Fp &quadratic) const {
        Fp scale{1ull << remaining, 0, 0};
        p0 = p0 + scale * (prefix - u[i]);
        p1 = p1 + scale * (prefix + u[i]);
        quadratic = quadratic + scale * v[i];
    }
    void advance(int i, Fp t) {
        prefix = prefix + (t + t - unit) * u[i] + t * (t - unit) * v[i];
    }
    static Poly evaluate(const Digits &a, const vector<Fp> &r) {
        Poly y{};
        for (int j = 0; j < degree; ++j) {
            Fp l = decode(a, j), q = decode(a, j + 24 * degree);
            for (int i = 0; i < int(r.size()); ++i) {
                auto term = (r[i] + r[i] - unit) * l + r[i] * (r[i] - unit) * q;
                if (j >= i)
                    y[j - i] = y[j - i] + term;
                else
                    y[j - i + degree] = y[j - i + degree] - term;
            }
        }
        return y;
    }
    static Challenge expand(Seed seed) {
        Hash x("apps/Libra/challenge/v1");
        x.put(seed);
        Challenge c{};
        for (int left = 48, offset = 0; left;) {
            u8 bytes[256];
            x.get(bytes, sizeof(bytes), offset);
            offset += sizeof(bytes);
            for (int i = 0; i < 256 && left; i += 2)
                if (!c[bytes[i]]) {
                    c[bytes[i]] = (bytes[i + 1] & 1) ? 1 : -1;
                    --left;
                }
        }
        return c;
    }
    static Seed bind(Hash h, const Poly &value, const Commitment &cm, const Poly &y) {
        h.bytes("apps/Libra/terminal/v1", 23);
        h.put(value);
        h.put(cm);
        h.put(y);
        return h.digest();
    }
    static bool bounds(const Digits &z) {
        u128 norm = 0;
        auto var = spliff::CdtGaussianSampler::variance_for_level(level);
        for (i64 x : z) {
            u64 sq = u64(x * x);
            if (sq > 100 * var)
                return false;
            norm += sq;
        }
        return 100 * norm <= u128(135) * var * count;
    }
    static Digits shift(const Challenge &c, const Digits &a) {
        Digits out{};
        for (int i = 0; i < degree; ++i)
            if (c[i])
                for (int p = 0; p < count; p += degree)
                    for (int j = 0; j < degree; ++j)
                        out[p + ((i + j) % degree)] += (i + j >= degree ? -c[i] : c[i]) * a[p + j];
        return out;
    }
    void open(const Key &key, Hash h, const vector<Fp> &r, Opening &proof) const {
        proof.value = evaluate(secret, r);
        CHECK(proof.value[0] == prefix);
        spliff::CdtGaussianSampler reject(randomSeed());
        auto variance = reject.variance_for_level(level);
        vector<i64> z(count), delta(count);
        for (int attempt = 0; attempt < 256; ++attempt) {
            // Fresh proposal, both first messages and the challenge are
            // regenerated together on every rejection.
            Digits y{};
            Hash seed("apps/Libra/Gaussian/v1");
            seed.put(randomSeed());
            for (int start = 0; start < count; start += CW) {
                i8 block[CW];
                for (int k = 0; k <= level; ++k) {
                    Hash stream = seed;
                    stream.put(start);
                    stream.put(k);
                    Blind::sample(stream, block);
                    for (int j = 0; j < std::min(CW, count - start); ++j)
                        y[start + j] = 3 * y[start + j] + block[j];
                }
            }
            proof.challenge = bind(h, proof.value, commit(key, y), evaluate(y, r));
            auto d = shift(expand(proof.challenge), secret);
            for (int j = 0; j < count; ++j) {
                delta[j] = d[j];
                proof.z[j] = y[j] + d[j];
                z[j] = proof.z[j];
            }
            if (bounds(proof.z) && reject.accept_shifted(z.data(), delta.data(), count, variance))
                return;
        }
        throw std::runtime_error("Gaussian rejection limit");
    }
    static bool verify(const Key &key, Hash h, const vector<Fp> &r, const Opening &proof) {
        if (r.empty() || r.size() >= degree || !bounds(proof.z))
            return false;
        for (auto x : proof.value)
            if (!x.valid())
                return false;
        auto c = expand(proof.challenge);
        auto cm = commit(key, proof.z);
        for (int i = 0; i < 2; ++i) {
            u32 poly[degree], mod = P[i];
            for (int j = 0; j < degree; ++j)
                poly[j] = c[j] < 0 ? mod - 1 : c[j];
            key.a.ntt[i].forward(poly);
            for (int j = i * Module; j < (i + 1) * Module; ++j) {
                if (proof.u2[j] >= mod)
                    return false;
                auto sub = u64(poly[j % degree]) * proof.u2[j] % mod;
                cm[j] = (cm[j] + mod - sub) % mod;
            }
        }
        Poly y = evaluate(proof.z, r);
        for (int i = 0; i < degree; ++i)
            if (c[i])
                for (int j = 0; j < degree; ++j) {
                    Fp &a = y[(i + j) % degree];
                    bool neg = (c[i] < 0) != (i + j >= degree);
                    a = neg ? a + proof.value[j] : a - proof.value[j];
                }
        return proof.challenge == bind(h, proof.value, cm, y);
    }
};
