#pragma once
#include "compact_leaf.hpp"
#include "ntt.hpp"
namespace compact {
// A centered integer lift of each B4 limb. Every coefficient of the
// unreduced product with a binary block is below 2^46 in magnitude.
// This permits a single outer field check without any modular quotients.
struct B4 {
    Words freq;
    B4() : freq(CommitWidth * 256) {
        par(256, [&](int r) {
            for (int i = 0; i < 2; i++) {
                auto p = &freq[r * CommitWidth + i * PrimeWidth];
                u32 src[PrimeWidth];
                Key::sampleCoefficients(i * 256 + r, P[i], src);
                for (int j = 0; j < PrimeWidth; j++)
                    p[j] = residue(i64(src[j]) - (src[j] > P[i] / 2 ? P[i] : 0));
                for (int j = 0; j < PrimeWidth; j += 256)
                    block.forward(p + j);
            }
        });
    }
    void apply(const i8 *x, i8 *digits) const {
        u128 sum[CommitWidth]{};
        for (int r = 0; r < 256; r++) {
            u64 f[256];
            for (int k = 0; k < 256; k++)
                f[k] = x[r * 256 + k];
            block.forward(f);
            for (int j = 0; j < CommitWidth; j++)
                sum[j] += u128(freq[r * CommitWidth + j]) * f[j % 256];
            if (r % 32 == 31)
                for (auto &v : sum)
                    v = red(v);
        }
        for (int j = 0; j < CommitWidth; j += 256) {
            u64 p[256];
            for (int k = 0; k < 256; k++)
                p[k] = red(sum[j + k]);
            block.inverse(p);
            for (int k = 0; k < 256; k++)
                split(i64(p[k]) - (p[k] > Q / 2 ? Q : 0), digits + (j + k) * 6, 6);
        }
    }
    Vec adjoint(const Vec &v) const {
        Vec out(Height);
        for (int h = 0; h < 3; h++) {
            Words y(CommitWidth);
            for (int j = 0; j < CommitWidth; j++)
                y[j] = h == 0 ? v[j].a : h == 1 ? v[j].b : v[j].c;
            for (int j = 0; j < CommitWidth; j += 256)
                block.forward(&y[j]);
            par(256, [&](int r) {
                u128 s[256]{};
                for (int j = 0; j < CommitWidth; j++)
                    s[j % 256] += u128(y[j]) * freq[r * CommitWidth + (j ^ 255)];
                u64 p[256];
                for (int k = 0; k < 256; k++)
                    p[k] = red(s[k]);
                block.inverse(p);
                for (int k = 0; k < 256; k++)
                    out[r * 256 + k] += Basis[h].scale(p[k]);
            });
        }
        return out;
    }
};
struct Bin1 {
    Words bits = Words(256 * Height / 32);
    explicit Bin1(const Hash &tr) {
        Hash h(PC_WIRE_PREFIX "/cuda/shared-Bin1/v4");
        h.put(tr.digest());
        h.expand(bits.data(), bits.size() * 8);
    }
    void apply(const u64 *w, i8 *out) const {
        for (int j = 0; j < 256; j++) {
            int x = 0;
            auto p = &bits[j * Height / 32];
            for (int k = 0; k < Height / 64; k++)
                x += std::popcount(w[k] & p[2 * k]) - std::popcount(w[k] & p[2 * k + 1]);
            split(x, out + j * 3, 3);
        }
    }
    Vec adjoint(const Vec &v) const {
        Vec q(Height);
        // Bit transpose eight projection rows, then look up the sum of
        // the selected coefficients. Both signs use the same table.
        vector<array<E, 256>> lut(32);
        for (int i = 0; i < 32; i++)
            for (int k = 1; k < 256; k++)
                lut[i][k] = lut[i][k & (k - 1)] + v[i * 8 + std::countr_zero(unsigned(k))];
        par(Height / 64, [&](int i) {
            for (int j = 0; j < 32; j++) {
                auto p = &bits[j * 8 * Height / 32 + 2 * i];
                for (int k = 0; k < 8; k++) {
                    u64 left = 0, right = 0;
                    for (int b = 0; b < 8; b++) {
                        auto src = p + b * Height / 32;
                        left |= ((src[0] >> k) & 0x0101010101010101ull) << b;
                        right |= ((src[1] >> k) & 0x0101010101010101ull) << b;
                    }
                    for (int b = 0; b < 8; b++)
                        q[64 * i + k + 8 * b] +=
                            lut[j][u8(left >> (8 * b))] - lut[j][u8(right >> (8 * b))];
                }
            }
        });
        return q;
    }
};
using Accelerator = void (*)(const Public &, const Witness &, const Bin1 &, vector<u32> &,
                             vector<i32> &);
struct Tables {
    const Public &s;
    int masks;
    Geometry geo;
    Masks bits, gram;
    explicit Tables(const Public &s)
        : s(s), masks(s.m() + s.blocks * CommitWidth * 6),
          geo{2 * Arity, (masks + 8192) / D + Blind, 2}, bits(s.bits + lg(Arity) + 1, 3, masks),
          gram(s.bits + 1, 2, bits.end()) {
        require(gram.end() <= geo.used(), "mask storage");
    }
    void first(const Witness &wit, const B4 &a, Digits &x, Coins &coins) {
        x.resize(size_t(geo.cols) * geo.width());
        geo.randomize(x, coins, 0, geo.cols);
        par(Arity * s.blocks, [&](int i) {
            auto src = &wit.w[size_t(i) * Height / 64];
            i8 *p = &x[size_t(i / s.blocks) * geo.width()];
            int b = i % s.blocks;
            for (int k = 0; k < Height; k++)
                p[b * Height + k] = (src[k / 64] >> (k % 64)) & 1;
            a.apply(p + b * Height, p + s.m() + b * CommitWidth * 6);
        });
        bits.generate(x, coins);
        gram.generate(x, coins);
    }
    vector<u32> second(const Witness &wit, const Bin1 &j, Digits &x, Accelerator gpu) const {
        vector<u32> g(Arity * Arity);
        if (gpu) {
            vector<i32> y(Arity * s.blocks * 256);
            gpu(s, wit, j, g, y);
            par(Arity * s.blocks, [&](int i) {
                i8 *p = &x[size_t(Arity + i / s.blocks) * geo.width() + i % s.blocks * 768];
                for (int k = 0; k < 256; k++)
                    split(y[256 * i + k], p + 3 * k, 3);
            });
        } else {
            par(Arity * s.blocks, [&](int i) {
                j.apply(&wit.w[size_t(i) * Height / 64],
                        &x[size_t(Arity + i / s.blocks) * geo.width() + i % s.blocks * 768]);
            });
            par(Arity, [&](int i) {
                auto v = &wit.v[size_t(i) * s.m() / 64];
                for (int b = i; b < Arity; b++) {
                    auto u = &wit.v[size_t(b) * s.m() / 64];
                    u32 a = 0;
                    for (int k = 0; k < s.m() / 64; k++)
                        a += std::popcount(u[k] & v[k]);
                    g[i * Arity + b] = g[b * Arity + i] = a;
                }
            });
        }
        par(Arity, [&](int i) {
            i8 *p = &x[size_t(i + Arity) * geo.width() + s.blocks * 768];
            for (int k = 0; k < Arity; k++)
                split(g[i * Arity + k], p + k * 3, 3);
        });
        return g;
    }
};
} // namespace compact
