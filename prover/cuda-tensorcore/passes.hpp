#pragma once
#include "circuit.hpp"
struct Projection {
    int m, blocks, len;
    Shared<u32> raw{2 * (L / 32) * K}, j2;
    explicit Projection(int m) : m(m), blocks(m / L), len(blocks * K), j2(K * len / 16) {
        CHECK(m % L == 0);
    }
    void expand(const Hash &h) {
        h.expand(raw.p, raw.size());
        Hash h2 = h;
        h2.put(2u);
        h2.expand(j2.p, j2.size());
    }
};
struct Fold {
    int m;
    Shared<i8> alpha{K * T};

    explicit Fold(int m) : m(m) {}
    void sample(const Hash &h) {
        u8 x[8192];
        h.get(x, sizeof(x));
        int n = 0;
        for (auto a : x)
            if (a != 255) {
                alpha[n++] = int(a) - 127;
                if (n == K * T)
                    return;
            }
        CHECK(false);
    }
    void cpu(const u32 *w, i16 *z, int rows) const {
        // Byte tables for groups of eight columns. A small transpose
        // converts packed witness words into 8-column indices.
        vector<array<i16, T>> t(32 * 256);
        for (int i = 0; i < 32; i++)
            for (int j = 1; j < 256; j++) {
                auto &l = t[i * 256 + j];
                auto &prev = t[i * 256 + (j & (j - 1))];
                for (int h = 0; h < T; h++)
                    l[h] = prev[h] + alpha[(i * 8 + __builtin_ctz(unsigned(j))) * T + h];
            }
        par((rows + 1023) / 1024, [&](int task) {
            int start = task * 1024;
            for (int b = start; b < std::min(rows, start + 1024); b += 32) {
                u8 ix[32][32];
                for (int i = 0; i < 32; i++) {
                    u32 a[8];
                    for (int k = 0; k < 8; k++)
                        a[k] = w[(8 * i + k) * (rows / 32) + b / 32];
                    for (int s = 0; s < 8; s++) {
                        u32 x = 0;
                        for (int k = 0; k < 8; k++)
                            x |= ((a[k] >> s) & 0x01010101) << k;
                        for (int h = 0; h < 4; h++)
                            ix[h * 8 + s][i] = x >> (h * 8);
                    }
                }
                for (int j = 0; j < 32; j++) {
                    auto p = z + (b + j) * T;
                    std::fill_n(p, T, 0);
                    for (int i = 0; i < 32; i++) {
                        auto v = t[256 * i + ix[j][i]].data();
                        for (int k = 0; k < T; k++)
                            p[k] += v[k];
                    }
                }
            }
        });
    }
};
