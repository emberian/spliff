#pragma once
#include "builder.hpp"
// BLAKE3-256, one complete chunk consisting of exactly 64 bytes.
// CHUNK_START | CHUNK_END | ROOT, counter 0. Low 8 output words.
inline array<Word, 4> Dag::blake3_compress(array<Word, 8> in) {
    using D = array<int, 32>;
    constexpr u32 iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    constexpr int perm[] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    array<D, 16> s, m;
    int before = n;
    for (int i = 0; i < 16; i++) {
        u32 val = i < 12 ? iv[i % 8] : i == 14 ? 64 : i == 15 ? 11 : 0;
        for (int j = 0; j < 32; j++) {
            m[i][j] = pin(in[i / 2][(i % 2) * 32 + j]);
            s[i][j] = (val >> j) & 1;
        }
    }
    auto add = [&](D a, D b) {
        int c = 0;
        for (int j = 0; j < 32; j++) {
            a[j] = gate(a[j], b[j], c);
            c = a[j] + 1;
        }
        return a;
    };
    auto xr = [&](D a, D b, int r) {
        D w;
        for (int j = 0; j < 32; j++) {
            int k = (j + r) % 32;
            w[j] = gate(a[k], b[k]);
        }
        return w;
    };
    auto g = [&](int ai, int bi, int ci, int di, int t) {
        D &a = s[ai], &b = s[bi], &c = s[ci], &d = s[di];
        a = add(add(a, b), m[t]);
        d = xr(d, a, 16);
        c = add(c, d);
        b = xr(b, c, 12);
        a = add(add(a, b), m[t + 1]);
        d = xr(d, a, 8);
        c = add(c, d);
        b = xr(b, c, 7);
    };
    for (int r = 0; r < 7; r++) {
        for (int i = 0; i < 4; i++)
            g(i, i + 4, i + 8, i + 12, 2 * i);
        for (int i = 0; i < 4; i++)
            g(i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4, 8 + 2 * i);
        auto old = m;
        for (int i = 0; i < 16; i++)
            m[i] = old[perm[i]];
    }
    array<Word, 4> out;
    for (int i = 0; i < 8; i++) {
        D d = xr(s[i], s[i + 8], 0);
        std::copy(d.begin(), d.end(), out[i / 2].begin() + 32 * (i % 2));
    }
    CHECK(n - before == 18688);
    hashBits += n - before;
    return out;
}
constexpr u64 keccakRC[] = {0x1,
                            0x8082,
                            0x800000000000808a,
                            0x8000000080008000,
                            0x808b,
                            0x80000001,
                            0x8000000080008081,
                            0x8000000000008009,
                            0x8a,
                            0x88,
                            0x80008009,
                            0x8000000a,
                            0x8000808b,
                            0x800000000000008b,
                            0x8000000000008089,
                            0x8000000000008003,
                            0x8000000000008002,
                            0x8000000000000080,
                            0x800a,
                            0x800000008000000a,
                            0x8000000080008081,
                            0x8000000000008080,
                            0x80000001,
                            0x8000000080008008};
// Keep chi as a pair (rho-pi word, AND). Consume it in the next round's
// ten-bit column parity and three-input theta. Iota flips the first summand.
inline array<Word, 4> Dag::keccak256_perm(array<Word, 25> a) {
    constexpr int rot[] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                           25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
    int before = n;
    for (auto &w : a)
        for (int &x : w)
            if (x > 1)
                x = pin(x);
    array<Word, 25> z{}, b;
    for (int r = 0; r < 24; r++) {
        array<Word, 5> c, d;
        for (int x = 0; x < 5; x++)
            for (int j = 0; j < 64; j++) {
                int t[10];
                for (int y = 0; y < 5; y++) {
                    t[y] = a[x + 5 * y][j];
                    t[y + 5] = z[x + 5 * y][j];
                }
                c[x][j] = parity({t, size_t(r ? 10 : 5)});
            }
        for (int x = 0; x < 5; x++)
            for (int j = 0; j < 64; j++)
                d[x][j] = gate(c[(x + 4) % 5][j], c[(x + 1) % 5][(j + 63) % 64]);
        // Only the first four lanes are squeezed. In the final round
        // their chi inputs live entirely in row zero after rho and pi.
        for (int i = 0; i < 25; i++) {
            int dst = i / 5 + 5 * ((2 * (i % 5) + 3 * (i / 5)) % 5);
            if (r == 23 && dst >= 5)
                continue;
            for (int j = 0; j < 64; j++)
                b[dst][(j + rot[i]) % 64] = gate(a[i][j], z[i][j], d[i % 5][j]);
        }
        for (int i = 0; i < (r == 23 ? 4 : 25); ++i) {
            int y = i - i % 5;
            for (int j = 0; j < 64; ++j)
                z[i][j] = gate(inv(b[y + (i + 1) % 5][j]), b[y + (i + 2) % 5][j]) + 1;
        }
        a = b;
        for (int j = 0; j < 64; j++)
            if (keccakRC[r] >> j & 1)
                a[0][j] = inv(a[0][j]);
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 64; j++)
            a[i][j] = gate(a[i][j], z[i][j]);
    hashBits += n - before;
    return {a[0], a[1], a[2], a[3]};
}
// Native reference uses the in-place 24-lane rho/pi cycle.
static void permute(u64 *a) {
    for (auto rc : keccakRC) {
        u64 t[5] = {};
        for (int i = 0; i < 25; i++)
            t[i % 5] ^= a[i];
        for (int i = 0; i < 25; i++)
            a[i] ^= t[(i + 4) % 5] ^ std::rotl(t[(i + 1) % 5], 1);
        int x = 1, y = 0;
        u64 h = a[1];
        for (int j = 0; j < 24; j++) {
            int ny = (2 * x + 3 * y) % 5;
            x = y;
            y = ny;
            h = std::rotl(h, (j + 1) * (j + 2) / 2);
            std::swap(h, a[x + 5 * y]);
        }
        for (int i = 0; i < 25; i += 5) {
            std::copy_n(a + i, 5, t);
            for (int j = 0; j < 5; j++)
                a[i + j] = t[j] ^ (~t[(j + 1) % 5] & t[(j + 2) % 5]);
        }
        a[0] ^= rc;
    }
}
static Addr keccak(std::span<const u8> data) {
    u64 a[25] = {};
    auto b = (u8 *)a;
    for (u8 z : data) {
        *b++ ^= z;
        if (b == (u8 *)a + 136) {
            permute(a);
            b = (u8 *)a;
        }
    }
    *b ^= 1;
    a[16] ^= 1ull << 63;
    permute(a);
    Addr r;
    for (int j = 0; j < 4; j++)
        r[3 - j] = __builtin_bswap64(a[j]);
    return r;
}
static Addr big(std::span<const u8> a) {
    Addr z{};
    CHECK(a.size() <= 32);
    for (size_t j = 0; j < a.size(); j++)
        z[j / 8] |= u64(a[a.size() - 1 - j]) << (8 * (j % 8));
    return z;
}
static Addr slotKey(const u64 *addr) {
    u64 block[8] = {};
    for (int i = 0; i < 4; i++)
        block[3 - i] = __builtin_bswap64(addr[i]);
    block[7] = __builtin_bswap64(3);
    return keccak({(u8 *)block, 64});
}
