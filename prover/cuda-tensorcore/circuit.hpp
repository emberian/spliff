#pragma once
#include "common.hpp"
template <class U> static U rotl(U x, int n) {
    return (x << n) | (x >> (8 * sizeof(x) - n));
}
template <class U> static U rotr(U x, int n) {
    return (x >> n) | (x << (8 * sizeof(x) - n));
}
constexpr u32 RC[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};
static auto schedule() {
    constexpr char z[] = "10101111011100000011010010011000101000010001111110010110110011";
    array<u64, 68> k = {0x0706050403020100ull, 0x0f0e0d0c0b0a0908ull};
    for (int i = 2; i < 68; i++)
        k[i] = k[i - 2] ^ rotr(k[i - 1], 3) ^ rotr(k[i - 1], 4) ^ 0xfffffffffffffffcULL ^
               (z[(i - 2) % 62] - '0');
    CHECK(k[2] == 0x79e8db8abd2c1f4cULL && k[67] == 0x29b0397872648490ULL);
    return k;
}
static const auto RK = schedule();
// Independent native reference, operating on normal 32/64-bit words.
static void sha(const u32 *in, u32 *out) {
    u32 w[64];
    std::copy_n(in + 8, 16, w);
    for (int i = 16; i < 64; i++) {
        u32 x = w[i - 15], y = w[i - 2];
        w[i] = w[i - 16] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + w[i - 7] +
               (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
    }
    u32 a = in[0], b = in[1], c = in[2], d = in[3], e = in[4], f = in[5], g = in[6], h = in[7];
    for (int i = 0; i < 64; i++) {
        u32 t = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + RC[i] + w[i];
        u32 u = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d + t;
        d = c;
        c = b;
        b = a;
        a = u + t;
    }
    int i = 0;
    for (auto x : {a, b, c, d, e, f, g, h}) {
        out[i] = in[i] + x;
        i++;
    }
}
static void simon(const u64 *in, u64 *out) {
    u64 x = in[0], y = in[1];
    for (auto k : RK) {
        u64 t = y ^ (rotl(x, 1) & rotl(x, 8)) ^ rotl(x, 2) ^ k;
        y = x;
        x = t;
    }
    out[0] = x;
    out[1] = y;
}
struct Shape {
    Kind kind;
    bool sim, blake;
    int n, lanes, inputs, outputs, m, bits, words;
    explicit Shape(Kind k)
        : kind(k), sim(k == SIMON), blake(k == BLAKE), n(sim     ? 8704
                                                         : blake ? 18944
                                                                 : 27648),
          lanes(k == SHA16 ? 64 : 256), inputs(sim ? 128 : 768), outputs(sim ? 128 : 256), m(n * lanes),
          bits(32 - __builtin_clz(unsigned(m - 1))), words(lanes / 64) {
        CHECK(m % L == 0);
    }
    int count() const { return lanes * K; }
    const char *name() const {
        return sim ? "simon" : blake ? "blake3" : kind == SHA16 ? "sha16" : "sha64";
    }
    int iosize() const { return (inputs + outputs) * words * K; }
};
struct Statement : Shape {
    vector<u64> pub; // [column][input/output bit][64-lane word]
    explicit Statement(Kind k) : Shape(k), pub(iosize()) {}
    void generate(u32 seed) {
        par(K, [&](int c) {
            Hash h(PC_WIRE_PREFIX "/public");
            h.put(seed);
            h.put(c);
            u64 *p = pub.data() + c * (inputs + outputs) * words;
            h.get(p, inputs * words * 8);
            std::fill_n(p + inputs * words, outputs * words, 0);
            for (int lane = 0; lane < lanes; lane++) {
                u32 a[24] = {}, b[8] = {};
                for (int i = 0; i < inputs; i++)
                    a[i / 32] |= u32((p[i * words + lane / 64] >> (lane % 64)) & 1) << (i % 32);
                if (c == 0 && lane < 2) {
                    u32 iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
                    std::copy_n(iv, 8, a);
                    if (sim) {
                        u64 xy[2] = {0x6373656420737265, 0x6c6c657661727420};
                        memcpy(a, xy, 16);
                    } else if (blake) {
                        for (int j = 0; j < 64; j++)
                            ((u8 *)(a + 8))[j] = j + lane;
                    } else {
                        std::fill_n(a + 8, 16, 0);
                        a[8] = lane ? 0x80000000 : 0x61626380;
                        a[23] = lane ? 0 : 24;
                    }
                    for (int i = 0; i < inputs; i++)
                        p[i * words] = (p[i * words] & ~(1ull << lane)) |
                                       (u64((a[i / 32] >> (i % 32)) & 1) << lane);
                }
                if (sim) {
                    u64 x[2], y[2];
                    memcpy(x, a, 16);
                    simon(x, y);
                    memcpy(b, y, 16);
                } else if (blake) {
                    memcpy(b, a, 32);
                    blake3_compress_in_place(b, (const u8 *)(a + 8), 64, 0, 11);
                    if (c == 0 && lane < 2) {
                        blake3_hasher bh;
                        blake3_hasher_init(&bh);
                        blake3_hasher_update(&bh, a + 8, 64);
                        u8 ans[32];
                        blake3_hasher_finalize(&bh, ans, 32);
                        CHECK(!memcmp(ans, b, 32));
                    }
                } else
                    sha(a, b);
                for (int i = 0; i < outputs; i++)
                    p[(inputs + i) * words + lane / 64] |= u64((b[i / 32] >> (i % 32)) & 1)
                                                           << (lane % 64);
            }
        });
    }
};
// Two backends implement the same ordered wires. The packed backend computes
// values. The symbolic backend records a linear straight-line program.
struct Packed {
    using X = u64;
    const u64 *pub;
    u64 *w, *v;
    int stride, idx = 0;
    X zero() { return 0; }
    X bit(bool b) { return b ? ~0ull : 0; }
    X neg(X x) { return ~x; }
    X either(X a, X b) { return a | b; }
    X input(int j, bool commit) {
        X x = pub[j * stride];
        if (commit) {
            w[idx * stride] = v[idx * stride] = x;
            idx++;
        }
        return x;
    }
    std::pair<X, X> gate(X a, X b, X c = 0) {
        X carry = (a & b) | ((a ^ b) & c), lo = a ^ b ^ c;
        w[idx * stride] = carry;
        v[idx * stride] = lo;
        idx++;
        return {carry, lo};
    }
    // Count 7 bits with a tree of full adders.
    array<X, 3> skip(X a, X b, X c, X d, X e, X f, X g) {
        X u = a ^ b ^ c, v0 = d ^ e ^ f;
        X a1 = (a & b) | ((a ^ b) & c), b1 = (d & e) | ((d ^ e) & f), c1 = (u & v0) | ((u ^ v0) & g);
        X lo = a1 ^ b1 ^ c1, hi = (a1 & b1) | ((a1 ^ b1) & c1), sum = u ^ v0 ^ g;
        w[idx * stride] = lo;
        v[idx * stride] = lo;
        idx++;
        w[idx * stride] = hi;
        v[idx * stride] = sum;
        idx++;
        return {lo, hi, sum};
    }
    void output(X x, int i) { CHECK(x == pub[i * stride]); }
};
struct Op {
    int count, src[9], scale[9];
};
struct Dag : Shape {
    using X = int;
    // index 0=zero, 1=sigma, 2..=public, wbase..=w, base..=intermediates
    int wbase, base, idx = 0;
    vector<Op> ops;
    vector<int> v, out;
    explicit Dag(Kind k) : Shape(k), wbase(2 + inputs), base(wbase + n) { ops.reserve(2 * n); }
    X zero() { return 0; }
    X bit(bool b) { return int(b); }
    int emit(std::initializer_list<std::pair<int, int>> terms) {
        Op o = {};
        for (auto [x, k] : terms)
            if (x) {
                o.src[o.count] = x;
                o.scale[o.count++] = k;
            }
        ops.push_back(o);
        return base + int(ops.size()) - 1;
    }
    X neg(X x) { return emit({{1, 1}, {x, -1}}); }
    X either(X a, X b) { return emit({{a, 1}, {b, 1}}); }
    X input(int j, bool commit) {
        if (!commit)
            return 2 + j;
        int x = wbase + idx++;
        v.push_back(x);
        return x;
    }
    std::pair<X, X> gate(X a, X b, X c = 0) {
        int x = wbase + idx++;
        int y = emit({{a, 1}, {b, 1}, {c, 1}, {x, -2}});
        v.push_back(y);
        return {x, y};
    }
    array<X, 3> skip(X a, X b, X c, X d, X e, X f, X g) {
        int l = wbase + idx++, h = wbase + idx++;
        int y = emit({{a, 1}, {b, 1}, {c, 1}, {d, 1}, {e, 1}, {f, 1}, {g, 1}, {l, -2}, {h, -4}});
        v.push_back(l);
        v.push_back(y);
        return {l, h, y};
    }
    void output(X x, int) { out.push_back(x); }
    int size() const { return base + ops.size(); }
};
template <class B> void circuit(B &q, Kind kind) {
    bool sim = kind == SIMON;
    constexpr bool oldSHA = false;
    using X = typename B::X;
    if (sim) {
        array<X, 64> a, b, c;
        for (int i = 0; i < 64; i++) {
            a[i] = q.input(i, false);
            b[i] = q.input(64 + i, false);
        }
        for (auto key : RK) {
            for (int i = 0; i < 64; i++) {
                X p = q.gate(a[(i + 63) % 64], a[(i + 56) % 64]).first;
                X x = q.gate(b[i], p, a[(i + 62) % 64]).second;
                c[i] = ((key >> i) & 1) ? q.neg(x) : x;
            }
            b = a;
            a = c;
        }
        for (int i = 0; i < 64; i++)
            q.output(a[i], 128 + i);
        for (int i = 0; i < 64; i++)
            q.output(b[i], 192 + i);
        CHECK(q.idx == 8704);
        return;
    }
    using W = array<X, 32>;
    auto sigma = [&](const W &x, int u, int v, int r, bool shift = false) {
        W y;
        for (int i = 0; i < 32; i++)
            y[i] = q.gate(x[(i + u) % 32], x[(i + v) % 32],
                          shift && i + r >= 32 ? q.zero() : x[(i + r) % 32])
                       .second;
        return y;
    };
    auto add = [&](const W &a, const W &b) {
        W y;
        X carry = q.zero();
        for (int i = 0; i < 32; i++) {
            auto [c, x] = q.gate(a[i], b[i], carry);
            carry = c;
            y[i] = x;
        }
        return y;
    };
    auto plus = [&](const W &a, const W &b, const W &c, const W &d, u32 constant) {
        W y;
        X lo = q.zero(), hi = q.zero(), prev = q.zero();
        for (int i = 0; i < 32; i++) {
            auto [l, h, x] = q.skip(a[i], b[i], c[i], d[i], q.bit((constant >> i) & 1), lo, hi);
            lo = l;
            hi = prev;
            prev = h;
            y[i] = x;
        }
        return y;
    };
    array<W, 8> iv;
    W w[64];
    for (int i = 0; i < 768; i++)
        (i < 256 ? iv[i / 32] : w[i / 32 - 8])[i % 32] = q.input(i, true);
    if (kind == BLAKE) {
        W s[16];
        for (int i = 0; i < 8; i++)
            s[i] = iv[i];
        constexpr u32 init[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0, 0, 64, 11};
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 32; j++)
                s[8 + i][j] = q.bit((init[i] >> j) & 1);
        auto xr = [&](W &dst, const W &a, int r) {
            W t;
            for (int j = 0; j < 32; j++)
                t[(j + 32 - r) % 32] = q.gate(dst[j], a[j]).second;
            dst = t;
        };
        int perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
        for (int r = 0; r < 7; r++) {
            for (int i = 0; i < 8; i++) {
                int j = i % 4, off = i / 4;
                W &a = s[j], &b = s[4 + (j + off) % 4], &c = s[8 + (j + 2 * off) % 4],
                  &d = s[12 + (j + 3 * off) % 4];
                a = add(add(a, b), w[2 * i]);
                xr(d, a, 16);
                c = add(c, d);
                xr(b, c, 12);
                a = add(add(a, b), w[2 * i + 1]);
                xr(d, a, 8);
                c = add(c, d);
                xr(b, c, 7);
            }
            W t[16];
            for (int j = 0; j < 16; j++)
                t[j] = w[perm[j]];
            std::copy_n(t, 16, w);
        }
        for (int i = 0; i < 8; i++) {
            xr(s[i], s[i + 8], 0);
            for (int j = 0; j < 32; j++)
                q.output(s[i][j], 768 + 32 * i + j);
        }
        CHECK(q.idx == 18944);
        return;
    }
    for (int i = 16; i < 64; i++) {
        W x = sigma(w[i - 15], 7, 18, 3, true), y = sigma(w[i - 2], 17, 19, 10, true);
        w[i] = plus(w[i - 16], x, w[i - 7], y, 0);
    }
    auto [a, b, c, d, e, f, g, h] = iv;
    for (int i = 0; i < 64; i++) {
        W x = sigma(e, 6, 11, 25), ch, maj;
        for (int j = 0; j < 32; j++) {
            X p = q.gate(e[j], f[j]).first;
            X t = q.gate(q.neg(e[j]), g[j]).first;
            ch[j] = q.either(p, t);
        }
        W tmp = plus(h, x, ch, w[i], oldSHA ? 0 : RC[i]);
        if (oldSHA) {
            W k;
            for (int j = 0; j < 32; j++)
                k[j] = q.bit((RC[i] >> j) & 1);
            tmp = add(tmp, k);
        }
        W y = sigma(a, 2, 13, 22);
        for (int j = 0; j < 32; j++)
            maj[j] = q.gate(a[j], b[j], c[j]).first;
        W u = add(y, maj), en = add(d, tmp), an = add(tmp, u);
        h = g;
        g = f;
        f = e;
        e = en;
        d = c;
        c = b;
        b = a;
        a = an;
    }
    int j = 0;
    for (auto &x : {a, b, c, d, e, f, g, h}) {
        W z = add(x, iv[j]);
        for (int i = 0; i < 32; i++)
            q.output(z[i], 768 + j * 32 + i);
        j++;
    }
    CHECK(q.idx == (oldSHA ? 29696 : 27648));
}
static void trace(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    par(K, [&](int c) {
        for (int i = 0; i < s.words; i++) {
            Packed p{s.pub.data() + c * (s.inputs + s.outputs) * s.words + i,
                     (u64 *)w.p + c * s.n * s.words + i, (u64 *)v.p + c * s.n * s.words + i, s.words};
            circuit(p, s.kind);
        }
    });
}
