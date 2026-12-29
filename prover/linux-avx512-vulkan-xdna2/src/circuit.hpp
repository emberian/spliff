#pragma once
#include "common.hpp"
using std::rotr, std::rotl;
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
static auto schedule(u64 lo = 0x0706050403020100ull, u64 hi = 0x0f0e0d0c0b0a0908ull) {
    constexpr char z[] = "10101111011100000011010010011000101000010001111110010110110011";
    array<u64, 68> k = {lo, hi};
    for (int i = 2; i < 68; i++)
        k[i] = k[i - 2] ^ rotr(k[i - 1], 3) ^ rotr(k[i - 1], 4) ^ 0xfffffffffffffffcULL ^
               (z[(i - 2) % 62] - '0');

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
static void simon(const u64 *in, u64 *out, const array<u64, 68> &keys = RK) {
    u64 x = in[0], y = in[1];
    for (auto k : keys) {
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
#ifdef ARITY
    explicit Shape(Kind k)
        : kind(k), sim(k == SIMON), blake(k == BLAKE), n(sim     ? 17408
                                                         : blake ? 18688
                                                                 : 27136),
          lanes((k == SHA16 ? 16384 : 65536) / K), inputs(sim     ? 256
                                                          : blake ? 512
                                                                  : 256),
          outputs(sim ? 128 : 256), m(n * lanes), bits(32 - __builtin_clz(unsigned(m - 1))),
          words(lanes / 16) {
        CHECK(m % L == 0);
    }
    int blocks() const { return (m + H - 1) / H; }
    size_t stride() const { return size_t(blocks()) * H / 32; }
    using PublicWord = u16;
#else
    explicit Shape(bool sim)
        : kind(sim ? SIMON : SHA16), sim(sim), blake(false), n(sim ? 8704 : 27648),
          lanes(sim ? 256 : 64), inputs(sim ? 128 : 768), outputs(sim ? 128 : 256), m(n * lanes),
          bits(std::bit_width(unsigned(m - 1))), words(lanes / 64) {}
    using PublicWord = u64;
#endif
    int count() const { return lanes * K; }
    const char *name() const {
#ifdef ARITY
        return sim ? "simon" : blake ? "blake3" : kind == SHA16 ? "sha16" : "sha64";
#else
        return sim ? "simon" : "sha";
#endif
    }
    int iosize() const { return (inputs + outputs) * words * K; }
};
struct Statement : Shape {
    vector<PublicWord> pub;
#ifdef ARITY
    // Public records are ordinary octets, in instance order at either arity.
    // Only a prover allocates the bit planes used by the packed evaluator.
    vector<u8> records;
    explicit Statement(Kind k) : Shape(k), records(size_t(count()) * 32) {}
    int secretBytes() const { return sim ? 16 : blake ? 64 : 32; }
    void prepare(const vector<u8> &privateInput, bool generate) {
        require(privateInput.size() == size_t(count()) * secretBytes(), "witness length");
        pub.assign(iosize(), 0);
        array<bool, K> valid{};
        par(K, [&](int c) {
            auto p = pub.data() + size_t(c) * (inputs + outputs) * words;
            for (int lane = 0; lane < lanes; lane++) {
                size_t id = c * lanes + lane;
                const auto msg = privateInput.data() + id * secretBytes();
                auto record = records.data() + id * 32;
                u8 io[96] = {};
                if (sim) {
                    u64 pt[2], key[2], ct[2];
                    memcpy(pt, record, 16);
                    memcpy(key, msg, 16);
                    simon(pt, ct, schedule(key[0], key[1]));
                    memcpy(io, pt, 16);
                    memcpy(io + 16, key, 16);
                    memcpy(io + 32, ct, 16);
                } else if (blake) {
                    memcpy(io, msg, 64);
                    blake3_hasher bh;
                    blake3_hasher_init(&bh);
                    blake3_hasher_update(&bh, msg, 64);
                    blake3_hasher_finalize(&bh, io + 64, 32);
                } else {
                    memcpy(io, msg, 32);
                    if (!SHA256(msg, 32, io + 32))
                        return;
                }
                auto out = record + (sim ? 16 : 0);
                if (generate)
                    memcpy(out, io + inputs / 8, outputs / 8);
                if (memcmp(out, io + inputs / 8, outputs / 8))
                    return;
                for (int i = 0; i < inputs + outputs; i++) {
                    int j = sim || blake ? i / 8 : ((i / 8) ^ 3);
                    p[i * words + lane / 16] |= u16((io[j] >> (i % 8)) & 1) << (lane % 16);
                }
            }
            valid[c] = true;
        });
        require(std::all_of(valid.begin(), valid.end(), [](bool ok) { return ok; }),
                "witness does not match statement");
    }
    ~Statement() {
        if (!pub.empty())
            OPENSSL_cleanse(pub.data(), pub.size() * sizeof(u16));
    }
#else
    explicit Statement(bool sim) : Shape(sim), pub(iosize()) {}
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
                if (sim)
                    simon((u64 *)a, (u64 *)b);
                else
                    sha(a, b);
                for (int i = 0; i < outputs; i++)
                    p[(inputs + i) * words + lane / 64] |= u64((b[i / 32] >> (i % 32)) & 1)
                                                           << (lane % 64);
            }
        });
    }
#endif
};
// Two backends implement the same ordered wires. The packed backend computes
// values. The symbolic backend records a linear straight-line program.
template <class Word> struct Packed {
    using X = Word;
    const X *pub;
    X *w, *v;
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
#ifdef ARITY
    explicit Dag(Kind k)
#else
    explicit Dag(bool k)
#endif
        : Shape(k), wbase(2 + inputs), base(wbase + n) {
        ops.reserve(2 * n);
    }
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
#ifdef ARITY
        array<X, 64> k0, k1;
        for (int i = 0; i < 64; ++i)
            k0[i] = q.input(128 + i, true);
        for (int i = 0; i < 64; ++i)
            k1[i] = q.input(192 + i, true);
        constexpr char z[] = "10101111011100000011010010011000101000010001111110010110110011";
        for (int round = 0; round < 68; ++round) {
            if (round >= 2) {
                array<X, 64> next;
                u64 constant = 0xfffffffffffffffcULL ^ (z[(round - 2) % 62] - '0');
                for (int i = 0; i < 64; ++i) {
                    X x = q.gate(k0[i], k1[(i + 3) % 64], k1[(i + 4) % 64]).second;
                    next[i] = (constant >> i) & 1 ? q.neg(x) : x;
                }
                k0 = k1;
                k1 = next;
            }
            auto &key = round ? k1 : k0;
            for (int i = 0; i < 64; ++i) {
                X p = q.gate(a[(i + 63) % 64], a[(i + 56) % 64]).first;
                X x = q.gate(b[i], p, a[(i + 62) % 64]).second;
                c[i] = q.gate(x, key[i]).second;
            }
            b = a;
            a = c;
        }
        for (int i = 0; i < 64; ++i)
            q.output(a[i], 256 + i);
        for (int i = 0; i < 64; ++i)
            q.output(b[i], 320 + i);
        CHECK(q.idx == 17408);
#else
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
#endif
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
#ifdef ARITY
    constexpr u32 initIV[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (int i = 0; i < 256; i++)
        iv[i / 32][i % 32] = q.bit((initIV[i / 32] >> (i % 32)) & 1);
    int inputBits = kind == BLAKE ? 512 : 256;
    for (int i = 0; i < inputBits; i++)
        w[i / 32][i % 32] = q.input(i, true);
    // One fixed-length SHA-256 block, including the bit length.
    for (int i = inputBits; i < 512; ++i)
        w[i / 32][i % 32] = q.bit(i == 287 || i == 488);
#else
    constexpr int inputBits = 768;
    for (int i = 0; i < 768; i++)
        (i < 256 ? iv[i / 32] : w[i / 32 - 8])[i % 32] = q.input(i, true);
#endif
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
                q.output(s[i][j], inputBits + 32 * i + j);
        }
        CHECK(q.idx == 18944 - 768 + inputBits);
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
            q.output(z[i], inputBits + j * 32 + i);
        j++;
    }
    CHECK(q.idx == (oldSHA ? 29696 : 27648) - 768 + inputBits);
}
#ifndef ARITY
template <class B> void circuit(B &q, bool sim) { circuit(q, sim ? SIMON : SHA16); }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(VULKAN)
// Bundle adjacent columns so each gate processes 512 instances. Transpose
// a square of N gates at a time, writing complete lines in column order.
template <int N> struct PlaneTrace {
    struct X { __m512i v; };
    const u16 *pub;
    u32 *w, *v;
    size_t stride;
    int io, idx = 0;
    X left[N], right[N];
    X zero() { return {_mm512_setzero_si512()}; }
    X bit(bool b) { return {_mm512_set1_epi32(-int(b))}; }
    X neg(X a) { return {_mm512_xor_si512(a.v, bit(true).v)}; }
    X either(X a, X b) { return {_mm512_or_si512(a.v, b.v)}; }
    static X maj(X a, X b, X c) { return {_mm512_ternarylogic_epi32(a.v, b.v, c.v, 0xe8)}; }
    static X sum(X a, X b, X c) { return {_mm512_ternarylogic_epi32(a.v, b.v, c.v, 0x96)}; }
    template <int d = 1> static void transpose(X *p) {
        // Exchange bit log2(d) of the gate and column indices.
        alignas(64) u16 lo[32], hi[32];
        constexpr int bit = d * (32 / N);
        for (int j = 0; j < 32; ++j) {
            lo[j] = (j & ~bit) + ((j & bit) ? 32 : 0);
            hi[j] = lo[j] + bit;
        }
        for (int i = 0; i < N; i += 2 * d)
            for (int j = i; j < i + d; ++j) {
                auto a = p[j].v, b = p[j + d].v;
                p[j].v = _mm512_permutex2var_epi16(a, _mm512_load_si512(lo), b);
                p[j + d].v = _mm512_permutex2var_epi16(a, _mm512_load_si512(hi), b);
            }
        if constexpr (2 * d < N)
            transpose<2 * d>(p);
    }
    void emit(X x, X y) {
        left[idx % N] = x;
        right[idx % N] = y;
        if (++idx % N)
            return;
        transpose(left);
        transpose(right);
        for (int i = 0; i < N; ++i) {
            size_t off = i * stride + (idx / N - 1) * 16;
            _mm512_stream_si512((__m512i *)(w + off), left[i].v);
            _mm512_stream_si512((__m512i *)(v + off), right[i].v);
        }
    }
    X input(int j, bool commit) {
        alignas(64) u16 tmp[32];
        for (int i = 0; i < N; ++i)
            memcpy(tmp + i * (32 / N), pub + (i * io + j) * (32 / N), 64 / N);
        X x{_mm512_load_si512(tmp)};
        if (commit)
            emit(x, x);
        return x;
    }
    std::pair<X, X> gate(X a, X b, X c = X{_mm512_setzero_si512()}) {
        auto hi = maj(a, b, c), lo = sum(a, b, c);
        emit(hi, lo);
        return {hi, lo};
    }
    array<X, 3> skip(X a, X b, X c, X d, X e, X f, X g) {
        auto u = sum(a, b, c), v0 = sum(d, e, f);
        auto x = maj(a, b, c), y = maj(d, e, f), z = maj(u, v0, g);
        auto lo = sum(x, y, z), hi = maj(x, y, z), s = sum(u, v0, g);
        emit(lo, lo);
        emit(hi, s);
        return {lo, hi, s};
    }
    void output(X x, int i) { CHECK(!_mm512_cmpneq_epi64_mask(x.v, input(i, false).v)); }
};
template <int N> static void tracePlanes(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    const size_t stride = w.n / K;
    CHECK(s.lanes * N == 512 && s.n % N == 0 && stride % 16 == 0);
    par(K / N, [&](int j) {
        size_t off = size_t(j) * N * stride;
        int io = s.inputs + s.outputs;
        PlaneTrace<N> q{(const u16 *)s.pub.data() + j * io * 32, w.p + off, v.p + off, stride, io};
        circuit(q, s.kind);
        _mm_sfence();
        for (int c = 0; c < N; ++c) {
            size_t pos = off + c * stride + s.m / 32;
            std::fill_n(w.p + pos, stride - s.m / 32, 0u);
            std::fill_n(v.p + pos, stride - s.m / 32, 0u);
        }
    });
}
static void trace(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    if (s.lanes == 256)
        tracePlanes<2>(s, w, v);
    else if (s.lanes == 64)
        tracePlanes<8>(s, w, v);
    else
        tracePlanes<32>(s, w, v);
}
#else
#ifdef ARITY
template <class U> static void traceWords(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    par(K, [&](int c) {
        auto off = c * s.stride();
        auto len = s.stride() * 4;
        memset(w.p + off, 0, len);
        memset(v.p + off, 0, len);
        int stride = s.lanes / (8 * sizeof(U));
        auto p =
            reinterpret_cast<const U *>(s.pub.data() + size_t(c) * (s.inputs + s.outputs) * s.words);
        for (int i = 0; i < stride; i++) {
            Packed<U> q{p + i, reinterpret_cast<U *>(w.p + off) + i,
                        reinterpret_cast<U *>(v.p + off) + i, stride};
            circuit(q, s.kind);
        }
    });
}
static void trace(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    if (s.lanes >= 64)
        traceWords<u64>(s, w, v);
    else
        traceWords<u16>(s, w, v);
}
#else
static void trace(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    par(K, [&](int c) {
        for (int i = 0; i < s.words; i++) {
            Packed<u64> p{s.pub.data() + c * (s.inputs + s.outputs) * s.words + i,
                          (u64 *)w.p + c * s.n * s.words + i, (u64 *)v.p + c * s.n * s.words + i,
                          s.words};
            circuit(p, s.sim);
        }
    });
}
#endif
#endif
