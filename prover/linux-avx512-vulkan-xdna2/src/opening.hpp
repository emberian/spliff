#pragma once
#include "round.hpp"
#include <openssl/bn.h>
// Only the explicit KAT subcommand ever supplies a public test seed.
struct Coins {
    Hash stream{"spliff/compact/coins/v1"};
    u64 seq = 0;
    explicit Coins(const Digest &statement, bool kat) {
        Digest seed{};
        if (!kat)
            require(RAND_priv_bytes(seed.data(), seed.size()) == 1, "entropy");
        stream.put(seed);
        stream.put(statement);
        OPENSSL_cleanse(seed.data(), seed.size());
    }
    ~Coins() { OPENSSL_cleanse(&stream, sizeof(stream)); }
    Hash next() {
        auto h = stream;
        h.put(seq++);
        return h;
    }
};

// The reader consumes only profile-derived lengths. A challenge can depend
// only on the exact prefix already absorbed by the prover and verifier.
struct Tape {
    bool prove;
#ifdef SPLIFF_Q36_CAP
    Hash h{"spliff/private/b4-q36/v7"};
    static constexpr size_t limit = 131072;
#elif defined(SPLIFF_Q36_V6)
    Hash h{"spliff/private/b4-q36/v6"};
    static constexpr size_t limit = 262144;
#elif defined(SPLIFF_Q36)
    Hash h{"spliff/private/b4-q36/v5"};
    static constexpr size_t limit = 524288;
#else
    Hash h{"spliff/private/v4"};
    static constexpr size_t limit = 105000;
#endif
    vector<u8> buf;
    size_t pos = 0;
    explicit Tape(bool prover, const char *path = nullptr) : prove(prover) {
        if (!prove) {
            std::ifstream in(path, std::ios::binary);
            buf.resize(limit);
            in.read((char *)buf.data(), limit);
            require(in.eof() && !in.bad() && in.gcount() > 0, "proof length");
            buf.resize(in.gcount());
        }
    }
    void data(void *p, size_t n) {
        if (prove) {
            require(n + pos < limit, "proof size");
            buf.insert(buf.end(), (u8 *)p, (u8 *)p + n);
        } else {
            require(pos + n <= buf.size(), "truncated wire");
            memcpy(p, buf.data() + pos, n);
        }
        pos += n;
        h.bytes(p, n);
    }
    F field(F x = {}) {
        data(&x, sizeof(x));
        require(x.valid(), "noncanonical field");
        return x;
    }
    void end() { require(pos == buf.size(), "trailing bytes"); }
    size_t write(const string &path) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write((const char *)buf.data(), buf.size());
        out.close();
        struct stat st{};
        require(out && !stat(path.c_str(), &st) && size_t(st.st_size) == buf.size(), "proof write");
        return buf.size();
    }
};
constexpr int Sigma = 16384;
using Short = vector<i32>;
struct CDT {
    vector<u128> cuts;
    static constexpr int magnitudeCount = 14 * Sigma;
    static constexpr int bucketBits = 14;
    array<int, (1 << bucketBits) + 1> offset;
#ifdef SPLIFF_Q36
    static constexpr int factorCount = 58;
#else
    static constexpr int factorCount = 54;
#endif
    CDT() : cuts(magnitudeCount + factorCount * 24 / 16) {
        std::ifstream in("build/cdt.bin", std::ios::binary);
        require(in.read((char *)cuts.data(), cuts.size() * 16) && in.peek() == EOF, "CDT size");
#ifdef SPLIFF_Q36
        const Digest expected = {0x2a, 0xe8, 0x9a, 0x94, 0xff, 0x26, 0x94, 0x5e, 0x7e, 0x92, 0x3d,
                                 0xa8, 0x6d, 0xb9, 0x4,  0x70, 0x2b, 0xc4, 0xe7, 0x2,  0x65, 0x3b,
                                 0xec, 0x46, 0x7,  0x61, 0x18, 0x22, 0xba, 0x9c, 0xe9, 0x6a};
#else
        const Digest expected = {0x8f, 0x79, 0x76, 0xc,  0x52, 0xac, 0x9f, 0xf4, 0xe,  0x1f, 0x2c,
                                 0x31, 0x7e, 0x7e, 0xf7, 0x32, 0x23, 0xdd, 0xd6, 0xb,  0x9a, 0x44,
                                 0x90, 0x88, 0xd4, 0x3c, 0x37, 0xda, 0x50, 0x3e, 0xe4, 0xb3};
#endif
        Digest digest;
        require(SHA256((u8 *)cuts.data(), cuts.size() * 16, digest.data()) && digest == expected,
                "CDT integrity");
        int j = 0;
        for (int i = 0; i < (1 << bucketBits); i++) {
            while (j < magnitudeCount && (cuts[j] >> (128 - bucketBits)) < u128(i))
                ++j;
            offset[i] = j;
        }
        offset.back() = magnitudeCount;
    }
    // Compare a 128-bit coin with min(1, exp(-x/(2 variance))).
    // A Q192 factor per set bit keeps rounding independent of host FP.
    bool accept(i64 x, Coins &coins) const {
        if (x <= 0)
            return true;
        if (x >= (1ll << factorCount))
            return false;
        using Big = std::unique_ptr<BIGNUM, decltype(&BN_free)>;
        Big p(BN_new(), BN_free), f(BN_new(), BN_free);
        std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)> ctx(BN_CTX_new(), BN_CTX_free);
        CHECK(p && f && ctx && BN_set_bit(p.get(), 192));
        auto factors = (const u8 *)(cuts.data() + magnitudeCount);
        for (int i = 0; x; i++, x >>= 1)
            if (x & 1) {
                CHECK(BN_lebin2bn(factors + 24 * i, 24, f.get()));
                CHECK(BN_mul(p.get(), p.get(), f.get(), ctx.get()));
                CHECK(BN_rshift(p.get(), p.get(), 192));
            }
        u128 threshold, coin;
        CHECK(BN_rshift(p.get(), p.get(), 64));
        CHECK(BN_bn2lebinpad(p.get(), (u8 *)&threshold, 16) == 16);
        coins.next().get(&coin, 16);
        return coin < threshold;
    }
    void draw(Short &y, Coins &coins) const {
        Hash h = coins.next();
        int Responses = y.size();
        vector<u128> u(Responses);
        h.get(u.data(), u.size() * 16);
        vector<u8> sign(Responses);
        h.get(sign.data(), sign.size(), u.size() * 16);
        for (int i = 0; i < Responses; i++) {
            size_t bucket = u[i] >> (128 - bucketBits);
            int m = std::upper_bound(cuts.begin() + offset[bucket], cuts.begin() + offset[bucket + 1],
                                     u[i]) -
                    cuts.begin();
            y[i] = (sign[i] & 1) ? -m : m;
        }
    }
};
