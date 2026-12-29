#pragma once
#include "tables.hpp"

// Row inputs and outputs are public. Use one G circuit for all seven rounds,
// both the leaf and parent nodes and all 32 XOF blocks of each LtHash.
struct BlakeTrace {
    Tables &t;
    using CV = array<u32, 8>;
    using Block = array<u32, 16>;
    static constexpr CV iv = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    struct Node {
        CV cv;
        Block m;
        u64 ctr;
        u32 len, flags;
    };
    Block compress(Node p) {
        static constexpr u8 perm[] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
        Block v{};
        std::copy(p.cv.begin(), p.cv.end(), v.begin());
        std::copy_n(iv.begin(), 4, v.begin() + 8);
        v[12] = p.ctr;
        v[13] = p.ctr >> 32;
        v[14] = p.len;
        v[15] = p.flags;
        auto pair = [](u32 a, u32 b) { return u64(a) + (u64(b) << 32); };
        for (int r = 0; r < 7; r++) {
            for (int i = 0; i < 8; i++) {
                int col = i % 4, s = i / 4;
                auto &a = v[col], &b = v[4 + (col + s) % 4], &c = v[8 + (col + 2 * s) % 4],
                     &d = v[12 + (col + 3 * s) % 4];
                auto x = p.m[2 * i], y = p.m[2 * i + 1];
                Row row{pair(a, b), pair(c, d), pair(x, y)};
                a += b + x;
                d = std::rotr(d ^ a, 16);
                c += d;
                b = std::rotr(b ^ c, 12);
                a += b + y;
                d = std::rotr(d ^ a, 8);
                c += d;
                b = std::rotr(b ^ c, 7);
                row[3] = pair(a, b);
                row[4] = pair(c, d);
                t.add(BlakeG, row);
            }
            Block old = p.m;
            for (int i = 0; i < 16; i++)
                p.m[i] = old[perm[i]];
        }
        for (int i = 0; i < 8; i++) {
            v[i] ^= v[i + 8];
            v[i + 8] ^= p.cv[i];
        }
        return v;
    }
    CV chain(Node p) {
        auto b = compress(p);
        return get<CV>(&b);
    }
    Node subtree(const u8 *p, size_t n, u64 pos) {
        if (n > 1024) {
            size_t l = 1024 * std::bit_floor((n - 1) / 1024);
            auto a = chain(subtree(p, l, pos)), b = chain(subtree(p + l, n - l, pos + l / 1024));
            Node z{iv, {}, 0, 64, 4};
            memcpy(z.m.data(), a.data(), 32);
            memcpy(z.m.data() + 8, b.data(), 32);
            return z;
        }
        Node z{iv, {}, pos, 64, 1};
        while (n > 64) {
            memcpy(z.m.data(), p, 64);
            z.cv = chain(z);
            z.flags = 0;
            p += 64;
            n -= 64;
        }
        z.m = {};
        if (n)
            memcpy(z.m.data(), p, n);
        z.len = n;
        z.flags |= 2;
        return z;
    }
    void check(const Bytes &v, const void *result, size_t n) {
        auto root = subtree(v.data(), v.size(), 0);
        root.flags |= 8;
        for (size_t j = 0; j < n; j += 64) {
            root.ctr = j / 64;
            auto block = compress(root);
            require(!memcmp(block.data(), (const u8 *)result + j, std::min(size_t(64), n - j)),
                    "BLAKE3 output");
        }
    }
};
template <class... A> static Bytes concat(const A &...a) {
    Bytes v;
    v.reserve((sizeof(a) + ...));
    auto push = [&](auto &x) {
        auto p = (const u8 *)&x;
        v.insert(v.end(), p, p + sizeof(x));
    };
    (push(a), ...);
    return v;
}
static void checkKeccak(Tables &t, Bytes data, Digest result) {
    static const uint64_t RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
    static const unsigned ROT[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                                     25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
    u64 a[25]{};
    data.push_back(1);
    while (data.size() % 136)
        data.push_back(0);
    data.back() |= 0x80;
    for (size_t q = 0; q < data.size(); q += 136) {
        for (int j = 0; j < 17; j++)
            a[j] ^= get<u64>(&data[q + 8 * j]);
        for (auto rc : RC) {
            u64 c[5], b[25];
            for (int x = 0; x < 5; x++) {
                c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
                t.add(KeccakParity, {a[x], a[x + 5], a[x + 10], a[x + 15], a[x + 20], c[x]});
            }
            for (int i = 0; i < 25; i++) {
                int x = i % 5, y = i / 5;
                auto p = c[(x + 4) % 5], v = std::rotl(c[(x + 1) % 5], 1);
                auto w = a[i] ^ p ^ v;
                t.add(KeccakParity, {a[i], p, v, 0, 0, w});
                b[y + 5 * ((2 * x + 3 * y) % 5)] = std::rotl(w, ROT[i]);
            }
            for (int i = 0; i < 25; i++) {
                int o = i / 5 * 5;
                u64 x = b[i], y = b[o + (i + 1) % 5], z = b[o + (i + 2) % 5], k = i ? 0 : rc;
                a[i] = x ^ (~y & z) ^ k;
                t.add(KeccakChi, {x, y, z, k, a[i]});
            }
        }
    }
    require(get<Digest>(a) == result, "Keccak256 output");
}
// Prove the net delta for each key changed in this slot exactly once.
// Verification also accumulates the per-transaction deltas and rehashes the final bank.
static void bankTables(Bank &b, Tables &t) {
    Lattice work = b.initial;
    BlakeTrace blake{t};
    auto leaf = [&](const PK &pk, const Account &a) {
        Bytes v = concat(a.lam);
        v.insert(v.end(), a.data.begin(), a.data.end());
        v.push_back(a.exec);
        v.insert(v.end(), a.owner.begin(), a.owner.end());
        v.insert(v.end(), pk.begin(), pk.end());
        auto x = a.lt(pk);
        blake.check(v, &x, sizeof(x));
        return x;
    };
    for (auto &[pk, old] : b.dirty) {
        const auto &now = b.accounts.at(pk);
        if (old == now)
            continue;
        auto pre = leaf(pk, old), post = leaf(pk, now), next = work - pre + post;
        for (int j = 0; j < 1024; j += 4)
            t.add(LtDelta, {get<u64>(&work[j]), get<u64>(&pre[j]), get<u64>(&post[j]), get<u64>(&next[j])});
        work = next;
    }
    require(work == b.state, "account delta");
    auto tie = [&](Digest parent, u64 count, Digest last, const Lattice &x, Digest result) {
        auto d = shas(parent, count, last);
        t.sha256(concat(parent, count, last), d);
        t.sha256(concat(d, x), result);
    };
    tie({}, 0, b.bh, b.initial, b.claim.pre);
    auto last = shas(b.bh, b.claim.root, b.slot);
    t.sha256(concat(b.bh, b.claim.root, b.slot), last);
    tie(b.claim.pre, b.sigs, last, work, b.claim.post);
}
