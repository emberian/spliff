#pragma once
#include "field.hpp"
#include "sha_constants.hpp"
enum Tbl {
    Core,
    Move,
    Add,
    Logic,
    Branch,
    Memory,
    Shift,
    MulDiv64,
    SystemCall,
    Copy,
    Compare,
    Frame,
    Rights,
    PDA,
    ShaRound,
    Fee,
    BlakeG,
    LtDelta,
    KeccakParity,
    KeccakChi,
    EdLimb,
    TableCount
};
static const char *names[] = {"Core",         "Move",      "AddSub",  "Logic", "Branch",  "Memory",
                              "Shift",        "MulDiv64",  "Syscall", "Copy",  "Compare", "Frame",
                              "Rights",       "PDA",       "SHA256",  "Fee",   "BLAKE3",  "LtDelta",
                              "KeccakParity", "KeccakChi", "EdLimb"};
using Row = array<u64, 6>;
static constexpr int MFIELDS = 13;
using Inputs = array<u64, MFIELDS>;
struct Port {
    u64 key, pre, post;
    u32 src, now;
};
struct Cell {
    u64 first = 0, last = 0;
    u32 ts = 0;
};
struct Channel {
    Row row;
    u32 type, index;
};
struct Tables {
    array<vector<Row>, TableCount> rows;
    vector<Channel> sends;
    vector<Port> ports;
    array<u64, 9> counts{};
    void add(Tbl t, Row r) {
        auto &v = rows[t];
        sends.push_back({r, t, u32(v.size())});
        v.push_back(r);
    }
    void touch(Cell &c, u64 key, u64 pre, u64 post) {
        u32 ts = ports.size() + 1;
        if (!c.ts)
            c.first = pre;
        else
            require(c.last == pre, "memory/read continuity");
        ports.push_back({key, pre, post, c.ts, ts});
        c.ts = ts;
        c.last = post;
    }
    void close(const Cell &c, u64 key) {
        if (c.ts)
            ports.push_back({key, c.last, c.first, c.ts, 0});
    }
    void sha256(Bytes data, const Digest &digest) {
        // Expose all round inputs and both changing words. The public scheduler
        // expands the message and checks chaining and feed-forward.
        u64 bits = data.size() * 8;
        data.push_back(128);
        while (data.size() % 64 != 56)
            data.push_back(0);
        for (int i = 7; i >= 0; i--)
            data.push_back(bits >> (8 * i));
        u32 state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        auto pair = [](u32 a, u32 b) { return a + (u64(b) << 32); };
        for (size_t off = 0; off < data.size(); off += 64) {
            u32 w[64];
            for (int i = 0; i < 16; i++)
                w[i] = __builtin_bswap32(get<u32>(&data[off + 4 * i]));
            using std::rotr;
            for (int i = 16; i < 64; i++) {
                u32 x = w[i - 15], y = w[i - 2];
                w[i] = w[i - 16] + w[i - 7] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) +
                       (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
            }
            auto [a, b, c, d, e, f, g, h] = state;
            for (int i = 0; i < 64; i++) {
                u32 t =
                    h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SIM_K256[i] + w[i];
                u32 j = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
                add(ShaRound, {pair(a, b), pair(c, d), pair(e, f), pair(g, h), pair(w[i], SIM_K256[i]),
                               pair(t + j, d + t)});
                h = g;
                g = f;
                f = e;
                e = d + t;
                d = c;
                c = b;
                b = a;
                a = t + j;
            }
            int i = 0;
            for (auto x : {a, b, c, d, e, f, g, h})
                state[i++] += x;
        }
        for (int i = 0; i < 8; i++)
            require(__builtin_bswap32(state[i]) == get<u32>(&digest[4 * i]), "SHA digest");
    }
};
struct Products {
    E lhs, rhs;
    Digest left, right;
};
// Every component of the linear message fits 61+32+4 bits. Delay
// reduction until after adding all limb products. Keep separate accumulators
// for each side so the two chains can issue together.
struct Linear {
    u128 a, b, c;
    explicit Linear(E e) : a(e.a), b(e.b), c(e.c) {}
    inline void add(E e, u32 n) {
        a += u128(e.a) * n;
        b += u128(e.b) * n;
        c += u128(e.c) * n;
    }
    inline void limb(const E *g, u64 x) {
        add(g[0], u32(x));
        add(g[1], x >> 32);
    }
    inline E finish() const { return {red(a), red(b), red(c)}; }
};
static Products bus(const Tables &t, Hash h) {
    Coins coins(h, "slot-multiset");
    E z = coins.next(), g[15];
    for (auto &x : g)
        x = coins.next();

    constexpr size_t block = 4096;
    size_t n = t.ports.size(), m = t.sends.size(), nb = (n + block - 1) / block;
    vector<E> a(nb + (m + block - 1) / block, one), b = a;
    vector<size_t> ends;
    size_t end = 0;
    for (auto &v : t.rows) {
        end += v.size();
        ends.push_back(end);
    }
    require(end == m, "channel size");
    auto channel = [&](u32 tag, u32 index, const Row &r) {
        Linear e(z);
        e.add(g[0], tag + 1);
        e.add(g[1], index);
#pragma clang loop unroll(full)
        for (int j = 0; j < 6; j++)
            e.limb(g + 2 + 2 * j, r[j]);
        return e.finish();
    };
    par(a.size(), [&](size_t k) {
        E x = one, y = one;
        if (k < nb) {
            for (size_t i = block * k; i < std::min(n, block * (k + 1)); i++) {
                auto &p = t.ports[i];
                Linear value(z);
                value.limb(g + 1, p.key);
                Linear before = value;
                before.limb(g + 3, p.pre);
                before.add(g[5], p.src);
                value.limb(g + 3, p.post);
                value.add(g[5], p.now);
                x = x * value.finish();
                y = y * before.finish();
            }
        } else {
            size_t pos = (k - nb) * block;
            size_t tag = std::upper_bound(ends.begin(), ends.end(), pos) - ends.begin();
            for (size_t i = pos; i < std::min(m, pos + block); i++) {
                auto &r = t.sends[i];
                x = x * channel(r.type, r.index, r.row);
                while (i >= ends[tag])
                    tag++;
                u32 j = i - (tag ? ends[tag - 1] : 0);
                y = y * channel(tag, j, t.rows[tag][j]);
            }
        }
        a[k] = x;
        b[k] = y;
    });
    for (size_t i = 1; i < a.size(); i++) {
        a[i] = a[i] * a[i - 1];
        b[i] = b[i] * b[i - 1];
    }
    require(!a.empty() && a.back() == b.back(), "unbalanced cubic bus");
    return {a.back(), b.back(), tree(a.data(), a.size() * sizeof(E)), tree(b.data(), b.size() * sizeof(E))};
}
