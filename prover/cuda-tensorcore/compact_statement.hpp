#pragma once
#include "io.hpp"
#include "compact_pcs.hpp"

namespace compact {
constexpr int Arity = Rank == 7 ? 256 : 1024, Folds = Rank == 7 ? 18 : 19;
constexpr int Height = 65536;
constexpr u32 IV[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
struct Public {
    Kind kind;
    int lanes, rows, blocks, bits;
    vector<u8> bytes;
    explicit Public(Kind k)
        : kind(k), lanes((k == SHA16 ? 16384 : 65536) / Arity),
          rows(k == SIMON ? 256 + 66 * 64 + 68 * 192 : Shape(k).n),
          blocks((rows * lanes + Height - 1) / Height), bits(lg(size_t(blocks) * Height)),
          bytes(Arity * lanes * 32) {}
    string stem() const { return string(Shape(kind).name()) + "A.r" + std::to_string(Rank) + ".zk"; }
    int m() const { return blocks * Height; }
    void bind(Tape &wire) const {
        auto &h = wire.tr;
        h.put(u32(kind));
        h.put(Arity);
        h.put(Rank);
        h.put(Folds);
        h.put(P);
        h.put(D);
        h.put(A);
        h.put(H);
        h.put(Blind);
        h.put(RootBlind);
        h.put(MaskRows);
        h.put(arities);
        h.put(Variance);
        h.put(IV);
        h.put(RC);
        h.put(Q);
        h.put(Height);
        h.put(lanes);
        h.put(rows);
        h.put(blocks);
        h.put(u64(bytes.size()));
        h.bytes(bytes.data(), bytes.size());
    }
};

// Private SIMON128/128. Store the plaintext too, and constrain its first
// 128 rows to the public record. The key schedule is part of the relation.
template <class B> void program(B &q, Kind kind) {
    if (kind != SIMON) {
        circuit(q, kind);
        return;
    }
    using Word = array<typename B::X, 64>;
    Word x, y, k[68];
    for (int i = 0; i < 64; i++)
        x[i] = q.input(i, true);
    for (int i = 0; i < 64; i++)
        y[i] = q.input(64 + i, true);
    for (int i = 0; i < 128; i++)
        k[i / 64][i % 64] = q.input(128 + i, true);
    constexpr char z[] = "10101111011100000011010010011000101000010001111110010110110011";
    for (int r = 2; r < 68; r++) {
        u64 c = 0xfffffffffffffffcULL ^ (z[(r - 2) % 62] - '0');
        for (int j = 0; j < 64; j++) {
            auto b = q.gate(k[r - 2][j], k[r - 1][(j + 3) % 64], k[r - 1][(j + 4) % 64]).second;
            k[r][j] = (c >> j) & 1 ? q.neg(b) : b;
        }
    }
    for (auto &key : k) {
        Word t;
        for (int i = 0; i < 64; i++) {
            auto p = q.gate(x[(i + 63) % 64], x[(i + 56) % 64]).first;
            auto a = q.gate(y[i], p, x[(i + 62) % 64]).second;
            t[i] = q.gate(a, key[i]).second;
        }
        y = x;
        x = t;
    }
    for (int j = 0; j < 64; j++)
        q.output(x[j], 128 + j);
    for (int j = 0; j < 64; j++)
        q.output(y[j], 192 + j);
}
inline Dag descriptor(const Public &s) {
    Dag d(s.kind);
    d.n = s.rows;
    d.base = d.wbase + d.n;
    program(d, s.kind);
    require(d.idx == s.rows && int(d.out.size()) == d.outputs, "circuit size");
    return d;
}
inline bool fixedBit(int j) {
    if (j < 256)
        return (IV[j / 32] >> (j % 32)) & 1;
    return j == 543 || j == 744; // 32-byte SHA message, 0x80 then length 256
}
inline bool fixedRow(Kind kind, int j) {
    return kind != SIMON && (j < 256 || (kind != BLAKE && j >= 512 && j < 768));
}
// Only called by the sender. W and V are bit sliced across instances.
// External messages are raw bytes. SIMON records are x, y, k0, k1 (LE64).
struct Witness {
    Words w, v;
    struct Slab : Packed {
        u64 *out;
        void output(u64 x, int j) { out[j % 256] = x; }
    };
    Witness(Public &s, span<const u8> input) : w(size_t(s.m() / 64) * Arity), v(w.size()) {
        const int bytes = s.kind == BLAKE ? 64 : 32;
        require(input.size() == size_t(s.lanes) * Arity * bytes, "private input size");
        par(Arity, [&](int i) {
            for (int start = 0; start < s.lanes; start += 64) {
                u64 a[768]{}, b[256]{};
                int count = std::min(s.lanes, 64);
                for (int k = 0; k < count; k++) {
                    auto p = &input[(i * s.lanes + start + k) * bytes];
                    for (int j = 0; j < bytes * 8; j++) {
                        int ix = s.kind == SIMON ? j : 256 + (s.kind == BLAKE ? j : j ^ 24);
                        a[ix] |= u64((p[j / 8] >> (j % 8)) & 1) << k;
                    }
                }
                for (int j = 0; j < 768; j++)
                    if (fixedRow(s.kind, j))
                        a[j] = fixedBit(j) ? ~0ull : 0;
                vector<u64> sw(s.rows), sv(s.rows);
                Slab p{{a, sw.data(), sv.data(), 1}, b};
                program(p, s.kind);
                CHECK(p.idx == s.rows);
                if (s.kind == SIMON)
                    std::copy_n(a, 128, b);
                for (int row = 0; row < s.rows; row++) {
                    size_t ix = (size_t(i) * s.m() + row * s.lanes + start) / 8;
                    memcpy((u8 *)w.data() + ix, &sw[row], count / 8);
                    memcpy((u8 *)v.data() + ix, &sv[row], count / 8);
                }
                for (int k = 0; k < count; k++) {
                    u8 *dest = &s.bytes[(i * s.lanes + start + k) * 32];
                    for (int j = 0; j < 256; j++) {
                        int ix = s.kind == SHA16 || s.kind == SHA64 ? j ^ 24 : j;
                        dest[j / 8] |= u8((b[ix] >> k) & 1) << (j % 8);
                    }
                }
            }
        });
    }
};
} // namespace compact
