#pragma once
namespace paired {
// CONE1's published SIMON descriptor specializes a single key. Build the
// variable-key circuit using the same carry/parity primitive and decoder.
// Inputs 0..127 are private. Inputs 128..255 are the public plaintext.
inline ConeDesc keyedSimon() {
    constexpr u32 n = 128 + 66 * 64 + 68 * 3 * 64, inputs = 256, wbase = inputs + 2, base = wbase + n;
    using Word = array<u32, 64>;
    Word k[68], a, b;
    vector<u32> rows;
    vector<u8> ops;
    u32 next = base;
    auto put = [](vector<u8> &dst, u32 x) {
        for (int i = 0; i < 4; ++i)
            dst.push_back(u8(x >> (8 * i)));
    };
    auto term = [&](u32 wire, int scale) {
        put(ops, wire);
        ops.push_back(u8(scale));
    };
    auto parity = [&](u32 x, u32 y, u32 z = 0, bool carry = false) {
        u32 w = wbase + rows.size();
        ops.push_back(z ? 4 : 3);
        term(x, 1);
        term(y, 1);
        if (z)
            term(z, 1);
        term(w, -2);
        rows.push_back(next++);
        return carry ? w : rows.back();
    };
    for (u32 i = 0; i < 128; ++i) {
        rows.push_back(wbase + i);
        k[i / 64][i % 64] = wbase + i;
        (i < 64 ? a : b)[i % 64] = 2 + 128 + i;
    }
    constexpr u128 z = (u128(1) << 64) | 0x7369f885192c0ef5ULL;
    for (int t = 0; t < 66; ++t) {
        u64 c = 0xfffffffffffffffcULL ^ u64((z >> t) & 1);
        for (int j = 0; j < 64; ++j) {
            u32 x = parity(k[t][j], k[t + 1][(j + 3) % 64], k[t + 1][(j + 4) % 64]);
            if ((c >> j) & 1) {
                ops.push_back(2);
                term(1, 1);
                term(x, -1);
                x = next++;
            }
            k[t + 2][j] = x;
        }
    }
    for (auto &key : k) {
        Word out;
        for (int j = 0; j < 64; ++j) {
            auto p = parity(a[(j + 63) % 64], a[(j + 56) % 64], 0, true);
            auto f = parity(p, b[j], a[(j + 62) % 64]);
            out[j] = parity(f, key[j]);
        }
        b = a;
        a = out;
    }
    require(rows.size() == n, "SIMON rows");
    string name = "CONE1 simon128\n";
    vector<u8> raw(name.begin(), name.end());
    for (auto x : {n, inputs, 128u, 128u, next - base})
        put(raw, x);
    for (auto &v : rows)
        put(raw, v);
    for (auto &v : {a, b})
        for (auto x : v)
            put(raw, x);
    raw.insert(raw.end(), ops.begin(), ops.end());
    return ConeDesc::from_bytes(raw);
}

constexpr u32 iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
constexpr int messageBytes = 55; // maximum byte-aligned single-block message
inline int fixedInput(int j) {
    if (j < 256)
        return (iv[j / 32] >> (j % 32)) & 1;
    int byte = (j - 256) / 8 ^ 3;
    if (byte < messageBytes)
        return -1;
    int x = byte == messageBytes ? 128
            : byte == 62         ? (messageBytes * 8) >> 8
            : byte == 63         ? (messageBytes * 8) & 255
                                 : 0;
    return (x >> (j & 7)) & 1;
}
struct Instance {
    const Shape &s;
    vector<u8> pub;
    explicit Instance(const Shape &s) : s(s), pub(size_t(s.N) * 32) {}
    bool sha() const { return s.dag.key == "sha256"; }
    // SHA words in digest order. SIMON uses the two little-endian words
    // x,y for each of the plaintext and ciphertext.
    int byteAt(int bit) const { return sha() ? ((bit / 8) ^ 3) : bit / 8; }
};
} // namespace paired
