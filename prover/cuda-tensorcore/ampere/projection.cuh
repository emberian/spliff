#pragma once
// Single-block BLAKE3 XOF for the public Bin1 challenge. The host checks
// the input shape. Each thread produces one 64-byte output block.
namespace bin_xof {
struct Block {
    W msg[16];
    W size;
};
FN W ror(W x, int n) { return __funnelshift_r(x, x, n); }
FN void mix(W &a, W &b, W &c, W &d, W x, W y) {
    a += b + x;
    d = ror(d ^ a, 16);
    c += d;
    b = ror(b ^ c, 12);
    a += b + y;
    d = ror(d ^ a, 8);
    c += d;
    b = ror(b ^ c, 7);
}
ENTRY expandBin(Block block, uint4 *raw) {
    constexpr W iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    W v[16] = {iv[0], iv[1], iv[2], iv[3], iv[4],  iv[5], iv[6],      iv[7],
               iv[0], iv[1], iv[2], iv[3], W(IDX), 0,     block.size, 1 | 2 | 8};
    constexpr int perm[] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    W *m = block.msg;
#pragma unroll
    for (int r = 0; r < 7; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            mix(v[i], v[4 + i], v[8 + i], v[12 + i], m[2 * i], m[2 * i + 1]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            mix(v[i], v[4 + (i + 1) % 4], v[8 + (i + 2) % 4], v[12 + (i + 3) % 4], m[8 + 2 * i],
                m[9 + 2 * i]);
        W next[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
            next[i] = m[perm[i]];
#pragma unroll
        for (int i = 0; i < 16; ++i)
            m[i] = next[i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] ^= v[i + 8];
        v[i + 8] ^= iv[i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        raw[4 * IDX + i] = make_uint4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}
} // namespace bin_xof
