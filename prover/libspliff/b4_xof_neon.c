// Build the vendored NEON backend once, in this translation unit, to reuse
// its four-lane compression rounds for the single-chunk CDT root XOF.
#include "../../third_party/blake3/blake3_neon.c"

void spliff_b4_xof_neon(const blake3_chunk_state *root, uint64_t counter,
                        uint8_t *dst, size_t groups) {
    uint32x4_t m[16];
    const uint8_t *inputs[4] = {root->buf, root->buf, root->buf, root->buf};
    transpose_msg_vecs4(inputs, 0, m);
    for (size_t b = 0; b < groups; ++b, counter += 4, dst += 256) {
        uint32x4_t v[16];
        for (int i = 0; i < 8; ++i) v[i] = set1_128(root->cv[i]);
        for (int i = 0; i < 4; ++i) v[8 + i] = set1_128(IV[i]);
        load_counters4(counter, true, &v[12], &v[13]);
        v[14] = set1_128(root->buf_len);
        v[15] = set1_128(root->flags | CHUNK_START | CHUNK_END | ROOT);
#pragma clang loop unroll(full)
        for (size_t round = 0; round < 7; ++round) round_fn4(v, m, round);
        for (int i = 0; i < 8; ++i) {
            v[i] ^= v[i + 8];
            v[i + 8] ^= set1_128(root->cv[i]);
        }
        for (int j = 0; j < 4; ++j) {
            transpose_vecs_128(v + 4 * j);
            for (int i = 0; i < 4; ++i) storeu_128(v[4 * j + i], dst + i * 64 + j * 16);
        }
    }
}
