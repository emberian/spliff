#ifdef __x86_64__
#include "blake3.h"
void slot_projection_xof(const blake3_hasher *h, void *dst, size_t bytes, uint64_t seek) {
    blake3_hasher_finalize_seek(h, seek, dst, bytes);
}
#else
// Build the vendored NEON backend once. Its four parallel BLAKE3
// rounds also serve the aligned, single-block public projection XOF.
#include "blake3_neon.c"

void slot_projection_xof(const blake3_hasher *h, void *dst, size_t bytes, uint64_t seek) {
    const blake3_chunk_state *s = &h->chunk;
    if (h->cv_stack_len || s->chunk_counter || s->blocks_compressed ||
        seek % BLAKE3_BLOCK_LEN || bytes % (4 * BLAKE3_BLOCK_LEN)) {
        blake3_hasher_finalize_seek(h, seek, dst, bytes);
        return;
    }
    uint8_t *out = dst;
    uint32x4_t msg[16], cv[8];
    const uint8_t *inputs[4] = {s->buf, s->buf, s->buf, s->buf};
    transpose_msg_vecs4(inputs, 0, msg);
    for (int i = 0; i < 8; ++i)
        cv[i] = set1_128(s->cv[i]);
    for (size_t j = 0; j < bytes; j += 4 * BLAKE3_BLOCK_LEN) {
        uint32x4_t v[16];
        for (int i = 0; i < 8; ++i)
            v[i] = cv[i];
        for (int i = 0; i < 4; ++i)
            v[8 + i] = set1_128(IV[i]);
        load_counters4((seek + j) / BLAKE3_BLOCK_LEN, true, &v[12], &v[13]);
        v[14] = set1_128(s->buf_len);
        v[15] = set1_128(s->flags | CHUNK_START | CHUNK_END | ROOT);
#pragma clang loop unroll(full)
        for (size_t round = 0; round < 7; ++round)
            round_fn4(v, msg, round);
        for (int i = 0; i < 8; ++i) {
            v[i] = xor_128(v[i], v[8 + i]);
            v[8 + i] = xor_128(v[8 + i], cv[i]);
        }
        for (int i = 0; i < 16; i += 4) {
            transpose_vecs_128(v + i);
            for (int k = 0; k < 4; ++k)
                storeu_128(v[i + k], out + j + k * BLAKE3_BLOCK_LEN + i * 4);
        }
    }
}
#endif
