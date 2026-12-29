// Access the vendored subtree and stack operations in their own translation
// unit. The prover and verifier share the parallel public-input update.
#include "blake3.c"

enum { TILE_BYTES = 64 * BLAKE3_CHUNK_LEN };
size_t public_prefix(blake3_hasher *h, const uint8_t *src) {
    if (h->chunk.chunk_counter != 0)
        return 0;
    size_t offset = TILE_BYTES - chunk_state_len(&h->chunk);
    blake3_hasher_update(h, src, offset);
    return offset;
}
void public_tile(const blake3_hasher *h, const uint8_t *src, size_t i, uint8_t *out) {
    compress_subtree_to_parent_node(src, TILE_BYTES, h->key, h->chunk.chunk_counter + 64 * i,
                                    h->chunk.flags, out, false);
}
void public_merge(blake3_hasher *h, uint8_t *cv) {
    hasher_push_cv(h, cv, h->chunk.chunk_counter);
    hasher_push_cv(h, cv + BLAKE3_OUT_LEN, h->chunk.chunk_counter + 32);
    h->chunk.chunk_counter += 64;
}
