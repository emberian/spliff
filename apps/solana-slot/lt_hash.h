// Keep one input / output pair per compression. The Metal kernel reconstructs
// all 56 G calls using the message schedule. Each Rayon task owns its slice.
#include <stdint.h>
#include <stddef.h>

static _Thread_local uint32_t (*compressions)[48];
static _Thread_local size_t remaining;

size_t slot_account_xof(const uint8_t *input, size_t n, uint8_t *out, uint32_t (*rows)[48], size_t count) {
    compressions = rows;
    remaining = count;
    slot_lt_hasher h;
    slot_lt_hasher_init(&h);
    slot_lt_hasher_update(&h, input, n);
    slot_lt_hasher_finalize(&h, out, 2048);
    compressions = NULL;
    return remaining;
}
