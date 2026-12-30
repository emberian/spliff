#pragma once
#include "common.h"
#ifdef SLOT_WRITER
struct RiceWriter {
    vector<u8> bytes;
    void rice(const i64 *z) {
        u64 word = 0;
        int bits = 0;
        auto emit = [&](u64 x, int n) {
            word |= x << bits;
            bits += n;
            while (bits >= 8) {
                bytes.push_back(u8(word));
                word >>= 8;
                bits -= 8;
            }
        };
        for (int i = 0; i < WIDE; i++) {
            u64 v = z[i] < 0 ? 2 * u64(-z[i]) - 1 : 2 * u64(z[i]);
            int q = v >> RICE;
            check(q <= 32, "Rice bound");
            emit(v & (pow2(RICE) - 1), RICE);
            emit(pow2(q) - 1, q + 1);
        }
        if (bits)
            bytes.push_back(u8(word));
    }
};
#else
static inline int unpack(const u8 *p, size_t bytes, i64 *z) {
    u128 norm = 0;
    u64 word = 0;
    int bits = 0;
    for (int i = 0; i < WIDE; i++) {
        while (bits < RICE) {
            if (!bytes)
                return 0;
            word |= (u64)*p++ << bits;
            bits += 8;
            bytes--;
        }
        u64 v = word & (pow2(RICE) - 1);
        word >>= RICE;
        bits -= RICE;
        unsigned q = 0;
        for (;;) {
            if (!bits) {
                if (!bytes)
                    return 0;
                word = *p++;
                bits = 8;
                bytes--;
            }
            int more = word & 1;
            word >>= 1;
            bits--;
            if (!more)
                break;
            if (++q > 32)
                return 0;
        }
        v |= (u64)q << RICE;
        z[i] = v & 1 ? -(i64)(v >> 1) - 1 : (i64)(v >> 1);
        norm += (u128)(i128)z[i] * z[i];
    }
    return !bytes && !word && norm <= ((u128)WIDE * 2 << (2 * RICE));
}
#endif
