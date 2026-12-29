#pragma once
#include "shred.hpp"

namespace slot::poh {
// Each column contains a short chain of SHA256(previous || mix) and
// one tick SHA256(previous). The final column can end early. Extra
// hashes after the selected endpoint have no effect on the chain.
struct Shape {
    int entries, length, columns, last, tick, rows;
    static constexpr int in = 0, out = 256, end = 512, base = 768;
    static constexpr int block(int i) { return base + i * shred::compression; }
    explicit Shape(int tx)
        : entries(tx == 557 ? 541 : 488), length((entries + 255) / 256),
          columns((entries + length - 1) / length), last((entries - 1) % length), tick(2 * length),
          rows(((block(tick + 1) + 65535) / 65536) * 65536) {}
    // Destination bit within the SHA witness for each digest bit.
    static int message(int i, int bit) { return block(i) + 256 + bit; }
    static bool pad(int i, bool tick) {
        // Numerical u32 words, with big-endian SHA padding and bit count.
        return i == (tick ? 287 : 31) || i == (tick ? 488 : 489);
    }
};
} // namespace slot::poh
