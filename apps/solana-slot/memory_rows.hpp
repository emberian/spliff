#pragma once
#include "slot_layout.hpp"

namespace slot::memory {
// Access rows consume (key, previous, before) and produce
// (key, public tick, after). Boundary rows close each word's chain by
// consuming the final state and producing the initial state at tick 0.
constexpr int width = 384, before = 64, after = 128, previous = 192, gap = 216;
constexpr int mask = 56, carry = 256, guard = 320;
constexpr u64 key_mask = (1ULL << 52) - 1;
struct Shape {
    int offset, events, groups, active;
    Shape(int tx, int start)
        : offset(start), events(tx == 557 ? 9959525 : 2324568), groups((tx == 557 ? 65536 : 16384) - 512),
          active((events + 255) / 256) {}
    int rows() const { return groups * width; }
    int depth() const { return std::countr_zero(unsigned(groups + 512)) + 9; }
};
} // namespace slot::memory
