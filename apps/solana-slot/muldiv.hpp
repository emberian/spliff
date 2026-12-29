#pragma once
#include "slot_layout.hpp"

namespace slot::muldiv {
// Normalized unsigned arithmetic records. q and y are factors, r is the
// remainder and result is 128 bits. For division the high half is zero.
// The 7 radix-65536 carries occupy 126 bits before the two flags.
constexpr int q = 0, y = 64, rem = 128, result = 192, carry = 320;
constexpr int division = 446, overflow = 447, diff = 448, checks = 512, stride = 640;
inline int count(int tx) { return tx == 557 ? 339632 : 160689; }
inline int rows(int tx) { return int(std::bit_ceil(unsigned(count(tx)))) / 256 * stride; }
} // namespace slot::muldiv
