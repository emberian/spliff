#pragma once
#include <cstdint>

namespace bit_planes {
// Exchange the row and bit index, one index bit at a time. Lane zero
// remains the least significant bit. Each pass uses constant shifts.
template<unsigned Shift = 32> inline void transpose64(uint64_t *a) {
    constexpr uint64_t mask = UINT64_MAX / ((uint64_t(1) << Shift) + 1);
    for (unsigned base = 0; base < 64; base += 2 * Shift) {
        for (unsigned i = base; i < base + Shift; ++i) {
            uint64_t t = ((a[i] >> Shift) ^ a[i + Shift]) & mask;
            a[i] ^= t << Shift;
            a[i + Shift] ^= t;
        }
    }
    if constexpr (Shift > 1) transpose64<Shift / 2>(a);
}
} // namespace bit_planes
