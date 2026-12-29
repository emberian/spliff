#pragma once
#include <spliff/common.hpp>
using namespace spliff;
// Index = (a << 8) | b. Bits 24..32 include the carry of ADD8.
// Shift counts are reduced mod 8 after whole-byte routing.
constexpr u64 byte_pair(u32 index) {
    u64 a = index >> 8, b = index & 255;
    return (a & b) | ((a | b) << 8) | ((a ^ b) << 16) | ((a + b) << 24) | (u64(a < b) << 33) |
           (((a << (b & 7)) & 255) << 40) | ((a >> (b & 7)) << 48);
}
