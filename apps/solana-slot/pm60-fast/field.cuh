#pragma once
using Bits = U;
constexpr Bits P = (1ull << 60) - 399;
__device__ __forceinline__ Bits plusp(Bits a, Bits b) { return a + b >= P ? a + b - P : a + b; }
__device__ __forceinline__ Bits minus_p(Bits a, Bits b) { return a < b ? P + a - b : a - b; }
__device__ __forceinline__ Bits mul(Bits a, Bits b) {
    // 30-bit limbs keep the three partial products and their carries in registers.
    const Bits mask = (1ull << 30) - 1;
    Bits lo = (a & mask) * (b & mask), mid = (a >> 30) * (b & mask) + (b >> 30) * (a & mask);
    Bits hi = (a >> 30) * (b >> 30) + (mid >> 30);
    Bits x = lo + ((mid & mask) << 30) + 399 * (hi & mask);
    Bits y = (hi >> 30) * 399;
    x += (y & mask) << 30;
    x = (x & ((1ull << 60) - 1)) + 399 * ((x >> 60) + (y >> 30));
    return x >= P ? x - P : x;
}
