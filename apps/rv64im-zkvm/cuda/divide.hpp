#pragma once
// LLVM for MSVC does not ship compiler-rt's 128-bit division helpers.
using UInt128 = __uint128_t;
extern "C" UInt128 __udivti3(UInt128 n, UInt128 d) {
    if (!d)
        std::abort();
    UInt128 q = 0;
    int k = 0;
    while (d <= (n >> 1)) {
        d <<= 1;
        ++k;
    }
    do {
        q <<= 1;
        if (n >= d) {
            n -= d;
            ++q;
        }
        d >>= 1;
    } while (k--);
    return q;
}
extern "C" UInt128 __umodti3(UInt128 n, UInt128 d) {
    return n - d * __udivti3(n, d);
}
extern "C" __int128_t __divti3(__int128_t a, __int128_t b) {
    UInt128 x = a, y = b;
    auto q = __udivti3(a < 0 ? -x : x, b < 0 ? -y : y);
    return __int128_t((a < 0) != (b < 0) ? -q : q);
}
extern "C" __int128_t __modti3(__int128_t n, __int128_t d) {
    return __int128_t(UInt128(n) - UInt128(d) * __divti3(n, d));
}
