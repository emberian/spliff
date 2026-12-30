#pragma once
#ifdef _WIN32
#include "portable.hpp"
#include "divide.hpp"
#else
#include <openssl/evp.h>
#include <unistd.h>
#endif
#include <immintrin.h>
#include <optional>
#include <string_view>

#ifdef _WIN32
inline int slot_attempts;
inline void arc4random_buf(void *p, size_t n) {
    if (!RAND_priv_bytes(static_cast<unsigned char *>(p), n))
        throw std::runtime_error("system RNG");
}

#endif
#if !__has_builtin(__builtin_bitreverse8)
inline unsigned char slot_reverse8(unsigned char x) {
    x = (x >> 4) | (x << 4);
    x = ((x & 0xcc) >> 2) | ((x & 0x33) << 2);
    return ((x & 0xaa) >> 1) | ((x & 0x55) << 1);
}
#define __builtin_bitreverse8 slot_reverse8
#endif

// The shared matrix stream uses eleven XOF blocks as round keys.
// Keep the keys byte-aligned, including inside Win64 thread-local objects.
using uint8x16_t = __m128i;
inline __m128i vreinterpretq_u64_u8(__m128i x) { return x; }
inline void vst1q_u64(void *p, __m128i x) { _mm_storeu_si128((__m128i *)p, x); }

// AESE adds a key before SubBytes. AESENC adds one after MixColumns.
// The first and final XORs therefore use keys 0 and 10 respectively.
inline void aes_blocks4(const uint8_t *rk, uint64_t ctr, uint64_t dom, __m128i &b0, __m128i &b1,
                        __m128i &b2, __m128i &b3) {
    auto key = [&](int i) { return _mm_loadu_si128((const __m128i *)(rk + 16 * i)); };
    auto block = [&](uint64_t n) {
        auto x = _mm_xor_si128(_mm_set_epi64x(dom, n), key(0));
#pragma clang loop unroll(full)
        for (int i = 1; i < 10; i++)
            x = _mm_aesenc_si128(x, key(i));
        return _mm_aesenclast_si128(x, key(10));
    };
    b0 = block(ctr);
    b1 = block(ctr + 1);
    b2 = block(ctr + 2);
    b3 = block(ctr + 3);
}
