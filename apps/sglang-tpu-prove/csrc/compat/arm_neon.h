// The subset of NEON the shared prover headers call, written with compiler
// vector extensions so the same sources build on x86-64. This directory is on
// the include path only for non-ARM targets.
#pragma once
#if defined(__aarch64__) || defined(__arm__)
#error "use the toolchain's arm_neon.h on ARM"
#endif
#include <cstdint>
#include <cstring>
#include <immintrin.h>

typedef uint8_t uint8x16_t __attribute__((vector_size(16)));
typedef uint16_t uint16x8_t __attribute__((vector_size(16)));
typedef uint32_t uint32x4_t __attribute__((vector_size(16)));
typedef uint32_t uint32x2_t __attribute__((vector_size(8)));
typedef uint64_t uint64x2_t __attribute__((vector_size(16)));
typedef float float32x4_t __attribute__((vector_size(16)));

#define SPLIFF_NEON static inline __attribute__((always_inline))

template <class V, class T> SPLIFF_NEON V spliff_load(const T *p) {
    V v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
template <class V, class T> SPLIFF_NEON void spliff_store(T *p, V v) { std::memcpy(p, &v, sizeof v); }
template <class To, class From> SPLIFF_NEON To spliff_cast(From v) {
    To r;
    std::memcpy(&r, &v, sizeof r);
    return r;
}

SPLIFF_NEON uint8x16_t vld1q_u8(const uint8_t *p) { return spliff_load<uint8x16_t>(p); }
SPLIFF_NEON uint32x4_t vld1q_u32(const uint32_t *p) { return spliff_load<uint32x4_t>(p); }
SPLIFF_NEON uint64x2_t vld1q_u64(const uint64_t *p) { return spliff_load<uint64x2_t>(p); }
SPLIFF_NEON float32x4_t vld1q_f32(const float *p) { return spliff_load<float32x4_t>(p); }
SPLIFF_NEON void vst1q_u32(uint32_t *p, uint32x4_t v) { spliff_store(p, v); }
SPLIFF_NEON void vst1q_u64(uint64_t *p, uint64x2_t v) { spliff_store(p, v); }
SPLIFF_NEON void vst1q_f32(float *p, float32x4_t v) { spliff_store(p, v); }

SPLIFF_NEON uint8x16_t vdupq_n_u8(uint8_t x) {
    return (uint8x16_t){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x};
}
SPLIFF_NEON uint32x4_t vdupq_n_u32(uint32_t x) { return (uint32x4_t){x, x, x, x}; }

SPLIFF_NEON uint8x16_t vreinterpretq_u8_u64(uint64x2_t v) { return spliff_cast<uint8x16_t>(v); }
SPLIFF_NEON uint8x16_t vreinterpretq_u8_u32(uint32x4_t v) { return spliff_cast<uint8x16_t>(v); }
SPLIFF_NEON uint64x2_t vreinterpretq_u64_u8(uint8x16_t v) { return spliff_cast<uint64x2_t>(v); }
SPLIFF_NEON uint32x4_t vreinterpretq_u32_u64(uint64x2_t v) { return spliff_cast<uint32x4_t>(v); }

SPLIFF_NEON uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) { return a + b; }
SPLIFF_NEON uint8x16_t veorq_u8(uint8x16_t a, uint8x16_t b) { return a ^ b; }
SPLIFF_NEON uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) { return a + b; }
SPLIFF_NEON uint32x4_t vsubq_u32(uint32x4_t a, uint32x4_t b) { return a - b; }
SPLIFF_NEON uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) { return a & b; }
SPLIFF_NEON uint32x4_t vorrq_u32(uint32x4_t a, uint32x4_t b) { return a | b; }
SPLIFF_NEON uint32x4_t veorq_u32(uint32x4_t a, uint32x4_t b) { return a ^ b; }
SPLIFF_NEON uint32x4_t vmulq_n_u32(uint32x4_t a, uint32_t b) { return a * b; }
// a - b * c
SPLIFF_NEON uint32x4_t vmlsq_u32(uint32x4_t a, uint32x4_t b, uint32x4_t c) { return a - b * c; }
SPLIFF_NEON uint32x4_t vminq_u32(uint32x4_t a, uint32x4_t b) {
    uint32x4_t r;
    for (int i = 0; i < 4; ++i)
        r[i] = a[i] < b[i] ? a[i] : b[i];
    return r;
}
SPLIFF_NEON float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { return a - b; }

#define vshrq_n_u32(a, n) ((uint32x4_t)(a) >> (n))
#define vshlq_n_u32(a, n) ((uint32x4_t)(a) << (n))

SPLIFF_NEON uint32x2_t vget_low_u32(uint32x4_t a) { return (uint32x2_t){a[0], a[1]}; }
SPLIFF_NEON uint64x2_t vmull_n_u32(uint32x2_t a, uint32_t b) {
    return (uint64x2_t){uint64_t(a[0]) * b, uint64_t(a[1]) * b};
}
SPLIFF_NEON uint64x2_t vmull_high_n_u32(uint32x4_t a, uint32_t b) {
    return (uint64x2_t){uint64_t(a[2]) * b, uint64_t(a[3]) * b};
}
// Odd-indexed lanes of a, then odd-indexed lanes of b.
SPLIFF_NEON uint32x4_t vuzp2q_u32(uint32x4_t a, uint32x4_t b) {
    return (uint32x4_t){a[1], a[3], b[1], b[3]};
}

SPLIFF_NEON uint8x16_t vcntq_u8(uint8x16_t a) {
    uint8x16_t r;
    for (int i = 0; i < 16; ++i)
        r[i] = uint8_t(__builtin_popcount(a[i]));
    return r;
}
SPLIFF_NEON uint16_t vaddlvq_u8(uint8x16_t a) {
    uint16_t s = 0;
    for (int i = 0; i < 16; ++i)
        s += a[i];
    return s;
}
SPLIFF_NEON uint32_t vaddvq_u32(uint32x4_t a) { return a[0] + a[1] + a[2] + a[3]; }
// Pairwise widening add.
SPLIFF_NEON uint16x8_t vpaddlq_u8(uint8x16_t a) {
    uint16x8_t r;
    for (int i = 0; i < 8; ++i)
        r[i] = uint16_t(a[2 * i]) + uint16_t(a[2 * i + 1]);
    return r;
}
// Pairwise widening add of b, accumulated into a.
SPLIFF_NEON uint32x4_t vpadalq_u16(uint32x4_t a, uint16x8_t b) {
    for (int i = 0; i < 4; ++i)
        a[i] += uint32_t(b[2 * i]) + uint32_t(b[2 * i + 1]);
    return a;
}

// AESE is AddRoundKey, SubBytes, ShiftRows. AESENCLAST is SubBytes, ShiftRows,
// AddRoundKey, so a zero round key after the explicit xor gives the same state.
SPLIFF_NEON uint8x16_t vaeseq_u8(uint8x16_t state, uint8x16_t key) {
    __m128i s = spliff_cast<__m128i>(uint8x16_t(state ^ key));
    return spliff_cast<uint8x16_t>(_mm_aesenclast_si128(s, _mm_setzero_si128()));
}
// AESMC is MixColumns alone: undo SubBytes and ShiftRows, then run a full round.
SPLIFF_NEON uint8x16_t vaesmcq_u8(uint8x16_t state) {
    __m128i s = _mm_aesdeclast_si128(spliff_cast<__m128i>(state), _mm_setzero_si128());
    return spliff_cast<uint8x16_t>(_mm_aesenc_si128(s, _mm_setzero_si128()));
}
