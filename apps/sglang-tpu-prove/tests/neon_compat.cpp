// Prints a digest of every NEON intrinsic the shared prover headers use, over
// 20,000 random inputs each. Build it once against the toolchain's arm_neon.h
// on an ARM host and once for x86-64 with `-I csrc/compat -msse4.2 -maes`:
// the two programs must print the same line.
#include <arm_neon.h>
#include <cstdio>
#include <cstdint>
static uint64_t s = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static uint64_t h = 1469598103934665603ull;
static void mix(const void *p, size_t n) { auto *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } }
int main() {
    for (int it = 0; it < 20000; it++) {
        uint8_t a8[16], b8[16]; uint32_t a32[4], b32[4], c32[4]; uint64_t a64[2]; float f[4], g[4];
        for (int i = 0; i < 16; i++) { a8[i] = rnd(); b8[i] = rnd(); }
        for (int i = 0; i < 4; i++) { a32[i] = rnd(); b32[i] = rnd(); c32[i] = rnd(); f[i] = float(int(rnd() % 2001) - 1000); g[i] = float(int(rnd() % 2001) - 1000); }
        a64[0] = rnd(); a64[1] = rnd();
        uint8x16_t A = vld1q_u8(a8), B = vld1q_u8(b8);
        uint32x4_t X = vld1q_u32(a32), Y = vld1q_u32(b32), Z = vld1q_u32(c32);
        uint64x2_t Q = vld1q_u64(a64);
        uint32_t scalar = uint32_t(rnd());
        uint8x16_t r8[] = {vaeseq_u8(A, B), vaesmcq_u8(A), vaesmcq_u8(vaeseq_u8(A, B)), veorq_u8(A, B), vaddq_u8(A, B), vcntq_u8(A),
                           vdupq_n_u8(uint8_t(scalar)), vreinterpretq_u8_u64(Q), vreinterpretq_u8_u32(X)};
        for (auto &v : r8) mix(&v, 16);
        uint32x4_t r32[] = {vaddq_u32(X, Y), vsubq_u32(X, Y), vandq_u32(X, Y), vorrq_u32(X, Y), veorq_u32(X, Y), vmulq_n_u32(X, scalar),
                            vmlsq_u32(X, Y, Z), vminq_u32(X, Y), vshrq_n_u32(X, 1), vshlq_n_u32(X, 3), vuzp2q_u32(X, Y), vdupq_n_u32(scalar),
                            vreinterpretq_u32_u64(Q), vpadalq_u16(X, vpaddlq_u8(A))};
        for (auto &v : r32) mix(&v, 16);
        uint64x2_t r64[] = {vmull_n_u32(vget_low_u32(X), scalar), vmull_high_n_u32(X, scalar), vreinterpretq_u64_u8(A)};
        for (auto &v : r64) mix(&v, 16);
        uint32_t sums[] = {vaddlvq_u8(A), vaddvq_u32(X)};
        mix(sums, sizeof sums);
        float out[4]; vst1q_f32(out, vsubq_f32(vld1q_f32(f), vld1q_f32(g))); mix(out, 16);
        uint32_t o32[4]; vst1q_u32(o32, X); mix(o32, 16);
        uint64_t o64[2]; vst1q_u64(o64, Q); mix(o64, 16);
    }
    printf("%016llx\n", (unsigned long long)h);
}
