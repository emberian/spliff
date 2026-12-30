#include "verify.h"
static Params key;
static u8 pin[32], proof[MAX_BYTES];
#ifdef __wasm__
#include <wasm_simd128.h>
void *memcpy(void *dst, const void *src, size_t n) {
    for (size_t i = 0; i < n; i++)
        ((u8 *)dst)[i] = ((const u8 *)src)[i];
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    for (size_t i = 0; i < n; i++)
        ((u8 *)dst)[i] = c;
    return dst;
}
int memcmp(const void *x, const void *y, size_t n) {
    const unsigned char *a = x, *b = y;
    while (n >= 16) {
        if (!wasm_i8x16_all_true(wasm_i8x16_eq(wasm_v128_load(a), wasm_v128_load(b))))
            break;
        a += 16;
        b += 16;
        n -= 16;
    }
    for (size_t i = 0; i < n; i++)
        if (a[i] != b[i])
            return (int)a[i] - b[i];
    return 0;
}
size_t strlen(const char *p) {
    size_t n = 0;
    while (p[n])
        n++;
    return n;
}
// freestanding wasm has no compiler-rt. Supply the low half of a
// double-width product via four exact 32 x 32 products.
u128 __multi3(u128 x, u128 y) {
    u64 a = x, b = y, hi = (u64)(x >> 64) * b + (u64)(y >> 64) * a + (a >> 32) * (b >> 32);
    u64 lo = (u64)(u32)a * (u32)b;
    u64 u = (a >> 32) * (u32)b, v = (b >> 32) * (u32)a;
    return ((u128)hi << 64) + lo + ((u128)u << 32) + ((u128)v << 32);
}
#define EXPORT(name) __attribute__((export_name(#name)))
EXPORT(init) void init(void) {
    params(&key);
}
EXPORT(pin_ptr) u8 *pin_ptr(void) {
    return pin;
}
EXPORT(proof_ptr) u8 *proof_ptr(void) {
    return proof;
}
EXPORT(check) int check(size_t bytes) {
    return verify(&key, pin, proof, bytes);
}
#else
#include <stdio.h>
#include <time.h>
static size_t read_file(const char *path, u8 *dst, size_t max) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    size_t bytes = fread(dst, 1, max, f);
    if (fgetc(f) != EOF || ferror(f))
        bytes = 0;
    fclose(f);
    return bytes;
}
static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000. * t.tv_sec + 1e-6 * t.tv_nsec;
}
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: verifier PIN PROOF\n");
        return 2;
    }
    size_t n = read_file(argv[2], proof, MAX_BYTES);
    if (!n || read_file(argv[1], pin, 32) != 32)
        return 2;
    params(&key);
    if (!verify(&key, pin, proof, n))
        return 1;
    double start = now_ms();
    for (int i = 0; i < 7; i++)
        if (!verify(&key, pin, proof, n))
            return 1;
    double elapsed = (now_ms() - start) / 7;
    for (int i = 0; i < 25; i++) {
        size_t pos = (n - 1) * i / 24;
        proof[pos] ^= 1u << (i % 8);
        if (verify(&key, pin, proof, n))
            return 1;
        proof[pos] ^= 1u << (i % 8);
    }
    pin[0] ^= 1;
    if (verify(&key, pin, proof, n))
        return 1;
    pin[0] ^= 1;
    if (verify(&key, pin, proof, n - 1) || (n < MAX_BYTES && verify(&key, pin, proof, n + 1)))
        return 1;
    printf("%.6f\n", elapsed);
    return 0;
}
#endif
