#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <cstdlib>
#include <cerrno>

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#include <io.h>
#include <fcntl.h>
static unsigned char *SHA256(const unsigned char *src, size_t n, unsigned char *out) {
    if (n > ULONG_MAX || BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                                    const_cast<unsigned char *>(src), ULONG(n), out, 32) < 0)
        return nullptr;
    return out;
}
static void OPENSSL_cleanse(void *p, size_t n) { SecureZeroMemory(p, n); }
static void *alignedBuffer(size_t n) { return _aligned_malloc(n, 64); }
static void releaseBuffer(void *p) { _aligned_free(p); }
#else
#include <unistd.h>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#define SHA256 CC_SHA256
#else
#include <sys/random.h>
#include <openssl/sha.h>
#endif
static void OPENSSL_cleanse(void *p, size_t n) {
    volatile unsigned char *b = static_cast<unsigned char *>(p);
    while (n--)
        *b++ = 0;
}
static void *alignedBuffer(size_t n) {
    void *p = nullptr;
    return posix_memalign(&p, 64, n) == 0 ? p : nullptr;
}
static void releaseBuffer(void *p) { free(p); }
#endif

static int RAND_priv_bytes(unsigned char *p, size_t n) {
#ifdef _WIN32
    return n <= ULONG_MAX &&
           BCryptGenRandom(nullptr, p, ULONG(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) >= 0;
#elif defined(__APPLE__)
    arc4random_buf(p, n);
    return 1;
#else
    while (n) {
        auto k = getrandom(p, n, 0);
        if (k < 0 && errno == EINTR)
            continue;
        if (k <= 0)
            return 0;
        p += k;
        n -= k;
    }
    return 1;
#endif
}

// High 192 bits of each 192 x 192 product, with truncation after every
// factor. The first multiplication by 2^192 is exact. Input x is positive.
static __uint128_t acceptanceThreshold(int64_t x, const unsigned char *factors) {
    uint64_t p[3] = {};
    bool first = true;
    for (int i = 0; x; ++i, x >>= 1) {
        if (!(x & 1))
            continue;
        uint64_t f[3], product[6] = {};
        memcpy(f, factors + 24 * i, sizeof(f));
        if (first) {
            memcpy(p, f, sizeof(p));
            first = false;
            continue;
        }
        for (int j = 0; j < 3; ++j) {
            __uint128_t carry = 0;
            for (int k = 0; k < 3; ++k) {
                carry += __uint128_t(p[j]) * f[k] + product[j + k];
                product[j + k] = uint64_t(carry);
                carry >>= 64;
            }
            product[j + 3] = uint64_t(carry);
        }
        memcpy(p, product + 3, sizeof(p));
    }
    return (__uint128_t(p[2]) << 64) | p[1];
}

// Parameter generation also parses the shared scalar B4 reference on ARM.
#ifndef __BMI2__
static inline uint64_t depositBits(uint64_t x, uint64_t mask) {
    uint64_t out = 0;
    for (; mask; mask &= mask - 1, x >>= 1)
        if (x & 1) out |= mask & -mask;
    return out;
}
#define _pdep_u64 depositBits
#endif
