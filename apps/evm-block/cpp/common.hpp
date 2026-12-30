#pragma once
#if defined(PROVER) && defined(__APPLE__)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#endif
#include <algorithm>
#include <cmath>
#include <atomic>
#ifdef __APPLE__
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#else
#include <immintrin.h>
#include <omp.h>
#endif
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef PLANES
#include <bcrypt.h>
#include <io.h>
#else
#include <sys/file.h>
#include <sys/resource.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "../../../third_party/blake3/blake3.h"

namespace zkevm {

using std::array, std::vector, std::string;
using u8 = uint8_t;
using i8 = int8_t;
using u16 = uint16_t;
using i16 = int16_t;
using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = __uint128_t;
using i128 = __int128_t;
using Digest = array<u8, 32>;

constexpr int K_COLS = 256;
constexpr int LOG2_K_COLS = 8;
static_assert((1 << LOG2_K_COLS) == K_COLS);
constexpr int T_FOLD = 18;
constexpr int B4_RANK = 7;       // Certified n_SIS = 7 * 256 = 1,792 over P_B4[0], P_B4[1]
constexpr int B4_BLIND_RINGS = 2 * B4_RANK; // 14 rectangular CDT-7 MLWE blinding rings per commitment
constexpr int BIN1_ROWS = 256;   // Certified R = 256 exact-integer Bin1 rows (2^{-256} clearing)
constexpr int H_BLK = 65536;     // Shared 65,536-bit block height (256 rings of d = 256)
constexpr int B4_CW = 512 * B4_RANK; // 3,584 u32 NTT coordinates per block commitment

inline void require(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline void require(bool ok, const string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

#ifdef PROVER
inline void checkBenchLock(const char *lockRelPath = "../../.benchmark.lock") {
    const char *s = getenv("BENCH_LOCK_FD");
    if (!s)
        return; // Allow explicit unlocked dev smoke tests when BENCH_LOCK_FD is unset; harness sets BENCH_LOCK_FD!
    int fd = atoi(s);
    const char *envPath = getenv("BENCH_LOCK_PATH");
    const char *targetPath = envPath ? envPath : lockRelPath;
    struct stat a{}, b{};
    require(fstat(fd, &a) == 0 && stat(targetPath, &b) == 0 && a.st_dev == b.st_dev &&
                a.st_ino == b.st_ino,
            "bench lock inode mismatch");
}
#endif

template <class Fn> inline void par(int n, Fn fn) {
    if (n <= 0)
        return;
    if (n == 1) {
        fn(0);
        return;
    }
#ifdef __APPLE__
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &fn,
                     [](void *p, size_t i) { (*static_cast<Fn *>(p))(int(i)); });
#else
    // Nested work shares the caller's team. Do not start a second team.
    if (omp_in_parallel()) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    int workers = std::min(n,omp_get_max_threads());
    int chunk = std::max(1, n / (8 * workers));
#pragma omp parallel for schedule(dynamic,chunk) num_threads(workers)
    for (int i = 0; i < n; ++i) fn(i);
#endif
}

// Keep exceptions on the submitting thread across a dispatch boundary.
template<class Fn> inline void parChecked(int count, Fn fn) {
    vector<std::exception_ptr> errors(count);
    par(count, [&](int i) {
        try {
            fn(i);
        } catch (...) {
            errors[i] = std::current_exception();
        }
    });
    for (const auto &err : errors)
        if (err) std::rethrow_exception(err);
}

inline double nowMs() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Hash {
    blake3_hasher h;
    explicit Hash(const char *domain) {
        blake3_hasher_init(&h);
        bytes(domain, strlen(domain) + 1);
    }
    void bytes(const void *p, size_t n) {
        if (n)
            blake3_hasher_update(&h, p, n);
    }
    template <class U> void put(const U &x) { bytes(&x, sizeof(U)); }
    void get(void *p, size_t n, u64 seek = 0) const {
        blake3_hasher_finalize_seek(&h, seek, (u8 *)p, n);
    }
    Digest digest() const {
        Digest d;
        get(d.data(), 32);
        return d;
    }
};

// Exact F_p[u]/(u^3 - 5) arithmetic over Mersenne prime p = 2^61 - 1.
// Fixes NEON_PROVER_KERNELS_AUDIT P0-3: exact sign-branched fromSigned(i128) for all 128-bit integers!
constexpr u64 PRIME_P = (1ULL << 61) - 1;

inline u64 canonicalModP(u64 x) {
    return x >= PRIME_P ? x - PRIME_P : x;
}

inline u64 reduceModP(u128 x) {
    u128 y = (x & PRIME_P) + (x >> 61);
    u64 z = u64(y & PRIME_P) + u64(y >> 61);
    return canonicalModP((z & PRIME_P) + (z >> 61));
}

inline u64 fromSignedModP(i128 x) {
    if (x >= 0)
        return reduceModP(u128(x));
    u128 mag = u128(-(x + 1)) + 1;
    u64 r = reduceModP(mag);
    return r == 0 ? 0 : PRIME_P - r;
}

inline u64 mulFp(u64 a, u64 b) {
    return reduceModP(u128(a) * u128(b));
}

inline u64 addFp(u64 a, u64 b) {
    return canonicalModP(a + b);
}

inline u64 subFp(u64 a, u64 b) {
    return canonicalModP(a + PRIME_P - b);
}

inline u64 powFp(u64 base, u64 exp) {
    u64 res = 1;
    while (exp > 0) {
        if (exp & 1)
            res = mulFp(res, base);
        base = mulFp(base, base);
        exp >>= 1;
    }
    return res;
}

inline u64 invFp(u64 a) {
    require(a != 0, "Fp division by zero");
    return powFp(a, PRIME_P - 2);
}

struct Fp3 {
    u64 a = 0, b = 0, c = 0;
    bool valid() const { return a < PRIME_P && b < PRIME_P && c < PRIME_P; }
    bool isZero() const { return a == 0 && b == 0 && c == 0; }
    static Fp3 zero() { return {0, 0, 0}; }
    static Fp3 one() { return {1, 0, 0}; }
    static Fp3 fromSigned(i128 v) { return {fromSignedModP(v), 0, 0}; }
    static Fp3 fromU64(u64 v) { return {reduceModP(v), 0, 0}; }
    bool operator==(const Fp3 &) const = default;

    Fp3 operator+(Fp3 y) const { return {addFp(a, y.a), addFp(b, y.b), addFp(c, y.c)}; }
    Fp3 operator-(Fp3 y) const { return {subFp(a, y.a), subFp(b, y.b), subFp(c, y.c)}; }
    Fp3 operator-() const { return zero() - *this; }
    Fp3 operator*(Fp3 y) const {
        u128 u = a, v = b, w = c;
        return {
            reduceModP(u * y.a + 5 * (v * y.c + w * y.b)),
            reduceModP(u * y.b + v * y.a + 5 * w * y.c),
            reduceModP(u * y.c + v * y.b + w * y.a),
        };
    }
    Fp3 scaleInt(int k) const {
        if (k == 0)
            return zero();
        Fp3 x = *this;
        if (k < 0) {
            x = -x;
            k = -k;
        }
        if (k == 1)
            return x;
        if (k == 2)
            return x + x;
        if (k == 4) {
            Fp3 y = x + x;
            return y + y;
        }
        return x * Fp3{u64(k), 0, 0};
    }
    // Exact cubic extension inverse via adjugate / norm in F_p[u]/(u^3 - 5) (Spliff/Field.lean)!
    Fp3 inv() const {
        require(!isZero(), "Fp3 inverse of zero");
        u64 A = subFp(mulFp(a, a), mulFp(5, mulFp(b, c)));
        u64 B = subFp(mulFp(5, mulFp(c, c)), mulFp(a, b));
        u64 C = subFp(mulFp(b, b), mulFp(a, c));
        u64 norm = addFp(mulFp(a, A), mulFp(5, addFp(mulFp(c, B), mulFp(b, C))));
        u64 invN = invFp(norm);
        return {mulFp(A, invN), mulFp(B, invN), mulFp(C, invN)};
    }
};
static_assert(sizeof(Fp3) == 24);

struct DotFp3 {
    i128 a = 0, b = 0, c = 0;
    void add(Fp3 f, i64 w) {
        if (!w)
            return;
        a += i128(f.a) * w;
        b += i128(f.b) * w;
        c += i128(f.c) * w;
    }
    Fp3 finish() const { return {fromSignedModP(a), fromSignedModP(b), fromSignedModP(c)}; }
};

struct QuadRound {
    Fp3 at0{}, at1{}, quad{};
    bool valid() const { return at0.valid() && at1.valid() && quad.valid(); }
    Fp3 eval(Fp3 r) const { return at0 + r * (at1 - at0 + (r - Fp3::one()) * quad); }
};
static_assert(sizeof(QuadRound) == 72);

struct Sample {
    Hash h;
    u64 buf[128]{};
    int idx = 128;
    u64 seek = 0;
    explicit Sample(const Hash &src) : h(src) {}
    u64 limbFp() {
        for (;;) {
            if (idx == 128) {
                h.get(buf, sizeof(buf), seek);
                seek += sizeof(buf);
                idx = 0;
            }
            u64 x = buf[idx++] & PRIME_P;
            if (x != PRIME_P)
                return x;
        }
    }
    Fp3 field() { return {limbFp(), limbFp(), limbFp()}; }

    // Unbiased rejection sampling in [-bound, bound] (bound <= 127)
    void sampleSmallMatrix(i8 *dst, size_t count, int bound) {
        u8 raw[512];
        size_t pos = sizeof(raw);
        const int span = 2 * bound + 1;
        const int limit = (256 / span) * span;
        for (size_t i = 0; i < count; i++) {
            u8 b;
            do {
                if (pos == sizeof(raw)) {
                    h.get(raw, sizeof(raw), seek);
                    seek += sizeof(raw);
                    pos = 0;
                }
                b = raw[pos++];
            } while (int(b) >= limit);
            dst[i] = i8((int(b) % span) - bound);
        }
    }
};

inline vector<Fp3> buildEqTable(const Fp3 *r, int bits) {
    vector<Fp3> w(size_t(1) << bits);
    w[0] = Fp3::one();
    for (int k = 0; k < bits; k++) {
        size_t half = size_t(1) << k;
        Fp3 rk = r[k];
        for (size_t i = 0; i < half; i++) {
            Fp3 t = w[i] * rk;
            w[i + half] = t;
            w[i] = w[i] - t;
        }
    }
    return w;
}

struct ReceiptIo {
    FILE *f = nullptr;
    bool writing = false;
    u64 totalBytes = 0;
    ReceiptIo(const char *path, bool writeMode)
        : f(fopen(path, writeMode ? "wb" : "rb")), writing(writeMode) {
        require(f != nullptr, string("failed to open proof file: ") + path);
    }
    ~ReceiptIo() {
        if (f)
            fclose(f);
    }
    void bytes(void *p, size_t n) {
        if (!n)
            return;
        size_t got = writing ? fwrite(p, 1, n, f) : fread(p, 1, n, f);
        require(got == n, "proof I/O truncated");
        totalBytes += n;
    }
    template <class U> void val(U &v) { bytes(&v, sizeof(U)); }
    void finish() {
        if (writing) {
            require(fflush(f) == 0 &&
#ifdef _WIN32
                    _commit(fileno(f)) == 0,
#else
                    fsync(fileno(f)) == 0,
#endif
                    "proof fsync failed");
        } else {
            require(fgetc(f) == EOF && !ferror(f), "proof trailing bytes rejected");
        }
    }
};

} // namespace zkevm
