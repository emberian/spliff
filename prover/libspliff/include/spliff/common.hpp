#pragma once
#include <cstdint>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#else
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <wmmintrin.h>
#endif
using uint32x4_t = uint32_t __attribute__((vector_size(16)));
using uint8x16_t = uint8_t __attribute__((vector_size(16)));
using uint64x2_t = uint64_t __attribute__((vector_size(16)));
using int32x4_t = int32_t __attribute__((vector_size(16)));
inline uint32x4_t vdupq_n_u32(uint32_t v) { return uint32x4_t{v, v, v, v}; }
inline uint8x16_t vdupq_n_u8(uint8_t v) {
    return uint8x16_t{v, v, v, v, v, v, v, v, v, v, v, v, v, v, v, v};
}
inline int32x4_t vdupq_n_s32(int32_t v) { return int32x4_t{v, v, v, v}; }
inline uint32x4_t vld1q_u32(const uint32_t *p) {
    uint32x4_t r;
    __builtin_memcpy(&r, p, 16);
    return r;
}
inline void vst1q_u32(uint32_t *p, uint32x4_t v) { __builtin_memcpy(p, &v, 16); }
inline uint8x16_t vld1q_u8(const uint8_t *p) {
    uint8x16_t r;
    __builtin_memcpy(&r, p, 16);
    return r;
}
inline uint64x2_t vld1q_u64(const uint64_t *p) {
    uint64x2_t r;
    __builtin_memcpy(&r, p, 16);
    return r;
}
inline void vst1q_u64(uint64_t *p, uint64x2_t v) { __builtin_memcpy(p, &v, 16); }
inline uint64x2_t vreinterpretq_u64_u8(uint8x16_t v) {
    uint64x2_t r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
inline uint8x16_t vreinterpretq_u8_u64(uint64x2_t v) {
    uint8x16_t r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
inline uint8x16_t vreinterpretq_u8_u32(uint32x4_t v) {
    uint8x16_t r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
inline uint32x4_t vreinterpretq_u32_u8(uint8x16_t v) {
    uint32x4_t r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
inline uint32x4_t vreinterpretq_u32_u64(uint64x2_t v) {
    uint32x4_t r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
#define vshrq_n_u32(a, d) ((a) >> (d))
#define vshlq_n_u32(a, d) ((a) << (d))
#endif
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <condition_variable>
#include <functional>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#endif
#include <algorithm>
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_WIN32)
#include <immintrin.h>
#include <wmmintrin.h>
#endif
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef __APPLE__
#ifdef SPLIFF_HAS_ACCELERATE_LINK
#include <Accelerate/Accelerate.h>
#else
#include <dlfcn.h>
#endif
#endif
#include "../../../../third_party/blake3/blake3.h"
#include "../../../wire_domains.h"

namespace spliff {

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

constexpr u32 P_B4[2] = {2147483137u, 2147478017u}; // Both = 1 (mod 512), prime
constexpr u64 PRIME61 = (1ULL << 61) - 1ULL;        // Mersenne-61 prime

#define SPLIFF_CHECK(x)                                                                                 \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "[libspliff] Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline int default_max_threads() {
    if (const char *s = getenv("SPLIFF_THREADS")) {
        int v = atoi(s);
        if (v >= 1) return std::min(v, 128);
    }
    if (const char *s = getenv("OMP_NUM_THREADS")) {
        int v = atoi(s);
        if (v >= 1) return std::min(v, 128);
    }
#ifdef __APPLE__
    return 12;
#else
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        int cnt = CPU_COUNT(&cpuset);
        if (cnt >= 1) return std::clamp(cnt, 1, 64);
    }
    unsigned hc = std::thread::hardware_concurrency();
    return hc ? std::clamp<int>(int(hc), 1, 64) : 12;
#endif
}

inline int g_max_threads = default_max_threads();
inline thread_local size_t parallel_worker = 0;

#ifndef __APPLE__
#ifdef __GLIBC__
inline const bool g_glibc_low_ram_init = [] {
    ::mallopt(M_ARENA_MAX, 2);
    ::mallopt(M_MMAP_THRESHOLD, 131072);
    return true;
}();
#endif

inline thread_local bool g_in_par_for = false;

struct LinuxThreadPool {
    std::mutex call_mtx;
    vector<pthread_t> threads;
    const std::function<void(size_t)> *cur_fn = nullptr;
    int active_workers = 0;
    alignas(64) std::atomic<int> remaining{0};
    alignas(64) std::atomic<u64> gen{0};
    std::atomic<bool> stop{false};

    struct WorkerArg {
        LinuxThreadPool *pool;
        size_t wid;
    };
    vector<std::unique_ptr<WorkerArg>> args;

    static void *worker_entry(void * raw) {
        auto *arg = static_cast<WorkerArg *>(raw);
        LinuxThreadPool *self = arg->pool;
        const size_t wid = arg->wid;
        u64 seen = 0;
        for (;;) {
            u64 g = self->gen.load(std::memory_order_acquire);
            while (g == seen) {
                if (self->stop.load(std::memory_order_acquire)) return nullptr;
                self->gen.wait(seen, std::memory_order_acquire);
                if (self->stop.load(std::memory_order_acquire)) return nullptr;
                g = self->gen.load(std::memory_order_acquire);
            }
            if (self->stop.load(std::memory_order_acquire)) return nullptr;
            seen = g;
            if (int(wid) < self->active_workers) {
                const auto *fn_local = self->cur_fn;
                size_t prev_w = parallel_worker;
                bool prev_in = g_in_par_for;
                parallel_worker = wid;
                g_in_par_for = true;
                (*fn_local)(wid);
                g_in_par_for = prev_in;
                parallel_worker = prev_w;
                if (self->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
                    self->remaining.notify_one();
            }
        }
    }

    explicit LinuxThreadPool(int n_threads) {
        int n_bg = std::max(0, n_threads - 1);
        threads.resize(n_bg);
        args.reserve(n_bg);
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 512 * 1024);
        for (int i = 0; i < n_bg; ++i) {
            args.push_back(std::make_unique<WorkerArg>(WorkerArg{this, size_t(i + 1)}));
            SPLIFF_CHECK(pthread_create(&threads[i], &attr, &LinuxThreadPool::worker_entry, args.back().get()) == 0);
        }
        pthread_attr_destroy(&attr);
    }
    ~LinuxThreadPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_acq_rel);
        gen.notify_all();
        for (pthread_t t : threads)
            pthread_join(t, nullptr);
    }
    void run(int workers, const std::function<void(size_t)> &fn) {
        std::lock_guard<std::mutex> call_lk(call_mtx);
        int bg = std::min(workers - 1, int(threads.size()));
        if (bg > 0) {
            cur_fn = &fn;
            active_workers = bg + 1;
            remaining.store(bg, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
            gen.notify_all();
        }
        {
            size_t prev_w = parallel_worker;
            bool prev_in = g_in_par_for;
            parallel_worker = 0;
            g_in_par_for = true;
            fn(0);
            g_in_par_for = prev_in;
            parallel_worker = prev_w;
        }
        if (bg > 0) {
            int rem = remaining.load(std::memory_order_acquire);
            while (rem != 0) {
                remaining.wait(rem, std::memory_order_acquire);
                rem = remaining.load(std::memory_order_acquire);
            }
            cur_fn = nullptr;
        }
    }
};

inline LinuxThreadPool &linux_pool() {
    static LinuxThreadPool pool(std::max(1, g_max_threads));
    return pool;
}
#endif

template <class Fn> inline void par_for(int n, Fn fn) {
    if (n <= 0)
        return;
    int workers = std::min(n, g_max_threads);
#ifndef __APPLE__
    if (g_in_par_for)
        workers = 1;
#endif
    if (workers <= 1) {
        for (int i = 0; i < n; ++i)
            fn(i);
        return;
    }
    std::atomic<int> next{0};
    int step = std::max(1, n / 256);
    auto work = [&] {
        for (;;) {
            int i = next.fetch_add(step, std::memory_order_relaxed);
            if (i >= n)
                break;
            int end = std::min(n, i + step);
            for (; i < end; ++i)
                fn(i);
        }
    };
#ifdef __APPLE__
    dispatch_apply_f(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &work,
                     [](void *p, size_t id) {
                         size_t prev = parallel_worker;
                         parallel_worker = id;
                         (*static_cast<decltype(work) *>(p))();
                         parallel_worker = prev;
                     });
#else
    std::function<void(size_t)> wrapped = [&](size_t) { work(); };
    linux_pool().run(workers, wrapped);
#endif
}

inline void verify_bench_lock_if_set() {
    const char *s = getenv("BENCH_LOCK_FD");
    if (!s)
        return;
    int fd = atoi(s);
    struct stat a{};
    SPLIFF_CHECK(fstat(fd, &a) == 0 && flock(fd, LOCK_EX | LOCK_NB) == 0);
}

// ============================================================================
// Framed BLAKE3 Hash / XOF (P1-4 fix: 64-bit size_t offsets everywhere!)
// ============================================================================
struct Hash {
    blake3_hasher h;
    explicit Hash(const char *domain) {
        blake3_hasher_init(&h);
        bytes(domain, strlen(domain) + 1);
    }
    void bytes(const void *p, size_t n) { blake3_hasher_update(&h, p, n); }
    template <class U> void put(const U &x) {
        static_assert(std::is_trivially_copyable_v<U>);
        bytes(&x, sizeof(x));
    }
    void get(void *p, size_t n, u64 seek = 0) const {
        blake3_hasher_finalize_seek(&h, seek, static_cast<u8 *>(p), n);
    }
    array<u8, 32> digest() const {
        array<u8, 32> d;
        get(d.data(), 32, 0);
        return d;
    }
};

inline void bind_blob(Hash &h, const void *ptr, size_t n) {
    constexpr size_t chunk = 65536;
    size_t num_parts = (n + chunk - 1) / chunk;
    vector<array<u8, 32>> parts(num_parts);
    par_for(int(num_parts), [&](int i) {
        Hash b(PC_WIRE_PREFIX "/blob/v2");
        u64 idx64 = u64(i);
        b.put(idx64);
        size_t off = size_t(i) * chunk;
        b.bytes(static_cast<const u8 *>(ptr) + off, std::min(n - off, chunk));
        parts[i] = b.digest();
    });
    u64 len64 = u64(n);
    h.put(len64);
    if (!parts.empty())
        h.bytes(parts.data(), parts.size() * 32);
}

inline array<u8, 32> blake3_raw_digest(const void *ptr, size_t n) {
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, ptr, n);
    array<u8, 32> out;
    blake3_hasher_finalize(&h, out.data(), 32);
    return out;
}

// ============================================================================
// FIPS 180-4 SHA-256 ONLY for Pinning the Raw `.cone` Descriptor File Digest
// (Fable Round 2 §4.6 #7: absorb SHA-256 of `.cone` bytes into Fiat-Shamir!)
// ============================================================================
inline array<u8, 32> sha256_file_bytes(const u8 *msg, size_t len) {
    static constexpr u32 K256[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    u32 st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t bit_len = len * 8;
    size_t pad_len = ((len + 9 + 63) / 64) * 64;
    vector<u8> buf(pad_len, 0);
    if (len)
        memcpy(buf.data(), msg, len);
    buf[len] = 0x80;
    for (int i = 0; i < 8; ++i)
        buf[pad_len - 1 - i] = u8((bit_len >> (8 * i)) & 0xff);
    for (size_t off = 0; off < pad_len; off += 64) {
        u32 w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (u32(buf[off + 4 * i]) << 24) | (u32(buf[off + 4 * i + 1]) << 16) |
                   (u32(buf[off + 4 * i + 2]) << 8) | u32(buf[off + 4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            u32 s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            u32 s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        u32 a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; ++i) {
            u32 S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            u32 ch = (e & f) ^ (~e & g);
            u32 t1 = h + S1 + ch + K256[i] + w[i];
            u32 S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            u32 maj = (a & b) ^ (a & c) ^ (b & c);
            u32 t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
    array<u8, 32> out;
    for (int i = 0; i < 8; ++i) {
        out[4 * i + 0] = u8(st[i] >> 24);
        out[4 * i + 1] = u8(st[i] >> 16);
        out[4 * i + 2] = u8(st[i] >> 8);
        out[4 * i + 3] = u8(st[i]);
    }
    return out;
}

// ============================================================================
// Hardware AES-CTR Deterministic Matrix Streamer (ARMv8 Crypto & x86_64 AES-NI, bit-exact!)
// ============================================================================
struct AesCtr128 {
#if defined(__aarch64__) || defined(_M_ARM64)
    array<uint8x16_t, 11> rk;
    explicit AesCtr128(const array<u8, 32> &seed) {
        Hash h(PC_WIRE_PREFIX "/aes_rk/v2");
        h.bytes(seed.data(), 32);
        u8 raw[176];
        h.get(raw, sizeof(raw), 0);
        for (int i = 0; i < 11; ++i)
            rk[i] = vld1q_u8(raw + 16 * i);
    }
    inline void blocks4(u64 ctr, u64 dom, uint8x16_t &b0, uint8x16_t &b1, uint8x16_t &b2,
                        uint8x16_t &b3) const {
        u64 p0[2] = {ctr + 0, dom}, p1[2] = {ctr + 1, dom}, p2[2] = {ctr + 2, dom},
            p3[2] = {ctr + 3, dom};
        b0 = vreinterpretq_u8_u64(vld1q_u64(p0));
        b1 = vreinterpretq_u8_u64(vld1q_u64(p1));
        b2 = vreinterpretq_u8_u64(vld1q_u64(p2));
        b3 = vreinterpretq_u8_u64(vld1q_u64(p3));
#pragma clang loop unroll(full)
        for (int r = 0; r < 9; ++r) {
            b0 = vaesmcq_u8(vaeseq_u8(b0, rk[r]));
            b1 = vaesmcq_u8(vaeseq_u8(b1, rk[r]));
            b2 = vaesmcq_u8(vaeseq_u8(b2, rk[r]));
            b3 = vaesmcq_u8(vaeseq_u8(b3, rk[r]));
        }
        b0 = veorq_u8(vaeseq_u8(b0, rk[9]), rk[10]);
        b1 = veorq_u8(vaeseq_u8(b1, rk[9]), rk[10]);
        b2 = veorq_u8(vaeseq_u8(b2, rk[9]), rk[10]);
        b3 = veorq_u8(vaeseq_u8(b3, rk[9]), rk[10]);
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AES__)
    __m128i rk[11];
    explicit AesCtr128(const array<u8, 32> &seed) {
        Hash h(PC_WIRE_PREFIX "/aes_rk/v2");
        h.bytes(seed.data(), 32);
        u8 raw[176];
        h.get(raw, sizeof(raw), 0);
        for (int i = 0; i < 11; ++i)
            rk[i] = _mm_loadu_si128(reinterpret_cast<const __m128i *>(raw + 16 * i));
    }
    inline void blocks4(u64 ctr, u64 dom, uint8x16_t &b0, uint8x16_t &b1, uint8x16_t &b2,
                        uint8x16_t &b3) const {
        __m128i x0 = _mm_xor_si128(_mm_set_epi64x(i64(dom), i64(ctr + 0)), rk[0]);
        __m128i x1 = _mm_xor_si128(_mm_set_epi64x(i64(dom), i64(ctr + 1)), rk[0]);
        __m128i x2 = _mm_xor_si128(_mm_set_epi64x(i64(dom), i64(ctr + 2)), rk[0]);
        __m128i x3 = _mm_xor_si128(_mm_set_epi64x(i64(dom), i64(ctr + 3)), rk[0]);
        for (int r = 1; r < 10; ++r) {
            x0 = _mm_aesenc_si128(x0, rk[r]);
            x1 = _mm_aesenc_si128(x1, rk[r]);
            x2 = _mm_aesenc_si128(x2, rk[r]);
            x3 = _mm_aesenc_si128(x3, rk[r]);
        }
        x0 = _mm_aesenclast_si128(x0, rk[10]);
        x1 = _mm_aesenclast_si128(x1, rk[10]);
        x2 = _mm_aesenclast_si128(x2, rk[10]);
        x3 = _mm_aesenclast_si128(x3, rk[10]);
        __builtin_memcpy(&b0, &x0, 16);
        __builtin_memcpy(&b1, &x1, 16);
        __builtin_memcpy(&b2, &x2, 16);
        __builtin_memcpy(&b3, &x3, 16);
    }
#else
#error "Hardware AES (ARMv8 Crypto or x86_64 -maes) is required"
#endif
};

// ============================================================================
// Extension Field F_{p^3} = F_p[X]/(X^3 - 5), p = 2^61 - 1
// Fixes BOTH [P0-3] (`fromSigned` silent +64 underflow) AND [P1-2] (`times(int)`)!
// ============================================================================
inline u64 fp61_canonical(u64 x) { return x >= PRIME61 ? x - PRIME61 : x; }

inline u64 fp61_reduce(u128 x) {
    u128 y = (x & PRIME61) + (x >> 61);
    u64 z = u64(y & PRIME61) + u64(y >> 61);
    return fp61_canonical((z & PRIME61) + (z >> 61));
}

inline u64 fp61_from_signed(i128 x) {
    if (x >= 0)
        return fp61_reduce(u128(x));
    u64 r = fp61_reduce(u128(-(x + 1)) + 1ULL);
    return r == 0 ? 0 : PRIME61 - r;
}

struct Fp3 {
    u64 a = 0, b = 0, c = 0;
    constexpr bool valid() const { return a < PRIME61 && b < PRIME61 && c < PRIME61; }
    static Fp3 zero() { return {0, 0, 0}; }
    static Fp3 one() { return {1, 0, 0}; }
    static Fp3 from(i64 v) { return {fp61_from_signed(i128(v)), 0, 0}; }
    static Fp3 from_i128(i128 v) { return {fp61_from_signed(v), 0, 0}; }
    bool operator==(const Fp3 &) const = default;

    Fp3 operator+(Fp3 y) const {
        return {fp61_canonical(a + y.a), fp61_canonical(b + y.b), fp61_canonical(c + y.c)};
    }
    Fp3 operator-(Fp3 y) const {
        return {fp61_canonical(a + PRIME61 - y.a), fp61_canonical(b + PRIME61 - y.b),
                fp61_canonical(c + PRIME61 - y.c)};
    }
    Fp3 operator*(Fp3 y) const {
        u128 u = a, v = b, w = c;
        return {fp61_reduce(u * y.a + 5 * (v * y.c + w * y.b)),
                fp61_reduce(u * y.b + v * y.a + 5 * w * y.c),
                fp61_reduce(u * y.c + v * y.b + w * y.a)};
    }
    Fp3 times(i64 k) const {
        if (k == 0)
            return zero();
        Fp3 x = *this;
        u64 mag;
        if (k < 0) {
            x = zero() - x;
            mag = u64(-(i128(k)));
        } else {
            mag = u64(k);
        }
        if (mag == 1)
            return x;
        if (mag == 2)
            return x + x;
        if (mag == 3)
            return x + x + x;
        if (mag == 4) {
            Fp3 d = x + x;
            return d + d;
        }
        u64 s = fp61_reduce(u128(mag));
        return {fp61_reduce(u128(x.a) * s), fp61_reduce(u128(x.b) * s), fp61_reduce(u128(x.c) * s)};
    }
};
static_assert(sizeof(Fp3) == 24);

struct DotFp3 {
    u128 a = 0, b = 0, c = 0;
    int count = 0;
    inline void add(Fp3 f, i128 x) {
        u64 m = fp61_from_signed(x);
        a += u128(f.a) * m;
        b += u128(f.b) * m;
        c += u128(f.c) * m;
        if (++count == 32) {
            a = fp61_reduce(a);
            b = fp61_reduce(b);
            c = fp61_reduce(c);
            count = 0;
        }
    }
    inline Fp3 sum() const { return {fp61_reduce(a), fp61_reduce(b), fp61_reduce(c)}; }
};

struct PairFp3 {
    Fp3 x, y;
    PairFp3 operator+(PairFp3 p) const { return {x + p.x, y + p.y}; }
    PairFp3 operator-(PairFp3 p) const { return {x - p.x, y - p.y}; }
    PairFp3 operator*(Fp3 s) const { return {x * s, y * s}; }
    Fp3 prod() const { return x * y; }
    bool operator==(const PairFp3 &) const = default;
};
static_assert(sizeof(PairFp3) == 48);

struct RoundFp3 {
    Fp3 at0, at1, leading;
    Fp3 eval(Fp3 r) const { return at0 + r * (at1 - at0 + (r - Fp3::one()) * leading); }
    // Cubic evaluation when `(at0, at1, leading=at2, at3)` represent `(f(0), f(1), f(2), f(3))` (`arm_mode == 1` FastBool ZeroCheck!):
    Fp3 eval_cubic_pts(Fp3 r, Fp3 at3) const {
        // Newton forward differences at 0, 1, 2, 3 (`1/2` and `1/6` mod PRIME61!):
        constexpr u64 INV2 = (PRIME61 + 1ULL) / 2ULL;
        constexpr u64 INV6 = (5ULL * PRIME61 + 1ULL) / 6ULL; // PRIME61 is 1 mod 6.
        static_assert((6ULL * INV6) % PRIME61 == 1ULL);
        Fp3 d1 = at1 - at0;
        Fp3 d2 = leading - at1 - d1;
        Fp3 d3 = (at3 - leading) - (leading - at1) - d2;
        Fp3 c2 = {fp61_reduce(u128(d2.a) * INV2), fp61_reduce(u128(d2.b) * INV2), fp61_reduce(u128(d2.c) * INV2)};
        Fp3 c3 = {fp61_reduce(u128(d3.a) * INV6), fp61_reduce(u128(d3.b) * INV6), fp61_reduce(u128(d3.c) * INV6)};
        Fp3 rm1 = r - Fp3::one(), rm2 = r - Fp3::from(2);
        return at0 + r * (d1 + rm1 * (c2 + rm2 * c3));
    }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};
static_assert(sizeof(RoundFp3) == 72);

struct SampleFp3 {
    Hash h;
    u64 buf[128];
    int j = 128;
    u64 off = 0;
    explicit SampleFp3(const Hash &hash) : h(hash) {}
    u64 limb() {
        for (;;) {
            if (j == 128) {
                h.get(buf, sizeof(buf), off);
                j = 0;
                off += sizeof(buf);
            }
            u64 x = buf[j++] & PRIME61;
            if (x != PRIME61)
                return x;
        }
    }
    Fp3 field() { return {limb(), limb(), limb()}; }
};

inline vector<Fp3> build_eq_fp3(std::span<const Fp3> r) {
    SPLIFF_CHECK(r.size() <= 30);
    size_t n = 1ULL << r.size();
    vector<Fp3> w(n);
    w[0] = Fp3::one();
    for (size_t k = 0; k < r.size(); ++k) {
        size_t step = 1ULL << k;
        Fp3 rk = r[k];
        for (size_t i = 0; i < step; ++i) {
            Fp3 t = w[i] * rk;
            w[i + step] = t;
            w[i] = w[i] - t;
        }
    }
    return w;
}

// ============================================================================
// Outer 36-bit Crandall Prime Q36 = 2^36 - 303 & 8-Slot Extension K0 = F_{Q36^8}
// ============================================================================
constexpr u64 Q36 = (1ULL << 36) - 303ULL; // 68719476433ULL
constexpr u64 OMEGA36 = 56092626265ULL;

inline u64 q36_add(u64 a, u64 b) {
    u64 s = a + b;
    return s >= Q36 ? s - Q36 : s;
}
inline u64 q36_sub(u64 a, u64 b) { return a >= b ? a - b : (Q36 - b) + a; }

inline u64 q36_reduce(u128 x) {
    u128 y = (x & ((1ULL << 36) - 1ULL)) + (x >> 36) * 303ULL;
    u64 z = u64(y & ((1ULL << 36) - 1ULL)) + u64(y >> 36) * 303ULL;
    u64 w = (z & ((1ULL << 36) - 1ULL)) + (z >> 36) * 303ULL;
    return w >= Q36 ? w - Q36 : w;
}
inline u64 q36_mul(u64 a, u64 b) {
    // Canonical inputs give a 72-bit product. Two folds suffice.
    constexpr u64 mask = (1ULL << 36) - 1;
    u128 x = u128(a) * b;
    u64 y = (u64(x) & mask) + u64(x >> 36) * 303;
    u64 z = (y & mask) + (y >> 36) * 303;
    return z >= Q36 ? z - Q36 : z;
}

inline u64 q36_from_signed(i128 v) {
    if (v >= 0)
        return q36_reduce(u128(v));
    u64 r = q36_reduce(u128(-(v + 1)) + 1ULL);
    return r == 0 ? 0 : Q36 - r;
}

struct K0_36 {
    array<u64, 8> c = {};
    bool valid() const {
        for (u64 x : c)
            if (x >= Q36)
                return false;
        return true;
    }
    bool operator==(const K0_36 &) const = default;
    static K0_36 zero() { return {}; }
    static K0_36 one() { return {{1, 0, 0, 0, 0, 0, 0, 0}}; }
    static K0_36 from_i64(i64 v) { return {{q36_from_signed(v), 0, 0, 0, 0, 0, 0, 0}}; }

    K0_36 operator+(const K0_36 &y) const {
        K0_36 r;
        for (int i = 0; i < 8; ++i)
            r.c[i] = q36_add(c[i], y.c[i]);
        return r;
    }
    K0_36 operator-(const K0_36 &y) const {
        K0_36 r;
        for (int i = 0; i < 8; ++i)
            r.c[i] = q36_sub(c[i], y.c[i]);
        return r;
    }
    K0_36 scale(u64 s) const {
        K0_36 r;
        for (int i = 0; i < 8; ++i)
            r.c[i] = q36_mul(c[i], s);
        return r;
    }
    K0_36 scale_signed(i64 v) const { return scale(q36_from_signed(v)); }

    K0_36 operator*(const K0_36 &y) const {
        u128 lo[8] = {}, hi[7] = {};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) {
                u128 prod = u128(c[i]) * u128(y.c[j]);
                if (i + j < 8)
                    lo[i + j] += prod;
                else
                    hi[i + j - 8] += prod;
            }
        K0_36 r;
        for (int k = 0; k < 7; ++k) {
            u64 h_red = q36_reduce(hi[k]);
            r.c[k] = q36_reduce(lo[k] + u128(OMEGA36) * u128(h_red));
        }
        r.c[7] = q36_reduce(lo[7]);
        return r;
    }
};

// Reduce a dot product only once. A coefficient receives at most
// eight products of 36-bit residues per term, including before folding.
struct K0Dot {
    u128 coeff[15]{};
    void add(const K0_36 &a, const K0_36 &b) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                coeff[i + j] += u128(a.c[i]) * b.c[j];
    }
    K0_36 sum() const {
        K0_36 r;
        for (int i = 0; i < 7; ++i)
            r.c[i] = q36_reduce(coeff[i] + u128(OMEGA36) * q36_reduce(coeff[i + 8]));
        r.c[7] = q36_reduce(coeff[7]);
        return r;
    }
};

struct RoundK0_36 {
    K0_36 at0, at1, leading;
    K0_36 eval(const K0_36 &r) const {
        return at0 + r * (at1 - at0 + (r - K0_36::one()) * leading);
    }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};

inline K0_36 sample_k0_36(const Hash &tr, const char *tag, u64 idx = 0) {
    Hash h(PC_WIRE_PREFIX "/k0_36/v2");
    h.bytes(tag, strlen(tag) + 1);
    h.put(tr.digest());
    h.put(idx);
    u64 buf[32];
    int pos = 32;
    u64 seek = 0;
    K0_36 out;
    for (int k = 0; k < 8; ++k) {
        for (;;) {
            if (pos == 32) {
                h.get(buf, sizeof(buf), seek);
                pos = 0;
                seek += sizeof(buf);
            }
            u64 v = buf[pos++] & ((1ULL << 36) - 1ULL);
            if (v < Q36) {
                out.c[k] = v;
                break;
            }
        }
    }
    return out;
}

inline vector<K0_36> build_eq_k0_36(std::span<const K0_36> r) {
    SPLIFF_CHECK(r.size() <= 28);
    size_t n = 1ULL << r.size();
    vector<K0_36> w(n);
    w[0] = K0_36::one();
    for (size_t k = 0; k < r.size(); ++k) {
        size_t step = 1ULL << k;
        const K0_36 &rk = r[k];
        for (size_t i = 0; i < step; ++i) {
            K0_36 t = w[i] * rk;
            w[i + step] = t;
            w[i] = w[i] - t;
        }
    }
    return w;
}

struct Ring36 {
    static constexpr int EXP[8] = {1, 9, 5, 13, 3, 11, 7, 15};
    u64 w_pow[16];
    u64 lv1_root;
    u64 lv2_roots[2];
    u64 lv3_roots[4];
    u64 dual_scale[8][8];

    Ring36() {
        w_pow[0] = 1;
        for (int k = 1; k < 16; ++k)
            w_pow[k] = q36_mul(w_pow[k - 1], OMEGA36);
        SPLIFF_CHECK(w_pow[8] == Q36 - 1);
        lv1_root = w_pow[4];
        lv2_roots[0] = w_pow[2];
        lv2_roots[1] = w_pow[6];
        lv3_roots[0] = w_pow[1];
        lv3_roots[1] = w_pow[5];
        lv3_roots[2] = w_pow[3];
        lv3_roots[3] = w_pow[7];
        // Combine the three inverse butterflies' 1/2 factors with
        // the inverse slot permutation and dual-basis rotation.
        u64 inv8 = 1;
        for (int i = 0; i < 3; ++i) inv8 = q36_mul(inv8, (Q36 + 1) / 2);
        for (int s = 0; s < 8; ++s)
            for (int j = 0; j < 8; ++j) {
                int exp = (j * EXP[s] + 7) / 8;
                dual_scale[s][j] = q36_mul(inv8, w_pow[(16 - exp) & 15]);
            }
    }

    inline void partial_ntt(u64 *a) const {
        for (int j = 0; j < 32; ++j) {
            u64 u = a[j], v = q36_mul(a[j + 32], lv1_root);
            a[j] = q36_add(u, v);
            a[j + 32] = q36_sub(u, v);
        }
        for (int b = 0; b < 2; ++b) {
            u64 r = lv2_roots[b];
            u64 *p = a + b * 32;
            for (int j = 0; j < 16; ++j) {
                u64 u = p[j], v = q36_mul(p[j + 16], r);
                p[j] = q36_add(u, v);
                p[j + 16] = q36_sub(u, v);
            }
        }
        for (int b = 0; b < 4; ++b) {
            u64 r = lv3_roots[b];
            u64 *p = a + b * 16;
            for (int j = 0; j < 8; ++j) {
                u64 u = p[j], v = q36_mul(p[j + 8], r);
                p[j] = q36_add(u, v);
                p[j + 8] = q36_sub(u, v);
            }
        }
    }

    inline void inv_partial_ntt(u64 *a) const {
        const u64 inv2 = (Q36 + 1ULL) >> 1;
        for (int b = 0; b < 4; ++b) {
            u64 r_inv = w_pow[16 - (b == 0 ? 1 : b == 1 ? 5 : b == 2 ? 3 : 7)];
            u64 *p = a + b * 16;
            for (int j = 0; j < 8; ++j) {
                u64 x = p[j], y = p[j + 8];
                p[j] = q36_mul(q36_add(x, y), inv2);
                p[j + 8] = q36_mul(q36_mul(q36_sub(x, y), inv2), r_inv);
            }
        }
        for (int b = 0; b < 2; ++b) {
            u64 r_inv = w_pow[16 - (b == 0 ? 2 : 6)];
            u64 *p = a + b * 32;
            for (int j = 0; j < 16; ++j) {
                u64 x = p[j], y = p[j + 16];
                p[j] = q36_mul(q36_add(x, y), inv2);
                p[j + 16] = q36_mul(q36_mul(q36_sub(x, y), inv2), r_inv);
            }
        }
        u64 r1_inv = w_pow[12];
        for (int j = 0; j < 32; ++j) {
            u64 x = a[j], y = a[j + 32];
            a[j] = q36_mul(q36_add(x, y), inv2);
            a[j + 32] = q36_mul(q36_mul(q36_sub(x, y), inv2), r1_inv);
        }
    }

    inline K0_36 slot_to_k0(int s, const u64 *slot8) const {
        int e = EXP[s];
        K0_36 out = {};
        for (int j = 0; j < 8; ++j) {
            int je = j * e;
            int deg = je & 7;
            int q = (je >> 3) & 15;
            out.c[deg] = q36_mul(slot8[j], w_pow[q]);
        }
        return out;
    }

    inline array<K0_36, 8> poly_to_slots_k0(const u64 *poly64) const {
        u64 tmp[64];
        std::copy_n(poly64, 64, tmp);
        partial_ntt(tmp);
        array<K0_36, 8> out;
        for (int s = 0; s < 8; ++s)
            out[s] = slot_to_k0(s, tmp + 8 * s);
        return out;
    }

    inline void k0_slots_to_poly(const array<K0_36, 8> &slots, u64 *out64) const {
        for (int s = 0; s < 8; ++s) {
            int e = EXP[s];
            for (int j = 0; j < 8; ++j) {
                int je = j * e;
                int deg = je & 7;
                int q = (je >> 3) & 15;
                u64 winv = (q == 0) ? 1ULL : w_pow[16 - q];
                out64[s * 8 + j] = q36_mul(slots[s].c[deg], winv);
            }
        }
        inv_partial_ntt(out64);
    }

    inline array<K0_36, 8> vec64_to_k0_dual(const u64 *v64) const {
        u64 g[64];
        std::copy_n(v64, 64, g);
        {
            u64 r_inv = w_pow[12];
            for (int j = 0; j < 32; ++j) {
                u64 u = g[j], v = q36_mul(g[j + 32], r_inv);
                g[j] = q36_add(u, v);
                g[j + 32] = q36_sub(u, v);
            }
        }
        for (int b = 0; b < 2; ++b) {
            u64 r_inv = w_pow[16 - (b == 0 ? 2 : 6)];
            u64 *p = g + b * 32;
            for (int j = 0; j < 16; ++j) {
                u64 u = p[j], v = q36_mul(p[j + 16], r_inv);
                p[j] = q36_add(u, v);
                p[j + 16] = q36_sub(u, v);
            }
        }
        for (int b = 0; b < 4; ++b) {
            u64 r_inv = w_pow[16 - (b == 0 ? 1 : b == 1 ? 5 : b == 2 ? 3 : 7)];
            u64 *p = g + b * 16;
            for (int j = 0; j < 8; ++j) {
                u64 u = p[j], v = q36_mul(p[j + 8], r_inv);
                p[j] = q36_add(u, v);
                p[j + 8] = q36_sub(u, v);
            }
        }
        array<K0_36, 8> alpha;
        for (int s = 0; s < 8; ++s)
            for (int j = 0; j < 8; ++j) {
                int deg = (8 - ((j * EXP[s]) & 7)) & 7;
                alpha[s].c[deg] = q36_mul(g[s * 8 + j], dual_scale[s][j]);
            }
        return alpha;
    }

    inline array<K0_36, 64> slot_weights_to_coeff64(const K0_36 *eq_slot) const {
        struct Basis {
            array<array<K0_36, 8>, 64> img;
            explicit Basis(const Ring36 &r) {
                for (int j = 0; j < 64; ++j) {
                    u64 ej[64] = {};
                    ej[j] = 1;
                    img[j] = r.vec64_to_k0_dual(ej);
                }
            }
        };
        static const Basis tbl(*this);
        array<K0_36, 64> out;
        for (int j = 0; j < 64; ++j) {
            K0_36 acc = K0_36::zero();
            for (int s = 0; s < 8; ++s)
                acc = acc + eq_slot[s] * tbl.img[j][s];
            out[j] = acc;
        }
        return out;
    }
};

inline const Ring36 &ring36() {
    static const Ring36 r;
    return r;
}

inline void negacyclic_mul64_i64(const i8 *c64, const i64 *d64, i64 *acc64) {
    for (int i = 0; i < 64; ++i) {
        i64 ci = c64[i];
        if (ci == 0)
            continue;
        for (int j = 0; j < 64 - i; ++j)
            acc64[i + j] += ci * d64[j];
        for (int j = 64 - i; j < 64; ++j)
            acc64[i + j - 64] -= ci * d64[j];
    }
}

inline array<i8, 64> sample_challenge_c64(const Hash &tr, const char *tag, int col_idx) {
    Hash h(PC_WIRE_PREFIX "/chal_c64/v2");
    h.bytes(tag, strlen(tag) + 1);
    h.put(tr.digest());
    h.put(col_idx);
    u32 rnd[128];
    h.get(rnd, sizeof(rnd), 0);
    int perm[64];
    for (int i = 0; i < 64; ++i)
        perm[i] = i;
    int rp = 0;
    for (int i = 63; i > 0; --i) {
        u32 m = i + 1;
        u32 lim = (0xffffffffu / m) * m;
        u32 r;
        do {
            SPLIFF_CHECK(rp < 128);
            r = rnd[rp++];
        } while (r >= lim);
        std::swap(perm[i], perm[r % m]);
    }
    u64 signs = (u64(rnd[126]) << 32) | u64(rnd[127]);
    array<i8, 64> c = {};
    for (int k = 0; k < 40; ++k) {
        int mag = (k < 31) ? 1 : (k < 39 ? 2 : 3);
        int sgn = ((signs >> k) & 1ULL) ? -1 : 1;
        c[perm[k]] = i8(sgn * mag);
    }
    return c;
}

// ============================================================================
// Bit-Exact Apple AMX (`cblas_sgemm`, IEEE-754 FP32 Exact 24-Bit Integer Mantissa
// `[-16,777,216, +16,777,216]`) + NEON Bit-to-FP32 Unpackers
// ============================================================================
inline constexpr bool has_apple_amx() {
#ifdef __APPLE__
    return true;
#else
    return false;
#endif
}

inline void amx_sgemm_row_major(bool trans_a, bool trans_b, int m, int n, int k, float alpha,
                                const float *a, int lda, const float *b, int ldb, float beta,
                                float *c, int ldc) {
#if defined(__APPLE__) && defined(SPLIFF_HAS_ACCELERATE_LINK)
    static_assert(int(CblasRowMajor) == 101 && int(CblasNoTrans) == 111 && int(CblasTrans) == 112);
    ::cblas_sgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                  trans_b ? CblasTrans : CblasNoTrans, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#elif defined(__APPLE__)
    using SgemmFn = void (*)(int, int, int, int, int, int, float, const float *, int,
                             const float *, int, float, float *, int);
    static const SgemmFn fn = []() -> SgemmFn {
        void *hdl = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                           RTLD_LAZY | RTLD_LOCAL);
        SPLIFF_CHECK(hdl != nullptr);
        auto f = reinterpret_cast<SgemmFn>(dlsym(hdl, "cblas_sgemm"));
        SPLIFF_CHECK(f != nullptr);
        return f;
    }();
    fn(101, trans_a ? 112 : 111, trans_b ? 112 : 111, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                float av = trans_a ? a[p * lda + i] : a[i * lda + p];
                float bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
                acc += av * bv;
            }
            c[i * ldc + j] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * c[i * ldc + j]);
        }
#endif
}

alignas(64) inline constexpr float BIT_NIBBLE_FP32[16][4] = {
    {0.f, 0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {1.f, 1.f, 0.f, 0.f},
    {0.f, 0.f, 1.f, 0.f}, {1.f, 0.f, 1.f, 0.f}, {0.f, 1.f, 1.f, 0.f}, {1.f, 1.f, 1.f, 0.f},
    {0.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 1.f}, {0.f, 1.f, 0.f, 1.f}, {1.f, 1.f, 0.f, 1.f},
    {0.f, 0.f, 1.f, 1.f}, {1.f, 0.f, 1.f, 1.f}, {0.f, 1.f, 1.f, 1.f}, {1.f, 1.f, 1.f, 1.f},
};

inline void unpack_bits_to_fp32_neon(const u32 *words, int n_words, float *dst) {
    const u8 *bytes = reinterpret_cast<const u8 *>(words);
    int n_bytes = n_words * 4;
    for (int i = 0; i < n_bytes; ++i) {
        u8 b = bytes[i];
#if defined(__aarch64__) || defined(_M_ARM64)
        vst1q_f32(dst + 8 * i + 0, vld1q_f32(BIT_NIBBLE_FP32[b & 0x0fu]));
        vst1q_f32(dst + 8 * i + 4, vld1q_f32(BIT_NIBBLE_FP32[b >> 4]));
#else
        std::memcpy(dst + 8 * i + 0, BIT_NIBBLE_FP32[b & 0x0fu], 16);
        std::memcpy(dst + 8 * i + 4, BIT_NIBBLE_FP32[b >> 4], 16);
#endif
    }
}

inline void unpack_bin1_to_fp32_neon(const u32 *x_words, const u32 *d_words, int n_words, float *dst) {
    const u8 *xb = reinterpret_cast<const u8 *>(x_words);
    const u8 *db = reinterpret_cast<const u8 *>(d_words);
    int n_bytes = n_words * 4;
    for (int i = 0; i < n_bytes; ++i) {
        u8 x = xb[i], d = db[i];
#if defined(__aarch64__) || defined(_M_ARM64)
        vst1q_f32(dst + 8 * i + 0,
                  vsubq_f32(vld1q_f32(BIT_NIBBLE_FP32[x & 0x0fu]), vld1q_f32(BIT_NIBBLE_FP32[d & 0x0fu])));
        vst1q_f32(dst + 8 * i + 4,
                  vsubq_f32(vld1q_f32(BIT_NIBBLE_FP32[x >> 4]), vld1q_f32(BIT_NIBBLE_FP32[d >> 4])));
#else
        const float *x0 = BIT_NIBBLE_FP32[x & 0x0fu], *d0 = BIT_NIBBLE_FP32[d & 0x0fu];
        const float *x1 = BIT_NIBBLE_FP32[x >> 4], *d1 = BIT_NIBBLE_FP32[d >> 4];
        for (int k = 0; k < 4; ++k) {
            dst[8 * i + k] = x0[k] - d0[k];
            dst[8 * i + 4 + k] = x1[k] - d1[k];
        }
#endif
    }
}

} // namespace spliff
