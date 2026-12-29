#pragma once
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <omp.h>
#include <fstream>
#include <sched.h>
#include <array>
#include <vector>
#include <bit>
#include <algorithm>
#include <string>
#include <map>
#include <chrono>
#include <memory>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../../../third_party/blake3/blake3.h"
#include "../../../prover/wire_domains.h"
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
constexpr int K = 256, T = 18;
constexpr u32 P[] = {2147483137, 2147478017};
#define CHECK(x)                                                                                        \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                            \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)
template <class F> void par(int n, F fn) {
#pragma omp parallel for schedule(dynamic, 1) if (n > 1 && omp_get_max_threads() > 1)
    for (int i = 0; i < n; i++)
        fn(i);
}
static unsigned rev8(unsigned i) {
    i = ((i & 85) << 1) | ((i & 170) >> 1);
    i = ((i & 51) << 2) | ((i & 204) >> 2);
    return ((i & 15) << 4) | (i >> 4);
}
static double ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
struct Hash {
    blake3_hasher h;
    Hash(const char *domain) {
        blake3_hasher_init(&h);
        bytes(domain, strlen(domain) + 1);
    }
    void bytes(const void *p, size_t n) { blake3_hasher_update(&h, p, n); }
    template <class U> void put(const U &x) { bytes(&x, sizeof(x)); }
    void get(void *p, size_t n, u64 seek = 0) const {
        blake3_hasher_finalize_seek(&h, seek, (u8 *)p, n);
    }
    void expand(void *dst, size_t n) const {
        constexpr size_t step = 65536;
        par((n + step - 1) / step, [&](int i) {
            size_t j = i * step;
            get((u8 *)dst + j, std::min(step, n - j), j);
        });
    }
    array<u8, 32> digest() const {
        array<u8, 32> d;
        get(d.data(), 32);
        return d;
    }
};
template <class U> struct Shared {
    U *p;
    size_t n;
    explicit Shared(size_t n) : n(n) { CHECK(!posix_memalign((void **)&p, 64, size())); }
    ~Shared() { free(p); }
    Shared(const Shared &) = delete;
    Shared &operator=(const Shared &) = delete;
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
};
static_assert(std::endian::native == std::endian::little);
