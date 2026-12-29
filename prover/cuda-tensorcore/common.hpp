#pragma once
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <fstream>
#include <numeric>
#include <limits>
#include <omp.h>
#include <array>
#include <vector>

#include <algorithm>
#include <string>
#include <map>
#include <chrono>
#include <memory>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../../third_party/blake3/blake3.h"
#include "../../prover/wire_domains.h"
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
#ifndef SPLIFF_CUDA_RANK
#define SPLIFF_CUDA_RANK 7
#endif
constexpr int Rank = SPLIFF_CUDA_RANK;
static_assert(Rank == 7 || Rank == 8);
constexpr int PrimeWidth = Rank * 256, CommitWidth = 2 * PrimeWidth;
#define CHECK(x)                                                                                        \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                            \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)

template <class U> void par(int n, U fn) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        fn(i);
}
template <class U> struct Shared {
    std::unique_ptr<U[]> mem;
    U *p;
    size_t n;
    explicit Shared(size_t n) : mem(new U[n]), p(mem.get()), n(n) {}
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
};
constexpr int L = 16384, AROWS = 1536;
enum Kind { SHA16, SHA64, BLAKE, SIMON };
inline unsigned rev8(unsigned x) {
    x = ((x & 0x55) << 1) | ((x & 0xaa) >> 1);
    x = ((x & 0x33) << 2) | ((x & 0xcc) >> 2);
    return ((x & 15) << 4) | (x >> 4);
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

static Hash plainKey() {
    return Hash(PC_WIRE_PREFIX "/plain/full/s8/v1");
}
extern "C" void blake3_compress_in_place(uint32_t cv[8], const uint8_t *, uint8_t, uint64_t, uint8_t);
