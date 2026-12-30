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
#include <utility>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../../../third_party/blake3/blake3.h"

#include <cmath>
#include <stdexcept>
#include <openssl/rand.h>
#include <openssl/sha.h>
#include "../../../prover/wire_domains.h"

enum Kind {SHA16, SHA64, SIMON, BLAKE};
extern "C" void blake3_compress_in_place(uint32_t cv[8], const uint8_t *, uint8_t, uint64_t, uint8_t);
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
#ifdef ARITY
constexpr int K=ARITY, T=K==256?18:19, Rank=K<=256?7:8;
#else
constexpr int K=256, T=18, Rank=4; // original full-height wire
#endif
static_assert(K==256 || K==1024);
constexpr int H=65536, L=256, R=256, Row=Rank*256, CW=2*Row, Zmax=127*K;
constexpr u64 B_proj_sq=1296ull*H;
using Folded=std::conditional_t<K==256, i16, i32>;
using Digest=array<u8,32>;
static void require(bool b, const char *what) { if(!b) throw std::runtime_error(what); }
static void stamp() {
    std::ifstream in("/proc/loadavg");
    string line;
    if (std::getline(in, line)) printf("LOAD,%s\n", line.c_str());
}
constexpr u32 P[] = {2147483137, 2147478017};
#define CHECK(x)                                                                                        \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                            \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)
template <class F> void par(int n, F fn) {
    if (omp_in_parallel()) {
        for (int i = 0; i < n; ++i)
            fn(i);
        return;
    }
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
    explicit Shared(size_t n) : p(nullptr), n(n) { CHECK(n<=SIZE_MAX/sizeof(U)); if(n) CHECK(!posix_memalign((void **)&p, 64, size())); }
    // A mapped Vulkan region outlives its trace view.
    Shared(U* mapped,size_t count):p(mapped),n(count),owned(false){CHECK(p && count<=SIZE_MAX/sizeof(U));}
    ~Shared() { if(owned)free(p); }
private:
    bool owned=true;
public:
    Shared(const Shared &) = delete;
    Shared &operator=(const Shared &) = delete;
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
};
static_assert(std::endian::native == std::endian::little);
// The raw v1 and v2 layouts have identical dimensions even though the
// transcript changed. Pin the public wire separately from the selected backend.
namespace RawWire {
constexpr int K = 256, T = 18;
constexpr size_t bytes(size_t height,size_t rounds){
    return 4*(2048*K+2*K*K)+height*T*2+72*rounds+48;
}
}
#ifndef ARITY
static_assert(K==RawWire::K && T==RawWire::T);
#endif
