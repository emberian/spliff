#pragma once
#include <spliff/zk_prover_verifier.hpp>
#include <span>
#include <stdexcept>
#ifdef __APPLE__
#include <CommonCrypto/CommonHMAC.h>
#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#endif
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>
#include "../../third_party/blake3/blake3.h"
#include "../../prover/wire_domains.h"

#ifdef __OBJC__
#define SPLIFF_AUTORELEASEPOOL @autoreleasepool
#else
#define SPLIFF_AUTORELEASEPOOL
#endif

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

constexpr int BLOCK_BITS = 65536;
constexpr int blockRank(int columns) {
    return columns <= 256 ? 7 : 8;
}
#define CHECK SPLIFF_CHECK
using spliff::Hash;
template <class U> using Shared = spliff::SharedBuf<U>;
template <class Fn> static inline void par(int n, Fn fn) {
    spliff::par_for(n, fn);
}
static inline double ms() {
    return spliff::now_ms();
}
static inline void require(bool ok, const char *error) {
    if (!ok)
        throw std::runtime_error(error);
}

static inline double peakRssGiB() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return double(ru.ru_maxrss) / double(1ull << 30);
#else
        return double(ru.ru_maxrss) / double(1ull << 20);
#endif
    }
    return 0.0;
}

struct ProfileCfg {
    int K;     // Number of witness columns (64 or 256)
    int kappa; // Module-SIS rank over d=256 rings (7 or 8)
    int T;     // INT8 folded columns (17 for K=64, 18 for K=256)
    bool operator==(const ProfileCfg &) const = default;
    int commitWordsPerBlock() const { return 2 * kappa * 256; }
};
