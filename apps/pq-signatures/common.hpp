#pragma once
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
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

constexpr u32 P[2] = {2147483137u, 2147478017u};
constexpr int PROJ_ROWS = 256;

#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x)) {                                                            \
            fprintf(stderr, "CHECK FAILED: %s at %s:%d\n", #x, __FILE__,       \
                    __LINE__);                                                 \
            abort();                                                           \
        }                                                                      \
    } while (0)

static inline void checkLock() {
    const char *s = getenv("BENCH_LOCK_FD");
    CHECK(s != nullptr);
    int fd = atoi(s);
    struct stat a{}, b{};
    CHECK(fstat(fd, &a) == 0 && stat("../../.benchmark.lock", &b) == 0 &&
          a.st_dev == b.st_dev && a.st_ino == b.st_ino);
    CHECK(flock(fd, LOCK_EX | LOCK_NB) == 0);
}

template <class Fn> static inline void par(int n, Fn fn) {
    if (n <= 0)
        return;
    if (n == 1) {
        fn(0);
        return;
    }
    dispatch_apply_f(
        size_t(n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn,
        [](void *p, size_t i) { (*static_cast<Fn *>(p))(int(i)); });
}

static inline double ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static inline double currentRssGiB() {
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info,
                  &count) == KERN_SUCCESS) {
        return double(info.resident_size) / double(1ull << 30);
    }
    return 0.0;
}

static inline double peakRssGiB() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return double(ru.ru_maxrss) / double(1ull << 30);
    }
    return 0.0;
}

struct Hash {
    blake3_hasher h;
    explicit Hash(const char *domain) {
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
        par(int((n + step - 1) / step), [&](int i) {
            size_t j = size_t(i) * step;
            get((u8 *)dst + j, std::min(step, n - j), j);
        });
    }
    array<u8, 32> digest() const {
        array<u8, 32> d;
        get(d.data(), 32);
        return d;
    }
};

struct ProfileCfg {
    int K;     // Number of witness columns (64 or 256)
    int kappa; // Module-SIS rank over d=256 rings (4 or 5)
    int T;     // INT8 folded columns (17 for K=64, 18 for K=256)
    int commitWordsPerCol() const { return 2 * kappa * 256; }
};

using Buf = id<MTLBuffer>;
using Pipe = id<MTLComputePipelineState>;

static id<MTLDevice> gpu = nil;
static id<MTLCommandQueue> queue = nil;
static std::map<std::tuple<int, int, int>, id<MTLLibrary>> libCache;
static std::map<std::tuple<int, int, int, string>, Pipe> pipeCache;

static inline void metalInitDevice() {
    if (gpu)
        return;
    gpu = MTLCreateSystemDefaultDevice();
    CHECK(gpu && gpu.hasUnifiedMemory &&
          [gpu supportsFamily:MTLGPUFamilyMetal4]);
    queue = [gpu newCommandQueue];
    CHECK(queue != nil);
    printf("METAL_DEVICE name=\"%s\" unified=1 MSL=4.0\n",
           gpu.name.UTF8String);
}

static inline Pipe pipeline(const ProfileCfg &cfg, const char *name) {
    metalInitDevice();
    auto libKey = std::make_tuple(cfg.K, cfg.kappa, cfg.T);
    auto &lib = libCache[libKey];
    if (!lib) {
        NSError *e = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"kernels.metal"
                                                  encoding:NSUTF8StringEncoding
                                                     error:&e];
        CHECK(src != nil);
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.preprocessorMacros = @{
            @"K_COLS" : @(cfg.K),
            @"KAPPA" : @(cfg.kappa),
            @"TAU" : @(cfg.T),
        };
        lib = [gpu newLibraryWithSource:src options:opts error:&e];
        if (e && !lib)
            NSLog(@"Metal compile error: %@", e);
        CHECK(lib != nil);
    }
    auto pKey = std::make_tuple(cfg.K, cfg.kappa, cfg.T, string(name));
    auto &p = pipeCache[pKey];
    if (!p) {
        NSError *e = nil;
        id<MTLFunction> f =
            [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        CHECK(f != nil);
        p = [gpu newComputePipelineStateWithFunction:f error:&e];
        if (!p)
            NSLog(@"Metal pipeline error (%s): %@", name, e);
        CHECK(p && p.threadExecutionWidth == 32);
    }
    return p;
}

template <class U> struct Shared {
    Buf b = nil;
    std::shared_ptr<U[]> host;
    U *p = nullptr;
    size_t n = 0;
    Shared() = default;
    explicit Shared(size_t count, bool useGpu = true) : n(count) {
        if (count == 0)
            return;
        if (!useGpu || !gpu) {
            host = std::make_shared_for_overwrite<U[]>(count);
            p = host.get();
            return;
        }
        b = [gpu newBufferWithLength:(count * sizeof(U))
                             options:MTLResourceStorageModeShared];
        CHECK(b != nil);
        p = (U *)b.contents;
    }
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
    operator Buf() const { return b; }
};

struct BufSlice {
    Buf b = nil;
    size_t offset = 0;
    BufSlice() = default;
    BufSlice(Buf buf, size_t off = 0) : b(buf), offset(off) {}
    template <class U>
    BufSlice(const Shared<U> &s, size_t byte_off = 0)
        : b(s.b), offset(byte_off) {}
};

struct Batch {
    const ProfileCfg &cfg;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    explicit Batch(const ProfileCfg &c)
        : cfg(c), cb([queue commandBuffer]),
          enc([cb computeCommandEncoder]) {}
    void run(const char *name, int x, int y, int z, int threads,
             std::initializer_list<BufSlice> bs, array<u32, 4> params = {}) {
        auto p = pipeline(cfg, name);
        CHECK(threads <= int(p.maxTotalThreadsPerThreadgroup));
        [enc setComputePipelineState:p];
        int i = 0;
        for (const auto &s : bs) {
            [enc setBuffer:s.b offset:s.offset atIndex:i];
            i++;
        }
        [enc setBytes:params.data() length:16 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(x, y, z)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void wait() {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error)
            NSLog(@"Metal command buffer error: %@", cb.error);
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
};
