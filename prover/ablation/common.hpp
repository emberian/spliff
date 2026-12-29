#pragma once
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <array>
#include <vector>
#include <bit>
#include <algorithm>
#include <string>
#include <map>
#include <atomic>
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
#define CHECK(x)                                                                                        \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                            \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)
static void checkLock() {
    const char *s = getenv("BENCH_LOCK_FD");
    CHECK(s);
    int fd = atoi(s);
    struct stat a, b;
    CHECK(fstat(fd, &a) == 0 && stat("../../.benchmark.lock", &b) == 0 && a.st_dev == b.st_dev &&
          a.st_ino == b.st_ino);
    CHECK(flock(fd, LOCK_EX | LOCK_NB) == 0);
}
template <class F> void par(int n, F fn) {
    if (n <= 1) {
        if (n)
            fn(0);
        return;
    }
    // At most twelve concurrent GCD workers. Dynamic chunks balance P/E cores.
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
    dispatch_apply_f(std::min(n, 12), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &work,
                     [](void *p, size_t) { (*static_cast<decltype(work) *>(p))(); });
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
using Buf = id<MTLBuffer>;
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
using Pipe = id<MTLComputePipelineState>;
static std::map<string, Pipe> pipes;
static Pipe pipeline(const char *s) {
    auto &p = pipes[s];
    if (!p) {
        NSError *e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:s]];
        CHECK(f);
        p = [gpu newComputePipelineStateWithFunction:f error:&e];
        if (!p)
            NSLog(@"%@", e);
        CHECK(p && p.threadExecutionWidth == 32);
    }
    return p;
}
static void metalInit() {
    gpu = MTLCreateSystemDefaultDevice();
    CHECK(gpu && gpu.hasUnifiedMemory && [gpu supportsFamily:MTLGPUFamilyMetal4]);
    queue = [gpu newCommandQueue];
    NSError *e = nil;
    NSString *src =
        [NSString stringWithContentsOfFile:@"kernels.metal" encoding:NSUTF8StringEncoding error:&e];
    CHECK(src);
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    lib = [gpu newLibraryWithSource:src options:opts error:&e];
    if (e)
        NSLog(@"%@", e);
    CHECK(lib);
    printf("device=%s unified=1 MSL=4.0\n", gpu.name.UTF8String);
}
template <class U> struct Shared {
    Buf b = nil;
    std::shared_ptr<U[]> host;
    U *p;
    size_t n;
    explicit Shared(size_t n) : n(n) {
        if (!gpu) {
            host = std::make_shared_for_overwrite<U[]>(n);
            p = host.get();
            return;
        }
        b = [gpu newBufferWithLength:(n * sizeof(U)) options:MTLResourceStorageModeShared];
        CHECK(b);
        p = (U *)b.contents;
    }
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
    operator Buf() const { return b; }
};
struct Batch {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    void run(const char *name, int x, int y, int z, int threads, std::initializer_list<Buf> bs,
             array<u32, 4> params = {}) {
        auto p = pipeline(name);
        CHECK(threads <= int(p.maxTotalThreadsPerThreadgroup));
        [enc setComputePipelineState:p];
        int i = 0;
        for (auto b : bs) {
            [enc setBuffer:b offset:0 atIndex:i];
            i++;
        }
        [enc setBytes:params.data() length:16 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void wait() {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error)
            NSLog(@"%@", cb.error);
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
};
