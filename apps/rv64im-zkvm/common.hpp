#pragma once
#ifndef CHECK_ONLY
#import <Metal/Metal.h>
#endif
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
#include <stdexcept>
#include <memory>
#include <chrono>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../../third_party/blake3/blake3.h"
#include "../../prover/wire_domains.h"
#include "profile.hpp"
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
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            fprintf(stderr, "Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                                 \
            abort();                                                                                         \
        }                                                                                                    \
    } while (0)
[[maybe_unused]] static void checkLock() {
    const char *s = getenv("BENCH_LOCK_FD");
    if (!s) return;
    CHECK(s);
    int fd = atoi(s);
    struct stat a, b;
    CHECK(fstat(fd, &a) == 0 && stat("../../.benchmark.lock", &b) == 0 && a.st_dev == b.st_dev &&
          a.st_ino == b.st_ino);
    CHECK(flock(fd, LOCK_EX | LOCK_NB) == 0);
}
template <class F> void par(int n, F fn) {
#ifdef RV_SERIAL_CHECK
    for (int i = 0; i < n; ++i) fn(i);
#else
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn,
                     [](void *p, size_t i) { (*static_cast<F *>(p))(i); });
#endif
}
[[maybe_unused]] static double ms() {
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
    void get(void *p, size_t n, u64 seek = 0) const { blake3_hasher_finalize_seek(&h, seek, (u8 *)p, n); }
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
#ifdef CHECK_ONLY
// The standalone checker has no device object, command submission
// code, GPU allocation, shader loader or Metal framework dependency.
template <class U> struct Shared {
    std::unique_ptr<U[]> storage;
    U *p;
    size_t n;
    explicit Shared(size_t count, bool = false)
        : storage(std::make_unique<U[]>(count)), p(storage.get()), n(count) {}
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
};
static constexpr double gpuMS = 0, maxGPU = 0;
#else
using Buf = id<MTLBuffer>;
static id<MTLDevice> gpu;
static id<MTL4CommandQueue> queue;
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
[[maybe_unused]] static void metalInit() {
    gpu = MTLCreateSystemDefaultDevice();
    CHECK(gpu && gpu.hasUnifiedMemory && [gpu supportsFamily:MTLGPUFamilyMetal4]);
    queue = [gpu newMTL4CommandQueue];
    CHECK(queue);
    NSError *e = nil;
    NSString *src =
        [NSString stringWithContentsOfFile:@"kernels.metal" encoding:NSUTF8StringEncoding error:&e];
    NSString *shared =
        [NSString stringWithContentsOfFile:@"../../prover/libspliff/kernels.metal"
                                  encoding:NSUTF8StringEncoding error:&e];
    NSString *paired = [NSString stringWithContentsOfFile:@"../../prover/apple-metal/paired.metal"
                                                 encoding:NSUTF8StringEncoding
                                                    error:&e];
    NSString *trace = [NSString stringWithContentsOfFile:@"trace.inc" encoding:NSUTF8StringEncoding error:&e];
    NSString *ops = [NSString stringWithContentsOfFile:@"ops.inc" encoding:NSUTF8StringEncoding error:&e];
    NSString *replay = [NSString stringWithContentsOfFile:@"replay.inc" encoding:NSUTF8StringEncoding error:&e];
    CHECK(src && shared && paired && trace && ops && replay);
    src=[src stringByAppendingFormat:@"\n%@\nenum RvOp {\n%@};\n%@", trace, ops, replay];
    src = [NSString stringWithFormat:@"%@\n%@\n%@", shared, paired, src];
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    lib = [gpu newLibraryWithSource:src options:opts error:&e];
    if (e)
        NSLog(@"%@", e);
    CHECK(lib);
    fprintf(stderr, "device=%s unified=1 MSL=4.0\n", gpu.name.UTF8String);
}
template <class U> struct Shared {
    Buf b = nil;
    U *p;
    size_t n;
    // The flag marks a buffer its owner rewrites in full before use.
    explicit Shared(size_t n, bool = false) : n(n) {
        if (!gpu) {
            p = (U *)calloc(n, sizeof(U));
            CHECK(p);
            return;
        }
        b = [gpu newBufferWithLength:(n * sizeof(U)) options:MTLResourceStorageModeShared];
        CHECK(b);
        p = (U *)b.contents;
    }
    ~Shared() {
        if (!b)
            free(p);
    }
    Shared(const Shared &) = delete;
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
    operator Buf() const { return b; }
};
static double gpuMS = 0, maxGPU = 0;
// Metal 4 uses explicit allocation residency and argument tables. Each
// dispatch gets an immutable table and parameter allocation until feedback.
struct Batch {
    id<MTL4CommandAllocator> allocator = [gpu newCommandAllocator];
    id<MTL4CommandBuffer> cb = [gpu newCommandBuffer];
    id<MTL4ComputeCommandEncoder> enc;
    id<MTLResidencySet> resources;
    NSMutableArray *keep = [NSMutableArray new];
    Batch() {
        NSError *err = nil;
        resources = [gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        CHECK(allocator && cb && resources);
        [cb beginCommandBufferWithAllocator:allocator];
        [cb useResidencySet:resources];
        enc = [cb computeCommandEncoder];
        CHECK(enc);
    }
    void run(const char *name, int x, int y, int z, int threads, std::initializer_list<Buf> bs,
             array<u32, 4> params = {}) {
        auto p = pipeline(name);
        CHECK(threads <= int(p.maxTotalThreadsPerThreadgroup));
        if (keep.count)
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = 11;
        desc.initializeBindings = YES;
        NSError *err = nil;
        auto table = [gpu newArgumentTableWithDescriptor:desc error:&err];
        CHECK(table);
        [keep addObject:table];
        int i = 0;
        for (auto b : bs) {
            [resources addAllocation:b];
            [table setAddress:b.gpuAddress atIndex:i++];
        }
        auto cfg = [gpu newBufferWithBytes:params.data() length:16 options:MTLResourceStorageModeShared];
        [resources addAllocation:cfg];
        [keep addObject:cfg];
        [table setAddress:cfg.gpuAddress atIndex:10];
        [enc setComputePipelineState:p];
        [enc setArgumentTable:table];
        [enc dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void wait() { waitWith([]{}); }
    template<class Fn> void waitWith(Fn alongside) {
        [enc endEncoding];
        [resources commit];
        [cb endCommandBuffer];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        MTL4CommitOptions *opt = [MTL4CommitOptions new];
        __block bool success = false;
        [opt addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
          if (f.error)
              NSLog(@"%@", f.error);
          success = !f.error;
          maxGPU = std::max(maxGPU, 1000 * (f.GPUEndTime - f.GPUStartTime));
          gpuMS += 1000 * (f.GPUEndTime - f.GPUStartTime);
          dispatch_semaphore_signal(done);
        }];
        id<MTL4CommandBuffer> buffers[] = {cb};
        [queue commit:buffers count:1 options:opt];
        alongside();
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (!success)
            throw std::runtime_error("Metal 4 submission failed");
    }
};

// Limit work per submission so other clients of the interactive GPU can run.
// Kernels use the fourth parameter as their tile or workgroup base.
template <class F> static void slices(u32 n, u32 step, F issue) {
    for (u32 start = 0; start < n; start += step) {
        @autoreleasepool {
            Batch b;
            issue(b, start, std::min(n - start, step));
            b.wait();
        }
    }
}
#endif
