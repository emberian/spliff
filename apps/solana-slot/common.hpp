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
#include <stdexcept>
#include <memory>
#include <chrono>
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
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            fprintf(stderr, "Failed %s at %s:%d\n", #x, __FILE__, __LINE__);                                 \
            abort();                                                                                         \
        }                                                                                                    \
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
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn,
                     [](void *p, size_t i) { (*static_cast<F *>(p))(i); });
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
static void metalInit() {
    gpu = MTLCreateSystemDefaultDevice();
    CHECK(gpu && gpu.hasUnifiedMemory && [gpu supportsFamily:MTLGPUFamilyMetal4]);
    queue = [gpu newMTL4CommandQueue];
    CHECK(queue);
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
    fprintf(stderr, "device=%s unified=1 MSL=4.0\n", gpu.name.UTF8String);
}
static size_t allocations;
template <class U> struct Shared {
    Buf b = nil;
    U *p;
    size_t n;
    explicit Shared(size_t n) : n(n) {
        if (!gpu) {
            p = (U *)calloc(n, sizeof(U));
            CHECK(p);
            return;
        }
        ++allocations;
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
// dispatch uses a disjoint 256-byte slot until command feedback arrives.
static Shared<u32> *parameters;
struct Batch {
    int calls = 0;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    double elapsed = 0;
    bool success = false, pending = false;
    Batch(const Batch &) = delete;
    ~Batch() {
        // A concurrent CPU check can fail before the normal join.
        if (pending)
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    }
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
        CHECK(calls < 32);
        auto cfg = parameters->b;
        memcpy(parameters->p + 64 * calls, params.data(), 16);
        [resources addAllocation:cfg];
        [table setAddress:cfg.gpuAddress + 256 * calls++ atIndex:10];
        [enc setComputePipelineState:p];
        [enc setArgumentTable:table];
        [enc dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void submit() {
        [enc endEncoding];
        [resources commit];
        [cb endCommandBuffer];

        MTL4CommitOptions *opt = [MTL4CommitOptions new];

        [opt addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
          if (f.error)
              NSLog(@"%@", f.error);
          success = !f.error;
          elapsed = 1000 * (f.GPUEndTime - f.GPUStartTime);
          dispatch_semaphore_signal(done);
        }];
        id<MTL4CommandBuffer> buffers[] = {cb};
        pending = true;
        [queue commit:buffers count:1 options:opt];
    }
    void join() {
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        pending = false;
        if (!success)
            throw std::runtime_error("Metal 4 submission failed");
        maxGPU = std::max(maxGPU, elapsed);
        gpuMS += elapsed;
    }
    void wait() {
        submit();
        join();
    }
};
