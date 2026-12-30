#pragma once
#include <cuda.h>
#include "basis.hpp"
// Host and device memory are separate. Every transfer is explicit.
#define RV_DISCRETE 1
static void *hostPages(size_t n) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    return calloc(1, n);
#endif
}
static void releasePages(void *p) {
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE);
#else
    free(p);
#endif
}
#include "profile.hpp"
#include <initializer_list>
#include <future>
struct Storage;
using Buf = Storage *;
static bool gpu = false;
static CUmodule module;
static double gpuMS = 0, maxGPU = 0;
static void driver(CUresult r) {
    if (r == CUDA_SUCCESS)
        return;
    const char *s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(s ? s : "CUDA driver error");
}
// All uses (including reuse) are ordered on stream zero. Reserve a slab
// up front, grow on demand, and coalesce returned neighbours within a slab.
struct Arena {
    std::map<CUdeviceptr, size_t> free, slabs;
    size_t budget = 0;
    void grow(size_t n) {
        if (n > budget) throw std::runtime_error("device memory budget");
        CUdeviceptr p;
        driver(cuMemAlloc(&p, n));
        slabs[p] = free[p] = n;
        budget -= n;
    }
    void init(u32 cycles) {
        size_t avail, total;
        driver(cuMemGetInfo(&avail, &total));
        // A single slab lets the 32M-leaf fractional tree reuse the
        // node workspace. Reserve headroom for the separate cap stream.
        constexpr size_t margin = 768ull << 20;
        budget = std::min<size_t>(8ull << 30, avail > margin ? avail - margin : 0);
        size_t gib = cycles > (1u << 23) ? 8 : cycles > (1u << 20) ? 4 : 1;
        grow(std::min<size_t>(budget, gib << 30));
    }
    CUdeviceptr take(size_t &n) {
        n = (n + 255) & ~size_t(255);
        CHECK(n);
        for (;;) {
            for (auto [p, size] : free) {
                if (size < n) continue;
                free.erase(p);
                if (size > n) free.emplace(p+n, size-n);
                return p;
            }
            grow(std::max(n, std::min<size_t>(budget, 256ull << 20)));
        }
    }
    void release(CUdeviceptr p, size_t n) {
        auto it = free.lower_bound(p);
        if (it != free.end() && p+n == it->first && !slabs.count(p+n)) {
            n += it->second;
            it = free.erase(it);
        }
        if (it != free.begin() && !slabs.count(p)) {
            --it;
            if (it->first+it->second == p) {
                it->second += n;
                return;
            }
        }
        free.emplace(p,n);
    }
    ~Arena() {
        for (auto [p, size] : slabs) cuMemFree(p);
    }
};
static Arena arena;

// Copy ephemeral host inputs to pinned pages before enqueueing DMA. A
// readback fence retires every preceding upload, even if its Shared has
// already gone out of scope. Timing events use the same lifetime.
struct Stream {
    struct Events { CUevent begin, end; const char *name; };
    vector<Events> timers;
    size_t used = 0, cursor = 0;
    static constexpr size_t capacity = 32ull << 20;
    u8 *pages = nullptr;
    CUdeviceptr error = 0;
    bool check = false;
    void init() {
        driver(cuMemAllocHost((void **)&pages, capacity));
        driver(cuMemAlloc(&error, sizeof(u32)));
        driver(cuMemsetD32Async(error, 0, 1, nullptr));
    }
    Events start(const char *name) {
        if (used == timers.size()) {
            auto &t = timers.emplace_back();
            driver(cuEventCreate(&t.begin, 0));
            driver(cuEventCreate(&t.end, 0));
        }
        timers[used].name = name;
        auto t = timers[used++];
        driver(cuEventRecord(t.begin, nullptr));
        return t;
    }
    void sync() {
        Span lap("batch.sync_ms");
        Span::add("batch.fences", 1);
        driver(cuStreamSynchronize(nullptr));
        for (size_t i=0; i<used; ++i) {
            float time;
            driver(cuEventElapsedTime(&time, timers[i].begin, timers[i].end));
            if (Span::on) Span::add(string("gpu.") + timers[i].name, time);
            gpuMS += time;
            maxGPU = std::max(maxGPU, double(time));
        }
        cursor = used = 0;
    }
    void upload(CUdeviceptr dst, const void *src, size_t n) {
        if (n > capacity - cursor) {
            // Unusually large transfers can outgrow the staging window.
            driver(cuMemcpyHtoD(dst, src, n));
            return;
        }
        memcpy(pages+cursor, src, n);
        driver(cuMemcpyHtoDAsync(dst, pages+cursor, n, nullptr));
        cursor += (n+63) & ~size_t(63);
    }
    ~Stream() {
        for (auto t : timers) {
            cuEventDestroy(t.begin);
            cuEventDestroy(t.end);
        }
        if (pages) cuMemFreeHost(pages);
        if (error) cuMemFree(error);
    }
};
static Stream stream;
static std::map<string, CUfunction> functions;
static void metalInit(u32 cycles) {
    driver(cuInit(0));
    CUcontext ctx;
    driver(cuDevicePrimaryCtxSetFlags(0, CU_CTX_SCHED_SPIN));
    driver(cuDevicePrimaryCtxRetain(&ctx, 0));
    driver(cuCtxSetCurrent(ctx));
    driver(cuModuleLoad(&module, "rv.cubin"));
    arena.init(cycles);
    stream.init();
    gpu = true;
}
// CUDA for Windows migrates managed allocations at synchronization points.
// Keep the full tree and folding workspaces resident. Copy only active
// ranges at the points where the CPU actually consumes a result.
struct Storage {
    CUdeviceptr device = 0;
    void *contents;
    size_t bytes, capacity = 0;
    bool current = false;
    explicit Storage(size_t n) : bytes(n) {
        contents = n >= 65536 ? hostPages(n) : calloc(1,n);
        CHECK(contents);
    }
    ~Storage() {
        if (device) arena.release(device, capacity);
        if (bytes >= 65536) releasePages(contents);
        else free(contents);
    }
    void stage(const void *src) {
        Span lap("xfer.up_ms");
        Span::add("xfer.up_bytes", double(bytes));
        if (Span::on) Span::add(string("up.") + Span::scope, double(bytes));
        stream.upload(device, src, bytes);
    }
    void prepare(bool read) {
        if (!device)
            device = arena.take(capacity = bytes);
        if (read && !current) stage(contents);
        current = true;
    }
    void clear() {
        prepare(false);
        driver(cuMemsetD8Async(device,0,bytes,nullptr));
    }
    void zero(size_t offset, size_t n) {
        CHECK(offset <= bytes && n <= bytes - offset);
        prepare(false);
        if (n) driver(cuMemsetD8Async(device + offset, 0, n, nullptr));
    }
    void stripes(size_t pitch,size_t start,size_t count) {
        if (!count) return;
        CUDA_MEMCPY2D cp{};
        cp.srcMemoryType=CU_MEMORYTYPE_HOST;
        cp.dstMemoryType=CU_MEMORYTYPE_DEVICE;
        cp.srcHost=(u8*)contents+start;
        cp.dstDevice=device+start;
        cp.srcPitch=cp.dstPitch=pitch;
        cp.WidthInBytes=count;
        cp.Height=K;
        Span lap("xfer.up_ms");
        Span::add("xfer.up_bytes", double(count) * K);
        Span::add("up.stripes", double(count) * K);
        if (count*K <= stream.capacity-stream.cursor) {
            auto p = stream.pages+stream.cursor;
            for (int i=0; i<K; ++i)
                memcpy(p+i*count, (u8*)contents+start+i*pitch, count);
            cp.srcPitch = count;
            cp.srcHost = p;
            driver(cuMemcpy2DAsync(&cp, nullptr));
            stream.cursor += (count*K+63) & ~size_t(63);
        } else driver(cuMemcpy2DUnaligned(&cp));
    }
    void upload(size_t offset, size_t n) {
        CHECK(offset <= bytes && n <= bytes-offset);
        prepare(false);
        Span lap("xfer.up_ms");
        Span::add("xfer.up_bytes", double(n));
        Span::add("up.ranges", double(n));
        if (n) stream.upload(device + offset, (u8 *)contents + offset, n);
    }
    void copy(size_t offset, size_t n) {
        CHECK(offset <= bytes && n <= bytes - offset);
        Span lap("xfer.down_ms");
        Span::add("xfer.down_bytes", double(n));
        if (Span::on)
            Span::add(string("down.") + Span::scope, double(n));
        driver(cuMemcpyDtoH((u8 *)contents + offset, device + offset, n));
    }
};
template <class U> struct Shared {
    Storage storage;
    U *p;
    Buf b;
    size_t n;
    explicit Shared(size_t count, bool = false)
        : storage(count * sizeof(U)), p((U *)storage.contents), b(&storage), n(count) {}
    Shared(const Shared &) = delete;
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
    operator Buf() const { return b; }
};
struct Batch {
    CUevent end = nullptr;
    struct Copy {
        Buf b;
        size_t first, count;
    };
    vector<Copy> copies;
    void readback(Buf b, size_t first = 0, size_t count = SIZE_MAX) {
        copies.push_back({b, first, std::min(count, b->bytes - first)});
    }
    bool started = false;
    // A cap root is a challenge boundary. Retire all preceding device
    // work and inspect the sticky flag without copying the prefix itself.
    void prefix() {
        if (!stream.check) {
            stream.sync();
            return;
        }
        u32 error;
        driver(cuMemcpyDtoH(&error, stream.error, sizeof(error)));
        stream.sync();
        if (error)
            throw std::runtime_error("device replay or digit overflow");
        stream.check = false;
    }
    void run(const char *name, int x, int y, int z, int threads, std::initializer_list<Buf> buffers,
             array<u32, 4> cfg = {}) {
        auto &fn = functions[name];
        if (!fn)
            driver(cuModuleGetFunction(&fn, module, name));
        void *arg[12]{};
        auto a = buffers.begin();
        string op(name);
        // A buffer is uploaded on first use. Mutable CPU inputs are
        // refreshed explicitly. Scratch outputs skip the initial upload.
        unsigned write = 0, scalar = 0;
        if (op=="rv_capstart") {
            write = 12;
            readback(a[3]);
        } else if (op=="rv_wkey") write=2;
        else if (op=="rv_wdot") write=4;
        else if (op=="rv_expand_imma") write=4;
        else if (op=="rv_limbs") write=2;
        else if (op=="rv_replay") {
            write=64;
            stream.check = true;
        } else if (op=="rv_padrows") write=2;
        else if (op=="rv_rowkey") write=4;
        else if (op=="rv_zterm") write=32;
        else if (op=="rv_keyterm") write=8;
        else if (op=="rv_capdigits" || op=="rv_capweights" || op=="rv_gramweights") write=2;
        else if (op=="rv_bitkeyterm") write=16;
        else if (op=="rv_imma") write=8;
        else if (op=="rv_interpolate") {
            write=4;
            stream.check = true;
        } else if (op == "rv_unpack" || op == "rv_taps")
            write = 4;
        else if (op == "rv_nodes" || op == "rv_planes" || op == "rv_leaves") {
        } else if (op=="rv_neutral")
            write = 1;
        else if (op=="rv_products")
            write = 8;
        else if (op == "tensorGram")
            readback(a[1]);
        else if (op == "foldBits")
            write = 4;
        else if (op == "narrow")
            write = 2;
        else if (op == "rv_rotate_bin" || op == "rv_pack_bin")
            write = 2;
        else if (op == "tensorBin")
            write = 4;
        else if (op == "rv_store") {
            write = 4;
            stream.check = true;
        } else if (op == "rv_fraction") {
            if (cfg[0] == 1)
                readback(a[0], 0, size_t(cfg[1]) * 48);
        } else if (op == "rv_equal")
            write = 4;
        else if (op == "rv_cubic") {
            scalar = 8;
            write = 4;
            readback(a[2], 0, 48 * x);
        } else if (op == "rv_gkr_fold") {
            scalar = 16;
            write = 12;
            if (cfg[0] == 1024) {
                readback(a[2], 0, 2048 * 48);
                readback(a[3], 0, 1024 * 24);
            }
        } else if (op == "rv_contract")
            write = 8;
        else if (op == "rv_contract_blocks")
            write = 8;
        else if (op == "rv_expand_blocks") {
            scalar = 16;
            write = 32;
        } else if (op == "rv_image_weights")
            write = 4;
        else if (op == "rv_hom")
            write = 16;
        else if (op == "rv_adjoint") {
        } else if (op == "rv_spectra")
            write = 8;
        else if (op == "leaf_reduce") {
            write = 2;
            readback(a[1], 0, x * 72);
            if (cfg[0] < 512)
                readback(a[0], 0, size_t(cfg[0]) * 96);
        } else if (op == "rv_linear_first" || op == "rv_linear_second" || op == "rv_next") {
            int dst = buffers.size() - 1;
            write = 1 << dst;
            scalar = op == "rv_linear_first" ? 0 : 4;
            if (op == "rv_next") {
                write |= 2;
                if (cfg[0] < 2048 && !cfg[1])
                    readback(a[1], 0, 48 * ((cfg[0] + 1) / 2));
            }
            if (x <= 128)
                readback(a[dst], cfg[3] * 72, x * 72);
        } else if (op == "rv_combine") {
            write = 2;
            readback(a[1], 0, x * 72);
        } else if (op == "rv_gate_eval" || op == "rv_block" || op == "rv_evaluate" || op == "rv_image" ||
                   op == "rv_row" || op == "rv_reset") {
            write = 16;
        } else
            throw std::runtime_error("unrecognized CUDA kernel");
        int n = 0;
        Span::scope = name;
        for (auto b : buffers) {
            if ((n == 3 && (op == "rv_store" || op == "rv_interpolate")) ||
                (n == 7 && op == "rv_replay")) {
                arg[n++] = &stream.error;
                continue;
            }
            if (scalar >> n & 1) {
                CHECK(b->bytes == 24);
                arg[n++] = b->contents;
                continue;
            }
            b->prepare(!(write >> n & 1));
            arg[n++] = &b->device;
        }
        Span::scope = "host";
        if (!started) {
            end = stream.start(name).end;
            started = true;
        }
        arg[n] = cfg.data();
        arg[n + 1] = cfg.data() + 1;
        driver(cuLaunchKernel(fn, x, y, z, threads, 1, 1, 0, nullptr, arg, nullptr));
    }
    void wait() {
        if (!started) return;
        driver(cuEventRecord(end, nullptr));
        Span::add("batch.count", 1);
        if (copies.empty()) return;
        // Reserve all output slices before the fence. These are consumed
        // immediately, so the same staging pages are free on return.
        size_t offset = stream.cursor;
        size_t bytes = stream.check ? sizeof(u32) : 0;
        for (auto c : copies) bytes += c.count;
        if (bytes > stream.capacity-offset) {
            stream.sync();
            offset = 0;
        }
        if (stream.check) {
            driver(cuMemcpyDtoHAsync(stream.pages+offset, stream.error, sizeof(u32), nullptr));
            offset += sizeof(u32);
        }
        size_t pos = offset;
        for (auto c : copies) {
            CHECK(c.first+c.count <= c.b->bytes);
            if (pos+c.count <= stream.capacity) {
                driver(cuMemcpyDtoHAsync(stream.pages+pos, c.b->device+c.first, c.count, nullptr));
                Span::add("xfer.down_bytes", double(c.count));
            } else c.b->copy(c.first,c.count);
            pos += c.count;
        }
        stream.sync();
        if (stream.check) {
            u32 error;
            memcpy(&error, stream.pages+offset-sizeof(error), sizeof(error));
            if (error) throw std::runtime_error("device replay or digit overflow");
            stream.check = false;
        }
        for (auto c : copies) {
            if (offset+c.count <= stream.capacity)
                memcpy((u8*)c.b->contents+c.first, stream.pages+offset, c.count);
            offset += c.count;
        }
    }
};
template <class Fn> static void slices(u32 n, u32 step, Fn issue) {
    for (u32 start = 0; start < n; start += step) {
        Batch b;
        issue(b, start, std::min(step, n - start));
        b.wait();
    }
}
