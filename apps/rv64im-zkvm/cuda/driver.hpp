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
// Single-stream scratch. Blocks are recycled only after their last queued use.
// Keep enough headroom for the display, driver and context on a 10 GiB card.
struct Arena {
    std::multimap<size_t, CUdeviceptr> available;
    size_t reserved = 0;
    static constexpr size_t limit = 6400000000ull;
    CUdeviceptr take(size_t &n) {
        n = (n + 4095) & ~size_t(4095);
        auto it = available.lower_bound(n);
        if (it != available.end() && it->first <= n + n/4) {
            auto [capacity, p] = *it;
            n = capacity;
            available.erase(it);
            return p;
        }
        size_t avail, total;
        driver(cuMemGetInfo(&avail, &total));
        while (reserved + n > limit || n + (512ull << 20) > avail) {
            if (available.empty())
                throw std::runtime_error("device memory budget");
            auto last = std::prev(available.end());
            driver(cuMemFree(last->second));
            reserved -= last->first;
            available.erase(last);
            driver(cuMemGetInfo(&avail, &total));
        }
        CUdeviceptr p;
        driver(cuMemAlloc(&p, n));
        reserved += n;
        return p;
    }
    ~Arena() {
        for (auto [size, p] : available)
            cuMemFree(p);
    }
};
static Arena arena;
static CUevent beginEvent, endEvent;
static std::map<string, CUfunction> functions;
static void metalInit() {
    driver(cuInit(0));
    CUcontext ctx;
    driver(cuDevicePrimaryCtxRetain(&ctx, 0));
    driver(cuCtxSetCurrent(ctx));
    driver(cuModuleLoad(&module, "rv.cubin"));
    driver(cuEventCreate(&beginEvent, 0));
    driver(cuEventCreate(&endEvent, 0));
    gpu = true;
}
// CUDA for Windows migrates managed allocations at synchronization points.
// Keep the full tree and folding workspaces resident. Copy only active
// ranges at the points where the CPU actually consumes a result.
struct Storage {
    CUdeviceptr device = 0;
    void *contents;
    size_t bytes, capacity = 0;
    bool current = false, pinned = false;
    // Page-locked staging for large transfers. Recycled blocks keep their
    // old contents, so only fully rewritten buffers may request one.
    static inline std::multimap<size_t, void *> locked;
    explicit Storage(size_t n, bool lock = false) : bytes(n), pinned(lock && n >= 65536) {
        if (pinned) {
            auto it = locked.find(n);
            if (it != locked.end()) {
                contents = it->second;
                locked.erase(it);
            } else
                driver(cuMemAllocHost(&contents, n));
        } else
            contents = n >= 65536 ? hostPages(n) : calloc(1,n);
        CHECK(contents);
    }
    ~Storage() {
        if (device)
            arena.available.emplace(capacity, device);
        if (pinned) locked.emplace(bytes, contents);
        else if (bytes >= 65536) releasePages(contents);
        else free(contents);
    }
    void prepare(bool read, bool refresh) {
        if (!device)
            device = arena.take(capacity = bytes);
        if (read && (!current || refresh)) {
            Span lap("xfer.up_ms");
            Span::add("xfer.up_bytes", double(bytes));
            if (Span::on)
                Span::add(string("up.") + Span::scope, double(bytes));
            driver(cuMemcpyHtoD(device, contents, bytes));
        }
        current = true;
    }
    void clear() {
        prepare(false,false);
        driver(cuMemsetD8(device,0,bytes));
    }
    void zero(size_t offset, size_t n) {
        CHECK(offset <= bytes && n <= bytes - offset);
        prepare(false, false);
        if (n) driver(cuMemsetD8(device + offset, 0, n));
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
        driver(cuMemcpy2DUnaligned(&cp));
    }
    void upload(size_t offset, size_t n) {
        CHECK(offset <= bytes && n <= bytes-offset);
        prepare(false, false);
        Span lap("xfer.up_ms");
        Span::add("xfer.up_bytes", double(n));
        Span::add("up.ranges", double(n));
        if (n) driver(cuMemcpyHtoD(device + offset, (u8 *)contents + offset, n));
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
    explicit Shared(size_t count, bool rewritten = false)
        : storage(count * sizeof(U), rewritten), p((U *)storage.contents), b(&storage), n(count) {}
    Shared(const Shared &) = delete;
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
    operator Buf() const { return b; }
};
struct Batch {
    CUevent start = beginEvent, end = endEvent;
    struct Copy {
        Buf b;
        size_t first, count;
    };
    vector<Copy> copies;
    void readback(Buf b, size_t first = 0, size_t count = SIZE_MAX) {
        copies.push_back({b, first, std::min(count, b->bytes - first)});
    }
    bool started = false;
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
        unsigned write = 0, refresh = 0;
        if (op=="rv_expand_imma") write=4;
        else if (op=="rv_limbs") write=2;
        else if (op=="rv_replay") {
            write=64;
            readback(a[7]);
        } else if (op=="rv_padrows") write=2;
        else if (op=="rv_tuckpairs") write=8;
        else if (op=="rv_rowkey") write=4;
        else if (op=="rv_zterm") write=32;
        else if (op=="rv_keyterm") write=8;
        else if (op=="rv_capdigits" || op=="rv_capweights" || op=="rv_gramweights") write=2;
        else if (op=="rv_bitkeyterm") write=16;
        else if (op=="rv_imma") write=8;
        else if (op=="rv_interpolate") {
            write=4;
            readback(a[3]);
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

            readback(a[3]);
        } else if (op == "rv_fraction") {
            if (cfg[0] == 1)
                readback(a[0], 0, size_t(cfg[1]) * 48);
        } else if (op == "rv_equal")
            write = 4;
        else if (op == "rv_cubic") {
            refresh = 8;
            write = 4;
            readback(a[2], 0, 48 * x);
        } else if (op == "rv_gkr_fold") {
            refresh = 16;
            write = 12;
            if (cfg[0] == 1024) {
                readback(a[2], 0, 2048 * 48);
                readback(a[3], 0, 1024 * 24);
            }
        } else if (op == "rv_contract")
            write = 8;
        else if (op == "rv_image_weights")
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
            refresh = op == "rv_linear_first" ? 0 : 4;
            if (op == "rv_next") {
                write |= 2;
                if (cfg[0] < 2048)
                    readback(a[1], 0, 48 * ((cfg[0] + 1) / 2));
            }
            if (x <= 128)
                readback(a[dst], cfg[3] * 72, x * 72);
        } else if (op == "rv_combine") {
            write = 2;
            readback(a[1], 0, x * 72);
        } else if (op == "rv_block" || op == "rv_evaluate" || op == "rv_wfold" || op == "rv_image" ||
                   op == "rv_row" || op == "rv_reset") {
            write = 16;
        } else
            throw std::runtime_error("unrecognized CUDA kernel");
        int n = 0;
        Span::scope = name;
        for (auto b : buffers) {
            b->prepare(!(write >> n & 1), refresh >> n & 1);
            arg[n++] = &b->device;
        }
        Span::scope = "host";
        if (!started) {
            driver(cuEventRecord(start, nullptr));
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
        {
            Span lap("batch.sync_ms");
            driver(cuEventSynchronize(end));
        }
        float time;
        driver(cuEventElapsedTime(&time, start, end));
        Span::scope = "batch";
        for (auto c : copies)
            c.b->copy(c.first, c.count);
        Span::scope = "host";
        gpuMS += time;
        maxGPU = std::max(maxGPU, double(time));
    }
};
template <class Fn> static void slices(u32 n, u32 step, Fn issue) {
    for (u32 start = 0; start < n; start += step) {
        Batch b;
        issue(b, start, std::min(step, n - start));
        b.wait();
    }
}
