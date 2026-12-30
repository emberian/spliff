#pragma once
#include <cuda.h>
#include <map>
namespace dev {
inline void check(CUresult r) {
    if (r == CUDA_SUCCESS)
        return;
    const char *s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(s ? s : "CUDA error");
}

struct Timer {
    CUevent a, b;
    const char *name = nullptr;
    Timer() {
        check(cuEventCreate(&a, CU_EVENT_DEFAULT));
        check(cuEventCreate(&b, CU_EVENT_DEFAULT));
    }
};
using Ptr = CUdeviceptr;
struct Device {
    CUmodule module;
    CUstream transfer;
    CUevent uploaded;
    void *message;
    Ptr pool;
    size_t capacity, pos = 0, peak = 0, used = 0;
    std::vector<Timer> timers;
    std::map<std::string, CUfunction> functions;
    Device() {
        check(cuInit(0));
        CUdevice d;
        CUcontext ctx;
        check(cuDeviceGet(&d, 0));
        check(cuDevicePrimaryCtxRetain(&ctx, d));
        check(cuCtxSetCurrent(ctx));
        check(cuModuleLoad(&module, "slot.cubin"));
        check(cuStreamCreate(&transfer, CU_STREAM_NON_BLOCKING));
        check(cuEventCreate(&uploaded, CU_EVENT_DISABLE_TIMING));
        size_t free, total;
        check(cuMemGetInfo(&free, &total));
        capacity = std::min<size_t>(size_t(9216) << 20, free * 15 / 16);
        check(cuMemAlloc(&pool, capacity));
        check(cuMemAllocHost(&message, 256));
    }
    double elapsed() {
        check(cuCtxSynchronize());
        std::map<std::string, double> sums;
        double ms = 0;
        for (size_t i = 0; i < used; i++) {
            float t;
            check(cuEventElapsedTime(&t, timers[i].a, timers[i].b));
            ms += t;
            if (getenv("SLOT_PROFILE"))
                sums[timers[i].name] += t;
        }
        for (auto &[name, t] : sums)
            fprintf(stderr, "%s %.3f ms\n", name.c_str(), t);
        used = 0;
        return ms;
    }
};
inline Device &device() {
    static Device d;
    return d;
}

// All operations use the default stream. A frame can recycle allocations
// as soon as its final operation has been enqueued on that stream.
struct Frame {
    size_t start = device().pos;
    ~Frame() { device().pos = start; }
};
template <class T> Ptr alloc(size_t n) {
    auto &d = device();
    size_t bytes = (n * sizeof(T) + 255) & ~size_t(255);
    if (d.pos + bytes > d.capacity)
        throw std::runtime_error("CUDA memory capacity exceeded at " + std::to_string(d.pos + bytes));
    Ptr p = d.pool + d.pos;
    d.pos += bytes;
    d.peak = std::max(d.peak, d.pos);
    return p;
}
template <class T> void read(T *out, Ptr p, size_t n) { check(cuMemcpyDtoH(out, p, n * sizeof(T))); }
template <class T> void write(Ptr p, const T *in, size_t n) { check(cuMemcpyHtoD(p, in, n * sizeof(T))); }
template <class T> Ptr upload(const T *src, size_t n) {
    Ptr p = alloc<T>(n);
    write(p, src, n);
    return p;
}
template <class T> T scalar(Ptr p) {
    // The transcript consumes one message at a time on the default stream.
    static_assert(sizeof(T) <= 256 && std::is_trivially_copyable_v<T>);
    auto buf = device().message;
    check(cuMemcpyDtoHAsync(buf, p, sizeof(T), nullptr));
    check(cuStreamSynchronize(nullptr));
    T v;
    memcpy(&v, buf, sizeof(T));
    return v;
}
template <class T> struct HostBuffer {
    T *p;
    explicit HostBuffer(size_t n) { check(cuMemAllocHost(reinterpret_cast<void **>(&p), n * sizeof(T))); }
    HostBuffer(const HostBuffer &) = delete;
    HostBuffer &operator=(const HostBuffer &) = delete;
    ~HostBuffer() { cuMemFreeHost(p); }
};
struct Grid {
    int x, y = 1, z = 1;
};
struct Cfg {
    unsigned x, y = 0, z = 0, w = 0;
};
template <class... Args> void launch(const char *name, Grid grid, int threads, Args... v) {
    auto &d = device();
    auto &f = d.functions[name];
    if (!f)
        check(cuModuleGetFunction(&f, d.module, name));
    if (d.used == d.timers.size())
        d.timers.emplace_back();
    auto &t = d.timers[d.used++];
    t.name = name;
    void *args[] = {&v...};
    check(cuEventRecord(t.a, 0));
    check(cuLaunchKernel(f, grid.x, grid.y, grid.z, threads, 1, 1, 0, 0, args, nullptr));
    check(cuEventRecord(t.b, 0));
}
} // namespace dev
