#pragma once
// Linux host storage for the shared replay and fractional-tree code.
// Device-only branches are compile-time dead on this backend.
#include "profile.hpp"
static constexpr bool gpu = false;
static double gpuMS = 0, maxGPU = 0;
struct HostBuffer {
    void *contents;
};
using Buf = HostBuffer *;
template <class U> struct Shared {
    std::unique_ptr<U[]> storage;
    U *p;
    HostBuffer view;
    Buf b;
    size_t n;
    explicit Shared(size_t count, bool = false)
        : storage(std::make_unique<U[]>(count)), p(storage.get()), view{p}, b(&view), n(count) {}
    size_t size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
    operator Buf() const { return b; }
};
[[noreturn]] static void metalInit() { throw std::runtime_error("CPU backend only"); }
struct Batch {
    void run(const char *, int, int, int, int, std::initializer_list<Buf>, array<u32, 4> = {}) {
        metalInit();
    }
    void wait() { metalInit(); }
};
