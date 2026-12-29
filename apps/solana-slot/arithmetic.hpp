#pragma once
#include "native.hpp"

struct ArithmeticCounts {
    u64 alu, shift, muldiv, endian;
};
struct View {
    void *handle;
    size_t size;
    id<MTLBuffer> buffer() const { return (__bridge id<MTLBuffer>)handle; }
};
struct Trace {
    View fetched, ops, accesses;
};
static_assert(sizeof(Trace) == 48);

#include "byte_pair.hpp"
