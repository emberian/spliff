// This cubin is shared by both arities. The emitted code indexes bit planes,
// with the same 32-way warp interleave used by the native trace transpose.
#if defined(__clang__) && defined(__CUDA__)
// No CUDA runtime is linked into the trace module.
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __noinline__ __attribute__((noinline))
#define __forceinline__ inline __attribute__((always_inline))
#define THREAD_X __nvvm_read_ptx_sreg_tid_x()
#define BLOCK_X __nvvm_read_ptx_sreg_ctaid_x()
#else
#include <cuda_runtime.h>
#define THREAD_X threadIdx.x
#define BLOCK_X blockIdx.x
#endif
using Word = unsigned;
struct Planes {
    Word *data;
    __device__ Word &operator[](int j) const { return data[32 * j]; }
};
struct Input {
    const unsigned short *data;
    int lanes, inputs, idx;
    __device__ Word operator[](int j) const {
        if (lanes == 16) {
            auto p = data + 2 * idx * inputs + j;
            return Word(p[0]) | (Word(p[inputs]) << 16);
        }
        int stride = lanes / 32;
        return reinterpret_cast<const Word *>(data)[(idx / stride * inputs + j) * stride + idx % stride];
    }
};
struct Output {
    Word *data;
    int lanes, outputs, idx;
    struct Slot {
        Word *data;
        int lanes, outputs, idx, j;
        __device__ void operator=(Word v) {
            if (lanes == 16) {
                auto p = reinterpret_cast<unsigned short *>(data) + 2 * idx * outputs + j;
                p[0] = v;
                p[outputs] = v >> 16;
            } else {
                int stride = lanes / 32;
                data[(idx / stride * outputs + j) * stride + idx % stride] = v;
            }
        }
    };
    __device__ Slot operator[](int j) const { return {data, lanes, outputs, idx, j}; }
};
#include "ordinary.cuh"
#include "weighted.cuh"

#define TRACE(name, family)                                                                       \
    extern "C" __global__ void trace_##name(const unsigned short *io, Word *w, Word *v,            \
                                             Word *out, int lanes) {                              \
        using namespace family::name;                                                             \
        int idx = BLOCK_X * 32 + THREAD_X;                                                   \
        int off = BLOCK_X * n * 32 + THREAD_X;                                               \
        eval<Word>({io, lanes, inputs, idx}, {w + off}, {v + off}, {out, lanes, outputs, idx});   \
    }
#include "traces.inc"
