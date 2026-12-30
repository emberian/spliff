// PM60 specialization of the app's two-tile INT8 block product.
// Isolate CUDA headers from the host prover and its full-width integers.
#include <cuda_runtime.h>
using W = unsigned;
using U = unsigned long long;
using S = long long;
#define FN __device__ __forceinline__
#define ENTRY extern "C" __global__ void
#define IDX int(blockIdx.x * blockDim.x + threadIdx.x)
constexpr U P = (1ull << 60) - 399;
FN U canon(U a) { return min(a, a - P); }
FN U norm(U a) { return canon((a & ((1ull << 60) - 1)) + 399 * (a >> 60)); }
// Byte accumulator pairs are < 2^32. The largest offset is 48, so
// at most twenty bits wrap around and multiplication by 399 fits.
FN U radix(U a, int b) {
    return canon(((a << b) & ((1ull << 60) - 1)) + 399 * (a >> (60 - b)));
}
#include "image_mma.cuh"
#include "../imma.cuh"

namespace {
struct Buffer {
    void *p = nullptr;
    ~Buffer() { if (p) cudaFree(p); }
    template<class T> T *as() { return static_cast<T *>(p); }
};
}
#define RV_TRY(call) do { cudaError_t code = (call); if (code != cudaSuccess) return cudaGetErrorString(code); } while (0)
extern "C" const char *pm60_commit(const void *key, const void *basis, const void *packed, void *out, int blocks) {
    Buffer coeff, plan, expanded[2], src, partial, dst, overflow;
    constexpr int keyBytes = 20*1024*64*8, planBytes = (729+24)*8;
    size_t inputBytes = size_t(blocks)*256*65536/8;
    size_t outputBytes = size_t(blocks)*256*20*64*4*2;
    RV_TRY(cudaMalloc(&coeff.p, keyBytes));
    RV_TRY(cudaMalloc(&plan.p, planBytes));
    RV_TRY(cudaMalloc(&src.p, inputBytes));
    RV_TRY(cudaMalloc(&dst.p, outputBytes));
    RV_TRY(cudaMalloc(&partial.p, 256*27*8*tileSize*8));
    RV_TRY(cudaMalloc(&overflow.p, 4));
    RV_TRY(cudaMemset(overflow.p, 0, 4));
    RV_TRY(cudaMemcpy(coeff.p, key, keyBytes, cudaMemcpyHostToDevice));
    RV_TRY(cudaMemcpy(plan.p, basis, planBytes, cudaMemcpyHostToDevice));
    RV_TRY(cudaMemcpy(src.p, packed, inputBytes, cudaMemcpyHostToDevice));
    for (W k = 0; k < 2; ++k) {
        RV_TRY(cudaMalloc(&expanded[k].p, 729*32*tilePairs*128*4));
        rv_expand_imma<<<dim3(2,729,tileRows),128>>>(coeff.as<U>(), plan.as<U>(), expanded[k].as<W>(),
                                                       make_uint4(tileRows*k,20,0,0));
        RV_TRY(cudaGetLastError());
    }
    W tiles = blocks * 16;
    for (W first = 0; first < tiles; first += 256) {
        W count = tiles-first < 256 ? tiles-first : 256;
        for (W k = 0; k < 2; ++k) {
            rv_imma<<<dim3(count,27),288>>>(src.as<U>(), expanded[k].as<W>(), plan.as<U>(), partial.as<U>(),
                                             make_uint4(blocks,0,0,first));
            RV_TRY(cudaGetLastError());
            rv_interpolate<<<count*8*tileRows,128>>>(partial.as<U>(), plan.as<U>(), dst.as<short>(), overflow.as<W>(),
                                                       make_uint4(20,tileRows*k,0,first));
            RV_TRY(cudaGetLastError());
        }
    }
    W error;
    RV_TRY(cudaMemcpy(&error, overflow.p, 4, cudaMemcpyDeviceToHost));
    if (error) return "PM60 block digit overflow";
    RV_TRY(cudaMemcpy(out, dst.p, outputBytes, cudaMemcpyDeviceToHost));
    return nullptr;
}
