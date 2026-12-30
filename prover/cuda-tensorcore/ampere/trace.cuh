#pragma once
#include <cuda/std/array>
#include <cuda/std/utility>
namespace trace_cuda {
using u32 = unsigned;
using u64 = unsigned long long;
using cuda::std::array;
enum Kind { SHA16, SHA64, SIMON, BLAKE };
struct Packed {
    using X = unsigned;
    int inputs, outputs, lanes, gates;
    const unsigned short *io;
    W *w, *v, *bad, *result;
    int idx = 0;
    FN X zero() { return 0; }
    FN X bit(bool b) { return b ? ~0u : 0u; }
    FN X neg(X x) { return ~x; }
    FN X either(X a, X b) { return a | b; }
    FN X get(int j) {
        if (lanes == 16) {
            auto p = io + 2 * IDX * inputs + j;
            return W(p[0]) | (W(p[inputs]) << 16);
        }
        int stride = lanes / 32;
        int i = IDX / stride * inputs * stride + j * stride + IDX % stride;
        return reinterpret_cast<const W *>(io)[i];
    }
    // A warp traces 1,024 records. Adjacent lanes store a complete
    // 128-byte plane, even for the two-column SHA16/K1024 packing.
    FN void emit(X a, X b) {
        int i = (IDX / 32 * gates + idx++) * 32 + threadIdx.x % 32;
        w[i] = a;
        v[i] = b;
    }
    FN X input(int j, bool commit) {
        X x = get(j);
        if (commit)
            emit(x, x);
        return x;
    }
    FN cuda::std::pair<X, X> gate(X a, X b, X c = 0) {
        X carry = (a & b) | ((a ^ b) & c), lo = a ^ b ^ c;
        emit(carry, lo);
        return {carry, lo};
    }
    FN array<X, 3> skip(X a, X b, X c, X d, X e, X f, X g) {
        X u = a ^ b ^ c, v0 = d ^ e ^ f;
        X a1 = (a & b) | ((a ^ b) & c), b1 = (d & e) | ((d ^ e) & f);
        X c1 = (u & v0) | ((u ^ v0) & g);
        X lo = a1 ^ b1 ^ c1, hi = (a1 & b1) | ((a1 ^ b1) & c1), sum = u ^ v0 ^ g;
        emit(lo, lo);
        emit(hi, sum);
        return {lo, hi, sum};
    }
    FN void output(X x, int j) {
        j -= inputs;
        if (lanes == 16) {
            auto p = reinterpret_cast<unsigned short *>(result) + 2 * IDX * outputs + j;
            p[0] = x;
            p[outputs] = x >> 16;
        } else {
            int stride = lanes / 32;
            result[IDX / stride * outputs * stride + j * stride + IDX % stride] = x;
        }
    }
};
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr))                                                                               \
            atomicOr(q.bad, 2u);                                                                   \
    } while (0)
#include "trace.inc"
#undef CHECK
ENTRY traceBits(const unsigned short *io, W *w, W *v, W *bad, W *result, int kind, int inputs,
                int outputs, int lanes, int gates) {
    Packed q{inputs, outputs, lanes, gates, io, w, v, bad, result};
    circuit(q, Kind(kind));
}

ENTRY traceCheck(const W *result, const W *expected, W *bad) {
    if (result[IDX] != expected[IDX])
        atomicOr(bad, 1u);
}

// Convert a 32-gate tile to the column-major order of the commitment.
// Write every padding word here so the packed buffers need no memset.
template <int Lanes> __device__ void transpose(const W *src, W *dst, int gates, int pitch) {
    __shared__ W tile[32][33];
    int l = threadIdx.x % 32, warp = threadIdx.x / 32;
    int first = 32 * blockIdx.x;
#pragma unroll
    for (int j = warp; j < 32; j += 8)
        tile[j][l] = first + j < gates ? src[(blockIdx.y * gates + first + j) * 32 + l] : 0;
    __syncthreads();
#pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) {
        if constexpr (Lanes == 16) {
            int c = i / 16, j = i % 16 * 2;
            W a = tile[j][c / 2], b = tile[j + 1][c / 2];
            dst[(blockIdx.y * 64 + c) * pitch + first / 2 + j / 2] =
                __byte_perm(a, b, (c & 1) ? 0x7632 : 0x5410);
        } else {
            constexpr int width = Lanes / 32;
            int c = i / (32 * width), j = i / width % 32, k = i % width;
            dst[(blockIdx.y * (32 / width) + c) * pitch + (first + j) * width + k] =
                tile[j][c * width + k];
        }
    }
}
ENTRY traceLayout(const W *src, W *dst, int gates, int pitch, int lanes) {
    if (lanes == 16)
        transpose<16>(src, dst, gates, pitch);
    else if (lanes == 64)
        transpose<64>(src, dst, gates, pitch);
    else
        transpose<256>(src, dst, gates, pitch);
}
} // namespace trace_cuda
