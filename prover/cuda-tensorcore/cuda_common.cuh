#pragma once
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <mma.h>
#include "ntt.hpp"
#include "io.hpp"
#define CU(x)                                                                                           \
    do {                                                                                                \
        cudaError_t err_ = (x);                                                                         \
        if (err_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(err_));        \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)
#define BL(x)                                                                                           \
    do {                                                                                                \
        auto err_ = (x);                                                                                \
        if (err_ != CUBLAS_STATUS_SUCCESS) {                                                            \
            fprintf(stderr, "%s:%d %s: cuBLAS error %d\n", __FILE__, __LINE__, #x, int(err_));          \
            abort();                                                                                    \
        }                                                                                               \
    } while (0)
static void syncGPU() {
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
}
template <class U> struct Dev {
    U *p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count = 0) : n(count) {
        if (n)
            CU(cudaMalloc(&p, size()));
    }
    Dev(const Dev &) = delete;
    ~Dev() {
        if (p)
            CU(cudaFree(p));
    }
    void put(const U *src, size_t count = 0, size_t start = 0) {
        if (!count)
            count = n;
        CHECK(count + start <= n);
        CU(cudaMemcpy(p + start, src, count * sizeof(U), cudaMemcpyHostToDevice));
    }
    void get(U *dst, size_t count = 0) const {
        if (!count)
            count = n;
        CHECK(count <= n);
        CU(cudaMemcpy(dst, p, count * sizeof(U), cudaMemcpyDeviceToHost));
    }
    void clear() { CU(cudaMemset(p, 0, size())); }
    size_t size() const { return n * sizeof(U); }
};
static double med(vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
template <class Func>
static double timeCase(const char *name, const char *algorithm, Func fn, int trials = 5) {
    vector<double> v;
    fn();
    syncGPU();
    printf("MICRO %s %s", name, algorithm);
    for (int i = 0; i < trials; i++) {
        double start = ms();
        fn();
        syncGPU();
        v.push_back(ms() - start);
        printf(" %.5f", v.back());
    }
    printf("\n");
    return med(v);
}
// Small device-to-host results must not queue behind the large W' transfer.
// Compile the first measurement configuration with -DREFERENCE_IO.
#ifdef REFERENCE_IO
template <class U> using Response = Dev<U>;
#else
template <class U> struct Response {
    U *host, *p;
    size_t n;
    explicit Response(size_t n) : n(n) {
        CU(cudaHostAlloc(&host, n * sizeof(U), cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&p, host, 0));
    }
    Response(const Response &) = delete;
    ~Response() { CU(cudaFreeHost(host)); }
    void get(U *dst) const {
        CU(cudaStreamSynchronize(0));
        memcpy(dst, host, n * sizeof(U));
    }
};
#endif
