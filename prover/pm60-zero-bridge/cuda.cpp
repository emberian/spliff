#include "gpu.hpp"
#include <cuda.h>
static void cu(CUresult e) {
    if (e != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(e, &msg);
        throw std::runtime_error(msg ? msg : "CUDA");
    }
}
struct Cuda : PackedCommit {
    CUcontext context;
    CUmodule module;
    CUfunction dot, pop;
    CUdeviceptr x, y, key, out;
    vector<i32> planes = vector<i32>(PANEL * RANK * D * 8);
    explicit Cuda(const Key &k) {
        cu(cuInit(0));
        CUdevice device;
        cu(cuDeviceGet(&device, 0));
        char name[256];
        cu(cuDeviceGetName(name, 256, device));
        fprintf(stderr, "%s\n", name);
        cu(cuDevicePrimaryCtxRetain(&context, device));
        cu(cuCtxSetCurrent(context));
        cu(cuModuleLoad(&module, "tensor.cubin"));
        cu(cuModuleGetFunction(&dot, module, "commit60"));
        cu(cuModuleGetFunction(&pop, module, "binary60"));
        auto a = pack_key(k);
        cu(cuMemAlloc(&key, a.size() * 4));
        cu(cuMemcpyHtoD(key, a.data(), a.size() * 4));
        cu(cuMemAlloc(&x, 1024 * L * 8));
        cu(cuMemAlloc(&y, 16 * L * 8));
        cu(cuMemAlloc(&out, planes.size() * 4));
    }
    ~Cuda() {
        cuMemFree(out);
        cuMemFree(y);
        cuMemFree(x);
        cuMemFree(key);
        cuModuleUnload(module);
        cuDevicePrimaryCtxRelease(0);
    }
    void commit(const u64 *w, Image *c) override {
        cu(cuMemcpyHtoD(x, w, PANEL * L * 8));
        void *args[] = {&x, &key, &out};
        cu(cuLaunchKernel(dot, 16, 16, 5, 128, 1, 1, 0, nullptr, args, nullptr));
        cu(cuMemcpyDtoH(planes.data(), out, planes.size() * 4));
        combine(planes.data(), c);
    }
    void counts(const u64 *a, int n, const u64 *b, int m, u32 *o, bool gram) override {
        check(n <= 1024 && (gram ? a == b && n == m : m == 16), "CUDA shape");
        cu(cuMemcpyHtoD(x, a, n * L * 8));
        if (!gram)
            cu(cuMemcpyHtoD(y, b, m * L * 8));
        void *args[] = {&x, gram ? &x : &y, &out, &m};
        cu(cuLaunchKernel(pop, n / 16, m / 16, 1, 64, 1, 1, 0, nullptr, args, nullptr));
        cu(cuMemcpyDtoH(o, out, n * m * 4));
    }
};
Backend *make_gpu(const Key &a) {
    return new Cuda(a);
}
