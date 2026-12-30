#include <cstring>
#include "field.cuh"
#include "leaf.cuh"
#include "shared_b4.cuh"
#include "b4_tile.cuh"

// A single prover owns this workspace. All offsets within a call are
// stream ordered. Grow on demand up to the largest live tile of each kind.
struct Buffer {
    void *p = nullptr;
    size_t capacity = 0;
    cudaError_t reserve(size_t bytes) {
        if (capacity >= bytes) return cudaSuccess;
        if (p) {
            auto status = cudaFree(p);
            if (status != cudaSuccess) return status;
            p = nullptr;
            capacity = 0;
        }
        auto status = cudaMalloc(&p,bytes);
        if (status == cudaSuccess) capacity = bytes;
        return status;
    }
    cudaError_t upload(const void *src, size_t bytes) {
        auto status = reserve(bytes);
        return status == cudaSuccess ? cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice) : status;
    }
    template<class A> A *as() const { return static_cast<A *>(p); }
};
static Buffer input, second, third, fourth, result, aux;
#define TRY(call) do { auto status = (call); if (status != cudaSuccess) return int(status); } while (0)
#define API extern "C" __declspec(dllexport) int
static int download(void *dst, size_t bytes) {
    TRY(cudaGetLastError());
    return int(cudaMemcpy(dst,result.p,bytes,cudaMemcpyDeviceToHost));
}

API osakaB4(const void *w, int cols, void *out, const void *roots,
            const void *packedKey, const void *lut) {
    static Buffer key, table;
    static bool ready = false;
    if (!ready) {
        TRY(cudaMemcpyToSymbol(tw,roots,sizeof(tw)));
        TRY(key.upload(packedKey,2*256*8*4*32*sizeof(uint2)));
        TRY(table.upload(lut,2*16*512*sizeof(W)));
        ready = true;
    }
    size_t bytes = size_t(cols)*2048*sizeof(W);
    size_t len = size_t(cols)*Rank*512*sizeof(W);
    TRY(input.upload(w,bytes));
    TRY(aux.reserve(bytes));
    TRY(result.reserve(len));
    b4Pack<<<cols*4,256>>>(input.as<uint4>(),aux.as<uint2>());
    b4tile::b4Product<<<dim3(cols/16,16,2),512>>>(aux.as<uint2>(),key.as<uint2>(),
                                                 table.as<W>(),result.as<W>());
    if (!out) return int(cudaGetLastError()); // osakaImage consumes result
    return download(out,len);
}

#include "image.cuh"

// The prover stores packed epochs in ordinary, pageable memory. Two
// staging buffers let the CPU fill one strip while the other stream runs
// its upload, tensor core product and download. No caller-owned memory
// remains in flight when this function returns.
struct BinLane {
    static constexpr int width = 1024;
    static constexpr size_t inBytes = 2048*sizeof(W), outBytes = 256*sizeof(W);
    cudaStream_t stream = nullptr;
    unsigned char *host = nullptr;
    Buffer src, dst;

    int init() {
        if (!stream) TRY(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        if (!host) TRY(cudaMallocHost(&host,width*(inBytes+outBytes)));
        TRY(src.reserve(width*inBytes));
        TRY(dst.reserve(width*outBytes));
        return 0;
    }
    int submit(const unsigned char *w, int n, const W *key) {
        std::memcpy(host,w,n*inBytes);
        TRY(cudaMemcpyAsync(src.p,host,n*inBytes,cudaMemcpyHostToDevice,stream));
        tensorBin<<<dim3(n/128,4),128,0,stream>>>(src.as<W>(),key,dst.as<W>());
        TRY(cudaGetLastError());
        TRY(cudaMemcpyAsync(host+width*inBytes,dst.p,n*outBytes,cudaMemcpyDeviceToHost,stream));
        return 0;
    }
    int collect(unsigned char *out, int n) {
        TRY(cudaStreamSynchronize(stream));
        std::memcpy(out,host+width*inBytes,n*outBytes);
        return 0;
    }
};

API osakaBin(const void *w, int cols, const void *key, void *out) {
    if (cols <= 0 || cols%128) return int(cudaErrorInvalidValue);
    static BinLane lanes[2];
    constexpr int chunk = BinLane::width;
    const int count = (cols+chunk-1)/chunk;
    for (auto &lane : lanes) TRY(lane.init());
    TRY(second.upload(key,2*256*2048*sizeof(W)));
    // A pageable host-to-device copy may return after staging. Wait for
    // the default stream before either nonblocking stream reads the key.
    TRY(cudaStreamSynchronize(nullptr));
    for (int i = 0; i < count+2; ++i) {
        auto &lane = lanes[i%2];
        if (i >= 2) {
            int col = (i-2)*chunk, n = cols-col;
            TRY(lane.collect(static_cast<unsigned char *>(out)+col*BinLane::outBytes,
                             n < chunk ? n : chunk));
        }
        if (i < count) {
            int col = i*chunk, n = cols-col;
            TRY(lane.submit(static_cast<const unsigned char *>(w)+col*BinLane::inBytes,
                            n < chunk ? n : chunk,second.as<W>()));
        }
    }
    return 0;
}

API osakaGram(const void *v, int rows, void *out) {
    constexpr size_t len = K*K*sizeof(W);
    TRY(input.upload(v,size_t(K)*rows/8));
    TRY(result.reserve(len));
    TRY(cudaMemset(result.p,0,len));
    tensorGram<<<dim3(2,2,128),128>>>(input.as<W>(),result.as<W>(),rows/32,K);
    symmetrize<<<K,256>>>(result.as<W>(),K);
    return download(out,len);
}

ENTRY interleave(const int *z, int *dst, int rows) {
    int i = IDX;
    dst[i] = z[(i%T)*rows+i/T];
}
API osakaFold(const void *w, int rows, int stride, const void *a, void *out) {
    size_t len = size_t(rows)*T*sizeof(int);
    TRY(input.reserve(size_t(K)*rows/8));
    TRY(cudaMemcpy2D(input.p,rows/8,w,stride*sizeof(W),rows/8,K,cudaMemcpyHostToDevice));
    TRY(second.upload(a,K/4*24*sizeof(W)));
    TRY(aux.reserve(len));
    TRY(result.reserve(len));
    foldBits<<<rows/1024,256>>>(input.as<W>(),second.as<W>(),aux.as<int>(),rows/32);
    interleave<<<rows*T/256,256>>>(aux.as<int>(),result.as<int>(),rows);
    return download(out,len);
}

ENTRY pairs(const F *in, int n, F x, F *out) {
    int i = IDX;
    if (i < n) out[i] = in[2*i]+(in[2*i+1]-in[2*i])*x;
}
API osakaPairs(const void *v, int count, const void *arg, void *out) {
    size_t len = size_t(count)*sizeof(F);
    TRY(input.upload(v,2*len));
    TRY(result.reserve(len));
    pairs<<<(count+255)/256,256>>>(input.as<F>(),count,*static_cast<const F *>(arg),result.as<F>());
    return download(out,len);
}

struct Cubic { F c0,c1,c2,c3; };
ENTRY bus(const F *h, const F *tup, const F *m, const F *eq, int n,
          F zeta, F channel, F eta, Cubic *out) {
    Cubic s{};
    for (int i = IDX; i < n; i += blockDim.x*gridDim.x) {
        int j = 2*i;
        F a = h[j], da = h[j+1]-a, b = zeta-tup[j], db = tup[j]-tup[j+1];
        F e = eq[j], de = eq[j+1]-e;
        F q0 = a*b-m[j], q1 = a*db+da*b-(m[j+1]-m[j]), q2 = da*db;
        s.c0 = s.c0 + channel*a + eta*(e*q0);
        s.c1 = s.c1 + channel*da + eta*(e*q1+de*q0);
        s.c2 = s.c2 + eta*(e*q2+de*q1);
        s.c3 = s.c3 + eta*(de*q2);
    }
    Cubic sum{warpSum(s.c0),warpSum(s.c1),warpSum(s.c2),warpSum(s.c3)};
    if (threadIdx.x%32 == 0) out[IDX/32] = sum;
}
API osakaBus(const void *h, const void *tup, const void *m, const void *eq, int n,
             const void *zeta, const void *channel, const void *eta, void *out) {
    size_t bytes = size_t(2)*n*sizeof(F);
    constexpr size_t len = 256*4*sizeof(Cubic);
    TRY(input.upload(h,bytes));
    TRY(second.upload(tup,bytes));
    TRY(third.upload(m,bytes));
    TRY(fourth.upload(eq,bytes));
    TRY(result.reserve(len));
    bus<<<256,128>>>(input.as<F>(),second.as<F>(),third.as<F>(),fourth.as<F>(),n,
        *static_cast<const F *>(zeta),*static_cast<const F *>(channel),
        *static_cast<const F *>(eta),result.as<Cubic>());
    return download(out,len);
}
