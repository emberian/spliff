#pragma once
#include "cuda_common.cuh"
__constant__ u32 shaK[64];
__constant__ u64 simK[68];
__device__ __forceinline__ u32 rr(u32 x, int n) {
    return __funnelshift_r(x, x, n);
}
__device__ __forceinline__ u32 majority(u32 x, u32 y, u32 z) {
    return (x & y) | ((x ^ y) & z);
}
// Each warp executes 32 independent permutations for one column.
// Interleaved pairs follow the affine DAG's carry/choose/SIMON bit order.
struct Emit {
    u32 *w, *v;
    int stride, idx;
    __device__ __noinline__ void emit(u32 x, u32 y, int off = 0, int step = 1) {
        int l = threadIdx.x % 32;
        u32 a = 0, b = 0;
#pragma unroll
        for (int j = 0; j < 32; j++) {
            u32 p = __ballot_sync(~0u, (x >> j) & 1), q = __ballot_sync(~0u, (y >> j) & 1);
            if (l == j) {
                a = p;
                b = q;
            }
        }
        int i = (idx + off + l * step) * stride;
        w[i] = a;
        v[i] = b;
    }
    __device__ void word(u32 a, u32 b) {
        emit(a, b);
        idx += 32;
    }
    __device__ void two(u32 a, u32 b, u32 c, u32 d) {
        emit(a, b, 0, 2);
        emit(c, d, 1, 2);
        idx += 64;
    }
    __device__ u32 plus(u32 x, u32 y) {
        u32 s = x + y;
        word(majority(x, y, ~s), s);
        return s;
    }
    __device__ u32 xr(u32 x, u32 y, int n) {
        word(x & y, x ^ y);
        return rr(x ^ y, n);
    }
    __device__ u32 xor3(u32 x, u32 y, u32 z) {
        u32 s = x ^ y ^ z;
        word(majority(x, y, z), s);
        return s;
    }
    __device__ __noinline__ u32 skip(u32 a, u32 b, u32 c, u32 d, u32 e) {
        u32 low = 0, high = 0, lo = 0, hi = 0, prev = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            u32 sum = ((a >> i) & 1) + ((b >> i) & 1) + ((c >> i) & 1) + ((d >> i) & 1) +
                      ((e >> i) & 1) + lo + hi;
            lo = (sum >> 1) & 1;
            hi = prev;
            prev = sum >> 2;
            low |= lo << i;
            high |= prev << i;
        }
        u32 s = a + b + c + d + e;
        two(low, low, high, s);
        return s;
    }
};
template <int Type>
__global__ void generate(const u32 *input, u32 *w, u32 *v, int lanes, int n, int width) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int off = (id / 32) * n;
    Emit out{w + off, v + off, 1, 0};
    const u32 *in = input + id * width;
    if constexpr (Type == 2) {
        u64 x = in[0] | (u64(in[1]) << 32), y = in[2] | (u64(in[3]) << 32);
        for (int r = 0; r < 68; r++) {
            u64 a = (x << 1) | (x >> 63), b = (x << 8) | (x >> 56), c = (x << 2) | (x >> 62), p = a & b;
            u64 g = (y & p) | ((y ^ p) & c), z = y ^ p ^ c;
            out.two(p, a ^ b, g, z);
            out.two(p >> 32, (a ^ b) >> 32, g >> 32, z >> 32);
            y = x;
            x = z ^ simK[r];
        }
    } else {
        u32 st[16], m[16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            st[i] = in[i];
            out.word(st[i], st[i]);
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            m[i] = in[8 + i];
            out.word(m[i], m[i]);
        }
        if constexpr (Type == 1) {
            st[8] = 0x6a09e667;
            st[9] = 0xbb67ae85;
            st[10] = 0x3c6ef372;
            st[11] = 0xa54ff53a;
            st[12] = 0;
            st[13] = 0;
            st[14] = 64;
            st[15] = 11;
            int perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
            for (int r = 0; r < 7; r++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int j = i % 4, l = i / 4;
                    u32 &a = st[j], &b = st[4 + (j + l) % 4], &c = st[8 + (j + 2 * l) % 4],
                        &d = st[12 + (j + 3 * l) % 4];
                    a = out.plus(out.plus(a, b), m[2 * i]);
                    d = out.xr(d, a, 16);
                    c = out.plus(c, d);
                    b = out.xr(b, c, 12);
                    a = out.plus(out.plus(a, b), m[2 * i + 1]);
                    d = out.xr(d, a, 8);
                    c = out.plus(c, d);
                    b = out.xr(b, c, 7);
                }
                u32 p[16];
#pragma unroll
                for (int j = 0; j < 16; j++)
                    p[j] = m[perm[j]];
#pragma unroll
                for (int j = 0; j < 16; j++)
                    m[j] = p[j];
            }
            for (int i = 0; i < 8; i++)
                out.xr(st[i], st[i + 8], 0);
        } else {
            u32 a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
            for (int i = 0; i < 64; i++) {
                if (i >= 16) {
                    out.idx = 768 + 128 * (i - 16);
                    u32 u = m[(i - 15) & 15], v0 = m[(i - 2) & 15];
                    u32 x = out.xor3(rr(u, 7), rr(u, 18), u >> 3);
                    u32 y = out.xor3(rr(v0, 17), rr(v0, 19), v0 >> 10);
                    m[i & 15] = out.skip(m[i & 15], x, m[(i - 7) & 15], y, 0);
                }
                out.idx = (216 + i * 10) * 32;
                u32 x = out.xor3(rr(e, 6), rr(e, 11), rr(e, 25));
                out.two(e & f, e ^ f, ~e & g, ~e ^ g);
                u32 tmp = out.skip(h, x, (e & f) | (~e & g), m[i & 15], shaK[i]);
                u32 y = out.xor3(rr(a, 2), rr(a, 13), rr(a, 22));
                u32 maj = majority(a, b, c);
                out.word(maj, a ^ b ^ c);
                u32 u = out.plus(y, maj), en = out.plus(d, tmp), an = out.plus(tmp, u);
                h = g;
                g = f;
                f = e;
                e = en;
                d = c;
                c = b;
                b = a;
                a = an;
            }
            u32 z[8] = {a, b, c, d, e, f, g, h};
            for (int i = 0; i < 8; i++)
                out.plus(z[i], st[i]);
        }
    }
}
template <int G> __global__ void retile(const u32 *src, u32 *dst, int n) {
    __shared__ u32 block[G][32 + 32 / G];
    int t = threadIdx.x, base = blockIdx.x * 32;
    int col = blockIdx.y;
    block[t / 32][t % 32] = src[(col * G + t / 32) * n + base + t % 32];
    __syncthreads();
    dst[(col * n + base) * G + t] = block[t % G][t / G];
}
struct TraceGPU {
    const Statement &s;
    Dev<u32> in, w, v, tmp;
    explicit TraceGPU(const Statement &s)
        : s(s), in(s.count() * s.inputs / 32), w(s.m * 8), v(s.m * 8), tmp(s.m * 16) {
        CU(cudaMemcpyToSymbol(shaK, RC, sizeof(RC)));
        CU(cudaMemcpyToSymbol(simK, RK.data(), sizeof(RK)));
        vector<u32> x(in.n);
        par(s.count(), [&](int i) {
            for (int j = 0; j < s.inputs; j++) {
                int c = i / s.lanes, l = i % s.lanes;
                u64 b = s.pub[(c * (s.inputs + s.outputs) + j) * s.words + l / 64];
                x[(i * s.inputs + j) / 32] |= u32((b >> (l % 64)) & 1) << (j % 32);
            }
        });
        in.put(x.data());
    }
    void run() {
        auto fn = s.sim ? generate<2> : s.blake ? generate<1> : generate<0>;
        fn<<<s.count() / 64, 64>>>(in.p, tmp.p, tmp.p + w.n, s.lanes, s.n, s.inputs / 32);
        auto tile = s.lanes == 64 ? retile<2> : retile<8>;
        tile<<<dim3(s.n / 32, K), s.lanes>>>(tmp.p, w.p, s.n);
        tile<<<dim3(s.n / 32, K), s.lanes>>>(tmp.p + w.n, v.p, s.n);
    }
    void check() {
        Shared<u32> a(w.n), b(w.n), tmp(w.n);
        trace(s, a, b);
        w.get(tmp.p);
        CHECK(!memcmp(a.p, tmp.p, w.size()));
        v.get(tmp.p);
        CHECK(!memcmp(b.p, tmp.p, w.size()));
        printf("TRACE %s matched %zu W,V bits against CPU with scalar public output checks\n", s.name(),
               w.size() * 16);
    }
};
