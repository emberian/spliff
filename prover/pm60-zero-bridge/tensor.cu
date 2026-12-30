using U = unsigned int;
using Bits = unsigned long long;

__device__ __forceinline__ U expand(U bits, U negative) {
    U bytes = (bits & 15) * 0x00204081u & 0x01010101u;
    U mask = ((negative & 15) * 0x00204081u & 0x01010101u) * 255u;
    return bytes | ((bytes & mask) * 254u);
}
extern "C" __global__ void commit60(const Bits *w, const U *key, int *out) {
    // Warp = 16 witness columns x 4 key rows x 8 planes.
    int g = (threadIdx.x % 32) / 4, t = threadIdx.x % 4;
    int rank = blockIdx.z * 4;
    int col = blockIdx.x * 16 + g;
    int d = blockIdx.y * 4 + threadIdx.x / 32;
    int acc[4][4] = {};
    Bits neg = ~1ull << d;
    for (int r = 0; r < 1024; r++) {
        Bits x = __brevll(w[col * 1024 + r]), y = __brevll(w[(col + 8) * 1024 + r]);
        x = (x << (d + 1) % 64) | (x >> (63 - d));
        y = (y << (d + 1) % 64) | (y >> (63 - d));
#pragma unroll
        for (int h = 0; h < 2; h++) {
            U a[4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int k = h * 32 + i * 16 + 4 * t;
                a[2 * i] = expand(U(x >> k), U(neg >> k));
                a[2 * i + 1] = expand(U(y >> k), U(neg >> k));
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto b = key + (((rank + j) * 1024 + r) * 8 + g) * 16 + h * 8 + t;
                auto c = acc[j];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[4]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++)
            out[(((col + 8 * (i >> 1)) * 20 + rank + j) * 64 + d) * 8 + 2 * t + (i & 1)] = acc[j][i];
}

extern "C" __global__ void binary60(const U *x, const U *y, U *out, int m) {
    int row = blockIdx.x * 16 + threadIdx.x / 4;
    int col = blockIdx.y * 16 + (threadIdx.x / 4) % 8, t = threadIdx.x % 4;
    int a[2][2] = {};
    for (int j = t; j < 2048; j += 4) {
        U u = x[row * 2048 + j];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            auto v = y[(col + 8 * i) * 2048 + j];
            asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                         "{%0,%1},{%2},{%3},{%0,%1};"
                         : "+r"(a[i][0]), "+r"(a[i][1])
                         : "r"(u), "r"(v));
        }
    }
    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 2; k++)
            out[row * m + blockIdx.y * 16 + 8 * i + 2 * t + k] = a[i][k];
}
