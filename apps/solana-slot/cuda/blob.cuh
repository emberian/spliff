#pragma once
// Match bind_blob's independent 64 KiB BLAKE3 hashes. Each hash starts
// with a 15-byte domain (including NUL) and a little-endian u64 index.
// The extra 23 bytes occupy the 65th leaf of the BLAKE3 tree.
namespace blob {
struct Chain {
    W x[8];
};
FN Chain initial() {
    return {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
}
FN Chain compress(Chain cv, const W *m, W index, W length, W flags) {
    W s[16];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        s[j] = cv.x[j];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        s[8 + j] = initial().x[j];
    s[12] = index;
    s[13] = 0;
    s[14] = length;
    s[15] = flags;
#pragma unroll
    for (int r = 0; r < 7; r++)
#pragma unroll
        for (int h = 0; h < 8; h++) {
            int j = h % 4, v = h / 4;
            mix32(s[j], s[4 + (j + v) % 4], s[8 + (j + 2 * v) % 4], s[12 + (j + 3 * v) % 4],
                  m[message_word(r, 2 * h)], m[message_word(r, 2 * h + 1)]);
        }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        cv.x[j] = s[j] ^ s[j + 8];
    return cv;
}
FN Chain parent(Chain a, Chain b, W flags) {
    W m[16];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        m[i] = a.x[i];
        m[8 + i] = b.x[i];
    }
    return compress(initial(), m, 0, 64, flags);
}
ENTRY bind_chunks(const W *input, Chain *result, uint4 domain) {
    int t = threadIdx.x;
    auto src = input + blockIdx.x * 16384;
    Chain cv = initial();
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        int first = 256 * t + k * 16 - 6;
        W m[16];
        if (first < 0) {
            m[0] = domain.x;
            m[1] = domain.y;
            m[2] = domain.z;
            m[3] = domain.w | (blockIdx.x << 24);
            m[4] = blockIdx.x >> 8;
            m[5] = src[0] << 24;
#pragma unroll
            for (int i = 6; i < 16; i++)
                m[i] = __funnelshift_r(src[i - 6], src[i - 5], 8);
        } else {
#pragma unroll
            for (int i = 0; i < 16; i++)
                m[i] = __funnelshift_r(src[first + i], src[first + i + 1], 8);
        }
        cv = compress(cv, m, t, 64, k == 0 ? 1 : k == 15 ? 2 : 0);
    }
    __shared__ Chain tree[64];
    for (int step = 1; step < 64; step *= 2) {
        tree[t] = cv;
        __syncthreads();
        if (!(t % (2 * step)))
            cv = parent(cv, tree[t + step], 4);
        __syncthreads();
    }
    if (!t) {
        W m[16]{};
#pragma unroll
        for (int i = 0; i < 5; i++)
            m[i] = __funnelshift_r(src[16378 + i], src[16379 + i], 8);
        m[5] = src[16383] >> 8;
        result[blockIdx.x] = parent(cv, compress(initial(), m, 64, 23, 3), 4 | 8);
    }
}
} // namespace blob
