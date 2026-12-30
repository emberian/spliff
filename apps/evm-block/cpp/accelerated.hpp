#pragma once
#include "zk_spliff_pcs.hpp"
#ifdef PROVER
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace zkevm {

// A block column stores 256 rings of 256 bits each. Ring indices refer to
// the original column even when the list of nonzero rings is compacted.
inline bool zeroRing256(const u32 *w) {
#ifdef __APPLE__
    return vmaxvq_u32(vorrq_u32(vld1q_u32(w), vld1q_u32(w + 4))) == 0;
#else
    auto v = _mm256_loadu_si256((const __m256i *)w);
    return _mm256_testz_si256(v,v);
#endif
}

// For sparse blocks accumulate only nonzero input rings in the key's NTT
// basis. The original coefficient and frequency indices are preserved.
inline void commitSparseB4(const spliff::SharedBlockB4Key &key, const u32 *bits,
                           int columns, u32 *out) {
    par(columns, [&](int col) {
        const u32 *w = bits + size_t(col) * (H_BLK / 32);
        u32 *dst = out + size_t(col) * key.cw;
        std::fill_n(dst, key.cw, 0u);
        for (int r = 0; r < H_BLK / 256; ++r) {
            const u32 *src = w + 8 * r;
            if (zeroRing256(src)) continue;
            for (int pi = 0; pi < 2; ++pi) {
                u32 f[256];
                for (int i = 0; i < 256; ++i)
                    f[i] = (src[i / 32] >> (i % 32)) & 1;
                key.ntt[pi].forward(f);
                const u32 *a = key.freq.data() + (pi * 256 + r) * key.row_elems;
                u32 *c = dst + pi * key.row_elems;
                const u32 p = spliff::P_B4[pi];
                for (int i = 0; i < key.row_elems; ++i)
                    c[i] = u32((u64(f[i % 256]) * a[i] + c[i]) % p);
            }
        }
    });
}

#ifdef __APPLE__
inline void unpackRing256(const u32 *src, float *dst) {
    for (int i = 0; i < 256; ++i)
        dst[i] = float((src[i / 32] >> (i % 32)) & 1);
}

// Compact only the nonzero columns at each original ring index. Each
// SGEMM result is an integer in [-256,256]. Accumulate in i32 across rings.
inline void projectBlas(const spliff::SharedBlockBin1 &key, const u32 *bits,
                        int columns, i32 *out) {
    constexpr int stride = H_BLK / 32;
    vector<float> w(size_t(columns) * 256), j(BIN1_ROWS * 256);
    vector<float> y(size_t(columns) * BIN1_ROWS);
    vector<int> live(columns);
    std::fill_n(out, size_t(columns) * BIN1_ROWS, 0);
    for (int offset = 0; offset < stride; offset += 8) {
        int count = 0;
        for (int col = 0; col < columns; ++col) {
            const u32 *src = bits + size_t(col) * stride + offset;
            if (zeroRing256(src)) continue;
            live[count] = col;
            unpackRing256(src, w.data() + count * 256);
            ++count;
        }
        if (count == 0) continue;
        for (int r = 0; r < BIN1_ROWS; ++r) {
            const u32 *x = key.raw.p + 2 * r * stride + offset;
            const u32 *d = x + stride;
            for (int i = 0; i < 256; ++i)
                j[r * 256 + i] = float(int((x[i / 32] >> (i % 32)) & 1) -
                                       int((d[i / 32] >> (i % 32)) & 1));
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, BIN1_ROWS, 256,
                    1.f, w.data(), 256, j.data(), 256, 0.f, y.data(), BIN1_ROWS);
        for (int i = 0; i < count; ++i) {
            i32 *dst = out + size_t(live[i]) * BIN1_ROWS;
            for (int r = 0; r < BIN1_ROWS; ++r)
                dst[r] += i32(y[size_t(i) * BIN1_ROWS + r]);
        }
    }
}

// Compute 256 rows per tile. Compact the shared dimension by dropping
// columns whose entire 256-bit ring is zero. Bound is 256 * 127.
inline void foldBlas(const u32 *bits, const i8 *alpha, int rows, i32 *out, int pitch = 0) {
    if (!pitch) pitch = rows / 32;
    require(rows % 256 == 0 && pitch >= rows/32, "fold alignment");
    const int nt = std::min(rows / 256, 12);
    par(nt, [&](int tid) {
        vector<float> w(K_COLS * 256), a(K_COLS * T_FOLD), z(256 * T_FOLD);
        for (int tile = tid; tile < rows / 256; tile += nt) {
            int live = 0;
            for (int col = 0; col < K_COLS; ++col) {
                const u32 *src = bits + size_t(col) * pitch + tile * 8;
                if (zeroRing256(src)) continue;
                unpackRing256(src, w.data() + live * 256);
                std::copy_n(alpha + col * T_FOLD, T_FOLD, a.data() + live * T_FOLD);
                ++live;
            }
            i32 *dst = out + size_t(tile) * 256 * T_FOLD;
            if (!live) {
                std::fill_n(dst, 256 * T_FOLD, 0);
                continue;
            }
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 256, T_FOLD, live,
                        1.f, w.data(), 256, a.data(), T_FOLD, 0.f, z.data(), T_FOLD);
            std::copy(z.begin(), z.end(), dst);
        }
    });
}

// Each key polynomial becomes three signed base-4096 negacyclic matrices.
// A panel contains at most two rings, so even the worst partial dot is
// exact in binary32. Recombine in signed integers before reducing mod Q36.
inline void commitBlas36(const StreamKey36 &key, const i8 *w, int columns, int rings,
                         int kb, vector<u64> &out) {
    static_assert(128 * 42 * 2049 < (1 << 24));
    const int n = kb * 64;
    const auto &ring = ring36();
    vector<i64> sums(size_t(columns) * n * 3);
    vector<float> a(size_t(columns) * 128), b(128 * n * 3), c(size_t(columns) * n * 3);
    for (int base = 0; base < rings; base += 2) {
        const int count = std::min(2, rings - base);
        const int width = 64 * count;
        for (int col = 0; col < columns; ++col)
            std::copy_n(w + (size_t(col) * rings + base) * 64, width, a.data() + col * width);
        for (int r = 0; r < count; ++r) {
            for (int k = 0; k < kb; ++k) {
                u64 raw[64], poly[64];
                key.expand_poly(k, base + r, raw);
                array<K0_36, 8> sl;
                for (int s = 0; s < 8; ++s)
                    std::copy_n(raw + 8 * s, 8, sl[s].c.data());
                ring.k0_slots_to_poly(sl, poly);
                float digits[3][128];
                for (int j = 0; j < 64; ++j) {
                    i64 x = i64(poly[j]) - (poly[j] > Q36 / 2 ? i64(Q36) : 0);
                    for (int l = 0; l < 3; ++l) {
                        i64 d = l == 2 ? x : ((x + 2048) & 4095) - 2048;
                        digits[l][j] = -float(d);
                        digits[l][j + 64] = float(d);
                        x = (x - d) / 4096;
                    }
                }
                for (int i = 0; i < 64; ++i)
                    for (int l = 0; l < 3; ++l)
                        std::copy_n(digits[l] + 64 - i, 64,
                                    b.data() + ((r * 64 + i) * 3 + l) * n + k * 64);
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, columns, 3*n, width,
                    1.f, a.data(), width, b.data(), 3*n, 0.f, c.data(), 3*n);
        for (size_t i = 0; i < c.size(); ++i)
            sums[i] += i64(c[i]);
    }
    out.resize(size_t(columns) * n);
    par(columns, [&](int col) {
        const i64 *src = sums.data() + size_t(col) * 3*n;
        for (int k = 0; k < kb; ++k) {
            u64 poly[64];
            for (int j = 0; j < 64; ++j) {
                int i = 64*k + j;
                poly[j] = q36_from_i128(src[i] + i128(4096) * src[n+i] + i128(1 << 24) * src[2*n+i]);
            }
            auto sl = ring.poly_to_slots_k0(poly);
            for (int s = 0; s < 8; ++s)
                std::copy_n(sl[s].c.data(), 8, out.data() + size_t(col) * n + k*64 + s*8);
        }
    });
}

#else
// Independent reference for the projection test on non-Apple builds.
inline void projectBlas(const spliff::SharedBlockBin1 &key, const u32 *bits,
                        int columns, i32 *out) {
    constexpr int stride = H_BLK/32;
    par(columns,[&](int c) {
        for (int r = 0; r < BIN1_ROWS; ++r) {
            auto a = key.raw.p + 2*r*stride;
            int sum = 0;
            for (int k = 0; k < stride; ++k) {
                auto v = bits[c*stride+k];
                sum += std::popcount(v&a[k])-std::popcount(v&a[k+stride]);
            }
            out[c*BIN1_ROWS+r] = sum;
        }
    });
}

// Each packed word is a mask for 32 simultaneous signed 16-bit sums.
// The largest possible magnitude is 256 * 127, including intermediate sums.
inline void foldBlas(const u32 *bits, const i8 *alpha, int rows, i32 *out, int pitch = 0) {
#ifdef OSAKA_CUDA
    spliff::foldPacked(bits,alpha,rows,out,pitch ? pitch : rows/32);
#else
    static_assert(K_COLS*127 <= INT16_MAX);
    if (!pitch) pitch = rows/32;
    require(rows%256 == 0 && pitch >= rows/32,"fold alignment");
    par(rows/256,[&](int task) {
        for (int w = task*8; w < task*8+8; ++w) {
            __m512i sums[T_FOLD]{};
            for (int c = 0; c < K_COLS; ++c) {
                u32 mask = bits[size_t(c)*pitch+w];
                if (!mask) continue;
                for (int j = 0; j < T_FOLD; ++j)
                    sums[j] = _mm512_mask_add_epi16(sums[j],mask,sums[j],
                        _mm512_set1_epi16(alpha[c*T_FOLD+j]));
            }
            alignas(64) i16 partial[T_FOLD][32];
            for (int j = 0; j < T_FOLD; ++j) _mm512_store_si512(partial[j],sums[j]);
            for (int b = 0; b < 32; ++b)
                for (int j = 0; j < T_FOLD; ++j)
                    out[(32*w+b)*T_FOLD+j] = partial[j][b];
        }
    });
#endif
}

inline void commitBlas36(const StreamKey36 &key, const i8 *w, int m, int r,
                         int k, vector<u64> &out) {
    key.commit_cols_fast_slots(w,size_t(m)*r*64,m,r,k,out);
}
#endif

} // namespace zkevm
#endif
