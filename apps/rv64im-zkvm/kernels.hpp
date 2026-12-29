#pragma once
#include "layout.hpp"
#include "field.hpp"
#include "blocks.hpp"
// The scalar leaf controls retain the old two-table coordinate scheme.
// Production receipts use execution::Plan in planes.hpp.
struct Shape {
    const Circuit &c, &mc;
    int count, h, mh, mw, mv, m, n;
    static int height(size_t rows) { return (rows + K * 64 - 1) / (K * 64) * 64; }
    static int stride(int h, int lane) { return std::bit_floor(unsigned(h ^ lane)); }
    static int padded(int h) { return std::bit_ceil(unsigned(h)); }
    int wire(int lane, int index, bool specialist = false) const {
        int step = stride(specialist ? mh : h, lane);
        int first = lane & -step;
        return (specialist ? mw + first * mc.w : first * c.w) + index * step + (lane - first);
    }
};
static void transpose(u64 *a) {
    // Transpose a 64x64 bit matrix, low bit and low index first.
    for (int j = 32; j; j /= 2) {
        u64 mask = ~0ull / ((1ull << j) + 1);
        for (int i = 0; i < 64; i = (i + j + 1) & ~j) {
            u64 t = ((a[i] >> j) ^ a[i + j]) & mask;
            a[i] ^= t << j;
            a[i + j] ^= t;
        }
    }
}
using Alpha = array<i8, K * T>;
static Alpha sampleAlpha(Hash h) {
    Alpha a;
    u8 buf[8192];
    h.bytes("alpha", 6);
    h.get(buf, sizeof(buf));
    size_t j = 0;
    for (auto &x : a) {
        while (j < sizeof(buf) && buf[j] == 255)
            j++;
        CHECK(j < sizeof(buf));
        x = int(buf[j++]) - 127;
    }
    return a;
}
#ifndef CHECK_ONLY
static void foldCPU(const u32 *w, int m, const Alpha &a, i16 *out) {
    struct Sum {
        i16 x[T];
    };
    vector<Sum> lut(32 * 256);
    for (int i = 0; i < 32; i++)
        for (int b = 1; b < 256; b++)
            for (int j = 0; j < T; j++)
                lut[i * 256 + b].x[j] =
                    lut[i * 256 + (b & (b - 1))].x[j] + a[(i * 8 + __builtin_ctz(b)) * T + j];
    par((m + 4095) / 4096, [&](int p) {
        for (int k = p * 64; k < std::min(m / 64, p * 64 + 64); k++) {
            u64 r[4][64];
            for (int g = 0; g < 4; g++) {
                for (int i = 0; i < 64; i++)
                    r[g][i] = ((const u64 *)w)[(g * 64 + i) * (m / 64) + k];
                transpose(r[g]);
            }
            for (int i = 0; i < 64; i++) {
                int16x8_t u = {}, v = {};
                int t = 0, z = 0;
                for (int j = 0; j < 32; j++) {
                    auto l = lut[j * 256 + u8(r[j / 8][i] >> (8 * (j % 8)))].x;
                    u = vaddq_s16(u, vld1q_s16(l));
                    v = vaddq_s16(v, vld1q_s16(l + 8));
                    t += l[16];
                    z += l[17];
                }
                auto dst = out + (k * 64 + i) * T;
                vst1q_s16(dst, u);
                vst1q_s16(dst + 8, v);
                dst[16] = t;
                dst[17] = z;
            }
        }
    });
}
static void fold(Shared<u32> &w, int m, const Alpha &a, Shared<i16> &out) {
    if (!gpu) {
        foldCPU(w.p, m, a, out.p);
        return;
    }
    Shared<i8> alpha(K * T);
    memcpy(alpha.p, a.data(), a.size());
    Shared<u32> tab(32 * 9 * 256);
    // The dot products are bounded by 256*127, so FP32 and signed
    // 16-bit stores are exact. The two workers write disjoint rows.
    int rows=std::min(4096,(m/2/256)*256);
    vector<float> in(rows*K),result(rows*T);
    array<float,K*T> weights;
    for(int i=0;i<K*T;i++) weights[i]=a[i];
    for(int first=rows;first<m;){
        int count=std::min(m-first,4096*256);
        Batch b;
        if(first==rows) b.run("fold_lut",32,1,1,256,{alpha,tab});
        b.run("fold",count/256,1,1,256,{w,tab,out},{u32(m/32),0,0,u32(first)});
        b.waitWith([&]{
            if(first!=rows || !rows) return;
            for(int j=0;j<K;j++)
                spliff::unpack_bits_to_fp32_neon(w.p+j*(m/32),rows/32,in.data()+j*rows);
            cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,rows,T,K,1,in.data(),rows,
                        weights.data(),T,0,result.data(),T);
            for(int i=0;i<rows*T;i++) out[i]=i16(result[i]);
        });
        first+=count;
    }
}
static void gram(Shared<u32> &v, int n, Shared<u32> &out) {
    memset(out.p, 0, out.size());
    if (gpu) {
        slices(528, 32, [&](Batch &b, u32 start, u32 count) {
            b.run("gram", count, 32, 1, 128, {v, out}, {u32(n / 128), 32, 0, start});
        });
    } else
        par(K, [&](int a) {
            for (int b = a; b < K; b++) {
                auto x = (const uint8x16_t *)v.p + a * (n / 128), y = (const uint8x16_t *)v.p + b * (n / 128);
                uint32x4_t sum = {};
                for (int i = 0; i < n / 128;) {
                    uint16x8_t u = {};
                    int end = std::min(n / 128, i + 1024);
                    for (; i < end; i++)
                        u = vpadalq_u8(u, vcntq_u8(vandq_u8(x[i], y[i])));
                    sum = vpadalq_u16(sum, u);
                }
                out[a * K + b] = vaddvq_u32(sum);
            }
        });
    for (int j = 0; j < K; j++)
        for (int i = 0; i < j; i++)
            out[j * K + i] = out[i * K + j];
}
#endif
