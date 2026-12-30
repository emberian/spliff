#pragma once

// The public key, NTT constants and sampler come from the same stage-one
// headers as the Metal build. All of these kernels use integer arithmetic.
namespace spliff {

// Compute sixteen independent Shoup products. x < p, p < 2^31, so the
// difference between the product and approximate quotient times p fits u32.
inline __m512i mul31(__m512i x, Shoup31 a, __m512i p) {
    auto w = _mm512_set1_epi32(a.w), s = _mm512_set1_epi32(a.s);
    auto even = _mm512_srli_epi64(_mm512_mul_epu32(x,s),32);
    auto odd = _mm512_mul_epu32(_mm512_srli_epi64(x,32),s);
    auto q = _mm512_mask_blend_epi32(0xaaaa,even,odd);
    auto v = _mm512_sub_epi32(_mm512_mullo_epi32(x,w),_mm512_mullo_epi32(p,q));
    return _mm512_min_epu32(v,_mm512_sub_epi32(v,p));
}

inline void forward16(const NTT256 &nt, __m512i *x, __m512i p) {
    auto reduce = [&](auto v) { return _mm512_min_epu32(v,_mm512_sub_epi32(v,p)); };
    int t = 1;
    for (int d = 128; d; d /= 2)
        for (int b = 0; b < 256; b += 2*d) {
            auto z = nt.z[t++];
            for (int j = b; j < b+d; ++j) {
                auto a = x[j], y = mul31(x[j+d],z,p);
                x[j] = reduce(_mm512_add_epi32(a,y));
                x[j+d] = reduce(_mm512_sub_epi32(_mm512_add_epi32(a,p),y));
            }
        }
}

// The blind matrix shares the same forward transform as the data matrix.
// A task handles 16 columns in one CRT field. Each signed input is a CDT-7
// sample with magnitude at most 3280 times the number of cuts.
inline void blindColumns(const SharedBlockB4Key &key, const Shoup31 *matrix,
                         const i32 *blinds, int cols, u32 *out) {
    static_assert(3280*std::size(CDT_CUTS) < P_B4[1]);
    SPLIFF_CHECK(cols%16 == 0 && key.rank == B4_RANK);
    constexpr int rows = 256*B4_RANK;
    par_for(2*(cols/16),[&](int task) {
        int first = 16*(task/2), pi = task%2;
        auto p = _mm512_set1_epi32(P_B4[pi]);
        auto reduce = [&](auto v) { return _mm512_min_epu32(v,_mm512_sub_epi32(v,p)); };
        alignas(64) __m512i acc[rows]{}, x[256];
        for (int r = 0; r < B4_BLIND_RINGS; ++r) {
            for (int j = 0; j < 256; ++j) {
                alignas(64) i32 v[16];
                for (int c = 0; c < 16; ++c)
                    v[c] = blinds[((first+c)*B4_BLIND_RINGS+r)*256+j];
                x[j] = reduce(_mm512_add_epi32(p,_mm512_load_si512(v)));
            }
            forward16(key.ntt[pi],x,p);
            auto a = matrix+(pi*B4_BLIND_RINGS+r)*rows;
            for (int j = 0; j < rows; ++j)
                acc[j] = reduce(_mm512_add_epi32(acc[j],mul31(x[j%256],a[j],p)));
        }
        for (int j = 0; j < rows; ++j) {
            alignas(64) u32 v[16];
            _mm512_store_si512(v,acc[j]);
            for (int c = 0; c < 16; ++c) {
                auto &dst = out[(first+c)*B4_CW+pi*rows+j];
                u32 y = dst+v[c];
                dst = std::min(y,y-P_B4[pi]);
            }
        }
    });
}

inline void SharedBlockB4Key::commit_blocks(SharedBuf<u32> &bits, int cols,
        SharedBuf<u32> &out, bool, SharedBuf<u32> &) const {
    par_for(2*((cols+15)/16),[&](int task) {
        const int first = 16*(task/2), count = std::min(16,cols-first), pi = task%2;
        const auto p = _mm512_set1_epi32(P_B4[pi]);
        const auto &nt = ntt[pi];
        alignas(64) __m512i acc[8*256]{}, x[256];
        auto reduce = [&](auto v) { return _mm512_min_epu32(v,_mm512_sub_epi32(v,p)); };
        for (int r = 0; r < 256; ++r) {
            alignas(64) u32 packed[8][16]{};
            u32 any = 0;
            for (int j = 0; j < count; ++j)
                for (int k = 0; k < 8; ++k)
                    any |= packed[k][j] = bits[size_t(first+j)*2048+8*r+k];
            if (!any) continue;
            for (int k = 0; k < 8; ++k) {
                auto v = _mm512_load_si512(packed[k]);
                for (int b = 0; b < 32; ++b) {
                    x[32*k+b] = _mm512_and_si512(v,_mm512_set1_epi32(1));
                    v = _mm512_srli_epi32(v,1);
                }
            }
            forward16(nt,x,p);
            const u32 *a = freq.data()+(pi*256+r)*row_elems;
            const u32 *sh = compressed.p+pi*256*row_elems;
            for (int j = 0; j < row_elems; ++j) {
                int f = j%256;
                int idx = column_kernel ? r*row_elems+j : ((f/8)*256+r)*8*rank+(f%8)*rank+j/256;
                auto v = mul31(x[f],{a[j],sh[idx]},p);
                acc[j] = reduce(_mm512_add_epi32(acc[j],v));
            }
        }
        for (int j = 0; j < row_elems; ++j) {
            alignas(64) u32 v[16];
            _mm512_store_si512(v,acc[j]);
            for (int i = 0; i < count; ++i)
                out[size_t(first+i)*cw+pi*row_elems+j] = v[i];
        }
    });
}

// Reuse each cache line across four rows and four columns. Bin1 uses
// popcount(W & X) - popcount(W & D). Gram needs only the upper triangle.
template<bool Gram>
inline void bitProducts(const u32 *w, const u32 *key, int cols, int rows,
                        int pitch, std::conditional_t<Gram,u32,i32> *out) {
    SPLIFF_CHECK(cols%4 == 0 && rows%4 == 0 && pitch%16 == 0);
    par_for(cols/4*(rows/4),[&](int job) {
        int a = 4*(job/(rows/4)), b = 4*(job%(rows/4));
        if constexpr (Gram) if (a > b) return;
        __m512i sums[4][4]{};
        for (int i = 0; i < pitch; i += 16) {
            __m512i v[4];
            for (int j = 0; j < 4; ++j) v[j] = _mm512_loadu_si512(w+size_t(a+j)*pitch+i);
            auto any = (v[0]|v[1])|(v[2]|v[3]);
            if (!_mm512_test_epi64_mask(any,any)) continue;
            for (int k = 0; k < 4; ++k) {
                auto src = key+size_t(b+k)*(Gram ? 1 : 2)*pitch+i;
                auto x = _mm512_loadu_si512(src);
                for (int j = 0; j < 4; ++j)
                    sums[j][k] += _mm512_popcnt_epi64(x & v[j]);
                if constexpr (!Gram) {
                    auto d = _mm512_loadu_si512(src+pitch);
                    for (int j = 0; j < 4; ++j)
                        sums[j][k] -= _mm512_popcnt_epi64(d & v[j]);
                }
            }
        }
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) {
                i32 s = i32(_mm512_reduce_add_epi64(sums[j][k]));
                out[size_t(a+j)*rows+b+k] = s;
                if constexpr (Gram) if (a != b) out[size_t(b+k)*rows+a+j] = s;
            }
    });
}

inline void SharedBlockBin1::project_blocks(SharedBuf<u32> &w, int n, SharedBuf<i32> &y, bool) const {
    bitProducts<false>(w.p,raw.p,n,R_ROWS,WORDS32,y.p);
}

inline void compute_gram(SharedBuf<u32> &bits, int rows, int k, SharedBuf<u32> &gram, bool) {
    bitProducts<true>(bits.p,bits.p,k,k,rows/32,gram.p);
}

} // namespace spliff
