#pragma once
// The CUDA DLL is built separately so nvcc need not parse Go or GMP headers.
extern "C" {
int osakaB4(const void *, int, void *, const void *, const void *, const void *);
int osakaImage(const void *, int, const void *, int, const void *, const void *, const void *,
               void *, void *, void *);
int osakaBin(const void *, int, const void *, void *);
int osakaGram(const void *, int, void *);
int osakaFold(const void *, int, int, const void *, void *);
int osakaPairs(const void *, int, const void *, void *);
int osakaBus(const void *, const void *, const void *, const void *, int,
             const void *, const void *, const void *, void *);
}

namespace spliff {
inline void cudaCheck(int status) {
    if (status) throw std::runtime_error("CUDA error " + std::to_string(status));
}

inline void SharedBlockB4Key::commit_blocks(SharedBuf<u32> &w, int n, SharedBuf<u32> &out,
                                            bool, SharedBuf<u32> &) const {
    require(rank == B4_RANK && n%16 == 0,"CUDA B4 shape");
    // Pack the public shared key once. The device tile contracts four
    // byte planes of each key row against the transformed binary rings.
    static const auto packed = [&] {
        vector<u32> data(2*256*8*4*32*2);
        for (int h = 0; h < 2; ++h)
            for (int r = 0; r < 256; ++r)
                for (int k = 0; k < rank; ++k)
                    for (int f = 0; f < 256; ++f) {
                        u32 v = freq[((h*256+r)*rank+k)*256+f];
                        int lane = k*4+r/4%4;
                        for (int j = 0; j < 4; ++j,v >>= 8)
                            data[((((h*256+f)*8+r/32)*4+j)*32+lane)*2+r/16%2] |=
                                (v & 255) << (8*(r%4));
                    }
        return data;
    }();
    static const auto table = [&] {
        vector<u32> data(2*16*512);
        for (int h = 0; h < 2; ++h)
            for (int g = 0; g < 16; ++g) {
                const auto &nt = ntt[h];
                u32 y = mod_pow31(nt.root,16+2*reverseByte(u8(g)),nt.p), a = 1;
                for (int j = 0; j < 16; ++j) {
                    auto p = data.data()+(h*16+g)*512+j/8*256;
                    for (int b = 0; b < 256; ++b)
                        if (b & (1 << (j%8))) p[b] = (p[b]+a)%nt.p;
                    a = u64(a)*y%nt.p;
                }
            }
        return data;
    }();
    cudaCheck(osakaB4(w.p,n,out.p,tw.p,packed.data(),table.data()));
}

inline void SharedBlockBin1::project_blocks(SharedBuf<u32> &w, int n, SharedBuf<i32> &y, bool) const {
    require(n%128 == 0,"CUDA Bin1 shape");
    cudaCheck(osakaBin(w.p,n,raw.p,y.p));
}

inline void compute_gram(SharedBuf<u32> &v, int rows, int k, SharedBuf<u32> &gram, bool) {
    require(k == 256 && rows%65536 == 0,"CUDA Gram shape");
    cudaCheck(osakaGram(v.p,rows,gram.p));
}

inline void foldPacked(const u32 *bits, const i8 *alpha, int rows, i32 *out, int pitch) {
    require(rows%1024 == 0 && pitch >= rows/32,"CUDA fold shape");
    array<u32,K_COLS/4*24> packed{};
    for (int i = 0; i < K_COLS; ++i)
        for (int j = 0; j < T_FOLD; ++j)
            packed[i/4*24+j] |= u32(u8(alpha[i*T_FOLD+j])) << (8*(i%4));
    cudaCheck(osakaFold(bits,rows,pitch,packed.data(),out));
}
} // namespace spliff
