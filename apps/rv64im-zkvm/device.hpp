#pragma once
// Used only by the RV prover. Other users of private.hpp retain the
// portable in-memory and disk implementations.
namespace paired::device {
inline Buf tw() {
    static ::Shared<Ring> t(1);
    static const bool ready = (t[0] = twiddles(), true);
    (void)ready;
    return t.b;
}
inline Buf bitLut(const Ring *src) {
    static ::Shared<Ring> table(2048);
    static bool ready = false;
    if (!ready) {
        memcpy(table.p, src, table.size());
        ready = true;
    }
    return table.b;
}
struct Digits {
#ifdef RV_DISCRETE
    // CUDA aggregates all digit checks on the stream. The next host
    // readback checks the sticky flag, including the final prefix seal.
    Buf overflow = nil;
    void check() {}
#else
    ::Shared<u32> overflow{1};
    Digits() { overflow[0] = 0; }
    void check() { require(!overflow[0], "device digit overflow"); }
#endif
    void store(::Batch &b, Buf tmp, Buf dst, int parts, int rings, size_t off, int planes) {
        b.run("rv_store", ceildiv(rings, 4), 1, 1, 128, {tmp, tw(), dst, overflow},
              {u32(parts), u32(rings), u32(off), u32(planes)});
    }
};
// cfg.y is the physical stride in the source, cfg.z is the first ring.
// Each submission ends with an inverse NTT and checked radix decomposition.
// Public keys stay resident on the device between proofs.
inline ::Shared<Ring> &keyBuffer(span<const Ring> key) {
    static std::map<const Ring *, std::unique_ptr<::Shared<Ring>>> keys;
    auto &storage = keys[key.data()];
    if (!storage) {
        storage = std::make_unique<::Shared<Ring>>(key.size());
        memcpy(storage->p, key.data(), storage->size());
    }
    return *storage;
}
// The key is already a device buffer of rows*n rings.
inline void matrixOn(const char *name, Buf src, Buf lut, Buf a, Buf dst, Section s, int n, int rows,
                     int stride, int first = 0) {
    require(s.n % (rows * D) == 0, "device matrix");
    int cols = s.n / (rows * D);
    int parts = std::clamp(ceildiv(n, 64), 1, std::max(1, 16384 / cols));
#ifdef RV_DISCRETE
    bool image = !strcmp(name, "rv_image");
    if (image) parts = ceildiv(n, 40);
#endif
    int chunk = std::min(cols, std::max(1, (1 << 21) / n));
    ::Shared<Ring> tmp(size_t(parts) * rows * chunk);
    Digits output;
    ::slices(cols, chunk, [&](::Batch &b, u32 start, u32 count) {
        array<u32, 4> cfg{u32(n), u32(stride), u32(first), start};
#ifdef RV_DISCRETE
        if (image)
            b.run(name, count, 2, parts, 320, {src, a, lut, tw(), tmp}, cfg);
        else
#endif
            b.run(name, parts, count, 1, 128, {src, a, lut, tw(), tmp}, cfg);
        output.store(b, tmp, dst, parts, count * rows, s.off + size_t(start) * rows * D * s.d, s.d);
    });
    output.check();
}
inline void matrix(const char *name, Buf src, Buf lut, span<const Ring> key, Buf dst, Section s, int n,
                   int rows, int stride, int first = 0) {
    require(key.size() == size_t(n * rows) && s.n % (rows * D) == 0, "device matrix");
    int cols = s.n / (rows * D);
    std::unique_ptr<::Shared<Ring>> transient;
    bool resident = !strcmp(name, "rv_image") || !strcmp(name, "rv_block");
    if (!resident) {
        transient = std::make_unique<::Shared<Ring>>(key.size());
        memcpy(transient->p, key.data(), transient->size());
    }
    auto &a = resident ? keyBuffer(key) : *transient;
#ifdef RV_DISCRETE
    if(!strcmp(name,"rv_block")) {
        require(rows==20 && n==1024 && s.d==4 && cols%16==0,"IMMA block layout");
        static ::Shared<u64> plan(729+8+16);
        // Two full ten-row tiles share the same Karatsuba basis.
        constexpr int rowsPerTile = 10;
        static_assert(blockRank == 2 * rowsPerTile);
        constexpr int batches = blockRank / rowsPerTile;
        static std::array<std::unique_ptr<::Shared<u32>>,batches> expanded;
        static bool ready=false;
        if(!ready) {
            for(int j=0;j<729;j++){
                int code=j/27+27*(j%27);
                u64 m=~0ull;
                for(int b=0;b<6;b++,code/=3)
                    if(code%3!=2)
                        for(int l=0;l<64;l++)
                            if((l>>b&1)!=code%3) m&=~(1ull<<l);
                plan[j]=m;
            }
            for(int k=0;k<24;k++){
                u64 bits=0;
                for(int j=0;j<27;j++){
                    int v=k<8?image_plan::basis(j,3,k)-image_plan::basis(j,3,k+8)
                             :image_plan::basis(j,3,k-8);
                    require(std::abs(v)<=1,"Karatsuba basis");
                    if(v) bits|=1ull<<(j+(v<0?32:0));
                }
                plan[729+k]=bits;
            }
            ::Shared<Poly> coeff(key.size());
            par_for(key.size(),[&](int j){coeff[j]=ifft(key[j]);});
            ::Batch b;
            for (int k=0; k<batches; k++) {
                expanded[k] = std::make_unique<::Shared<u32>>(729*32*(rowsPerTile/2)*128);
                b.run("rv_expand_imma",2,729,rowsPerTile,128,{coeff,plan,*expanded[k]},{u32(rowsPerTile*k),u32(rows)});
            }
            b.wait();
            ready=true;
        }
        Digits output;
        ::Shared<u64> partial(size_t(std::min(cols/16,256))*27*8*16*rowsPerTile);
        ::slices(cols/16,256,[&](::Batch &b,u32 first,u32 count){
            for(int k=0;k<batches;++k) {
                b.run("rv_imma",count,27,1,288,{src,*expanded[k],plan,partial},{u32(stride),0,0,first});
                b.run("rv_interpolate",count*8*rowsPerTile,1,1,128,{partial,plan,dst,output.overflow},
                      {u32(rows),u32(rowsPerTile*k),u32(s.off),first});
            }
        });
        output.check();
        return;
    }
#endif
#ifdef __APPLE__
    if(!strcmp(name,"rv_block")) {
        require(rows==7 && n==1024 && s.d==4,"fused block shape");
        Digits output;
        ::slices(cols,1024,[&](::Batch &b,u32 start,u32 count){
            b.run("rv_commit",count,1,1,256,{src,a,lut,tw(),dst,output.overflow},
                  {u32(stride),0,u32(s.off),start});
        });
        output.check();
        return;
    }
#endif
    matrixOn(name, src, lut, a, dst, s, n, rows, stride, first);
}
// Evaluate every column at the row point. The conjugate spectra of the
// tensor hi x lo are generated on the device and returned for the
// adjoint of the next hop.
inline std::shared_ptr<::Shared<Ring>> rows(Buf src, span<const F> lo, span<const F> hi, Buf dst, Section s) {
    int n = hi.size();
    auto key = std::make_shared<::Shared<Ring>>(size_t(3) * n);
    ::Shared<FR> low(1);
    ::Shared<F> high(n);
    low[0] = spectra(lo.data());
    std::copy(hi.begin(), hi.end(), high.p);
    {
        ::Batch b;
        b.run("rv_rowkey", ceildiv(n * 32, 128), 1, 1, 128, {low, high, *key}, {u32(n)});
        b.wait();
    }
    matrixOn("rv_row", src, tw(), *key, dst, s, n, 3, 0, 0);
    return key;
}
inline void image(Buf src, size_t start, const Matrix &a, Buf dst, Section s) {
    require(a.h == 3 || a.h == 20, "device image rank");
    matrix(a.h == 3 ? "rv_row" : "rv_image", src, tw(), {a.a.p, a.a.n}, dst, s, a.n, a.h, 0, start / D);
}
inline void project(Buf w, int blocks, Hash seed, Buf dst, Section s) {
    ::Shared<array<u64, 2>> key(projections * H / D);
    seed.get(key.p, key.size());
#ifdef RV_DISCRETE
    ::Shared<u64> planes(2*256*1024);
    ::Shared<i32> values(size_t(blocks)*256*256);
    ::Batch b;
    b.run("rv_rotate_bin",2048,1,1,128,{key,planes});
    b.run("tensorBin",blocks*2,4,1,128,{w,planes,values});
    b.run("rv_pack_bin",blocks*512,1,1,128,{values,dst},{u32(blocks),0,u32(s.off)});
    b.wait();
#else
    Digits output;
    int rings = blocks * 256 * (H / D);
    ::Shared<u64> reversed(rings);
    ::Shared<u32> live(rings / 32);
    // The first four input rings go to Accelerate. The other 1020
    // remain packed on Metal. Both workers read the same shared W.
    constexpr int shard=4, inner=shard*D;
    vector<float> matrix(256*inner);
    for(int j=0;j<256;j++)
        for(int i=0;i<inner;i++){
            auto [a,b]=key[j/D*1024+i/D];
            int k=(j-i)&63;
            matrix[j*inner+i]=(int(a>>k&1)-int(b>>k&1))*(j%D<i%D?-1:1);
        }
    auto bits=static_cast<const u32 *>(w.contents);
    for(int first=0;first<blocks;first+=16){
        int count=std::min(16,blocks-first), cols=count*256;
        vector<float> input(cols*inner),out(cols*256);
        ::Batch b;
        if(!first) b.run("rv_swizzle",rings/128,1,1,128,{w,reversed,live});
        b.run("rv_bin1",64,32,count,128,{reversed,key,dst,output.overflow,live},
              {u32(blocks),shard,u32(s.off),u32(first)});
        b.waitWith([&]{
            for(int i=0;i<cols;i++){
                auto src=bits+size_t((i%256)*blocks+first+i/256)*2048;
                unpack_bits_to_fp32_neon(src,inner/32,input.data()+i*inner);
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,cols,256,inner,1,input.data(),inner,
                        matrix.data(),inner,0,out.data(),256);
        });
        auto ptr=static_cast<i16 *>(dst.contents)+s.off+size_t(first)*256*512;
        for(int i=0;i<cols*256;i++){
            auto p=ptr+(i/D)*128+i%D;
            int v=p[0]+65536*p[D]+int(out[i]);
            p[0]=i16(v);
            p[D]=(v-p[0])/65536;
        }
    }
    output.check();
#endif
}
} // namespace paired::device
