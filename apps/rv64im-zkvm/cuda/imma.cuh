// Multilinear Karatsuba at degree 64. Split the low and high three
// bits of the exponent separately. See ampere/native_image.cuh for the
// degree-32 variant. The CRS layout changes, the committed ring does not.
constexpr int tileRows = 10, tilePairs = tileRows / 2, tileSize = tileRows * 16;
ENTRY rv_expand_imma(const U *key,const U *masks,W *out,uint4 cfg) {
    int job=blockIdx.y, row=blockIdx.z, r=IDX*4;
    U m=masks[job];
    U y[4]={};
    if(row+cfg.x<cfg.y) {
        for(;m;m&=m-1) {
            int j=__ffsll(m)-1;
            for(int t=0;t<4;t++) y[t]=canon(y[t]+key[((row+cfg.x)*1024+r+t)*64+j]);
        }
    }
    for(int b=0;b<8;b++) {
        W p=0;
        for(int t=0;t<4;t++) p|=W((y[t]>>(8*b))&255)<<(8*t);
        int lane=4*b+(r/4)%4;
        out[((job*32+r/32)*tilePairs+row/2)*128+lane*4+(row%2)*2+r/16%2]=p;
    }
}
FN W rv_pop4(const U *x,U mask) {
    return __popcll(x[0]&mask)|(__popcll(x[1]&mask)<<8)|
           (__popcll(x[2]&mask)<<16)|(__popcll(x[3]&mask)<<24);
}
// One CTA owns 16 columns x 27 high products. Ten ranks read the
// same input tile. Bounds per byte accumulator: 1024 * 64 * 255 < 2^24.
ENTRY __launch_bounds__(288) rv_imma(const U *w,const W *key,const U *plan,U *out,uint4 cfg) {
    __shared__ ulonglong2 tile[2][16][17];
    __shared__ U terms[27][tileSize];
    int tid=threadIdx.x,warp=tid/32,lane=tid%32,g=lane/4,t=lane%4;
    int group=blockIdx.y,first=27*group+warp*3;
    U masks[2]={plan[first],plan[first+1]};
    int acc[3][tileRows][4]={};
    int col=(blockIdx.x+cfg.w)*16+tid/16;
    auto prefetch = [&](int r) {
        if(tid<256){
            auto p=w+((col%256)*cfg.x+col/256)*1024+r+2*(tid%16);
            auto dst=&tile[r/32%2][tid/16][tid%16];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(unsigned(__cvta_generic_to_shared(dst))),"l"(p) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    prefetch(0);
#pragma unroll 1
    for(int r=0;r<1024;r+=32){
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if(r+32<1024) prefetch(r+32);
        // The same packed bits feed all ranks. Skip the masked product
        // before loading any key bytes if this whole warp is zero.
        W a[3][4];
#pragma unroll
        for(int i=0;i<4;i++){
            auto p=reinterpret_cast<const U*>(tile[r/32%2][g+8*(i%2)])+4*t+16*(i/2);
            a[0][i]=rv_pop4(p,masks[0]);
            a[1][i]=rv_pop4(p,masks[1]);
            a[2][i]=a[0][i]+a[1][i];
        }
#pragma unroll
        for(int h=0;h<3;h++) {
            if(!__any_sync(~0u,a[h][0]|a[h][1]|a[h][2]|a[h][3])) continue;
#pragma unroll
            for(int j=0;j<tilePairs;j++){
                auto p=key+(((first+h)*32+r/32)*tilePairs+j)*128;
                uint4 b=reinterpret_cast<const uint4*>(p)[lane];
                imageMma(acc[h][2*j],a[h],b.x,b.y);
                imageMma(acc[h][2*j+1],a[h],b.z,b.w);
            }
        }
    }
#pragma unroll
    for(int h=0;h<3;h++)
#pragma unroll
        for(int j=0;j<tileRows;j++)
#pragma unroll
            for(int k=0;k<2;k++){
                auto p=acc[h][j]+2*k;
                U v=mergeBytes(p[0],p[1],t);
                if(!t) terms[warp*3+h][j*16+g+8*k]=v;
            }
    __syncthreads();
    if(warp>=8) return;
    for(int i=lane;i<tileSize;i+=32) {
        U weight=plan[729+warp],sum=0;
        for(W m=W(weight);m;m&=m-1) sum=canon(sum+terms[__ffs(m)-1][i]);
        for(W m=W(weight>>32);m;m&=m-1) sum=canon(sum+P-terms[__ffs(m)-1][i]);
        out[((blockIdx.x*27+group)*8+warp)*tileSize+i]=sum;
    }
}
// Interpolate degree 0..14. Terms above degree seven advance one
// high coefficient, with a sign change across Z^8 = -1.
ENTRY rv_interpolate(const U *src,const U *plan,short *dst,W *overflow,uint4 cfg) {
    int j=IDX%64,z=j/8,k=j%8,rank=IDX/64%tileRows,col=IDX/(tileRows*64);
    int i=rank*16+col%16;
    if(rank+cfg.y>=cfg.x) return;
    U v=0;
    for(int b=0;b<2;b++){
        U a=plan[737+k+8*b];
        if(b && !z) a=(a<<32)|(a>>32);
        auto p=src+((col/16)*27*8+((z-b)&7))*tileSize+i;
        for(W m=W(a);m;m&=m-1) v=canon(v+p[(__ffs(m)-1)*8*tileSize]);
        for(W m=W(a>>32);m;m&=m-1) v=canon(v+P-p[(__ffs(m)-1)*8*tileSize]);
    }
    digits(dst+cfg.z+((col+cfg.w*16)*cfg.x+rank+cfg.y)*256+j,S(v),4,overflow);
}
