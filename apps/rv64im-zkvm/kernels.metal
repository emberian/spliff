kernel void gram(device const uint4 *v [[buffer(0)]],device atomic_uint *z [[buffer(1)]],PARAM,IDS){
    uint bi=0, bj=g.x+cfg.w;while(bj>=32-bi){bj-=32-bi;bi++;}bj+=bi;
    uint s[8][8]={};
    for(uint i=g.y*128+t;i<cfg.x;i+=128*cfg.y){
        uint4 a[8],b[8];
        for(uint j=0;j<8;j++){a[j]=v[(bi*8+j)*cfg.x+i]; b[j]=v[(bj*8+j)*cfg.x+i];}
        for(uint j=0;j<8;j++)for(uint k=0;k<8;k++){
            uint4 q=popcount(a[j]&b[k]);s[j][k]+=q.x+q.y+q.z+q.w;
        }
    }
    for(uint j=0;j<8;j++)for(uint k=0;k<8;k++){
        uint sum=simd_sum(s[j][k]);
        if(simd_is_first())atomic_fetch_add_explicit(z+((bi*8+j)*256+bj*8+k),sum,memory_order_relaxed);
    }
}
// Pack two independent sums into uint. Bias each 8-column group by 1016.
kernel void fold_lut(device const char *alpha [[buffer(0)]],device uint *lut [[buffer(1)]],
                     uint t [[thread_position_in_grid]]){
    uint group=t/256, mask=t%256;
    for(uint j=0;j<9;j++){
        int a=1016,b=1016;
        for(uint k=0;k<8;k++)if(mask&(1u<<k)){
            uint s=(group*8+k)*18+2*j;
            a+=int(alpha[s]);b+=int(alpha[s+1]);
        }
        lut[(group*9+j)*256+mask]=uint(a)+(uint(b)<<16);
    }
}
kernel void fold(device const uint *w [[buffer(0)]], device const uint *lut [[buffer(1)]],
                 device short *out [[buffer(2)]],PARAM,uint t [[thread_position_in_grid]]){
    t+=cfg.w;
    uint s[9]={};
    for(uint i=0;i<32;i++){
        uint ix=0;
        for(uint j=0;j<8;j++)ix|=((w[(i*8+j)*cfg.x+(t>>5)]>>(t&31))&1)<<j;
        for(uint j=0;j<9;j++)s[j]+=lut[(i*9+j)*256+ix];
    }
    for(uint j=0;j<9;j++){
        out[t*18+j*2]=short((s[j]&65535)-32512);
        out[t*18+j*2+1]=short((s[j]>>16)-32512);
    }
}

// The shared paired kernels provide the p61 arithmetic, 32-lane ring FFT,
// and Fp3 interpolation. Here W is column-major, with 1024 rings per block.
inline Zp rv_bits(ulong bits, device const Zp *lut, uint lane) {
    Zp acc = 0;
    // 8 * (p - 1) fits in ulong.
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        acc += lut[(256*i + uint(uchar(bits >> (8*i))))*32 + lane];
    return Zp(norm61(acc.x), norm61(acc.y));
}

inline void rv_digits(device short *dst, long v, uint d, device atomic_uint *overflow) {
    for (uint l = 0; l < d; ++l) {
        short digit = short(v);
        dst[64*l] = digit;
        v = (v - long(digit)) >> 16;
    }
    if (v)
        atomic_store_explicit(overflow, 1u, memory_order_relaxed);
}

// Each SIMD group owns a subsequence of the inner product. Share the
// transformed input with all output rows, then reduce four partial sums.
template<uint rows, bool packed, bool reset, bool adjoint>
inline void rv_matrix(device const short *x, device const Zp *key, device const Zp *lut,
                      constant Zp *tw, device Zp *out, threadgroup Zp *tmp,
                      uint4 cfg, uint3 g, uint t, uint parts, device const uint4 *map) {
    uint lane = t % 32, n = cfg.x, col = g.y + cfg.w;
    Zp acc[rows] = {};
    for (uint i = g.x*4 + t/32; i < n; i += 4*parts) {
        Zp a;
        if (packed) {
            uint j;
            if (reset) j = i*cfg.y + col;
            else if (adjoint) j = g.y*cfg.y + map[cfg.z+i].x;
            else j = ((col%256)*cfg.y + col/256)*1024 + i;
            ulong bits = ((device const ulong *)x)[j];
            // All 32 lanes see the same eight bytes. Skip LUT and MACs.
            if (!bits) continue;
            a = rv_bits(bits, lut, lane);
        } else {
            uint j = reset ? i*cfg.y + col : cfg.z + col*n + i;
            device const short *p = x + 64*j;
            a = ringFFT(Zp(signed61(p[lane]), signed61(p[lane+32])), tw, lane);
        }
        #pragma unroll
        for (uint k = 0; k < rows; ++k) {
            Zp b = key[(adjoint ? k*cfg.w+cfg.z+i : k*n+i)*32+lane];
            acc[k] = addz(acc[k], mulz(adjoint ? conjz(b) : b, a));
        }
    }
    for (uint k = 0; k < rows; ++k) tmp[k*128+t] = acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = t; j < rows*32; j += 128) {
        uint k = (j/32)*128 + lane;
        uint dst = ((g.y*rows+j/32)*parts+g.x)*32+lane;
        Zp a = addz(addz(tmp[k],tmp[k+32]),addz(tmp[k+64],tmp[k+96]));
        out[dst] = (adjoint && cfg.z) ? addz(out[dst],a) : a;
    }
}
#define RV_MATRIX(name,rows,bits,reset,adj) \
kernel void name(device const short *x [[buffer(0)]], device const Zp *key [[buffer(1)]], \
    device const Zp *lut [[buffer(2)]], constant Zp *tw [[buffer(3)]], device Zp *out [[buffer(4)]], \
    PARAM, IDS, uint3 groups [[threadgroups_per_grid]]) { \
    threadgroup Zp tmp[rows*128]; \
    rv_matrix<rows,bits,reset,adj>(x,key,lut,tw,out,tmp,cfg,g,t,groups.x,nullptr); \
}
RV_MATRIX(rv_block,7,true,false,false)
// Split only the output rows. All twenty images occupy the same grid.
kernel void rv_image(device const short *x [[buffer(0)]], device const Zp *key [[buffer(1)]],
                     device const Zp *lut [[buffer(2)]], constant Zp *tw [[buffer(3)]],
                     device Zp *out [[buffer(4)]], PARAM, IDS, uint3 groups [[threadgroups_per_grid]]) {
    threadgroup Zp tmp[10*128];
    for (uint j=0;j<2;++j) {
        rv_matrix<10,false,false,false>(x,key+j*10*cfg.x*32,lut,tw,
            out+(g.y+j)*10*groups.x*32,tmp,cfg,g,t,groups.x,nullptr);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
RV_MATRIX(rv_row,3,false,false,false)

RV_MATRIX(rv_wfold,1,true,true,false)
RV_MATRIX(rv_reset,1,false,true,false)

kernel void rv_store(device const Zp *src [[buffer(0)]], constant Zp *tw [[buffer(1)]],
                     device short *out [[buffer(2)]], device atomic_uint *overflow [[buffer(3)]], PARAM, IDS) {
    uint ring = g.x*4 + t/32, lane = t%32;
    if (ring >= cfg.y) return;
    Zp z = 0;
    for (uint k = 0; k < cfg.x; ++k)
        z = addz(z, src[(ring*cfg.x+k)*32+lane]);
    z = ringInverse(z,tw,lane);
    for (uint k = 0; k < 2; ++k) {
        long v = long(z[k]);
        // Images use canonical residues, folds use the centered lift.
        if (cfg.w == 2 && v > long(Q61/2)) v -= long(Q61);
        rv_digits(out + cfg.z + ring*64*cfg.w + lane + 32*k, v, cfg.w, overflow);
    }
}

// Reverse the coefficients once for all four Bin1 rows and rotations.
// Omit the store on empty rings. The bitmap guards every following read.
kernel void rv_swizzle(device const ulong *src [[buffer(0)]],device ulong *dst [[buffer(1)]],
                       device uint *live [[buffer(2)]],uint i [[thread_position_in_grid]]){
    ulong x=src[i];
    uint mask=simd_sum(uint(x!=0ul)<<(i&31));
    if(simd_is_first())live[i/32]=mask;
    if(x)dst[i]=as_type<ulong>(reverse_bits(as_type<uint2>(x).yx));
}
// Negacyclic J = X-D. Rotation moves the terms crossing X^64 = -1
// above coefficient k, where X and D exchange roles.
kernel void rv_bin1(device const ulong *w [[buffer(0)]], device const ulong2 *planes [[buffer(1)]],
                    device short *out [[buffer(2)]], device atomic_uint *overflow [[buffer(3)]],
                    device const uint *live [[buffer(4)]], PARAM, IDS) {
    uint row = g.x/16, k = (g.x%16)*4+t/32, lane = t%32;
    uint block = cfg.w + g.z, col = g.y*8;
    int acc[8] = {};
    ulong mask = ~0ul >> (63-k);
    for (uint i = lane; i < 1024; i += 32) {
        if(i<cfg.y) continue;
        ulong2 p = planes[row*1024+i];
        p ^= (p.x^p.y) & ~mask;
        for (uint j = 0; j < 8; ++j) {
            uint ix=((col+j)*cfg.x+block)*1024+i;
            if(!(live[ix/32]&(1u<<lane)))continue;
            ulong rev=w[ix];
            ulong v = rotate(rev,ulong((k+1)%64));
            uint2 a = popcount(as_type<uint2>(v & p.x)), b = popcount(as_type<uint2>(v & p.y));
            acc[j] += int(a.x+a.y)-int(b.x+b.y);
        }
    }
    for (uint j = 0; j < 8; ++j) {
        int v = simd_sum(acc[j]);
        if (!lane) rv_digits(out+cfg.z+((block*256+col+j)*4+row)*128+k,v,2,overflow);
    }
}

// Contract the exact signed 18-fold rows in the field, with a fixed bias
// so each half-word product fits an unsigned accumulator.
kernel void rv_contract(device const short *folded [[buffer(0)]], constant ulong *mix [[buffer(1)]],
                        constant ulong *bias [[buffer(2)]], device Dual61 *dst [[buffer(3)]],
                        PARAM, uint i [[thread_position_in_grid]]) {
    i += cfg.w;
    ulong lo[6] = {}, hi[6] = {}, out[6];
    for (uint j = 0; j < 18; ++j) {
        uint v = uint(int(folded[i*18+j])+32512);
        for (uint k = 0; k < 6; ++k) {
            ulong a = mix[6*j+k];
            lo[k] += ulong(uint(a))*v;
            hi[k] += (a>>32)*v;
        }
    }
    for (uint k = 0; k < 6; ++k) out[k] = sub61(squash61(lo[k],hi[k]),bias[k]);
    dst[i] = {{out[0],out[1],out[2]},{out[3],out[4],out[5]}};
}

inline Ext61 rv_scale(Ext61 a, int s) {
    ulong b = signed61(s);
    return {prod61(a.a,b),prod61(a.b,b),prod61(a.c,b)};
}
// Initially each Dual61 holds two adjacent q values. Keep signed digits
// in their grid until the first challenge, then overwrite q in place.
kernel void rv_linear_first(device const Dual61 *q [[buffer(0)]], device const short *x [[buffer(1)]],
                            device Poly61 *part [[buffer(2)]], PARAM, IDS) {
    threadgroup Poly61 tmp[4];
    uint i = (cfg.w+g.x)*128+t;
    Poly61 p = {};
    if (i < cfg.x/2) {
        Dual61 a = q[i];
        int s = x[2*i], d = x[2*i+1];
        p = {rv_scale(a.x,s),rv_scale(a.y,d),rv_scale(subf(a.y,a.x),d-s)};
    }
    reduce_tile(p,tmp,part+cfg.w+g.x,t);
}
kernel void rv_linear_second(device Dual61 *q [[buffer(0)]], device const short *x [[buffer(1)]],
                             constant Ext61 &r [[buffer(2)]], device Poly61 *part [[buffer(3)]], PARAM, IDS) {
    threadgroup Poly61 tmp[4];
    uint i = (cfg.w+g.x)*256+2*t;
    Dual61 a[2] = {};
    if (i < cfg.x/2) {
        for (uint k=0;k<2;++k) {
            Dual61 p = q[i+k];
            int s = x[2*(i+k)], d = x[2*(i+k)+1];
            a[k] = {addf(p.x,mulf(subf(p.y,p.x),r)),addf({signed61(s),0,0},rv_scale(r,d-s))};
            q[i+k] = a[k];
        }
    }
    reduce_tile(term(a[0],a[1]),tmp,part+cfg.w+g.x,t);
}
kernel void rv_next(device const Dual61 *src [[buffer(0)]], device Dual61 *dst [[buffer(1)]],
                    constant Ext61 &r [[buffer(2)]], device Poly61 *part [[buffer(3)]], PARAM, IDS) {
    threadgroup Poly61 tmp[4];
    uint i = (cfg.w+g.x)*512+4*t;
    Dual61 a={}, b={}, zero={};
    if (i < cfg.x) {
        dst[i/2] = a = interp(src[i],i+1<cfg.x ? src[i+1] : zero,r);
        if (i+2 < cfg.x)
            dst[i/2+1] = b = interp(src[i+2],i+3<cfg.x ? src[i+3] : zero,r);
    }
    reduce_tile(term(a,b),tmp,part+cfg.w+g.x,t);
}
kernel void rv_combine(device const Poly61 *src [[buffer(0)]],device Poly61 *dst [[buffer(1)]],PARAM,IDS) {
    threadgroup Poly61 tmp[4];
    uint i = g.x*128+t;
    Poly61 p = {};
    if (i < cfg.x) p = src[i];
    reduce_tile(p,tmp,dst+g.x,t);
}

// Multiply by the digit radix modulo 2^61-1 via a 61-bit rotation.
inline ulong rv_radix(ulong x) { return ((x << 16) & Q61) | (x >> 45); }
inline void rv_expand(device Ext61 *q, Ext61 v, uint n) {
    for (uint j = 0; j < n; ++j) {
        q[j*64] = v;
        v = {rv_radix(v.a),rv_radix(v.b),rv_radix(v.c)};
    }
}
kernel void rv_image_weights(device const Ext61 *row [[buffer(0)]], device const Ext61 *block [[buffer(1)]],
                             device Ext61 *q [[buffer(2)]], PARAM, uint i [[thread_position_in_grid]]) {
    Ext61 v = mulf(block[i/cfg.x],row[i%cfg.x]);
    rv_expand(q+cfg.z+(i/64)*cfg.y*64+i%64,cfg.w?v:subf({},v),cfg.y);
}

// Fractions are kept at heap indices [n,2n). All reads precede writes
// to the next (disjoint) level of the tree.
kernel void rv_fraction(device Dual61 *tree [[buffer(0)]],PARAM,uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    uint j=cfg.x+i;
    Dual61 a=tree[2*j], b=tree[2*j+1];
    tree[j]={addf(mulf(a.x,b.y),mulf(a.y,b.x)),mulf(a.y,b.y)};
}
kernel void rv_equal(device const Ext61 *low [[buffer(0)]],device const Ext61 *high [[buffer(1)]],
                     device Ext61 *dst [[buffer(2)]],PARAM,uint i [[thread_position_in_grid]]) {
    if (i<cfg.x) dst[i]=mulf(low[i%cfg.y],high[i/cfg.y]);
}
// Cubic GKR. Factor out the public equality polynomial to compute
// only the two free coefficients of the residual quadratic.
inline Ext61 frac_gate(Dual61 a, Dual61 b, Ext61 r) {
    return addf(mulf(a.x,b.y),mulf(addf(b.x,mulf(r,b.y)),a.y));
}
inline Dual61 sub_dual(Dual61 a, Dual61 b) {return {subf(a.x,b.x),subf(a.y,b.y)};}
kernel void rv_cubic(device const Dual61 *f [[buffer(0)]],device const Ext61 *eq [[buffer(1)]],
                       device Ext61 *parts [[buffer(2)]], constant Ext61 &rho [[buffer(3)]], PARAM, IDS) {
    f+=cfg.y;
    Ext61 z[2]={};
    for(uint i=512*g.x+t;i<min(cfg.x,512*g.x+512);i+=128) {
        Dual61 a=f[4*i], b=f[4*i+1], da=sub_dual(f[4*i+2],a), db=sub_dual(f[4*i+3],b);
        Ext61 weight=addf(eq[2*i],eq[2*i+1]);
        z[0]=addf(z[0],mulf(frac_gate(a,b,rho),weight));
        z[1]=addf(z[1],mulf(frac_gate(da,db,rho),weight));
    }
    threadgroup Ext61 tmp[8];
    for(uint j=0;j<2;j++) {
        Ext61 s={sum61(z[j].a),sum61(z[j].b),sum61(z[j].c)};
        if(simd_is_first()) tmp[2*(t/32)+j]=s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<2) parts[2*g.x+t]=addf(addf(tmp[t],tmp[2+t]),addf(tmp[4+t],tmp[6+t]));
}
kernel void rv_gkr_fold(device const Dual61 *f [[buffer(0)]], device const Ext61 *eq [[buffer(1)]],
                          device Dual61 *out [[buffer(2)]], device Ext61 *weights [[buffer(3)]],
                          constant Ext61 &r [[buffer(4)]], PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    f+=cfg.y;
    weights[i]=addf(eq[2*i],mulf(r,subf(eq[2*i+1],eq[2*i])));
    for(uint k=0;k<2;k++) {
        Dual61 a=f[4*i+k],d=sub_dual(f[4*i+k+2],a);
        out[2*i+k]={addf(a.x,mulf(r,d.x)),addf(a.y,mulf(r,d.y))};
    }
}

// Evaluate gate x lane in frequency order once. Reuse these exact
// weights for both the row evaluation and the transpose on folded W.
kernel void rv_spectra(device const uint4 *map [[buffer(0)]],device const Ext61 *v [[buffer(1)]],
                       constant Zp *tw [[buffer(2)]],device Zp *out [[buffer(3)]],PARAM,IDS) {
    uint i=g.x*4+t/32,lane=t%32;
    if(i>=cfg.x)return;
    uint4 a=map[i];
    Ext61 value[2];
    for(uint j=0;j<2;j++){
        uint k=lane+32*j;
        value[j]=mulf(v[a.y+(k>>a.w)],v[a.z+(k&((1u<<a.w)-1))]);
    }
    out[i*32+lane]=ringFFT(Zp(value[0].a,value[1].a),tw,lane);
    out[(i+cfg.x)*32+lane]=ringFFT(Zp(value[0].b,value[1].b),tw,lane);
    out[(i+2*cfg.x)*32+lane]=ringFFT(Zp(value[0].c,value[1].c),tw,lane);
}
kernel void rv_evaluate(device const short *x [[buffer(0)]],device const Zp *key [[buffer(1)]],
                        device const Zp *lut [[buffer(2)]],device const uint4 *map [[buffer(3)]],
                        device Zp *out [[buffer(4)]],PARAM,IDS,uint3 groups [[threadgroups_per_grid]]) {
    threadgroup Zp tmp[384];
    rv_matrix<3,true,false,true>(x,key,lut,nullptr,out,tmp,cfg,g,t,groups.x,map);
}
kernel void rv_adjoint(device const uint4 *map [[buffer(0)]],device const Zp *key [[buffer(1)]],
                       device const Zp *eta [[buffer(2)]],constant Zp *tw [[buffer(3)]],
                       device Ext61 *q [[buffer(4)]], PARAM, IDS) {
    uint i=g.x*4+t/32,lane=t%32;
    if(i>=cfg.x)return;
    Zp a[3]={};
    for(uint j=0;j<3;j++){
        Zp z=key[(j*cfg.x+i)*32+lane];
        for(uint k=0;k<3;k++)a[k]=addz(a[k],mulz(z,eta[(3*j+k)*32+lane]));
    }
    for(uint k=0;k<3;k++)a[k]=ringInverse(a[k],tw,lane);
    for(uint j=0;j<2;j++){
        uint dst=cfg.y+map[i].x*128+lane+32*j;
        Ext61 v={a[0][j],a[1][j],a[2][j]};
        q[dst]=addf(q[dst],v);
        q[dst+64]=addf(q[dst+64],{rv_radix(v.a),rv_radix(v.b),rv_radix(v.c)});
    }
}
kernel void rv_hom(device const Zp *key [[buffer(0)]],device const Zp *ch [[buffer(1)]],
                   device const Ext61 *bias [[buffer(2)]],constant Zp *tw [[buffer(3)]],
                   device Ext61 *q [[buffer(4)]],PARAM, uint t [[thread_position_in_grid]]){
    uint i=t/32,l=t%32;
    if(i>=cfg.z) return;
    Zp f=conjz(ch[i/cfg.x*32+l]),a[3];
    for(uint j=0;j<3;j++)
        a[j]=ringInverse(mulz(f,key[(3*(i%cfg.x)+j)*32+l]),tw,l);
    for(uint j=0;j<2;j++){
        Ext61 v={a[0][j],a[1][j],a[2][j]};
        Ext61 b={};
        if((j|l)==0) b=bias[i];
        rv_expand(q+cfg.y+i*cfg.w*64+l+j*32,subf(b,v),cfg.w);
    }
}
// One threadgroup owns an entire 64K-bit column. Reuse each unpacked
// transform for all seven ranks, then finish in threadgroup memory.
kernel void rv_commit(device const ulong *src [[buffer(0)]],device const Zp *key [[buffer(1)]],
                      device const Zp *lut [[buffer(2)]],constant Zp *tw [[buffer(3)]],
                      device short *dst [[buffer(4)]],device atomic_uint *error [[buffer(5)]],
                      PARAM,IDS) {
    threadgroup Zp tmp[7*256];
    uint l=t%32, warp=t/32, col=g.x+cfg.w, start=((col%256)*cfg.x+col/256)*1024;
    Zp acc[7]={};
    for(uint j=warp;j<1024;j+=8){
        ulong w=src[start+j];
        if(!w) continue;
        Zp a=rv_bits(w,lut,l);
        for(uint k=0;k<7;k++) acc[k]=addz(acc[k],mulz(a,key[(k*1024+j)*32+l]));
    }
    for(uint k=0;k<7;k++) tmp[k*256+t]=acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<7){
        Zp v=0;
        for(uint j=0;j<8;j++) v=addz(v,tmp[warp*256+j*32+l]);
        v=ringInverse(v,tw,l);
        for(uint j=0;j<2;j++) rv_digits(dst+cfg.z+(col*7+warp)*256+l+j*32,long(v[j]),4,error);
    }
}
