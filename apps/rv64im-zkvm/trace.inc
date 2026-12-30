// Shared CUDA and Metal row compiler. A word holds 32 instances of one
// circuit node. Input is slot-major, without bit-plane or column padding.
#ifdef __METAL_VERSION__
#define RV_ENTRY kernel void
#define RV_ARG(type,name,num) device type *name [[buffer(num)]]
#define RV_CFG PARAM, uint id [[thread_position_in_grid]]
#define RV_BALLOT(b) simd_sum(uint(b) << (id & 31))
#define RV_INLINE inline
#define RV_F Ext61
#define RV_PAIR Dual61
#define RV_MUL prod61
#define RV_FIELD mulf
#define RV_ADD addf
#define RV_NEG signed61
#else
using uint = unsigned;
#define RV_ENTRY ENTRY
#define RV_ARG(type,name,num) type *name
#define RV_CFG uint4 cfg
#define id IDX
#define RV_BALLOT(b) __ballot_sync(~0u,b)
#define RV_INLINE FN
#define RV_F F
#define RV_PAIR Pair
#define RV_MUL mul
#define RV_FIELD(a,b) ((a)*(b))
#define RV_ADD(a,b) ((a)+(b))
#define RV_NEG residue
#endif
#ifndef __METAL_VERSION__
// Exchange lane bits with coefficient bits. Applying this twice gives
// the original 32 words. Each lane now owns a complete packed plane.
RV_INLINE uint rv_transpose(uint value) {
    uint lane = threadIdx.x & 31;
#pragma unroll
    for (uint step = 1; step <= 16; step *= 2) {
        uint low = 0xffffffffu / ((1u << step) + 1);
        uint peer = __shfl_xor_sync(~0u, value, step);
        value = lane & step ? (value & ~low) | ((peer >> step) & low)
                            : (value & low) | ((peer & low) << step);
    }
    return value;
}
RV_ENTRY rv_unpack(const uint *src, const uint4 *slots, uint *dst, uint *w, RV_CFG){
#else
RV_ENTRY rv_unpack(RV_ARG(const uint,src,0),RV_ARG(const uint4,slots,1),RV_ARG(uint,dst,2),RV_CFG){
#endif
    uint row=id%cfg.x, idx=id/cfg.x;
    if(idx==0){
        if(row%32==0) { dst[row/32]=0; dst[(cfg.x+row)/32]=~0u; }
        return;
    }
    // s.x is the bit position in the instance stream, s.z the width.
    uint4 s=slots[idx-1];
    uint word=s.x/32,shift=s.x%32;
    uint v=src[cfg.y+word*cfg.x+row]>>shift;
    if(shift+s.z>32) v|=src[cfg.y+(word+1)*cfg.x+row]<<(32-shift);
#ifndef __METAL_VERSION__
    uint plane = rv_transpose(v), bit = row % 32;
    if (bit < s.z) {
        dst[(s.y+bit)*(cfg.x/32)+row/32] = plane;
        uint wordInTable = row/32;
        w[(wordInTable/cfg.z)*cfg.w + s.w + bit*cfg.z + wordInTable%cfg.z] = plane;
    }
#else
    for(uint j=0;j<s.z;j++){
        uint b=RV_BALLOT((v>>j)&1);
        if(row%32==0) dst[(s.y+j)*(cfg.x/32)+row/32]=b;
    }
#endif
}
RV_ENTRY rv_nodes(RV_ARG(const uint4,ops,0),RV_ARG(uint,v,1),RV_CFG){
    uint j=id%cfg.x, t=id/cfg.x;
    if(t>=cfg.z) return;
    uint4 op=ops[t+cfg.y];
    uint a=v[op.x*cfg.x+j], b=v[op.y*cfg.x+j];
    // Copy uses XOR with zero. Affine outputs on valid rows are Boolean.
    uint value=a^b;
    if(op.z!=~0u) value=(a&b)|(value&v[op.z*cfg.x+j]);
    v[op.w*cfg.x+j]=value;
}
RV_ENTRY rv_planes(RV_ARG(const uint,v,0),RV_ARG(const uint4,rows,1),
                   RV_ARG(uint,w,2),RV_ARG(uint,cone,3),RV_CFG) {
    uint i=id/cfg.x,j=id%cfg.x;
    if(i>=cfg.y) return;
    uint4 row=rows[i];
    uint value=v[row.x*cfg.x+j], pos=j/cfg.z*row.z+row.y+j%cfg.z;
    if(row.w) cone[pos]=value;
    else w[pos]=value;
}
RV_ENTRY rv_taps(RV_ARG(const uint,v,0),RV_ARG(const uint,bits,1),RV_ARG(uint,dst,2),RV_CFG){
    uint i=id/cfg.x,j=id%cfg.x,a=0;
#ifndef __METAL_VERSION__
    uint node = bits[32*i + j%32];
    a = rv_transpose(v[node*(cfg.x/32)+j/32]);
#else
    for(uint k=0;k<32;k++){
        uint b=bits[32*i+k];
        a|=((v[b*(cfg.x/32)+j/32]>>(j%32))&1)<<k;
    }
#endif
    dst[id]=a;
}
RV_ENTRY rv_neutral(RV_ARG(RV_PAIR,tree,0),RV_CFG){
    RV_PAIR p={}; p.y.a=1;
    tree[cfg.x+id]=p;
}
RV_INLINE RV_F rv_scale(RV_F a,uint x){
    return {RV_MUL(a.a,x),RV_MUL(a.b,x),RV_MUL(a.c,x)};
}
// Each port occupies one descriptor. Its tuple is a dot product of
// unsigned 32-bit limbs with the transcript-derived field coefficients.
RV_ENTRY rv_leaves(RV_ARG(const uint,src,0),RV_ARG(const uint4,ports,1),RV_ARG(const RV_F,coeff,2),
                   RV_ARG(RV_PAIR,tree,3),RV_ARG(const uint,frequency,4),RV_CFG) {
    uint i=id/cfg.x,j=id%cfg.x,h=cfg.x/256;
    uint4 p=ports[i];
    RV_F f=coeff[0];
    for(uint k=p.x;k<p.y;k++) f=RV_ADD(f,rv_scale(coeff[k+1],src[k*cfg.x+j]));
    RV_PAIR result={}; result.y=f;
    if(j<p.z) result.x.a=RV_NEG(int(p.w)*(cfg.z?int(frequency[2*j+i]):1));
    tree[cfg.y+(i*h+j%h)*256+j/h]=result;
}
RV_ENTRY rv_products(RV_ARG(const uint,src,0),RV_ARG(const uint4,forms,1),RV_ARG(const RV_F,coeff,2),
                     RV_ARG(RV_PAIR,dst,3),RV_CFG) {
    uint j=id%cfg.x,h=cfg.x/256;
    uint4 p=forms[id/cfg.x];
    RV_F a={}, b={};
    for(uint k=p.x;k<p.y;k++) a=RV_ADD(a,rv_scale(coeff[k+1],src[k*cfg.x+j]));
    for(uint k=p.y;k<p.z;k++) b=RV_ADD(b,rv_scale(coeff[k+1],src[k*cfg.x+j]));
    a=RV_FIELD(a,coeff[p.w]);
    a=RV_FIELD(a,coeff[cfg.z+j/h]);
    a=RV_FIELD(a,coeff[cfg.z+256+j%h]);
    dst[cfg.y+(id/cfg.x*h+j%h)*256+j/h]={a,b};
}
#ifdef __METAL_VERSION__
#define RV_RADIX(x) rv_radix(x)
#else
#define RV_RADIX(x) radix(x,16)
#endif
// Add one base plane to its section. Digit k repeats it scaled by 65536^k.
RV_ENTRY rv_limbs(RV_ARG(const RV_F,base,0),RV_ARG(RV_F,q,1),RV_CFG){
    if(uint(id)>=cfg.w) return;
    RV_F v=base[cfg.x+id];
    for(uint k=0;k<cfg.y;k++){
        uint p=cfg.z+(uint(id)/64*cfg.y+k)*64+uint(id)%64;
        q[p]=RV_ADD(q[p],v);
        RV_F s={RV_RADIX(v.a),RV_RADIX(v.b),RV_RADIX(v.c)};
        v=s;
    }
}
#ifdef __METAL_VERSION__
#define RV_CONST(type,name,num) constant type *name [[buffer(num)]]
#define RV_Z Zp
#define RV_ZMAKE(a,b) Zp(a,b)
#define RV_BAR conjz
#define RV_ZMUL mulz
#define RV_ZADD addz
#define RV_INVERSE(x,l) ringInverse(x,tw,l)
#define RV_WORD ulong
#else
#define RV_CONST(type,name,num) const type *name
#define RV_Z Z
#define RV_ZMAKE(a,b) Z{a,b}
#define RV_BAR bar
#define RV_ZMUL times
#define RV_ZADD add
#define RV_INVERSE(x,l) fft<true>(x,tw,l)
#define RV_WORD U
#endif
RV_INLINE RV_Z rv_zscale(RV_Z z,RV_WORD s){
    return RV_ZMAKE(RV_MUL(z.x,s),RV_MUL(z.y,s));
}
// Conjugate spectra of the row weights hi[j]*lo, one output ring per
// Fp3 component. lo holds the three transforms of the 64 low weights.
// (h.a + h.b w + h.c w^2)(a + b w + c w^2) with w^3 = 5.
RV_ENTRY rv_rowkey(RV_ARG(const RV_Z,lo,0),RV_ARG(const RV_F,hi,1),RV_ARG(RV_Z,out,2),RV_CFG){
    uint j=uint(id)/32,l=uint(id)%32;
    if(j>=cfg.x) return;
    RV_F h=hi[j];
    RV_Z a=lo[l],b=lo[32+l],c=lo[64+l];
    RV_Z s0=RV_ZADD(rv_zscale(a,h.a),rv_zscale(RV_ZADD(rv_zscale(c,h.b),rv_zscale(b,h.c)),5));
    RV_Z s1=RV_ZADD(RV_ZADD(rv_zscale(b,h.a),rv_zscale(a,h.b)),rv_zscale(rv_zscale(c,h.c),5));
    RV_Z s2=RV_ZADD(RV_ZADD(rv_zscale(c,h.a),rv_zscale(b,h.b)),rv_zscale(a,h.c));
    out[j*32+l]=RV_BAR(s0);
    out[(cfg.x+j)*32+l]=RV_BAR(s1);
    out[(2*cfg.x+j)*32+l]=RV_BAR(s2);
}
// Weights of a folded column: the commitment key adjoint plus the row
// evaluation adjoint. This kernel is the only writer of its section.
RV_ENTRY rv_zterm(RV_ARG(const RV_Z,key,0),RV_ARG(const RV_Z,f,1),RV_ARG(const RV_Z,row,2),
                  RV_ARG(const RV_Z,eta,3),RV_CONST(RV_Z,tw,4),RV_ARG(RV_F,q,5),RV_CFG){
    uint j=uint(id)/32,l=uint(id)%32;
    if(j>=cfg.x) return;
    RV_Z r[3];
    for(uint t=0;t<3;t++) r[t]=RV_ZMAKE(0,0);
    for(uint k=0;k<cfg.w;k++){
        RV_Z b=RV_BAR(key[(k*cfg.x+j)*32+l]);
        for(uint t=0;t<3;t++) r[t]=RV_ZADD(r[t],RV_ZMUL(b,f[(3*k+t)*32+l]));
    }
    for(uint u=0;u<3;u++){
        RV_Z y=RV_BAR(row[(u*cfg.x+j)*32+l]);
        for(uint t=0;t<3;t++) r[t]=RV_ZADD(r[t],RV_ZMUL(y,eta[(3*u+t)*32+l]));
    }
    for(uint t=0;t<3;t++) r[t]=RV_INVERSE(r[t],l);
    for(uint h=0;h<2;h++){
        RV_F v;
        v.a=h?r[0].y:r[0].x;
        v.b=h?r[1].y:r[1].x;
        v.c=h?r[2].y:r[2].x;
        for(uint k=0;k<cfg.z;k++){
            q[cfg.y+(j*cfg.z+k)*64+l+h*32]=v;
            RV_F s={RV_RADIX(v.a),RV_RADIX(v.b),RV_RADIX(v.c)};
            v=s;
        }
    }
}
#ifdef __METAL_VERSION__
#define RV_ZSUB subz
#define RV_UNPACK rv_bits
#define RV_BITS ulong2
#define RV_DEVICE device
#else
#define RV_DEVICE
#define RV_ZSUB sub
#define RV_UNPACK unpack
#define RV_BITS ulonglong2
#endif
RV_INLINE void rv_plane(RV_Z r0,RV_Z r1,RV_Z r2,RV_DEVICE RV_F *out,uint p,uint l,uint add){
    for(uint h=0;h<2;h++){
        RV_F v;
        v.a=h?r0.y:r0.x;
        v.b=h?r1.y:r1.x;
        v.c=h?r2.y:r2.x;
        uint i=p+l+h*32;
        out[i]=add?RV_ADD(out[i],v):v;
    }
}
// Base plane of a commitment key adjoint, sum_k conj(key_k) f_k.
// cfg.z selects accumulation into an existing plane.
RV_ENTRY rv_keyterm(RV_ARG(const RV_Z,key,0),RV_ARG(const RV_Z,f,1),RV_CONST(RV_Z,tw,2),
                    RV_ARG(RV_F,out,3),RV_CFG){
    uint j=uint(id)/32,l=uint(id)%32;
    if(j>=cfg.x) return;
    RV_Z r[3];
    for(uint t=0;t<3;t++) r[t]=RV_ZMAKE(0,0);
    for(uint k=0;k<cfg.w;k++){
        RV_Z b=RV_BAR(key[(k*cfg.x+j)*32+l]);
        for(uint t=0;t<3;t++) r[t]=RV_ZADD(r[t],RV_ZMUL(b,f[(3*k+t)*32+l]));
    }
    for(uint t=0;t<3;t++) r[t]=RV_INVERSE(r[t],l);
    rv_plane(r[0],r[1],r[2],out,j*64,l,cfg.z);
}
// The same adjoint for a signed binary key stored as two bit masks.
RV_ENTRY rv_bitkeyterm(RV_ARG(const RV_BITS,key,0),RV_ARG(const RV_Z,lut,1),RV_ARG(const RV_Z,f,2),
                       RV_CONST(RV_Z,tw,3),RV_ARG(RV_F,out,4),RV_CFG){
    uint j=uint(id)/32,l=uint(id)%32;
    if(j>=cfg.x) return;
    RV_Z r[3];
    for(uint t=0;t<3;t++) r[t]=RV_ZMAKE(0,0);
    for(uint k=0;k<cfg.w;k++){
        RV_BITS m=key[k*cfg.x+j];
        RV_Z b=RV_BAR(RV_ZSUB(RV_UNPACK(m.x,lut,l),RV_UNPACK(m.y,lut,l)));
        for(uint t=0;t<3;t++) r[t]=RV_ZADD(r[t],RV_ZMUL(b,f[(3*k+t)*32+l]));
    }
    for(uint t=0;t<3;t++) r[t]=RV_INVERSE(r[t],l);
    rv_plane(r[0],r[1],r[2],out,j*64,l,cfg.z);
}
#ifdef __METAL_VERSION__
#define RV_SUBF subf
#define RV_LONG long
#else
#define RV_SUBF(a,b) ((a)-(b))
#define RV_LONG long long
#endif
// Signed base-65536 digits of the six base-field planes of the tree cap.
RV_ENTRY rv_capdigits(RV_ARG(const RV_PAIR,tree,0),RV_ARG(short,dst,1),RV_CFG){
    uint i=uint(id)%cfg.x,j=uint(id)/cfg.x;
    if(j>=6) return;
    RV_F f=tree[i].x;
    if(j>=3) f=tree[i].y;
    RV_WORD w=j%3==0?f.a:j%3==1?f.b:f.c;
    RV_LONG v=i?RV_LONG(w):0;
    uint p=j*cfg.x+i;
    for(uint d=0;d<4;d++){
        short digit=short(v);
        dst[cfg.y+(p/64*4+d)*64+p%64]=digit;
        v=(v-digit)>>16;
    }
}
// Cap node weights, a sum of tensor products over the node index bits.
// Term t stores one (x,y) pair per bit, then its coefficient at slot 16.
RV_ENTRY rv_capweights(RV_ARG(const RV_PAIR,axes,0),RV_ARG(RV_F,q,1),RV_CFG){
    uint i=uint(id);
    if(i>=cfg.x) return;
    RV_F x={0,0,0},y={0,0,0};
    for(uint t=0;t<cfg.w;t++){
        RV_F p=axes[t*17].x;
        if(i&1) p=axes[t*17].y;
        for(uint b=1;b<cfg.z;b++){
            RV_F a=axes[t*17+b].x;
            if((i>>b)&1) a=axes[t*17+b].y;
            p=RV_FIELD(p,a);
        }
        x=RV_ADD(x,RV_FIELD(p,axes[t*17+16].x));
        y=RV_ADD(y,RV_FIELD(p,axes[t*17+16].y));
    }
    for(uint j=0;j<6;j++){
        RV_F s=x;
        if(j>=3) s=y;
        RV_F v=s;
        if(j%3==1){v.a=RV_MUL(s.c,5);v.b=s.a;v.c=s.b;}
        if(j%3==2){v.a=RV_MUL(s.b,5);v.b=RV_MUL(s.c,5);v.c=s.a;}
        uint p=j*cfg.x+i;
        for(uint d=0;d<4;d++){
            q[cfg.y+(p/64*4+d)*64+p%64]=v;
            RV_F n={RV_RADIX(v.a),RV_RADIX(v.b),RV_RADIX(v.c)};
            v=n;
        }
    }
}
// Gram weights init*cx_j*(cy_k-[j=k]gamma)+u_j v_k-u_k v_j. The input
// holds cx, cy, u and v, then init and gamma.
RV_ENTRY rv_gramweights(RV_ARG(const RV_F,v,0),RV_ARG(RV_F,q,1),RV_CFG){
    uint w=cfg.x,j=uint(id)/w,k=uint(id)%w;
    if(j>=w) return;
    RV_F cy=v[w+k];
    if(j==k) cy=RV_SUBF(cy,v[4*w+1]);
    RV_F a=RV_FIELD(RV_FIELD(v[4*w],v[j]),cy);
    a=RV_ADD(a,RV_FIELD(v[2*w+j],v[3*w+k]));
    a=RV_SUBF(a,RV_FIELD(v[2*w+k],v[3*w+j]));
    for(uint d=0;d<cfg.z;d++){
        q[cfg.y+(uint(id)/64*cfg.z+d)*64+uint(id)%64]=a;
        RV_F n={RV_RADIX(a.a),RV_RADIX(a.b),RV_RADIX(a.c)};
        a=n;
    }
}
#ifndef __METAL_VERSION__
#undef id
#endif
