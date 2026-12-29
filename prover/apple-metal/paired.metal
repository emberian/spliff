// Precontract alpha with a and d. The two sums here are exactly
// <a, V_i alpha> and <d, V_i alpha>. No tall V' buffer.
inline Dual61 contract_bits(device const uint *v, device const Dual61 *lut,
                            uint row, uint4 cfg, Ext61 gamma, bool fast) {
    Dual61 p={};
    if(row<cfg.x) {
        for(uint i=0;i<cfg.z;i+=8) {
            uint index=0;
            for(uint j=0;j<8;++j)
                index |= ((v[(i+j)*cfg.y+(row>>5)]>>(row&31))&1u)<<j;
            Dual61 z=lut[i*32+index];
            p.x=addf(p.x,z.x);
            if(!fast) p.y=addf(p.y,z.y);
        }
    }
    p.y=subf(fast?p.x:p.y,gamma);
    return p;
}
inline Poly61 term(Dual61 a, Dual61 b) {
    return {mulf(a.x,a.y),mulf(b.x,b.y),mulf(subf(b.x,a.x),subf(b.y,a.y))};
}
inline void reduce_tile(Poly61 p, threadgroup Poly61 *tmp, device Poly61 *dst, uint t) {
    Poly61 s=sump(p);
    if(simd_is_first()) tmp[t/32]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t==0) *dst=addp(addp(tmp[0],tmp[1]),addp(tmp[2],tmp[3]));
}
kernel void paired_first(device const uint *v [[buffer(0)]],
                         device const Dual61 *lut [[buffer(1)]],
                         constant Ext61 &gamma [[buffer(2)]],
                         device Dual61 *table [[buffer(3)]],
                         device Poly61 *partial [[buffer(4)]], PARAM, IDS) {
    threadgroup Poly61 tmp[4];
    uint j=g.x*128+t;
    uint dim=128*(cfg.w>>1);
    uint block=j/dim;
    uint row=2*(j%dim);
    auto src=v+block*cfg.y*cfg.z;
    Dual61 a=contract_bits(src,lut,row,cfg,gamma,bool(cfg.w&1u));
    Dual61 b=contract_bits(src,lut,row+1,cfg,gamma,bool(cfg.w&1u));
    table[2*j]=a;
    table[2*j+1]=b;
    reduce_tile(term(a,b),tmp,partial+g.x,t);
}
inline Dual61 interp(Dual61 a,Dual61 b,Ext61 r) {
    return {addf(a.x,mulf(subf(b.x,a.x),r)),addf(a.y,mulf(subf(b.y,a.y),r))};
}
kernel void paired_next(device const Dual61 *src [[buffer(0)]],
                        device Dual61 *dst [[buffer(1)]],
                        constant Ext61 &r [[buffer(2)]],
                        device Poly61 *partial [[buffer(3)]], PARAM, IDS) {
    threadgroup Poly61 tmp[4];
    uint j=g.x*128+t;
    Dual61 a=interp(src[4*j],src[4*j+1],r);
    Dual61 b=interp(src[4*j+2],src[4*j+3],r);
    dst[2*j]=a;
    dst[2*j+1]=b;
    reduce_tile(term(a,b),tmp,partial+g.x,t);
}

// Pair two signed lanes in each uint, using 8*127 bias per LUT entry.
// Flush each 256-column segment before either half can exceed 65024.
kernel void packed_lut(device const char *alpha [[buffer(0)]],
                       device uint *lut [[buffer(1)]], PARAM, IDS) {
    uint base=g.x*8, ix=g.y*128+t;
    for(uint j=0;j<10;++j) {
        int2 acc=1016;
        for(uint k=0;k<8;++k) {
            if(ix&(1u<<k)) {
                if(2*j<cfg.z) acc.x+=int(alpha[(base+k)*cfg.z+2*j]);
                if(2*j+1<cfg.z) acc.y+=int(alpha[(base+k)*cfg.z+2*j+1]);
            }
        }
        lut[g.x*2560+(j<8?ix*8+j:2048+2*ix+j-8)]=uint(acc.x)+(uint(acc.y)<<16);
    }
}
kernel void packed_fold(device const uint *w [[buffer(0)]],
                        device const uint *lut [[buffer(1)]],
                        device int *z [[buffer(2)]], PARAM, IDS) {
    uint row=g.x*128+t;
    int result[20]={};
    for(uint b=0;b<cfg.y;b+=256) {
        uint4 a=0,d=0;
        uint2 last=0;
        for(uint k=0;k<32;++k) {
            uint ix=0;
            for(uint l=0;l<8;++l)
                ix|=((w[(b+k*8+l)*cfg.x+(row>>5)]>>(row&31))&1u)<<l;
            auto p=lut+(b/8+k)*2560;
            a+=((device const uint4 *)p)[ix*2];
            d+=((device const uint4 *)p)[ix*2+1];
            last+=((device const uint2 *)(p+2048))[ix];
        }
        uint s[10]={a.x,a.y,a.z,a.w,d.x,d.y,d.z,d.w,last.x,last.y};
        for(uint j=0;j<10;++j) {
            result[2*j]+=int(s[j]&65535)-32512;
            result[2*j+1]+=int(s[j]>>16)-32512;
        }
    }
    for(uint j=0;j<20;++j)
        if(j<cfg.z) z[row*cfg.z+j]=result[j];
}


struct Solve { uint dst,lo,hi,n,src[9]; };
kernel void trace_tile(device const uint *input [[buffer(0)]], device const Solve *ops [[buffer(1)]],
        device uint *scratch [[buffer(2)]], device const uint *row [[buffer(3)]],
        device uint *w [[buffer(4)]],device uint *v [[buffer(5)]],device uint *tile [[buffer(6)]],
        device const uint *level [[buffer(7)]],PARAM,IDS) {
    uint tid=g.x*4+t/32,n=cfg.x,lanes=cfg.y,height=cfg.z,gates=cfg.w,lane=t%32;
    bool sha=gates==27648;
    uint inputs=sha?768:256, ties=sha?768:128;
    uint wbase=inputs+2;
    device uint *mem=scratch+tid*level[0];
    if(lane==0)mem[1]=~0u;
    for(uint j=lane;j<inputs;j+=32){
        uint x=input[tid*inputs+j];
        mem[j+2]=x;
        if(j<ties)mem[j+wbase]=x;
    }
    for(uint depth=0;depth<level[1];++depth){
        simdgroup_barrier(mem_flags::mem_device);
        for(uint j=level[depth+2]+lane;j<level[depth+3];j+=32) {
            device const Solve &op=ops[j];
            uint a=0,b=0,c=0;
            for(uint h=0;h<op.n;++h) {
                uint k=op.src[h],x=mem[k&0x7fffffffu];
                uint neg=uint(int(k)>>31);
                uint carry=(a^neg)&x;
                c^=(b^neg)&carry;
                b^=carry;
                a^=x;
            }
            if(op.lo)mem[op.lo]=b;
            if(op.hi)mem[op.hi]=c;
            mem[op.dst]=a;
        }
    }
    simdgroup_barrier(mem_flags::mem_device);
    uint cols=32*n/lanes, wordCount=height/32;
    uint per=lanes==16?2:1;
    for(uint j=lane;j<height/lanes/per;j+=32) {
        uint i=j*per;
        uint a=i<gates?mem[wbase+i]:0,b=i<gates?mem[row[i]]:0;
        for(uint u=0;u<per;++u) {
            uint pos=(i*lanes+(tid*32)%lanes)/32,col=tid*32/lanes+u;
            uint dst=col*wordCount+pos;
            uint sw=((pos>>11)*cols+col)*2048+(pos&2047);
            uint x=a,y=b;
            if(per==2&&i<gates){
                x=((a>>(16*u))&65535u)|((mem[i+wbase+1]>>(16*u))<<16);
                y=((b>>(16*u))&65535u)|((mem[row[i+1]]>>(16*u))<<16);
            }
            w[dst]=tile[sw]=x;v[dst]=y;
        }
    }
}

// Radix-2 transforms over Fp[i], i^2=-1. One SIMD group per ring.
using Zp=ulong2;
inline Zp addz(Zp a,Zp b){return min(a+b,a+b-Q61);}
inline Zp subz(Zp a,Zp b){return min(a-b,a+Q61-b);}
inline Zp conjz(Zp a){return Zp(a.x,sub61(0,a.y));}
inline Zp mulz(Zp a,Zp b){
    return Zp(sub61(prod61(a.x,b.x),prod61(a.y,b.y)),
              plus61(prod61(a.x,b.y),prod61(a.y,b.x)));
}
inline Zp other(Zp z,uint h) {
    return as_type<ulong2>(simd_shuffle_xor(as_type<uint4>(z),ushort(h)));
}
inline Zp ringFFT(Zp x, constant Zp *tw,uint lane){
    #pragma unroll
    for(uint h=16;h;h>>=1){
        Zp y=other(x,h);
        Zp a=(lane&h)?y:x,b=(lane&h)?x:y;
        b=mulz(b,tw[(16+lane/2)/h]);
        x=(lane&h)?subz(a,b):addz(a,b);
    }
    return x;
}
inline Zp ringInverse(Zp x,constant Zp *tw,uint lane){
    #pragma unroll
    for(uint h=1;h<=16;h*=2){
        Zp y=other(x,h);
        x=(lane&h)?mulz(subz(y,x),conjz(tw[(16+lane/2)/h])):addz(x,y);
    }
    return (x>>5)|((x&31ul)<<56);
}
inline ulong signed61(int x){return x<0?Q61-ulong(-x):ulong(x);}
inline Zp readZ(device const int *x,uint lane) {
    return Zp(signed61(x[lane]),signed61(x[32+lane]));
}
inline void writeZ(device ulong *dst,uint lane,Zp x) {
    dst[lane]=x.x;dst[lane+32]=x.y;
}
template<int bits>
inline void applyMatrix(device const int *w,device const Zp *a,constant Zp *tw,
                    device Zp *out,uint4 cfg,uint3 g,uint t,uint parts,threadgroup Zp *scratch){
    uint n=cfg.x,h=cfg.y,lane=t%32,sg=t/32;
    Zp acc[10]={};
    for(uint j=g.x*4+sg;j<n;j+=parts*4) {
        Zp x;
        if(bits==2){
            auto p=(device const long*)w+64*j;
            long u=p[lane],v=p[32+lane];
            x=Zp(u<0?Q61-ulong(-u):ulong(u),v<0?Q61-ulong(-v):ulong(v));
        }else x=readZ(w+cfg.z+64*(n*g.y+j),lane);
        x=ringFFT(x,tw,lane);
        for(uint i=0;i<h;++i)
            acc[i]=addz(acc[i],mulz(a[(i*n+j)*32+lane],x));
    }
    for(uint i=0;i<h;++i)scratch[i*128+t]=acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=t;j<h*32;j+=128){
        uint k=j/32*128+lane;
        Zp z=addz(addz(scratch[k],scratch[k+32]),addz(scratch[k+64],scratch[k+96]));
        out[((g.y*h+j/32)*parts+g.x)*32+lane]=z;
    }
}
#define MAT(name,packed) kernel void name(device const int *w [[buffer(0)]],device const Zp *a [[buffer(1)]], \
    constant Zp *tw [[buffer(2)]],device Zp *out [[buffer(3)]],PARAM,IDS,uint3 groups [[threadgroups_per_grid]]){\
    threadgroup Zp tmp[10*128];applyMatrix<packed>(w,a,tw,out,cfg,g,t,groups.x,tmp);}
MAT(matrix_long,2)
MAT(matrix_digits,false)
kernel void matrix_reduce(device const Zp *src [[buffer(0)]],constant Zp *tw [[buffer(1)]],
                          device ulong *out [[buffer(2)]],PARAM,IDS){
    uint j=g.x*4+t/32,lane=t%32;
    if(j>=cfg.y)return;
    Zp x=0;
    for(uint k=0;k<cfg.x;++k)x=addz(x,src[(j*cfg.x+k)*32+lane]);
    writeZ(out+64*j,lane,ringInverse(x,tw,lane));
}
// Balanced radix 2^16. Whole rings of digits stay adjacent.
kernel void digits(device const ulong *x [[buffer(0)]],device int *out [[buffer(1)]],PARAM,IDS){
    uint j=g.x*128+t;
    if(j>=cfg.x)return;
    long v=long(x[j]);if(v>long(Q61>>1))v-=long(Q61);
    for(uint i=0;i<cfg.y;++i){
        int d=int((v+32768)&65535)-32768;
        out[cfg.z+(j/64*cfg.y+i)*64+j%64]=d;
        v=(v-d)>>16;
    }
}

// Sumcheck for <q,x>. Absent suffix entries are the zero polynomial.
kernel void linear_first(device const Ext61 *q [[buffer(0)]],device const int *x [[buffer(1)]],
        device Dual61 *dst [[buffer(2)]],device Poly61 *part [[buffer(3)]],PARAM,IDS) {
    threadgroup Poly61 tmp[4];
    uint j=g.x*256+2*t;
    Dual61 a={},b={};
    if(j<cfg.x){
        a={q[j],{signed61(x[j]),0,0}};b={q[j+1],{signed61(x[j+1]),0,0}};
        dst[j]=a;dst[j+1]=b;
    }
    reduce_tile(term(a,b),tmp,part+g.x,t);
}
kernel void linear_next(device const Dual61 *src [[buffer(0)]],device Dual61 *dst [[buffer(1)]],
    constant Ext61 &r [[buffer(2)]],device Poly61 *part [[buffer(3)]],PARAM,IDS) {
    threadgroup Poly61 tmp[4];
    uint i=g.x*512+4*t;
    Dual61 a={},b={},z={};
    if(i<cfg.x) {
        a=interp(src[i],i+1<cfg.x?src[i+1]:z,r);
        dst[i/2]=a;
        if(i+2<cfg.x){
            b=interp(src[i+2],i+3<cfg.x?src[i+3]:z,r);
            dst[i/2+1]=b;
        }
    }
    reduce_tile(term(a,b),tmp,part+g.x,t);
}
kernel void alpha_columns(device const int *src [[buffer(0)]],device int *dst [[buffer(1)]],PARAM,IDS){
    uint j=g.x*128+t;
    dst[g.y*cfg.x+j]=src[j*cfg.y+g.y];
}
// Negacyclic challenge fold followed by an exact two-plane radix reset.
// Each term is a signed short times a quinary challenge coefficient.
template<bool packed>
inline void resetFold(device const int *x,device const int *c,device int *dst,
                      uint4 cfg,uint t,uint3 g) {
    uint i=g.x*128+t,base=i&~63u,k=i&63u;
    int z=0;
    for(uint j=0;j<cfg.y;++j) {
        uint s=j*cfg.x+base;
        if(packed)s=(((base>>16)*cfg.y+j)*65536+(base&65535))>>5;
        for(uint h=0;h<64;++h) {
            int v=packed?int((uint(x[s+h/32])>>(h%32))&1):x[s+h];
            int a=c[j*64+((k-h)&63)];
            z+=v*(h>k?-a:a);
        }
    }
    int d=((z+32768)&65535)-32768;
    dst[cfg.z+2*base+k]=d;dst[cfg.z+2*base+k+64]=(z-d)>>16;
}
#define RESET(name,packed) kernel void name(device const int *x [[buffer(0)]],device const int *c [[buffer(1)]], \
    device int *dst [[buffer(2)]],PARAM,IDS){resetFold<packed>(x,c,dst,cfg,t,g);}
RESET(reset_bits,true)
RESET(reset_digits,false)

// Byte LUT is shared by both arms. Eight canonical residues sum to
// less than 2^64. Delay the reduction across the whole transform.
template<uint H>
inline void packedMatrix(device const uint2 *w,device const Zp *key,device const Zp *lut,
        device Zp *out,uint4 cfg,uint3 g,uint t,uint parts,threadgroup Zp *tmp){
    uint lane=t%32,sg=t/32,n=cfg.x;
    Zp acc[H]={};
    for(uint j=4*g.x+sg;j<n;j+=4*parts){
        uint2 p=w[(j/1024*cfg.w+g.y)*1024+j%1024];
        Zp v=0;
        #pragma unroll
        for(uint b=0;b<8;++b){
            uint ix=(p[b/4]>>(8*(b%4)))&255;
            v+=lut[(b*256+ix)*32+lane];
        }
        v=Zp(norm61(v.x),norm61(v.y));
        #pragma unroll
        for(uint k=0;k<H;k++)
            acc[k]=addz(acc[k],mulz(key[(k*n+j)*32+lane],v));
    }
    for(uint k=0;k<H;++k)tmp[k*128+t]=acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=t;k<32*H;k+=128){
        uint i=k/32*128+lane;
        out[((g.y*H+k/32)*parts+g.x)*32+lane]=addz(addz(tmp[i],tmp[i+32]),addz(tmp[i+64],tmp[i+96]));
    }
}
#define BITMAT(name,H) kernel void name(device const uint2 *w [[buffer(0)]],device const Zp *key [[buffer(1)]], \
    device const Zp *lut [[buffer(2)]],device Zp *out [[buffer(3)]],PARAM,IDS,uint3 groups [[threadgroups_per_grid]]){\
    threadgroup Zp tmp[H*128];packedMatrix<H>(w,key,lut,out,cfg,g,t,groups.x,tmp);}
BITMAT(bits3,3)
BITMAT(bits10,10)

// J=X-D in coefficient order. Reverse the 64 witness bits once, then
// rotate to obtain each output of the negacyclic product. Coefficients
// above k wrap with a minus sign, hence the swap of X and D there.
kernel void ternary(device const ulong *w [[buffer(0)]],device const ulong2 *planes [[buffer(1)]],
    device ulong *out [[buffer(2)]],PARAM,IDS){
    uint row=g.x/16,k=(g.x%16)*4+t/32,lane=t%32;
    int acc[8]={};
    ulong mask=~0ul>>(63-k);
    for(uint i=lane;i<cfg.x;i+=32){
        ulong2 p=planes[row*cfg.x+i];
        ulong swap=(p.x^p.y)&~mask;
        p^=swap;
        for(uint j=0;j<8;++j) {
            uint2 bits=as_type<uint2>(w[(g.y*8+j)*cfg.x+i]);
            ulong rev=as_type<ulong>(reverse_bits(bits.yx));
            ulong v=rotate(rev,ulong((k+1)%64));
            uint2 x=popcount(as_type<uint2>(v&p.x)),d=popcount(as_type<uint2>(v&p.y));
            acc[j]+=int(x.x+x.y)-int(d.x+d.y);
        }
    }
    for(uint j=0;j<8;++j){
        int v=simd_sum(acc[j]);
        if(!lane)out[((g.y*8+j)*4+row)*64+k]=signed61(v);
    }
}
