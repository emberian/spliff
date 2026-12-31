// Quadratic sumchecks on the narrow W0 commitment. Reuse the encoded
// digits through both transcript barriers, without retaining raw Z.
namespace stage2 {
using radix4::F;
using radix4::Wide;
struct Pair { F a,b; };

// Expand an interval of retained tree coefficients, host digits or an
// implicit alignment gap. Each warp is wholly inside one radix-4 block.
// Report invalid 15-bit inputs separately from the structural zero map.
extern "C" __global__ void w0_encode(const short *src,L *dst,U first,U n,
                                      U shift,U *flags) {
    U i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    int v=src ? int(src[i]) : 0;
    U x=U(v+16384);
    if (src) {
        U live=__any_sync(FULL,v!=0);
        U bad=__any_sync(FULL,x>=32768);
        if (!(i&31) && live) atomicOr(flags+((first+i)>>shift),live|(bad<<1));
    }
    L code=0;
#pragma unroll
    for (U j=0;j<8;j++) {
        U d=((x>>(2*j))&3)-(j==7 ? 0:2);
        code|=L(d&255)<<(8*j);
    }
    dst[first+i]=code;
}

// The low seven digits are centered, the top digit is unsigned.
D int decode(L x) {
    return __dp4a(int(x),0x40100401,-5462)
         + 256*__dp4a(int(x>>32),0x40100401,0);
}

// The largest block batch contains 1024 signed 15-bit terms. Even the
// low product sum is below 2^56, including all warp reductions.
struct Dot {
    long long lo[4],hi[4];
    D void mac(int d,F w) {
#pragma unroll
        for (int j=0;j<4;j++) {
            lo[j]+=(long long)d*U(w.v[j]);
            hi[j]+=(long long)d*U(w.v[j]>>32);
        }
    }
    D F finish() const {
        F v;
#pragma unroll
        for (int j=0;j<4;j++) v.v[j]=signed_dot60(lo[j],hi[j]);
        return v;
    }
};

// Compute both transmitted evaluations in one read. In the last odd
// pair only, the right row is the implicit zero suffix of its group.
extern "C" __global__ void w0_grid(const Pair *in,U width,U count,F *out) {
    U half_width=(width+1)/2;
    F zero={},two={};
    for (U i=128*blockIdx.x+threadIdx.x;i<count;i+=128*gridDim.x) {
        U j=2*i-((width&1)?i/half_width:0);
        Pair a=in[j], b=(width&1) && i%half_width==half_width-1 ? Pair{}:in[j+1];
        zero=zero+a.a*a.b;
        two=two+(b.a+b.a-a.a)*(b.b+b.b-a.b);
    }
    radix4::emit(zero,out);
    __syncthreads();
    radix4::emit(two,out+gridDim.x);
}

extern "C" __global__ void w0_bind(const Pair *in,U width,U count,F x,Pair *out) {
    U i=128*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    U half_width=(width+1)/2, j=2*i-((width&1)?i/half_width:0);
    Pair a=in[j], b=(width&1) && i%half_width==half_width-1 ? Pair{}:in[j+1];
    out[i]={radix4::mix(a.a,b.a,x),radix4::mix(a.b,b.b,x)};
}

extern "C" __global__ void gram_wires(const L *z,U panel,U plane,U wires,U rows,
                                      const F *weights,F diag,Pair *out) {
    U i=128*blockIdx.x+threadIdx.x, p=blockIdx.y;
    if (i>=wires) return;
    Dot a={},b={};
#pragma unroll 2
    for (U j=0;j<TAU;j++) {
        int v=decode(z[j*plane+p*panel+i]);
        if (v) {
            a.mac(v,weights[j]);
            b.mac(v,weights[TAU+j]);
        }
    }
    out[p*rows+i]={a.finish(),b.finish()-diag};
}

// The row offsets and signed wire indices describe one public cone,
// shared across all panels. Undo the wire's diagonal shift before
// applying the form, and subtract it once on the resulting row.
extern "C" __global__ void gram_forms(Pair *out,U wires,U rows,const U *offset,F diag) {
    U i=128*blockIdx.x+threadIdx.x;
    if (i>=rows-wires) return;
    out+=blockIdx.y*rows;
    const U *terms=offset+rows-wires+1;
    F a={},b={};
    for (U j=offset[i];j<offset[i+1];j++) {
        U code=terms[j];
        Pair x=out[code>>4];
        x.b=x.b+diag;
        // Folded parity and carry gates use powers of two up to 8.
        for (U k=(code>>1)&7;k;k--) { x.a=x.a+x.a; x.b=x.b+x.b; }
        if (code&1) { a=a-x.a; b=b-x.b; }
        else { a=a+x.a; b=b+x.b; }
    }
    out[wires+i]={a,b-diag};
}

// The 64 products in an output coefficient contribute at most
// 256 canonical base-field products per convolution limb (< 2^128).
extern "C" __global__ void b4_adjoint(const F *shift,const F *u,F *dst) {
    U i=threadIdx.x, c=i%64;
    shift+=256*blockIdx.x;
    Wide v[7]={};
#pragma unroll 2
    for (U d=0;d<64;d++) {
        U s=(i+d)/64;
        F a=shift[(s%4)*64+d], b=u[(c+d)%64];
        if (s==4) a=F{}-a;
#pragma unroll
        for (int k=0;k<4;k++)
#pragma unroll
            for (int l=0;l<4;l++) v[k+l].mac(a.v[k],b.v[l]);
    }
    F y;
#pragma unroll
    for (int j=0;j<4;j++) y.v[j]=v[j].reduce();
#pragma unroll
    for (int j=0;j<3;j++) {
        Wide w={};
        w.mac(v[j+4].reduce(),155081206635847819ull);
        y.v[j]=add60(y.v[j],w.reduce());
    }
    dst[256*blockIdx.x+i]=y;
}

struct Block { L first; F weight; };
// Threads traverse consecutive coefficients of one block at a time.
// Matrix, sparse and tensor terms all share the same signed dot.
extern "C" __global__ void w0_matrix(const L *digits,const F *base,U cols,
                                     const Block *blocks,U n,U batch,Pair *terms) {
    U i=128*blockIdx.x+threadIdx.x;
    if (i>=64*cols) return;
    Dot dot={};
    U first=blockIdx.y*batch;
    for (U j=first;j<min(n,first+batch);j++) {
        int d=decode(digits[64*blocks[j].first+i]);
        if (d) dot.mac(d,blocks[j].weight);
    }
    terms[blockIdx.y*64*cols+i]={base[i],dot.finish()};
}

extern "C" __global__ void w0_scatter(Pair *rings,const Pair *terms,U cols,
                                      const Block *blocks,U n) {
    U i=128*blockIdx.x+threadIdx.x;
    if (i>=cols*n) return;
    Block block=blocks[i/cols];
    Pair &r=rings[block.first+i%cols];
    r.a=r.a+terms[i%cols].a*block.weight;
}

// The tensor projection first contracts the 18 Z columns. Its two
// outer signs are common across all coefficients of a 64-wire ring.
extern "C" __global__ void w0_z(const L *z,U plane,const F *beta,F *values) {
    U i=128*blockIdx.x+threadIdx.x;
    if (i>=plane) return;
    Dot dot={};
#pragma unroll
    for (U j=0;j<TAU;j++) dot.mac(decode(z[j*plane+i]),beta[j]);
    values[i]=dot.finish();
}

struct Projection {
    const signed char *s1,*s2,*b3;
    const F *eta,*beta;
    U n1,n2,n3;
    D int sign(U k,U i) const {
        return s1[k*n1+i/n2]*s2[k*n2+i%n2];
    }
};
extern "C" __global__ void w0_projection(Projection j,const F *values,Pair *out) {
    U i=128*blockIdx.x+threadIdx.x;
    U k=(i/64)%768, lo=(i/(768*64))*64+i%64;
    int sign=j.b3[k*j.n3+lo];
    F left=sign>0 ? j.eta[k] : sign<0 ? F{}-j.eta[k] : F{};
    F sum={};
    // A warp shares both signs. Skip a whole second-axis panel when
    // the first sign vanishes, and hoist its stride out of the loop.
    for (U a=0;a<j.n1;a++) {
        int s1=j.s1[k*j.n1+a];
        if (!s1) continue;
        const F *panel=values+a*j.n2*j.n3+lo;
#pragma unroll 4
        for (U b=0;b<j.n2;b++) {
            int s=s1*j.s2[k*j.n2+b];
            if (s) {
                F x=panel[b*j.n3];
                sum=s>0 ? sum+x : sum-x;
            }
        }
    }
    out[i]={left,sum};
}

extern "C" __global__ void w0_complete(Projection j,const Pair *terms,Pair *out,U plane) {
    U i=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if (i>=plane) return;
    U lo=i%(j.n3/64), r=i/(j.n3/64);
    F sum={};
    for (U k=lane;k<768;k+=32) {
        int s=j.sign(k,r);
        if (s) {
            F x=terms[lo*768+k].a;
            sum=s>0 ? sum+x : sum-x;
        }
    }
    sum=radix4::warp_sum(sum);
#pragma unroll
    for (U k=0;k<4;k++) sum.v[k]=__shfl_sync(FULL,sum.v[k],0);
    if (lane<TAU) {
        Pair &x=out[lane*plane+i];
        x.a=x.a+sum*j.beta[lane];
    }
}

// One warp per ring, including every aligned gap. Padding participates
// in the subsequent pair reductions with exactly zero linear weight.
extern "C" __global__ void w0_contract(const L *digits,U n,const F *weights,Pair *out) {
    U i=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if (i>=n) return;
    Dot dot={};
    int a=decode(digits[64*i+lane]), b=decode(digits[64*i+lane+32]);
    if (__any_sync(FULL,a|b)) {
        dot.mac(a,weights[lane]);
        dot.mac(b,weights[lane+32]);
    }
    F x=radix4::warp_sum(dot.finish());
    if (!lane) out[i]={F{},x};
}
} // namespace stage2
