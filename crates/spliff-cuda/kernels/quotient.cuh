// Split each public key polynomial in coefficient order and transform
// both digits under both primes. The two forwards use the same reversed
// frequency permutation, so only the final dot needs a scatter.
namespace quotient {
constexpr U B=1u<<15;
static_assert(P1%B==1 && P2%B==1 && P2/B==65024, "B4 split key");
static_assert(2ull*SPLIFF_KEY_BITS*(P2/B)*32768 < L(P1)*P2, "centered CRT dot");
D U rev(U x) { return __brev(x)>>24; }
template<U P> D U mul(U a,U b) { return residue(L(a)*b,P,L(-1)/P); }

template<U P,bool Inverse> D void transform(U *v,const U *tw) {
    U t=threadIdx.x;
#pragma unroll
    for (int s=0;s<8;++s) {
        __syncthreads();
        U groups=Inverse ? 128>>s:1<<s, half=128/groups;
        U g=t/half, i=t+g*half;
        U a=v[i], b=v[i+half], w=tw[groups+g];
        if (!Inverse) b=mul<P>(b,w);
        U diff=canon(a+P-b,P);
        v[i]=canon(a+b,P);
        v[i+half]=Inverse ? mul<P>(diff,w):diff;
    }
    __syncthreads();
}

template<U P> D void inverse(U *v,const U *tw) {
    transform<P,true>(v,tw);
#pragma unroll
    for (int i=threadIdx.x;i<256;i+=128) v[i]=mul<P>(v[i],P-(P-1)/256);
}
template<U P> D void forward(U *v,const U *tw,U *out) {
    transform<P,false>(v,tw);
    out[threadIdx.x]=v[threadIdx.x];
    out[threadIdx.x+128]=v[threadIdx.x+128];
}
extern "C" __global__ void quotient_key(const U *key,const U *tw,U *out,U blocks,U imma) {
    U r=blockIdx.x, poly=blockIdx.y, t=threadIdx.x;
    __shared__ U v[256], a[256];
    U plane=(poly%2)*256;
    v[t]=column_key(key,r,poly/2,plane+rev(t),imma);
    v[t+128]=column_key(key,r,poly/2,plane+rev(t+128),imma);
    if (poly%2) inverse<P2>(v,tw+768); else inverse<P1>(v,tw+512);
    for (int d=0;d<2;++d) {
        U x=d ? v[t]/B:v[t]%B;
        U y=d ? v[t+128]/B:v[t+128]%B;
        U *dst=out+((poly*4+d*2)*blocks+r)*256;
        a[t]=x; a[t+128]=y;
        forward<P1>(a,tw,dst);
        a[t]=x; a[t+128]=y;
        forward<P2>(a,tw+256,dst+blocks*256);
    }
}
extern "C" __global__ void quotient_z(const short *z,const U *tw,U *out,U width,U np,U pack,
                                      U blocks,U sparse) {
    U r=blockIdx.x, batch=blockIdx.y, prime=blockIdx.z, stride=blocks/pack;
    U panel=(batch/TAU)*pack+r/stride, base=(r%stride)*256;
    __shared__ U v[256];
    U nonzero=0;
#pragma unroll
    for (int i=threadIdx.x;i<256;i+=128) {
        int x=panel<np && base+i<width ? z[(panel*width+base+i)*TAU+batch%TAU]:0;
        v[i]=x<0 ? (prime ? P2:P1)+x:U(x);
        nonzero|=U(x);
    }
    U *dst=out+((batch*2+prime)*blocks+r)*256;
    if (sparse && __syncthreads_and(nonzero==0)) {
        dst[threadIdx.x]=dst[threadIdx.x+128]=0;
        return;
    }
    if (prime) forward<P2>(v,tw+256,dst); else forward<P1>(v,tw,dst);
}
template<U P> D U dot(const U *a,const U *b,U n) {
    L lo=0,hi=0;
    U i=0;
    for (;i+4<=n;i+=4) {
        L v=0;
#pragma unroll
        for (U j=0;j<4;++j) v+=L(a[(i+j)*256])*b[(i+j)*256];
        lo+=U(v); hi+=v>>32;
    }
    for (;i<n;++i) {
        L v=L(a[i*256])*b[i*256];
        lo+=U(v); hi+=v>>32;
    }
    // At most 4096 low halves and a reduced high half fit in 64 bits.
    L upper=residue(hi,P,L(-1)/P);
    return residue((upper<<32)+lo,P,L(-1)/P);
}
extern "C" __global__ void quotient_dot(const U *key,const U *z,U *out,U blocks) {
    U coord=blockIdx.x, batch=blockIdx.y, prime=coord%2, f=threadIdx.x;
    const U *a=key+coord*blocks*256+f;
    const U *b=z+(2*batch+prime)*blocks*256+f;
    out[(batch*gridDim.x+coord)*256+rev(f)]=prime ? dot<P2>(a,b,blocks):dot<P1>(a,b,blocks);
}
} // namespace quotient
