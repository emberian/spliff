// Split each public key polynomial in coefficient order and transform
// both digits under both primes. The two forwards use the same reversed
// frequency permutation, so only the final dot needs a scatter.
namespace quotient {
constexpr U P1=2013265921u, P2=2130706433u;
D U rev(U x) { return __brev(x)>>24; }
template<U P> D U mul(U a,U b) { return U(L(a)*b%P); }
template<U P> D U canon(U a) { return min(a,a-P); }

template<U P,bool Inverse> D void transform(U *v,const U *tw) {
    U t=threadIdx.x;
#pragma unroll
    for (int s=0;s<8;++s) {
        __syncthreads();
        U groups=Inverse ? 128>>s:1<<s, half=128/groups;
        U g=t/half, i=t+g*half;
        U a=v[i], b=v[i+half], w=tw[groups+g];
        if (!Inverse) b=mul<P>(b,w);
        U diff=canon<P>(a+P-b);
        v[i]=canon<P>(a+b);
        v[i+half]=Inverse ? mul<P>(diff,w):diff;
    }
    __syncthreads();
}

D U key_at(const U *key,U r,U poly,U f,U imma) {
    U rank=poly/2, prime=poly%2;
    if (imma) {
        U offset=(r/256)*1048576+(((prime*256+f)*64+(r%256)/4)*8+rank)*4;
        U x=0;
#pragma unroll
        for (int j=0;j<4;++j)
            x|=((key[offset+j]>>(8*(r%4)))&255)<<(8*j);
        return x;
    }
    U slot=(f&128)+((f&3)<<5)+(__brev((f>>2)&31)>>27);
    return key[(r/4)*4*B4_IMAGE+rank*2048+prime*1024+4*slot+r%4];
}
template<U P> D void inverse(U *v,const U *tw) {
    transform<P,true>(v,tw);
#pragma unroll
    for (int i=threadIdx.x;i<256;i+=128) v[i]=mul<P>(v[i],P-(P-1)/256);
    __syncthreads();
}
template<U P> D void forward(U *v,const U *tw,U *out) {
    transform<P,false>(v,tw);
    out[threadIdx.x]=v[threadIdx.x];
    out[threadIdx.x+128]=v[threadIdx.x+128];
}
extern "C" __global__ void quotient_key(const U *key,const U *tw,U *out,U blocks,U imma) {
    U r=blockIdx.x, poly=blockIdx.y, t=threadIdx.x;
    __shared__ U v[256], a[256];
    v[t]=key_at(key,r,poly,rev(t),imma);
    v[t+128]=key_at(key,r,poly,rev(t+128),imma);
    if (poly%2) inverse<P2>(v,tw+768); else inverse<P1>(v,tw+512);
    for (int d=0;d<2;++d) {
        U x=d ? v[t]>>15:v[t]&32767;
        U y=d ? v[t+128]>>15:v[t+128]&32767;
        U *dst=out+((poly*4+d*2)*blocks+r)*256;
        a[t]=x; a[t+128]=y;
        forward<P1>(a,tw,dst);
        a[t]=x; a[t+128]=y;
        forward<P2>(a,tw+256,dst+blocks*256);
    }
}
extern "C" __global__ void quotient_z(const short *z,const U *tw,U *out,U width,U np,U pack,U blocks) {
    U r=blockIdx.x, batch=blockIdx.y, prime=blockIdx.z, stride=blocks/pack;
    U panel=(batch/18)*pack+r/stride, base=(r%stride)*256;
    __shared__ U v[256];
#pragma unroll
    for (int i=threadIdx.x;i<256;i+=128) {
        int x=panel<np && base+i<width ? z[(panel*width+base+i)*18+batch%18]:0;
        v[i]=x<0 ? (prime ? P2:P1)+x:U(x);
    }
    U *dst=out+((batch*2+prime)*blocks+r)*256;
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
    return U((((hi%P)<<32)+lo)%P);
}
extern "C" __global__ void quotient_dot(const U *key,const U *z,U *out,U blocks) {
    U coord=blockIdx.x, batch=blockIdx.y, prime=coord%2, f=threadIdx.x;
    const U *a=key+coord*blocks*256+f;
    const U *b=z+(2*batch+prime)*blocks*256+f;
    out[(batch*gridDim.x+coord)*256+rev(f)]=prime ? dot<P2>(a,b,blocks):dot<P1>(a,b,blocks);
}
} // namespace quotient
