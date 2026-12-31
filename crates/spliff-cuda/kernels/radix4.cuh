// Non-leaf range sumcheck after the host has bound the first two bits.
// The host applies the mask and derives every next challenge.
namespace radix4 {
struct F { L v[4]; };
struct Row { F l,w,eq; };
struct Params {
    F table[256], factors[6][3], low[64], tau[64], scale;
    // The variable-length linear pad array follows this header.
};

D F operator+(F a,F b) {
#pragma unroll
    for (U i=0;i<4;i++) a.v[i]=add60(a.v[i],b.v[i]);
    return a;
}
D F operator-(F a,F b) {
#pragma unroll
    for (U i=0;i<4;i++) {
        L x=a.v[i], y=b.v[i];
        a.v[i]=x-y+(x<y ? MOD:0);
    }
    return a;
}

// At most four products below 2^120 per convolution coefficient.
// Fold 2^64 = 6384, then reduce the remaining small carry.
struct Wide {
    L lo,hi;
    D void mac(L x,L y) {
        L p=x*y;
        lo+=p;
        hi+=__umul64hi(x,y)+(lo<p);
    }
    D L reduce() const {
        L v=lo+RADIX64*hi, carry=__umul64hi(hi,RADIX64)+(v<lo);
        return splf_reduce((v&((1ull<<60)-1))+((v>>60)+(carry<<4))*399);
    }
};

D F operator*(F a,F b) {
    Wide p[7]={};
#pragma unroll
    for (U i=0;i<4;i++)
#pragma unroll
        for (U j=0;j<4;j++) p[i+j].mac(a.v[i],b.v[j]);
    // E4 = F_p[T]/(T^4 - ZETA16).
#pragma unroll
    for (U j=0;j<3;j++) p[j].mac(p[j+4].reduce(),155081206635847819ull);
    return F{p[0].reduce(),p[1].reduce(),p[2].reduce(),p[3].reduce()};
}

D F mix(F a,F b,F x) { return a+(b-a)*x; }
D Row mix(Row a,Row b,F x) {
    return Row{mix(a.l,b.l,x),mix(a.w,b.w,x),mix(a.eq,b.eq,x)};
}
D F evaluate(Row r,F a,F b) {
    F one={1};
    F p2=r.w*(r.w-one);
    // (w+1)(w+2) = p2 + 2(2w+1). Reuse the quadratic.
    F step=r.w+r.w+one;
    return r.eq*(p2*(a*(p2+step+step)+b))+r.l*r.w;
}

struct Input {
    const Params *params;
    const L *digits;
    const F *high,*tau;
    U data, padded, pads, reserved;
    D F linear(U i) const {
        U ring=i/64;
        if (ring<data) return high[ring]*params->scale*params->low[i%64];
        return ring-data<pads ? reinterpret_cast<const F *>(params+1)[i-data*64]:F{};
    }
    D F eq(U i) const { return tau[i/64]*params->tau[i%64]; }
    D void halves(U i,F &u,F &v) const {
        // One unsigned byte per signed digit. Adding two modulo 256
        // independently avoids carrying across byte boundaries.
        L d=i<padded ? digits[i]:0;
        U code=0;
#pragma unroll
        for (U j=0;j<8;j++) code|=((U(d>>(8*j))+2)&3)<<(2*j);
        u=params->table[code&255];
        v=params->table[code>>8];
    }
    D Row initial(U i,const F *fixed) const {
        F u,v;
        halves(i,u,v);
        return Row{linear(i)*fixed[1],mix(u,v,fixed[0]),eq(i)};
    }
};

D F warp_sum(F a) {
#pragma unroll
    for (U j=16;j;j>>=1)
#pragma unroll
        for (U i=0;i<4;i++)
            a.v[i]=add60(a.v[i],__shfl_down_sync(FULL,a.v[i],j));
    return a;
}

D void emit(F x,F *out) {
    __shared__ F sums[4];
    U lane=threadIdx.x%32;
    x=warp_sum(x);
    if (!lane) sums[threadIdx.x/32]=x;
    __syncthreads();
    if (threadIdx.x<32) {
        F v=warp_sum(lane<4?sums[lane]:F{});
        if (!lane) out[blockIdx.y*gridDim.x+blockIdx.x]=v;
    }
}

extern "C" __global__ void range_third(Input in,U n,F *out) {
    U t=blockIdx.y;
    const F *f=in.params->factors[t];
    F total={};
    for (U i=blockIdx.x*128+threadIdx.x;i<n;i+=gridDim.x*128) {
        F u,v;
        in.halves(i,u,v);
        Row row={in.linear(i)*f[0],mix(u,v,F{t}),in.eq(i)};
        total=total+evaluate(row,f[1],f[2]);
    }
    emit(total,out);
}

// For stride zero, regenerate the two initial rows from factored
// weights. The first fold halves the 12 GiB logical array before any
// rows are stored. Later rounds write the left side of each disjoint
// pair in place. The stride doubles each round.
extern "C" __global__ void range_grid(Input in,const F *fixed,const Row *rows,
                                      U stride,U pairs,F *out) {
    F total={};
    for (U i=blockIdx.x*128+threadIdx.x;i<pairs;i+=gridDim.x*128) {
        Row a=stride ? rows[(2*i)*stride]:in.initial(2*i,fixed);
        Row b=stride ? rows[(2*i+1)*stride]:in.initial(2*i+1,fixed);
        total=total+evaluate(mix(a,b,F{blockIdx.y}),fixed[2],fixed[3]);
    }
    emit(total,out);
}

extern "C" __global__ void range_bind(Input in,const F *fixed,Row *rows,
                                      U stride,U pairs) {
    U i=blockIdx.x*128+threadIdx.x;
    if (i>=pairs) return;
    Row a=stride ? rows[(2*i)*stride]:in.initial(2*i,fixed);
    Row b=stride ? rows[(2*i+1)*stride]:in.initial(2*i+1,fixed);
    rows[stride ? (2*i)*stride:i]=mix(a,b,fixed[4]);
}

extern "C" __global__ void range_reduce(const F *partial,U n,F *out) {
    F total={};
    for (U i=threadIdx.x;i<n;i+=128) total=total+partial[blockIdx.y*n+i];
    emit(total,out);
}
} // namespace radix4
