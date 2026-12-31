// The eight partial sums split each canonical limb at bit 32. Even
// 8192 signed digits of magnitude two fit easily in each signed sum.
extern "C" __global__ void digit_partial(const signed char *digits,const L *weights,
                                         L *out,U rings,U width) {
    U k=threadIdx.x%64, part=threadIdx.x/64, first=blockIdx.x*width;
    long long sum[8]={};
    for (U r=part;r<width && first+r<rings;r+=4) {
        int v=digits[L(first+r)*64+k];
#pragma unroll
        for (U j=0;j<4;j++) {
            L w=weights[4*r+j];
            sum[2*j]+=(long long)v*U(w);
            sum[2*j+1]+=(long long)v*U(w>>32);
        }
    }
    __shared__ long long s[8][256];
#pragma unroll
    for (U i=0;i<8;i++) s[i][threadIdx.x]=sum[i];
    __syncthreads();
    U lane=threadIdx.x/4, limb=threadIdx.x%4;
    long long lo=0,hi=0;
#pragma unroll
    for (U p=0;p<4;p++) {
        lo+=s[2*limb][64*p+lane];
        hi+=s[2*limb+1][64*p+lane];
    }
    out[256*blockIdx.x+threadIdx.x]=signed_dot60(lo,hi);
}

// Each consecutive four-byte dot product consumes digits d[4i..4i+4].
// Coefficient k of c*d uses c[k-4i-j] with a sign change on wrap.
extern "C" __global__ void digit_coins(const signed char *c,int *packed,U count) {
    U i=blockIdx.x*256+threadIdx.x;
    if (i>=count*128) return;
    U v=0;
#pragma unroll
    for (U j=0;j<4;j++) {
        int x=c[(i/128)*64+((i-j)&63)];
        if ((i-j)&64) x=-x;
        v|=(U(x)&255u)<<(8*j);
    }
    packed[i]=v;
}

// Four rings per pair of warps, one output coefficient per lane. Stage each
// consecutive group of 16 input rings once per CTA. Products are bounded
// by 65536 blocks * 64 terms * 2 * 2, well within signed int.
extern "C" __global__ void digit_fold(const int *digits,const int *coins,int *out,
                                      U rings,U width,U blocks) {
    U t=threadIdx.x, row=t/64, k=t%64;
    U start=16*blockIdx.x;
    int acc[4]={};
    __shared__ int d[256];
    for (U b=blockIdx.y;b<blocks;b+=gridDim.y) {
        U src=b*width+start+t/16;
        d[t]=src<rings ? digits[src*16+t%16]:0;
        __syncthreads();
#pragma unroll
        for (U i=0;i<16;i++) {
            int c=coins[128*b+((k-4*i)&127)];
#pragma unroll
            for (U j=0;j<4;j++) {
                int x=d[(row*4+j)*16+i];
                acc[j]=__dp4a(x,c,acc[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (U j=0;j<4;j++)
        out[(blockIdx.y*width+start+4*row+j)*64+k]=acc[j];
}

extern "C" __global__ void digit_finish(const int *in,short *out,U n,U splits,U *bad) {
    U i=blockIdx.x*256+threadIdx.x;
    int sum=0;
    for (U s=0;s<splits;s++) sum+=in[s*n+i];
    if (int(short(sum))!=sum) atomicOr(bad,1u);
    out[i]=short(sum);
}

namespace radix4 {
// Before ring variables are bound, the 64 coefficient weights form a
// common tensor factor. Completely zero logical rings therefore need one
// representative (slot 0). Literal padding has a different code (slot 1).
struct Compact {
    Input in;
    U *index, *slot;
    F *extra;
    U zero, rings;
    D U code(U s,U k) const {
        if (s<2) return s ? 0xaaaa : zero;
        L d=in.digits[L(index[s])*64+k];
        U c=0;
#pragma unroll
        for (U j=0;j<8;j++) c|=((U(d>>(8*j))+2)&3)<<(2*j);
        return c;
    }
    D F weight(U s,U k,bool eq) const {
        if (s<2) {
            if (eq) return extra[1+s]*in.params->tau[k];
            return s ? F{} : extra[0]*in.params->low[k];
        }
        U r=index[s];
        if (eq) return in.tau[r]*in.params->tau[k];
        if (r<in.data) return in.high[r]*in.params->low[k];
        return reinterpret_cast<const F *>(in.params+1)[(r-in.data)*64+k];
    }
};

extern "C" __global__ void digit_mark(Compact c,U *count) {
    U i=blockIdx.x*128+threadIdx.x,r=i/32;
    if (r>=c.rings) return;
    if (r>=c.in.padded/64) {
        if (!(i%32)) c.slot[r]=1;
        return;
    }
    L zero=c.zero==0xc000 ? 0x01fefefefefefefeull:0x00fefefefefefefeull;
    ulonglong2 pair=reinterpret_cast<const ulonglong2 *>(c.in.digits)[i];
    bool empty=__all_sync(FULL,pair.x==zero && pair.y==zero);
    if (!(i%32)) {
        U s=0;
        if (r>=c.in.data || !empty) {
            s=atomicAdd(count,1u)+2;
            c.index[s]=r;
        }
        c.slot[r]=s;
    }
}

// Scale the linear high weights once, then sum the skipped rows. This
// small pass is outside the coefficient loop.
extern "C" __global__ void digit_scale(Compact c) {
    U i=blockIdx.x*128+threadIdx.x;
    if (i<c.in.data) const_cast<F *>(c.in.high)[i]=c.in.high[i]*c.in.params->scale;
}
// The high and tau points can differ in length when pads cross a power
// of two. Only the data prefix of high is used, tau covers every slot.
extern "C" __global__ void digit_weights(Compact c,const F *f,U a,U b,U d) {
    U i=blockIdx.x*128+threadIdx.x;
    if (i<c.in.data)
        const_cast<F *>(c.in.high)[i]=(f[i%a]*f[a+i/a])*c.in.params->scale;
    f+=a+b;
    const_cast<F *>(c.in.tau)[i]=f[i%d]*f[d+i/d];
}
extern "C" __global__ void digit_missing(Compact c,F *out) {
    U t=blockIdx.y;
    F v={};
    for (U i=blockIdx.x*128+threadIdx.x;i<c.rings;i+=gridDim.x*128)
        if (c.slot[i]==U(t==2)) v=v+(t ? c.in.tau[i]:c.in.high[i]);
    emit(v,out);
}

// At most (2^25 + 2) * 64 entries including the two sentinel slots.
// A sum of unsigned 32-bit halves fits u64 even for a single hot bin.
constexpr U SHARDS=256;
constexpr U CODES=65536;
D U shard(U id) { return (id+16)&0x3fff; }
extern "C" __global__ void digit_hist(Compact c,U n,L *hist) {
    U i=blockIdx.x*128+threadIdx.x;
    if (i>=64*n) return;
    U s=i/64,k=i%64,id=c.code(s,k);
    if (shard(id)<32) id=CODES+((id>>14)*32+shard(id))*SHARDS+((i/64)%SHARDS);
    F v[2]={c.weight(s,k,false),c.weight(s,k,true)};
#pragma unroll
    for (U j=0;j<8;j++) {
        L x=v[j/4].v[j%4];
        atomicAdd(hist+16*id+2*j,L(U(x)));
        atomicAdd(hist+16*id+2*j+1,x>>32);
    }
}
extern "C" __global__ void digit_bins(const L *hist,F *bins) {
    U i=blockIdx.x*128+threadIdx.x,id=i/8;
    L lo=hist[2*i],hi=hist[2*i+1];
    if (shard(id)<32) {
        U base=CODES+((id>>14)*32+shard(id))*SHARDS;
        for (U j=0;j<SHARDS;j++) {
            lo+=hist[16*(base+j)+2*(i%8)];
            hi+=hist[16*(base+j)+2*(i%8)+1];
        }
    }
    // Recombine as a 128-bit value, preserving the low carry.
    L x=lo+(hi<<32);
    bins[i/4].v[i%4]=Wide{x,(hi>>32)+(x<lo)}.reduce();
}
extern "C" __global__ void digit_quads(const F *bins,F *out) {
    U i=blockIdx.x*128+threadIdx.x,id=i/2;
    F v={};
    for (U j=0;j<256;j++) {
        U p=id<256 ? id+256*j:(id-256)*256+j;
        v=v+bins[2*p+i%2];
    }
    out[i]=v;
}
extern "C" __global__ void digit_third(Input in,const F *bins,F *out) {
    U i=blockIdx.x*128+threadIdx.x,t=blockIdx.y;
    const F *f=in.params->factors[t];
    F w=mix(in.params->table[i&255],in.params->table[i>>8],F{t});
    emit(evaluate(Row{bins[2*i]*f[0],w,bins[2*i+1]},f[1],f[2]),out);
}

// Bind the plane variables in a 16-bit lookup table. Fold just the 64
// low weights and the small unstructured pad bank on subsequent binds.
extern "C" __global__ void digit_low(Params *p,const F *fixed,U pads,U width,F *lut) {
    U i=blockIdx.x*128+threadIdx.x;
    if (!width) {
        lut[i]=mix(p->table[i&255],p->table[i>>8],fixed[0]);
        if (i<64) p->low[i]=p->low[i]*fixed[1];
        else if (i<64*(pads+1)) {
            F *q=reinterpret_cast<F *>(p+1)+i-64;
            *q=*q*fixed[1];
        }
        return;
    }
    if (i>=(pads+2)*width/2) return;
    U bank=i/(width/2),stride=64/width;
    F *q=(bank==0?p->low:bank==1?p->tau:reinterpret_cast<F *>(p+1)+64*(bank-2))
            +2*stride*(i%(width/2));
    *q=mix(*q,q[stride],fixed[4]);
}

D F digit_pair(Compact c,const F *lut,F coin,U s,U k) {
    return mix(lut[c.code(s,k)],lut[c.code(s,k+1)],coin);
}

// Keep the four-code reconstruction out of the default kernels' register
// budget. At width 16, k is a multiple of four even for the right operand.
template<bool Pitch8>
D F value(Compact c,const F *lut,const F *w,const F *fixed,U s,U k,U width) {
    if (width==64) return lut[c.code(s,k)];
    if (width==32 && (Pitch8 || c.in.pitch==16))
        return digit_pair(c,lut,fixed[5],s,k);
    if (Pitch8 && width==16) {
        F a=digit_pair(c,lut,fixed[5],s,k);
        F b=digit_pair(c,lut,fixed[5],s,k+2);
        return mix(a,b,fixed[6]);
    }
    return w[s*c.in.pitch+(k*c.in.pitch)/64];
}

// Read a pair once for all six evaluations. Affine increments replace
// three extension-field interpolations per grid point.
template<bool Pitch8>
D void digit_grid_impl(Compact c,const F *lut,const F *w,const F *fixed,U width,U pairs,F *out) {
    F sums[6]={};
    U stride=64/width;
    for (U i=blockIdx.x*128+threadIdx.x;i<pairs;i+=gridDim.x*128) {
        U s=(2*i)/width,k=(2*i%width)*stride;
        Row x={c.weight(s,k,false),value<Pitch8>(c,lut,w,fixed,s,k,width),c.weight(s,k,true)};
        Row d={c.weight(s,k+stride,false)-x.l,value<Pitch8>(c,lut,w,fixed,s,k+stride,width)-x.w,
               c.weight(s,k+stride,true)-x.eq};
#pragma unroll 1
        for (U t=0;t<6;t++) {
            sums[t]=sums[t]+evaluate(x,fixed[2],fixed[3]);
            x=Row{x.l+d.l,x.w+d.w,x.eq+d.eq};
        }
    }
#pragma unroll 1
    for (U t=0;t<6;t++) {
        emit(sums[t],out+t*gridDim.x);
        __syncthreads();
    }
}
template<bool Pitch8>
D void digit_bind_impl(Compact c,const F *lut,F *w,const F *fixed,U width,U pairs) {
    U i=blockIdx.x*128+threadIdx.x;
    if (i>=pairs) return;
    U stride=64/width,s=(2*i)/width,k=(2*i%width)*stride;
    F a=value<Pitch8>(c,lut,w,fixed,s,k,width);
    F b=value<Pitch8>(c,lut,w,fixed,s,k+stride,width);
    w[s*c.in.pitch+(k*c.in.pitch)/64]=mix(a,b,fixed[4]);
}

extern "C" __global__ void digit_grid(Compact c,const F *lut,const F *w,const F *fixed,
                                      U width,U pairs,F *out) {
    digit_grid_impl<false>(c,lut,w,fixed,width,pairs,out);
}
extern "C" __global__ void digit_grid8(Compact c,const F *lut,const F *w,const F *fixed,
                                       U width,U pairs,F *out) {
    digit_grid_impl<true>(c,lut,w,fixed,width,pairs,out);
}
extern "C" __global__ void digit_bind(Compact c,const F *lut,F *w,const F *fixed,
                                      U width,U pairs) {
    digit_bind_impl<false>(c,lut,w,fixed,width,pairs);
}
extern "C" __global__ void digit_bind8(Compact c,const F *lut,F *w,const F *fixed,
                                       U width,U pairs) {
    digit_bind_impl<true>(c,lut,w,fixed,width,pairs);
}

extern "C" __global__ void digit_restore(Compact c,const F *w,Row *rows) {
    U i=blockIdx.x*128+threadIdx.x;
    if (i>=c.rings) return;
    F l=i<c.in.data ? c.in.high[i]*c.in.params->low[0] :
        i-c.in.data<c.in.pads ? reinterpret_cast<const F *>(c.in.params+1)[64*(i-c.in.data)]:F{};
    rows[i]=Row{l,w[c.slot[i]*c.in.pitch],c.in.tau[i]*c.in.params->tau[0]};
}
} // namespace radix4

// Expand one checked logical coefficient to eight consecutive signed
// bytes. The narrow top digit is unsigned, including for logical zero.
extern "C" __global__ void digit_encode(const short *src,L *dst,U n,U narrow) {
    U i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    U x=int(src[i])+(narrow?16384:32768);
    L out=0;
#pragma unroll
    for (U j=0;j<8;j++) {
        U d=((x>>(2*j))&3)-(narrow && j==7 ? 0:2);
        out|=L(d&255)<<(8*j);
    }
    dst[i]=out;
}

// Combine the reduced frequency dots for one logical block.
extern "C" __global__ void digit_join(const L *partial,L *out,U tiles) {
    U pitch=gridDim.y*128;
    U i=blockIdx.y*128+threadIdx.x;
    L sum=0;
    for (U t=0;t<tiles;t++) sum=add60(sum,partial[(blockIdx.x*tiles+t)*pitch+i]);
    out[blockIdx.x*pitch+i]=sum;
}
