// A warp owns 32 columns. Unlike trace_bitslice_32_csa, the input already
// has one value per column. Pack into the *result* of pack_columns, so the
// byte and i24 fields never make a trip through intermediate bit planes.
// One thread packs four adjacent accumulators into three little-endian
// words. The ballot checks every discarded sign extension, including tails.
extern "C" __global__ void dense_columns(
    const L *keys, const U *x, const int4 *y, U *w, U *invalid,
    U rows, U xwords, U ygroups, U stride) {
    U lane = threadIdx.x & 31;
    U col = 32 * blockIdx.y + lane;
    U group = 8 * blockIdx.x + threadIdx.x / 32;
    bool live = col < rows;
    if (!xwords && group < ygroups) {
        // Eight signed i28 results occupy seven consecutive words.
        const int4 *src = y + 2*(col*ygroups + group);
        int4 a = live ? src[0] : make_int4(0,0,0,0);
        int4 b = live ? src[1] : make_int4(0,0,0,0);
        U v[8] = {U(a.x),U(a.y),U(a.z),U(a.w),U(b.x),U(b.y),U(b.z),U(b.w)};
        U bad=0;
#pragma unroll
        for (U i=0;i<8;i++) bad |= v[i]+0x8000000u;
        U mask=__ballot_sync(FULL,bad>>28);
        if (mask && !lane) atomicOr(invalid,mask);
#pragma unroll
        for (U i=0;i<7;i++) {
            U word=((v[i]&0xfffffff)>>(4*i)) | (v[i+1]<<(28-4*i));
            w[index32(col,8+7*group+i,stride)]=word;
        }
    } else if (group < ygroups) {
        int4 a = live ? y[col * ygroups + group] : make_int4(0,0,0,0);
        U p = U(a.x), q = U(a.y), r = U(a.z), s = U(a.w);
        U bad = (p + 0x800000u) | (q + 0x800000u) | (r + 0x800000u) | (s + 0x800000u);
        U mask = __ballot_sync(FULL, bad >> 24);
        if (mask && !lane) atomicOr(invalid, mask);
        U j = 8 + xwords + 3 * group;
        w[index32(col,j,stride)] = (p & 0xffffffu) | (q << 24);
        w[index32(col,j+1,stride)] = ((q >> 8) & 0xffffu) | (r << 16);
        w[index32(col,j+2,stride)] = ((r >> 16) & 0xffu) | (s << 8);
    } else if (group < ygroups + xwords / 4) {
        U j = 4 * (group - ygroups);
        uint4 v = live ? *reinterpret_cast<const uint4 *>(x + col*xwords + j)
                       : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4 *>(w + index32(col,8+j,stride)) = v;
    } else if (group == ygroups + xwords / 4) {
        L key = live ? keys[col] : 0;
        U *base = w + index32(col,0,stride);
        *reinterpret_cast<uint4 *>(base) = make_uint4(live ? 2 : 0,0,0,0);
        *reinterpret_cast<uint4 *>(base+128) = make_uint4(0,0,U(key),U(key>>32));
    }
}

// One block per token. A winner compares with its predecessor, a loser
// with the cutoff. Its index among losers is id minus smaller winners.
extern "C" __global__ void dense_margins(const L *keys,const int *scores,
    U *w,U *invalid,U rows,U stride) {
    __shared__ U packed[208];
    U t=blockIdx.x, id=threadIdx.x;
    L key=t<rows ? keys[t] : 0;
    const int *s=scores+t*256;
    if (id<208) packed[id]=0;
    if (t<rows && id<2) {
        U best=U(s[U(key)&255])&0xffffff, last=U(s[key>>56])&0xffffff;
        packed[id]=id ? last>>8 : best|(last<<24);
    }
    __syncthreads();
    if (t<rows) {
        U rank=8, smaller=0, count=0;
#pragma unroll
        for (U i=0;i<8;i++) {
            U e=(key>>(8*i))&255;
            smaller+=e<id;
            count+=e==id;
            if (e==id) rank=i;
        }
        if (count>1 || ((U(s[id])+0x800000u)>>24)) atomicOr(invalid,1u);
        if (rank) {
            U ahead=(key>>(8*(rank-1)))&255;
            U margin=U(s[ahead])-U(s[id])-(ahead>id);
            U i=rank<8 ? rank-1 : 7+id-smaller;
            if (i>=255 || margin>=1u<<25) {
                atomicOr(invalid,1u);
            } else {
                U bit=48+25*i, shift=bit%32;
                atomicOr(packed+bit/32,margin<<shift);
                if (shift>7) atomicOr(packed+bit/32+1,margin>>(32-shift));
            }
        }
    }
    __syncthreads();
    if (id<208) w[index32(t,520+id,stride)]=packed[id];
}

// Expand one panel of tensor signs once. The two contiguous halves
// contain positive and negative masks in [projection, 64-bit word] order.
extern "C" __global__ void dense_masks(const signed char *s1,
    const signed char *s2,const L *masks,L *dst,U wr,L table,U l1,U l2,U l3) {
    U r=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=wr) return;
    L x=table+c;
    U mid=U(x>>l3)&((1u<<l2)-1),hi=U(x>>(l3+l2));
    int sign=int(s1[(r<<l1)+hi])*int(s2[(r<<l2)+mid]);
    U idx=2*((r<<l3)+(U(x)&((1u<<l3)-1)));
    dst[r*wr+c]=sign ? masks[idx+(sign<0)] : 0;
    dst[(r+gridDim.y)*wr+c]=sign ? masks[idx+(sign>0)] : 0;
}

// A warp computes 32 columns by 32 projection rows. Each input fragment
// feeds eight binary tensor instructions. Separate accumulators avoid
// negating a partial sum inside the inner loop.
extern "C" __global__ void dense_bin1(const U *w,const U *masks,int *out,
                                     U stride,U add) {
    U lane=threadIdx.x%32,warp=threadIdx.x/32;
    U a=64*blockIdx.x+32*(warp%2),r=64*blockIdx.y+32*(warp/2);
    U projections=gridDim.y*64;
    int acc[2][4][4][2]={};
    for (U j=lane%4;j<stride;j+=4) {
        U x[4];
#pragma unroll
        for (U i=0;i<4;i++) x[i]=w[(a+i*8+lane/4)*stride+j];
#pragma unroll
        for (U b=0;b<2;b++)
#pragma unroll
            for (U q=0;q<4;q++) {
                U mask=masks[(b*projections+r+8*q+lane/4)*stride+j];
#pragma unroll
                for (U i=0;i<4;i++) bmma(acc[b][i][q],x[i],mask);
            }
    }
#pragma unroll
    for (U i=0;i<4;i++)
#pragma unroll
        for (U q=0;q<4;q++)
#pragma unroll
            for (U d=0;d<2;d++) {
                U idx=(a+8*i+lane/4)*projections+r+8*q+2*(lane%4)+d;
                out[idx]=(add ? out[idx] : 0)+acc[0][i][q][d]-acc[1][i][q][d];
            }
}

// Local consistency check over device-resident Z, including active-row
// complements when K does not divide the table. Compare modulo 2^64.
// Both full sums are bounded by 2*64*94464*(1024*127)^2 < 2^58.
D void dense_sum(L value,L *dst) {
#pragma unroll
    for (U j=16;j;j>>=1) value+=__shfl_down_sync(FULL,value,j);
    if (!(threadIdx.x&31)) atomicAdd(dst,value);
}
extern "C" __global__ void dense_norm(const short *z,L *sums,U width,U partial) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    U p=blockIdx.y;
    if (i>=width) return; // width is a multiple of a warp
#pragma unroll
    for (U j=0;j<TAU;j++) {
        long long v=z[(p*width+i)*TAU+j];
        long long u=partial ? z[(p*width+1)*TAU+j]-v : 0;
        dense_sum(L(v*v+u*u),sums+j);
    }
}
extern "C" __global__ void dense_gram_norm(const L *g,const short *alpha,L *sums) {
    U r=blockIdx.x, j=blockIdx.y;
    L s=0;
    for (U c=threadIdx.x;c<=r;c+=blockDim.x)
        s+=g[r*(r+1)/2+c]*L(alpha[c*TAU+j])*(c==r ? 1 : 2);
    dense_sum(0ull-s*L(alpha[r*TAU+j]),sums+j);
}

// Keyed BLAKE3 with a zero public key. The local benchmark chains stripe
// roots in delivery order. The proof path still returns every image.
extern "C" __global__ void dense_root(const U *children,U *digest,U chain) {
    U m[16],cv[8]={};
    for (U i=0;i<16;i++) m[i]=children[i];
    compress(cv,m,0,64,16|4|8);
    if (chain) {
        for (U i=0;i<8;i++) {m[i]=digest[i];m[i+8]=cv[i];cv[i]=0;}
        compress(cv,m,0,64,16|1|2|8);
    }
    for (U i=0;i<8;i++) digest[i]=cv[i];
}
