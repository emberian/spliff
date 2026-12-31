// Integer MoE matrices are [gate, up, down] in GGUF row order. Each
// public work item describes up to 32 consecutive calls of one expert.
// The last work item never reads activations belonging to the next one.
extern "C" __global__ void moe_int8(const U *x, const U *w, int *y,
    const uint2 *tasks, const L *keys, U k, U xs, U ys, U weight_stride) {
    U lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    uint2 task = tasks[blockIdx.y];
    U c = 128 * blockIdx.x + 32 * (threadIdx.x / 32);
    if (weight_stride) w += (keys[task.x] >> 24) * (weight_stride / 4);
    // Each warp uses four 8-channel fragments and two 16-call fragments.
    int d[2][4][4] = {};
    for (U j = t; j < k/4; j += 8) {
        U a[2][4];
#pragma unroll
        for (U r=0; r<4; ++r) {
            U row = task.x + 8*r + g;
            U off = row*(xs/4)+j;
            a[r/2][r%2] = row < task.y ? x[off] : 0;
            a[r/2][r%2+2] = row < task.y ? x[off+4] : 0;
        }
#pragma unroll
        for (U b=0; b<4; ++b) {
            U off = (c+8*b+g)*(k/4)+j;
            U b0 = w[off], b1 = w[off+4];
#pragma unroll
            for (U i=0; i<2; ++i) {
                int *v = d[i][b];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+r"(v[0]),"+r"(v[1]),"+r"(v[2]),"+r"(v[3])
                    : "r"(a[i][0]),"r"(a[i][1]),"r"(a[i][2]),"r"(a[i][3]),"r"(b0),"r"(b1));
            }
        }
    }
#pragma unroll
    for (U r=0; r<4; ++r) {
        U row = task.x+8*r+g;
        if (row < task.y) {
#pragma unroll
            for (U b=0; b<4; ++b) {
                int *v = &d[r/2][b][2*(r%2)];
                U j=c+8*b+2*t;
                if (ys) {
                    *reinterpret_cast<int2 *>(y + row*ys+j) = make_int2(v[0],v[1]);
                } else {
                    // The compact down epilogue writes directly to Mixed.
                    // 12*512*128*31 fits i28, independent of atomic order.
                    L key=keys[row];
                    int weight=(key>>24)==256 ? 4 : 1;
                    int *dst=y+(key&65535)*2048+j;
                    atomicAdd(dst,weight*v[0]);
                    atomicAdd(dst+1,weight*v[1]);
                }
            }
        }
    }
}

extern "C" __global__ void moe_inputs(const uint4 *input, const L *keys, uint4 *x) {
    x[blockIdx.x*160 + threadIdx.x] = input[(keys[blockIdx.x]&65535)*128 + threadIdx.x];
}

extern "C" __global__ void moe_gate(signed char *x,const int *y,U stride) {
    U i = blockIdx.x*stride + threadIdx.x;
    // Bits 16..23 of the product. Unsigned wrap preserves these bits.
    U product = U(max(y[i],0)) * U(y[i+512]);
    x[blockIdx.x*2560 + 2048 + threadIdx.x] = (signed char)(product>>16);
}

extern "C" __global__ void moe_mix(const int *y,const U *order,signed char *next,int *mixed) {
    U t=blockIdx.x, j=blockIdx.y*256+threadIdx.x;
    int value=0;
    if (order) {
#pragma unroll
        for (U a=0;a<9;++a)
            value += (a==8 ? 4 : 1)*y[order[t*9+a]*3072+1024+j];
        if (mixed) mixed[t*2048+j]=value;
    } else {
        value=y[t*2048+j];
    }
    next[t*2048+j]=(signed char)max(-128,min(127,value/256));
}

// One input column per thread. Separate 32- and 28-bit halves keep
// signed sums below 2^50 even with 2048 full-range signed bytes.
extern "C" __global__ void moe_rw(const signed char *w,const L *r,L *v,
    U cols,U outputs,U weight_stride,U vs) {
    U e=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    w += e*weight_stride + i;
    long long lo[4]={}, hi[4]={};
    for (U j=0;j<outputs;++j) {
        int a=w[j*cols];
#pragma unroll
        for (U b=0;b<4;++b) {
            L k=r[j*4+b];
            lo[b]+=static_cast<long long>(U(k))*a;
            hi[b]+=static_cast<long long>(k>>32)*a;
        }
    }
#pragma unroll
    for (U b=0;b<4;++b) v[(e*vs+i)*4+b]=signed_dot60(lo[b],hi[b]);
}

// |z| < 2^43 for a 4096-row bucket. Fold the carry from bit 64
// back with 2^64 = 6384 mod P60. This fits in a second 64-bit sum.
D L moe_scale(L k, long long z) {
    L a=z<0 ? L(-z) : L(z), lo=k*a, hi=__umul64hi(k,a);
    L v=splf_reduce((lo&((1ull<<60)-1)) + (lo>>60)*399 + hi*RADIX64);
    return z<0 && v ? MOD-v : v;
}

D L moe_warp_sum(L x) {
#pragma unroll
    for (int d=16;d;d>>=1) x=add60(x,__shfl_down_sync(FULL,x,d));
    return x;
}

// Collapse X and Y over the exact public ranges. Six coordinates
// share a value load. Use one independent partial per 32 channels.
extern "C" __global__ void moe_contract(const signed char *x,const int *y,
    const short *alpha,const L *v,const L *r,const U *offsets,L *out,U nx,U ny,U stride,U last) {
    // The last bucket (router or shared) always has T rows. Split its
    // long dot product and concatenate its partials before moe_check.
    U e=min(blockIdx.y,last), j=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.z*6;
    U strip=blockIdx.y-e, strips=e==last ? gridDim.y-last : 1;
    U start=offsets[e]+strip*256, end=offsets[e+1];
    if (e==last) end=min(end,start+256);
    bool input=j<nx;
    long long z[6]={};
    for (U i=start;i<end;++i) {
        int a=input ? int(x[i*stride+j]) : -y[i*ny+(j-nx)];
#pragma unroll
        for (U d=0;d<6;d++) z[d]+=a*int(alpha[i*TAU+b+d]);
    }
    const L *coeff=input ? v+4*(e*stride+j) : r+4*(j-nx);
#pragma unroll
    for (U limb=0;limb<4;limb++) {
        L k=coeff[limb];
#pragma unroll
        for (U d=0;d<6;d++) {
            L sum=moe_warp_sum(moe_scale(k,z[d]));
            if (!(threadIdx.x&31))
                out[(e*TAU*4+((b+d)*4+limb)*strips+strip)*((nx+ny)/32)+j/32]=sum;
        }
    }
}

// Accumulate h by public expert, with beta gathered by token. The last
// blocks contract -Mixed in 256-token strips. One final reduction per
// coordinate and limb sums all the experts and strips together.
extern "C" __global__ void moe_shared_down(const signed char *x,const L *keys,
    const int *mixed,const short *beta,const L *v,const L *r,const U *offsets,
    L *out,U tokens,U width) {
    U e=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.z*6;
    long long z[6]={};
    const L *coeff;
    U part;
    U split=256+(tokens+255)/256;
    if (e<split) {
        if (j>=512) return;
        U bucket=min(e,256u);
        U start=offsets[bucket]+(e-bucket)*256, end=offsets[bucket+1];
        if (bucket==256) end=min(end,start+256);
        for (U i=start;i<end;i++) {
            U t=keys[i]&65535;
            int a=int(x[i*2560+2048+j])*(bucket==256 ? 4 : 1);
#pragma unroll
            for (U d=0;d<6;d++) z[d]+=a*int(beta[t*TAU+b+d]);
        }
        coeff=v+4*(bucket*2560+2048+j);
        part=e*16+j/32;
    } else {
        U start=(e-split)*256;
        for (U t=start;t<min(start+256,tokens);t++) {
            long long a=-mixed[t*2048+j];
#pragma unroll
            for (U d=0;d<6;d++) z[d]+=a*beta[t*TAU+b+d];
        }
        coeff=r+4*(1024+j);
        part=split*16+(e-split)*64+j/32;
    }
#pragma unroll
    for (U limb=0;limb<4;limb++) {
        L k=coeff[limb];
#pragma unroll
        for (U d=0;d<6;d++) {
            L sum=moe_warp_sum(moe_scale(k,z[d]));
            if (!(threadIdx.x&31)) out[((b+d)*4+limb)*width+part]=sum;
        }
    }
}

// Reject each bucket, limb and challenge independently.
extern "C" __global__ void moe_check(const L *out,U *invalid,U n) {
    U lane=threadIdx.x, i=blockIdx.x;
    L v=0;
    for (U j=lane;j<n;j+=32) v=add60(v,out[i*n+j]);
    v=moe_warp_sum(v);
    if (!lane && v) atomicOr(invalid,1u);
}
