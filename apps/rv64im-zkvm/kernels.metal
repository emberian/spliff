#include <metal_stdlib>
using namespace metal;
#define PARAM constant uint4 &cfg [[buffer(10)]]
#define IDS uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]
// Group the bits at s+8*l+32*j for a length-8 transform after 5 stages.
// The four table indices at position s are in one word.
kernel void swizzle(device const uint *w [[buffer(0)]],device uint *wt [[buffer(1)]],PARAM,IDS){
    uint c=g.y*8+t/32, r=g.x*32+t%32;
    uint a[8];
    for(uint j=0;j<8;j++)a[j]=w[(c*cfg.x+r)*8+j];
    for(uint s=0;s<8;s++){
        uint x=0;
        for(uint j=0;j<8;j++)x|=((a[j]>>s)&0x01010101u)<<j;
        wt[(r*8+s)*256+c]=x;
    }
}
inline uint red(uint x,uint p){return min(x,x-p);}
inline uint mulp(uint x,uint2 a,uint p){return red(x*a.x-mulhi(x,a.y)*p,p);}
// One threadgroup per [RNS prime, frequency subtree, ring tile].
// Every key+Shoup pair is loaded to threadgroup memory by just one thread.
kernel void commit8(device const uint *wt [[buffer(0)]],device const uint2 *key [[buffer(1)]],
                 device const uint *table [[buffer(2)]],constant uint2 *tw [[buffer(3)]],
                 device uint *partials [[buffer(4)]],PARAM,IDS){
    uint prime=g.y, f=g.x, tile=g.z+cfg.w;
    uint p=prime==0?2147483137u:2147478017u;
    threadgroup uint2 a[256];
    uint acc[8][4]={};
    uint beg=tile*cfg.y, end=min(beg+cfg.y,cfg.x);
    uint lut=(prime*32+f)*1024;
    for(uint b=beg;b<end;b+=8){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[t]=key[((prime*32+f)*cfg.x+b)*32+t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<8;j++){
            uint v[8];
            #pragma unroll
            for(uint i=0;i<8;i++){
                uint ix=wt[((b+j)*8+i)*256+t];
                uint x=table[lut+(ix&255)], y=table[lut+256+((ix>>8)&255)];
                uint z=table[lut+512+((ix>>16)&255)], h=table[lut+768+(ix>>24)];
                v[i]=red(red(x+y,p)+red(z+h,p),p);
            }
            #pragma unroll
            for(uint len=4;len;len>>=1){
                #pragma unroll
                for(uint i=0;i<8;i+=2*len){
                    uint2 z=tw[prime*256+(256+f*8+i)/(2*len)];
                    #pragma unroll
                    for(uint s=i;s<i+len;s++){
                        uint x=v[s], y=mulp(v[s+len],z,p);
                        v[s]=red(x+y,p); v[s+len]=red(x+p-y,p);
                    }
                }
            }
            #pragma unroll
            for(uint i=0;i<8;i++){
                #pragma unroll
                for(uint h=0;h<4;h++)
                    acc[i][h]=red(acc[i][h]+mulp(v[i],a[j*32+i*4+h],p),p);
            }
        }
    }
    for(uint i=0;i<8;i++)for(uint h=0;h<4;h++)
        partials[((tile*2048+prime*1024+h*256+f*8+i)*256)+t]=acc[i][h];
}
kernel void combine(device const uint *partials [[buffer(0)]],device uint *c [[buffer(1)]],PARAM,IDS){
    uint p=g.x<1024?2147483137u:2147478017u;
    uint x=0;
    for(uint k=0;k<cfg.z;k++)x=red(x+partials[(k*2048+g.x)*256+t],p);
    c[t*2048+g.x]=x;
}
// Each SIMD group covers 4x4 entries of U. The 128-bit strips are coalesced.
kernel void project1(device const uint4 *w [[buffer(0)]], device const uint4 *nz [[buffer(1)]],
                     device const uint4 *neg [[buffer(2)]], constant int *base [[buffer(3)]],
                     device float *u [[buffer(4)]],PARAM,IDS){
    uint lane=t%32, row=(g.x*4+t/32)*4, blk=(g.y+cfg.w)*4;
    uint4 v[4],m[4],n[4];
    for(uint i=0;i<4;i++){
        v[i]=w[(blk+i)*32+lane]; m[i]=nz[(row+i)*32+lane];n[i]=neg[(row+i)*32+lane];
    }
    for(uint i=0;i<4;i++)for(uint j=0;j<4;j++){
        uint4 x=popcount((v[i]&m[j])^n[j]);
        int s=simd_sum(int(x.x+x.y+x.z+x.w));
        if(!lane)u[(blk+i)*256+row+j]=float(s-base[row+j]);
    }
}
kernel void decode2(device const uint2 *j2 [[buffer(0)]],device float *vals [[buffer(1)]],
                    uint t [[thread_position_in_grid]]){
    uint2 a=(j2[t>>5]>>(t&31))&1;
    vals[t]=float(int(a.x)-int(a.y));
}
// A SIMD group computes a 32x32 tile, 4096 or fewer products per partial dot.
kernel void project2(device const float *u [[buffer(0)]],device const float *j2 [[buffer(1)]],
                     device float *partials [[buffer(2)]],PARAM,IDS){
    uint x=g.x*32, y=g.y*32, k0=(g.z+cfg.w)*4096, stride=cfg.x;
    simdgroup_float8x8 sums[4][4];
    for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)sums[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for(uint k=k0;k<min(k0+4096,stride);k+=8){
        simdgroup_float8x8 a[4],b[4];
        for(uint i=0;i<4;i++){
            simdgroup_load(a[i],u+(y+8*i)*stride+k,stride);
            simdgroup_load(b[i],j2+(x+8*i)*stride+k,stride,ulong2(0),true);
        }
        for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)
            simdgroup_multiply_accumulate(sums[i][j],a[i],b[j],sums[i][j]);
    }
    for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)
        simdgroup_store(sums[i][j],partials+(g.z+cfg.w)*65536+(y+i*8)*256+x+j*8,256);
}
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
