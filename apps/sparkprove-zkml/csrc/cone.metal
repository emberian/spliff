#include <metal_stdlib>
using namespace metal;
constant ulong p=(1ul<<61)-49663ul;
ulong reduce61(ulong a){return a>=p?a-p:a;}
ulong prod(ulong a,ulong b){
    ulong l=a*b, h=mulhi(a,b);
    ulong u=(l>>61)|(h<<3),mask=(1ul<<61)-1;
    ulong s=(l&mask)+(u&((1ul<<42)-1))*49663;
    ulong t=(u>>42)*49663;
    s+=(t&((1ul<<19)-1))<<42;
    return reduce61((s&mask)+((s>>61)+(t>>19))*49663);
}
// Each 32-lane SIMD group sees the same eight words, even when the
// groups reach this test at different times. All 256 threads therefore
// take the same branch before any barrier. A public mask has one bit
// per potentially live word and never depends on the witness.
inline bool skip_ring(device const uint *bits, uint r, uint lane,
                      bool constant_time_zk, device const uchar *live) {
    if (constant_time_zk) return live[r] == 0;
    return !simd_any(bits[r*8 + (lane&7)] != 0);
}
kernel void commit(device const uint* w, device const ulong* a,constant ulong* z,
    device ulong* dst,constant uint2& size,
    constant bool& constant_time_zk, device const uchar *live,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint j [[thread_index_in_threadgroup]]){
    threadgroup ulong v[256];ulong acc[7]={};
    uint col=gid.y;
    for(uint r=gid.x;r<size.x;r+=size.y){
        uint ring=col*size.x+r;
        if(skip_ring(w,ring,lane,constant_time_zk,live))continue;
        v[j]=(w[ring*8+j/32]>>(j%32))&1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint halfsize=128;halfsize;halfsize>>=1){
            if(j<128){
                uint g=j/halfsize, s=j+g*halfsize;
                ulong x=v[s], y=prod(v[s+halfsize],z[128/halfsize+g]);
                v[s]=reduce61(x+y);v[s+halfsize]=reduce61(x+p-y);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for(uint i=0;i<7;i++)acc[i]=reduce61(acc[i]+prod(v[j],a[(r*7+i)*256+j]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<7;i++)dst[((col*size.y+gid.x)*7+i)*256+j]=acc[i];
}
// A 4x4 tile shares eight 32-ring stripes. Each SIMD group reduces
// two partners for one row. Independent stripes keep larger grids busy.
inline uint intersection(ulong4 x, ulong4 y) {
    ulong4 counts=popcount(x & y);
    return uint(counts.x+counts.y+counts.z+counts.w);
}
kernel void gram(device const ulong4* w,device uint* out,constant uint2& shape,
    constant bool& constant_time_zk,device const uchar *live,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint x=4*(gid.x%16), y=4*gid.y, stripe=gid.x/16;
    if(y>x)return;
    uint n=shape.x, a=sg/2, b=2*(sg%2);
    threadgroup ulong4 tile[8][32];
    uint2 sum=0;
    for(uint start=32*stripe;start<n;start+=32*shape.y){
        uint col=sg<4?x+sg:y+sg-4, ring=col*n+start+lane;
        bool valid=start+lane<n && (!constant_time_zk || live[ring]!=0);
        tile[sg][lane]=valid?w[ring]:ulong4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ulong4 u=tile[a][lane], v=tile[4+b][lane], t=tile[5+b][lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!constant_time_zk && !any(u!=0ul))continue;
        sum+=uint2(intersection(u,v),intersection(u,t));
    }
    sum=simd_sum(sum);
    if(lane==0){
        for(uint k=0;k<2;k++){
            uint i=x+a, l=y+b+k;
            if(l>i)continue;
            out[4096*stripe+64*i+l]=sum[k];
            if(l!=i)out[4096*stripe+64*l+i]=sum[k];
        }
    }
}
kernel void bin1(device const uint* w,device const uint* key,device int* out,constant uint& n,
   constant bool& constant_time_zk,device const uchar *live,
   uint2 gid [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    // gid.y is a single block. Eight SIMD groups evaluate eight
    // projection rows against the same block without a shared reduction.
    uint row=gid.x*8+j/32;
    int a=0;
    for(uint k=j%32;k<n;k+=32){
        uint i=k+n*gid.y, u=w[i];
        if(constant_time_zk ? !(live[i/8] & (1u<<(i%8))) : u==0)continue;
        uint b=2*(k+n*row);
        a+=int(popcount(u&key[b]))-int(popcount(u&key[b+1]));
    }
    int total=simd_sum(a);
    if(j%32==0)out[256*gid.y+row]=total;
}

// One SIMD group transposes one cell across 32 token positions.
struct Cell {uint start, bits; int bias;};
kernel void bit_planes(device const Cell *cells, device const int *values,
    device uint *out,constant uint4 &shape,
    uint2 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i=gid.x/32, t=32*gid.y+lane;
    if (i>=shape.x) return;
    Cell c=cells[i];
    uint value=t<shape.y?uint(values[t*shape.x+i]+c.bias):0;
    for(uint b=0;b<c.bits;b++) {
        uint word=simd_sum(((value>>b)&1u)<<lane);
        if(!lane)out[(c.start+b)*shape.z+gid.y]=word;
    }
}
kernel void weight_planes(device const char *weights,device uint *out,constant uint2 &size,
    uint i [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    if(i>=size.x*size.y)return;
    uint v=uint(weights[i]);
    for(uint b=0;b<4;b++){
        uint word=simd_sum(((v>>b)&1u)<<lane);
        if(!lane)out[(i/size.y*4+b)*(size.y/32)+(i%size.y)/32]=word;
    }
}

// Scalar layout matches Rust [u64; 3]. Metal ulong3 has a 32-byte stride.
struct Ext {ulong a,b,c;};
struct Pair {Ext x,y;};
Ext plus_f(Ext x, Ext y){return {reduce61(x.a+y.a),reduce61(x.b+y.b),reduce61(x.c+y.c)};}
Ext minus_f(Ext x, Ext y){return {reduce61(x.a+p-y.a),reduce61(x.b+p-y.b),reduce61(x.c+p-y.c)};}
ulong five(ulong a){return reduce61(reduce61(reduce61(a+a)+reduce61(a+a))+a);}
Ext times_f(Ext x, Ext y) {
    ulong a=prod(x.a,y.a), b=prod(x.b,y.b), c=prod(x.c,y.c);
    ulong ab=reduce61(reduce61(prod(reduce61(x.a+x.b),reduce61(y.a+y.b))+p-a)+p-b);
    ulong bc=reduce61(reduce61(prod(reduce61(x.b+x.c),reduce61(y.b+y.c))+p-b)+p-c);
    ulong ac=reduce61(reduce61(prod(reduce61(x.a+x.c),reduce61(y.a+y.c))+p-a)+p-c);
    return {reduce61(a+five(bc)),reduce61(ab+five(c)),reduce61(ac+b)};
}
Pair interpolate(Pair a, Pair b,Ext r){
    return {plus_f(a.x,times_f(minus_f(b.x,a.x),r)),plus_f(a.y,times_f(minus_f(b.y,a.y),r))};
}
kernel void quadratic(device Pair *src,device Pair *dst,device Pair *partials,
                      constant Ext &r,constant uint2 &shape,
                      uint tid [[thread_position_in_grid]],uint j [[thread_index_in_threadgroup]],
                      uint g [[threadgroup_position_in_grid]],uint stride [[threads_per_grid]]) {
    threadgroup Pair sums[256];
    Pair s={};
    uint n=shape.x, step=1+(shape.y>>2), action=shape.y&3;
    // After challenge r arrives, interpolate two disjoint pairs and
    // immediately accumulate the next round. No cross-group dependency.
    uint length=action?(n+1)/2:n;
    for(uint i=tid; i<(length+1)/2; i+=stride){
        Pair a={},b={};
        if(action){
            uint l=4*i;
            a=interpolate(src[l*step], l+1<n?src[(l+1)*step]:Pair{},r);
            if(l+2<n)b=interpolate(src[(l+2)*step],l+3<n?src[(l+3)*step]:Pair{},r);
            if(action==2){
                src[l*step]=a;
                if(l+2<n)src[(l+2)*step]=b;
            }else{
                dst[2*i]=a;
                if(l+2<n)dst[2*i+1]=b;
            }
        }else{
            a=src[2*i*step];
            if(2*i+1<n)b=src[(2*i+1)*step];
        }
        s.x=plus_f(s.x,times_f(a.x,a.y));
        s.y=plus_f(s.y,times_f(minus_f(b.x,a.x),minus_f(b.y,a.y)));
    }
    sums[j]=s;
    for(uint d=128;d;d>>=1){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(j<d){
            sums[j].x=plus_f(sums[j].x,sums[j+d].x);
            sums[j].y=plus_f(sums[j].y,sums[j+d].y);
        }
    }
    if(!j)partials[g]=sums[0];
}

// Signed negacyclic fold. Each group handles a disjoint ring and a
// stripe of columns. Read coefficients directly from the packed planes.
kernel void fold_bits(device const uint *bits,device const int *terms,
    device int *out,constant uint2 &shape,
    constant bool& constant_time_zk,device const uchar *live,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint j [[thread_index_in_threadgroup]]) {
    int acc=0;
    for(uint i=gid.y*32;i<min(shape.y,(gid.y+1)*32);i++){
        uint ring=i*shape.x+gid.x;
        if(skip_ring(bits,ring,lane,constant_time_zk,live))continue;
        device const uint *w=bits+8*ring;
        for(uint t=0;t<48;t++){
            int s=terms[48*i+t];
            uint u=(j-uint(s&255))&255;
            int sign=(s>>8);
            acc+=int((w[u/32]>>(u%32))&1)*(u>j?-sign:sign);
        }
    }
    out[(gid.y*shape.x+gid.x)*256+j]=acc;
}
