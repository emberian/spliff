// Each checked i16 has been biased into a 16-bit code. In narrow mode
// the top two bits are 2 or 3, so subtracting two gives the binary plane.
kernel void digit_encode(device const ushort* codes [[buffer(0)]],
        device const uint* blocks [[buffer(1)]], device ulong* digits [[buffer(2)]],
        constant uint& n [[buffer(3)]], uint2 pos [[thread_position_in_grid]],
        uint2 grid [[threads_per_grid]]) {
    uint i=blocks[pos.y]*grid.x+pos.x;
    ulong v=0;
    if (i<n) {
        uint x=codes[i];
        #pragma unroll
        for(uint j=0;j<8;j++) v|=ulong((((x>>(2*j))&3)-2)&255)<<(8*j);
    }
    digits[pos.y*grid.x+pos.x]=v;
}

// 15-bit pieces keep even 8192 signed products below 2^29. Distribute
// each block over stripes so a few large blocks can occupy the device.
kernel void digit_partial(device const char* digits [[buffer(0)]],
        device const ulong* weights [[buffer(1)]], device int4* sums [[buffer(2)]],
        uint2 pos [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
        uint t [[thread_index_in_threadgroup]]) {
    uint limb=t/64,k=t%64;
    uint start=pos.x*128, first=pos.y*grid.x*128+start;
    int4 sum=0;
    for(uint j=0;j<128;j++) {
        ulong x=weights[4*(start+j)+limb];
        int4 pieces=int4(int(x),int(x>>15),int(x>>30),int(x>>45))&32767;
        sum+=pieces*int(digits[ulong(first+j)*64+k]);
    }
    sums[(pos.y*grid.x+pos.x)*256+4*k+limb]=sum;
}

kernel void digit_partial_sum(device const int4* sums [[buffer(0)]],
        device ulong* out [[buffer(1)]], constant uint& count [[buffer(2)]],
        device const uint* map [[buffer(3)]],uint b [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    int4 s=0;
    for(uint j=0;j<count;j++) s+=sums[(map[b]*count+j)*256+t];
    // Reduce the signed top carry using 2^60 = 399. Adding PM once
    // makes the remaining value nonnegative and below 3*PM.
    long x=long(PM)+s.x+long(s.y)*32768+long(s.z)*(1l<<30)
           +long(s.w&32767)*(1l<<45)+long(s.w>>15)*399;
    out[b*256+t]=pm_canon(pm_canon(ulong(x)));
}

// The 64-by-64 negacyclic coin matrix has just eight distinct rows
// up to an eight-column shift and a sign. Store two periods of each.
kernel void digit_coins(device const char* coins [[buffer(0)]],
        device half* packed [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint offset=(i%128)-((i/128)%8);
    char x=coins[(i/1024)*64+(offset&63)];
    packed[i]=half((offset&64) ? -x:x);
}

// Each SIMD group multiplies eight consecutive rings by the full coin
// matrix. Inputs are exact in half. Even the absolute sum of all terms
// is at most 65536*64*4 = 2^24, so every float accumulator is exact.
kernel void digit_fold(device const char4* digits [[buffer(0)]],
        device const half* coins [[buffer(1)]], device const uint* map [[buffer(2)]],
        constant uint& count [[buffer(3)]], device float* partial [[buffer(4)]],
        uint2 pos [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 tile[128];
    simdgroup_float8x8 sum[8];
    #pragma unroll
    for(uint k=0;k<8;k++) sum[k]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint b=pos.y;b<count;b+=grid.y) {
        uint first=(map[b]*grid.x+pos.x)*128;
        for(uint j=lane;j<128;j+=32) tile[j]=half4(digits[first+j]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<64;j+=8) {
            simdgroup_half8x8 d;
            simdgroup_load(d,reinterpret_cast<threadgroup half*>(tile)+j,64);
            #pragma unroll
            for(uint k=0;k<8;k++) {
                simdgroup_half8x8 c;
                simdgroup_load(c,coins+b*1024+((8*k-j)&127),128);
                simdgroup_multiply_accumulate(sum[k],d,c,sum[k]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for(uint k=0;k<8;k++)
        simdgroup_store(sum[k],partial+(pos.y*grid.x+pos.x)*512+8*k,64);
}

kernel void digit_finish(device const float* partial [[buffer(0)]],
        device long* out [[buffer(1)]], constant uint& splits [[buffer(2)]],
        device atomic_uint* bad [[buffer(3)]], uint i [[thread_position_in_grid]],
        uint n [[threads_per_grid]]) {
    // At most 65536 blocks times 64 products of magnitude at most four.
    int v=0;
    for(uint j=0;j<splits;j++) v+=int(partial[j*n+i]);
    if(int(short(v))!=v) atomic_store_explicit(bad,1u,memory_order_relaxed);
    out[i]=v;
}
