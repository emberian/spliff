// One SIMD group contracts eight columns with all 32 bytes of E4.
// W = unsigned low byte + 256 * signed high byte. Byte inputs are exact
// in half and 256 * 255 * 255 < 2^24, including every intermediate sum.
struct QwenShape { uint cols, rows, split, accumulate; };

kernel void qwen_project(device const short* weights [[buffer(0)]],
        device const uint2* challenge [[buffer(1)]],device ulong* parts [[buffer(2)]],
        constant QwenShape& s [[buffer(3)]],uint2 pos [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half w[2][64];
    threadgroup half4 r[4][16];
    threadgroup float bytes[2][4][64];
    simdgroup_float8x8 sums[2][4];
    #pragma unroll
    for(uint h=0;h<2;h++)
        for(uint l=0;l<4;l++) sums[h][l]=make_filled_simdgroup_matrix<float,8,8>(0.f);

    uint base=pos.x*8, col=lane/4, limb=lane%4;
    uint end=min((pos.y+1)*s.split,s.rows);
    for(uint k=pos.y*s.split;k<end;k+=8) {
        // Transpose an 8x8 tile while splitting the signed weights.
        for(uint i=lane;i<64;i+=32) {
            uint row=k+i/8, c=base+i%8;
            int x=row<end && c<s.cols ? weights[row*s.cols+c]:0;
            uint j=(i%8)*8+i/8;
            w[0][j]=half(x&255);
            w[1][j]=half(x>>8);
        }
        uint2 b=k+col<end ? challenge[(k+col)*4+limb]:uint2(0);
        r[limb][col*2]=half4(as_type<uchar4>(b.x));
        r[limb][col*2+1]=half4(as_type<uchar4>(b.y));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 lo,hi;
        simdgroup_load(lo,w[0],8);
        simdgroup_load(hi,w[1],8);
        #pragma unroll
        for(uint l=0;l<4;l++) {
            simdgroup_half8x8 rhs;
            simdgroup_load(rhs,reinterpret_cast<threadgroup half*>(r[l]),8);
            simdgroup_multiply_accumulate(sums[0][l],lo,rhs,sums[0][l]);
            simdgroup_multiply_accumulate(sums[1][l],hi,rhs,sums[1][l]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for(uint h=0;h<2;h++)
        for(uint l=0;l<4;l++) simdgroup_store(sums[h][l],bytes[h][l],8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if(base+col>=s.cols) return;

    // Each signed 32-bit half dot has magnitude below 2^55. Fold the
    // high carry using 2^60 = 399, then normalize the biased sum < 3P.
    long halves[2]={};
    #pragma unroll
    for(uint j=0;j<8;j++) {
        uint i=col*8+j;
        int v=int(bytes[0][limb][i])+256*int(bytes[1][limb][i]);
        halves[j/4]+=long(v)*(1l<<(8*(j%4)));
    }
    long x=long(PM)+halves[0]+((halves[1]&0xfffffff)<<32)+(halves[1]>>28)*399;
    parts[((pos.y*s.cols+base+col)*4)+limb]=pm_canon(pm_canon(ulong(x)));
}

kernel void qwen_merge(device const ulong* parts [[buffer(0)]],device ulong* out [[buffer(1)]],
        constant QwenShape& s [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i>=4*s.cols) return;
    ulong v=s.accumulate ? out[i]:0;
    for(uint p=0;p*s.split<s.rows;p++) v=pm_canon(v+parts[p*4*s.cols+i]);
    out[i]=v;
}

// The forward pass reads the same immutable row-major matrix as projection.
// Even 8192 signed products of the two minimum values sum to just 2^59.
kernel void qwen_matvec(device const short* w [[buffer(0)]],device const int* x [[buffer(1)]],
        device long* raw [[buffer(2)]],constant uint& cols [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    long sum=0;
    for(uint j=lane;j<cols;j+=32) sum+=long(w[row*cols+j])*x[j];
    for(uint step=16;step;step>>=1)
        sum+=as_type<long>(simd_shuffle_xor(as_type<uint2>(sum),ushort(step)));
    if(!lane) raw[row]=sum;
}

kernel void qwen_margins(device const long* raw [[buffer(0)]],device const uchar* shifts [[buffer(1)]],
        device ulong* margins [[buffer(2)]],device atomic_uint* invalid [[buffer(3)]],
        constant uint3& s [[buffer(4)]],uint j [[thread_position_in_grid]]) {
    uint winner=s.y, i=j+uint(j>=winner);
    if(i>=s.x) return;
    // Earlier indices must lose strictly. At a half-step, nearest
    // rounding goes away from zero, including for a negative limit.
    uint shift=shifts[i];
    long d=1l<<min(shift,24u);
    long limit=long(as_type<int>(s.z))-long(i<winner);
    long bound=limit*d+(d>>1)-long(d>1 && limit>=0);
    // Check ordering separately since a negative difference below LONG_MIN
    // would wrap to an apparently valid nonnegative margin.
    ulong margin=ulong(bound)-ulong(raw[i]);
    if(shift>24 || raw[i]>bound || margin>>63)
        atomic_store_explicit(invalid,1u,memory_order_relaxed);
    margins[j]=margin;
}
