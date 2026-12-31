// The PCS key is already in eight 16-point spectra. Match its exact
// bit-reversed evaluation order, leaving inverse transforms to the host.
constant constexpr ulong PM=(1ul<<60)-399;
inline ulong pm_canon(ulong x) { return min(x,x-PM); }

// A sum of at most 128 products of canonical residues. The high
// accumulator is below 128 * (2^56 + 2^29), the others below 2^41.
// Accumulate limbs independently, then use 2^64 = 6384 mod PM twice.
struct Dot60 {
    ulong lo=0, mid=0, hi=0;
    inline void add(uint2 a, uint2 b) {
        lo+=a.x*b.x;
        mid+=ulong(mulhi(a.x,b.x))+uint(a.x*b.y)+uint(a.y*b.x);
        hi+=ulong(a.y)*b.y+mulhi(a.x,b.y)+mulhi(a.y,b.x);
    }
    inline ulong finish() {
        ulong m=mid+(hi>>32)*6384;
        return pm_canon(lo+ulong(uint(hi))*6384+((m&0xfffffff)<<32)+(m>>28)*399);
    }
};
inline ulong pm_mul(ulong a, ulong b) {
    Dot60 d;
    d.add(as_type<uint2>(a),as_type<uint2>(b));
    return d.finish();
}
inline ulong pm_step(ulong x, uint n, uint lane, ulong root) {
    ulong y=as_type<ulong>(simd_shuffle_xor(as_type<uint2>(x),ushort(n)));
    bool high=(lane&n)!=0;
    ulong v=pm_mul(high ? x:y,root);
    return pm_canon((high ? y:x)+(high ? PM-v:v));
}

struct PmShape {
    uint rings, pitch, parts, first, k, wr, pack, panels, skip, count, bytes, ringOffset;
};

// The input is either contiguous signed coefficients or the same resident
// packed binary W used by Gram and Bin1. Pad absent panels with zero.
kernel void pm60_forward(constant PmShape& s [[buffer(0)]], device const uint* words [[buffer(1)]],
        constant ulong* roots [[buffer(2)]],device ulong* out [[buffer(3)]],
        device uchar* nonzero [[buffer(4)]],device const uint* ids [[buffer(5)]],
        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i=pos.y*s.rings+pos.x;
    ulong a,b;
    if (s.k) {
        uint ring=s.ringOffset+pos.x;
        uint col=s.first+pos.y, p=(col/s.k)*s.pack+ring/s.wr;
        uint off=2*((p*s.k+col%s.k)*s.wr+ring%s.wr);
        a=p<s.panels ? (words[off]>>lane)&1:0;
        b=p<s.panels ? (words[off+1]>>lane)&1:0;
    } else if(s.bytes==0) {
        // Each code holds eight biased radix-four digits. Stay in the
        // original ring order and decode just the two inputs per lane.
        uint ring=ids[s.first+pos.y]*s.rings+pos.x;
        device const ushort* codes=reinterpret_cast<device const ushort*>(words)+ring*8;
        uint shift=2*(lane%8);
        int x=int((codes[lane/8]>>shift)&3)-2;
        int y=int((codes[4+lane/8]>>shift)&3)-2;
        a=ulong(x)+(x<0 ? PM:0ul);
        b=ulong(y)+(y<0 ? PM:0ul);
    } else {
        int x, y;
        ulong base=64ul*(s.first*s.rings+i);
        if(s.bytes==4) {
            device const int* digits=reinterpret_cast<device const int*>(words)+base;
            x=digits[lane]; y=digits[lane+32];
        } else if(s.bytes==1) {
            device const char* digits=reinterpret_cast<device const char*>(words)+base;
            x=digits[lane]; y=digits[lane+32];
        } else {
            device const short* digits=reinterpret_cast<device const short*>(words)+base;
            x=digits[lane]; y=digits[lane+32];
        }
        a=ulong(x)+(x<0 ? PM:0ul);
        b=ulong(y)+(y<0 ? PM:0ul);
    }
    if(s.skip) {
        bool live=simd_any((a|b)!=0);
        if(!lane) nonzero[i]=uchar(live);
        if(!live) return;
    }
    ulong t=pm_mul(b,roots[1]);
    ulong x[4];
    x[0]=pm_canon(a+t);
    x[2]=pm_canon(a+PM-t);
    #pragma unroll
    for(uint j=0;j<4;j+=2) {
        x[j]=pm_step(x[j],16,lane,roots[2+j/2]);
        x[j]=pm_step(x[j],8,lane,roots[4+j+lane/16]);
        x[j+1]=x[j];
    }
    #pragma unroll
    for(uint j=0;j<4;j++) {
        uint f=(j&1)*8+lane%8;
        #pragma unroll
        for(uint n=4;n;n>>=1)
            x[j]=pm_step(x[j],n,lane,roots[f/(2*n)]);
        out[i*128+(j/2)*64+(lane/8)*16+f]=x[j];
    }
}

// 128 frequencies in parallel. Each key load feeds four block images.
kernel void pm60_dot(constant PmShape& s [[buffer(0)]],device const uint2* spectra [[buffer(1)]],
        device const uint2* key [[buffer(2)]],device ulong* partial [[buffer(3)]],
        device const uchar* nonzero [[buffer(4)]],
        uint3 pos [[threadgroup_position_in_grid]], uint f [[thread_index_in_threadgroup]],
        uint3 grid [[threadgroups_per_grid]]) {
    Dot60 sums[4];
    uint first=pos.z*128, end=min(first+128,s.rings);
    for(uint j=first;j<end;j++) {
        uint2 a=key[(pos.x*s.pitch+j)*128+f];
        #pragma unroll
        for(uint l=0;l<4;l++) {
            uint block=4*pos.y+l, i=block*s.rings+j;
            if(block<s.count && (!s.skip || nonzero[i]))
                sums[l].add(a,spectra[i*128+f]);
        }
    }
    #pragma unroll
    for(uint l=0;l<4;l++) {
        uint i=(4*pos.y+l)*grid.x+pos.x;
        if(4*pos.y+l<s.count) partial[(i*s.parts+pos.z)*128+f]=sums[l].finish();
    }
}

kernel void pm60_reduce(constant PmShape& s [[buffer(0)]], device const ulong* partial [[buffer(1)]],
        device ulong* result [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    ulong sum=0;
    // An 8192-ring block has 64 partials. Only 16 fit unreduced.
    for(uint j=0;j<s.parts;j++) sum=pm_canon(sum+partial[(i/128*s.parts+j)*128+i%128]);
    result[i]=sum;
}
