// Public 102724- and 103047-wire permutations. One SIMD group owns one row. Lane j
// keeps bits j and j+32 in separate 16-bit halves, so a rotation is a
// shuffle and an optional swap. All stored carries follow the SREL order.
inline uint keccak_rotate(uint x, uint n, uint lane) {
    uint src=lane-n;
    uint y=simd_shuffle(x,ushort(src&31));
    return (src&32) ? rotate(y,16u) : y;
}

template<uint N>
inline void keccak_pack(threadgroup ushort* records, threadgroup uint* dst, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<10*N;i+=32) {
        uint first=i*32/N, offset=(i*32)%N;
        uint word=uint(records[first])>>offset;
        #pragma unroll
        for(uint k=1;k<=(31+N-1)/N;++k) {
            uint shift=k*N-offset;
            if(shift<32) word|=uint(records[first+k])<<shift;
        }
        dst[i]=word;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// The Gram dot product is invariant under one common permutation.
// Emit virtual coordinates directly instead of rereading signed affine
// forms, including the nonliteral left input to each affected chi gate.
inline void keccak_pair(device uint* out,uint x,uint lane) {
    uint lo=simd_sum((x&1)<<lane), hi=simd_sum((x>>16)<<lane);
    if(!lane) {out[0]=lo; out[1]=hi;}
}

kernel void keccak_table(constant Shape& s [[buffer(0)]],
        device const uint* inputs [[buffer(1)]],device uint* w [[buffer(2)]],
        device const uint* words [[buffer(3)]],device uint* v [[buffer(4)]],
        device atomic_uint* bad [[buffer(5)]],uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rot[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
    constexpr uint one=0x10001;
    threadgroup ushort records[320];
    threadgroup uint body[3120];
    bool prior=s.width==103047;
    uint prefix=prior ? 30:20, shift=prior ? 7:4;
    uint extra=prior ? 1710:1720;
    bool fused=s.vs && s.nonlinear==s.width+32*extra;
    device uint* virt=fused ? v+row*s.vs : nullptr;
    uint state[25], c[5], b[25];
    #pragma unroll
    for(uint i=0;i<25;i++)
        state[i]=((words[2*i*s.rows+row]>>lane)&1)|(((words[(2*i+1)*s.rows+row]>>lane)&1)<<16);
    #pragma unroll
    for(uint x=0;x<5;x++) {
        uint n=state[x]+state[x+5]+state[x+10]+state[x+15]+state[x+20];
        c[x]=n&one;
        if(fused && !prior) keccak_pair(virt+2*x,c[x],lane);
        records[64*x+lane]=ushort(prior ? n : (n>>1)&3);
        records[64*x+32+lane]=ushort(n>>(prior ? 16:17));
    }
    if(prior) keccak_pack<3>(records,body,lane);
    else keccak_pack<2>(records,body,lane);
    #pragma unroll
    for(uint x=0;x<5;x++) {
        uint l=c[(x+4)%5], r=keccak_rotate(c[(x+1)%5],1,lane), m=0;
        #pragma unroll
        for(uint y=0;y<5;y++) {
            uint i=x+5*y;
            m|=maj(state[i],l,r)<<y;
            b[y+5*((2*x+3*y)%5)]=keccak_rotate(state[i]^l^r,rot[i],lane);
        }
        records[64*x+lane]=ushort(m);
        records[64*x+32+lane]=ushort(m>>16);
    }
    keccak_pack<5>(records,body+prefix,lane);

    // Each internal boundary emits 320 parities followed by 320
    // twelve-bit records (delta carry, five carries, four bits, q0, q1).
    if(fused && !prior) virt+=10;
    for(uint round=0;round<24;round++) {
        uint rc=((uint(RC[round])>>lane)&1)|(((uint(RC[round]>>32)>>lane)&1)<<16);
        uint prod[25];
        #pragma unroll
        for(uint i=0;i<25;i++) {
            uint base=i/5*5;
            prod[i]=~b[base+(i+1)%5]&b[base+(i+2)%5];
        }
        if(fused) {
            // First round checks all 25 virtual inputs. Later rounds
            // check five complements (the fifth theta bit after pi).
            #pragma unroll
            for(uint i=0;i<25;i++) {
                uint base=i/5*5;
                uint parity=one^b[base+(i+1)%5]^b[base+(i+2)%5];
                keccak_pair(virt+2*i,parity,lane);
                if(round==0) keccak_pair(virt+50+2*i,b[i],lane);
                else if(i%5==4) keccak_pair(virt+50+2*(i/5),one^b[i],lane);
            }
            virt+=round==0 ? 100:60;
        }
        b[0]^=rc;
        if(round==23) {
            #pragma unroll
            for(uint i=0;i<25;i++) {
                // A different public bit shifts the final affine parity
                // by +/-2. Reject it just as pack_cone would.
                if(fused) {
                    uint at=row*50+2*i;
                    uint claimed=((inputs[at]>>lane)&1)|(((inputs[at+1]>>lane)&1)<<16);
                    if(simd_any(claimed!=(b[i]^prod[i])) && !lane)
                        atomic_store_explicit(bad,1u,memory_order_relaxed);
                }
                uint m=b[i]&prod[i];
                uint lo=simd_sum((m&1)<<lane), hi=simd_sum((m>>16)<<lane);
                if(!lane) { body[prefix+3040+2*i]=lo; body[prefix+3041+2*i]=hi; }
            }
            break;
        }
        threadgroup uint* dst=body+prefix+50+130*round;
        #pragma unroll
        for(uint x=0;x<5;x++) {
            uint parity=0;
            #pragma unroll
            for(uint y=0;y<5;y++) parity^=b[x+5*y]^prod[x+5*y];
            c[x]=parity;
            uint lo=simd_sum((parity&1)<<lane), hi=simd_sum((parity>>16)<<lane);
            if(!lane) { dst[2*x]=lo; dst[2*x+1]=hi; }
        }
        #pragma unroll
        for(uint x=0;x<5;x++) {
            uint l=c[(x+4)%5], r=keccak_rotate(c[(x+1)%5],1,lane);
            uint d=l^r, record=l&r, count=(one^d)+one;
            if(fused) keccak_pair(virt+2*x,d,lane);
            #pragma unroll
            for(uint y=0;y<5;y++) {
                uint i=x+5*y, v=b[i]^prod[i]^d;
                record|=maj(b[i],prod[i],d)<<(1+2*y);
                if(y<4) record|=v<<(2+2*y);
                count+=v;
                state[y+5*((2*x+3*y)%5)]=keccak_rotate(v,rot[i],lane);
            }
            record|=((count>>1)&(3*one))<<10;
            records[64*x+lane]=ushort(record);
            records[64*x+32+lane]=ushort(record>>16);
        }
        if(fused) virt+=10;
        keccak_pack<12>(records,dst+10,lane);
        #pragma unroll
        for(uint i=0;i<25;i++) b[i]=state[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Preserve the supplied output even for a false statement. Prefix
    // 2 constant bits, 1600 public, 1600 hints and two or five cleared temporaries.
    device uint* line=w+row*s.stride;
    for(uint i=lane;i<100;i+=32) {
        uint cur=i<50 ? inputs[row*50+i] : words[(i-50)*s.rows+row];
        uint prev=i==0 ? 2u : (i<=50 ? inputs[row*50+i-1] : words[(i-51)*s.rows+row])>>30;
        line[i]=(cur<<2)|prev;
        if(fused) virt[i]=line[i];
    }
    for(uint i=lane;i<s.stride-100;i+=32) {
        uint prev=i==0 ? words[49*s.rows+row]>>30 : (i<=3090+prefix ? body[i-1]>>(32-shift) : 0u);
        line[i+100]=prev|(i<3090+prefix ? body[i]<<shift : 0u);
        if(fused && i+100<s.vs-extra) virt[i+100]=line[i+100];
    }
}
