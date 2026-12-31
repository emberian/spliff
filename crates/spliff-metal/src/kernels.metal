#include <metal_stdlib>
using namespace metal;
static_assert(B4_RANK % 2 == 0, "workgroup halves split the B4 ranks");
static_assert(B4_P1 < (1u<<31) && B4_P2 < (1u<<31), "lazy butterflies require 2p < 2^32");
static_assert(REPLAY_ROWS % 4 == 0 && FOLD_TAU % 2 == 0, "incomplete projection or fold tile");
constant constexpr uint B4_SLOTS = B4_RANK * 256;
constant constexpr uint B4_IMAGE = 2 * B4_SLOTS;

constant constexpr uint STANDALONE = 0xffffffffu;
struct Shape {
    uint width, pubs, steps, rows, pack, stride, cols, nonlinear, vs, active;
    uint splits, kind, chunks, capacity, skip_zeros;
};

inline uint maj(uint a, uint b, uint c) { return (a & b) ^ ((a ^ b) & c); }

// Exchange lane and bit indices in a 32 by 32 bit matrix, LSB first.
inline uint transpose32(uint x, uint lane) {
    #pragma unroll
    for(uint j=1;j<32;j*=2) {
        uint v=simd_shuffle_xor(x,ushort(j)), m=0xffffffffu/((1u<<j)+1u);
        x=(lane&j) ? ((v>>j)&m)|(x&~m):(x&m)|((v<<j)&~m);
    }
    return x;
}

// One group evaluates 32 rows. Only window boundaries access the global
// plane store. All gates within a level have independent reads/writes.
kernel void bitslice_trace_32(constant Shape& s [[buffer(0)]],
        device const uint* program [[buffer(1)]], device const uint* inputs [[buffer(2)]],
        device uint* planes [[buffer(3)]], uint batch [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint w[8192];
    uint pitch=(s.rows+31)/32;
    uint live=0xffffffffu >> (32-min(32u,s.rows-batch*32));
    device uint* dst=planes+batch*s.width;
    // The stream writes row-major public words followed by hint planes.
    uint pw=(s.pubs+31)/32, row=batch*32+lane;
    device const uint* hints=inputs+s.rows*pw;
    if (lane<2) dst[lane]=lane ? live:0;
    for (uint i=0;i<pw;++i) {
        uint x=row<s.rows ? inputs[row*pw+i]:0;
        uint plane=transpose32(x,lane);
        if (32*i+lane<s.pubs) dst[2+32*i+lane]=plane;
    }
    // The program bounds the span containing any unassigned wires.
    for (uint i=program[0]+lane;i<program[1];i+=32) dst[i]=0;
    simdgroup_barrier(mem_flags::mem_device);
    device const uint* pc=program+2;
    while (pc<program+s.steps) {
        uint loads=pc[0],levels=pc[1],stores=pc[2];
        pc+=3;
        for (uint i=lane;i<loads;i+=32) w[pc[2*i]]=dst[pc[2*i+1]];
        pc+=2*loads;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l=0;l<levels;++l) {
            uint header=*pc++, n=header&65535u;
            for (uint i=lane;i<n;i+=32) {
                ushort2 op=as_type<ushort2>(pc[i]);
                uint arg=pc[n+i];
                ushort2 ab=as_type<ushort2>(arg);
                uint value;
                switch(op.x) {
                case 0: value=hints[arg*pitch+batch]&live; break;
                case 1: value=w[ab.x] & w[ab.y]; break;
                case 2: value=w[ab.x] ^ w[ab.y]; break;
                case 3: value=live ^ w[ab.x]; break;
                case 4: value=maj(w[ab.x],w[ab.y],w[ushort(pc[2*n+i])]); break;
                case 7: {
                    ushort2 bc=as_type<ushort2>(pc[2*n+i]);
                    uint a=w[ab.y], b=w[bc.x], c=w[bc.y];
                    value=a^b^c;
                    w[ab.x]=maj(a,b,c);
                    break;
                }
                case 5: {
                    ushort2 bc=as_type<ushort2>(pc[2*n+i]);
                    ushort2 de=as_type<ushort2>(pc[3*n+i]);
                    ushort2 fg=as_type<ushort2>(pc[4*n+i]);
                    uint a=w[ab.y], b=w[bc.x], c=w[bc.y], d=w[de.x];
                    uint e=w[de.y], f=w[fg.x], g=w[fg.y];
                    uint x=maj(a,b,c), y=maj(d,e,f), z=maj(a^b^c,d^e^f,g);
                    value=x^y^z;
                    w[ab.x]=maj(x,y,z);
                    break;
                }
                default: __builtin_unreachable();
                }
                w[op.y]=value;
            }
            pc+=(header>>16)*n;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i=lane;i<stores;i+=32) dst[pc[2*i+1]]=w[pc[2*i]];
        pc+=2*stores;
        simdgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    }
}

// One SIMD group packs a complete destination word. A word can straddle
// logical rows for non-power-of-two widths. No atomic writes are needed.
kernel void pack_columns(constant Shape& s [[buffer(0)]],
        device const uint* planes [[buffer(1)]],device uint* w [[buffer(2)]],
        uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    // Aligned rows have no inter-column padding. Read 32 adjacent planes
    // once, including for one-hot tables, and produce 32 words per group.
    if((s.width&255)==0) {
        uint row=32*pos.y+lane, pitch=s.width/32;
        uint plane=0, wire=32*pos.x+lane;
        if(32*pos.y<s.rows) {
            // DIRECT_HINTS reads the shared plane-major input in place.
            // Only wire 1 is set in the constant prefix. The final store
            // below discards all dead lanes of the last plane.
            if(s.kind & 0x80000000u) {
                uint first=s.kind & 0x7fffffffu;
                plane=wire<first ? (wire==1 ? ~0u:0u)
                    : planes[(wire-first)*((s.rows+31)/32)+pos.y];
            } else {
                plane=planes[pos.y*s.width+wire];
            }
        }
        uint packed=transpose32(plane,lane);
        if(row<s.cols*s.pack) w[row*pitch+pos.x]=row<s.rows ? packed : 0;
        return;
    }
    uint idx=pos.x*32+lane, row=pos.y*s.pack+idx/s.width;
    uint bit=0;
    if (idx<s.pack*s.width && row<s.rows)
        bit=(planes[(row>>5)*s.width+idx%s.width]>>(row&31))&1;
    uint packed=simd_sum(bit<<lane);
    if (lane==0) w[pos.y*s.stride+pos.x]=packed;
}

inline uint wire_bit(device const uint* w,uint bit) {
    return (w[bit>>5]>>(bit&31))&1;
}
// Both compiled and general SREL producers have the same packed W.
// Evaluate signed affine forms before narrowing them to one bit.
kernel void pack_cone(constant Shape& s [[buffer(0)]], device const uint* w [[buffer(1)]],
        device const uint* desc [[buffer(2)]], device uint* v [[buffer(3)]],
        device atomic_uint* invalid [[buffer(4)]],
        uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint dst=s.kind==STANDALONE ? (pos.y%s.capacity)*(s.cols/s.capacity)+pos.y/s.capacity : pos.y;
    device const uint* line=w+pos.y*s.stride;
    uint physical=s.pack*s.width, full=physical/32, groups=(full+31)/32;
    if(pos.x<groups) {
        uint word=pos.x*32+lane;
        if(word<full) v[dst*s.vs+word]=line[word];
        return;
    }
    uint word=full+pos.x-groups, i=word*32+lane, bit=0;
    if(i<physical) {
        bit=wire_bit(line,i);
    } else if(i<s.nonlinear*s.pack) {
        uint extra=s.nonlinear-s.width, idx=i-physical;
        uint r=s.width+idx%extra, base=(idx/extra)*s.width;
        uint x=desc[2ul*r], y=desc[2ul*r+1];
        if(x>>31) {
            int sum=0;
            for(uint j=0;j<y;j++) {
                uint term=desc[2ul*s.nonlinear+(x&0x7fffffffu)+j];
                sum+=(int(term)>>24)*int(wire_bit(line,base+(term&0xffffff)));
            }
            if(uint(sum)>1) atomic_store_explicit(invalid,1u,memory_order_relaxed);
            bit=uint(sum)&1;
        } else {
            uint a=wire_bit(line,base+(x&0x3fffffffu)), b=wire_bit(line,base+y);
            bit=(x>>30) ? (a^b) : (a&b);
        }
    }
    uint packed=simd_sum(bit<<lane);
    if(!lane) v[dst*s.vs+word]=packed;
}

inline uint frequency(uint slot) {
    return ((slot>>5)&3)+(slot&128)+4*(reverse_bits(slot)>>27);
}

inline uint canon(uint x,uint p) { return min(x,x-p); }
// k.y = floor(2^32*k.x/p). For x < 2p the residual fits in one
// unsigned word and needs at most one subtraction.
inline uint product(uint x,uint2 k,uint p) {
    return canon(x*k.x-mulhi(x,k.y)*p,p);
}

// Eight register values per lane. The first three levels are two
// nibble shuffles. Five lane exchanges finish all 256 odd-root images.
inline void binary_ntt(uint bits, constant uint* tw, uint p, uint lane, uint skip_zeros,
                       threadgroup uint* tile) {
    if (skip_zeros && !simd_any(bits!=0)) {
        #pragma unroll
        for (uint j=0;j<8;++j) tile[32*j+lane]=0;
        return;
    }
    uint x[8];
    #pragma unroll
    for (uint j=0;j<8;++j) {
        uint v=tw[32*j+lane];
        x[j]=simd_shuffle(v,ushort(bits&15))+simd_shuffle(v,ushort(16+(bits>>4)));
    }
    #pragma unroll
    for (uint stage=0;stage<5;++stage) {
        uint delta=16>>stage;
        bool odd=lane&delta;
        #pragma unroll
        for (uint j=0;j<4;++j) {
            uint other=simd_shuffle_xor(odd ? x[j]:x[j+4],ushort(delta));
            uint a=canon(odd ? other:x[j],p);
            uint off=32*(8+8*stage+2*j)+lane;
            uint b=product(odd ? x[j+4]:other,uint2(tw[off],tw[off+32]),p);
            x[j]=a+b;
            x[j+4]=a+p-b;
        }
    }
    #pragma unroll
    for (uint j=0;j<8;++j) tile[32*j+lane]=canon(x[j],p);
}

// 16 SIMD groups transform 16 columns. The two halves of the group
// split the ranks evenly for one prime. Each key pair feeds 16 products.
// Partition rings to keep the machine busy even at K=128.
[[max_total_threads_per_threadgroup(512)]]
kernel void b4_ntt_commit_1pass(constant Shape& s [[buffer(0)]],
        device const uint* w [[buffer(1)]],device const uint* active [[buffer(2)]],
        constant uint* tw [[buffer(3)]],device const uint2* key [[buffer(4)]],
        device uint* partial [[buffer(5)]],device const uint* mask [[buffer(6)]],
        uint3 pos [[threadgroup_position_in_grid]],
        uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint tile[16][256];
    uint lane=t&31, c=t>>5, first=16*pos.x, slot=t&255;
    uint prime=pos.y, p=prime ? B4_P2:B4_P1;
    uint acc[B4_RANK/2][16]={};
    for(uint i=pos.z;i<s.active;i+=s.splits) {
        uint r=active[i], bits=0, col=first+c;
        if(col<s.cols) {
            uint base=col*s.stride+8*r, count=8;
            if (s.kind==STANDALONE) {
                // The aligned pitch is a multiple of eight words. A ring
                // never crosses a panel, even on a short physical row.
                uint off=(r*8)%s.width;
                uint panel=(col/s.capacity)*s.pack+(r*8)/s.width;
                base=(panel*s.capacity+col%s.capacity)*s.stride+off;
                count=panel<s.rows ? min(8u,s.stride-off) : 0;
            }
            #pragma unroll
            for(uint j=0;j<8;++j) {
                uint word=j<count ? w[base+j] : 0;
                if (s.chunks) word&=~mask[r*8+j];
                bits|=((word>>lane)&1)<<j;
            }
        }
        binary_ntt(bits,tw+prime*1536,p,lane,s.skip_zeros,tile[c]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint a=0;a<B4_RANK/2;++a) {
            uint rank=(B4_RANK/2)*(t>>8)+a;
            uint2 k=key[r*B4_IMAGE+prime*B4_SLOTS+rank*256+slot];
            #pragma unroll
            for(uint j=0;j<16;++j)
                acc[a][j]=canon(acc[a][j]+product(tile[j][slot],k,p),p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint dst=s.splits==1 ? frequency(slot):slot;
    #pragma unroll
    for(uint a=0;a<B4_RANK/2;++a) {
        uint rank=(B4_RANK/2)*(t>>8)+a;
        #pragma unroll
        for(uint j=0;j<16;++j) if(first+j<s.cols)
            partial[(pos.z*s.cols+first+j)*B4_IMAGE+rank*512+prime*256+dst]=acc[a][j];
    }
}

kernel void b4_reduce(constant Shape& s [[buffer(0)]],device const uint* partial [[buffer(1)]],
        device uint* cm [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint slot=i&255, base=(i>>8)*512+slot;
    uint2 p=uint2(B4_P1,B4_P2), sum=0;
    for(uint j=0;j<s.splits;++j) {
        uint offset=j*s.cols*B4_IMAGE+base;
        sum+=uint2(partial[offset],partial[offset+256]);
        sum=min(sum,sum-p);
    }
    uint f=frequency(slot);
    uint dst=(i>>8)*512+f;
    cm[dst]=sum.x;
    cm[dst+256]=sum.y;
}

// Wide grids stream 16 rings at a time. Each SIMD group transforms
// one column. The padded tile transposes frequencies to contiguous
// column runs without writing the full, expanded NTT to device memory.
kernel void b4_ntt_stripe(constant Shape& s [[buffer(0)]],
        device const uint* w [[buffer(1)]],device const uint* active [[buffer(2)]],
        constant uint* tw [[buffer(3)]],device uint* stripe [[buffer(4)]],
        constant uint& first [[buffer(5)]],uint3 pos [[threadgroup_position_in_grid]],
        uint t [[thread_index_in_threadgroup]]) {
    // Two consecutive frequencies share a SIMD group on readback.
    // A two-word skew interleaves their even and odd bank indices.
    threadgroup uint tile[16][258];
    uint prime=pos.y, lane=t&31, col=16*pos.x+t/32, bits=0;
    uint r=active[first+pos.z];
    #pragma unroll
    for(uint j=0;j<8;++j)
        bits|=((w[col*s.stride+8*r+j]>>lane)&1)<<j;
    binary_ntt(bits,tw+prime*1536,prime ? B4_P2:B4_P1,lane,s.skip_zeros,tile[t/32]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<8;++j) {
        uint slot=t/16+j*32;
        stripe[((prime*256+slot)*16+pos.z)*1024+16*pos.x+t%16]=tile[t%16][slot];
    }
}

// One threadgroup owns a prime and frequency for all 1024 columns.
// Each (ring,rank) key pair is loaded just once. All ranks share
// four adjacent NTT values per thread and retain their sums in registers.
kernel void b4_rank_stripe(constant Shape& s [[buffer(0)]],
        device const uint4* stripe [[buffer(1)]],device const uint* active [[buffer(2)]],
        device const uint2* key [[buffer(3)]],device uint4* sums [[buffer(4)]],
        constant uint& first [[buffer(5)]],
        uint freq [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    uint n=min(16u,s.active-first), prime=freq/256;
    uint4 p=prime ? B4_P2:B4_P1;
    threadgroup uint2 factors[16][B4_RANK];
    if(t<n*B4_RANK) {
        uint r=active[first+t/B4_RANK];
        factors[t/B4_RANK][t%B4_RANK]=key[r*B4_IMAGE+prime*B4_SLOTS+(t%B4_RANK)*256+freq%256];
    }
    // Store in natural order across frequencies so the final
    // transpose can read and write adjacent words in every SIMD group.
    uint coord=prime*256+frequency(freq%256);
    uint4 acc[B4_RANK]={};
    if(first) {
        #pragma unroll
        for(uint a=0;a<B4_RANK;++a) acc[a]=sums[(a*512+coord)*256+t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<n;++i) {
        uint4 x=stripe[(freq*16+i)*256+t];
        #pragma unroll
        for(uint a=0;a<B4_RANK;++a) {
            uint2 k=factors[i][a];
            uint4 z=x*k.x-mulhi(x,uint4(k.y))*p;
            uint4 sum=acc[a]+min(z,z-p);
            acc[a]=min(sum,sum-p);
        }
    }
    #pragma unroll
    for(uint a=0;a<B4_RANK;++a) sums[(a*512+coord)*256+t]=acc[a];
}

kernel void b4_finish_stripe(device const uint* sums [[buffer(0)]],device uint* cm [[buffer(1)]],
        uint2 pos [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint tile[32][33];
    uint lane=t%32, row=t/32, block=pos.y*32;
    #pragma unroll
    for(uint j=0;j<32;j+=8)
        tile[row+j][lane]=sums[(block+row+j)*1024+pos.x*32+lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint j=0;j<32;j+=8)
        cm[(pos.x*32+row+j)*B4_IMAGE+block+lane]=tile[lane][row+j];
}

inline void gram_store(constant Shape& s,device uint* gram,uint base,uint n,uint i,uint j,uint v) {
    if (s.kind==STANDALONE) {
        uint at=j*(j+1)+2*i;
        gram[at]=v;
        gram[at+1]=0;
    } else {
        gram[base+i*n+j]=v;
        if (i!=j) gram[base+j*n+i]=v;
    }
}

// The z grid selects independent panels. A full off-diagonal tile
// computes 16 products, a full diagonal tile computes 10.
kernel void gram_popcount_simd(constant Shape& s [[buffer(0)]],device const uint* v [[buffer(1)]],
        device uint* gram [[buffer(2)]],uint3 pos [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    uint first=pos.z*s.capacity, n=min(s.capacity,s.cols-first);
    uint row=pos.x*4, col=pos.y*4;
    if(row>col || col>=n) return;
    uint base=first*s.capacity;
    if(row==col || col+4>n) {
        // Uniform across a SIMD group. Keep the vector path below
        // for full rectangles and never evaluate a padded dot product.
        uint triangle[4][4]={};
        for(uint k=lane;k<s.vs;k+=32) {
            uint y[4];
            for(uint j=0;j<4 && col+j<n;++j) y[j]=v[(first+col+j)*s.vs+k];
            for(uint i=0;i<4 && row+i<n;++i) {
                uint x=row==col ? y[i] : v[(first+row+i)*s.vs+k];
                for(uint j=row==col ? i:0;j<4 && col+j<n;++j)
                    triangle[i][j]+=popcount(x&y[j]);
            }
        }
        for(uint i=0;i<4 && row+i<n;++i)
            for(uint j=row==col ? i:0;j<4 && col+j<n;++j) {
                uint sum=simd_sum(triangle[i][j]);
                if(!lane) gram_store(s,gram,base,n,row+i,col+j,sum);
            }
        return;
    }
    uint4 sums[4]={};
    for(uint k=lane;k<s.vs;k+=32) {
        uint4 y;
        #pragma unroll
        for(uint j=0;j<4;++j) y[j]=v[(first+col+j)*s.vs+k];
        #pragma unroll
        for(uint i=0;i<4;++i) {
            uint x=v[(first+row+i)*s.vs+k];
            sums[i]+=popcount(x&y);
        }
    }
    #pragma unroll
    for(uint i=0;i<4;++i) {
        uint4 value=simd_sum(sums[i]);
        if(!lane) for(uint j=0;j<4;++j) {
            gram_store(s,gram,base,n,row+i,col+j,value[j]);
        }
    }
}

// A packed hint row excludes the two constant wires. Add them while
// copying into the PM60 row layout and discard any high padding bits.
kernel void packed_hint_rows(constant uint* dims [[buffer(0)]],
        device const ulong* src [[buffer(1)]], device ulong* w [[buffer(2)]],
        uint2 pos [[thread_position_in_grid]]) {
    uint wr=dims[0], pitch=dims[1], width=dims[2], j=pos.x;
    if(j>=wr) return;
    ulong x=0;
    if(pos.y<dims[3]) {
        device const ulong* row=src+pos.y*pitch;
        x=j ? row[j-1]>>62 : 2ul;
        if(j<pitch) x|=row[j]<<2;
        if(j+1==wr) x&=~0ul>>((0u-width)&63u);
    }
    w[(dims[4]+pos.y)*wr+j]=x;
}

// With only linear gates, V consists of W and, for a partial final
// panel, active-W. The sum of the two AND counts for a live pair is
// width minus their XOR count. Read W directly in its physical order.
kernel void packed_hint_gram(constant uint* dims [[buffer(0)]],
        device const uint* w [[buffer(1)]], device ulong* gram [[buffer(2)]],
        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint k=dims[0], n=dims[1], width=dims[2], stride=dims[3];
    uint row=4*pos.x, col=4*pos.y;
    if(row>col) return;
    bool partial=(n%k)!=0;
    uint4 sums[4]={};
    for(uint base=0;base+col<n;base+=k) {
        uint4 live=uint4(base+col+uint4(0,1,2,3)<n);
        for(uint word=lane;word<stride;word+=32) {
            uint4 y;
            #pragma unroll
            for(uint j=0;j<4;j++)
                y[j]=w[(base+min(k-1,col+j))*stride+word];
            #pragma unroll
            for(uint i=0;i<4;i++) {
                uint x=w[(base+min(k-1,row+i))*stride+word];
                if(partial) sums[i]+=popcount(x^y)*live;
                else sums[i]+=popcount(x&y);
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<4;i++) {
        uint4 v=simd_sum(sums[i]);
        if(!lane) for(uint j=0;j<4 && col+j<k;j++) {
            uint a=row+i,b=col+j;
            if(a>b) continue;
            uint common=n/k+uint(b<n%k);
            gram[b*(b+1)/2+a]=partial ? common*width-v[j] : v[j];
        }
    }
}

// The stream supplies bits, not decoded addresses. Decode each packed
// pointer once per column. The final partial column has zero selectors
// for absent rows. All memory addresses here depend only on the layout.
kernel void hot_indices(constant Shape& s [[buffer(0)]],device const uint* w [[buffer(1)]],
        device const uint2* chunks [[buffer(2)]],device ushort* indices [[buffer(3)]],
        uint2 pos [[thread_position_in_grid]]) {
    if (pos.x>=s.cols) return;
    uint2 info=chunks[pos.y];
    uint first=info.x>>5, end=info.x+info.y;
    // Larger descriptors start at the first ring's origin for the
    // three shuffles. Their last bit is at most 8191 from that origin.
    uint origin=info.y<=32 ? info.x : info.x&~255u;
    device const uint* line=w+pos.x*s.stride;
    // The host validates the full selector, including any other segments.
    // A segment containing no bits contributes zero to the gather.
    uint idx=8192;
    for(uint j=first;j*32<end;++j) {
        uint x=line[j];
        if(j==first) x&=0xffffffffu<<(info.x&31);
        x&=0xffffffffu>>(32-min(end-j*32,32u));
        idx=x ? j*32+ctz(x)-origin:idx;
    }
    indices[pos.y*s.cols+pos.x]=ushort(idx);
}

// Each SIMD group computes 32 packed columns of one output coordinate.
// A selected column at bit b is key[b/256,f] * psi^((2*f+1)*(b%256)).
// Small chunks have one candidate per lane. For larger chunks shuffle
// three factors instead of materializing up to 8192 expanded columns.
// Shuffles, including selection of the key ring, keep indices off the bus.
kernel void hot_gather(constant Shape& s [[buffer(0)]],device const uint2* chunks [[buffer(1)]],
        device const ushort* indices [[buffer(2)]],device const uint4* powers [[buffer(3)]],
        device const uint2* key [[buffer(4)]],device uint* cm [[buffer(5)]],
        uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint col=pos.y*32+lane, slot=pos.x&255, rank=pos.x>>8;
    uint f=frequency(slot);
    uint2 sum=0, p=uint2(B4_P1,B4_P2);
    uint4 low=powers[((2*f+1)*lane)&511];
    uint4 high=powers[((2*f+1)*32*(lane&7))&511];
    for(uint i=0;i<s.chunks;++i) {
        uint2 info=chunks[i];
        uint idx=indices[i*s.cols+min(col,s.cols-1)];
        uint2 value;
        if (info.y<=32) {
            uint bit=info.x+min(lane,info.y-1u);
            uint k=(bit>>8)*B4_IMAGE+rank*256+slot;
            uint4 x=powers[((2*f+1)*(bit&255))&511];
            uint2 choice=uint2(product(x.x,key[k],p.x), product(x.z,key[k+B4_SLOTS],p.y));
            value=simd_shuffle(choice,ushort(idx&31));
        } else {
            uint base=info.x>>8, end=(info.x+info.y-1)>>8;
            uint k=min(base+lane,end)*B4_IMAGE+rank*256+slot;
            ushort ring=ushort((idx>>8)&31);
            uint2 a=simd_shuffle(key[k],ring), b=simd_shuffle(key[k+B4_SLOTS],ring);
            uint2 lo=simd_shuffle(low.xz,ushort(idx&31));
            uint4 hi=simd_shuffle(high,ushort((idx>>5)&7));
            value=uint2(product(product(lo.x,hi.xy,p.x),a,p.x),
                        product(product(lo.y,hi.zw,p.y),b,p.y));
        }
        sum+=idx<8192 ? value:uint2(0);
        sum=min(sum,sum-p);
    }
    if (col<s.cols) {
        uint off=col*B4_IMAGE+rank*512+f;
        if (s.active) {
            sum+=uint2(cm[off],cm[off+256]);
            sum=min(sum,sum-p);
        }
        cm[off]=sum.x;
        cm[off+256]=sum.y;
    }
}

// For D = J+ XOR J-, popcount((W XOR J-) & D) - popcount(J- & D)
// counts the positive matches minus the negative matches. The second
// term is a public per-row bias, including when the two masks overlap.
kernel void bin1_packed(constant Shape& s [[buffer(0)]],device const uint* w [[buffer(1)]],
        device const uint* masks [[buffer(2)]],device int* y [[buffer(3)]],
        constant uint* bias [[buffer(4)]],
        uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint row=pos.y*4, col=pos.x*8;
    uint first=col/s.capacity*s.capacity, n=min(s.capacity,s.cols-first);
    uint4 acc[4][2]={};
    for(uint k=lane;k<s.stride;k+=32) {
        uint4 x[2];
        #pragma unroll
        for(uint j=0;j<8;++j) x[j/4][j%4]=w[min(col+j,s.cols-1)*s.stride+k];
        #pragma unroll
        for(uint i=0;i<4;++i) {
            uint a=masks[(row+i)*s.stride+k], b=masks[(row+i+REPLAY_ROWS)*s.stride+k];
            #pragma unroll
            for(uint j=0;j<2;++j)
                acc[i][j]+=popcount((x[j]^b)&a);
        }
    }
    #pragma unroll
    for(uint i=0;i<4;++i) {
        #pragma unroll
        for(uint j=0;j<2;++j) {
            int4 value=int4(simd_sum(acc[i][j]))-int(bias[row+i]);
            if (!lane) for(uint l=0;l<4 && col+4*j+l<s.cols;++l)
                y[first*REPLAY_ROWS+(row+i)*n+(col-first)+4*j+l]=value[l];
        }
    }
}

inline int signed_dot(uint x,constant uint* planes) {
    int sum=0;
    #pragma unroll
    for(uint j=0;j<8;++j)
        sum+=int(popcount(x&planes[j]))*(j==7 ? -128:int(1u<<j));
    return sum;
}

// The entire group must participate in the transpose, including tail lanes.
kernel void fold_packed(constant Shape& s [[buffer(0)]],device const uint* w [[buffer(1)]],
        constant uint* alpha [[buffer(2)]],device int* z [[buffer(3)]],
        uint2 pos [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint word=pos.x, first=pos.y*s.capacity, n=min(s.capacity,s.cols-first);
    int sum=0;
    for(uint col=0;col<n;col+=32) {
        uint x=col+lane<n ? w[(first+col+lane)*s.stride+word]:0;
        if (s.skip_zeros && !simd_any(x!=0)) continue;
        x=transpose32(x,lane);
        if (!s.skip_zeros || x) sum+=signed_dot(x,alpha+pos.y*32+col/4);
    }
    z[(pos.y*s.stride+word)*32+lane]=sum;
}

// Four columns share the same sign and masks. All panels use the same logical
// column. The physical row pitch excludes the tensor's structural zeros.
kernel void standalone_project(constant uint* dims [[buffer(0)]],
        device const uint* w [[buffer(1)]], device const int* s1 [[buffer(2)]],
        device const int* s2 [[buffer(3)]], device const uint2* masks [[buffer(4)]],
        device int* y [[buffer(5)]], uint2 pos [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    uint k=dims[0], pitch=dims[1], panels=dims[2], pad=dims[3];
    uint l1=dims[4], l2=dims[5], l3=dims[6], r=pos.y;
    uint m2=(1u<<l2)-1, m3=(1u<<l3)-1;
    uint col=4*pos.x;
    int4 sum=0;
    for(uint p=0;p<panels;++p) {
        for(uint j=lane;j<pitch;j+=32) {
            uint idx=dims[7]+p*pad+j;
            int sign=s1[(r<<l1)+(idx>>(l2+l3))]*s2[(r<<l2)+((idx>>l3)&m2)];
            if (sign) {
                uint4 v;
                #pragma unroll
                for(uint c=0;c<4;c++)
                    v[c]=w[(p*k+min(k-1,col+c))*pitch+j];
                uint2 m=masks[(r<<l3)+(idx&m3)];
                sum+=sign*(int4(popcount(v&m.x))-int4(popcount(v&m.y)));
            }
        }
    }
    int4 total=simd_sum(sum);
    if(!lane) for(uint c=0;c<4 && col+c<k;c++) y[(col+c)*BIN1_R+r]=total[c];
}

// Transpose once per 32 columns and reuse the word across all challenges.
kernel void standalone_fold(constant uint* dims [[buffer(0)]],
        device const uint* w [[buffer(1)]],constant uint* alpha [[buffer(2)]],
        device short2* z [[buffer(3)]],device atomic_uint* bad [[buffer(4)]],
        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint k=dims[0], stride=dims[1], width=dims[2], wire=pos.x*32+lane;
    int2 sums[FOLD_TAU/2]={};
    for(uint a=0;a<k;a+=32) {
        uint x=a+lane<k ? w[(pos.y*k+a+lane)*stride+pos.x]:0;
        if (dims[3] && !simd_any(x!=0)) continue;
        x=transpose32(x,lane);
        if (dims[3] && !x) continue;
        #pragma unroll
        for(uint t=0;t<FOLD_TAU/2;++t) {
            constant uint* planes=alpha+(a/32*FOLD_TAU+2*t)*8;
            sums[t]+=int2(signed_dot(x,planes),signed_dot(x,planes+8));
        }
    }
    uint overflow=0;
    if (wire<width) {
        #pragma unroll
        for(uint t=0;t<FOLD_TAU/2;++t) {
            // For k <= 128, 127*k <= 16256 fits the single signed digit.
            if (k>128) overflow|=uint(any(uint2(sums[t]+32768)>65535u));
            z[(pos.y*width+wire)*(FOLD_TAU/2)+t]=short2(sums[t]);
        }
    }
    if (simd_any(overflow!=0) && !lane) atomic_store_explicit(bad,1u,memory_order_relaxed);
}
