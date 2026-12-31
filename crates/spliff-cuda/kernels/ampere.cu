// Device code only. Each warp owns 32 instances. Packed matrices consist of
// 32-column slabs, with four adjacent words per column in each 128-bit tile.
using U = unsigned;
using L = unsigned long long;
#define D __device__ __forceinline__
constexpr U FULL = ~0u;
#ifndef B4_RANK
#define B4_RANK 6 // Standalone nvcc. Cargo supplies the core parameter.
#endif
static_assert(B4_RANK == 6, "update the PTX entry point when changing the B4 layout");
constexpr U B4_IMAGE = 512 * B4_RANK;
constexpr U TAU = 18;
#ifdef SPLIFF_PTX_ABI_SYMBOL
extern "C" __global__ void SPLIFF_PTX_ABI_SYMBOL() {}
#endif
D U maj(U a, U b, U c) {
    U r;
    asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
D U xor3(U a, U b, U c) {
    U r;
    asm("lop3.b32 %0,%1,%2,%3,0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
D U choose(U a, U b, U c) {
    U r;
    asm("lop3.b32 %0,%1,%2,%3,0xca;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
D U transpose32(U x) {
    U lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 1; j <= 16; j *= 2) {
        U v = __shfl_xor_sync(FULL, x, j);
        U m = FULL / ((1u << j) + 1);
        x = lane & j ? choose(m, v >> j, x) : choose(m, x, v << j);
    }
    return x;
}
D U index32(U col, U w, U stride) {
    return (col >> 5) * (stride * 32) + (w >> 2) * 128 + (col & 31) * 4 + (w & 3);
}

D U source(const U *w,const U *cache,U id) {
    return id<8192 ? cache[id] : w[id-8192];
}
D void write_plane(U *w,U *cache,U id,U x) {
    // Wire zero is immutable. Its id marks a shared-only CSA temporary.
    if (id&524287) w[id&524287]=x;
    if (id>>19) cache[id>>19]=x;
}

// One independent slab per CTA. Each lane evaluates a whole 32-way gate.
// A layer can contain thousands of gates. The host allocates shared
// slots only for values read by later layers.
extern "C" __global__ void trace_bitslice_32_csa(
    const U *hints, const U *plan, U *W, U *V, L *live,
    U rows, U pack, U wires, U words, U vwords, U groups,
    U pairs, U pair_offset, U hint_stride, U *invalid, const U *checks, U check_count,
    U packed_stride) {
    U tid=threadIdx.x, slab=blockIdx.x, sub=blockIdx.y;
    U *w=W+slab*words*32+sub*wires;
    U *v=V+slab*vwords*32+sub*pairs;
    if (!slab && !sub && tid<(words+511)/512)
        live[tid]=reinterpret_cast<const L *>(plan)[tid];
    __shared__ U cache[8192];
    U row=(32*slab+(tid&31))*pack+sub;
    U mask=__ballot_sync(FULL,row<rows);
    U count=sub+1==pack ? words*32-sub*wires : wires;
    for (U i=tid;i<count;i+=blockDim.x) w[i]=i==1 ? mask : 0;
    if (!tid) cache[1]=mask;
    __syncthreads();
    // Contiguous hint rows need no schedule interpreter. The selector,
    // affine-pair and Gram checks below still see the same bit planes.
    if (packed_stride) {
        for (U j=tid/32; 32*j+2<wires; j+=blockDim.x/32) {
            U x = row<rows ? hints[row*packed_stride+j] : 0;
            U bit = 2+32*j+(tid&31);
            U plane = transpose32(x);
            if (bit<wires) w[bit]=plane;
        }
        __syncthreads();
        groups=0;
    }
    const U *op=plan+64;
    for (U g=0;g<groups;++g) {
        U n=op[0];
        for (U i=tid;i<n;i+=blockDim.x) {
            const U *r=op+1+10*i;
            U dst=r[1], x=0;
            if (r[0]==0) {
                const U *h=hints+r[2]*hint_stride;
                if (pack==1) {
                    if (slab<hint_stride) x=h[slab];
                } else {
                    for (U j=0;j<32;++j) {
                        U k=(32*slab+j)*pack+sub;
                        if (k<rows) x |= ((h[k/32]>>(k&31))&1)<<j;
                    }
                }
                x&=mask;
            } else if (r[0]==5) {
                U a=source(w,cache,r[3]), b=source(w,cache,r[4]), c=source(w,cache,r[5]);
                U d=source(w,cache,r[6]), e=source(w,cache,r[7]), f=source(w,cache,r[8]);
                U y=maj(a,b,c), z=maj(d,e,f);
                U t=maj(xor3(a,b,c),xor3(d,e,f),source(w,cache,r[9]));
                x=xor3(y,z,t);
                write_plane(w,cache,r[2],maj(y,z,t));
            } else {
                U a=source(w,cache,r[2]);
                if (r[0]==3) x=mask^a;
                else {
                    U b=source(w,cache,r[3]);
                    x=r[0]==1 ? (a&b) : r[0]==2 ? (a^b) : maj(a,b,source(w,cache,r[4]));
                }
            }
            write_plane(w,cache,dst,x);
        }
        __syncthreads();
        op+=1+10*n;
    }
    // Check 32 rows together before the bit planes are transposed. Every
    // live row must select exactly one bit, all within the allowed window.
    for (U i=tid/32;i<check_count;i+=blockDim.x/32) {
        const U *desc=checks+3*i;
        U lane=tid&31,seen=0,bad=0;
        for (U j=lane;j<desc[1];j+=32) {
            U x=w[desc[0]+j];
            bad|=x&(j<desc[2] ? seen:FULL);
            seen|=x;
        }
        // Merge disjoint parts of the interval. A row present in both
        // halves has selected at least two bits, even across ring boundaries.
#pragma unroll
        for (U delta=16;delta;delta>>=1) {
            U other=__shfl_down_sync(FULL,seen,delta);
            bad|=__shfl_down_sync(FULL,bad,delta)|(seen&other);
            seen|=other;
        }
        if (!lane) atomicOr(invalid,bad|(seen^mask));
    }
    count=sub+1==pack ? vwords*32-sub*pairs : pairs;
    for (U i=tid;i<count;i+=blockDim.x) {
        U x=0;
        if (i<pairs) {
            const U *uv=plan+pair_offset+2*i;
            U a=uv[0],b=uv[1];
            if (a>>31) {
                const U *terms=plan+pair_offset+2*pairs+(a&0x7fffffffu);
                for (U bit=0;bit<32;++bit) {
                    int value=0;
                    for (U j=0;j<b;++j) {
                        U t=terms[j];
                        value+=(int(t)>>24)*int((w[t&0xffffffu]>>bit)&1);
                    }
                    if (U(value)>1) atomicOr(invalid,1u);
                    x|=(U(value)&1)<<bit;
                }
            } else if (a>>30) x=w[a&0x3fffffffu]^w[b];
            else x=w[a]&w[b];
        }
        v[i]=x;
    }
}

// Each warp reads its entire tile before any lane overwrites it. For
// host traces, write directly to the column-major readback buffer.
extern "C" __global__ __launch_bounds__(1024)
void pack_columns(U *planes,U tiles,uint4 *linear,U words) {
    U tile=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if (tile>=tiles) return;
    U *w=planes+128*tile;
    uint4 t;
    t.x=transpose32(w[lane]);
    t.y=transpose32(w[lane+32]);
    t.z=transpose32(w[lane+64]);
    t.w=transpose32(w[lane+96]);
    if (linear) {
        U pitch=words/4, col=(tile/pitch)*32+lane;
        linear[col*pitch+tile%pitch]=t;
    } else {
        __syncwarp();
        reinterpret_cast<uint4 *>(w)[lane]=t;
    }
}

D void bmma(int *c, U a, U b) {
    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                 "{%0,%1},{%2},{%3},{%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}

// Four warps cover one 32 x 32 tile. J has independent positive and
// negative planes, in row order. G is stored as an upper packed triangle.
// blockIdx.z selects a panel within a contiguous multi-panel batch.
extern "C" __global__ void bmma_gram_and_bin1(
    const U *W, const U *V, const U *J, int *G, int *Y,
    U columns, U words, U vwords, U projections, U physical) {
    U panel = blockIdx.z;
    W += L(panel) * columns * words;
    V += L(panel) * columns * vwords;
    G += L(panel) * (columns * (columns + 1) / 2);
    Y += L(panel) * projections * columns;
    U warp = threadIdx.x / 32, lane = threadIdx.x & 31, t = lane & 3;
    U col = blockIdx.x * 32 + 16 * (warp & 1);
    U row = blockIdx.y * 32 + 16 * (warp >> 1);
    bool gram = row < columns;
    if (gram && row > col) return;
    if (!gram) row -= columns;
    if (!gram && row >= projections) return;
    U depth = gram ? vwords+physical*words : words;
    int acc[2][2][2] = {};
    for (U w = 0; w < depth; w += 4) {
        U a[2], b[2], neg[2];
#pragma unroll
        for (int i=0;i<2;++i) {
            U r = row + 8*i + lane/4, c = col + 8*i + lane/4;
            bool virt=gram && w<vwords;
            const U *src=virt ? V:W;
            U offset=(gram && !virt ? w-vwords:w)+t, pitch=virt?vwords:words;
            b[i] = src[index32(c,offset,pitch)];
            if (gram) a[i] = src[index32(r,offset,pitch)];
            else {
                a[i] = J[r*depth+w+t];
                neg[i] = J[(r+projections)*depth+w+t];
            }
        }
#pragma unroll
        for (int i=0;i<2;++i) {
#pragma unroll
            for (int j=0;j<2;++j) {
                int *p = acc[i][j];
                bmma(p,a[i],b[j]);
                if (!gram) {
                    p[0] = -p[0]; p[1] = -p[1];
                    bmma(p,neg[i],b[j]);
                    p[0] = -p[0]; p[1] = -p[1];
                }
            }
        }
    }
#pragma unroll
    for (int i=0;i<2;++i)
#pragma unroll
        for (int j=0;j<2;++j)
#pragma unroll
            for (int k=0;k<2;++k) {
                U r = row + 8*i + lane/4, c = col + 8*j + 2*t + k;
                if (gram) {
                    if (r <= c) G[c*(c+1)/2+r] = acc[i][j][k];
                } else Y[r*columns+c] = acc[i][j][k];
            }
}

// One warp owns 32 Z coordinates. Alpha is supplied in signed byte planes.
// Transpose in registers, then dot with eight popcounts per 32 columns.
extern "C" __global__ void fold_int8_popc(const U *W, const U *alpha, int *Z,
                                         U words, U columns, int beta, U sparse) {
    U lane = threadIdx.x & 31;
    U w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= words) return;
    int z = 0;
    for (U j=0;j<columns;j+=32) {
        U bits = W[index32(j+lane,w,words)];
        if (sparse && __all_sync(FULL,bits==0)) continue;
        bits = transpose32(bits);
        U a = alpha[(j/32)*8+(lane&7)];
#pragma unroll
        for (int k=0;k<8;++k) {
            U m = __shfl_sync(FULL,a,k);
            z += __popc(bits & m) * (k == 7 ? -128 : 1<<k);
        }
    }
    Z[32*w+lane] += z * beta;
}

constexpr U P1 = 2013265921, P2 = 2130706433;
static_assert(P1<=P2 && P2<(1u<<31), "Shoup range");
static_assert(L(P2-1) <= (L(-1)-(P2-1))/4/(P2-1), "four-product accumulator overflow");
static_assert(L(2*131072+1)*P2 < (1ull<<63), "biased fold overflow");
// floor(2^64 / p) = floor((2^64 - 1) / p) for these odd primes.
// For every u64 v, q is the exact quotient or one low. The difference
// v - q*p is therefore in [0,2p), so only its low word is needed.
D U residue(L v,U p,L reciprocal) {
    U q=U(__umul64hi(v,reciprocal));
    U r=U(v)-q*p;
    return min(r,r-p);
}

// Each lane starts with x[lane+32*i] for i=0..7. The two nibbles
// select partial 8-point transforms by register shuffle only. Exchange
// one register bit with a lane bit at each subsequent level so that
// both butterfly outputs use the same Shoup product.
D U canon(U x,U p) { return min(x,x-p); }
D void binary_ntt(U byte,const U *table,U p,U *out) {
    U lane=threadIdx.x&31;
    U x[8];
#pragma unroll
    for (U j=0;j<8;++j) {
        U t=table[32*j+lane];
        x[j]=__shfl_sync(FULL,t,byte&15)+__shfl_sync(FULL,t,16+(byte>>4));
    }
#pragma unroll
    for (U stage=0;stage<5;++stage) {
        U delta=16>>stage;
        bool odd=lane&delta;
#pragma unroll
        for (U j=0;j<4;++j) {
            U v=__shfl_xor_sync(FULL,odd ? x[j]:x[j+4],delta);
            U a=canon(odd ? v:x[j],p), b=odd ? x[j+4]:v;
            U off=32*(8+8*stage+2*j)+lane;
            // Both inputs are below 2p. Shoup accepts b < 2^32 and
            // returns a value below 2p. Delay normalizing the outputs.
            U y=canon(b*table[off]-__umulhi(b,table[off+32])*p,p);
            x[j]=a+y;
            x[j+4]=a+p-y;
        }
    }
#pragma unroll
    for (U j=0;j<8;++j) out[j*32+lane]=canon(x[j],p);
}

// Four columns x four rings x two primes. Both primes share the input
// tile. In the product each thread owns one slot and one parity of the ranks of one
// prime. Reuse each key load across all columns and each NTT across ranks.
extern "C" __global__ __launch_bounds__(1024)
void b4_commit_tiled_r6(const U *__restrict__ W,const U *__restrict__ live,const U *table,
                     const uint4 *__restrict__ key,U *cm,U *partial,U rings,U cols,U sparse) {
    U tid=threadIdx.x, lane=tid&31, warp=tid/32;
    U first=blockIdx.x*4, slot=tid&255, prime=tid/512, parity=(tid>>8)&1;
    U p=prime ? P2:P1;
    L recip=prime ? L(-1)/P2:L(-1)/P1;
    __shared__ uint4 input[32][2][4];
    __shared__ U roots[2*48*32];
    __shared__ U tile[2][4][4][256];
#pragma unroll
    for (U i=0;i<3;++i) roots[tid+i*1024]=table[tid+i*1024];
    U acc[B4_RANK/2][4]={};
    // Divide consecutive eight-tile groups between the blocks on y.
    if (blockIdx.y) cm=partial;
    for (U group=32*blockIdx.y;group<rings;group+=32*gridDim.y) {
        U mask=live[group/32];
        if (!mask) continue;
        U nonzero=0;
        if (tid<256) {
            U c=tid&3,h=(tid>>2)&1,ring=group+tid/8;
            uint4 w={};
            if (first+c<cols && ring<rings && (mask&(1u<<(ring&31)))) {
                U off=index32(first+c,ring*8+h*4,rings*8);
                w=*reinterpret_cast<const uint4 *>(W+off);
            }
            input[tid/8][h][c]=w;
            nonzero=w.x|w.y|w.z|w.w;
        }
        // The vote doubles as the input fence. Non-loaders vote zero.
        if (sparse) {
            if (__syncthreads_and(nonzero==0)) continue;
        } else __syncthreads();
        for (U base=group;base<min(group+32,rings);base+=4) {
            if (!(mask & (15u<<(base&31)))) continue;
            U r=(warp>>2)&3,c=warp&3;
            U bits=0;
#pragma unroll
            for (U i=0;i<8;++i) {
                U word=reinterpret_cast<const U *>(&input[(base&31)+r][i/4][c])[i%4];
                bits|=((word>>lane)&1)<<i;
            }
            binary_ntt(bits,roots+prime*48*32,p,tile[prime][r][c]);
            __syncthreads();
            const uint4 *k=key+(base/4)*B4_IMAGE+parity*512+prime*256+slot;
            // Even including a previously reduced residue, four products fit:
            // 4*(p-1)^2 + (p-1) < 4*p^2 < 2^64. Round the last group up
            // with zero NTTs. Keys are allocated in full blocks of 256 rings.
#pragma unroll
            for (U a=0;a<B4_RANK/2;++a) {
                uint4 kv=k[1024*a];
                L sum[4];
#pragma unroll
                for (U i=0;i<4;++i) sum[i]=acc[a][i];
#pragma unroll
                for (U j=0;j<4;++j) {
                    U v=j==0 ? kv.x : j==1 ? kv.y : j==2 ? kv.z : kv.w;
#pragma unroll
                    for (U i=0;i<4;++i) sum[i]+=L(v)*tile[prime][j][i][slot];
                }
#pragma unroll
                for (U i=0;i<4;++i) acc[a][i]=residue(sum[i],p,recip);
            }
            __syncthreads();
        }
    }
    // The three register bits hold frequency bits 0, 1, 7. Bits 2..6
    // are reverse5(lane). The host packs the key in this same order.
    U logical=((slot>>5)&3)+(slot&128)+4*(__brev(lane)>>27);
#pragma unroll
    for (U i=0;i<4;++i) if (first+i<cols) {
#pragma unroll
        for (U a=0;a<B4_RANK/2;++a)
            cm[(first+i)*B4_IMAGE+(2*a+parity)*512+prime*256+logical]=acc[a][i];
    }
}

// Four ring evaluations transposed into the four byte-plane fragments
// consumed by IMMA. Each prmt selects bytes from two 32-bit inputs.
D uint4 limbs(U a,U b,U c,U d) {
    U ab0=__byte_perm(a,b,0x5140), ab1=__byte_perm(a,b,0x7362);
    U cd0=__byte_perm(c,d,0x5140), cd1=__byte_perm(c,d,0x7362);
    return make_uint4(__byte_perm(ab0,cd0,0x5410),__byte_perm(ab0,cd0,0x7632),
                      __byte_perm(ab1,cd1,0x5410),__byte_perm(ab1,cd1,0x7632));
}

// One block transposes eight columns x four rings. Each warp runs one
// full NTT, then writes a natural-frequency slab for the next kernel.
// All shapes round the last ring group to 32 and the column count to 16.
extern "C" __global__ __launch_bounds__(1024)
void b4_ntt_bytes(const U *__restrict__ W,const U *live,const U *table,
                  uint4 *__restrict__ bytes,U rings,U first,U cols,U width) {
    U tid=threadIdx.x,lane=tid&31,warp=tid/32;
    U prime=blockIdx.z, r=blockIdx.y*4+(warp&3),col=blockIdx.x*8+warp/4;
    U mask=live[r/32];
    __shared__ U tile[32][257];
    U bits=0;
    if (first+col<cols && r<rings && (mask&(1u<<(r&31)))) {
#pragma unroll
        for (U j=0;j<8;++j)
            bits|=((W[index32(first+col,8*r+j,rings*8)]>>lane)&1)<<j;
    }
    binary_ntt(bits,table+prime*1536,prime ? P2:P1,tile[warp]);
    __syncthreads();
#pragma unroll
    for (U i=0;i<2;++i) {
        U c=tid&7, slot=tid/8+128*i;
        U f=((slot>>5)&3)+(slot&128)+4*(__brev(slot)>>27);
        uint4 v=limbs(tile[4*c][slot],tile[4*c+1][slot],tile[4*c+2][slot],tile[4*c+3][slot]);
        bytes[((prime*256+f)*gridDim.y+blockIdx.y)*width+blockIdx.x*8+c]=v;
    }
}

D void imma(U *c,U a0,U a1,U a2,U a3,U b0,U b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
D U limb(uint4 v,U j) { return j==0 ? v.x : j==1 ? v.y : j==2 ? v.z : v.w; }

// Cargo supplies the planner's limits. Keep standalone nvcc builds usable.
#ifndef SPLIFF_MAX_WIDTH
#define SPLIFF_MAX_WIDTH 524288
#endif
#ifndef SPLIFF_KEY_BITS
#define SPLIFF_KEY_BITS (32 * 32768)
#endif
static_assert(4ull * ((SPLIFF_MAX_WIDTH + 255) / 256) * 255 * 255 < (1ull << 29),
              "panel exceeds the IMMA diagonal bound");
static_assert(4ull * ((SPLIFF_KEY_BITS + 255) / 256) * 255 * 255 < (1ull << 30),
              "stacked key exceeds the IMMA diagonal bound");

// At most 4*4096*255^2 < 2^30 per diagonal. Carry the low part into
// the next 32-bit word. Fold with 2^32 and 2^64 modulo p before one
// reciprocal reduction. The high part fits in 46 bits, sum below 2^61.
template<U p>
D U combine(const U d[7][4],U i) {
    L lo=d[0][i]+(L(d[1][i])<<8)+(L(d[2][i])<<16)+(L(d[3][i])<<24);
    L hi=(lo>>32)+d[4][i]+(L(d[5][i])<<8)+(L(d[6][i])<<16);
    constexpr L r32=(1ull<<32)%p, r64=r32*r32%p;
    return residue(U(lo)+U(hi)*r32+(hi>>32)*r64,p,L(-1)/p);
}

// Each frequency has its own (16 columns x rings) by (rings x 8 ranks)
// product. Eight warps cover consecutive frequencies. A register holds
// four consecutive K bytes. Registers 1 and 3 of A select rows 8..15.
extern "C" __global__ void b4_commit_imma(const uint4 *__restrict__ bytes,
        const uint4 *__restrict__ key,U *cm,U groups,U width,U cols) {
    U tid=threadIdx.x,lane=tid&31,warp=tid/32,t=lane&3,row=lane/4;
    U f=blockIdx.y*8+warp,prime=blockIdx.z,plane=prime*256+f;
    U col=blockIdx.x*16+row;
    U d[7][4]={};
    for (U g=0;g<groups;++g) {
        const uint4 *a=bytes+((plane*groups+g)*8+t)*width+col;
        // Keys grow by whole blocks of 256 rings.
        const uint4 *b=key+(g/8)*262144+((plane*64+(g&7)*8+t)*8+row);
        uint4 a0=a[0],a1=a[8],a2=a[4*width],a3=a[4*width+8];
        uint4 b0=b[0],b1=b[32];
#pragma unroll
        for (U x=0;x<4;++x)
#pragma unroll
            for (U y=0;y<4;++y)
                imma(d[x+y],limb(a0,x),limb(a1,x),limb(a2,x),limb(a3,x),
                     limb(b0,y),limb(b1,y));
    }
    __shared__ U out[8][129];
#pragma unroll
    for (U i=0;i<4;++i) {
        U rank=2*t+(i&1), c=row+8*(i>>1);
        out[warp][8*c+rank]=prime ? combine<P2>(d,i):combine<P1>(d,i);
    }
    __syncthreads();
#pragma unroll
    for (U j=0;j<4;++j) {
        U pair=tid/8+32*j, c=blockIdx.x*16+pair/8, rank=pair&7;
        if (c<cols && rank<B4_RANK)
            cm[c*B4_IMAGE+rank*512+prime*256+blockIdx.y*8+(tid&7)]=out[tid&7][pair];
    }
}

// Decode packed pointers once per panel. Keep W intact for Bin1 and the
// signed fold. The metadata and all addresses are public. The low bit
// of every wire is packed in the same panel order as the dense NTT.
extern "C" __global__ void b4_hot_prepare(const U *W,const U *plan,U *dense,
        unsigned short *indices,U words,U cols,U count,U wide) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    U padded=(cols+31)&~31u;
    if (i<words*padded) {
        U word=((i%(words*32))/128)*4+(i&3);
        dense[i]=W[i]&~plan[word];
    }
    // OneHotPlan limits each descriptor to 32 rings. A wide descriptor
    // takes at most eight loads per lane, including unaligned endpoints.
    bool cooperative=i<32*wide*cols;
    U task=cooperative ? i/32:i-31*wide*cols;
    if (task>=cols*count) return;
    U chunk=task/cols,col=task%cols;
    const U *desc=plan+words+2*chunk;
    U base=desc[0],shift=base&31,end=shift+desc[1];
    U lane=cooperative ? i&31:0, hit=0;
    for (U j=lane*32;j<end;j+=cooperative ? 1024:32) {
        U x=W[index32(col,(base+j)/32,words)];
        if (!j) x&=FULL<<shift;
        if (end-j<32) x&=FULL>>(32-(end-j));
        if (x) hit=j+__ffs(x)-shift;
    }
    if (cooperative) hit=__reduce_or_sync(FULL,hit);
    // A logical selector split over descriptors has empty pieces.
    if (!lane) indices[task]=hit ? hit-1:8192;
}

// Read one public key candidate in the layout chosen at load_key.
D U column_key(const U *key,U ring,U rank,U plane,U tensor) {
    U f=plane&255,prime=plane>>8;
    if (tensor) {
        U off=(ring/256)*262144+(plane*64+(ring&255)/4)*8+rank;
        uint4 k=reinterpret_cast<const uint4 *>(key)[off];
        U shift=8*(ring&3);
        return ((k.x>>shift)&255)|(((k.y>>shift)&255)<<8)|
               (((k.z>>shift)&255)<<16)|((k.w>>shift)<<24);
    }
    U slot=(f&3)*32+(f&128)+(__brev(f>>2)>>27);
    return key[(ring/4)*4*B4_IMAGE+rank*2048+prime*1024+slot*4+(ring&3)];
}
D U apply_power(U x,uint2 power,U p) {
    return canon(x*power.x-__umulhi(x,power.y)*p,p);
}

// One warp holds the public column choices for 32 witness columns.
// A large pointer gathers the ring and two factors of the monomial
// separately. Each selected column contributes one modular addition.
extern "C" __global__ void b4_hot_gather(const U *key,const U *desc,
        const unsigned short *indices,U *cm,U count,U cols,U tensor) {
    U lane=threadIdx.x&31,col=32*blockIdx.y+lane;
    U slot=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    U rank=slot/512,plane=slot&511,prime=plane>>8;
    U p=prime ? P2:P1,odd=2*(plane&255)+1;
    const uint2 *powers=reinterpret_cast<const uint2 *>(desc+2*count)+prime;
    uint2 low=powers[2*((odd*lane)&511)];
    uint2 high=powers[2*((odd*32*lane)&511)];
    U sum=col<cols ? cm[col*B4_IMAGE+slot]:0;
    for (U i=0;i<count;++i) {
        U base=desc[2*i],n=desc[2*i+1];
        U idx=indices[i*cols+min(col,cols-1)],value;
        if (n<=32) {
            U bit=base+min(lane,n-1);
            U k=column_key(key,bit/256,rank,plane,tensor);
            U choice=apply_power(k,powers[2*((odd*(bit&255))&511)],p);
            value=__shfl_sync(FULL,choice,idx&31);
        } else {
            U bit=base+(idx&8191),first=base/256,last=(base+n-1)/256;
            U k=column_key(key,min(first+lane,last),rank,plane,tensor);
            k=__shfl_sync(FULL,k,(bit/256-first)&31);
            uint2 lo={__shfl_sync(FULL,low.x,bit&31),__shfl_sync(FULL,low.y,bit&31)};
            uint2 hi={__shfl_sync(FULL,high.x,(bit>>5)&7),__shfl_sync(FULL,high.y,(bit>>5)&7)};
            value=apply_power(apply_power(k,lo,p),hi,p);
        }
        sum=canon(sum+(idx<8192 ? value:0),p);
    }
    if(col<cols) cm[col*B4_IMAGE+slot]=sum;
}

// Canonical serialization for the streaming panel digest. The commitments
// already occupy the middle of this buffer in natural slot order.
extern "C" __global__ void collect_panel(U *buf, const U *partial, const U *G, const U *Y,
    U cols, U stride, U index, U rows, U projections) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!i) { buf[0]=index; buf[1]=0; buf[2]=rows; buf[3]=0; }
    U *cm=buf+4;
    if (partial && i<B4_IMAGE*cols) cm[i]=canon(cm[i]+partial[i],i&256 ? P2:P1);
    if (i<(cols+projections)*cols) {
        U r=i/cols,c=i%cols;
        U hi=max(r,c),lo=min(r,c);
        cm[B4_IMAGE*cols+i]=r<cols ? G[hi*(hi+1)/2+lo] : Y[(r-cols)*stride+c];
    }
}

extern "C" __global__ void fold_commitments(const U *cm, U *acc, const signed char *alpha, int beta, U cols) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<B4_IMAGE) {
        U p=i&256 ? P2:P1;
        long long sum=acc[i];
        for (U c=0;c<cols;++c)
            sum+=static_cast<long long>(alpha[c])*beta*cm[c*B4_IMAGE+i];
        acc[i]=residue(sum+131072ll*p,p,i&256 ? L(-1)/P2:L(-1)/P1);
    }
}

constexpr L MOD=(1ull<<60)-399;
constexpr L RADIX64=16*399;
static_assert(RADIX64==6384 && L(-1)%MOD+1==RADIX64, "PM60 limb reduction");
D L add60(L x, L y) { L z=x+y; return z>=MOD ? z-MOD : z; }

// Keyed BLAKE3 over one canonical little-endian panel. One thread owns
// one independent chunk or one parent. The panel roots are chained later.
D U ror(U a, U n) { return __funnelshift_r(a,a,n); }
D void mix(U &a,U &b,U &c,U &d,U x,U y) {
    a+=b+x; d=ror(d^a,16); c+=d; b=ror(b^c,12);
    a+=b+y; d=ror(d^a,8);  c+=d; b=ror(b^c,7);
}
D void compress(U *cv,U *m,L index,U len,U flags,U *hi=nullptr) {
    U v[16]={cv[0],cv[1],cv[2],cv[3],cv[4],cv[5],cv[6],cv[7],
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,U(index),U(index>>32),len,flags};
#pragma unroll
    for (U r=0;r<7;++r) {
#pragma unroll
        for (U i=0;i<4;++i)
            mix(v[i],v[i+4],v[i+8],v[i+12],m[2*i],m[2*i+1]);
#pragma unroll
        for (U i=0;i<4;++i)
            mix(v[i],v[4+(i+1)%4],v[8+(i+2)%4],v[12+(i+3)%4],m[8+2*i],m[9+2*i]);
        U next[16]={m[2],m[6],m[3],m[10],m[7],m[0],m[4],m[13],
                    m[1],m[11],m[12],m[5],m[9],m[14],m[15],m[8]};
#pragma unroll
        for (U i=0;i<16;++i) m[i]=next[i];
    }
#pragma unroll
    for (U i=0;i<8;++i) {
        if (hi) hi[i]=v[i+8]^cv[i];
        cv[i]=v[i]^v[i+8];
    }
}
// Four adjacent lanes copy a whole 64-byte block. Pad rows to keep
// readers of consecutive chunks on different banks. The final vector
// is zero-filled by cp.async, including when the lane has no input.
D void stage_blocks(const U *input,U words,U k,uint4 tile[32][5]) {
    U lane=threadIdx.x;
#pragma unroll
    for (U g=0;g<32;g+=8) {
        U row=g+lane/4, col=lane&3;
        U off=(32*blockIdx.x+row)*256+k+4*col;
        U size=4*min(4u,words-min(words,off));
        U dst=U(__cvta_generic_to_shared(&tile[row][col]));
        const U *src=input+(off<words ? off : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst),"l"(src),"r"(size) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Each thread compresses its own chunk while the warp fetches the next block.
extern "C" __global__ void panel_chunks(const U *key,const U *input,U *out,U words) {
    U lane=threadIdx.x, j=blockIdx.x*32+lane;
    __shared__ uint4 tile[32][5];
    stage_blocks(input,words,0,tile);
    U cv[8];
#pragma unroll
    for (U i=0;i<8;++i) cv[i]=key[i];
    U n=256*j<words ? min(256u,words-256*j) : 0;
    for (U k=0;k<256;k+=16) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        U m[16];
#pragma unroll
        for (U i=0;i<4;++i) {
            uint4 v=tile[lane][i];
            m[4*i]=v.x; m[4*i+1]=v.y; m[4*i+2]=v.z; m[4*i+3]=v.w;
        }
        __syncwarp();
        if (k<240) stage_blocks(input,words,k+16,tile);
        if (k<n)
            compress(cv,m,j,min(16u,n-k)*4,16 | (k==0 ? 1:0) | (k+16>=n ? 2:0));
    }
    if (!n) return;
#pragma unroll
    for (U i=0;i<8;++i) out[8*j+i]=cv[i];
}
// A large level uses one thread per parent. Once the remaining level
// fits in one block, finish it here. Leave two children for the panel XOF.
extern "C" __global__ void panel_parents(const U *key,const U *input,U *out,U nodes) {
    U j=blockIdx.x*blockDim.x+threadIdx.x;
    __shared__ U buf[128][8];
    bool initial=true;
    for (;;) {
        U cv[8];
        if (2*j<nodes) {
            const U *left=initial ? input+16*j : buf[2*j];
            if (2*j+1<nodes) {
                U m[16];
#pragma unroll
                for (U i=0;i<8;++i) {
                    m[i]=left[i];
                    m[i+8]=initial ? input[16*j+8+i] : buf[2*j+1][i];
                    cv[i]=key[i];
                }
                compress(cv,m,0,64,16 | 4);
            } else {
#pragma unroll
                for (U i=0;i<8;++i) cv[i]=left[i];
            }
        }
        nodes=(nodes+1)/2;
        if (gridDim.x>1 || nodes==2) {
            if (j<nodes) {
#pragma unroll
                for (U i=0;i<8;++i) out[8*j+i]=cv[i];
            }
            return;
        }
        // Finish all reads before compacting the next level in place.
        __syncthreads();
        if (j<nodes) {
#pragma unroll
            for (U i=0;i<8;++i) buf[j][i]=cv[i];
        }
        __syncthreads();
        initial=false;
    }
}
// Root XOF of the panel transcript. Preserve rejection order, with no
// forced zeros or modulo bias. Unused columns have zero challenge.
extern "C" __global__ void panel_challenge(const U *key,const U *children,
    signed char *alpha,U *planes,U cols,U stride,U *digest,U chain) {
    U lane=threadIdx.x;
    __shared__ U block[32][16];
    __shared__ U used;
    if (!lane) used=0;
    __syncwarp();
    for (L base=0;used<cols;base+=32) {
        U m[16],cv[8],hi[8];
#pragma unroll
        for (int i=0;i<16;++i) m[i]=children[i];
#pragma unroll
        for (int i=0;i<8;++i) cv[i]=key[i];
        compress(cv,m,base+lane,64,16|4|8,hi);
#pragma unroll
        for (int i=0;i<8;++i) {
            block[lane][i]=cv[i];
            block[lane][i+8]=hi[i];
        }
        if (!lane && !base) {
            // The panel root is the first 32 XOF bytes. One keyed
            // 64-byte compression chains it to the preceding root.
            if (chain) {
                for (U i=0;i<8;++i) {m[i]=digest[i];m[8+i]=cv[i];cv[i]=key[i];}
                compress(cv,m,0,64,16|1|2|8);
            }
            for (U i=0;i<8;++i) digest[i]=cv[i];
        }
        __syncwarp();
        for (U j=0;j<2048 && used<cols;j+=32) {
            U x=reinterpret_cast<unsigned char *>(block)[j+lane];
            U good=__ballot_sync(FULL,x<255);
            U k=used+__popc(good & ((1u<<lane)-1));
            if (x<255 && k<cols) alpha[k]=int(x)-127;
            __syncwarp();
            if (!lane) used+=__popc(good);
            __syncwarp();
        }
    }
    for (U j=0;j<stride;j+=32) {
        int a=j+lane<cols ? alpha[j+lane] : 0;
#pragma unroll
        for (int k=0;k<8;++k) {
            U m=__ballot_sync(FULL,(a>>k)&1);
            if (lane==0) planes[j/4+k]=m;
        }
    }
}
// Standalone SPLF60 uses K consecutive logical rows per panel.
// The original trace already emits zeros for inactive rows and wire tails.
extern "C" __global__ void splf_rows(const U *src, L *dst, U stride, U wr, U n) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    U offset=index32(i/wr,2*(i%wr),stride);
    dst[i]=L(src[offset]) | (L(src[offset+1])<<32);
}

// Gather [panel, a, word] into the same 32-column slabs as pack_columns.
// Each panel gets its own 256-bit padding, including absent tail panels.
extern "C" __global__ void splf_stack(const U *src,U *dst,U wr,U k,U np,U pack,U first,U words) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=words) return;
    U pitch=((wr+3)/4)*8;
    U chunk=i/128, col=first+32*(chunk/(pitch*pack/4))+(i/4)%32;
    U word=(chunk%(pitch*pack/4))*4+i%4;
    U p=(col/k)*pack+word/pitch, j=word%pitch;
    dst[i]=(p<np && j<2*wr) ? src[(p*k+col%k)*2*wr+j] : 0;
}

// Link descriptors address only a few clock, endpoint and delta words.
extern "C" __global__ void splf_links(const L *src,const U *indices,L *dst,
                                     U stride,U selected,U first,U count) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) {
        U j=first+i;
        dst[i]=src[(j/selected)*stride+indices[j%selected]];
    }
}

// Use the trace's virtual (AND, XOR, affine) coordinates. On a partial
// table every panel also contributes the complements of physical bits.
// Permuting the same V coordinates in every column preserves the Gram.
extern "C" __global__ void splf_gram_u64(const U *w,const U *v,L *g,
    U k,U stride,U vs,U wires,U partial) {
    // One warp owns a full 16 x 16 tile. Reuse each load in two
    // 8 x 8 products and accumulate the full dot before the panel add.
    U warp=threadIdx.x/32,lane=threadIdx.x%32,sub=lane%4;
    U a=blockIdx.x*32+16*(warp&1), b=blockIdx.y*32+16*(warp>>1);
    if (b>a) return;
    U row=blockIdx.z*k+lane/4;
    int sum[2][2][2]={};
    U ar[2],br[2];
#pragma unroll
    for (U i=0;i<2;++i) {
        ar[i]=0u-((w[index32(row+a+8*i,0,stride)]>>1)&1);
        br[i]=0u-((w[index32(row+b+8*i,0,stride)]>>1)&1);
    }
    for (U j=sub;j<stride+vs;j+=4) {
        bool virt=j>=stride;
        U off=virt ? j-stride:j, pitch=virt ? vs:stride;
        const U *src=virt ? v:w;
        U x[2],y[2];
#pragma unroll
        for (U i=0;i<2;++i) {
            x[i]=src[index32(row+a+8*i,off,pitch)];
            y[i]=src[index32(row+b+8*i,off,pitch)];
        }
        U valid=j<wires/32 ? FULL : j==wires/32 ? (1u<<(wires%32))-1 : 0;
#pragma unroll
        for (U i=0;i<2;++i)
#pragma unroll
            for (U q=0;q<2;++q) {
                bmma(sum[i][q],x[i],y[q]);
                if (partial && !virt)
                    bmma(sum[i][q],x[i]^(ar[i]&valid),y[q]^(br[q]&valid));
            }
    }
#pragma unroll
    for (U i=0;i<2;++i)
#pragma unroll
        for (U q=0;q<2;++q)
#pragma unroll
            for (U d=0;d<2;++d) {
                U r=a+8*i+lane/4, c=b+8*q+2*sub+d;
                if (c<=r) atomicAdd(g+r*(r+1)/2+c,L(sum[i][q][d]));
            }
}

D L splf_reduce(L x) {
    L t=(x&((1ull<<60)-1))+(x>>60)*399;
    return t>=MOD ? t-MOD : t;
}

// One warp holds both halves of the key in registers. Rotating by b+32
// sends (l,h) to (-h,l) in X^64+1. Witness bits only mask summands.
D void dense_product(const L *q,L bits,U lane,L &lo,L &hi) {
    L a=q[lane],b=q[lane+32];
#pragma unroll 4
    for (U j=0;j<32;++j) {
        U src=(lane-j)&31;
        L x=__shfl_sync(FULL,a,src),y=__shfl_sync(FULL,b,src);
        L l=lane<j ? MOD-y:x, h=lane<j ? x:y;
        L m=0ull-((bits>>j)&1), n=0ull-((bits>>(32+j))&1);
        lo+=(l&m)+((MOD-h)&n);
        hi+=(h&m)+(l&n);
        // At most eight terms plus a reduced residue, below 9*2^60.
        if ((j&3)==3) { lo=splf_reduce(lo); hi=splf_reduce(hi); }
    }
}

// 16 rows x 64 output coefficients, two coefficients per lane. Only
// structural mode uses a shared table indexed by witness nibbles.
extern "C" __global__ __launch_bounds__(512)
void splf_commit(const L *w,const L *key,L *out,U wr,U k,U np,U pack,U first,U count,U sb,U rank,U dense) {
    __shared__ L tab[16][64];
    rank+=blockIdx.y;
    out+=blockIdx.y*count*64;
    U tid=threadIdx.x, lane=tid%32, row=16*blockIdx.x+tid/32;
    U u=first+row, base=(u/k)*pack, a=u%k;
    L lo=0,hi=0;
    U cols=min(512u,wr*pack-512*sb);
    for (U c=0;c<cols;++c) {
        U global=sb*512+c, p=base+global/wr;
        L bits=0;
        if (row<count && p<np) bits=w[(p*k+a)*wr+global%wr];
        const L *q=key+(rank*512+c)*64;
        if (dense) {
            dense_product(q,bits,lane,lo,hi);
            continue;
        }
        // All 16 warps share tab. This vote also fences the previous
        // column's readers before any lane overwrites their entries.
        if (__syncthreads_and(bits == 0)) continue;
        U i=tid%64, m=tid/64;
        L x=0;
#pragma unroll
        for (U b=0;b<3;++b) {
            L y=q[(i-b)&63];
            if (i<b) y=MOD-y;
            if ((m>>b)&1) x+=y;
        }
        L top=q[(i-3)&63];
        if (i<3) top=MOD-top;
        tab[m][i]=splf_reduce(x);
        tab[m+8][i]=splf_reduce(x+top);
        __syncthreads();
        // A single zero row can omit the arithmetic but must rejoin the vote.
        if (bits != 0) {
#pragma unroll
            for (U g=0;g<16;++g) {
                U nib=U(bits>>(4*g))&15;
                L l=tab[nib][(lane-4*g)&63], h=tab[nib][(lane+32-4*g)&63];
                lo+=lane<4*g ? MOD-l:l;
                hi+=lane+32<4*g ? MOD-h:h;
                if (g%8==7) { lo=splf_reduce(lo); hi=splf_reduce(hi); }
            }
        }
    }
    if (row<count) { out[row*64+lane]=lo; out[row*64+lane+32]=hi; }
}

// Split a signed dot at bit 60. Arithmetic shift supplies the signed
// carry and adding MOD keeps the input of splf_reduce nonnegative.
D L signed_dot60(long long lo,long long hi) {
    long long x=lo+((hi&0xfffffffll)<<32)+(hi>>28)*399;
    return splf_reduce(L(x)+MOD);
}

// One warp per signed ring. Each lane reads two adjacent i16s and
// contracts all four E4 limbs. The weights are laid out [limb][coeff].
// For each half, 64 * 2^15 * 2^32 < 2^54, including all shuffle sums.
extern "C" __global__ void splf_contract_w0(const short2 *digits,const ulonglong2 *weights,
                                         L *out,U n,U sparse) {
    U tid=blockIdx.x*blockDim.x+threadIdx.x, ring=tid/32, lane=tid&31;
    if (ring>=n) return;
    short2 v=digits[tid];
    if (sparse && __all_sync(FULL,(v.x|v.y)==0)) {
        if (lane<4) out[4*ring+lane]=0;
        return;
    }
#pragma unroll
    for (U i=0;i<4;++i) {
        ulonglong2 pair=weights[i*32+lane];
        L a=pair.x,b=pair.y;
        long long lo=(long long)v.x*U(a)+(long long)v.y*U(b);
        long long hi=(long long)v.x*U(a>>32)+(long long)v.y*U(b>>32);
#pragma unroll
        for (U delta=16;delta;delta>>=1) {
            lo+=__shfl_down_sync(FULL,lo,delta);
            hi+=__shfl_down_sync(FULL,hi,delta);
        }
        if (lane==0) out[4*ring+i]=signed_dot60(lo,hi);
    }
}

// x is a global *word* index. The two high axes can cross panel and
// table boundaries, so do the addressing in 64 bits. At most 4 GiB
// across K >= 32 rows bounds every signed partial sum by 2^30.
extern "C" __global__ void splf_project(const L *w,const signed char *s1,
    const signed char *s2,const L *masks,int *out,
    U wr,U k,U np,L table,U pitch,U l1,U l2,U l3,U sparse) {
    // Reuse the witness word, quotient and tensor coordinates across
    // four projection rows. The 768-row axis is divisible by four.
    constexpr U R=4;
    U a=blockIdx.x,base=R*blockIdx.y,tid=threadIdx.x;
    int sums[R]={};
    for (U i=tid;i<np*wr;i+=blockDim.x) {
        U p=i/wr, c=i%wr;
        L v=w[(p*k+a)*wr+c];
        if (sparse && !v) continue;
        L x=table+(L(p)<<pitch)+c;
        U mid=U(x>>l3)&((1u<<l2)-1), hi=U(x>>(l3+l2));
        U b=U(x)&((1u<<l3)-1);
#pragma unroll
        for (U j=0;j<R;j++) {
            U r=base+j;
            int s=int(s1[(r<<l1)+hi])*int(s2[(r<<l2)+mid]);
            U index=2*((r<<l3)+b);
            int d=__popcll(v&masks[index])-__popcll(v&masks[index+1]);
            sums[j]+=d*s;
        }
    }
    __shared__ int partial[R][8];
#pragma unroll
    for (U j=0;j<R;j++) {
        int sum=__reduce_add_sync(FULL,sums[j]);
        if (!(tid&31)) partial[j][tid/32]=sum;
    }
    __syncthreads();
    if (tid<R) {
        int total=0;
#pragma unroll
        for (U i=0;i<8;++i) total+=partial[tid][i];
        U i=a*(R*gridDim.y)+base+tid;
        out[i]=table ? out[i]+total : total;
    }
}

// Each warp transposes 32x32 bits once for all 18 signed challenge
// columns. Alpha's high bit has weight -128.
extern "C" __global__ void splf_z(const U *w,const U *alpha,short2 *out,
    U wr,U wires,U k,U first,U count,U *invalid,U sparse) {
    U lane=threadIdx.x&31;
    U tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    U words=(wires+31)/32,p=tile/words,word=tile%words;
    if (p>=count) return;
    int z[TAU]={};
    for (U a=0;a<k;a+=32) {
        U v=w[(((first+p)*k+a+lane)*wr)*2+word];
        // A partial final CTA can have inactive warps. The transpose
        // and its zero test share exactly the same 32 lanes.
        if (sparse && __all_sync(FULL,v==0)) continue;
        v=transpose32(v);
#pragma unroll
        for (U j=0;j<TAU;++j) {
            const U *mask=alpha+((a/32)*TAU+j)*8;
#pragma unroll
            for (U b=0;b<8;++b)
                z[j]+=__popc(v&mask[b])*(b==7 ? -128 : 1<<b);
        }
    }
    U wire=32*word+lane;
    if (wire<wires) {
        // K <= 128 gives |Z| <= 16256, one centered 15-bit digit.
        if (invalid) {
            bool overflow=false;
#pragma unroll
            for (U j=0;j<TAU;++j) overflow|=z[j]<-32768 || z[j]>32767;
            if (overflow) atomicOr(invalid,1u);
        }
#pragma unroll
        for (U j=0;j<TAU;j+=2)
            out[(p*wires+wire)*(TAU/2)+j/2]=make_short2(short(z[j]),short(z[j+1]));
    }
}

#include "quotient.cuh"
#include "dense.cuh"
#include "moe.cuh"
#include "qwen4.cuh"
#include "radix4.cuh"

// Bit-reversed roots and floor(2^64 * root / MOD), as in Twiddle60.
// The approximate quotient is at most one low, so the low limb alone
// gives the residue in [0,2P), even for a lazy input.
namespace tree {
struct Root {
    L w, quotient;
    D L mul(L x) const { return x*w-__umul64hi(x,quotient)*MOD; }
};

// One warp produces two adjacent slots. Lane i and i+16 initially
// evaluate the same split at X^16 = v (v^2 = u, v^3 = w).
struct Split {
    L u,v,w;
    Root twist, four, two, one;
    D Split(const Root *roots,U t) {
        U pair=t/32;
        u=pair<2 ? roots[1].w : MOD-roots[1].w;
        v=roots[2+pair/2].w;
        w=roots[3-pair/2].w;
        if (pair&1) { v=MOD-v; w=MOD-w; }
        twist=roots[4+pair];
        four=roots[(t&15)/8];
        two=roots[(t&15)/4];
        one=roots[(t&15)/2];
    }

    template<bool Small>
    D L first(int a,int b,int c,int d) const {
        if (Small) {
            // Each product has magnitude < 2P. Unsigned wrapping adds
            // the bias to the signed sum, leaving the result below 14P.
            return 7*MOD+L(a)+L(b)*v+L(c)*u+L(d)*w;
        }
        // C/Z and the general byte interface accept full signed limbs.
        // Three 32-by-16 products per half fit in a signed 64-bit sum.
        long long lo=a+(long long)b*U(v)+(long long)c*U(u)+(long long)d*U(w);
        long long hi=(long long)b*U(v>>32)+(long long)c*U(u>>32)+(long long)d*U(w>>32);
        return signed_dot60(lo,hi);
    }

    // Use two shuffles so both outputs read the same input pair.
    // Each stage adds less than 2P to the upper bound.
    D L butterfly(L x,U bit,Root root) const {
        U lane=threadIdx.x&31;
        L a=__shfl_sync(FULL,x,lane&~bit);
        L b=root.mul(__shfl_sync(FULL,x,lane|bit));
        return a+((lane&bit) ? 2*MOD-b : b);
    }

    D L finish(L x) const {
        U lane=threadIdx.x&31;
        L a=__shfl_sync(FULL,x,lane&7);
        L b=twist.mul(__shfl_sync(FULL,x,(lane&7)+8));
        // The third negacyclic split produces degree-seven slots.
        // The width-eight cyclic butterfly against zero simply copies
        // each slot into both halves of its 16-point transform.
        x=splf_reduce(a+((lane&16) ? 2*MOD-b : b));
        x=butterfly(x,4,four);
        x=butterfly(x,2,two);
        x=butterfly(x,1,one);
        return splf_reduce(x);
    }
};

// Accumulate x*y directly into four 32-bit limbs. The first carry
// chain adds the low-low and high-high products at offsets 0 and 64.
// Each cross product starts at bit 32 and carries into the top limb.
// A split contains at most 256 terms below 2^120, so no top carry.
struct Dot {
    U a,b,c,d;
    D void mac(L x,L y) {
        U l=U(x), h=U(x>>32), m=U(y), n=U(y>>32);
        asm("mad.lo.cc.u32  %0,%4,%6,%0;\n\t"
            "madc.hi.cc.u32 %1,%4,%6,%1;\n\t"
            "madc.lo.cc.u32 %2,%5,%7,%2;\n\t"
            "madc.hi.u32    %3,%5,%7,%3;\n\t"
            "mad.lo.cc.u32  %1,%5,%6,%1;\n\t"
            "madc.hi.cc.u32 %2,%5,%6,%2;\n\t"
            "addc.u32       %3,%3,0;\n\t"
            "mad.lo.cc.u32  %1,%4,%7,%1;\n\t"
            "madc.hi.cc.u32 %2,%4,%7,%2;\n\t"
            "addc.u32       %3,%3,0;"
            : "+r"(a),"+r"(b),"+r"(c),"+r"(d)
            : "r"(l),"r"(h),"r"(m),"r"(n));
    }
    D L reduce() const {
        return radix4::Wide{a+(L(b)<<32),c+(L(d)<<32)}.reduce();
    }
};

// Grid x varies the logical block first so adjacent CTAs reuse the
// same key columns. Each thread keeps one frequency and all 12 rank
// accumulators in registers. Only reduced dot products leave the CTA.
template<bool Small>
D void contract(const void *digits,const L *key,L *out,U rings,U width,U stride,
                const U *ids,U sparse,U shorts) {
    U t=threadIdx.x, i=t&15, block=blockIdx.x;
    U base=(ids ? ids[block] : block)*width;
    U count=min(width,rings-base);
    U step=width/gridDim.y, first=blockIdx.y*step;
    const Split split(reinterpret_cast<const Root *>(key+12*stride*128),t);
    Dot sums[12]={};
#pragma unroll 1
    for (U j=first;j<min(first+step,count);j++) {
        L offset=L(base+j)*64+i;
        int a,b,c,d;
        if (Small && !ids) {
            const auto *p=static_cast<const unsigned char *>(digits)+offset/4;
            U shift=2*(i&3);
            a=int((p[0]>>shift)&3)-2;
            b=int((p[4]>>shift)&3)-2;
            c=int((p[8]>>shift)&3)-2;
            d=int((p[12]>>shift)&3)-2;
        } else if (!Small && shorts) {
            const auto *p=static_cast<const short *>(digits)+offset;
            a=p[0]; b=p[16]; c=p[32]; d=p[48];
        } else {
            const auto *p=static_cast<const signed char *>(digits)+offset;
            a=p[0]; b=p[16]; c=p[32]; d=p[48];
        }
        // Each warp covers all 64 coefficients. Only literal zero can
        // skip the dot. The biased encoding of logical zero is nonzero.
        if (sparse && __all_sync(FULL,(a|b|c|d)==0)) continue;
        L x=split.finish(split.first<Small>(a,b,c,d));
#pragma unroll
        for (U k=0;k<12;k++) sums[k].mac(x,key[(k*stride+j)*128+t]);
    }
#pragma unroll
    for (U k=0;k<12;k++)
        out[(((block*gridDim.y+blockIdx.y)*12+k)*128)+t]=sums[k].reduce();
}
} // namespace tree

extern "C" __global__ void splf_tree(const void *digits,const L *key,L *out,
                                     U rings,U sparse,U shorts) {
    tree::contract<false>(digits,key,out,rings,2048,2048,nullptr,sparse,shorts);
}

extern "C" __global__ void digit_tree(const void *digits,const L *key,L *out,
                                      U rings,U width,U stride,const U *ids) {
    tree::contract<true>(digits,key,out,rings,width,stride,ids,1,0);
}

#include "digits.cuh"
#include "stage2.cuh"

#include "compact.cuh"
#include "srel.cuh"
