// Appended to libspliff's Metal 4 source. Each threadgroup projects one
// column with challenge coefficients E_i. Bit 32*i+j has weight 2^j E_i.
kernel void slot_eval_rows(device const uint *w [[buffer(0)]],
                           device const Ext61 *e [[buffer(1)]],
                           device Ext61 *out [[buffer(2)]], PARAM, IDS) {
    Ext61 z = {};
    for (uint i=t; i<cfg.x; i+=128) {
        ulong x=w[g.x*cfg.x+i];
        z=addf(z,Ext61{prod61(e[i].a,x),prod61(e[i].b,x),prod61(e[i].c,x)});
    }
    threadgroup Ext61 lanes[4];
    Ext61 sub={sum61(z.a),sum61(z.b),sum61(z.c)};
    if(simd_is_first()) lanes[t/32]=sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!t) out[g.x]=addf(addf(lanes[0],lanes[1]),addf(lanes[2],lanes[3]));
}

// Fractional-sum tree. A pair is (numerator, denominator). Keep denominators
// until the root, so the host can reject zero poles without inversions.
kernel void slot_fraction(device const Dual61 *in [[buffer(0)]],
                          device Dual61 *out [[buffer(1)]], PARAM,
                          uint j [[thread_position_in_grid]]) {
    if(j>=cfg.x)return;
    Dual61 a=in[2*j], b=in[2*j+1];
    out[j]={addf(mulf(a.x,b.y),mulf(a.y,b.x)),mulf(a.y,b.y)};
}

// Low word contains AND, OR, XOR and ADD mod 256. High word contains
// ADD carry, LT, SHL and SHR. This table is generated only once per process.
kernel void byte_table(device ulong *lut [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    ulong x = i >> 8, y = i & 255;
    lut[i] = (x & y) | ((x | y) << 8) | ((x ^ y) << 16) | ((x + y) << 24)
        | (ulong(x < y) << 33) | (ulong(uchar(x << (y & 7))) << 40) | ((x >> (y & 7)) << 48);
}

inline void fail_if(device atomic_uint *status, bool bad, uint bit) {
    if (bad) atomic_fetch_or_explicit(status, bit, memory_order_relaxed);
}
inline ulong lookup8(device const ulong *lut, device atomic_uint *counts, uint x, uint y, uint shard) {
    uint index = (x << 8) + y;
    atomic_fetch_add_explicit(counts + (index << 6) + shard, 1u, memory_order_relaxed);
    return lut[index];
}
inline uint get8(ulong x, uint k) { return uint(uchar(x >> (8*k))); }

// Addition and subtraction chain a carry or borrow from the preceding byte.
// Arithmetic right shift extends the input by a sign byte before routing.
inline ulong subword(device const ulong *lut, device atomic_uint *counts,
                      ulong x, ulong y, uint code, uint width, uint shard) {
    ulong out = 0;
    bool left = code == 6, shift = left || code == 7 || code == 12;
    uint bits = uint(y) & (8*width-1), whole = bits >> 3, part = bits & 7;
    uint fill = (code == 12 && get8(x,width-1) >= 128) ? 255 : 0;
    uint carry = 0;
    bool negate = code == 8; if (negate) { y = x; x = 0; code = 1; }
    for (uint i = 0; i < width; ++i) {
        uint z = 0;
        if (shift) {
            uint j = left ? i-whole : i+whole;
            uint k = left ? j-1 : j+1;
            uint a = j < width ? get8(x,j) : fill;
            uint b = k < width ? get8(x,k) : fill;
            ulong v = lookup8(lut,counts,a,part,shard | 32u);
            z = uint(v >> (left ? 40 : 48));
            if (part) {
                ulong w = lookup8(lut,counts,b,8-part,shard | 32u);
                z |= uint(w >> (left ? 48 : 40));
            }
        } else {
            uint a = get8(x,i), b = get8(y,i);
            if (code == 11) a = 0;
            ulong v = lookup8(lut,counts,a,b,shard);
            switch (code) {
            case 0:
                z = (uint(v >> 24) & 511) + carry;
                carry = z >> 8;
                break;
            case 1: {
                // a-b = 2*a - (a+b). A tie borrows only with incoming borrow.
                z = 2*a - (uint(v >> 24) & 511) - carry;
                carry = uint((v >> 33) & 1) | ((a == b) ? carry : 0u);
                break;
            }
            case 4: case 11: z = uint(v >> 8); break;
            case 5: z = uint(v); break;
            case 10: z = uint(v >> 16); break;
            }
        }
        out |= ulong(uchar(z)) << (8*i);
    }
    return width == 4 && !negate && code < 2 ? ulong(long(int(out))) : out;
}

// Check q*y + r at radix 65536 including the high half for division.
inline bool muldiv(ulong x, ulong y, ulong z, uint code, bool narrow, bool corrupt) {
    if (narrow) { x = uint(x); y = uint(y); }
    if (code != 2 && y == 0) return false;
    ulong q = code == 2 ? x : x/y, rem = code == 2 ? 0 : x%y;
    ulong c = 0, lo = 0;
    for (uint k=0;k<8;++k) {
        ulong sum = c + (k<4 ? ushort(rem >> (16*k)) : 0);
        for (uint j=0;j<4;++j)
            if (k>=j && k-j<4)
                sum += ulong(ushort(q >> (16*j))) * ushort(y >> (16*(k-j)));
        if (corrupt && k==0) sum ^= 1;
        if (k<4) lo |= ulong(ushort(sum)) << (16*k);
        else if (code!=2 && ushort(sum)) return false;
        c = sum >> 16;
    }
    if (code==2) return z == (narrow ? ulong(long(int(lo))) : lo);
    return c==0 && lo==x && rem<y && z==(code==3 ? q : rem);
}

kernel void slot_ops(device const ulong *rows [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
                     device const ulong *lut [[buffer(2)]], device atomic_uint *counts [[buffer(3)]],
                     PARAM, uint i [[thread_position_in_grid]]) {
    if (i>=cfg.x) return;
    ulong x=rows[4*i], y=rows[4*i+1], z=rows[4*i+2];
    uint op=uint(rows[4*i+3]), code=op>>4;
    bool narrow=(op&7)==4, shift=code==6 || code==7 || code==12;
    uint kind=shift ? 1 : ((code==2 || code==3 || code==9) ? 2 : (code==13 ? 3 : 0));
    uint mask = 1u<<kind;
    uint n=simd_sum(uint(kind==0)), ns=simd_sum(uint(kind==1));
    uint nm=simd_sum(uint(kind==2)), ne=simd_sum(uint(kind==3));
    if(simd_is_first()) {
        atomic_fetch_add_explicit(status+1,n,memory_order_relaxed);
        atomic_fetch_add_explicit(status+2,ns,memory_order_relaxed);
        atomic_fetch_add_explicit(status+3,nm,memory_order_relaxed);
        atomic_fetch_add_explicit(status+4,ne,memory_order_relaxed);
    }
    bool corrupt = (cfg.y & mask) != 0;
    bool ok;
    if (kind==2) ok=muldiv(x,y,z,code,narrow,corrupt);
    else if (kind==3) {
        ok=y==16 || y==32 || y==64;
        ulong v=0;
        for(uint j=0;ok && j<y/8;++j) v|=ulong(get8(x,(op&8)?uint(y/8)-1-j:j)) << (8*j);
        ok=ok && v==z;
    } else {
        ulong v=subword(lut,counts,x,y,code,narrow?4:8,i&31);
        ok=code<=12 && v==(z ^ ulong(corrupt));
    }
    fail_if(status,!ok,mask);
}

kernel void slot_steps(device const ulong2 *rows [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
                       PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    ulong word=rows[i].x, state=rows[i].y;
    uint op=uchar(word), pc=uint(state)&0x1fffff, next=uint(state>>21)&0x1fffff;
    uint meter=uint(state>>42)&0x1fffff;
    long off=short(word>>16), imm=int(word>>32);
    ulong decoded=ulong(op) | (word&0xff00ul) | (ulong(ushort(off))<<16) | (ulong(imm)<<32);
    if (i==0 && cfg.y==16) word^=1ul<<32;
    fail_if(status,decoded!=word,16);
    uint clk=i+cfg.z;
    uint after=clk+uint(i!=0 || cfg.y!=32);
    bool ok=after>clk && meter<0x1fffff;
    if (!(state>>63) && op!=0x85 && op!=0x8d && op!=0x95) {
        bool jump=(op&7)==5 || (op&7)==6;
        uint delta = op==0x18 ? 2 : (jump && (op==5 || next!=pc+1) ? 1+uint(off) : 1);
        ok = ok && next==pc+delta;
    }
    fail_if(status,!ok,32);
}

kernel void slot_memory(device const ulong2 *rows [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
                        PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x || !rows[i].x) return;
    ulong p=rows[i].x, addr=p&0xfffffffffful;
    long off=short(p>>40);
    ulong base=addr-ulong(off);
    uint region=uint(addr>>32), cls=uint(p>>56)&7;
    fail_if(status,base+ulong(off)!=addr || region>4 || (region<=1 && cls!=1),64);
}
kernel void slot_cpi(device const uchar *rows [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
                     PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    uint p=rows[i];
    if(i==0 && cfg.y==128) p=(p|8u)&~4u;
    fail_if(status,(p&8u && !(p&4u)) || (p&32u && !(p&16u)),128);
}

// Independently enumerate the request keys from the operand trace. This
// pass never calls subword() and never reads a table result.
kernel void slot_requests(device const ulong *rows [[buffer(0)]],
                          device atomic_uint *requests [[buffer(3)]],
                          PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    uint op=uint(rows[4*i+3]), code=op>>4;
    if(code==2 || code==3 || code==9 || code==13) return;
    ulong x=rows[4*i], y=rows[4*i+1];
    uint width=(op&7)==4?4:8;
    bool left=code==6, shift=left || code==7 || code==12;
    if(code==8) y=x;
    if(code==8 || code==11) x=0;
    uint bits=uint(y)%(width*8), whole=bits/8, r=bits%8;
    uint fill=code==12 && (x>>(width*8-1)&1)?255:0;
    for(uint k=0;k<width;++k) {
        uint a=get8(x,k), b=get8(y,k);
        if(shift) {
            int src=left?int(k)-int(whole):int(k+whole);
            a=uint(src)<width?get8(x,uint(src)):fill;
            b=r;
            if(r) {
                src+=left?-1:1;
                uint next=uint(src)<width?get8(x,uint(src)):fill;
                uint pair=256*next+8-r;
                atomic_fetch_add_explicit(requests+32*pair+(i&31),1u,memory_order_relaxed);
            }
        }
        atomic_fetch_add_explicit(requests+32*(256*a+b)+(i&31),1u,memory_order_relaxed);
    }
}

kernel void slot_counts(device const atomic_uint *counts [[buffer(0)]], device uint *out [[buffer(1)]],
                        device const atomic_uint *requests [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    uint a=0,b=0,c=0;
    for(uint j=0;j<32;++j) {
        c+=atomic_load_explicit(requests+32*i+j,memory_order_relaxed);
        a+=atomic_load_explicit(counts+64*i+j,memory_order_relaxed);
        b+=atomic_load_explicit(counts+64*i+32+j,memory_order_relaxed);
    }
    out[3*i]=a;
    out[3*i+1]=b;
    out[3*i+2]=c;
}

constant uint sha_k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
constant uchar schedule[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

inline uint rot_r(uint x, uint n) { return (x>>n)|(x<<(32-n)); }
kernel void slot_sha(device const uint *rows [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
                     PARAM, uint i [[thread_position_in_grid]]) {
    if (i>=cfg.x) return;
    device const uint *p=rows+32*i;
    uint w[16], s[8];
    for (uint j=0;j<8;j++) s[j]=p[j];
    for (uint j=0;j<16;j++) w[j]=p[j+8];
    for (uint j=0;j<64;j++) {
        uint a=s[0],b=s[1],c=s[2],e=s[4],f=s[5],g=s[6];
        if (j>=16) {
            uint x=w[(j+1)&15],y=w[(j+14)&15];
            w[j&15]+=w[(j+9)&15]+(rot_r(x,7)^rot_r(x,18)^(x>>3))+(rot_r(y,17)^rot_r(y,19)^(y>>10));
        }
        uint t1=s[7]+(rot_r(e,6)^rot_r(e,11)^rot_r(e,25))+((e&f)^(~e&g))+sha_k[j]+w[j&15];
        uint t2=(rot_r(a,2)^rot_r(a,13)^rot_r(a,22))+((a&b)^(a&c)^(b&c));
        for (uint k=7;k>0;k--) s[k]=s[k-1];
        s[4]+=t1;
        s[0]=t1+t2;
    }
    uint bad=0;
    for(uint k=0;k<8;k++) bad|=(p[k]+s[k])^p[k+24];
    fail_if(status,bad!=0,256);
}

inline void b3_g(thread uint &a, thread uint &b, thread uint &c, thread uint &d, uint x, uint y) {
    a+=b+x; d=rot_r(d^a,16); c+=d; b=rot_r(b^c,12);
    a+=b+y; d=rot_r(d^a,8); c+=d; b=rot_r(b^c,7);
}
kernel void slot_b3(device const uint *rows [[buffer(0)]],device atomic_uint *status [[buffer(1)]],
                    PARAM, uint i [[thread_position_in_grid]]) {
    if (i>=cfg.x) return;
    device const uint *p=rows+48*i;
    uint s[16],m[16];
    for(uint j=0;j<16;j++){s[j]=p[j];m[j]=p[j+16];}
    for(uint r=0;r<7;r++){
#pragma unroll
        for(uint k=0;k<8;k++){
            uint j=k&3,v=k/4;
            b3_g(s[j],s[4+((j+v)&3)],s[8+((j+2*v)&3)],s[12+((j+3*v)&3)],
                 m[schedule[r][2*k]],m[schedule[r][2*k+1]]);
        }
    }
    uint bad=0;
    for(uint j=0;j<16;j++) bad|=s[j]^p[j+32];
    fail_if(status,bad!=0,512);
}
kernel void slot_lt(device const ushort4 *rows [[buffer(0)]],device atomic_uint *status [[buffer(1)]],
                    PARAM, uint i [[thread_position_in_grid]]) {
    if (i>=cfg.x) return;
    fail_if(status,any(rows[4*i]-rows[4*i+1]+rows[4*i+2]!=rows[4*i+3]),1024);
}
kernel void slot_shred(device const uchar *rows [[buffer(0)]],device atomic_uint *status [[buffer(1)]],
                       PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    device const uchar *p=rows+81*i;
    uint bad=p[40]>1;
    for(uint k=0;k<40;k++) bad|=p[k]^p[41+((k+(p[40]?20:0))%40)];
    fail_if(status,bad!=0,2048);
}
kernel void slot_ed(device const ulong *rows [[buffer(0)]],device atomic_uint *status [[buffer(1)]],
                    PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    ulong x=rows[3*i], y=rows[3*i+1], prev=(x>>31)|(y<<33);
    ulong z=prev+(x&32767)*((x>>15)&32767)*((x&(1ul<<30))?19:1);
    fail_if(status,y>=128 || z>=(1ul<<40) || (z|(1ul<<40))!=rows[3*i+2],4096);
}

// Cubic GKR messages for eq(z,X) * (N_left D_right + N_right D_left
// + rho D_left D_right). Each group writes four coefficients.
inline Ext61 frac_gate(Dual61 a, Dual61 b, Ext61 r) {
    return addf(mulf(a.x,b.y),mulf(addf(b.x,mulf(r,b.y)),a.y));
}
inline Dual61 sub_dual(Dual61 a, Dual61 b) {return {subf(a.x,b.x),subf(a.y,b.y)};}
kernel void slot_cubic(device const Dual61 *f [[buffer(0)]],device const Ext61 *eq [[buffer(1)]],
                       device Ext61 *parts [[buffer(2)]], constant Ext61 &rho [[buffer(3)]], PARAM, IDS) {
    Ext61 z[4]={};
    for(uint i=512*g.x+t;i<min(cfg.x,512*g.x+512);i+=128) {
        Dual61 a=f[4*i], b=f[4*i+1], da=sub_dual(f[4*i+2],a), db=sub_dual(f[4*i+3],b);
        Ext61 u=frac_gate(a,b,rho), v=addf(frac_gate(da,b,rho),frac_gate(a,db,rho)), w=frac_gate(da,db,rho);
        Ext61 x=eq[2*i], dx=subf(eq[2*i+1],x);
        z[0]=addf(z[0],mulf(u,x));
        z[1]=addf(z[1],addf(mulf(v,x),mulf(u,dx)));
        z[2]=addf(z[2],addf(mulf(w,x),mulf(v,dx)));
        z[3]=addf(z[3],mulf(w,dx));
    }
    threadgroup Ext61 tmp[16];
    for(uint j=0;j<4;j++) {
        Ext61 s={sum61(z[j].a),sum61(z[j].b),sum61(z[j].c)};
        if(simd_is_first()) tmp[4*(t/32)+j]=s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<4) parts[4*g.x+t]=addf(addf(tmp[t],tmp[4+t]),addf(tmp[8+t],tmp[12+t]));
}

kernel void slot_gkr_fold(device const Dual61 *f [[buffer(0)]], device const Ext61 *eq [[buffer(1)]],
                          device Dual61 *out [[buffer(2)]], device Ext61 *weights [[buffer(3)]],
                          constant Ext61 &r [[buffer(4)]], PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    weights[i]=addf(eq[2*i],mulf(r,subf(eq[2*i+1],eq[2*i])));
    for(uint k=0;k<2;k++) {
        Dual61 a=f[4*i+k],d=sub_dual(f[4*i+k+2],a);
        out[2*i+k]={addf(a.x,mulf(r,d.x)),addf(a.y,mulf(r,d.y))};
    }
}

// Unkeyed BLAKE3 XOF on one fresh 32-byte seed. Use three independent
// 128-bit magnitude draws per block and separate bits for their signs.
constant uint iv_slot[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                          0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
kernel void slot_noise(constant uint *seed [[buffer(0)]],constant ulong2 *cdf [[buffer(1)]],
                       device char *out [[buffer(2)]],constant uint &cuts [[buffer(3)]],
                       PARAM,uint i [[thread_position_in_grid]]) {
    if (i*3>=cfg.x) return;
    uint s[16],m[16]={};
    for(uint j=0;j<8;j++){s[j]=iv_slot[j];m[j]=seed[j];}
    for(uint j=0;j<4;j++) s[j+8]=iv_slot[j];
    s[12]=i;s[13]=0;s[14]=32;s[15]=11;
    for(uint r=0;r<7;r++){
#pragma unroll
        for(uint k=0;k<8;k++){
            uint j=k&3,v=k/4;
            b3_g(s[j],s[4+((j+v)&3)],s[8+((j+2*v)&3)],s[12+((j+3*v)&3)],
                 m[schedule[r][2*k]],m[schedule[r][2*k+1]]);
        }
    }
    for(uint k=0;k<8;k++) {s[k]^=s[k+8];s[k+8]^=iv_slot[k];}
    int mag[3]={};
    for(uint j=0;j<cuts;j++){
        ulong2 c=cdf[j];
#pragma unroll
        for(uint k=0;k<3;k++) {
            ulong lo=ulong(s[4*k])|(ulong(s[4*k+1])<<32);
            ulong hi=ulong(s[4*k+2])|(ulong(s[4*k+3])<<32);
            mag[k]+=int((hi>c.y)|((hi==c.y)&(lo>=c.x)));
        }
    }
    for(uint k=0;k<3 && 3*i+k<cfg.x;k++)
        out[3*i+k]=char((s[12]&(1u<<k))?-mag[k]:mag[k]);
}

// A' r + e. Transform both secrets and coefficient-domain errors from
// the same signed draws in the two CRT primes.
kernel void slot_blind(device const char *noise [[buffer(0)]],device const uint2 *key [[buffer(1)]],
                       constant uint2 *tw [[buffer(2)]],device uint *c [[buffer(3)]], IDS) {
    uint prime=g.x&1, col=g.x>>1, p=prime==0?2147483137u:2147478017u;
    threadgroup uint z[21*256];
    for(uint k=t;k<21*256;k+=256) z[k]=red31(p+uint(int(noise[col*5376+k])),p);
    for(uint d=128;d;d>>=1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=t;k<21*128;k+=256) {
            uint l=k&127, b=l/d, index=(k/128)*256+2*d*b+(l%d);
            uint x=z[index], y=mulp31(z[index+d],tw[256*prime+128/d+b],p);
            z[index]=red31(x+y,p);
            z[index+d]=red31(x+p-y,p);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<7;k++) {
        uint j=k*256+t, idx=g.x*1792+j;
        uint sum=red31(c[idx]+z[3584+j],p);
        for(uint b=0;b<14;b++)
            sum=red31(sum+mulp31(z[b*256+t],key[(prime*14+b)*1792+j],p),p);
        c[idx]=sum;
    }
}

// Each side reads the actual committed bit layout. Reconstruct 32-bit
// signed linear combinations once for all three evaluation rows.
inline Ext61 slot_scale(Ext61 a,ulong x) {
    return {prod61(a.a,x),prod61(a.b,x),prod61(a.c,x)};
}
kernel void slot_folded_rows(device const int *folded [[buffer(0)]],
                             device const Ext61 *random_e [[buffer(1)]],
                             device const Ext61 *account_e [[buffer(2)]],
                             device const Ext61 *byte_e [[buffer(3)]],
                             device Ext61 *partial [[buffer(4)]], PARAM, IDS) {
    uint column=g.x%cfg.y;
    Ext61 z[3]={};
    for(uint i=(g.x/cfg.y)*128+t;i<cfg.x;i+=128*64) {
        long x=0;
        for(int bit=31;bit>=0;--bit)
            x=2*x+folded[(32*i+uint(bit))*cfg.y+column];
        ulong v=ulong(x)+(x<0?Q61:0ul);
        z[0]=addf(z[0],slot_scale(random_e[i],v));
        z[1]=addf(z[1],slot_scale(account_e[i],v));
        z[2]=addf(z[2],slot_scale(byte_e[i],v));
    }
    threadgroup Ext61 lanes[12];
    for(uint k=0;k<3;++k) {
        Ext61 sub={sum61(z[k].a),sum61(z[k].b),sum61(z[k].c)};
        if(simd_is_first()) lanes[4*k+t/32]=sub;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<3) {
        uint j=4*t;
        partial[3*g.x+t]=addf(addf(lanes[j],lanes[j+1]),addf(lanes[j+2],lanes[j+3]));
    }
}

// The carry polynomial is encoded in 46 little-endian 22-bit digits.
// Evaluate the four radix-2^16 inputs and the biased carry directly from W.
kernel void slot_mul384(device const ulong *w [[buffer(0)]],
                        constant Ext61 *powers [[buffer(1)]],
                        constant Ext61 *params [[buffer(2)]],
                        constant uint &pitch [[buffer(3)]],
                        device atomic_uint *bad [[buffer(4)]],
                        PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    device const ulong *row=w+(i%256)*pitch+(i/256)*40;
    Ext61 acc[4]={}, carry={};
    for(uint k=0;k<24;++k)
        for(uint d=0;d<4;++d)
            acc[d]=addf(acc[d],slot_scale(powers[k],ushort(row[6*d+k/4]>>(16*(k%4)))));
    for(uint k=0;k<46;++k) {
        uint pos=k*22, j=24+pos/64, b=pos%64;
        ulong digit=row[j]>>b;
        if(b>42) digit|=row[j+1]<<(64-b);
        carry=addf(carry,slot_scale(powers[k],digit&0x3ffffful));
    }
    carry=subf(carry,params[2]);
    Ext61 lhs=subf(subf(mulf(acc[0],acc[1]),mulf(acc[2],params[0])),acc[3]);
    Ext61 residual=subf(lhs,mulf(params[1],carry));
    fail_if(bad,(residual.a|residual.b|residual.c)!=0,1);
}

// Execute a verified topological cone plan per input. Pack the resulting
// witness and virtual wires into the same columns as the arithmetic tables.
kernel void slot_cone(device const ulong *rows [[buffer(0)]],
                      device const int *program [[buffer(1)]],
                      device atomic_uint *bad [[buffer(2)]],
                      constant uint *shape [[buffer(3)]],
                      device ulong *w [[buffer(4)]], device ulong *v [[buffer(5)]],
                      PARAM, uint i [[thread_position_in_grid]]) {
    if(i>=cfg.x) return;
    uint inputs=shape[0], ties=shape[1], n=shape[2], outputs=shape[3], steps=shape[4];
    uint base=2+inputs, stride=(n+63)/64;
    uint dst=(i%256)*shape[5]+shape[6]+(i/256)*stride;
    device const ulong *row=rows+i*9;
    uchar wire[2048];
    wire[0]=0; wire[1]=1;
    for(uint j=0;j<inputs;++j) wire[j+2]=uchar(row[j/64]>>(j%64))&1;
    for(uint j=0;j<ties;++j) wire[j+base]=wire[j+2];
    bool invalid=false;
    for(uint step=0;step<steps;++step) {
        device const int *op=program+21*step;
        int sum=0;
        for(int j=0;j<op[0];++j) sum+=int(wire[op[3+2*j]])*op[4+2*j];
        invalid |= uint(sum)>uint(op[2]?7:op[1]?3:1);
        if(op[1]) wire[op[1]]=uchar(sum>>1)&1;
        if(op[2]) wire[op[2]]=uchar(sum>>2)&1;
        wire[base+n+step]=uchar(sum)&1;
    }
    device const int *map=program+21*steps;
    for(uint j=0;j<outputs;++j)
        invalid|=wire[map[n+j]]!=((row[6+j/64]>>(j%64))&1);
    for(uint j=0;j<stride;++j) {
        ulong a=0,b=0;
        for(uint k=0;k<min(64u,n-64*j);++k) {
            a|=ulong(wire[base+64*j+k])<<k;
            b|=ulong(wire[map[64*j+k]])<<k;
        }
        w[dst+j]=a; v[dst+j]=b;
    }
    fail_if(bad,invalid,1);
}

// Exact quinary negacyclic reset of a 256-column binary matrix. Even in
// the worst case 64*256*2 fits in i32, so no radix decomposition is needed.
kernel void slot_reset(device const ulong *tile [[buffer(0)]],
                       device const ulong4 *planes [[buffer(1)]],
                       device int *dst [[buffer(2)]], PARAM, IDS) {
    uint i=g.x*128+t, k=i&63, ring=i/64;
    ulong mask=~0ul>>(63-k);
    int sum=0;
    // Planes are +1,-1,+2,-2. Negacyclic wrap interchanges the
    // positive/negative masks for the coefficients above k.
    for(uint j=0;j<cfg.y;j++) {
        ulong4 m=planes[j];
        m^=(m^m.yxwz)&~mask;
        uint2 bits=as_type<uint2>(tile[j*(cfg.x/64)+ring]);
        ulong v=rotate(as_type<ulong>(reverse_bits(bits.yx)),ulong((k+1)&63));
        uint4 n=popcount(uint4(m&v))+popcount(uint4((m&v)>>32));
        sum+=int(n.x)-int(n.y)+2*(int(n.z)-int(n.w));
    }
    dst[cfg.z+i]=sum;
}

// In each group, the lane index is the input word (mod 32). A column
// with an empty 128-bit slice contributes exactly zero, including bias.
kernel void slot_bin1(device const uint4 *w [[buffer(0)]],
                      device const uint4 *raw [[buffer(1)]],
                      device int *out [[buffer(2)]], IDS) {
    uint r=g.x*4+t/32, lane=t%32;
    int acc[4]={};
    for(uint i=lane; i<512; i+=32) {
        #pragma unroll
        for(uint j=0; j<4; j++) {
            uint4 v=w[(g.y*4+j)*512+i];
            if(!any(v!=0u)) continue;
            uint4 x=raw[r*1024+i], d=raw[r*1024+512+i];
            int4 s=int4(popcount(v&x))-int4(popcount(v&d));
            acc[j]+=s.x+s.y+s.z+s.w;
        }
    }
    for(uint j=0; j<4; j++) {
        int a=simd_sum(acc[j]);
        if(!lane) out[(g.y*4+j)*256+r]=a;
    }
}

kernel void slot_fold18(device const uint *w [[buffer(0)]],
                        device const short *lut [[buffer(1)]],
                        device int *dst [[buffer(2)]], PARAM,
                        uint row [[thread_position_in_grid]]) {
    int sums[18]={};
    for(uint group=0; group<32; group++) {
        uint ix=0;
        #pragma unroll
        for(uint i=0; i<8; ++i)
            ix|=((w[(group*8+i)*cfg.x+row/32]>>(row%32))&1u)<<i;
        if(!ix) continue;
        #pragma unroll
        for(uint h=0; h<18; ++h)
            sums[h]+=int(lut[(group*256+ix)*18+h]);
    }
    for(uint h=0; h<18; ++h) dst[row*18+h]=sums[h];
}

// Swizzle one ring per lane. Always overwrite the destination, including
// for zero rings, because this scratch buffer survives warm iterations.
kernel void slot_swizzle(device const uint *w [[buffer(0)]], device uint *wt [[buffer(1)]],
                         PARAM, IDS) {
    uint col=g.y*8+t/32, r=g.x*32+t%32;
    uint a[8], bits=0;
    for(uint j=0; j<8; ++j) {
        a[j]=w[(col*256+r)*8+j];
        bits|=a[j];
    }
    for(uint s=0; s<8; ++s) {
        uint x=0;
        if(bits) {
            for(uint j=0; j<8; ++j) x|=((a[j]>>s)&0x01010101u)<<j;
        }
        // Neighboring lanes in the commitment see the same bit plane.
        uint blocks=cfg.y/256;
        wt[(r*8+s)*cfg.y+(col%blocks)*256+col/blocks]=x;
    }
}

// Rank seven is fixed for the slot profile. Each of the 128 columns in
// the group reuses the same 16-ring tile of Shoup factors. One 4 KiB LUT
// serves the whole group across all 256 input rings.
kernel void slot_commit7(device const uint *wt [[buffer(0)]],
                         device const uint *key [[buffer(1)]],
                         device const uint *table [[buffer(2)]],
                         constant uint2 *tw [[buffer(3)]],
                         device uint *out [[buffer(4)]], PARAM, IDS) {
    constexpr uint tile = 16, rank = 7;
    uint prime = g.y, f = g.x % 32, col = (g.x / 32) * 128 + t;
    uint p = prime == 0 ? 2147483137u : 2147478017u;
    uint group = prime * 32 + f;
    threadgroup uint2 factors[tile*8*rank];
    threadgroup uint lut[1024];
    for (uint j=t; j<1024; j+=128) lut[j] = table[group*1024+j];
    uint acc[8][rank]={};
    for (uint b=0; b<256; b+=tile) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=t; k<tile*8*rank; k+=128) {
            uint s=key[(group*256+b)*8*rank+k];
            factors[k]=uint2(mulhi(s,p)+uint(s!=0),s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0; j<tile; j++) {
            uint v[8], ix[8], bits=0;
            #pragma unroll
            for(uint i=0; i<8; i++) {
                ix[i]=wt[((b+j)*8+i)*cfg.y+col];
                bits|=ix[i];
            }
            if(simd_all(bits==0)) continue;
            if(bits==0) continue;
            #pragma unroll
            for(uint i=0; i<8; i++) {
                uint q=ix[i];
                v[i]=red31(lut[q&255]+lut[256+((q>>8)&255)],p)
                    +red31(lut[512+((q>>16)&255)]+lut[768+(q>>24)],p);
            }
            #pragma unroll
            for(uint len=4; len; len>>=1) {
                #pragma unroll
                for(uint i=0; i<8; i+=2*len) {
                    uint2 z=tw[prime*256+(256+f*8+i)/(2*len)];
                    #pragma unroll
                    for(uint s=i; s<i+len; s++) {
                        uint x=red31(v[s],p), y=mulp31(v[s+len],z,p);
                        v[s]=x+y;
                        v[s+len]=x+p-y;
                    }
                }
            }
            #pragma unroll
            for(uint i=0; i<8; i++) {
                #pragma unroll
                for(uint h=0; h<rank; h++)
                    acc[i][h]=red31(acc[i][h]+mulp31(v[i],factors[(j*8+i)*rank+h],p),p);
            }
        }
    }
    for(uint i=0; i<8; i++)
        for(uint h=0; h<rank; h++)
            out[((col%256)*(cfg.y/256)+col/256)*3584+prime*1792+h*256+f*8+i]=acc[i][h];
}

// Reuse each signed contribution across all 18 folds. A mask is shared
// by the two CRT transforms. Each limb accumulator for C is bounded by
// 65535 * 127 * 256 < INT_MAX. Only the final reduction needs a long.
kernel void slot_fold_aux(device const char *noise [[buffer(0)]],
                          device const uint *c [[buffer(1)]],
                          device const char *alpha [[buffer(2)]],
                          device int *out [[buffer(3)]], PARAM, IDS) {
    uint block=g.x/35, ring=g.x%35;
    int lo[18]={}, hi[18]={};
    if(ring<21) {
        for(uint k=0;k<256;++k) {
            int x=noise[(k*cfg.x+block)*5376+ring*256+t];
            #pragma unroll
            for(uint j=0;j<18;++j)
                lo[j]+=x*int(alpha[k*18+j]);
        }
    } else {
        for(uint k=0;k<256;++k) {
            uint x=c[(k*cfg.x+block)*3584+(ring-21)*256+t];
            #pragma unroll
            for(uint j=0;j<18;++j) {
                int a=alpha[k*18+j];
                lo[j]+=int(x&65535)*a;
                hi[j]+=int(x>>16)*a;
            }
        }
        long p=ring<28?2147483137l:2147478017l;
        for(uint j=0;j<18;++j) {
            long x=(long(hi[j])*65536l+long(lo[j]))%p;
            lo[j]=int(x<0?x+p:x);
        }
    }
    for(uint j=0;j<18;++j)
        out[((block*18+j)*35+ring)*256+t]=lo[j];
}

// Z is signed, with the fold index contiguous. Fold each block's 14 secret
// and 7 error rings with the very same column challenges, then transform
// every ring of [Z, secret, error] into the selected CRT component.
kernel void slot_fold_ntt(device const int *z [[buffer(0)]],
                          device const int *aux [[buffer(1)]],
                          constant uint2 *tw [[buffer(3)]],
                          device uint *out [[buffer(4)]], PARAM, IDS) {
    uint fold=g.x/277, ring=g.x%277, block=(fold+cfg.w)/cfg.y, j=(fold+cfg.w)%cfg.y;
    uint prime=cfg.z, p=prime==0?2147483137u:2147478017u;
    int val=0;
    if(ring<256) val=z[((block*256+ring)*256+t)*cfg.y+j];
    else val=aux[((fold+cfg.w)*35+ring-256)*256+t];
    threadgroup uint a[256];
    a[t]=red31(p+uint(val),p);
    for(uint d=128;d;d>>=1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(t<128) {
            uint b=t/d, i=2*d*b+t%d;
            uint x=a[i], y=mulp31(a[i+d],tw[256*prime+128/d+b],p);
            a[i]=red31(x+y,p);
            a[i+d]=red31(x+p-y,p);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[g.x*256+t]=a[t];
}

// Check A Z + A' r + e = C alpha for all ranks, all frequencies, all
// blocks and all 18 folds. One group covers a complete polynomial.
kernel void slot_fold_check(device const uint *z [[buffer(0)]],
                            device const uint *key [[buffer(1)]],
                            device const uint2 *blind [[buffer(2)]],
                            device const uint *aux [[buffer(3)]],
                            device atomic_uint *bad [[buffer(5)]], PARAM, IDS) {
    uint fold=g.x/7, rank=g.x%7;
    uint prime=cfg.z, p=prime==0?2147483137u:2147478017u;
    uint row=rank*256+t, start=fold*277*256+t;
    uint left=z[start+(256+14+rank)*256];
    for(uint i=0;i<256;i++) {
        uint s=key[((prime*32+t/8)*256+i)*56+(t%8)*7+rank];
        left=red31(left+mulp31(z[start+256*i],uint2(mulhi(s,p)+uint(s!=0),s),p),p);
    }
    for(uint i=0;i<14;i++)
        left=red31(left+mulp31(z[start+256*(256+i)],blind[(prime*14+i)*1792+row],p),p);
    uint right=aux[((fold+cfg.w)*35+21+prime*7)*256+row];
    fail_if(bad,right!=left,1);
}

// Split x at bit 31 and y at bit 30. The high product wraps with
// 2^61 = 1. The cross term is < 2^64 and this lazy result is < 3p.
inline ulong slot_product(ulong x, ulong y) {
    uint a=uint(x)&0x7fffffffu, b=uint(x>>31);
    uint c=uint(y)&0x3fffffffu, d=uint(y>>30);
    ulong mid=ulong(a)*d+2ul*ulong(b)*c;
    return ulong(a)*c+ulong(b)*d+(mid>>31)+((mid&0x7ffffffful)<<30);
}

// Each SIMD group owns one column. Neighboring groups walk exactly the
// same contiguous key pages. A zero polynomial skips the entire transform
// and all key reads. Accumulate complex products before normalizing.
template<uint R>
inline void slot_bits(device const ulong *tile, device const ulong2 *key,
                      device const ulong2 *lut, device ulong2 *partial,
                      uint4 cfg, uint3 g, uint t) {
    g.y+=cfg.w&255u;
    uint col=g.x*4+t/32, lane=t%32;
    ulong2 acc[R]={};
    for(uint j=g.y*cfg.z; j<(g.y+1)*cfg.z; ++j) {
        ulong bits=tile[col*cfg.x+(cfg.w>>8)+j];
        if(!bits) continue;
        ulong2 x=0;
        #pragma unroll
        for(uint b=0;b<8;++b) x+=lut[(256*b+uint(uchar(bits>>(8*b))))*32+lane];
        x=ulong2(norm61(x.x),norm61(x.y));
        #pragma unroll
        for(uint h=0;h<R;++h) {
            ulong2 y=key[(h*cfg.y*cfg.z+j)*32+lane];
            acc[h].x=norm61(acc[h].x+3*Q61+slot_product(x.x,y.x)-slot_product(x.y,y.y));
            acc[h].y=norm61(acc[h].y+slot_product(x.x,y.y)+slot_product(x.y,y.x));
        }
    }
    for(uint h=0;h<R;++h)
        partial[((col*R+h)*cfg.y+g.y)*32+lane]=acc[h];
}
kernel void slot_bits3(device const ulong *tile [[buffer(0)]], device const ulong2 *key [[buffer(1)]],
                       device const ulong2 *lut [[buffer(2)]], device ulong2 *partial [[buffer(3)]],
                       PARAM, IDS) {
    slot_bits<3>(tile,key,lut,partial,cfg,g,t);
}

// Write the digit planes of each slice directly into the shared split
// witness, preserving column-major order across the rank-20 key slices.
kernel void slot_digits(device const ulong *x [[buffer(0)]],device int *out [[buffer(1)]],
                        PARAM,uint i [[thread_position_in_grid]]) {
    uint ring=i/64;
    uint j=ring/cfg.x*cfg.y+cfg.z+ring%cfg.x;
    long v=long(x[i]);
    if(v>long(Q61>>1)) v-=long(Q61);
    for(uint k=0;k<4;++k) {
        int d=int((v+32768)&65535)-32768;
        out[cfg.w+(4*j+k)*64+i%64]=d;
        v=(v-d)>>16;
    }
}

// Each pair of SIMD groups processes one binary column. A SIMD group
// owns a single contiguous half of the transform and skips zero rings
// uniformly. No reduction ever crosses a 2048-ring block boundary.
kernel void slot_block36(device const ulong *w [[buffer(0)]],
                         device const uint *key [[buffer(1)]],
                         device const uint *lut [[buffer(2)]],
                         device uint *tmp [[buffer(3)]], PARAM, IDS) {
    uint prime=g.y&1, part=(g.y/2)%cfg.z, block=g.y/(2*cfg.z);
    uint p=prime ? 2147478017u : 2147483137u;
    uint col=2*g.x+t/64, lane=t%64;
    uint first=(block+cfg.y)*2048;
    uint acc[20]={};
    for(uint i=part;i<2048 && first+i<cfg.x;i+=cfg.z) {
        ulong bits=w[col*cfg.x+first+i];
        if(!bits) continue;
        uint x=0;
        #pragma unroll
        for(uint b=0;b<8;++b)
            x=red31(x+lut[((prime*8+b)*256+uint(uchar(bits>>(8*b))))*64+lane],p);
        #pragma unroll
        for(uint k=0;k<20;++k) {
            uint s=key[((prime*20+k)*2048+i)*64+lane];
            uint2 y=uint2(mulhi(s,p)+uint(s!=0),s);
            acc[k]=red31(acc[k]+mulp31(x,y,p),p);
        }
    }
    for(uint k=0;k<20;++k)
        tmp[((((block*20+k)*2+prime)*256+col)*cfg.z+part)*64+lane]=acc[k];
}

kernel void slot_inverse36(device const uint *tmp [[buffer(0)]],
                           device const uint2 *inverse [[buffer(1)]],
                           device uint *crt [[buffer(2)]], PARAM, IDS) {
    uint prime=g.y&1, p=prime ? 2147478017u : 2147483137u;
    uint col=g.x*2+t/64, lane=t%64, i=g.y*256+col;
    threadgroup uint v[128];
    uint acc=0;
    for(uint part=0;part<cfg.x;++part)
        acc=red31(acc+tmp[(i*cfg.x+part)*64+lane],p);
    v[t]=acc;
    for(uint d=1;d<64;d*=2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint a=v[t&~d], b=v[t|d];
        uint2 tw=inverse[prime*64+32/d+lane/(2*d)];
        uint y=(lane&d) ? mulp31(a+p-b,tw,p) : red31(a+b,p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v[t]=y;
    }
    crt[i*64+lane]=mulp31(v[t],inverse[prime*64],p);
}

// The product fits strictly inside half the two-prime CRT interval.
// Center before reducing modulo Q36 and splitting into balanced digits.
kernel void slot_reduce36(device const uint *crt [[buffer(0)]],
                          device int *out [[buffer(1)]], PARAM, IDS) {
    constexpr ulong p=2147483137ul, q=2147478017ul, mod=(1ul<<36)-303;
    uint i=g.x*128+t, base=g.y*2*256*64;
    ulong u=crt[base+i], v=crt[base+256*64+i];
    ulong t0=((v+2*q-u)*cfg.w)%q;
    ulong a=u+p*t0;
    long x=long(a)-(a>p*q/2 ? long(p*q) : 0);
    x%=long(mod);
    if(x>long(mod/2)) x-=long(mod);
    if(x< -long(mod/2)) x+=long(mod);
    int d=int((x+131072)&262143)-131072;
    uint dst=cfg.x+(cfg.y*cfg.z+g.y)*2*256*64+i;
    out[dst]=d;
    out[dst+256*64]=int((x-d)>>18);
}

// The block images have 18-bit digits. Use a wide first fold and
// preserve the high plane even under the worst quinary challenge.
kernel void slot_reset_wide(device const int *x [[buffer(0)]],device const int *c [[buffer(1)]],
                             device int *dst [[buffer(2)]],PARAM,IDS) {
    uint i=cfg.w+g.x*128+t,base=i&~63u,k=i&63u;
    long z=0;
    for(uint j=0;j<cfg.y;++j) {
        int a=0;
        for(uint h=0;h<64;++h) {
            int v=c[j*64+((k-h)&63)];
            a+=x[j*cfg.x+base+h]*(h>k ? -v : v);
        }
        z+=a;
    }
    for(uint d=0;d<3;++d) {
        int v=int((z+32768)&65535)-32768;
        dst[cfg.z+3*base+k+64*d]=v;
        z=(z-v)>>16;
    }
}

// The same negacyclic ternary projection as paired.metal, with separate
// outputs for disjoint ranges of rings. Bound the work of each SIMD group.
kernel void slot_projection(device const ulong *w [[buffer(0)]],device const ulong2 *planes [[buffer(1)]],
    device ulong *out [[buffer(2)]],PARAM,IDS){
    uint column = g.y % 32, part = cfg.z + g.y / 32;
    uint row=g.x/16,k=(g.x%16)*4+t/32,lane=t%32;
    int acc[8]={};
    ulong mask=~0ul>>(63-k);
    for(uint i=lane+part*cfg.y;i<min(cfg.x,(part+1)*cfg.y);i+=32){
        ulong2 p=planes[row*cfg.x+i];
        ulong swap=(p.x^p.y)&~mask;
        p^=swap;
        for(uint j=0;j<8;++j) {
            uint2 bits=as_type<uint2>(w[(column*8+j)*cfg.x+i]);
            ulong rev=as_type<ulong>(reverse_bits(bits.yx));
            ulong v=rotate(rev,ulong((k+1)%64));
            uint2 x=popcount(as_type<uint2>(v&p.x)),d=popcount(as_type<uint2>(v&p.y));
            acc[j]+=int(x.x+x.y)-int(d.x+d.y);
        }
    }
    for(uint j=0;j<8;++j){
        int v=simd_sum(acc[j]);
        if(!lane)out[((g.y*8+j)*4+row)*64+k]=v<0 ? Q61-ulong(-v) : ulong(v);
    }
}

// X^64 = -1. One thread owns an output coefficient. The shared cap
// applies its integer per-ring bound to the result before acceptance.
kernel void slot_cap_fold(device const long *w [[buffer(0)]],
                          device const char *c [[buffer(1)]],
                          device long *z [[buffer(2)]],
                          constant uint4 &cfg [[buffer(10)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= cfg.x * 64) return;
    uint j = i % 64;
    long sum = 0;
    for (uint col = 0; col < cfg.y; ++col)
        for (uint k = 0; k < 64; ++k) {
            long v = w[col * cfg.x * 64 + (i & ~63u) + k];
            sum += (k > j ? -v : v) * c[col * 64 + ((j - k) & 63)];
        }
    z[i] = sum;
}

kernel void slot_cap_product(device const short *w [[buffer(0)]],
                             device const long *key [[buffer(1)]],
                             device long *parts [[buffer(2)]],
                             constant uint4 &cfg [[buffer(10)]],
                             uint2 pos [[thread_position_in_grid]]) {
    uint j = pos.x % 64, ck = pos.x / 64, n = cfg.x, rank = cfg.z;
    if (ck >= cfg.y * rank) return;
    long sum = 0;
    for (uint r = 32 * pos.y; r < min(n, 32 * pos.y + 32); ++r) {
        auto a = key + ((ck % rank) * n + r) * 64;
        auto b = w + ((ck / rank) * n + r) * 64;
        for (uint k = 0; k < 64; ++k)
            sum += a[(j - k) & 63] * (k <= j ? int(b[k]) : -int(b[k]));
    }
    parts[(pos.y * cfg.y * rank + ck) * 64 + j] = sum;
}
