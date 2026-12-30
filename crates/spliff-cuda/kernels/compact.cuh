// Direct compact trace producer for throughput measurements. No dispatch
// based on a relation's name. Only the explicit compact input API uses it.
// The n committed slots for a weighted sum x are bits 1..n in increasing
// order (Spliff.Circuits.Compact.gate). The virtual low bit enters V.
// Also compiled by spliff-metal. The two entry points differ only in
// address spaces, launch geometry and the packed word layout.
#ifndef __METAL_VERSION__
#define LOCAL
#define GLOBAL
#define TABLE __device__ __constant__
#else
#define LOCAL thread
#define GLOBAL device
#define TABLE constant
#endif

#ifndef __METAL_VERSION__
struct Writer {
    GLOBAL U *buf;
    U col, stride, i=0, shift=0;
    L pending=0;
    D void bits(U x,U n=32) {
        pending|=(L(x)&((1ull<<n)-1))<<shift;
        shift+=n;
        if (shift>=32) {
            buf[index32(col,i++,stride)]=U(pending);
            shift-=32;
            pending>>=32;
        }
    }
    D void end() {
        if (shift) bits(0,32-shift);
        while (i<stride) bits(0);
    }
};
#endif

struct Trace {
    Writer w,v;
    D U sum(L x,U n) {
        w.bits(U(x>>1));
        if (n>32) w.bits(U(x>>33),n-32);
        v.bits(U(x),1);
        return U(x);
    }
    D U adder(U a,U b,U c) {
        U hi=maj(a,b,c);
        w.bits(hi);
        v.bits(xor3(a,b,c));
        return hi;
    }
    D U sigma(U a,U b,U c) {
        adder(a,b,c);
        return xor3(a,b,c);
    }
};

D U spread16(U n) {
    n=(n|(n<<8))&0x00ff00ff;
    n=(n|(n<<4))&0x0f0f0f0f;
    n=(n|(n<<2))&0x33333333;
    return (n|(n<<1))&0x55555555;
}
D void interleave(LOCAL Writer &w,U a,U b) {
    w.bits(spread16(a&65535)|(spread16(b&65535)<<1));
    w.bits(spread16(a>>16)|(spread16(b>>16)<<1));
}
D U ch_trace(LOCAL Trace &t,U a,U b,U c) {
    U eq=~(a^b);
    U ch=choose(a,b,c);
    interleave(t.w,a|b,ch);
    interleave(t.v,eq,xor3(b,c,eq));
    return ch;
}
TABLE U SHA_K[64]={
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

// A fixed shift lets the compiler scalarize the circular schedule even
// when it keeps the outer loop rolled. The oldest word is always m[0].
D void advance_sha(LOCAL U *m,U next) {
#pragma unroll
    for (int i=0;i<15;++i) m[i]=m[i+1];
    m[15]=next;
}
D void sha_trace(LOCAL Trace &t,GLOBAL const U *in,GLOBAL U *result) {
    U m[16],s[8];
#pragma unroll
    for (int i=0;i<8;++i) s[i]=in[i];
#pragma unroll
    for (int i=0;i<16;++i) m[i]=in[i+8];
    // All 48 expansion records precede every round in the wire layout.
    // Regenerate the words (without trace writes) as the rounds consume
    // them, so the schedule never needs a 64-word local-memory array.
#pragma unroll 4
    for (int i=16;i<64;++i) {
        U a=m[1],b=m[14];
        U p=t.sigma(ror(a,7),ror(a,18),a>>3);
        U q=t.sigma(ror(b,17),ror(b,19),b>>10);
        advance_sha(m,t.sum(L(m[0])+p+m[9]+q,33));
    }
#pragma unroll
    for (int i=0;i<16;++i) m[i]=in[i+8];
#pragma unroll 4
    for (int i=0;i<64;++i) {
        U a=s[0],e=s[4];
        U p=t.sigma(ror(e,6),ror(e,11),ror(e,25));
        U ch=ch_trace(t,e,s[5],s[6]);
        U q=t.sigma(ror(a,2),ror(a,13),ror(a,22));
        U u=t.adder(a,s[1],s[2]);
        L base=L(s[7])+p+ch+SHA_K[i]+m[0];
        U x=m[1],y=m[14];
        advance_sha(m,m[0]+m[9]+xor3(ror(x,7),ror(x,18),x>>3)
                              +xor3(ror(y,17),ror(y,19),y>>10));
        U na=t.sum(base+q+u,34);
        U ne=t.sum(base+s[3],34);
#pragma unroll
        for (int k=7;k>0;--k) s[k]=s[k-1];
        s[0]=na;
        s[4]=ne;
    }
    for (int i=0;i<8;++i) {
        U x=t.sum(L(s[i])+in[i],32);
        if (result) result[i]=x;
    }
}

D U xor_rot(LOCAL Trace &t,U a,U b,U k) {
    t.w.bits(ror(a&b,k));
    U x=ror(a^b,k);
    t.v.bits(x);
    return x;
}
D void half_g(LOCAL Trace &t,LOCAL U &a,LOCAL U &b,LOCAL U &c,LOCAL U &d,U m,U r,U s) {
    a=t.sum(L(a)+b+m,33);
    d=xor_rot(t,d,a,r);
    c=t.sum(L(c)+d,32);
    b=xor_rot(t,b,c,s);
}
D void blake_trace(LOCAL Trace &t,GLOBAL const U *in,GLOBAL U *result) {
    U s[16]={in[0],in[1],in[2],in[3],in[4],in[5],in[6],in[7],
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0,0,64,11};
    U m[16];
#pragma unroll
    for (int i=0;i<16;++i) m[i]=in[8+i];
    for (int r=0;r<7;++r) {
#pragma unroll
        for (int i=0;i<8;++i) {
            int a=i%4,b=4+(a+i/4)%4,c=8+(a+2*(i/4))%4,d=12+(a+3*(i/4))%4;
            half_g(t,s[a],s[b],s[c],s[d],m[2*i],16,12);
            half_g(t,s[a],s[b],s[c],s[d],m[2*i+1],8,7);
        }
        U next[16]={m[2],m[6],m[3],m[10],m[7],m[0],m[4],m[13],
                    m[1],m[11],m[12],m[5],m[9],m[14],m[15],m[8]};
#pragma unroll
        for (int i=0;i<16;++i) m[i]=next[i];
    }
    for (int i=0;i<8;++i) {
        U x=xor_rot(t,s[i],s[i+8],0);
        if (result) result[i]=x;
    }
}

D L rot64(L x,U n) { return (x<<n)|(x>>((64-n)&63)); }
D void simon_trace(LOCAL Trace &t,GLOBAL const U *in,GLOBAL U *result) {
    L a=in[0]|(L(in[1])<<32),b=in[2]|(L(in[3])<<32);
    L k=0x0706050403020100ull,h=0x0f0e0d0c0b0a0908ull;
    for (int i=0;i<68;++i) {
        L f=rot64(a,1),g=rot64(a,8),p=f&g,u=rot64(a,2);
        L c=(b&p)|((b^p)&u),x=b^p^u;
        interleave(t.w,U(p),U(c)); interleave(t.w,U(p>>32),U(c>>32));
        interleave(t.v,U(f^g),U(x)); interleave(t.v,U((f^g)>>32),U(x>>32));
        b=a;a=x^k;
        L z=i<64 ? (0x7369f885192c0ef5ull>>i)&1 : i==64;
        L next=k^rot64(h,61)^rot64(h,60)^~3ull^z;
        k=h;h=next;
    }
    if (result) {result[0]=U(a);result[1]=U(a>>32);result[2]=U(b);result[3]=U(b>>32);}
}

// Store the input and 1,600 chi products per round. Theta, rho, pi,
// iota and the XOR with the chi product are virtual in this profile.
TABLE L RC[24]={
    1,0x8082,0x800000000000808a,0x8000000080008000,0x808b,0x80000001,0x8000000080008081,
    0x8000000000008009,0x8a,0x88,0x80008009,0x8000000a,0x8000808b,0x800000000000008b,
    0x8000000000008089,0x8000000000008003,0x8000000000008002,0x8000000000000080,
    0x800a,0x800000008000000a,0x8000000080008081,0x8000000000008080,0x80000001,0x8000000080008008};
D void keccak_trace(LOCAL Trace &t,GLOBAL const U *in,GLOBAL U *result) {
    L s[25];
    constexpr U rot[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
#pragma unroll
    for (int i=0;i<25;++i) s[i]=in[2*i]|(L(in[2*i+1])<<32);
    for (int r=0;r<24;++r) {
        L c[5],b[25];
#pragma unroll
        for (int x=0;x<5;++x) c[x]=s[x]^s[x+5]^s[x+10]^s[x+15]^s[x+20];
#pragma unroll
        for (int i=0;i<25;++i) {
            int x=i%5,y=i/5;
            b[y+5*((2*x+3*y)%5)]=rot64(s[i]^c[(x+4)%5]^rot64(c[(x+1)%5],1),rot[i]);
        }
#pragma unroll
        for (int i=0;i<25;++i) {
            int off=i/5*5;
            L prod=~b[off+(i+1)%5]&b[off+(i+2)%5];
            t.w.bits(U(prod)); t.w.bits(U(prod>>32));
            t.v.bits(U(prod)); t.v.bits(U(prod>>32));
            s[i]=b[i]^prod;
        }
        s[0]^=RC[r];
    }
    if (result) for (int i=0;i<25;++i) { result[2*i]=U(s[i]); result[2*i+1]=U(s[i]>>32); }
}

#ifdef __METAL_VERSION__
kernel void compact_trace_metal(constant Shape& s [[buffer(0)]],
    device const U *input [[buffer(1)]],device U *W [[buffer(2)]],
    device U *V [[buffer(3)]],device U *check [[buffer(4)]],
    U col [[thread_position_in_grid]]) {
    if (col>=s.cols) return;
    U rows=s.rows,pack=s.pack,words=s.stride,vwords=s.vs,kind=s.kind;
#else
extern "C" __global__ void compact_trace(const U *input,U *W,U *V,L *live,
    U rows,U pack,U words,U vwords,U kind,U *check) {
    U col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col<4) live[col]=~0ull;
#endif
    Trace t={{W,col,words},{V,col,vwords}};
    U width=kind==2 ? 4 : kind==3 ? 50 : 24;
    for (U i=0;i<pack;++i) {
        U row=col*pack+i;
        if (row>=rows) break;
        GLOBAL const U *in=input+row*width;
        GLOBAL U *out=!row ? check : nullptr;
        for (U j=0;j<width;++j) t.w.bits(in[j]);
        if (kind==0) sha_trace(t,in,out);
        else if (kind==1) blake_trace(t,in,out);
        else if (kind==2) simon_trace(t,in,out);
        else keccak_trace(t,in,out);
    }
    t.w.end(); t.v.end();
}
