
// Compiled tables have eight public words and 24 words of hint planes.
// Transpose each plane block once, keeping adjacent rows together.
kernel void unpack_hints(constant Shape& s [[buffer(0)]],
        device const uint* inputs [[buffer(1)]], device uint* words [[buffer(2)]],
        uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint pitch=(s.rows+31)/32, row=32*pos.y+lane;
    uint x=inputs[(s.pubs/32)*s.rows+(32*pos.x+lane)*pitch+pos.y];
    uint word=transpose32(x,lane);
    if (row<s.rows) words[pos.x*s.rows+row]=word;
}

inline uint pair_add(thread Writer& w,uint a,uint b) {
    uint x=a+b;
    interleave(w,x,maj(a,b,(x^a^b)));
    return x;
}

// In the 64,260-wire table each bit of a wide sum stores two skip
// carries, the intermediate full adders, then the result parity.
// Omitted constant zeros (K and the two initial carries) change the
// number of committed bits. This depends solely on the public schedule.
inline uint skip_sum(thread Writer& w,uint a,uint b,uint c,uint d,uint k) {
    uint low=0,high=0,delay=0;
    uint first=a^b^c, carry=maj(a,b,c);
    for (uint i=0;i<32;++i) {
        uint u=(first>>i)&1, v=(carry>>i)&1, e=(d>>i)&1, bit=(k>>i)&1;
        uint count=4+bit+uint(i>0)+uint(i>1);
        uint group=e+bit+low+(bit ? 0:high);
        uint tail=(group&1)+u+(bit&high);
        uint total=u+2*v+e+bit+low+high;
        high=delay;
        low=(total>>1)&1;
        delay=total>>2;
        uint rec=(total>>1)|(u<<2)|(v<<3);
        if(count==4) w.bits(rec|((total&1)<<4),5);
        else w.bits(rec|(group<<4)|(tail<<6),count==7 ? 8:7);
    }
    return a+b+c+d+k;
}

inline uint sha_parity(thread Writer& w,bool weighted,uint a,uint b,uint c) {
    uint x=a^b^c, carry=maj(a,b,c);
    if (weighted) w.bits(carry);
    else interleave(w,x,carry);
    return x;
}

// The cone is observed only through dot products. Store the virtual
// coordinates first in whole words, in the same permutation for every
// column. All these forms are Boolean by construction and use no output
// claims. Trace-only calls leave the destination null.
struct VirtualWords {
    device uint* dst;
    uint offset=0;
    inline void emit(uint x) {
        if(dst) dst[offset++]=x;
    }
};

template<bool weighted>
inline void table_sha(thread Writer& w,thread uint* in,thread VirtualWords& v,bool prior) {
    uint m[16],s[8];
    #pragma unroll
    for(uint i=0;i<8;++i) s[i]=in[i];
    #pragma unroll
    for(uint i=0;i<16;++i) m[i]=in[8+i];
    for(uint i=0;i<48;++i) {
        uint a=m[1],b=m[14];
        uint p=sha_parity(w,weighted,ror(a,7),ror(a,18),a>>3);
        uint q=sha_parity(w,weighted,ror(b,17),ror(b,19),b>>10);
        uint next;
        if (weighted) {
            v.emit(p); v.emit(q);
            ulong sum=ulong(m[0])+p+m[9]+q;
            next=uint(sum);
            w.bits(next); w.bits(uint(sum>>32),2);
        } else next=skip_sum(w,m[0],p,m[9],q,0);
        advance_sha(m,next);
    }
    #pragma unroll
    for(uint i=0;i<16;++i) m[i]=in[8+i];
    for(uint i=0;i<64;++i) {
        uint a=s[0],e=s[4],f=s[5],g=s[6],ch=choose(e,f,g);
        uint p=sha_parity(w,weighted,ror(e,6),ror(e,11),ror(e,25));
        uint na,ne,majority=maj(a,s[1],s[2]);
        if (weighted) {
            uint q=sha_parity(w,true,ror(a,2),ror(a,13),ror(a,22));
            v.emit(p); v.emit(q); v.emit(a^s[1]^s[2]);
            w.bits(majority);
            if(prior) {
                v.emit(e&f); v.emit(e^f); v.emit(e&g); v.emit(e^g);
                interleave(w,e&f,e&g);
            } else {
                v.emit(e^g); v.emit(f^e);
                interleave(w,e&g,ch);
            }
            ulong base=ulong(s[7])+p+ch+SHA_K[i]+m[0];
            ulong x=base+q+majority, y=base+s[3];
            na=uint(x); ne=uint(y);
            if(!prior && i==63) {
                w.bits(uint((x+in[0])>>32),3);
                w.bits(uint((y+in[4])>>32),3);
            } else {
                w.bits(na); w.bits(uint(x>>32),3);
                w.bits(ne); w.bits(uint(y>>32),3);
            }
        } else {
            for(uint j=0;j<32;++j)
                w.bits((((e&g)>>j)&1)|((((e^g)>>j)&1)<<1)|(((ch>>j)&1)<<2),3);
            uint first=skip_sum(w,s[7],p,ch,m[0],SHA_K[i]);
            uint q=sha_parity(w,false,ror(a,2),ror(a,13),ror(a,22));
            sha_parity(w,false,a,s[1],s[2]);
            uint second=pair_add(w,q,majority);
            ne=pair_add(w,s[3],first);
            na=pair_add(w,first,second);
        }
        // The last sixteen rounds only drain the existing schedule.
        uint next=0;
        if (i<48) {
            uint x=m[1],y=m[14];
            next=m[0]+m[9]+xor3(ror(x,7),ror(x,18),x>>3)
                           +xor3(ror(y,17),ror(y,19),y>>10);
        }
        advance_sha(m,next);
        #pragma unroll
        for(uint j=7;j>0;--j) s[j]=s[j-1];
        s[0]=na; s[4]=ne;
    }
    #pragma unroll
    for(uint i=0;i<8;++i) {
        if (weighted) { if(prior || i%4) w.bits(uint(s[i]+in[i]<s[i]),1); }
        else pair_add(w,s[i],in[i]);
    }
}

inline void table_blake(thread Writer& w,thread uint* in,thread VirtualWords& v,bool prior) {
    uint s[16]={in[0],in[1],in[2],in[3],in[4],in[5],in[6],in[7],
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0,0,64,11};
    uint m[16];
    #pragma unroll
    for(int i=0;i<16;++i) m[i]=in[8+i];
    for(int r=0;r<7;++r) {
        #pragma unroll
        for(int i=0;i<8;++i) {
            int a=i%4,b=4+(a+i/4)%4,c=8+(a+2*(i/4))%4,d=12+(a+3*(i/4))%4;
            #pragma unroll
            for(int j=0;j<2;++j) {
                ulong x=ulong(s[a])+s[b]+m[2*i+j];
                s[a]=uint(x); w.bits(s[a]); w.bits(uint(x>>32),2);
                if (r || i>=4 || j) { w.bits(s[d]&s[a]); v.emit(s[d]^s[a]); }
                s[d]=ror(s[d]^s[a],j ? 8:16);
                s[c]+=s[d]; w.bits(s[c]); w.bits(uint(s[c]<s[d]),1);
                if(prior || r!=6 || i<4 || !j) {
                    w.bits(s[b]&s[c]); v.emit(s[b]^s[c]);
                    s[b]=ror(s[b]^s[c],j ? 7:12);
                }
            }
        }
        uint next[16]={m[2],m[6],m[3],m[10],m[7],m[0],m[4],m[13],
                       m[1],m[11],m[12],m[5],m[9],m[14],m[15],m[8]};
        #pragma unroll
        for(int i=0;i<16;++i) m[i]=next[i];
    }
    if(prior) {
        for(int i=0;i<8;++i) { w.bits(s[i]&s[i+8]); v.emit(s[i]^s[i+8]); }
        return;
    }
    for(int i=0;i<4;++i) w.bits(s[i]&s[i+8]);
    for(int i=0;i<4;++i) w.bits(maj(ror(s[i+4],7),ror(s[8+(i+1)%4],7),s[i+12]));
}

kernel void compiled_table(constant Shape& s [[buffer(0)]],
        device const uint* inputs [[buffer(1)]],device uint* W [[buffer(2)]],
        device const uint* words [[buffer(3)]],
        device uint* V [[buffer(4)]],uint col [[thread_position_in_grid]]) {
    if(col>=s.cols) return;
    Writer w={W,col,s.stride};
    bool prior=s.width==20562 || s.width==16090;
    uint extra=s.kind==2 ? (prior ? 544u:416u) : (prior ? 228u:216u);
    bool fused=s.vs && s.kind!=1 && s.nonlinear==s.width+32*extra;
    uint dst=s.pack==1 ? (col%s.capacity)*(s.cols/s.capacity)+col/s.capacity : col;
    VirtualWords v={fused ? V+dst*s.vs : nullptr};
    for(uint j=0;j<s.pack;++j) {
        uint row=col*s.pack+j;
        if (row>=s.rows) break;
        w.bits(2,2);
        // Preserve the supplied public output even for a false claim.
        for(uint i=0;i<8;++i) w.bits(inputs[8*row+i]);
        uint in[24];
        #pragma unroll
        for(uint i=0;i<24;++i) {
            in[i]=words[i*s.rows+row];
            w.bits(in[i]);
        }
        if(s.kind==1) table_sha<false>(w,in,v,prior);
        else {
            // Scratch planes are cleared by the schedule before commitment.
            for(uint i=0;i<(s.kind==2 ? (prior ? 3u:2u):8u);++i) w.bits(0);
            w.bits(0,s.kind==2 && !prior ? 9u:8u);
            if(s.kind==2) table_sha<true>(w,in,v,prior);
            else table_blake(w,in,v,prior);
        }
    }
    w.end();
    if(fused) {
        uint start=s.pack*extra;
        for(uint i=v.offset;i<start;++i) v.dst[i]=0;
        for(uint i=0;i<s.vs-start;++i) v.dst[start+i]=W[col*s.stride+i];
    }
}
