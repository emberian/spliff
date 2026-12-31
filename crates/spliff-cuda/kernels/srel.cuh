// Exact physical and virtual rows of the pinned SREL schedules. In
// particular, the public bank comes from the input planes, never from a
// freshly computed digest. Inactive lanes must have zero constant wires.
namespace srel {
D U word(const U *planes,U stride,U col,U offset) {
    U lane=threadIdx.x&31;
    return transpose32(col/32<stride ? planes[(offset+lane)*stride+col/32]:0);
}

D void sha(Trace &t,const U *in) {
    U m[16],s[8];
#pragma unroll
    for (int i=0;i<8;i++) s[i]=in[i];
#pragma unroll
    for (int i=0;i<16;i++) m[i]=in[i+8];
#pragma unroll 2
    for (U i=16;i<64;i++) {
        U a=m[1],b=m[14];
        U p=t.sigma(ror(a,7),ror(a,18),a>>3), q=t.sigma(ror(b,17),ror(b,19),b>>10);
        L next=L(m[0])+p+m[9]+q;
        t.w.bits(U(next));
        t.w.bits(U(next>>32),2);
        advance_sha(m,U(next));
    }
#pragma unroll
    for (int i=0;i<16;i++) m[i]=in[i+8];
#pragma unroll 2
    for (U i=0;i<64;i++) {
        U a=s[0],e=s[4],f=s[5],g=s[6];
        U p=t.sigma(ror(e,6),ror(e,11),ror(e,25));
        U q=t.sigma(ror(a,2),ror(a,13),ror(a,22));
        U u=t.adder(a,s[1],s[2]),ch=choose(e,f,g);
        interleave(t.w,e&g,ch);
        interleave(t.v,e^g,e^f);
        L base=L(s[7])+p+ch+SHA_K[i]+m[0];
        L na=base+q+u,ne=base+s[3];
        if (i==63) {
            t.w.bits(U((na+in[0])>>32),3);
            t.w.bits(U((ne+in[4])>>32),3);
#pragma unroll
            for (U j=1;j<8;j++) if (j!=4) t.w.bits(U((L(s[j-1])+in[j])>>32),1);
        } else {
            t.w.bits(U(na)); t.w.bits(U(na>>32),3);
            t.w.bits(U(ne)); t.w.bits(U(ne>>32),3);
        }
        U x=m[1],y=m[14];
        advance_sha(m,m[0]+m[9]+xor3(ror(x,7),ror(x,18),x>>3)
                              +xor3(ror(y,17),ror(y,19),y>>10));
#pragma unroll
        for (int j=7;j>0;j--) s[j]=s[j-1];
        s[0]=U(na); s[4]=U(ne);
    }
}

D void blake(Trace &t,const U *in) {
    U s[16]={in[0],in[1],in[2],in[3],in[4],in[5],in[6],in[7],
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0,0,64,11};
    U m[16];
#pragma unroll
    for (U i=0;i<16;i++) m[i]=in[8+i];
    for (U r=0;r<7;r++) {
#pragma unroll
        for (U i=0;i<8;i++) {
            U a=i%4,b=4+(a+i/4)%4,c=8+(a+2*(i/4))%4,d=12+(a+3*(i/4))%4;
#pragma unroll
            for (U k=0;k<2;k++) {
                L x=L(s[a])+s[b]+m[2*i+k];
                t.w.bits(U(x)); t.w.bits(U(x>>32),2); s[a]=U(x);
                // In the first four Gs the initial d lanes are constants.
                if (r || i>=4 || k) { t.w.bits(s[d]&s[a]); t.v.bits(s[d]^s[a]); }
                s[d]=ror(s[d]^s[a],k?8:16);
                L y=L(s[c])+s[d];
                t.w.bits(U(y)); t.w.bits(U(y>>32),1); s[c]=U(y);
                if (r!=6 || i<4 || !k) {
                    t.w.bits(s[b]&s[c]); t.v.bits(s[b]^s[c]);
                    s[b]=ror(s[b]^s[c],k?7:12);
                }
            }
        }
        U next[16]={m[2],m[6],m[3],m[10],m[7],m[0],m[4],m[13],
                    m[1],m[11],m[12],m[5],m[9],m[14],m[15],m[8]};
#pragma unroll
        for (U i=0;i<16;i++) m[i]=next[i];
    }
#pragma unroll
    for (U i=0;i<4;i++) t.w.bits(s[i]&s[i+8]);
#pragma unroll
    for (U i=0;i<4;i++) t.w.bits(maj(ror(s[i+4],7),ror(s[8+(i+1)%4],7),s[12+i]));
}

D void simon(Trace &t,const U *in,const U *pub,U *invalid) {
    L a=in[0]|(L(in[1])<<32),b=in[2]|(L(in[3])<<32);
    L key=0x0706050403020100ull,h=0x0f0e0d0c0b0a0908ull;
    for (int i=0;i<68;i++) {
        L f=rot64(a,1),g=rot64(a,8),p=(f&g)^key,u=rot64(a,2);
        L c=(b&p)|((b^p)&u),x=b^p^u;
        if (i<66) {
            interleave(t.w,U(x),U(c)); interleave(t.w,U(x>>32),U(c>>32));
        } else {
            t.w.bits(U(c)); t.w.bits(U(c>>32));
            U j=2*(67-i);
            L tie=pub[j]|(L(pub[j+1])<<32);
            if (tie!=x) atomicOr(invalid,1u);
            x=tie;
        }
        t.v.bits(U(f^g)); t.v.bits(U((f^g)>>32));
        b=a; a=x;
        L z=i<64 ? (0x7369f885192c0ef5ull>>i)&1 : i==64;
        L next=key^rot64(h,61)^rot64(h,60)^~3ull^z;
        key=h; h=next;
    }
}

extern "C" __global__ void srel_words(const U *input,U *W,U *V,U rows,U stride,
                                      U words,U vwords,U kind,U *invalid) {
    U col=32*blockIdx.x+threadIdx.x;
    Trace t={{W,col,words},{V,col,vwords}};
    U in[24],pub[8];
    U hints=kind==2 ? 4:24,ties=kind==2 ? 4:8;
#pragma unroll
    for (U i=0;i<24;i++) if (i<hints) in[i]=word(input,stride,col,32*i);
#pragma unroll
    for (U i=0;i<8;i++) if (i<ties) pub[i]=word(input,stride,col,32*(hints+i));
    if (col<rows) {
        t.w.bits(2,2);
#pragma unroll
        for (U i=0;i<8;i++) if (i<ties) t.w.bits(pub[i]);
#pragma unroll
        for (U i=0;i<24;i++) if (i<hints) t.w.bits(in[i]);
        U scratch=kind==0?73:kind==1?264:1;
        while (scratch>=32) { t.w.bits(0); scratch-=32; }
        t.w.bits(0,scratch);
        if (!kind) sha(t,in);
        else if (kind==1) blake(t,in);
        else simon(t,in,pub,invalid);
    }
    t.w.end(); t.v.end();
}

// Keccak uses one thread per (x,bit), each with 32 simultaneous rows.
// Keep the rho/pi state in shared memory, writing the circuit's carries
// directly to the arena in wire order.
D U pi(U x,U y,U j) {
    constexpr U rot[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
    return (y+5*((2*x+3*y)%5))*64+((j+rot[x+5*y])&63);
}
D void pop5(U *v,U &lo,U &hi) {
    U a=maj(v[0],v[1],v[2]),b=maj(xor3(v[0],v[1],v[2]),v[3],v[4]);
    lo=a^b; hi=a&b;
}
D U plane(const U *h,U i,U stride,U mask) {
    return blockIdx.x<stride ? h[i*stride+blockIdx.x]&mask:0;
}

extern "C" __global__ void srel_keccak(const U *h,U *W,U *V,U rows,U stride,U words,U vwords,
                                       U linked,U *invalid,const U *checks,U count) {
    U t=threadIdx.x,x=t/64,j=t%64;
    U mask=__ballot_sync(FULL,32*blockIdx.x+(t&31)<rows);
    U *w=W+blockIdx.x*words*32,*v=V+blockIdx.x*vwords*32;
    for (U i=t;i<words*32;i+=320)
        w[i]=i==1 ? mask:i>=2 && i<1602 ? plane(h,i-2+(linked?1634:1600),stride,mask):0;
    for (U i=t;i<vwords*32;i+=320) v[i]=0;
    __syncthreads();
    __shared__ U c[320],b[1600];
    U a[5];
#pragma unroll
    for (U y=0;y<5;y++) {
        a[y]=plane(h,t+320*y,stride,mask);
        w[1602+t+320*y]=a[y];
    }
    U lo,hi;
    pop5(a,lo,hi);
    U col=xor3(a[0],a[1],a[2])^a[3]^a[4];
    c[t]=col;
    if (linked) {
        w[3228+3*t]=lo; w[3229+3*t]=hi; w[3230+3*t]=col;
        if (t<24) w[3202+t]=plane(h,1600+t,stride,mask);
        if (t<10) w[13799+t]=plane(h,1624+t,stride,mask);
    } else {
        w[3204+2*t]=lo; w[3205+2*t]=hi;
        v[t]=col;
    }
    __syncthreads();
    U left=64*((x+4)%5)+j,right=64*((x+1)%5)+((j+63)%64);
    U l=c[left],r=c[right];
#pragma unroll
    for (U y=0;y<5;y++) {
        U bit=xor3(a[y],l,r),carry=maj(a[y],l,r);
        b[pi(x,y,j)]=bit;
        if (linked) {
            U p=4188+2*((5*x+y)*64+j);
            w[p]=bit; w[p+1]=carry;
        } else w[3844+5*t+y]=carry;
    }
    __syncthreads();
    if (linked) {
        // Single linked round. Its public bank is nonzero only on
        // the final phase. The clock uses three one-hot address chunks.
        U rc=0,prev=mask^w[3202],last=w[3225];
        if (!t) w[10588]=prev;
        if (t<5) {
            U cur=0,next=0;
            for (U i=0;i<24;i++) {
                if ((i>>t)&1) cur^=w[3202+i];
                if ((((i+1)%24)>>t)&1) next^=w[3202+i];
            }
            w[13789+2*t]=cur; w[13790+2*t]=next;
        }
        if (!x) for (U i=0;i<24;i++) if ((RC[i]>>j)&1) rc^=w[3202+i];
        for (U y=0;y<5;y++) {
            U i=t+320*y,u=b[i],p=b[320*y+64*((x+1)%5)+j],q=b[320*y+64*((x+2)%5)+j];
            U prod=(~p)&q,key=y ? 0:rc,z=xor3(u,prod,key),pub=w[2+i];
            w[7388+2*i]=z; w[7389+2*i]=maj(u,prod,key);
            w[10589+2*i]=a[y]&prev; w[10590+2*i]=z^pub;
            v[i]=mask^p^q;
            v[1600+2*i]=a[y]^prev; v[1601+2*i]=z^last;
            if ((z&last)!=pub) atomicOr(invalid,1u);
        }
        if (t<count) {
            const U *desc=checks+3*t;
            U seen=0,bad=0;
            for (U i=0;i<desc[1];i++) {
                U bit=w[desc[0]+i];
                bad|=bit&(i<desc[2]?seen:FULL);
                seen|=bit;
            }
            if (bad || seen!=mask) atomicOr(invalid,1u);
        }
        return;
    }
    for (U round=0;round<24;round++) {
        U bank=5444+4160*round;
        U vi=round==0 ? 320+11*t:
            3840+2240*(round-1)+6*t+5*(x<3 ? 0:x==3 ? j:64);
        U p[5],u[5];
        col=0;
#pragma unroll
        for (U y=0;y<5;y++) {
            U i=t+320*y;
            U m=b[320*y+64*((x+1)%5)+j],n=b[320*y+64*((x+2)%5)+j];
            u[y]=b[i]^(i<64 && ((RC[round]>>j)&1) ? mask:0);
            p[y]=(~m)&n;
            col^=u[y]^p[y];
            U off=round==23 ? 3840+2240*22+384*y+t+(x<3 ? 0:x==3 ? j:64) :
                vi+1+(round==0 || x==3 ? 2*y:y);
            // A nonliteral left input contributes its own bit check.
            // After the first round, only the x=4 lane is virtual.
            if (round==0 || x==3) {
                v[off++]=round==0 ? m:mask^m;
            }
            v[off]=mask^m^n;
            if (round==23) {
                w[bank+i]=u[y]&p[y];
                if ((u[y]^p[y])!=w[2+i]) atomicOr(invalid,1u);
            }
        }
        if (round==23) break;
        w[bank+t]=col;
        c[t]=col;
        __syncthreads();
        l=c[left]; r=c[right];
        U delta=l^r,base=bank+320+12*t;
        w[base]=l&r; v[vi]=delta;
#pragma unroll
        for (U y=0;y<5;y++) {
            a[y]=xor3(u[y],p[y],delta);
            b[pi(x,y,j)]=a[y];
            w[base+1+2*y]=maj(u[y],p[y],delta);
            if (y<4) w[base+2+2*y]=a[y];
        }
        U m=maj(a[0],a[1],a[2]),n=maj(a[3],a[4],mask^delta);
        U z=maj(xor3(a[0],a[1],a[2]),xor3(a[3],a[4],mask^delta),mask);
        w[base+10]=xor3(m,n,z); w[base+11]=maj(m,n,z);
        __syncthreads();
    }
}
} // namespace srel
