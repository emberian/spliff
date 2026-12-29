// Compact native-field opening. Every table uses coefficient offsets,
// with aligned zero suffixes supplied by the host dispatch schedule.
#define S int64_t
F baseMul(F f,U x){return F(prod(f.a,x),prod(f.b,x),prod(f.c,x));}
U radix(U x){return ((x<<16)&P)|(x>>45);}
U radix8(U x){return ((x<<8)&P)|(x>>53);}
F nextDigit(F f){return F(radix(f.a),radix(f.b),radix(f.c));}
F advanceDigit(F f,bool small){
    return small?F(radix8(f.a),radix8(f.b),radix8(f.c)):nextDigit(f);
}
U fromInt(int x){return x<0?P-U(-x):U(x);}
U signedResidue(S v){return norm((U(v)&P)+U((v>>61)+S(P)));}
U collapse(S l,S h){
    U b=signedResidue(h);
    return norm(signedResidue(l)+((b<<31)&P)+(b>>30));
}
// The largest opening dot is 2048*130048 signed multiples per limb.
// Split at 31 bits so each partial sum fits in a signed 64-bit register.
struct Acc {i64vec3 lo; i64vec3 hi;};
Acc zeros(){return Acc(i64vec3(0),i64vec3(0));}
S signedProduct(int a,int b){
    int h,l;
    imulExtended(a,b,h,l);
    return S(packUint2x32(uvec2(l,h)));
}
void mac(inout Acc d,F f,int x){
    u64vec3 t=u64vec3(f.a,f.b,f.c);
    [[unroll]] for(uint j=0;j<3;j++){
        d.lo[j]+=signedProduct(int(t[j])&0x7fffffff,x);
        d.hi[j]+=signedProduct(int(t[j]>>31),x);
    }
}
F result(Acc d){
    return F(collapse(d.lo.x,d.hi.x),collapse(d.lo.y,d.hi.y),collapse(d.lo.z,d.hi.z));
}
#ifdef NORM
IN(0,int,y);OUT(1,uint,bad);
void main(){
    uint row=G.x*4+gl_SubgroupID;
    U sq=0;
    [[unroll]] for(uint k=0;k<8;k++){
        S t=y[row*256+k*32+gl_SubgroupInvocationID];
        sq+=U(t*t);
    }
    // 32*(bound+1) fits uint. Saturating each subtotal preserves
    // the rejection test even for a single out-of-range coordinate.
    uint total=subgroupAdd(uint(min(sq,U(pc.step+1))));
    if(subgroupElect()&&total>pc.step)atomicOr(bad[0],1u);
}
#endif
#ifdef AUX
IN(0,uint,g);OUT(1,int,dst);
void main(){
    if(I>=pc.size)return;
    uint i=I/pc.step,j=I%pc.step;
    int x=int(g[min(i,j)*pc.step+max(i,j)]);
    int low=bitfieldExtract(x,0,16);
    dst[pc.pad+2*I]=low;
    dst[pc.pad+2*I+1]=(x-low)>>16;
}
#endif
#ifdef SIGNS
IN(0,uint,raw);IN(1,F,weights);OUT(2,F,signs);
void main(){
    F s=zero;
    for(uint k=0;k<256;k++){
        uint at=k*4096+I/32;
        uint p=(raw[at]>>(I%32))&1,n=(raw[at+2048]>>(I%32))&1;
        if(p!=n)s=p!=0?add(s,weights[k]):sub(s,weights[k]);
    }
    signs[I]=s;
}
#endif
#if defined(BRIDGE) || defined(PACK)
// Tile the transpose so both the logical coefficient reads and the
// ring-index-first sumcheck writes run along consecutive addresses.
#ifdef BRIDGE
shared Pair tile[8*33];
#else
shared Pair tile[32*33];
#endif
void transposePair(uint j,Pair v){
    tile[(j/32)*33+j%32]=v;
}
#elif defined(MERGE)
IN(0,U,part);OUT(1,U,images);
void main(){
    U v=0;
    for(uint i=0;i<pc.size;i++)v=plus(v,part[(G.x*pc.size+i)*128+L]);
    images[I]=v;
}
#endif
#ifdef BRIDGE
IN(0,int,z);IN(1,F,signs);IN(2,F,wt);IN(3,F,bits);OUT(4,Pair,pairs);
void main(){
    uint first=G.x*256,B=pc.step/65536;
    for(uint j=L;j<256;j+=128){
        uint i=first+j;
        F f=mul(wt[i/65536],signs[i%65536]);
        if(i<pc.size)f=add(f,mul(wt[B+i%pc.tiles],wt[B+pc.tiles+i/pc.tiles]));
        F x=zero;
        if(pc.pad==0)x=bits[i];
        else{
            Acc d=zeros();
            for(uint t=0;t<pc.pad;t++)
                mac(d,wt[B+pc.tiles+pc.size/pc.tiles+t],z[t*pc.step+i]);
            x=result(d);
        }
        transposePair(j,Pair(x,f));
    }
    barrier();
    for(uint j=L;j<256;j+=128)
        pairs[(first/65536)*65536+j/8*2048+(first%65536)/32+j%8]=tile[(j%8)*33+j/8];
}
#endif
#ifdef SIDE
// Negative projection term, Gram product minus the linear diagonal,
// followed by the short Libra and dummy weights.
IN(0,F,wt);OUT(1,F,q);
void main(){
    uint i=I,B=pc.size,K=pc.step,ny=B*K*256;
    uint at=K+B+256,u=at+2*K;
    if(i<ny){
        uint j=i/256;
        q[pc.pad+i]=mul(mul(wt[j/B],wt[K+j%B]),wt[K+B+i%256]);
    }else if(i<ny+pc.tiles){
        uint g=i-ny,a=g/K,b=g%K;
        F w=mul(wt[at+a],wt[at+K+b]);
        if(a==b)w=sub(w,mul(wt[u+1],wt[at+a]));
        w=mul(w,wt[u]);
        q[pc.pad+ny+2*g]=w;
        q[pc.pad+ny+2*g+1]=nextDigit(w);
    }
}
#endif
#ifdef CHECKSIDE
IN(0,int,x);IN(1,F,q);OUT(2,F,partial);
shared F sums[128];
void main(){
    Acc d=zeros();
    for(uint j=I;j<pc.size;j+=128*gl_NumWorkGroups.x)
        mac(d,q[pc.pad+j],x[pc.pad+j]);
    sums[L]=result(d);
    for(uint k=64;k>0;k/=2){
        barrier();
        if(L<k)sums[L]=add(sums[L],sums[L+k]);
    }
    if(L==0)partial[G.x]=sums[0];
}
#endif
#ifdef OPENROW
IN(0,int,x);IN(1,F,row);OUT(2,F,v);
void main(){
    uint col=I/32;
    if(col>=pc.step)return;
    Acc d=zeros();
    for(uint j=G.y;j<pc.size;j+=pc.tiles)
        mac(d,row[j],x[(col*pc.size+j)*32+I%32]);
    v[G.y*pc.step*32+I]=result(d);
}
#endif
#ifdef MERGEROW
IN(0,F,x);OUT(1,F,v);
void main(){
    if(I>=pc.size)return;
    F s=zero;
    for(uint i=0;i<pc.step;i++)s=add(s,x[i*pc.size+I]);
    v[I]=s;
}
#endif
#ifdef ROWTABLE
IN(0,F,row);OUT(1,F,lut);
void main(){
    F s=zero;
    [[unroll]] for(uint j=0;j<8;j++)
        if((I&(1<<j))!=0)s=add(s,row[I/256*8+j]);
    lut[I]=s;
}
#endif
#ifdef ROTATE
IN(0,int,c);OUT(1,uint,rot);
void main(){
    uint j=I%32,base=I/256*32,k=I/32%8*4,word=0;
    [[unroll]] for(uint t=0;t<4;t++){
        int v=c[base+((j-k-t)&31)];
        word|=(uint(j<k+t?-v:v)&255)<<(8*t);
    }
    rot[I]=word;
}
#endif
#ifdef COMBINEZ
// Signed negacyclic convolution. Each subgroup owns one output ring.
IN(0,int,x);IN(1,int,c);OUT(2,int,z);
void main(){
    // At most 32 * 32 * 8 * 130048 per partial.
    int acc=0;
    for(uint i=G.y;i<pc.size;i+=pc.tiles){
        int a=x[i*pc.step+I],d=c[i*32+I%32];
        int dot=0;
        [[unroll]] for(uint k=0;k<32;k++){
            int f=subgroupShuffle(d,(I-k)&31);
            dot+=(k<=I%32?f:-f)*subgroupBroadcast(a,k);
        }
        acc+=dot;
    }
    z[G.y*pc.step+I]=acc;
}
#endif
#ifdef FOLDSUM
IN(0,int,part);OUT(1,S,z);
void main(){
    S s=0;
    for(uint i=0;i<pc.size;i++)s+=part[i*pc.step+I];
    z[I]=s;
}
#endif
#ifdef POLY
// Pull the short ring challenges back over all K input columns.
IN(0,int,c);IN(1,int,alpha);OUT(2,int,poly);
void main(){
    uint i=I/32,col=i/pc.step;
    if(i>=pc.size)return;
    int s=0;
    for(uint t=0;t<pc.tiles;t++){
        int a=bitfieldExtract(alpha[(col/4)*pc.tiles+t],int(8*(col%4)),8);
        s+=a*c[(t*pc.step+i%pc.step)*32+I%32];
    }
    poly[I]=s;
}
#endif
#ifdef IMGQ
IN(0,int,c);IN(1,F,w);OUT(2,F,q);
void main(){
    Acc d=zeros();
    uint col=pc.step+G.x;
    [[unroll]] for(uint k=0;k<32;k++){
        int v=c[col*32+((k-L)&31)];
        mac(d,w[(L&96)+k],k<L%32?v:-v);
    }
    F f=result(d);
    for(uint j=0;j<pc.tiles;j++){
        q[pc.pad+I*pc.tiles+j]=f;
        f=advanceDigit(f,pc.tiles==8);
    }
}
#endif
#ifdef EVALQ
IN(0,int,c);IN(1,F,y);IN(2,F,coeff);OUT(3,F,q);IN(4,F,columns);
void main(){
    if(I>=pc.size)return;
    Acc d=zeros();
    for(uint k=0;k<32;k++){
        int v=c[(I&~31u)+((k-I)&31)];
        mac(d,y[k],k<I%32?-v:v);
    }
    F v;
    if(pc.step!=0)v=mul(coeff[I%pc.step],columns[I/pc.step]);
    else v=coeff[I];
    F f=sub(mul(y[32],v),result(d));
    for(uint j=0;j<3;j++){
        F a=f;
        for(uint k=0;k<pc.tiles;k++){
            q[pc.pad+(I*3+j)*pc.tiles+k]=a;
            a=advanceDigit(a,pc.tiles==8);
        }
        f=F(norm(f.c*5ul),f.a,f.b);
    }
}
#endif
#ifdef RESETQ
IN(0,U,key);IN(1,F,w);IN(2,F,y);IN(3,F,row);OUT(4,F,q);
void main(){
    F f=mul(row[I/32],y[I%32]);
    for(uint k=0;k<128;k++){
        U a=key[(I/32)*128+(k&96)+((k-I)&31)];
        F t=baseMul(w[k],a);
        f=(k%32<I%32)?sub(f,t):add(f,t);
    }
    for(uint j=0;j<pc.tiles;j++){
        q[pc.pad+I*pc.tiles+j]=f;
        f=advanceDigit(f,pc.tiles==5);
    }
}
#endif
#ifdef DIGITINTERP
// At nonterminal levels the first round reads signed digits directly.
// Only its half-size interpolant needs a ring-major pair table.
IN(0,int,x); IN(1,F,q); OUT(2,Pair,pairs);
shared Pair tile[16*33];
void main(){
    for(uint j=L;j<512;j+=128){
        uint i=G.x*1024+j/32*64+j%32;
        int a=x[i],b=x[i+32];
        F r=F(pc.ra,pc.rb,pc.rc);
        F f=baseMul(r,fromInt(b-a));
        f.a=plus(f.a,fromInt(a));
        tile[j+j/32]=Pair(f,lerp3(q[i],q[i+32],r));
    }
    barrier();
    uint first=G.x*512;
    for(uint j=L;j<512;j+=128)
        pairs[(first/pc.size)*pc.size+j/16*(pc.size/32)+(first%pc.size)/32+j%16]
            =tile[(j%16)*33+j/16];
}
#endif
#ifdef PACK
IN(0,int,x);IN(1,F,q);OUT(2,Pair,pairs);
void main(){
    uint first=G.x*1024;
    for(uint j=L;j<1024;j+=128){
        uint i=first+j,col=i/pc.size,k=i%pc.size;
        int v=k<pc.tiles?x[col*pc.step+k]:0;
        F wt=k<pc.pad?q[col*pc.pad+k]:zero;
        transposePair(j,Pair(F(fromInt(v),0,0),wt));
    }
    barrier();
    for(uint j=L;j<1024;j+=128)
        pairs[(first/pc.size)*pc.size+j/32*(pc.size/32)+(first%pc.size)/32+j%32]
            =tile[(j%32)*33+j/32];
}
#endif
#ifdef BANKQ
IN(0,F,wt);OUT(1,F,q);
void main(){
    if(I>=pc.size)return;
    F f=wt[I];
    for(uint j=0;j<3;j++){
        F a=f;
        for(uint k=0;k<8;k++){
            q[I*24+j*8+k]=a;
            a=advanceDigit(a,true);
        }
        f=F(norm(f.c*5ul),f.a,f.b);
    }
}
#endif
#ifdef TARGET
IN(0,uint,g); IN(1,Pair,wt); IN(2,F,gamma); OUT(3,F,outcome);
void main(){
    // Each column contains at most 27,136 * (65,536/K) ones.
    // Even K maximal entries times a 32-bit limb fit in signed 64 bits.
    Acc d=zeros();
    for(uint j=0;j<pc.size;j++){
        uint p=min(I,j)*pc.size+max(I,j);
        mac(d,wt[j].y,int(g[p]));
    }
    F diagonal=baseMul(gamma[0],g[I*pc.size+I]);
    outcome[I]=mul(wt[I].x,sub(result(d),diagonal));
}
#endif
