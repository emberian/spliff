// A wave traces 32 records, with one lane per bit position. Each uint
// holds a plane of 32 independent evaluations. The gate indices follow
// circuit.hpp, including the two wires of the seven-input counter.
layout(local_size_x=256) in;
IN(0,uint,io); OUT(1,uint,w); OUT(2,uint,v); OUT(3,uint,bad);
#define lane gl_SubgroupInvocationID
#define unit (G.x*8+gl_SubgroupID)
shared uvec2 planes[8][33];
#ifdef TRACESIMON
const uint record=384;
#elif defined(TRACEBLAKE)
const uint record=768;
#else
const uint record=512;
#endif
uint getPlane(uint bit){
    if(pc.step==16){
        uint i=unit*record+bit/2;
        return ((io[i]>>(16*(bit%2)))&65535)|(io[i+record/2]>>(16*(bit%2))<<16);
    }
    uint n=pc.step/32;
    return io[(unit/n*record+bit)*n+unit%n];
}
void scatter(uint i,uint x,uint y,uint stride){
    uint n=pc.step/32;
    if(pc.step==256){
        // Transpose eight 32-bit slices to coalesced gate-major stores.
        barrier();
        planes[gl_SubgroupID][lane]=uvec2(x,y);
        barrier();
        uvec2 z=planes[L%8][L/8];
        uint j=G.x*pc.tiles+(i-lane*stride+L/8*stride)*8+L%8;
        w[j]=z.x;
        v[j]=z.y;
    }else if(pc.step==16){
        // The two halves of each word belong to different columns.
        w[unit*pc.size+i]=x;
        v[unit*pc.size+i]=y;
    }else{
        uint j=unit/n*pc.tiles+i*n+unit%n;
        w[j]=x;
        v[j]=y;
    }
}
void emit(uint i,uint x,uint y){scatter(i,x,y,1);}
uint bitPlane(uint x){return 0u-((x>>lane)&1);}
uint majority(uint a,uint b,uint c){return (a&b)|((a^b)&c);}
uint rr(uint x,uint i){return subgroupShuffle(x,(lane+i)%32);}
uint up(uint x){uint z=rr(x,31);return lane==0?0:z;}
void checkPlane(uint x,uint bit){
    if(x!=getPlane(bit))atomicOr(bad[0],1u);
}
#ifndef TRACESIMON
const uint iv[8]={0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                  0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
// Compose affine Boolean maps c -> gen ^ (prop & c) in a prefix scan.
uint scanCarry(uint gen,uint prop){
    [[unroll]] for(uint k=1;k<32;k*=2){
        uvec2 a=subgroupShuffle(uvec2(gen,prop),(lane-k)&31);
        gen^=lane>=k?prop&a.x:0;
        prop&=a.y;
    }
    return gen;
}
uint addWord(uint a,uint b,uint gate){
    uint c=scanCarry(a&b,a^b);
    uint x=a^b^up(c);
    emit(gate+lane,c,x);
    return x;
}
#endif
#ifdef TRACESHA
IN(4,uint,rc);
uint sigma(uint x,uint a,uint b,uint c,bool shift,uint gate){
    uint u=rr(x,a),v0=rr(x,b),t=rr(x,c);
    if(shift&&lane+c>=32)t=0;
    uint y=u^v0^t;
    emit(gate+lane,majority(u,v0,t),y);
    return y;
}
uint counter(uint a,uint b,uint c,uint d,uint e,uint gate){
    // Carry-save addition followed by one prefix adder. The number of
    // carries crossing each bit is invariant under this reassociation.
    uint q0=majority(a,b,c),s=a^b^c;
    uint q1=majority(s,d,e),t=s^d^e;
    uint x=up(q0),y=up(q1);
    uint q2=majority(x,y,t),u=x^y^t,z=up(q2);
    uint q3=scanCarry(u&z,u^z),sum=u^z^up(q3);
    // For the original delayed high wire, C[i] = lo[i] + 2 hi[i]
    // + hi[i-1]. At C=2 the high wire toggles, otherwise it is
    // determined by C alone. Recover that recurrence in parallel.
    uint p=q0^q1,q=q2^q3,h=q0&q1,k=q2&q3;
    uint two=h^k^(p&q);
    uint hi=scanCarry(two|(h&k),two&~(p^q));
    uint lo=p^q^up(hi);
    scatter(gate+2*lane,lo,lo,2);
    scatter(gate+2*lane+1,hi,sum,2);
    return sum;
}
void main(){
    uint msg[16],state[8];
    [[unroll]] for(uint i=0;i<8;i++){
        state[i]=bitPlane(iv[i]);
        msg[i]=getPlane(i*32+lane);
        emit(i*32+lane,msg[i],msg[i]);
        msg[i+8]=bitPlane(i==0?0x80000000u:i==7?256u:0u);
    }
    for(uint i=0;i<64;i++){
        uint word;
        if(i<16){
            word=msg[0];
        }else{
            uint base=256+(i-16)*128;
            uint x=sigma(msg[1],7,18,3,true,base);
            uint y=sigma(msg[14],17,19,10,true,base+32);
            word=counter(msg[0],x,msg[9],y,0,base+64);
        }
        [[unroll]] for(uint j=0;j<15;j++)msg[j]=msg[j+1];
        msg[15]=word;
        uint base=6400+i*320;
        uint a=state[0],b=state[1],c=state[2],e=state[4],f=state[5],g=state[6];
        uint big1=sigma(e,6,11,25,false,base);
        scatter(base+32+lane*2,e&f,e^f,2);
        scatter(base+33+lane*2,~e&g,~e^g,2);
        uint tmp=counter(state[7],big1,(e&f)|(~e&g),word,bitPlane(rc[i]),base+96);
        uint big0=sigma(a,2,13,22,false,base+160);
        uint maj=majority(a,b,c);
        emit(base+192+lane,maj,a^b^c);
        uint s=addWord(big0,maj,base+224);
        uint en=addWord(state[3],tmp,base+256);
        uint an=addWord(tmp,s,base+288);
        [[unroll]] for(int j=7;j>0;j--)state[j]=state[j-1];
        state[0]=an;
        state[4]=en;
    }
    [[unroll]] for(uint j=0;j<8;j++)
        checkPlane(addWord(state[j],bitPlane(iv[j]),26880+j*32),256+j*32+lane);
}
#endif
#ifdef TRACESIMON
uvec2 rot(uvec2 x,uint n){
    uvec2 y=subgroupShuffle(x,(lane+n)&31);
    return ((lane+n)&32)!=0?y.yx:y;
}
void main(){
    uvec2 a=uvec2(getPlane(lane),getPlane(lane+32));
    uvec2 b=uvec2(getPlane(lane+64),getPlane(lane+96));
    uvec2 k0=uvec2(getPlane(lane+128),getPlane(lane+160));
    uvec2 k1=uvec2(getPlane(lane+192),getPlane(lane+224));
    for(uint j=0;j<2;j++){
        emit(32*j+lane,k0[j],k0[j]);
        emit(64+32*j+lane,k1[j],k1[j]);
    }
    uint base=128;
    for(uint r=0;r<68;r++){
        if(r>=2){
            uvec2 x=rot(k1,3),y=rot(k1,4),z=k0^x^y;
            [[unroll]] for(uint j=0;j<2;j++)
                emit(base+32*j+lane,majority(k0[j],x[j],y[j]),z[j]);
            uint i=(r-2)%62;
            uint bit=(i<32?0x192c0ef5u:0x3369f885u)>>(i%32);
            k0=k1;
            k1=z^uvec2(bitPlane(0xfffffffcu^(bit&1)),~0u);
            base+=64;
        }
        uvec2 x=rot(a,63),y=rot(a,56),p=x&y,t=rot(a,62),u=b^p^t,key=r==0?k0:k1;
        [[unroll]] for(uint j=0;j<2;j++){
            uint gate=base+3*(lane+32*j);
            scatter(gate,p[j],x[j]^y[j],3);
            scatter(gate+1,majority(b[j],p[j],t[j]),u[j],3);
            scatter(gate+2,u[j]&key[j],u[j]^key[j],3);
        }
        b=a;
        a=u^key;
        base+=192;
    }
    for(uint j=0;j<2;j++){
        checkPlane(a[j],256+32*j+lane);
        checkPlane(b[j],320+32*j+lane);
    }
}
#endif
#ifdef TRACEBLAKE
uint xr(uint a,uint b,uint n,uint gate){
    emit(gate+lane,a&b,a^b);
    return rr(a^b,n);
}
void main(){
    const uint perm[16]={2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
    uint msg[16],s[16];
    [[unroll]] for(uint i=0;i<16;i++){
        msg[i]=getPlane(i*32+lane);
        emit(i*32+lane,msg[i],msg[i]);
        s[i]=bitPlane(i<12?iv[i%8]:i==14?64u:i==15?11u:0u);
    }
    for(uint r=0;r<7;r++){
        [[unroll]] for(uint i=0;i<8;i++){
            uint j=i%4,o=i/4,k=4+(j+o)%4,l=8+(j+2*o)%4,m=12+(j+3*o)%4;
            [[unroll]] for(uint t=0;t<2;t++){
                uint base=512+((r*8+i)*2+t)*160;
                s[j]=addWord(addWord(s[j],s[k],base),msg[i*2+t],base+32);
                s[m]=xr(s[m],s[j],t==0?16:8,base+64);
                s[l]=addWord(s[l],s[m],base+96);
                s[k]=xr(s[k],s[l],t==0?12:7,base+128);
            }
        }
        uint tmp[16];
        [[unroll]] for(uint i=0;i<16;i++)tmp[i]=msg[perm[i]];
        [[unroll]] for(uint i=0;i<16;i++)msg[i]=tmp[i];
    }
    [[unroll]] for(uint i=0;i<8;i++)
        checkPlane(xr(s[i],s[8+i],0,18432+i*32),512+i*32+lane);
}
#endif
