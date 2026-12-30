// Three stages leave eight degree-eight factors per ring.
layout(local_size_x=128) in;
#define U uint64_t
const U Q=(1ul<<36)-303ul,mask36=(1ul<<36)-1ul,mask18=(1ul<<18)-1ul;
const U root[16]=U[16](1ul, 56092626265ul, 21210497371ul, 7298684824ul, 14563349442ul, 14450406038ul, 34007304933ul, 16578886362ul, 68719476432ul, 12626850168ul, 47508979062ul, 61420791609ul, 54156126991ul, 54269070395ul, 34712171500ul, 52140590071ul);
U reduceQ(U x){
    x=(x&mask36)+(x>>36)*303ul;
    x=(x&mask36)+(x>>36)*303ul;
    return min(x,x-Q);
}
U mergeQ(U lo,U mid,U hi){
    return reduceQ(lo+((mid&mask18)<<18)+(hi+(mid>>18))*303ul);
}
U mulQ(U a,U b){
    U x=a&mask18,y=a>>18,z=b&mask18,w=b>>18;
    return mergeQ(x*z,x*w+y*z,y*w);
}
#if defined(QFORWARD) || defined(QINVERSE)
#ifdef QFORWARD
IN(0,int,src);
#else
IN(0,U,src);
#endif
OUT(1,U,dst);
shared U temp[128];
void main(){
    uint at=I+G.y*gl_NumWorkGroups.x*128;
    if(at>=pc.size)return;
#ifdef QFORWARD
    int k=src[pc.pad+at];
    temp[L]=k<0?U(int64_t(k)+int64_t(Q)):U(k);
#else
    U sum=0;
    for(uint j=0;j<pc.step;j++)sum+=src[j*pc.size+at];
    temp[L]=reduceQ(sum);
#endif
    for(uint z=0;z<3;z++){
        barrier();
        if(L<64){
#ifdef QFORWARD
            uint level=z;
#else
            uint level=2-z;
#endif
            uint halfLen=32>>level,idx=L+(L/halfLen)*halfLen;
            uint e=(1+2*(bitfieldReverse((L%32)/halfLen)>>(31-level)>>1))*(halfLen/8);
            U a=temp[idx],b=temp[idx+halfLen];
#ifdef QFORWARD
            b=mulQ(b,root[e]);
#endif
            temp[idx]=min(a+b,a+b-Q);
            U diff=min(a-b,a+Q-b);
#ifdef QINVERSE
            diff=mulQ(diff,root[16-e]);
#endif
            temp[idx+halfLen]=diff;
        }
    }
    barrier();
#ifdef QFORWARD
    dst[at]=temp[L];
#else
    dst[at]=mulQ(temp[L],Q-(Q-1)/8);
#endif
}
#endif
#ifdef QMAC
// Reuse one key product row across adjacent columns. Each 18-bit pair
// contributes at most 2^36 to a limb, with at most 2*8*1024 terms.
IN(0,U,x);IN(1,U,key);OUT(2,U,part);
// Dispatch one workgroup per four columns and 128 output coefficients.
#define TILE 4
void main(){
    uint first=(G.x/10)*TILE,k=(G.x%10)*128+L,job=k/8;
    U lo[TILE],mid[TILE],hi[TILE];
    [[unroll]] for(uint i=0;i<TILE;i++)lo[i]=mid[i]=hi[i]=0;
    for(uint r=G.y;r<pc.size;r+=pc.step){
        uint base=(job*pc.size+r)*16+8+k%8;
        uint start=(first*pc.size+r)*64+(k&56);
        [[unroll]] for(uint j=0;j<8;j++){
            U b=key[base-j];
            uint s=uint(b)&262143u,t=uint(b>>18);
            [[unroll]] for(uint i=0;i<TILE;i++){
                U a=x[start+j+min(i,pc.tiles/1280-1-first)*pc.size*64];
                uint u=uint(a)&262143u,v=uint(a>>18);
                lo[i]+=U(u)*s;
                mid[i]+=U(u+v)*(s+t);
                hi[i]+=U(v)*t;
            }
        }
    }
    [[unroll]] for(uint i=0;i<TILE;i++)
        if((first+i)*1280<pc.tiles)
            part[G.y*pc.tiles+(first+i)*1280+k]=mergeQ(lo[i],mid[i]-lo[i]-hi[i],hi[i]);
}
#endif
