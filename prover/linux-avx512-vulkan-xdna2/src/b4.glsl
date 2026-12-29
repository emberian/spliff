#ifdef COMMIT7
#define COMMIT
#define RANK 7
#endif
#ifdef COMMIT8
#define COMMIT
#define RANK 8
#endif
uint red(uint x,uint p){return min(x,x-p);}
uint hi(uint x,uint y){uint a,b;umulExtended(x,y,a,b);return a;}
uint mulp(uint x,uvec2 a,uint p){return red(x*a.x-hi(x,a.y)*p,p);}
uint prime(uint i){return i==0?2147483137u:2147478017u;}

#ifdef SWIZZLE
layout(local_size_x=256) in;
IN(0,uint,w); OUT(1,uint,wt);
// Transpose a 32-ring x 8-column block before coalesced stores.
shared uint tr[8][32][9];
void main(){
    uint c=G.z*256+G.y*8+L/32,r=G.x*32+L%32;
    uint a[8];
    [[unroll]] for(uint j=0;j<8;j++)a[j]=w[(c*pc.size+r)*8+j];
    [[unroll]] for(uint s=0;s<8;s++){
        // W is in four contiguous cosets of X^4. Gather the even
        // or odd coefficients of each coset into one NTT octant.
        uint x=0;
        [[unroll]] for(uint j=0;j<2;j++){
            uint v=(a[2*(s%4)+j]>>(s/4))&0x55555555u;
            v=(v|(v>>1))&0x33333333u;
            v=(v|(v>>2))&0x0f0f0f0fu;
            v=(v|(v>>4))&0x00ff00ffu;
            x|=((v|(v>>8))&65535u)<<(16*j);
        }
        // The four lookup tables index h mod 4, then h / 4.
        uint packed=0;
        [[unroll]] for(uint j=0;j<8;j++){
            uint bits=(x>>(4*j))&15;
            packed|=((bits*0x00204081u)&0x01010101u)<<j;
        }
        tr[s][L%32][L/32]=packed;
    }
    barrier();
    [[unroll]] for(uint s=0;s<8;s++)
        wt[(((G.z*pc.size+G.x*32+L/8)*8+s)*256)+G.y*8+L%8]=tr[s][L/8][L%8];
}
#endif

#ifdef COMMIT
layout(local_size_x=256) in;
IN(0,uint,wt); IN(1,uint,key); IN(2,uint,lut); IN(3,uvec2,tw); OUT(4,uint,part);
shared uvec2 a[64*RANK];
shared uint table[1024];
void main(){
    uint f=G.x,p=prime(G.y),group=G.y*32+f;
    uint beg=0,end=pc.size;
    uint acc[8*RANK];
    [[unroll]] for(uint i=0;i<8*RANK;i++)acc[i]=0;
    for(uint j=L;j<1024;j+=256)table[j]=lut[group*1024+j];
    for(uint b=beg;b<end;b+=8){
        barrier();
        for(uint k=L;k<64*RANK;k+=256){
            uint s=key[(group*pc.size+b)*(8*RANK)+k];
            a[k]=uvec2(hi(s,p)+uint(s!=0),s);
        }
        barrier();
        [[dont_unroll]] for(uint j=0;j<8;j++){
            uint v[8];
            [[unroll]] for(uint i=0;i<8;i++){
                uint ix=wt[((G.z*pc.size+b+j)*8+i)*256+L];
                v[i]=red(table[ix&255]+table[256+((ix>>8)&255)],p)+
                     red(table[512+((ix>>16)&255)]+table[768+(ix>>24)],p);
            }
            [[unroll]] for(uint len=4;len>0;len>>=1){
                [[unroll]] for(uint q=0;q<4;q++){
                    uint i=(q/len)*len+q;
                    uvec2 z=tw[G.y*256+(256+f*8+i)/(2*len)];
                    uint x=red(v[i],p),y=mulp(v[i+len],z,p);
                    v[i]=x+y;v[i+len]=x+p-y;
                }
            }
            [[unroll]] for(uint i=0;i<8*RANK;i++)
                acc[i]=red(acc[i]+mulp(v[i/RANK],a[j*(8*RANK)+i],p),p);
        }
    }
    [[unroll]] for(uint i=0;i<8*RANK;i++)
        part[((G.z*256+L)*2*RANK+G.y*RANK+i%RANK)*256+f*8+i/RANK]=acc[i];
}
#endif

#ifdef B4INV
layout(local_size_x=256) in;
IN(0,uint,inputNTT);IN(1,uvec2,itw);OUT(2,int,cm);
shared uint a[256];
void main(){
    uint primeId=G.y/pc.size,p=prime(primeId),offset=(G.x*(2*pc.size)+G.y)*256;
    a[L]=inputNTT[offset+L];
    for(uint d=1;d<=128;d*=2){
        barrier();
        if(L<128){
            uint i=L+(L/d)*d;
            uint x=a[i],y=a[i+d];
            a[i]=red(x+y,p);
            a[i+d]=mulp(x+p-y,itw[primeId*256+128/d+L/d],p);
        }
    }
    barrier();
    uint v=mulp(a[(L%64)*4+L/64],itw[primeId*256],p);
    cm[offset+L]=int(v)-int(v>p/2?p:0);
}
#endif
