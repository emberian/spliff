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
// A lane evaluates one binary polynomial at eight neighbouring leaves.
// Transpose in shared memory. The new lane owns a column and frequency
// and consumes four rings per dot product, for all ranks.
layout(local_size_x=128) in;
IN(0,uint,wt); IN(1,uvec4,key); IN(2,uint,lut); IN(3,uvec2,tw); OUT(4,uint,part);
shared uint table[1024];
shared uint tile[8][16][8];
uint plane(uvec4 x,uint b) {
    x = (x >> b) & 255;
    return x.x|(x.y<<8)|(x.z<<16)|(x.w<<24);
}
uint finish(uint a[7], uint p) {
    uint64_t lo=a[0]+(uint64_t(a[1])<<8)+(uint64_t(a[2])<<16)+(uint64_t(a[3])<<24);
    uint64_t high=a[4]+(uint64_t(a[5])<<8)+(uint64_t(a[6])<<16)+(lo>>32);
    uint m=0x80000000u-p;
    uint64_t z=uint(lo)+high*(2*m);
    z=(z&0x7ffffffful)+(z>>31)*m;
    return red(uint(z&0x7ffffffful)+uint(z>>31)*m,p);
}
void main(){
    uint f=G.x,p=prime(G.y),group=G.y*32+f,col=G.z*16;
    uint acc[RANK][7];
    [[unroll]] for(uint i=0;i<RANK;i++)
        [[unroll]] for(uint k=0;k<7;k++)acc[i][k]=0;
    for(uint j=L;j<1024;j+=128)table[j]=lut[group*1024+j];
    barrier();
    for(uint b=0;b<pc.size;b+=8){
        uint v[8];
        [[unroll]] for(uint i=0;i<8;i++){
            uint ix=wt[(((col/256)*pc.size+b+L/16)*8+i)*256+col%256+L%16];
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
        barrier();
        [[unroll]] for(uint i=0;i<8;i++)tile[i][L%16][L/16]=v[i];
        barrier();
        [[unroll]] for(uint t=0;t<2;t++){
            uvec4 x;
            [[unroll]] for(uint j=0;j<4;j++)x[j]=tile[L%8][L/8][4*t+j];
            uvec4 y=uvec4(plane(x,0),plane(x,8),plane(x,16),plane(x,24));
            [[unroll]] for(uint h=0;h<RANK;h++){
                uvec4 k=key[(((group*(pc.size/4)+b/4+t)*RANK+h)*8)+L%8];
                [[unroll]] for(uint i=0;i<4;i++)
                    [[unroll]] for(uint j=0;j<4;j++)
                        acc[h][i+j]+=dotPacked4x8EXT(y[i],k[j]);
            }
        }
    }
    [[unroll]] for(uint h=0;h<RANK;h++)
        part[((col+L/8)*2*RANK+G.y*RANK+h)*256+f*8+L%8]=finish(acc[h],p);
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
