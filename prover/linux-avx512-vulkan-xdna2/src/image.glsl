// Each wave contracts a tile of columns against nine public products.
// Reuse the four disjoint populations for the five summed products.
// Each byte is <= 4 * 2 * (1+2+4+8) = 120. A complete dot is
// at most 2048 * 120 * 255 < 2^26, with no inter-byte carries.
#if defined(BMAC) || defined(ONEREAD)
#ifdef ONEREAD
// A single workgroup owns eight entire columns. Its 21 waves
// consume a common strip and each evaluate a different high factor.
layout(local_size_x=672) in;
const uint rows=8;
shared uvec4 panel[8*32];
#else
layout(local_size_x=128) in;
const uint rows=8;
shared uvec4 panel[32*32];
#endif
IN(0,uvec4,src); IN(1,uvec4,key); OUT(2,uint64_t,terms);
uint populations(uvec4 w,uint m,uint t){
    uvec4 p;
    if(t<4)p=uvec4(bitCount(w&m));
    else {
        uint i=uint(findLSB(m));
        uvec4 b=((w&m)>>i);
        // Gather one bit from each nibble in each half-word. The bit
        // weights are 8,4,2,1 at 1/2 and 1,2,4,8 at both signed twos.
        uvec4 x=t==6?(b*0x8421u>>12):(b*0x249u>>9);
        p=(x&15)+((x>>16)&15);
    }
    return p.x|(p.y<<8)|(p.z<<16)|(p.w<<24);
}
void main(){
    uint wave=gl_SubgroupID,lane=gl_SubgroupInvocationID;
#ifdef ONEREAD
    uint high=wave,col=G.x*8,group=G.x/4*21+high,base=col%32;
#else
    uint high=G.x%21,col=G.x/21*32,group=G.x,base=wave*8;
#endif
    uint mask=key[high/4][high%4];
    uint flip=key[8+high/4][high%4],t0=high%7;
    uint acc[rows][9];
    [[unroll]] for(uint i=0;i<rows;i++)
        [[unroll]] for(uint t=0;t<9;t++)acc[i][t]=0;
    for(uint r=0;r<512;r+=32){
        barrier();
#ifdef ONEREAD
        if(L<256)panel[L]=src[(col+L/32)*512+r+L%32];
#else
        [[unroll]] for(uint id=L;id<32*32;id+=128){
            uvec4 w=(src[(col+id/32)*512+r+id%32]&mask)^flip;
            panel[id]=uvec4(populations(w,0x11111111u,t0),populations(w,0x22222222u,t0),
                            populations(w,0x44444444u,t0),populations(w,0x88888888u,t0));
        }
#endif
        barrier();
        [[dont_unroll]] for(uint k=0;k<32;k+=4){
#ifdef ONEREAD
            uvec4 w=(panel[lane/4*32+k+lane%4]&mask)^flip;
            uvec4 p=uvec4(populations(w,0x11111111u,t0),populations(w,0x22222222u,t0),
                          populations(w,0x44444444u,t0),populations(w,0x88888888u,t0));
#endif
            uvec4 b[9];
            [[unroll]] for(uint t=0;t<9;t++)
                b[t]=key[512+((high*9+t)*128+(r+k)/4)*32+lane];
            [[unroll]] for(uint j=0;j<4;j++){
                [[unroll]] for(uint i=0;i<rows;i++){
#ifdef ONEREAD
                    uvec4 u=subgroupBroadcast(p,4*i+j);
#else
                    uvec4 u=panel[(wave*8+i)*32+k+j];
#endif
                    uint a[9]={u.x,u.y,u.x+u.y,u.z,u.w,u.z+u.w,u.x+u.z,u.y+u.w,u.x+u.y+u.z+u.w};
                    [[unroll]] for(uint t=0;t<9;t++)
                        acc[i][t]+=dotPacked4x8EXT(a[t],b[t][j]);
                }
            }
        }
    }
    const uint64_t modp=(1ul<<61)-1ul;
    [[unroll]] for(uint i=0;i<rows;i++){
        [[unroll]] for(uint t=0;t<9;t++){
            uint shift=8*(lane/4);
            uint64_t x=acc[i][t];
            x=((x<<shift)&modp)+(x>>(61-shift));
            x+=packUint2x32(subgroupShuffleXor(unpackUint2x32(x),4));
            x+=packUint2x32(subgroupShuffleXor(unpackUint2x32(x),8));
            x+=packUint2x32(subgroupShuffleXor(unpackUint2x32(x),16));
            x=(x&modp)+(x>>61);
            if(lane<4){
                uvec4 c=key[128+(high*9+t)*2+lane/2];
                uint64_t y=packUint2x32((lane&1)==0?c.xy:c.zw);
                x=min(x,x-modp);
                terms[((group*9+t)*32+base+i)*4+lane]=min(x-y,x+modp-y);
            }
        }
    }
}
#endif

#ifdef IMAGE
// Interpolate the high factors modulo Z^8+1, then the two low
// factors as a pair of cubics. Carry degrees 4..6 into the next Z.
IN(0,U,terms); IN(1,uint,key); OUT(2,ivec4,digits);
shared U tile[7][8][33];
ivec4 splitDigits(U x){
    int a=bitfieldExtract(int(x),0,16);
    x=(x-a)>>16;
    int b=bitfieldExtract(int(x),0,16);
    x=(x-b)>>16;
    int c=bitfieldExtract(int(x),0,16);
    return ivec4(a,b,c,int((x-c)>>16));
}
void main(){
    uint z=L/32,lane=L%32;
    uint start=(G.x*189*32+G.y*8)*4+lane;
    U v[9];
    [[unroll]] for(uint j=0;j<9;j++)v[j]=0;
    for(uint m=key[320+z];m!=0;m&=m-1){
        uint h=findLSB(m);
        int sign=int(key[64+z*32+h]);
        uint f=uint(abs(sign));
        [[unroll]] for(uint j=0;j<9;j++){
            U x=terms[start+(h*9+j)*128];
            U lo=wide(uint(x),f),hi=wide(uint(x>>32),f);
            U a=norm(lo)+((hi&0x1ffffffful)<<32)+(hi>>29);
            v[j]=norm(v[j]+(sign<0?3*P-a:a));
        }
    }
    U a=norm(v[2]+2*P-v[0]-v[1]),b=norm(v[5]+2*P-v[3]-v[4]),c=norm(v[8]+2*P-v[6]-v[7]);
    tile[0][z][lane]=v[0];
    tile[1][z][lane]=a;
    tile[2][z][lane]=norm(v[1]+v[6]+2*P-v[0]-v[3]);
    tile[3][z][lane]=norm(c+2*P-a-b);
    tile[4][z][lane]=norm(v[3]+v[7]+2*P-v[1]-v[4]);
    tile[5][z][lane]=b;
    tile[6][z][lane]=v[4];
    barrier();
    for(uint j=0;j<4;j++){
        uint row=z*4+j,h=lane/4,k=lane%4;
        U x=tile[k][h][row];
        if(k<3){
            U carry=tile[4+k][(h+7)%8][row];
            x=h==0?minus(x,carry):plus(x,carry);
        }
        digits[(G.x*32+G.y*8+row/4)*128+row%4*32+lane]=splitDigits(x);
    }
}
#endif
