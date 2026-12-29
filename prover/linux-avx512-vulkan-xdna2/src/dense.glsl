// Assemble the rotated public columns once in a signed byte basis.
// For B = sum 128 * 256^k the signed bytes of ((x+B) mod P) xor B
// reconstruct x modulo P, including the negacyclic sign.
#ifdef PREPARE
layout(local_size_x=128) in;
IN(0,uint64_t,key);OUT(1,uint,rot);
void main(){
    uint k=G.x%8*4,j=L%32;
    uint64_t bias=0x8080808080808080ul,modp=(1ul<<61)-1ul;
    uint bytes[8];
    [[unroll]] for(uint b=0;b<8;b++)bytes[b]=0;
    [[unroll]] for(uint i=0;i<4;i++){
        uint64_t x=key[(G.x/8)*128+(L&96)+((j-k-i)&31)];
        x=(j<k+i?modp-x:x)+(bias%modp);
        x=min(x,x-modp)^bias;
        [[unroll]] for(uint b=0;b<8;b++)
            bytes[b]|=(uint(x>>(b*8))&255)<<(8*i);
    }
    [[unroll]] for(uint b=0;b<8;b++)rot[(G.x*8+b)*128+L]=bytes[b];
}
#endif
#ifdef DENSE
layout(local_size_x=128) in;
IN(0,uvec4,table);IN(1,int,rot);OUT(2,uint64_t,outcome);IN(3,uint64_t,bias);
const uint64_t modp=(1ul<<61)-1ul;
uint64_t residue(int64_t v){
    uint64_t x=(uint64_t(v)&modp)+uint64_t((v>>61)+int64_t(modp));
    return min(x,x-modp);
}
void main(){
    int a[4][8],b[4][8];
    [[unroll]] for(uint i=0;i<4;i++)
        [[unroll]] for(uint j=0;j<8;j++){a[i][j]=0;b[i][j]=0;}
    // The first layer uses signed 16-bit digits. The two bytes
    // encode x-128. Correct the column by A*128 exactly once. Each
    // partial contains 1024 products of two signed bytes.
    for(uint k=G.y*256;k<G.y*256+256;k++){
        int lo[4],hi[4];
        [[unroll]] for(uint i=0;i<4;i++){
            uvec4 v=table[pc.tiles/4+min(G.x*4+i,pc.pad-1)*16384+k];
            uint x=0,y=0;
            [[unroll]] for(uint j=0;j<4;j++){
                x|=(v[j]&255)<<(8*j);
                y|=((v[j]>>8)&255)<<(8*j);
            }
            lo[i]=int(x^0x80808080u);
            hi[i]=int(y);
        }
        [[unroll]] for(uint j=0;j<8;j++){
            int w=rot[(k*8+j)*128+L];
            [[unroll]] for(uint i=0;i<4;i++){
                a[i][j]+=dotPacked4x8EXT(lo[i],w);
                b[i][j]+=dotPacked4x8EXT(hi[i],w);
            }
        }
    }
    [[unroll]] for(uint i=0;i<4;i++){
        uint64_t x=G.y==0?bias[L]:0;
        [[unroll]] for(uint j=0;j<8;j++){
            uint64_t y=residue(int64_t(a[i][j])+(int64_t(b[i][j])<<8));
            x+=((y<<(8*j))&modp)+(y>>(61-8*j));
            x=min(x,x-modp);
        }
        if(G.x*4+i<pc.pad)outcome[((G.x*4+i)*pc.step+G.y)*128+L]=x;
    }
}
#endif
