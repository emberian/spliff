// Stage 1024-bit strips of 64 columns. The paired columns of Bin1
// are the two binary planes of a single signed projection.
layout(local_size_x=128) in;
IN(0,uvec4,left); IN(1,uvec4,right); OUT(2,uint,outlet);
shared uvec4 panel[2][64][8];
void main(){
#ifdef GRAM
    uint bi=0,bj=G.x;
    while(bj>=pc.tiles-bi){bj-=pc.tiles-bi;bi++;}
    bj+=bi;
#else
    uint bi=G.x,bj=G.y;
#endif
    uint acc[8][4];
    [[unroll]] for(uint i=0;i<8;i++)
        [[unroll]] for(uint j=0;j<4;j++)acc[i][j]=0;
    uint row=L%8,col=2*(L/8);
    // Keep successive strips contiguous within a segment, including
    // columns whose pitch is not a multiple of the segment count.
#ifdef GRAM
    uint start=(pc.size/8*G.y/pc.step)*8,end=(pc.size/8*(G.y+1)/pc.step)*8;
#else
    // Group the last blocks separately. Their padded zero strips
    // contribute nothing for either sign, for all 64 columns.
    uint start=0,end=bi%pc.step==pc.step-1?pc.tiles:pc.size;
#endif
    for(uint k=start;k<end;k+=8){
        barrier();
        [[unroll]] for(uint i=0;i<4;i++){
            uint r=L/8+i*16,t=L%8;
#ifdef GRAM
            uint index=bi*64+r;
#else
            uint index=bi/pc.step*(64*pc.step)+r*pc.step+bi%pc.step;
#endif
            panel[0][r][t^(r%8)]=left[index*pc.size+k+t];
            panel[1][r][t^(r%8)]=right[(bj*64+r)*pc.size+k+t];
        }
        barrier();
        [[dont_unroll]] for(uint t=0;t<8;t++){
            uvec4 b[4];
            [[unroll]] for(uint j=0;j<4;j++)
                b[j]=panel[1][col+32*(j/2)+j%2][t^((col+j%2)%8)];
            [[unroll]] for(uint i=0;i<8;i++){
                uvec4 a=panel[0][row+8*i][t^row];
                [[unroll]] for(uint j=0;j<4;j++){
                    ivec4 d=bitCount(a&b[j]);
                    acc[i][j]+=d.x+d.y+d.z+d.w;
                }
            }
        }
    }
    [[unroll]] for(uint i=0;i<8;i++){
        uint r=bi*64+row+8*i;
#ifdef GRAM
        [[unroll]] for(uint j=0;j<4;j++)
            atomicAdd(outlet[r*pc.tiles*64+bj*64+col+32*(j/2)+j%2],acc[i][j]);
#else
        r=bi/pc.step*(64*pc.step)+(row+8*i)*pc.step+bi%pc.step;
        outlet[r*256+bj*32+col/2]=acc[i][0]-acc[i][1];
        outlet[r*256+bj*32+col/2+16]=acc[i][2]-acc[i][3];
#endif
    }
}
