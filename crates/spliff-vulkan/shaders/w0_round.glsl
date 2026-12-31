// Use the radix-four grid's partials, final reduction and challenge slot.
// p.n is a group width, p.step and p.high are pair offsets. Never pair
// the last row of an odd group with the first row of the next group.
#include "radix4.glsl"
void neighbors(uint i,out F l,out F r,out F nextL,out F nextR) {
    uint width=(p.n+1)/2;
    uint j=2*i-((p.n&1)!=0 ? i/width : 0);
    uint src=2*(p.step+j);
    l=row[src];
    r=row[src+1];
    if((p.n&1)!=0 && i%width==width-1) {
        nextL=F(0);
        nextR=F(0);
    } else {
        nextL=row[src+2];
        nextR=row[src+3];
    }
}
