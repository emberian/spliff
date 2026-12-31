#include "e4.glsl"
layout(local_size_x=128) in;
layout(std430,binding=0) buffer Arena { F a[]; };
layout(std430,binding=1) buffer Rows { F row[]; };
layout(std430,binding=1) buffer Codes { uint codes[]; };
layout(push_constant) uniform Params {
    uint n,step,count,high,tau,data,pads,base,digits,pitch;
} p;
const uint TABLE=5, FACTORS=261, LOW=279, TAU=343, SCALE=407, PADS=408;
const uint BOUND=8192, PARTIAL=73728, OUT=98304;
uint code(uint i) {
    return (codes[16*p.n+i/2]>>(16*(i&1)))&65535u;
}
// Before the first pair bind each row has only l and eq. The digit
// evaluation is shared by every occurrence of the same 16-bit code.
F digit(uint i) {
    return p.step==1 ? a[BOUND+code(i)] : row[(i<<p.step)+2];
}
uint four(uint x) {
    // Each byte is in -2..1. Bias in its own two low bits.
    x^=0x02020202u;
    return (x&3)|((x>>6)&12)|((x>>12)&48)|((x>>18)&192);
}
