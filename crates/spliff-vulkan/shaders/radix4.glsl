// E4 = F_60[T]/(T^4 - ZETA). Each convolution coefficient holds at
// most four canonical products plus one reduced, twisted high term.
#include "field.glsl"
#define F u64vec4
layout(local_size_x=128) in;
layout(std430,binding=0) buffer Arena { F a[]; };
layout(std430,binding=1) buffer Rows { F row[]; };
layout(std430,binding=1) buffer Codes { uint codes[]; };
layout(push_constant) uniform Params {
    uint n,step,count,high,tau,data,pads,base,digits;
} p;
const uint TABLE=5, FACTORS=261, LOW=279, TAU=343, SCALE=407, PADS=408;
const uint BOUND=8192, PARTIAL=73728, OUT=98304;
F plus(F x,F y) { return min(x+y,x+y-P); }
F minus(F x,F y) { return min(x-y,x-y+P); }
F times(F x,F y) {
    Wide h=Wide(0ul,0ul), l=h;
    mac(h,x.y,y.w); mac(h,x.z,y.z); mac(h,x.w,y.y);
    mac(l,x.x,y.x); mac(l,finish60(h),ZETA);
    uint64_t r0=finish60(l);
    h=Wide(0ul,0ul); l=h;
    mac(h,x.z,y.w); mac(h,x.w,y.z);
    mac(l,x.x,y.y); mac(l,x.y,y.x); mac(l,finish60(h),ZETA);
    uint64_t r1=finish60(l);
    h=Wide(0ul,0ul); l=h;
    mac(h,x.w,y.w);
    mac(l,x.x,y.z); mac(l,x.y,y.y); mac(l,x.z,y.x); mac(l,finish60(h),ZETA);
    uint64_t r2=finish60(l);
    l=Wide(0ul,0ul);
    mac(l,x.x,y.w); mac(l,x.y,y.z); mac(l,x.z,y.y); mac(l,x.w,y.x);
    return F(r0,r1,r2,finish60(l));
}
F interpolate(F x,F y,F t) { return plus(x,times(minus(y,x),t)); }
F sampleAt(F x,F y,uint t) {
    // All six evaluation points are small integers.
    F diff=minus(y,x);
    return plus(x,F(red60(diff.x*t),red60(diff.y*t),red60(diff.z*t),red60(diff.w*t)));
}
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
