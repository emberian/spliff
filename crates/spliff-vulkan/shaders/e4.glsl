// E4 = F_60[T]/(T^4 - ZETA). Each convolution coefficient holds at
// most four canonical products plus one reduced, twisted high term.
#include "field.glsl"
#define F u64vec4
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
