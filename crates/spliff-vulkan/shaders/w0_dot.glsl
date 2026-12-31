#include "w0_digits.glsl"
// A batch has at most 1024 signed 15-bit terms. Splitting weights at
// bit 32 keeps both sums below 2^56. Reduce once per output limb.
struct Dot { i64vec4 lo,hi; };
Dot emptyDot() { return Dot(i64vec4(0),i64vec4(0)); }
void addTerm(inout Dot s,int x,F w) {
    s.lo+=i64vec4(w&0xfffffffful)*x;
    s.hi+=i64vec4(w>>32)*x;
}
F result(Dot s) {
    i64vec4 x=s.lo+((s.hi&0xfffffffl)<<32)+(s.hi>>28)*399l;
    F outv;
    for(uint i=0;i<4;i++) outv[i]=red60(uint64_t(x[i])+P);
    return outv;
}
