// Canonical residues modulo 2^60 - 399. A wide accumulator fits 64
// products. Split each operand into two 32-bit limbs for umulExtended.
const uint64_t P=(1ul<<60)-399ul, MASK=(1ul<<60)-1ul;
const uint64_t ZETA=155081206635847819ul;
uint64_t red60(uint64_t x) {
    uint64_t v=(x&MASK)+(x>>60)*399ul;
    return min(v,v-P);
}
uint64_t add60(uint64_t x,uint64_t y) { return min(x+y,x+y-P); }
uint64_t signed60(int64_t x) { return uint64_t(x)+(x<0?P:0ul); }

struct Wide { uint64_t lo,hi; };
uint64_t product32(uint a,uint b) {
    uint h,l;
    umulExtended(a,b,h,l);
    return packUint2x32(uvec2(l,h));
}
void mac(inout Wide s,uint64_t a,uint64_t b) {
    uvec2 x=unpackUint2x32(a), y=unpackUint2x32(b);
    uint64_t ll=product32(x.x,y.x), hh=product32(x.y,y.y);
    uint64_t mid=product32(x.x,y.y)+product32(x.y,y.x);
    uint64_t lo=ll+(mid<<32);
    s.lo+=lo;
    s.hi+=hh+(mid>>32)+uint64_t(lo<ll)+uint64_t(s.lo<lo);
}
uint64_t finish60(Wide s) {
    // 2^64 = 6384. Split the upper limb again to avoid overflow.
    uvec2 hi=unpackUint2x32(s.hi);
    uint64_t carry=product32(hi.y,6384u);
    return red60((s.lo&MASK)+(s.lo>>60)*399ul+product32(hi.x,6384u)
        +((carry&0xffffffful)<<32)+(carry>>28)*399ul);
}
uint64_t mul60(uint64_t x,uint64_t y) {
    Wide s=Wide(0ul,0ul);
    mac(s,x,y);
    return finish60(s);
}
