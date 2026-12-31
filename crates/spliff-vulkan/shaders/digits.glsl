#include "radix4.glsl"
layout(std430,binding=0) buffer Words { uint words[]; };
layout(std430,binding=2) readonly buffer PackedDigits { uint d[]; };

// Offsets in E4s, except HIST which indexes u32 atomics. The upload
// above 32 MiB can be reused after preparing each shard.
const uint BINS=100000, HIST=2097152, SRC=1048576;
uint shard(uint id) { return (id+16)&16383u; }
uint hotBase(uint id) { return 65536+((id>>14)*32+shard(id))*256; }

// One four-E4 row per logical ring. The fourth element stores the
// forward and reverse maps. Compressed slots 0 and 1 stand for biased
// zero rings and for literal padding respectively. Pads stay distinct.
uint original(uint s) { return codes[32*(s-2)+25]; }
uint slotOf(uint r) { return codes[32*r+24]; }
uint extra() { return p.n*4; }
// Keep the original k coordinate. At first materialization consecutive
// outputs are 64/pitch apart. Each later bind keeps its left slot.
uint boundAt(uint s,uint k) { return extra()+4+s*p.pitch+(k*p.pitch>>6); }
uint packedPair(uint s,uint k) {
    if(s<2) return s==0 ? p.digits*0x10001u : 0xaaaaaaaau;
    return d[32*original(s)+k/2];
}
uint pattern(uint s,uint k) {
    return bitfieldExtract(packedPair(s,k),int(16*(k&1)),16);
}
F firstBind(uint s,uint k) {
    uint pair=packedPair(s,k);
    return interpolate(a[BOUND+(pair&65535u)],a[BOUND+(pair>>16)],a[TABLE]);
}
F valueAt(uint s,uint k,uint width) {
    if(width==64) return a[BOUND+pattern(s,k)];
    if(width<=p.pitch) return row[boundAt(s,k)];
    F x=firstBind(s,k);
    if(width==32) return x;
    return interpolate(x,firstBind(s,k+2),a[TABLE+1]);
}
void weights(uint s,uint k,out F l,out F eq) {
    if(s<2) {
        l=s==0 ? times(row[extra()],a[LOW+k]) : F(0);
        eq=times(row[extra()+1+s],a[TAU+k]);
    } else {
        uint r=original(s);
        l=r+p.base<p.data ? times(row[4*r],a[LOW+k]) : a[PADS+64*(r+p.base-p.data)+k];
        eq=times(row[4*r+1],a[TAU+k]);
    }
}
