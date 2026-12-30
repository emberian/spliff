// Offsets are u32 words, including the aligned uvec2 and uvec4 views.
layout(push_constant) uniform Params {
    uint w, words, ntt, twiddles, key, images, mask, spans, powers, selectors;
    uint columns, first, rings, cols;
    uint pitch, pack, panels, group, skip;
} p;
const uvec2 P=uvec2(2013265921u,2130706433u);
uvec2 red(uvec2 x) { return min(x,x-P); }
uvec2 mul(uvec2 x,uvec4 k) {
    uvec2 hi,lo;
    umulExtended(x,k.zw,hi,lo);
    return red(x*k.xy-hi*P);
}
// Lane and register order of spliff_core::b4::simd_twiddles.
uint frequency(uint slot) {
    return ((slot>>5)&3u)+(slot&128u)+4u*(bitfieldReverse(slot)>>27);
}
// Each 16-column block has eight 32-frequency strips, column-major within a strip.
uint plane(uint ring,uint col,uint slot) {
    return p.ntt/2 + (ring*p.columns+(col&~15u))*256
        + (slot&~31u)*16 + (col&15u)*32 + (slot&31u);
}
