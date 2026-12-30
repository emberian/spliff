// A full workgroup enters with 64 coefficients in sh[0..64]. The first
// butterfly can use a bit mask when its inputs are binary.
shared uint64_t sh[128];
void forwardSpectrum(uint tid,bool binaryInput) {
    barrier();
    if(tid<32u) {
        uint64_t x=sh[tid], y=sh[tid+32u];
        uint64_t t=binaryInput ? (FWD[1]&(0ul-y)) : mul60(y,FWD[1]);
        sh[tid]=add60(x,t);
        sh[tid+32u]=sub60(x,t);
    }
    barrier();
    for(uint step=1u;step<3u;step++) {
        uint n=32u>>step;
        if(tid<32u) {
            uint i=tid/n, j=tid&(n-1u);
            uint base=i*(2u*n)+j;
            uint64_t x=sh[base];
            uint64_t t=mul60(sh[base+n],FWD[(1u<<step)+i]);
            sh[base]=add60(x,t);
            sh[base+n]=sub60(x,t);
        }
        barrier();
    }
    // Fused zero-padded duplicate (8 -> 16) and stage N = 4 of the 16-point NTT.
    uint64_t lo_out=0ul, hi_out=0ul;
    uint dst_base=0u;
    if(tid<64u) {
        uint slot=tid>>3, i=(tid>>2)&1u, j=tid&3u;
        uint64_t x=sh[(slot<<3)+j];
        uint64_t y=sh[(slot<<3)+j+4u];
        uint64_t t=i==0u?y:mul60(y,FWD[1]);
        lo_out=add60(x,t);
        hi_out=sub60(x,t);
        dst_base=(slot<<4)+(i<<3)+j;
    }
    barrier();
    if(tid<64u) {
        sh[dst_base]=lo_out;
        sh[dst_base+4u]=hi_out;
    }
    barrier();
    // Stage N = 2 of the 16-point NTT.
    if(tid<64u) {
        uint slot=tid>>3, i=(tid>>1)&3u, j=tid&1u;
        uint base=(slot<<4)+(i<<2)+j;
        uint64_t x=sh[base], y=sh[base+2u];
        uint64_t t=i==0u?y:mul60(y,FWD[i]);
        sh[base]=add60(x,t);
        sh[base+2u]=sub60(x,t);
    }
    barrier();
    // Stage N = 1 of the 16-point NTT.
    if(tid<64u) {
        uint slot=tid>>3, i=tid&7u;
        uint base=(slot<<4)+(i<<1);
        uint64_t x=sh[base], y=sh[base+1u];
        uint64_t t=i==0u?y:mul60(y,FWD[i]);
        sh[base]=add60(x,t);
        sh[base+1u]=sub60(x,t);
    }
    barrier();
}
