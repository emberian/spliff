// One full wave owns a ring. Exchange one lane bit with the register
// index, keeping each butterfly local and the final four points adjacent.
void exchange(inout uint64_t x,inout uint64_t y,uint bit) {
    bool odd=(gl_SubgroupInvocationID&bit)!=0;
    uint64_t other=packUint2x32(subgroupShuffleXor(unpackUint2x32(odd?x:y),bit));
    if(odd) x=other;
    else y=other;
}
void butterfly(inout uint64_t x,inout uint64_t y,uint64_t t) {
    y=sub60(x,t);
    x=add60(x,t);
}
u64vec4 forwardSpectrum(uint64_t x,uint64_t y,bool binaryInput) {
    uint lane=gl_SubgroupInvocationID;
    butterfly(x,y,binaryInput ? FWD[1]&(0ul-y) : mul60(y,FWD[1]));
    exchange(x,y,16u);
    butterfly(x,y,mul60(y,FWD[2+(lane>>4)]));
    exchange(x,y,8u);
    butterfly(x,y,mul60(y,FWD[4+(lane>>3)]));
    exchange(x,y,4u);

    // lane = 4*slot + j. The implicit zero half duplicates the input
    // before the length-four butterflies at offsets 0 and 8.
    uint64_t z=x,w=y;
    butterfly(x,y,y);
    butterfly(z,w,mul60(w,FWD[1]));
    exchange(x,z,2u);
    exchange(y,w,2u);
    uint i=lane&2u;
    butterfly(x,z,i==0u?z:mul60(z,FWD[2]));
    butterfly(y,w,mul60(w,FWD[i+1]));
    exchange(x,y,1u);
    exchange(z,w,1u);
    i=2*(lane&3u);
    butterfly(x,y,i==0u?y:mul60(y,FWD[i]));
    butterfly(z,w,mul60(w,FWD[i+1]));
    return u64vec4(x,y,z,w);
}
