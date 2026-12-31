shared F sums[4];
F polynomial(F w,F alpha,F beta) {
    F q=times(w,plus(w,F(1,0,0,0)));
    F p2=minus(q,plus(w,w));
    F p4=times(q,minus(q,F(2,0,0,0)));
    return plus(times(alpha,p4),times(beta,p2));
}
void emitGrid(F total,uint t) {
    for(uint delta=16;delta>0;delta>>=1) {
        for(uint k=0;k<4;k++) {
            uvec2 other=subgroupShuffleXor(unpackUint2x32(total[k]),delta);
            total[k]=add60(total[k],packUint2x32(other));
        }
    }
    if(gl_SubgroupInvocationID==0) sums[gl_SubgroupID]=total;
    barrier();
    if(gl_LocalInvocationID.x==0) {
        uint dst=p.n==0?OUT+t:PARTIAL+t*gl_NumWorkGroups.x+gl_WorkGroupID.x;
        a[dst]=plus(plus(sums[0],sums[1]),plus(sums[2],sums[3]));
    }
}
