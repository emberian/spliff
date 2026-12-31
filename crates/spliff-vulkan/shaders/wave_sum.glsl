F waveSum(F total) {
    for(uint delta=16;delta>0;delta>>=1) {
        for(uint k=0;k<4;k++) {
            uvec2 other=subgroupShuffleXor(unpackUint2x32(total[k]),delta);
            total[k]=add60(total[k],packUint2x32(other));
        }
    }
    return total;
}
