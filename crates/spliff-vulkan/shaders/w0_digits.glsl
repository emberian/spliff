layout(std430,binding=2) readonly buffer SignedBytes { int d[]; };
// Inverse of digit_encode.comp for a narrow (15-bit) coefficient.
// The seven centered digits contribute a bias of 10922.
int decode(uint i) {
    return dotPacked4x8EXT(d[2*i],0x40100401)-5462
         + 256*dotPacked4x8EXT(d[2*i+1],0x40100401);
}
int coefficient(uint i,uint shorts) {
    if(shorts!=0) return bitfieldExtract(d[i/2],int(16*(i&1)),16);
    return decode(i);
}
