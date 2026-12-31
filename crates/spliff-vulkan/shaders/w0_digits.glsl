layout(std430,binding=2) readonly buffer PackedDigits { int d[]; };
// Inverse of digit_encode.comp for a narrow (15-bit) coefficient.
int decode(uint i) {
    return int(bitfieldExtract(uint(d[i/2]),int(16*(i&1)),16))-49152;
}
int coefficient(uint i,uint shorts) {
    if(shorts!=0) return bitfieldExtract(d[i/2],int(16*(i&1)),16);
    return decode(i);
}
