// Parse fixed-size IPv4 headers and compute the Internet checksum with
// the checksum field zeroed. Each input word contains four network bytes.
typedef unsigned U;
typedef unsigned char Byte;
static const volatile Byte packets[][20] = {
    {0x45,0,0,0x73,0,0,0x40,0,0x40,0x11,0,0,192,168,0,1,192,168,0,199},
    {0x45,0,0,40,0,1,0x40,0,32,6,0,0,10,0,0,1,10,0,1,2},
    {0x45,0,0,60,0,2,0,0,64,1,0,0,127,0,0,1,127,0,0,1},
    {0x45,0,0,84,0,3,0,0,128,1,0,0,10,0,1,2,10,0,0,1}
};
static U be16(const volatile Byte *p) {
    return (U)p[0] << 8 | p[1];
}
void guest(void) {
    volatile U *out = (volatile U *)0x300000;
    for (U i = 0; ; ++i) {
        const volatile Byte *p = packets[i & 3];
        U sum = 0;
        for (U j = 0; j < 20; j += 2)
            sum += be16(p + j);
        sum = (sum & 65535) + (sum >> 16);
        sum = (sum & 65535) + (sum >> 16);
        out[0] = ~sum & 65535;
        out[1] = be16(p + 2) - 4 * (p[0] & 15);
        out[2] = be16(p + 12) << 16 | be16(p + 14);
        out[3] = be16(p + 16) << 16 | be16(p + 18);
    }
}
