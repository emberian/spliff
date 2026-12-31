// ChaCha20 keystream blocks with an all-zero test key and nonce.
typedef unsigned U;
static const volatile U initial[16] = {
    0x61707865, 0x3320646e, 0x79622d32, 0x6b206574
};
#define ROT(x, n) (((x) << (n)) | ((x) >> (32 - (n))))
#define QR(a,b,c,d) do {                         \
    a += b; d ^= a; d = ROT(d,16);               \
    c += d; b ^= c; b = ROT(b,12);               \
    a += b; d ^= a; d = ROT(d, 8);               \
    c += d; b ^= c; b = ROT(b, 7);               \
} while (0)

void guest(void) {
    volatile U *out = (volatile U *)0x300000;
    for (U block = 0; ; ++block) {
        U state[16], x[16];
        for (int i = 0; i < 16; ++i)
            x[i] = state[i] = i == 12 ? block : initial[i];
        for (int i = 0; i < 10; ++i) {
            QR(x[0], x[4], x[ 8], x[12]);
            QR(x[1], x[5], x[ 9], x[13]);
            QR(x[2], x[6], x[10], x[14]);
            QR(x[3], x[7], x[11], x[15]);
            QR(x[0], x[5], x[10], x[15]);
            QR(x[1], x[6], x[11], x[12]);
            QR(x[2], x[7], x[ 8], x[13]);
            QR(x[3], x[4], x[ 9], x[14]);
        }
        for (int i = 0; i < 16; ++i)
            out[i] = x[i] + state[i];
    }
}
