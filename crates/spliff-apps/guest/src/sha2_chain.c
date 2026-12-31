// Each input is exactly 256 bits. Keep the digest in SHA word order
// between iterations and convert at the little-endian guest boundary.
#include "sha256.h"

static const U iv[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
};
#define R(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

U guest(void) {
    const volatile U *in = (const volatile U *)0x280000;
    volatile U *out = (volatile U *)0x300000;
    U digest[8], w[64], iters = in[8];
    for (U i = 0; i < 8; ++i)
        digest[i] = __builtin_bswap32(in[i]);
    for (U it = 0; it < iters; ++it) {
        for (U i = 0; i < 8; ++i)
            w[i] = digest[i];
        w[8] = 0x80000000;
        for (U i = 9; i < 15; ++i)
            w[i] = 0;
        w[15] = 256;

        U a = iv[0], b = iv[1], c = iv[2], d = iv[3];
        U e = iv[4], f = iv[5], g = iv[6], h = iv[7];
        for (U i = 0; i < 64; ++i) {
            if (i >= 16) {
                U x = w[i - 15], y = w[i - 2];
                w[i] = w[i - 16] + (R(x, 7) ^ R(x, 18) ^ (x >> 3))
                     + w[i - 7] + (R(y, 17) ^ R(y, 19) ^ (y >> 10));
            }
            U t = h + (R(e, 6) ^ R(e, 11) ^ R(e, 25))
                + (g ^ (e & (f ^ g))) + K[i] + w[i];
            U v = (R(a, 2) ^ R(a, 13) ^ R(a, 22)) + ((a & b) ^ (c & (a ^ b)));
            h = g;
            g = f;
            f = e;
            e = d + t;
            d = c;
            c = b;
            b = a;
            a = t + v;
        }
        digest[0] = iv[0] + a;
        digest[1] = iv[1] + b;
        digest[2] = iv[2] + c;
        digest[3] = iv[3] + d;
        digest[4] = iv[4] + e;
        digest[5] = iv[5] + f;
        digest[6] = iv[6] + g;
        digest[7] = iv[7] + h;
    }
    for (U i = 0; i < 8; ++i)
        out[i] = __builtin_bswap32(digest[i]);
    return 0;
}
