// Complete one-block SHA-256, called repeatedly on a volatile padded block.
#include "sha256.h"
static volatile U block[16] = {0x61626380, [15] = 24};
#define R(x, n) ((x) >> (n) | (x) << (32 - (n)))
void guest(void) {
    volatile U *out = (volatile U *)0x300000;
    for (int it = 0; it < 4096; it++) {
        U w[64];
        for (int i = 0; i < 16; i++)
            w[i] = block[i];
        for (int i = 16; i < 64; i++) {
            U x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (R(x, 7) ^ R(x, 18) ^ (x >> 3)) + w[i - 7] + (R(y, 17) ^ R(y, 19) ^ (y >> 10));
        }
        U a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a, e = 0x510e527f, f = 0x9b05688c,
          g = 0x1f83d9ab, h = 0x5be0cd19;
        for (int i = 0; i < 64; i++) {
            U t = h + (R(e, 6) ^ R(e, 11) ^ R(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            U v = (R(a, 2) ^ R(a, 13) ^ R(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t;
            d = c;
            c = b;
            b = a;
            a = t + v;
        }
        out[0] = a + 0x6a09e667;
        out[1] = b + 0xbb67ae85;
        out[2] = c + 0x3c6ef372;
        out[3] = d + 0xa54ff53a;
        out[4] = e + 0x510e527f;
        out[5] = f + 0x9b05688c;
        out[6] = g + 0x1f83d9ab;
        out[7] = h + 0x5be0cd19;
    }
}
