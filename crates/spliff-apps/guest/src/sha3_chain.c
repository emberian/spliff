// Keccak-256 of 32 bytes. The rate is 136 bytes. Lanes are little-endian.
typedef unsigned long Lane;
static const Lane rc[24] = {
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008
};
static const unsigned rho[25] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14
};

static Lane rol(Lane x, unsigned n) {
    return n ? (x << n) | (x >> (64 - n)) : x;
}

static void keccak_f(Lane a[25]) {
    for (unsigned round = 0; round < 24; ++round) {
        Lane c[5], b[25];
        for (unsigned x = 0; x < 5; ++x)
            c[x] = a[x] ^ a[x+5] ^ a[x+10] ^ a[x+15] ^ a[x+20];
#pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            Lane d = c[(x+4)%5] ^ rol(c[(x+1)%5], 1);
#pragma clang loop unroll(full)
            for (unsigned y = 0; y < 5; ++y) {
                unsigned i = x + 5*y;
                b[y + 5*((2*x + 3*y)%5)] = rol(a[i] ^ d, rho[i]);
            }
        }
#pragma clang loop unroll(full)
        for (unsigned y = 0; y < 25; y += 5)
            for (unsigned x = 0; x < 5; ++x)
                a[y+x] = b[y+x] ^ (~b[y+(x+1)%5] & b[y+(x+2)%5]);
        a[0] ^= rc[round];
    }
}

unsigned guest(void) {
    const volatile Lane *in = (const volatile Lane *)0x280000;
    volatile Lane *out = (volatile Lane *)0x300000;
    unsigned iters = *(const volatile unsigned *)0x280020;
    Lane a[25];
    for (unsigned i = 0; i < 4; ++i)
        a[i] = in[i];
    for (unsigned it = 0; it < iters; ++it) {
        // Retain the previous squeeze and reset the rest of the sponge.
        a[4] = 1; // Keccak domain and first pad bit
#pragma clang loop unroll(full)
        for (unsigned i = 5; i < 25; ++i)
            a[i] = 0;
        a[16] = 1UL << 63;
        keccak_f(a);
    }
    for (unsigned i = 0; i < 4; ++i)
        out[i] = a[i];
    return 0;
}
