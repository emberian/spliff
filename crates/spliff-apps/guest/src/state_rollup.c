// Two leaves and their common authentication path in a four-account tree.
// All integers and digest words are little endian. Only one-block messages
// occur, so BLAKE3 always sets CHUNK_START | CHUNK_END | ROOT.
typedef unsigned U;
typedef unsigned long Wide;
#define ROT(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define G(a, b, c, d, x, y) do { \
    a += b + x; d = ROT(d ^ a, 16); c += d; b = ROT(b ^ c, 12); \
    a += b + y; d = ROT(d ^ a, 8);  c += d; b = ROT(b ^ c, 7); \
} while (0)

static const U iv[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
};

__attribute__((noinline))
static void hash(U out[8], const U block[16], U len) {
    U v[16], m[16];
    for (U i = 0; i < 12; i++) v[i] = iv[i & 7];
    v[12] = v[13] = 0;
    v[14] = len;
    v[15] = 11;
    for (U i = 0; i < 16; i++) m[i] = block[i];
    for (U round = 0; round < 7; round++) {
        G(v[0],v[4],v[8],v[12],m[0],m[1]);
        G(v[1],v[5],v[9],v[13],m[2],m[3]);
        G(v[2],v[6],v[10],v[14],m[4],m[5]);
        G(v[3],v[7],v[11],v[15],m[6],m[7]);
        G(v[0],v[5],v[10],v[15],m[8],m[9]);
        G(v[1],v[6],v[11],v[12],m[10],m[11]);
        G(v[2],v[7],v[8],v[13],m[12],m[13]);
        G(v[3],v[4],v[9],v[14],m[14],m[15]);
        U p[] = {m[2],m[6],m[3],m[10],m[7],m[0],m[4],m[13],
                 m[1],m[11],m[12],m[5],m[9],m[14],m[15],m[8]};
        for (U i = 0; i < 16; i++) m[i] = p[i];
    }
    for (U i = 0; i < 8; i++) out[i] = v[i] ^ v[i+8];
}

static void root(U out[8], U a, U b, const U sibling[8]) {
    U leaf[16] = {0x4641454c, 0, a}, pair[16], node[16];
    hash(pair, leaf, 12);
    leaf[1] = 1;
    leaf[2] = b;
    hash(pair+8, leaf, 12);
    hash(node, pair, 64);
    for (U i = 0; i < 8; i++) node[8+i] = sibling[i];
    hash(out, node, 64);
}

// The public height selects a transfer cap from the guest's read-only data.
static const volatile U limit[4] __attribute__((aligned(16))) = {1000, 2000, 3000, 4000};

// Return to the sole ECALL with a0 == 0 exactly on success. Wide arithmetic
// exposes every u32 borrow or overflow, including the intermediate state.
Wide guest(void) {
    volatile const U *in = (volatile const U *)0x280000;
    volatile U *out = (volatile U *)0x300000;
    U before[8], after[8], sibling[8], batch[8];
    for (U i = 0; i < 8; i++) sibling[i] = in[8+i];
    Wide a = in[16], b = in[17], x = in[18], y = in[19];
    U height = in[20];
    root(before, a, b, sibling);
    Wide bad = ((x-1) | (y-1)) >> 32;
    Wide cap = limit[height & 3];
    bad |= ((cap - x) | (cap - y)) >> 32;
    Wide c = a - x, d = b + x;
    bad |= (c | d) >> 32;
    Wide e = c + y, f = d - y;
    bad |= (e | f) >> 32;
    bad |= (a+b) ^ (e+f);
    root(after, e, f, sibling);
    U tx[16] = {0x31535854, height, 0, 1, x, 1, 0, y};
    hash(batch, tx, 32);
    for (U i = 0; i < 8; i++) {
        bad |= before[i] ^ in[i];
        out[i] = before[i];
        out[8+i] = after[i];
        out[16+i] = batch[i];
    }
    out[24] = height;
    out[25] = e;
    out[26] = f;
    return bad;
}

// Clang may use this for zero-initialized local arrays.
void *memset(void *p, int c, unsigned long n) {
    for (unsigned long i = 0; i < n; i++) ((unsigned char *)p)[i] = (unsigned char)c;
    return p;
}
