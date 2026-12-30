#pragma once
#include "field.h"
#include "blake3.h"
#include <string.h>

enum {
    DATA = 24,
    SECRET = 20,
    ERR = 20,
    COLS = DATA + SECRET + ERR,
    RESP = COLS * D,
    EQ = RANK + 1,
    RICE = 36,
    MAX_BYTES = 65536
};
typedef struct {
    Ring r[EQ];
} Target;
typedef struct {
    Ring key[EQ][DATA + SECRET];
} Params;
typedef struct {
    Slot zero, quadratic;
} Round;
typedef struct {
    Slot f, g, pad;
} Final;
typedef struct {
    u8 tag[8], stage[32], mask[32];
    Slot claim;
} Header;
typedef struct {
    Final last;
    u8 roots[2][32];
    Target image;
} Tail;

static inline void hash_init(blake3_hasher *h, const char *s) {
    blake3_hasher_init(h);
    size_t n = 0;
    while (s[n])
        n++;
    blake3_hasher_update(h, "SPLIFF-PM60/v1/", 15);
    blake3_hasher_update(h, s, n + 1);
}
static inline void params(Params *p) {
    blake3_hasher h;
    hash_init(&h, "terminal-key");
    blake3_hasher_finalize(&h, (u8 *)p, sizeof *p);
    u64 offset = sizeof *p;
    for (int j = 0; j < EQ; j++)
        for (int l = 0; l < DATA + SECRET; l++)
            for (int d = 0; d < D; d++) {
                u64 *x = &p->key[j][l].a[d];
                while ((*x &= LOW60) >= P60) {
                    blake3_hasher_finalize_seek(&h, offset, (u8 *)x, 8);
                    offset += 8;
                }
            }
}
// The terminal key lives in slot order. The first 20 equations
// include identity errors. The last is a ring-linear evaluation.
static inline void terminal_map(const Params *p, const i64 *x, Target *out) {
    Ring v[COLS];
    for (int j = 0; j < COLS; j++) {
        for (int k = 0; k < D; k++)
            v[j].a[k] = residue(x[j * D + k]);
        transform(v + j, 0);
    }
    for (int i = 0; i < EQ; i++)
        for (int s = 0; s < D; s += 8) {
            u128 a[15] = {0};
            // 8*22 products fit; reduce the partial once between halves.
            for (int t = 0; t < 2; t++) {
                for (int j = 22 * t; j < 22 * t + 22; j++) {
                    const u64 *b = p->key[i][j].a + s, *c = v[j].a + s;
                    for (int l = 0; l < 8; l++)
                        for (int k = 0; k < 8; k++)
                            a[k + l] += (u128)b[l] * c[k];
                }
                if (!t)
                    for (int k = 0; k < 15; k++)
                        a[k] = reduce60(a[k]);
            }
            static const int exps[8] = {1, 9, 5, 13, 3, 11, 7, 15};
            u64 omega = powp(ZETA16, exps[s / 8]);
            for (int j = 0; j < 8; j++) {
                u64 z = reduce60(a[j]);
                if (j < 7)
                    z = addp(z, mulp(omega, reduce60(a[j + 8])));
                if (i < RANK)
                    z = addp(z, v[DATA + SECRET + i].a[s + j]);
                out->r[i].a[s + j] = z;
            }
        }
}
static inline void unit(const u8 digest[32], int index, int8_t *result) {
    blake3_hasher h;
    hash_init(&h, "unit");
    blake3_hasher_update(&h, digest, 32);
    blake3_hasher_update(&h, &index, 4);
    int used = 0;
    for (u64 pos = 0; used < D; pos += 128) {
        u8 buf[128];
        blake3_hasher_finalize_seek(&h, pos, buf, 128);
        for (int j = 0; j < 128 && used < D; j++)
            if (buf[j] != 255)
                result[used++] = (int)(buf[j] % 5) - 2;
    }
}
static inline void subtract_image(Target *y, const Target *t, const int8_t *c) {
    Ring u;
    for (int i = 0; i < D; i++)
        u.a[i] = residue(c[i]);
    transform(&u, 0);
    for (int i = 0; i < EQ; i++)
        for (int s = 0; s < 8; s++) {
            static const int exps[8] = {1, 9, 5, 13, 3, 11, 7, 15};
            u64 omega = powp(ZETA16, exps[s]);
            u128 a[15] = {0};
            for (int l = 0; l < 8; l++)
                for (int k = 0; k < 8; k++)
                    a[l + k] += (u128)t->r[i].a[8 * s + l] * u.a[8 * s + k];
            for (int j = 0; j < 8; j++) {
                if (j < 7)
                    a[j] += (u128)omega * reduce60(a[j + 8]);
                u64 *b = &y->r[i].a[8 * s + j];
                *b = subp(*b, reduce60(a[j]));
            }
        }
}
static inline Slot round_point(blake3_hasher *h, const Round *q) {
    blake3_hasher_update(h, q, sizeof *q);
    Slot r;
    u64 off = 0;
    blake3_hasher_finalize(h, (u8 *)&r, sizeof r);
    for (int i = 0; i < 8; i++) {
        while ((r.a[i] &= LOW60) >= P60) {
            blake3_hasher_finalize_seek(h, sizeof r + off, (u8 *)&r.a[i], 8);
            off += 8;
        }
    }
    return r;
}
static inline Slot next_claim(Slot claim, Round q, Slot r) {
    Slot one = {{1}};
    Slot d = minus8(minus8(claim, q.zero), q.zero);
    return plus8(q.zero, product8(r, plus8(d, product8(minus8(r, one), q.quadratic))));
}
static inline void commit_tail(blake3_hasher *h, const Tail *tail, u8 *anchor) {
    blake3_hasher_update(h, tail, sizeof *tail);
    blake3_hasher_finalize(h, anchor, 32);
}
static inline void schnorr_digest(const u8 *anchor, const Target *y, u8 *d) {
    blake3_hasher h;
    hash_init(&h, "implicit");
    blake3_hasher_update(&h, anchor, 32);
    blake3_hasher_update(&h, y, sizeof *y);
    blake3_hasher_finalize(&h, d, 32);
}
static inline int valid8(Slot x) {
    for (int i = 0; i < 8; i++)
        if (x.a[i] >= P60)
            return 0;
    return 1;
}

// Fixed Rice parameter, at most 24 unary bits and exactly zero tail padding.
static inline int unpack_response(const u8 *p, size_t bytes, i64 *z) {
    u128 norm = 0;
    u64 word = 0;
    int bits = 0;
    for (int i = 0; i < RESP; i++) {
        while (bits < RICE) {
            if (!bytes)
                return 0;
            word |= (u64)*p++ << bits;
            bits += 8;
            bytes--;
        }
        u64 v = word & (((u64)1 << RICE) - 1);
        word >>= RICE;
        bits -= RICE;
        unsigned q = 0;
        for (;;) {
            if (!bits) {
                if (!bytes)
                    return 0;
                word = *p++;
                bits = 8;
                bytes--;
            }
            int more = word & 1;
            word >>= 1;
            bits--;
            if (!more)
                break;
            if (++q > 24)
                return 0;
        }
        v |= (u64)q << RICE;
        z[i] = v & 1 ? -(i64)(v >> 1) - 1 : (i64)(v >> 1);
        norm += (u128)(i128)z[i] * z[i];
    }
    return !bytes && !word && norm <= ((u128)RESP * 2 << (RICE * 2));
}

// An externally pinned transcript is required. This verifies a sumcheck
// and an opening against that transcript. It cannot certify the origin
// of the pin or derive it from a public circuit output.
static inline int verify(const Params *p, const u8 *anchor, const u8 *data, size_t size) {
    Header header;
    Tail tail;
    if (size < sizeof header + sizeof tail + 32 || size > MAX_BYTES)
        return 0;
    memcpy(&header, data, sizeof header);
    int rounds = header.tag[7];
    if (memcmp(header.tag, "PM60V01", 7) || rounds < 16 || rounds > 23 || !valid8(header.claim))
        return 0;
    size_t len = sizeof header + sizeof tail + 32 + rounds * sizeof(Round);
    if (size < len)
        return 0;
    data += sizeof header;
    blake3_hasher h;
    hash_init(&h, "leaf");
    blake3_hasher_update(&h, &header, sizeof header);
    Slot claim = header.claim;
    for (int i = 0; i < rounds; i++) {
        Round q;
        memcpy(&q, data, sizeof q);
        data += sizeof q;
        if (!valid8(q.zero) || !valid8(q.quadratic))
            return 0;
        claim = next_claim(claim, q, round_point(&h, &q));
    }
    memcpy(&tail, data, sizeof tail);
    data += sizeof tail;
    if (!valid8(tail.last.f) || !valid8(tail.last.g) || !valid8(tail.last.pad))
        return 0;
    Slot final = plus8(product8(tail.last.f, tail.last.g), tail.last.pad);
    if (memcmp(&claim, &final, sizeof claim))
        return 0;
    for (int i = 0; i < EQ; i++)
        for (int j = 0; j < D; j++)
            if (tail.image.r[i].a[j] >= P60)
                return 0;
    u8 expected[32];
    commit_tail(&h, &tail, expected);
    if (memcmp(anchor, expected, 32))
        return 0;
    i64 z[RESP];
    if (!unpack_response(data + 32, size - len, z))
        return 0;
    int8_t c[D];
    unit(data, 0, c);
    Target y;
    terminal_map(p, z, &y);
    subtract_image(&y, &tail.image, c);
    schnorr_digest(anchor, &y, expected);
    return !memcmp(expected, data, 32);
}
