#pragma once
// Slot specialization of the PM60FA01 key action and unit sampler.
#include "field.h"
#include "blake3.h"
#include <cstring>

constexpr int IMG = RANK * D, RICE = 38, PAD = 88, SECRET = RANK, ERR = RANK;
constexpr int WIDE = H + (PAD + SECRET + ERR) * D;
static inline u32 read32(const u8 *p) {
    u32 x;
    memcpy(&x, p, 4);
    return x;
}
typedef struct {
    Ring v[RANK][L + PAD + SECRET];
} Key60;
typedef struct {
    u8 d[32];
} Seed;
typedef struct {
    blake3_hasher h;
    u64 buf[128];
    u32 n;
    u64 off;
} Draw;
static inline void init_hash(blake3_hasher *h, const char *name) {
    blake3_hasher_init(h);
    blake3_hasher_update(h, "SPLIFF-PM60/f1/", 15);
    blake3_hasher_update(h, name, strlen(name) + 1);
}
static inline Seed finish_hash(const blake3_hasher *h) {
    Seed d;
    blake3_hasher_finalize(h, d.d, 32);
    return d;
}
static inline void draw_init(Draw *d, const char *name, Seed seed) {
    init_hash(&d->h, name);
    blake3_hasher_update(&d->h, seed.d, 32);
    d->off = 0;
    d->n = 128;
}
static inline u64 draw64(Draw *d) {
    if (d->n == 128) {
        blake3_hasher_finalize_seek(&d->h, d->off, (u8 *)d->buf, sizeof d->buf);
        d->off += sizeof d->buf;
        d->n = 0;
    }
    return d->buf[d->n++];
}
static inline u64 fp(Draw *d) {
    u64 x;
    do {
        x = draw64(d) & LOW60;
    } while (x >= P60);
    return x;
}
static inline void unit_poly(Seed seed, u32 idx, int8_t *out) {
    blake3_hasher h;
    init_hash(&h, "unit");
    blake3_hasher_update(&h, seed.d, 32);
    blake3_hasher_update(&h, &idx, 4);
    u32 i = 0;
    int any = 0;
    for (u64 pos = 0; i < D; pos += 128) {
        u8 raw[128];
        blake3_hasher_finalize_seek(&h, pos, raw, 128);
        for (u32 j = 0; j < 128 && i < D; j++)
            if (raw[j] != 255) {
                out[i] = (int)(raw[j] % 5) - 2;
                any |= out[i++];
                if (i == D && !any)
                    i = 0;
            }
    }
}
static inline int valid60(const u64 *v, size_t n) {
    for (size_t j = 0; j < n; j++)
        if (v[j] >= P60)
            return 0;
    return 1;
}
static inline u64 pow2(unsigned k) { return (u64)1 << k; }
static inline void fill_key(Key60 *key) {
    Draw d;
    Seed zero = {{0}};
    draw_init(&d, "block-key", zero);
    // Reserve a separate suffix for the extra pad and blind rings.
    for (int t = 0; t < 2; t++)
        for (int j = 0; j < RANK; j++)
            for (int i = t ? L : 0; i < (t ? L + PAD + SECRET : L); i++) {
                Ring *r = key->v[j] + i;
                for (int l = 0; l < D; l++)
                    r->a[l] = fp(&d);
                transform(r, 0);
            }
}
static inline Ring ring_residues(const i64 *x) {
    Ring r;
    for (int i = 0; i < D; i++)
        r.a[i] = residue(x[i]);
    transform(&r, 0);
    return r;
}
static inline u64 omega60(int s) {
    static const int powers[8] = {1, 9, 5, 13, 3, 11, 7, 15};
    return powp(ZETA16, powers[s]);
}
static inline void ring_mac(Ring *y, const Ring *x, const Ring *k) {
    for (int s = 0; s < 8; s++) {
        u128 t[15] = {0};
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                t[i + j] += (u128)x->a[8 * s + i] * k->a[8 * s + j];
        u64 w = omega60(s);
        for (int i = 0; i < 7; i++)
            t[i] += (u128)reduce60(t[i + 8]) * w;
        for (int i = 0; i < 8; i++)
            y->a[8 * s + i] = addp(y->a[8 * s + i], reduce60(t[i]));
    }
}
// Range [start,L+PAD+SECRET) and identity error. Operates in CRT order.
static inline void key_row(const Key60 *k, const Ring *v, int start, int j, Ring *out) {
    *out = v[L + PAD + SECRET + j - start];
    for (int s = 0; s < 8; s++) {
        u64 w = omega60(s);
        for (int b = start; b < L + PAD + SECRET; b += 30) {
            u128 t[15] = {0};
            for (int r = b; r < b + 30 && r < L + PAD + SECRET; r++) {
                const u64 *x = v[r - start].a + 8 * s, *a = k->v[j][r].a + 8 * s;
                for (int l = 0; l < 8; l++)
                    for (int i = 0; i < 8; i++)
                        t[i + l] += (u128)x[l] * a[i];
            }
            for (int i = 0; i < 7; i++)
                t[i] += (u128)reduce60(t[i + 8]) * w;
            for (int i = 0; i < 8; i++)
                out->a[8 * s + i] = addp(out->a[8 * s + i], reduce60(t[i]));
        }
    }
}
