// SPDX-License-Identifier: AGPL-3.0-only
// Independent oracle from the production PM60 headers. Input words are LE.
#include "verify.h"
#include <stdio.h>
#include <stdlib.h>

static void read_exact(FILE *stream, void *dst, size_t size) {
    if (!stream || fread(dst, 1, size, stream) != size) exit(2);
}

static void check_vectors(int slot) {
    const size_t n = slot ? sizeof(Slot) : sizeof(u64);
    FILE *file = fopen(slot ? "pm60_slot8_mul.vectors" : "pm60_mul.vectors", "rb");
    for (int i = 0; i < 36; ++i) {
        Slot x = {0}, y = {0}, z = {0}, expected = {0};
        read_exact(file, &x, n);
        read_exact(file, &y, n);
        read_exact(file, &z, n);
        if (slot) expected = product8(x, y);
        else expected.a[0] = mulp(x.a[0], y.a[0]);
        if (memcmp(&z, &expected, n)) exit(3);
    }
    if (fgetc(file) != EOF) exit(4);
    fclose(file);
}

static Slot fold_pair(Slot a, Slot b, Slot point) {
    return plus8(a, product8(point, minus8(b, a)));
}

static Slot open_table(const Slot *t, const Slot *r) {
    return fold_pair(fold_pair(t[0], t[1], r[0]), fold_pair(t[2], t[3], r[0]), r[1]);
}

int main(void) {
    const u64 le = 1;
    if (*(const u8 *)&le != 1) return 1;
    check_vectors(0);
    check_vectors(1);
    Slot r[2], table[9], claim, check = {0};
    Round rounds[2];
    u8 order[144];
    FILE *proof = fopen("opening.bin", "rb");
    FILE *state = fopen("order.bin", "rb");
    read_exact(state, order, sizeof order);
    read_exact(proof, table, sizeof table);
    read_exact(proof, rounds, sizeof rounds);
    read_exact(stdin, r, sizeof r);
    fclose(proof);
    fclose(state);
    memcpy(&claim, order + 80, sizeof claim);
    for (int i = 0; i < 4; ++i)
        check = plus8(check, plus8(product8(table[i], table[i+4]), table[8]));
    if (memcmp(&claim, &check, sizeof claim)) return 5;
    for (int i = 0; i < 2; ++i) claim = next_claim(claim, rounds[i], r[i]);
    check = plus8(product8(open_table(table, r), open_table(table + 4, r)), table[8]);
    if (memcmp(&claim, &check, sizeof claim)) return 6;
    puts("PASS  72 VM products, direct four-row sum and both next_claim rounds");
}
