#pragma once
#include "trace.hpp"
static void testTrace(const Dimensions &s) {
    Trace trace(s);
    vector<u32> w(Tile * 8), v(Tile * 8);
    // One reference column, at a time. Cross all gate and tile boundaries.
    for (int c : {0, 137, 255}) {
        vector<u64> pub(s.colBytes() / 8), refw(s.m / 64), refv(s.m / 64);
        publicColumn(s, c, pub.data());
        for (int k = 0; k < s.words; k++) {
            Packed q{pub.data() + k, refw.data() + k, refv.data() + k, s.words};
            circuit(q, s.sim);
        }
        for (int i = 0; i < s.m; i += Tile) {
            trace.tile(i, Tile, w.data(), v.data());
            for (int j = 0; j < Tile / 64; j++) {
                if (((u64 *)w.data())[c * (Tile / 64) + j] != refw[i / 64 + j] ||
                    ((u64 *)v.data())[c * (Tile / 64) + j] != refv[i / 64 + j]) {
                    fprintf(stderr, "mismatch at gate %d\n", (i / 64 + j) / s.words);
                    exit(1);
                }
            }
        }
    }
    printf("PASS %s %d packed trace\n", s.name(), s.count());
}
