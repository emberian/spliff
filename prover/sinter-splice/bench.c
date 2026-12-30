// SPDX-License-Identifier: AGPL-3.0-only
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <time.h>

extern void chain(const uint64_t *, uint64_t *, unsigned);
static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
int main(void) {
    const unsigned trips = 500000;
    const uint64_t n = 128ULL * trips;
    const uint64_t inc[2] = {399, 1048575};
    puts("trial,vector_adds,elapsed_ns,ns_per_vector");
    for (int trial = -2; trial < 11; trial++) {
        uint64_t x[2] = {1152921504606846576ULL, 17};
        uint64_t t = now();
        chain(inc, x, trips);
        t = now() - t;
        if (x[0] != 1152921504606846576ULL + n * inc[0] ||
            x[1] != 17 + n * inc[1]) return 1;
        if (trial >= 0) printf("%d,%llu,%llu,%.6f\n", trial,
            (unsigned long long)n, (unsigned long long)t, (double)t / n);
    }
}
