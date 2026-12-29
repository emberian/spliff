#pragma once
#include "cpu_ntt.hpp"
static void reproject(const u32 *w, Projection &j, Proof &p) {
    vector<i8> j2(j.len * K);
    expandSigns(j.j2, j2.data());
    par(K, [&](int col) {
        vector<i32> u(j.len);
        for (int t = 0; t < j.blocks; t++)
            for (int r = 0; r < K; r++) {
                int sum = 0;
                const auto x = w + (col * j.blocks + t) * (L / 32);
                const auto a = j.raw.p + 2 * r * (L / 32);
                for (int k = 0; k < L / 32; k++)
                    sum += __builtin_popcount(x[k] & a[2 * k]) - __builtin_popcount(x[k] & a[2 * k + 1]);
                u[t * K + r] = sum;
            }
        for (int r = 0; r < K; r++) {
            i64 sum = 0;
            for (int i = 0; i < j.len; i++)
                sum += i64(j2[r * j.len + i]) * u[i];
            CHECK(sum >= INT32_MIN && sum <= INT32_MAX);
            p.y[col * K + r] = sum;
        }
    });
}
