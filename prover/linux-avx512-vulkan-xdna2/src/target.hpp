#pragma once
#include "round.hpp"
struct Target {
    i64 gram[T][T] = {}, linear[T] = {}, sigma[T] = {};
    Target(const u32 *g, const Fold &f) {
        i64 t[K][T] = {};
        par(K, [&](int i) {
            for (int k = 0; k < K; k++)
                for (int j = 0; j < T; j++)
                    t[i][j] += i64(g[i * K + k]) * f.alpha[k * T + j];
        });
        for (int i = 0; i < K; i++)
            for (int j = 0; j < T; j++) {
                i64 v = f.alpha[i * T + j];
                sigma[j] += v;
                linear[j] += v * g[i * K + i];
                for (int k = 0; k < T; k++)
                    gram[j][k] += t[i][k] * v;
            }
    }
    F contract(const Mixer &mix) const {
        F x = {};
        for (int i = 0; i < T; i++)
            x = x + mix.a[i] * mix.dot(gram[i]).y;
        return x - mix.gamma * mix.dot(linear).x;
    }
};
struct PublicFold {
    vector<Folded> v;
    PublicFold(const Statement &s, const Fold &f) : v((s.inputs + s.outputs) * s.lanes * T) {
        f.cpu((const u32 *)s.pub.data(), v.data(), s.lanes * (s.inputs + s.outputs));
    }
};
