#pragma once
#include "solvers.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <array>
#include <vector>
#include <bit>
#include <string>

#define REQUIRE(e)                                                                                      \
    do {                                                                                                \
        if (!(e)) {                                                                                     \
            fprintf(stderr, "failed %s in %s:%d\n", #e, __FILE__, __LINE__);                            \
            std::abort();                                                                               \
        }                                                                                               \
    } while (0)

namespace opt {
using std::array, std::vector;
struct Random {
    uint64_t state;
    unsigned next() {
        uint64_t x = (state += 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return unsigned((x ^ (x >> 31)) >> 32);
    }
};
// Reserve a replacement one tick worse than a marginal order. It loses the
// auction and can receive one unit in the adversarial solution.
template<class R> inline Book randomBook(R &rng) {
    for (;;) {
        Book b{};
        for (int i = 0; i < 64; i++) {
            b.p[i] = rng.next() & 65535;
            b.q[i] = rng.next() & 65535;
        }
        b.q[31] = b.q[63] = 0;
        Trade t;
        clear(b, t);
        for (int i = 0; i < 64; i++)
            if (t.x[i] >= 2 && t.x[i] < b.q[i] && t.price > 0 && t.price < 65535) {
                int j = i < 32 ? 31 : 63;
                b.q[j] = 2 + rng.next() % 65534;
                b.p[j] = t.price + (i < 32 ? -1 : 1);
                return b;
            }
    }
}
inline Book book(int id) {
    Random rng{0x411000000ULL + id};
    return randomBook(rng);
}
template<class R> inline Network randomNetwork(R &rng) {
    Network a;
    for (int e = 0; e < 32; e++) {
        a.cap[e] = rng.next() & 65535;
        a.cost[e] = rng.next() % 16000;
    }
    a.cap[0] = 2 + rng.next() % 65534;
    a.cap[1] = 65535;
    a.cost[0] = 5000 + rng.next() % 60535;
    a.cost[1] = a.cost[0] + 1;
    a.cap[2] %= 16001;
    a.cap[17] %= 16001;
    a.amount = a.cap[0] + 32001;
    return a;
}
inline Network network(int id) {
    Random rng{0x522000000ULL + id};
    return randomNetwork(rng);
}
inline Graph graph(int id) {
    Random rng{0x633000000ULL + id};
    Graph g{};
    int p[N];
    for (int i = 0; i < N; i++) {
        p[i] = i;
        std::swap(p[i], p[rng.next() % (i + 1)]);
    }
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++) {
            bool planted = (i & 1) && (j & 1);
            if (j == i + 1 || (i == 0 && j == N - 1) || (!planted && rng.next() % 4 == 0)) {
                g.adj[p[i]] |= 1u << p[j];
                g.adj[p[j]] |= 1u << p[i];
            }
        }
    return g;
}
// Recover a cycle from the graph alone. Try low-degree continuations first.
inline bool cycle(const Graph &g, int *path, int k = 1, unsigned left = (1u << N) - 2) {
    if (!left)
        return g.adj[path[k - 1]] & 1;
    unsigned candidates = left & g.adj[path[k - 1]];
    if (!candidates || !(left & g.adj[0]))
        return false;
    // Every unused vertex needs two cycle neighbors. With only one
    // available among the unused vertices and the root, it must take
    // the current endpoint as its other neighbor, hence must be next.
    for (unsigned m = left; m; m &= m - 1) {
        int i = std::countr_zero(m);
        unsigned available = g.adj[i] & (left | 1);
        if (!(available & (available - 1))) {
            candidates &= 1u << i;
            if (!available || !candidates)
                return false;
        }
    }
    while (candidates) {
        int best = N + 1, v = -1;
        for (unsigned m = candidates; m; m &= m - 1) {
            int i = std::countr_zero(m), d = std::popcount(g.adj[i] & (left | 1));
            if (d < best) {
                v = i;
                best = d;
            }
        }
        path[k] = v;
        if (cycle(g, path, k + 1, left ^ (1u << v)))
            return true;
        candidates ^= 1u << v;
    }
    return false;
}
inline int pairId(int i, int j) {
    if (i > j)
        std::swap(i, j);
    return i * (2 * N - i - 1) / 2 + j - i - 1;
}
struct Cut {
    int u[E], q[N + 1], r[N + 1];
};
inline Cut cycleCut(const int *p) {
    Cut c{};
    for (int i = 0; i < N; i++) {
        int x = p[i], y = p[(i + 1) % N], w = i ? 2 : 3;
        c.u[pairId(x, y)] = w;
        c.r[x] += w;
        c.r[y] += w;
        c.r[N] += w;
    }
    for (int i = 0; i <= N; i++) {
        c.q[i] = c.r[i] / 4;
        c.r[i] %= 4;
    }
    return c;
}
inline Cut separate(const Graph &g) {
    int p[N] = {};
    REQUIRE(cycle(g, p));
    return cycleCut(p);
}
inline long long welfare(const Book &b, const Trade &t) {
    long long w = 0;
    for (int i = 0; i < 64; i++)
        w += (i < 32 ? 1LL : -1LL) * b.p[i] * t.x[i];
    return w;
}
inline long long fee(const Network &a, const Route &r) {
    long long w = 0;
    for (int i = 0; i < 32; i++)
        w += 1LL * a.cost[i] * r.f[i];
    return w;
}
inline void worsen(const Book &b, Trade &t) {
    for (int i = 0; i < 64; i++)
        if (t.x[i] >= 2 && t.x[i] < b.q[i]) {
            int j = i < 32 ? 31 : 63;
            REQUIRE(!t.x[j] && b.q[j] > 1 && b.p[j] == b.p[i] + (i < 32 ? -1 : 1));
            t.x[i]--;
            t.x[j]++;
            return;
        }
    REQUIRE(false);
}
inline void worsen(const Network &a, Route &r) {
    REQUIRE(r.f[0] == a.cap[0] && r.f[1] > 0 && r.f[1] + 1 < a.cap[1]);
    --r.f[0];
    ++r.f[1];
}
inline void worsen(Set &s) {
    s.mask &= s.mask - 1;
    --s.size;
}
} // namespace opt
