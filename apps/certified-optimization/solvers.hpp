#pragma once
// Freestanding so the same routines also compile as RV64IM guests.
namespace opt {
enum Kind { Auction, Flow, Packing };
constexpr int N = 15, E = N * (N - 1) / 2;
struct Book {
    int q[64], p[64];
};
struct Trade {
    int x[64], price;
};
struct Network {
    int cap[32], cost[32], amount;
};
struct Route {
    int f[32], pi[16];
};
struct Graph {
    unsigned adj[N];
};
struct Set {
    unsigned mask;
    int size;
};

inline void clear(const Book &b, Trade &t) {
    int a[64];
    for (int i = 0; i < 64; ++i) {
        t.x[i] = 0;
        int j = i;
        while (j > (i & 32) && (i < 32 ? b.p[a[j - 1]] < b.p[i] : b.p[a[j - 1]] > b.p[i])) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = i;
    }
    int buy = 0, sell = 32;
    while (buy < 32 && sell < 64) {
        int i = a[buy], j = a[sell];
        if (b.p[i] < b.p[j])
            break;
        int l = b.q[i] - t.x[i], r = b.q[j] - t.x[j], d = l < r ? l : r;
        t.x[i] += d;
        t.x[j] += d;
        buy += l == d;
        sell += r == d;
    }
    t.price = 0;
    for (int i = 0; i < 64; i++)
        if ((i < 32 ? t.x[i] < b.q[i] : t.x[i] > 0) && b.p[i] > t.price)
            t.price = b.p[i];
}
// Parallel payment channels, a chain, skip links, and two return links.
inline constexpr int tail(int e) {
    return e < 2 ? 0 : e < 17 ? e - 2 : e < 30 ? e - 17 : e == 30 ? 7 : 12;
}
inline constexpr int head(int e) {
    return e < 2 ? 15 : e < 17 ? e - 1 : e < 30 ? e - 14 : e == 30 ? 3 : 6;
}
// Successive shortest paths. Reduced costs stay nonnegative on every residual arc.
inline bool route(const Network &a, Route &r) {
    int first[16], next[64], dest[64], cap[64], cost[64];
    for (int i = 0; i < 16; i++) {
        first[i] = -1;
        r.pi[i] = 0;
    }
    for (int e = 0; e < 32; e++) {
        int u = tail(e), v = head(e), h = e * 2;
        next[h] = first[u];
        first[u] = h;
        dest[h] = v;
        cap[h] = a.cap[e];
        cost[h] = a.cost[e];
        next[h + 1] = first[v];
        first[v] = h + 1;
        dest[h + 1] = u;
        cap[h + 1] = 0;
        cost[h + 1] = -a.cost[e];
    }
    int rem = a.amount;
    constexpr int inf = 1 << 29;
    while (rem) {
        int d[16], pred[16], seen = 0;
        for (int i = 0; i < 16; i++)
            d[i] = inf;
        d[0] = 0;
        for (;;) {
            int best = inf, u = -1;
            for (int i = 0; i < 16; i++)
                if (!(seen >> i & 1) && d[i] < best) {
                    best = d[i];
                    u = i;
                }
            if (u < 0)
                return false;
            if (u == 15)
                break;
            seen |= 1 << u;
            for (int h = first[u]; h >= 0; h = next[h])
                if (cap[h]) {
                    int v = dest[h], nd = best + cost[h] + r.pi[u] - r.pi[v];
                    if (nd < d[v]) {
                        d[v] = nd;
                        pred[v] = h;
                    }
                }
        }
        for (int i = 0; i < 16; i++)
            r.pi[i] += d[i] < d[15] ? d[i] : d[15];
        int add = rem;
        for (int v = 15; v; v = dest[pred[v] ^ 1])
            if (cap[pred[v]] < add)
                add = cap[pred[v]];
        for (int v = 15; v; v = dest[pred[v] ^ 1]) {
            int h = pred[v];
            cap[h] -= add;
            cap[h ^ 1] += add;
        }
        rem -= add;
    }
    for (int e = 0; e < 32; e++)
        r.f[e] = cap[e * 2 + 1];
    return true;
}
inline int count(unsigned m) {
    int s = 0;
    while (m) {
        m &= m - 1;
        ++s;
    }
    return s;
}
inline void branch(const Graph &g, unsigned avail, unsigned chosen, int n, Set &best) {
    while (avail && n + count(avail) > best.size) {
        int i = __builtin_ctz(avail);
        avail &= avail - 1;
        branch(g, avail & ~g.adj[i], chosen | (1u << i), n + 1, best);
    }
    if (n > best.size)
        best = {chosen, n};
}
inline Set independent(const Graph &g) {
    Set s = {0, 0};
    branch(g, (1u << N) - 1, 0, 0, s);
    return s;
}
} // namespace opt
