#include "relation.hpp"
using namespace opt;

static bool feasible(const Book &b, const Trade &t) {
    int net = 0;
    for (int i = 0; i < 64; i++) {
        if (t.x[i] < 0 || t.x[i] > b.q[i])
            return false;
        net += (i < 32 ? 1 : -1) * t.x[i];
    }
    return net == 0;
}
static bool kkt(const Book &b, const Trade &t, int price) {
    for (int i = 0; i < 64; i++) {
        int r = (i < 32 ? 1 : -1) * (b.p[i] - price);
        if ((t.x[i] > 0 && r < 0) || (t.x[i] < b.q[i] && r > 0))
            return false;
    }
    return true;
}
static void difference(const Book &b, const Trade &t, const Trade &a, int price) {
    long long sum = 0;
    for (int i = 0; i < 64; i++) {
        long long term = (i < 32 ? 1LL : -1LL) * (b.p[i] - price) * (t.x[i] - a.x[i]);
        REQUIRE(term >= 0);
        sum += term;
    }
    REQUIRE(sum == welfare(b, t) - welfare(b, a));
}
static void tinyBooks() {
    int vectors = 0, pairs = 0;
    for (int seed = 0; seed < 6561; seed++) {
        int v = seed;
        Book b{};
        for (int i : {0, 1, 32, 33}) {
            b.q[i] = v % 3;
            v /= 3;
            b.p[i] = v % 3;
            v /= 3;
        }
        vector<Trade> feasibleFills;
        long long optimum = 0;
        for (int a = 0; a < 81; a++) {
            Trade x{};
            int m = a;
            for (int i : {0, 1, 32, 33}) {
                x.x[i] = m % 3;
                m /= 3;
            }
            if (feasible(b, x)) {
                feasibleFills.push_back(x);
                optimum = std::max(optimum, welfare(b, x));
            }
        }
        Trade t;
        clear(b, t);
        REQUIRE(feasible(b, t) && welfare(b, t) == optimum && kkt(b, t, t.price));
        for (auto &x : feasibleFills) {
            vectors++;
            bool dual = false;
            for (int p = 0; p <= 2; p++)
                if (kkt(b, x, p)) {
                    dual = true;
                    for (auto &a : feasibleFills) {
                        difference(b, x, a, p);
                        pairs++;
                    }
                }
            REQUIRE(dual == (welfare(b, x) == optimum));
        }
    }
    printf("PASS auction 6561 four-order books, %d feasible vectors, %d termwise comparisons\n", vectors,
           pairs);
}
static bool feasible(const Network &a, const Route &r) {
    int dif[16] = {};
    dif[0] = a.amount;
    dif[15] = -a.amount;
    for (int i = 0; i < 32; i++) {
        if (r.f[i] < 0 || r.f[i] > a.cap[i])
            return false;
        dif[tail(i)] -= r.f[i];
        dif[head(i)] += r.f[i];
    }
    for (int x : dif)
        if (x)
            return false;
    return true;
}
static bool potentials(const Network &a, const Route &r) {
    // Independent residual negative-cycle test, all nodes initially reachable.
    int d[16] = {};
    for (int j = 0; j < 16; j++) {
        bool update = false;
        for (int e = 0; e < 32; e++) {
            int u = tail(e), v = head(e), w = a.cost[e];
            if (r.f[e] < a.cap[e] && d[v] > d[u] + w) {
                d[v] = d[u] + w;
                update = true;
            }
            if (r.f[e] > 0 && d[u] > d[v] - w) {
                d[u] = d[v] - w;
                update = true;
            }
        }
        if (!update)
            return true;
    }
    return false;
}
static void tinyFlows(const Dag &d) {
    int comparisons = 0;
    for (int seed = 0; seed < 243; seed++) {
        Network a{};
        int t = seed;
        for (int i : {0, 1}) {
            a.cap[i] = t % 3;
            t /= 3;
            a.cost[i] = t % 3;
            t /= 3;
        }
        for (int e = 17; e < 30; e += 3) {
            a.cap[e] = 2;
            a.cost[e] = t % 3;
        }
        for (int n = 0; n <= 7; n++) {
            a.amount = n;
            Route r{};
            if (!route(a, r)) {
                REQUIRE(n > a.cap[0] + a.cap[1] + 2);
                continue;
            }
            REQUIRE(feasible(a, r) && potentials(a, r));
            Scalar s(d);
            channels(s, a);
            encodeFlow(s, a, r);
            REQUIRE(s.valid(d));
            for (int i = 0; i <= a.cap[0]; i++)
                for (int j = 0; j <= a.cap[1]; j++) {
                    Route x{};
                    x.f[0] = i;
                    x.f[1] = j;
                    for (int e = 17; e < 30; e += 3)
                        x.f[e] = n - i - j;
                    if (feasible(a, x)) {
                        ++comparisons;
                        long long total = 0;
                        for (int e = 0; e < 32; e++) {
                            long long term =
                                1LL * (x.f[e] - r.f[e]) * (a.cost[e] + r.pi[tail(e)] - r.pi[head(e)]);
                            REQUIRE(term >= 0);
                            total += term;
                        }
                        REQUIRE(total == fee(a, x) - fee(a, r));
                    }
                }
        }
    }
    Network a{};
    a.amount = 1;
    for (int i = 2; i < 17; i++) {
        a.cap[i] = 2;
        a.cost[i] = 65535;
    }
    Route r{};
    REQUIRE(route(a, r) && feasible(a, r) && r.pi[15] == 15 * 65535 && r.pi[15] >= (1 << 18));
    Scalar full(d);
    channels(full, a);
    encodeFlow(full, a, r);
    REQUIRE(full.valid(d));
    ++r.pi[15];
    Scalar invalid(d);
    channels(invalid, a);
    encodeFlow(invalid, a, r);
    REQUIRE(!invalid.valid(d));
    printf("PASS flow %d termwise comparisons, infeasible demands, 15-edge 20-bit potential\n",
           comparisons);
}
static bool feasible(const Graph &g, const Set &s) {
    if (s.size != std::popcount(s.mask) || s.mask >> N)
        return false;
    for (int i = 0; i < N; i++)
        if ((s.mask >> i & 1) && (s.mask & g.adj[i]))
            return false;
    return true;
}
static void batchTests(const Dag &d) {
    int rejected = 0;
    for (int id = 0; id < d.count(); id++) {
        Scalar good(d), bad(d);
        if (d.kind == Auction) {
            auto b = book(id);
            Trade t;
            clear(b, t);
            REQUIRE(feasible(b, t) && kkt(b, t, t.price));
            orders(good, b);
            encodeTrade(good, b, t);
            auto x = t;
            worsen(b, x);
            REQUIRE(feasible(b, x) && welfare(b, x) + 1 == welfare(b, t));
            difference(b, t, x, t.price);
            int lo = 0, hi = 65535;
            for (int i = 0; i < 64; i++) {
                if (i < 32 ? x.x[i] < b.q[i] : x.x[i] > 0)
                    lo = std::max(lo, b.p[i]);
                if (i < 32 ? x.x[i] > 0 : x.x[i] < b.q[i])
                    hi = std::min(hi, b.p[i]);
            }
            REQUIRE(lo > hi);
            orders(bad, b);
            encodeTrade(bad, b, x, true);
        } else if (d.kind == Flow) {
            auto a = network(id);
            Route r;
            REQUIRE(route(a, r) && feasible(a, r) && potentials(a, r));
            channels(good, a);
            encodeFlow(good, a, r);
            auto x = r;
            worsen(a, x);
            REQUIRE(feasible(a, x) && fee(a, x) == fee(a, r) + 1 && !potentials(a, x));
            channels(bad, a);
            encodeFlow(bad, a, x, true);
        } else {
            auto g = graph(id);
            auto x = independent(g);
            auto c = separate(g);
            REQUIRE(x.size == 7 && feasible(g, x));
            encodeSet(good, g, x, c);
            if (id < 64) {
                for (unsigned m = 0; m < (1u << N); m++) {
                    int v = std::popcount(m);
                    if (v > 7)
                        REQUIRE(!feasible(g, {m, v}));
                }
                for (int j = 0; j <= N; j++)
                    for (int off : {0, j == N ? 7 : 4}) {
                        auto tamper = good;
                        tamper.data[4 * E + 6 * j + off] ^= 1;
                        REQUIRE(!tamper.valid(d));
                    }
            }
            worsen(x);
            REQUIRE(x.size == 6 && feasible(g, x));
            encodeSet(bad, g, x, c);
        }
        REQUIRE(good.valid(d) && !bad.valid(d));
        int residual = 0;
        for (auto &r : d.linear) {
            int64_t y = 0;
            for (auto [j, c] : r)
                y += int64_t(c) * bad.data[j];
            if (y) {
                REQUIRE(std::abs(y) == 1);
                residual++;
            }
        }
        REQUIRE(residual == 1);
        rejected++;
        if (!id) {
            for (int j = 0; j < d.n + d.inputs; j++) {
                good.data[j] ^= 1;
                REQUIRE(!good.valid(d));
                good.data[j] ^= 1;
            }
        }
    }
    printf("PASS %s good=%d feasible_gap_one_REJECT=%d single_bit_REJECT=%d\n", d.name(), d.count(),
           rejected, d.n + d.inputs);
}
int main() {
    tinyBooks();
    for (auto k : {Auction, Flow, Packing}) {
        Dag d(k);
        if (k == Flow)
            tinyFlows(d);
        batchTests(d);
    }
}
