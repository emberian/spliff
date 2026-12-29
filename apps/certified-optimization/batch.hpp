#pragma once
#include "wire.hpp"
// One sink per scalar instance. Parallel tasks own whole 64-lane words.
struct Packed {
    u64 *wbase, *io;
    int stride, lane, i = 0, j = 0;
    void write(u64 *p, int &offset, int width, unsigned x) {
        CHECK(x < (1u << width));
        for (int k = 0; k < width; k++)
            p[(offset++) * stride] |= u64((x >> k) & 1) << lane;
    }
    void w(int width, unsigned x) { write(wbase, i, width, x); }
    void pub(int width, unsigned x) { write(io, j, width, x); }
};
enum class Fault { Honest, One, All, Regime, Rebind };
struct Jobs : Shape {
    vector<opt::Book> books;
    vector<opt::Network> graphs;
    vector<opt::Graph> ilps;
    vector<opt::Trade> trades;
    vector<opt::Route> routes;
    vector<opt::Set> sets;
    vector<opt::Cut> cuts;
    explicit Jobs(Kind k) : Shape(k) {
        if (k == opt::Auction) {
            books.resize(count());
            trades.resize(count());
        }
        if (k == opt::Flow) {
            graphs.resize(count());
            routes.resize(count());
        }
        if (k == opt::Packing) {
            ilps.resize(count());
            sets.resize(count());
            cuts.resize(count());
        }
        par(K, [&](int c) {
            for (int i = c * lanes; i < (c + 1) * lanes; i++) {
                if (k == opt::Auction)
                    books[i] = opt::book(i);
                if (k == opt::Flow)
                    graphs[i] = opt::network(i);
                if (k == opt::Packing)
                    ilps[i] = opt::graph(i);
            }
        });
    }
    void solve(Fault fault) {
        par(K, [&](int c) {
            for (int i = c * lanes; i < (c + 1) * lanes; i++) {
                bool bad =
                    fault == Fault::All || ((fault == Fault::One || fault == Fault::Regime) && i == 0);
                if (kind == opt::Auction) {
                    opt::clear(books[i], trades[i]);
                    if (bad)
                        opt::worsen(books[i], trades[i]);
                } else if (kind == opt::Flow) {
                    CHECK(opt::route(graphs[i], routes[i]));
                    if (bad)
                        opt::worsen(graphs[i], routes[i]);
                } else {
                    sets[i] = opt::independent(ilps[i]);
                    cuts[i] = opt::separate(ilps[i]);
                    if (bad)
                        opt::worsen(sets[i]);
                    if (i == 0 && fault == Fault::Regime) {
                        // Try to certify the smaller objective with a smaller
                        // rounded RHS. Recompute all quotients and remainders.
                        auto &c = cuts[i];
                        int remain = 4;
                        int sum[opt::N + 1] = {};
                        for (int a = 0; a < opt::N; a++)
                            for (int b = a + 1; b < opt::N; b++) {
                                int &u = c.u[opt::pairId(a, b)];
                                int d = std::min(u, remain);
                                u -= d;
                                remain -= d;
                                sum[a] += u;
                                sum[b] += u;
                                sum[opt::N] += u;
                            }
                        for (int j = 0; j <= opt::N; j++) {
                            c.q[j] = sum[j] / 4;
                            c.r[j] = sum[j] % 4;
                        }
                        CHECK(c.q[opt::N] == sets[i].size);
                    }
                }
            }
        });
    }
    void packInputs(Shared<u32> &raw) {
        memset(raw.p, 0, raw.size());
        par(K, [&](int col) {
            for (int lane = 0; lane < lanes; lane++) {
                int i = col * lanes + lane;
                Packed p{(u64 *)raw.p + col * prefix * words + lane / 64, nullptr, words, lane % 64};
                if (kind == opt::Auction)
                    opt::orders(p, books[i]);
                else
                    opt::channels(p, graphs[i]);
                CHECK(p.i == prefix);
            }
        });
    }
    void trace(Statement &s, const Dag &dag, Shared<u32> &raw, Shared<u32> &w, Shared<u32> &v,
               Fault fault) {
        std::fill(s.pub.begin(), s.pub.end(), 0);
        memset(w.p, 0, w.size());
        par(K, [&](int col) {
            auto dst = (u64 *)w.p + col * n * words;
            auto pub = s.pub.data() + col * inputs * words;
            if (prefix)
                memcpy(dst, (u64 *)raw.p + col * prefix * words, prefix * words * 8);
            for (int lane = 0; lane < lanes; lane++) {
                int i = col * lanes + lane;
                Packed p{dst + lane / 64, pub + lane / 64, words, lane % 64, prefix};
                bool adjust = fault == Fault::One || fault == Fault::All;
                if (kind == opt::Auction)
                    opt::encodeTrade(p, books[i], trades[i], adjust);
                if (kind == opt::Flow)
                    opt::encodeFlow(p, graphs[i], routes[i], adjust);
                if (kind == opt::Packing)
                    opt::encodeSet(p, ilps[i], sets[i], cuts[i]);
                CHECK(p.i == used && p.j == inputs);
            }
            auto out = (u64 *)v.p + col * rows * words;
            memcpy(out, dst, n * words * 8);
            std::fill(out + n * words, out + rows * words, 0);
            // On Boolean affine rows parity is the row itself. The verifier
            // computes the signed integer value and never takes parity.
            for (int j = 0; j < int(dag.cone.size()); j++)
                for (int q = 0; q < words; q++) {
                    u64 y = 0;
                    for (auto [i, c] : dag.cone[j]) {
                        CHECK(c == 1 || c == -1);
                        y ^= i < n ? dst[i * words + q] : pub[(i - n) * words + q];
                    }
                    out[(n + j) * words + q] = y;
                }
        });
    }
};
