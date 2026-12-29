#pragma once
#include "circuit.hpp"

namespace opt {
enum class Fault { Honest, One, All, Regime, Primal, Dual };
template<class R> Scalar encode(const Dag &d, int id, Fault fault, R &rng) {
    Scalar s(d);
    bool bad = fault == Fault::All || fault == Fault::One || fault == Fault::Regime;
    bool adjust = fault == Fault::One || fault == Fault::All;
    if (d.kind == Auction) {
        auto b = randomBook(rng);
        Trade x;
        clear(b, x);
        if (bad) worsen(b, x);
        orders(s, b);
        encodeTrade(s, b, x, adjust);
    } else if (d.kind == Flow) {
        auto a = randomNetwork(rng);
        Route x;
        REQUIRE(route(a, x));
        if (bad) worsen(a, x);
        channels(s, a);
        encodeFlow(s, a, x, adjust);
    } else {
        auto g = graph(id);
        auto x = independent(g);
        auto c = separate(g);
        if (bad) worsen(x);
        if (fault == Fault::Regime) {
            // Lower the rounded bound to six and recompute every quotient.
            int remain = 4, sum[N + 1]{};
            for (int i = 0; i < N; ++i)
                for (int j = i + 1; j < N; ++j) {
                    int &u = c.u[pairId(i, j)];
                    int drop = std::min(u, remain);
                    u -= drop;
                    remain -= drop;
                    for (int v : {i, j, N}) sum[v] += u;
                }
            for (int v = 0; v <= N; ++v) {
                c.q[v] = sum[v] / 4;
                c.r[v] = sum[v] % 4;
            }
            REQUIRE(c.q[N] == x.size);
        }
        encodeSet(s, g, x, c);
    }
    if (fault == Fault::Primal) s.data[d.prefix] ^= 1;
    if (fault == Fault::Dual)
        s.data[d.kind == Auction ? d.n + 1024 : d.kind == Flow ? d.n - 16 * flowPiBits : 4 * E] ^= 1;
    REQUIRE(s.valid(d) == (fault == Fault::Honest));
    return s;
}

// Return the exact set of failing lanes. The constraint outputs must
// match constants supplied by the verifier, even on a dishonest batch.
inline u64 failures(const Job &job, const u64 *w, const u64 *p) {
    const auto &c = job.circuit.cone;
    vector<u64> actual(c.outputs), scratch;
    c.eval_64lanes(w, 1, nullptr, nullptr, 0, actual.data(), scratch);
    u64 mask = 0;
    for (u32 j = 0; j < c.outputs; ++j) mask |= actual[j] ^ p[j];
    return mask;
}

template<class R>
void column(const Job &job, int col, Fault fault, R &rng, u64 *w, u64 *p) {
    auto &d = job.dag;
    for (int lane = 0; lane < 64; ++lane) {
        auto f = lane == 0 || fault == Fault::All ? fault : Fault::Honest;
        auto scalar = encode(d, col * 64 + lane, f, rng);
        for (int i = 0; i < d.n + d.inputs; ++i) w[i] |= u64(scalar.data[i]) << lane;
    }
    std::copy_n(w + d.n, d.inputs, p);
    job.circuit.constants(p + d.inputs);
}

inline WitnessInputs batch(Job &job) {
    const auto &s = job.pub.shape;
    WitnessInputs witness;
    witness.priv_in.resize(s.priv_in_u64_count());
    vector<u64> errors(s.K);
    par_for(s.K, [&](int col) {
        struct Source {
            array<u32, 1024> buf;
            size_t pos = buf.size();
            u32 next() {
                if (pos == buf.size()) {
                    arc4random_buf(buf.data(), sizeof(buf));
                    pos = 0;
                }
                return buf[pos++];
            }
        } rng;
        auto w = witness.priv_in.data() + col * s.total_inputs;
        auto p = job.pub.pub.data() + col * s.outputs;
        column(job, col, Fault::Honest, rng, w, p);
        errors[col] = failures(job, w, p);
    });
    for (auto mask : errors) require(!mask, "unsatisfied certificate");
    return witness;
}

inline void test_circuit(const Job &job) {
    for (auto f : {Fault::Honest, Fault::One, Fault::All, Fault::Regime, Fault::Primal, Fault::Dual}) {
        Random rng{17};
        vector<u64> w(job.pub.shape.total_inputs), p(job.pub.shape.outputs);
        column(job, 0, f, rng, w.data(), p.data());
        u64 bad = f == Fault::Honest ? 0 : f == Fault::All ? ~0ULL : 1;
        require(failures(job, w.data(), p.data()) == bad, "CONE1/reference mismatch");
    }
}
} // namespace opt
