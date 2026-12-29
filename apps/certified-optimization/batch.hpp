#pragma once
#include "circuit.hpp"
#include "../../prover/apple-metal/bit_planes.hpp"

namespace opt {
enum class Fault { Honest, One, All, Regime, Primal, Dual };
template<class R, class Sink>
void solve(const Dag &d, int id, Fault fault, R &rng, Sink &s) {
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
}

// The solvers emit variable-width integer fields. Append them to the
// destination in 64x64 tiles and transpose each tile there. Only the
// last, incomplete tile needs scratch beyond the witness allocation.
struct PackedLane {
    u64 *tiles, *tail;
    int i, j, end;
    u64 &word(int bit) const {
        int base = bit & ~63;
        return base < end ? tiles[base] : *tail;
    }
    void put(int &pos, int width, unsigned x) {
        REQUIRE(x < (1u << width));
        int offset = pos & 63;
        word(pos) |= u64(x) << offset;
        pos += width;
        if (offset + width > 64) word(pos - 1) |= x >> (64 - offset);
    }
    void w(int width, unsigned x) { put(i, width, x); }
    void pub(int width, unsigned x) { put(j, width, x); }
};

inline int flip_index(const Dag &d, Fault f) {
    if (f == Fault::Primal) return d.prefix;
    if (f == Fault::Dual)
        return d.kind == Auction ? d.n + 1024 : d.kind == Flow ? d.n - 16 * flowPiBits : 4 * E;
    return -1;
}

// Return the exact set of failing lanes. The constraint outputs must
// match constants supplied by the verifier, even on a dishonest batch.
inline u64 failures(const Job &job, const u64 *w, const u64 *p,
                    vector<u64> &actual, vector<u64> &scratch) {
    const auto &c = job.circuit.cone;
    actual.resize(c.outputs);
    c.eval_64lanes(w, 1, nullptr, nullptr, 0, actual.data(), scratch);
    u64 mask = 0;
    for (u32 j = 0; j < c.outputs; ++j) mask |= actual[j] ^ p[j];
    return mask;
}

template<class R>
void column(const Job &job, int col, Fault fault, R &rng, u64 *w, u64 *p) {
    auto &d = job.dag;
    const int bits = d.n + d.inputs, end = bits & ~63;
    array<u64, 64> tail{};
    // The caller supplies a zero-initialized column.
    for (int lane = 0; lane < 64; ++lane) {
        auto f = lane == 0 || fault == Fault::All ? fault : Fault::Honest;
        PackedLane sink{w + lane, tail.data() + lane, 0, d.n, end};
        solve(d, col * 64 + lane, f, rng, sink);
        REQUIRE(sink.i == d.n && sink.j == bits);
    }
    for (int i = 0; i < end; i += 64) bit_planes::transpose64(w + i);
    if (bits != end) {
        bit_planes::transpose64(tail.data());
        std::copy_n(tail.data(), bits - end, w + end);
    }
    if (int bit = flip_index(d, fault); bit >= 0) w[bit] ^= 1;
    std::copy_n(w + d.n, d.inputs, p);
    job.circuit.constants(p + d.inputs);
}

inline WitnessInputs batch(Job &job) {
    const auto &s = job.pub.shape;
    WitnessInputs witness;
    witness.priv_in.resize(s.priv_in_u64_count());
    vector<u64> errors(s.K);
    int workers = std::min(s.K, g_max_threads);
    par_for(workers, [&](int worker) {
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
        vector<u64> actual, scratch;
        for (int col = worker; col < s.K; col += workers) {
            auto w = witness.priv_in.data() + col * s.total_inputs;
            auto p = job.pub.pub.data() + col * s.outputs;
            column(job, col, Fault::Honest, rng, w, p);
            errors[col] = failures(job, w, p, actual, scratch);
        }
    });
    for (auto mask : errors) require(!mask, "unsatisfied certificate");
    return witness;
}

inline void test_circuit(const Job &job) {
    vector<u64> actual, scratch;
    for (auto f : {Fault::Honest, Fault::One, Fault::All, Fault::Regime, Fault::Primal, Fault::Dual}) {
        Random rng{17};
        vector<u64> w(job.pub.shape.total_inputs), p(job.pub.shape.outputs);
        column(job, 0, f, rng, w.data(), p.data());
        // Scalar encoding is an independent test oracle, never a prover pass.
        Random reference{17};
        for (int lane = 0; lane < 64; ++lane) {
            auto fault = lane == 0 || f == Fault::All ? f : Fault::Honest;
            Scalar scalar(job.dag);
            solve(job.dag, lane, fault, reference, scalar);
            if (int bit = flip_index(job.dag, fault); bit >= 0) scalar.data[bit] ^= 1;
            REQUIRE(scalar.valid(job.dag) == (fault == Fault::Honest));
            for (size_t i = 0; i < w.size(); ++i)
                REQUIRE(int((w[i] >> lane) & 1) == scalar.data[i]);
        }
        u64 bad = f == Fault::Honest ? 0 : f == Fault::All ? ~0ULL : 1;
        require(failures(job, w.data(), p.data(), actual, scratch) == bad, "CONE1/reference mismatch");
    }
}
} // namespace opt
