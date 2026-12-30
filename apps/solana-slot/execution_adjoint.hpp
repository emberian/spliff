#pragma once
#include "execution_rows.hpp"

namespace slot::execution {
using namespace paired;

// At the Boolean sumcheck point the coefficient of a plane factors
// into a gate scalar and a common lane vector. Every edge stays in its
// lane, including public pins. Keep the two factors separate on the CPU.
struct Adjoint {
    // Generate only the requested contiguous gate slice. The top
    // native equality table can otherwise exceed 16 million entries.
    static Weights slice(span<const F> point, int start, int n) {
        int bits = int(point.size()) / 2;
        auto lo = build_eq_fp3(point.first(bits));
        auto hi = build_eq_fp3(point.subspan(bits));
        Weights out(n);
        constexpr int chunk = 4096;
        par_for(ceildiv(n, chunk), [&](int k) {
            for (int i = k * chunk; i < std::min(n, (k + 1) * chunk); ++i) {
                int j = start + i;
                out[i] = lo[j & (lo.size() - 1)] * hi[j >> bits];
            }
        });
        return out;
    }
    struct Part {
        int start;
        Weights lane, gates, high;
    };
    vector<Part> parts;
    void append(Tile t, span<const F> point, F &constant, auto reverse) {
        int bits = lg(t.lanes);
        auto &part = parts.emplace_back();
        part.start = t.start;
        part.lane = build_eq_fp3(point.first(bits));
#ifdef SLOT_CUDA
        part.high = build_eq_fp3(point.subspan(6, bits - 6));
#endif
        part.gates = slice(point.subspan(bits), t.start / t.lanes, t.width);
        // The lane weights sum to one.
        constant = constant + reverse(part.gates);
    }
    void circuit(const Table &table, const Circuit &c, span<const F> point, SampleFp3 &coins, F &constant) {
        for (auto t : table.tiles)
            append(t, point, constant, [&](Weights &w) {
                F bias{};
                auto add = [&](int i, F a) {
                    if (i < 0) {
                        bias = bias + a;
                        w[~i] = w[~i] - a;
                    } else
                        w[i] = w[i] + a;
                };
                // Carry inputs of later gates are W wires, not V wires.
                // Consume the original V weight before adding any edges.
                for (int i = c.inputs; i < c.size(); ++i) {
                    auto g = c.gates[i - c.inputs];
                    F a = w[i];
                    w[i] = F{} - a - a;
                    add(g.a, a);
                    add(g.b, a);
                }
                for (auto &pin : c.pins) {
                    F r = coins.field();
                    for (auto term : pin)
                        add(term.bit, r.times(term.weight));
                }
                return bias;
            });
    }
    Adjoint(const Shape &s, const Blake &b, span<const F> point, SampleFp3 &coins, F &constant) {
        circuit(s.steps, s.step, point, coins, constant);
        for (auto t : s.blake.tiles) {
            Weights message;
            append(t, point, constant, [&](Weights &w) {
                Weights wires(Blake::input + 56 * 128), gates(512), pub, adj;
                for (int i = 0; i < 512; ++i) {
                    auto a = coins.field();
                    wires[b.last[i / 32] + i % 32] = a;
                    w[Blake::output + i] = w[Blake::output + i] - a;
                }
                F bias{};
                for (int k = 55; k >= 0; --k) {
                    F local{};
                    F *dst = w.data() + Blake::state + k * Blake::internal;
                    std::copy_n(dst, Blake::internal, gates.data() + 192);
                    b.g.adjoint_fp3_split(gates, {&wires[Blake::input + 128 * k], 128}, {}, local, pub, adj);
                    bias = bias + local;
                    std::copy_n(adj.data() + 192, Blake::internal, dst);
                    for (int j = 0; j < 192; ++j) {
                        auto &a = wires[b.sources[k][j / 32] + j % 32];
                        a = a + adj[j];
                    }
                }
                for (int i = 0; i < Blake::state; ++i)
                    w[i] = w[i] + wires[i];
                message.assign(wires.begin() + Blake::state, wires.begin() + Blake::input);
                return bias;
            });
            int pos = s.message_start + t.first / 256 * Blake::state;
            parts.push_back({pos, parts.back().lane, std::move(message), {}});
        }
    }
    void expand(Weights &row) const {
        for (auto &part : parts)
            par_for(part.gates.size(), [&](int i) {
                auto dst = row.data() + part.start + i * part.lane.size();
                for (size_t j = 0; j < part.lane.size(); ++j)
                    dst[j] = dst[j] + part.lane[j] * part.gates[i];
            });
    }
    void contract(tucked::NativePoint &p, Section z, const array<Weights, 3> &dual) const {
        for (auto &part : parts) {
            int stride = int(part.lane.size()) / D;
            int start = p.origin + (z.off + part.start) / D;
            require(z.d == 1 && start % stride == 0, "execution contraction alignment");
            auto r = p.coords.subspan(6);
            auto low = build_eq_fp3(r.first(lg(stride)));
            auto high = slice(r.subspan(lg(stride)), start / stride, int(part.gates.size()));
            array<F, 3> factor{};
            auto &lane = part.lane;
            for (int i = 0; i < stride; ++i)
                for (int k = 0; k < 3; ++k) {
                    F block[D];
                    for (int j = 0; j < D; ++j)
                        block[j] = basis(lane[i * D + j], k);
                    factor[k] = factor[k] + low[i] * paired::Point::rowDot(block, dual);
                }
            for (int i = 0; i < int(part.gates.size()); ++i) {
                F x = part.gates[i];
                p.value =
                    p.value + high[i] * (factor[0].times(x.a) + factor[1].times(x.b) + factor[2].times(x.c));
            }
        }
    }
};
} // namespace slot::execution
