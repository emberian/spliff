#pragma once
#include "trace.hpp"

// Schedule the reference affine DAG as a streaming transducer. A row
// consumes its W' line, runs the newly available operations, and emits V'.
// Reuse a register only after the last read, including output checks.
struct Program {
    struct Step {
        u16 dest, src[9];
        i8 scale[9], count;
    };
    struct Gate {
        int stop;
        u16 w, v;
    };
    vector<Step> ops;
    vector<Gate> gates;
    vector<u16> input, output;
    int slots = 2;
    explicit Program(bool sim) {
        Dag d(sim);
        circuit(d, sim);
        vector<int> uses(d.size()), reg(d.size(), -1), free;
        for (auto &o : d.ops)
            for (int i = 0; i < o.count; i++)
                ++uses[o.src[i]];
        for (int i : d.v)
            ++uses[i];
        for (int i : d.out)
            ++uses[i];
        reg[0] = 0;
        reg[1] = 1;
        auto put = [&](int i) {
            int r = free.empty() ? slots++ : free.back();
            if (!free.empty())
                free.pop_back();
            CHECK(r < 65536 && reg[i] < 0);
            reg[i] = r;
            return u16(r);
        };
        auto read = [&](int i) {
            CHECK(reg[i] >= 0 && uses[i] > 0);
            if (!--uses[i] && reg[i] > 1)
                free.push_back(reg[i]);
            return u16(reg[i]);
        };
        if (sim)
            for (int j = 0; j < d.inputs; j++)
                input.push_back(put(2 + j));
        ops.reserve(d.ops.size());
        gates.reserve(d.n);
        for (int j = 0; j < d.n; j++) {
            u16 w = put(d.wbase + j);
            int stop = j == d.n - 1 ? int(d.ops.size()) : d.v[j] - d.base + 1;
            while (int(ops.size()) < stop) {
                auto &o = d.ops[ops.size()];
                Step ins{};
                ins.count = o.count;
                ins.dest = put(d.base + int(ops.size()));
                for (int k = 0; k < o.count; k++) {
                    ins.scale[k] = o.scale[k];
                    ins.src[k] = read(o.src[k]);
                }
                ops.push_back(ins);
            }
            gates.push_back({int(ops.size()), w, read(d.v[j])});
        }
        for (int x : d.out)
            output.push_back(read(x));
        CHECK(std::all_of(uses.begin(), uses.end(), [](int x) { return x == 0; }));
    }
};

// Each register is a single line of 64 lanes, with T interleaved columns.
// The verifier checks bounds in i32 before reuse. Compact may skip those
// checks on its own internally generated wires.
struct Affine {
    static constexpr int line = Slice * T;
    Program code;
    vector<i16> mem;
    explicit Affine(bool sim) : code(sim), mem(code.slots * line) {}
    void begin(const Target &target, const i16 *pub) {
        for (int j = 0; j < line; j++)
            mem[line + j] = target.sigma[j % T];
        for (int i = 0; i < int(code.input.size()); i++)
            memcpy(&mem[code.input[i] * line], pub + i * line, line * 2);
    }
    template <bool check> void run(int first, int rows, i16 *z) {
        // Distinct lane ranges independently execute the same program.
        constexpr int width = 96;
        static_assert(line == width * 12);
        array<bool, 12> ok{};
        par(12, [&](int task) {
            auto p = mem.data() + task * width;
            int begin = first / Slice;
            int op = begin ? code.gates[begin - 1].stop : 0;
            for (int j = 0; j < rows / Slice; j++) {
                auto &g = code.gates[begin + j];
                auto cur = z + j * line + task * width;
                memcpy(p + g.w * line, cur, width * 2);
                for (; op < g.stop; op++) {
                    auto &s = code.ops[op];
                    i32 acc[width] = {};
                    for (int k = 0; k < s.count; k++) {
                        auto src = p + s.src[k] * line;
                        for (int i = 0; i < width; i++)
                            acc[i] += s.scale[k] * src[i];
                    }
                    auto out = p + s.dest * line;
                    int peak = 0;
                    for (int i = 0; i < width; i++) {
                        peak = std::max(peak, std::abs(acc[i]));
                        out[i] = i16(acc[i]);
                    }
                    if (check && peak > 32512)
                        return;
                }
                memcpy(cur, p + g.v * line, width * 2);
            }
            ok[task] = true;
        });
        require(std::all_of(ok.begin(), ok.end(), [](bool x) { return x; }), "affine range");
    }
    void outputs(const i16 *pub) const {
        for (int j = 0; j < int(code.output.size()); j++)
            require(!memcmp(&mem[code.output[j] * line], pub + j * line, line * 2), "output tie");
    }
};

// Transpose taken once for all stripes. Keep only the adjoints used by
// the final inner product, then accumulate lane weights during replay.
struct Tie {
    const Mixer &mix;
    vector<F> lane, w, pub;
    Pair total{};
    Tie(const Dimensions &s, const Mixer &m, const F *r, const Target &goal) : mix(m) {
        Dag d(s.sim);
        circuit(d, s.sim);
        int low = std::countr_zero(unsigned(s.lanes));
        lane = eq(r, low);
        auto row = eq(r + low, s.bits - low);
        vector<F> adj(d.size());
        for (int i = 0; i < d.n; i++)
            adj[d.v[i]] = adj[d.v[i]] + row[i];
        for (int i = int(d.ops.size()) - 1; i >= 0; i--) {
            auto &o = d.ops[i];
            F x = adj[d.base + i];
            for (int k = 0; k < o.count; k++) {
                auto &a = adj[o.src[k]];
                a = a + x.times(o.scale[k]);
            }
        }
        total = mix.dot(goal.sigma) * adj[1];
        w.assign(adj.begin() + d.wbase, adj.begin() + d.base);
        if (d.sim)
            pub.assign(adj.begin() + 2, adj.begin() + d.wbase);
    }
    void update(int l, int i, int rows, const i16 *z, bool isPublic = false) {
        auto &weights = isPublic ? pub : w;
        constexpr int group = 8 * Slice;
        array<Pair, Tile / group> part{};
        CHECK(rows <= Tile && rows % group == 0);
        par(rows / group, [&](int b) {
            Pair acc{};
            for (int j = b * group; j < (b + 1) * group; j += Slice) {
                Pair x{};
                for (int k = 0; k < Slice; k++)
                    x = x + mix.dot(z + (j + k) * T) * lane[l * Slice + k];
                acc = acc + x * weights[(i + j) / Slice];
            }
            part[b] = acc;
        });
        for (int b = 0; b < rows / group; b++)
            total = total + part[b];
    }
};

static void foldBits(const Fold &fold, const u64 *bits, int n, i16 *out) {
    // [column][bit] 64-lane words -> [bit][lane][challenge].
    par(n, [&](int j) {
        i16 *dst = out + j * Slice * T;
        std::fill_n(dst, Slice * T, 0);
        for (int c = 0; c < K; c++) {
            u64 mask = bits[c * n + j];
            while (mask) {
                int k = std::countr_zero(mask);
                mask &= mask - 1;
                for (int t = 0; t < T; t++)
                    dst[k * T + t] += fold.alpha[c * T + t];
            }
        }
    });
}
static void simonInputs(const Dimensions &s, const Fold &fold, int l, i16 *out) {
    vector<u64> data(K * s.inputs);
    par(K, [&](int c) {
        u64 buf[128 * 4];
        inputSeed(c).get(buf, sizeof buf);
        for (int i = 0; i < s.inputs; i++)
            data[c * s.inputs + i] = buf[i * s.words + l];
    });
    foldBits(fold, data.data(), s.inputs, out);
}
