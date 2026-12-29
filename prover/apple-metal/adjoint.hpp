#pragma once
#include "ring.hpp"

#include <map>
namespace paired {
// Collect incoming edges by reverse depth and arity at descriptor load.
// All the sources for one batch are finalized by earlier depths. Splitting
// high fan-out into groups of seven keeps each lane below 8p < 2^64.
struct Reverse {
    const ConeDesc &d;
    vector<F> adj;
    using Entry = std::pair<int, int>;
    struct Batch {
        size_t first, last;
        int code;
    };
    vector<u16> indices;
    vector<Batch> batches;
    explicit Reverse(const ConeDesc &c) : d(c), adj(d.total_wires()) {
        require(adj.size() <= 65536, "DAG index width");
        vector<vector<Entry>> from(adj.size());
        vector<int> depth(adj.size());
        std::map<Entry, vector<u16>> groups;
        for (int i = int(d.ops.size()); i-- > 0;) {
            int wire = i + d.base;
            auto &op = d.ops[i];
            for (int j = 0; j < op.count; ++j) {
                int y = op.src[j];
                depth[y] = std::max(depth[y], depth[wire] + 1);
                from[y].emplace_back(op.scale[j], wire);
            }
        }
        for (int i = 1; i < int(adj.size()); ++i) {
            auto &src = from[i];
            if (src.empty())
                continue;
            std::sort(src.begin(), src.end());
            int neg = src[0].first < 0 ? -src[0].first : 0;
            require(!neg || neg == 1 || neg == 2 || neg == 4, "reverse coefficient");
            size_t j = 0;
            for (auto term : src) {
                require(term.first == (j == 0 && neg ? -neg : 1), "edge order");
                ++j;
            }
            j = 0;
            while (j < src.size()) {
                int n = std::min<size_t>(7, src.size() - j);
                // Low three bits encode the number of terms. Other bits
                // give the magnitude of the optional negative edge.
                int code = n + 8 * (j == 0 ? neg : 0);
                auto &a = groups[{depth[i], code}];
                a.push_back(i);
                for (int k = 0; k < n; ++k)
                    a.push_back(src[j++].second);
            }
        }
        for (auto &[key, g] : groups) {
            batches.push_back({indices.size(), indices.size() + g.size(), key.second});
            indices.insert(indices.end(), g.begin(), g.end());
        }
    }
    template <int N, int Minus>
    static void collect(F *__restrict a, const u16 *__restrict p, const u16 *end) {
        for (; p < end; p += N + 1) {
            F x = a[p[0]];
            if constexpr (Minus > 0) {
                F y = a[p[1]];
                if constexpr (Minus > 1) {
                    // Multiplication by two is a 61-bit rotate modulo p.
                    constexpr int bits = std::countr_zero(unsigned(Minus));
                    auto rot = [](u64 k) { return ((k << bits) & PRIME61) | (k >> (61 - bits)); };
                    y = {rot(y.a), rot(y.b), rot(y.c)};
                }
                x.a += PRIME61 - y.a;
                x.b += PRIME61 - y.b;
                x.c += PRIME61 - y.c;
            }
#pragma clang loop unroll(full)
            for (int i = Minus ? 2 : 1; i <= N; ++i) {
                auto y = a[p[i]];
                x.a += y.a;
                x.b += y.b;
                x.c += y.c;
            }
            auto red = [](u64 v) {
                if constexpr (N > 1)
                    v = (v & PRIME61) + (v >> 61);
                return fp61_canonical(v);
            };
            a[p[0]] = {red(x.a), red(x.b), red(x.c)};
        }
    }
    template <int Minus> static void batch(int n, F *a, const u16 *p, const u16 *end) {
        switch (n) {
        case 1:
            return collect<1, Minus>(a, p, end);
        case 2:
            return collect<2, Minus>(a, p, end);
        case 3:
            return collect<3, Minus>(a, p, end);
        case 4:
            return collect<4, Minus>(a, p, end);
        case 5:
            return collect<5, Minus>(a, p, end);
        case 6:
            return collect<6, Minus>(a, p, end);
        case 7:
            return collect<7, Minus>(a, p, end);
        default:
            throw std::logic_error("invalid batch size");
        }
    }
    double apply(span<const F> gate, span<const F> outputs, span<const F> ties) {
        std::fill(adj.begin(), adj.end(), F{});
        for (u32 i = 0; i < d.n; ++i)
            adj[d.v_rows[i]] = adj[d.v_rows[i]] + gate[i];
        for (u32 i = 0; i < d.outputs; ++i)
            adj[d.out_wires[i]] = adj[d.out_wires[i]] + outputs[i];
        for (u32 i = 0; i < d.ties; ++i) {
            adj[d.wbase + i] = adj[d.wbase + i] + ties[i];
            adj[2 + i] = adj[2 + i] - ties[i];
        }
        double start = now_ms();
        for (auto b : batches) {
            const auto p = indices.data() + b.first, end = indices.data() + b.last;
            auto a = adj.data();
            int n = b.code & 7;
            switch (b.code >> 3) {
            case 0:
                batch<0>(n, a, p, end);
                break;
            case 1:
                batch<1>(n, a, p, end);
                break;
            case 2:
                batch<2>(n, a, p, end);
                break;
            case 4:
                batch<4>(n, a, p, end);
                break;
            default:
                throw std::logic_error("invalid edge");
            }
        }
        return now_ms() - start;
    }
};

// One affine adjoint per cone. Move private input coefficients onto the
// corresponding witness wires. The fixed IV and padding instead contribute
// a public constant and independent tie constraints.
struct Tie {
    Weights gate, lane;
    Pair pub{};
    double reverse = 0;
    Tie(Reverse &rev, const Instance &in, span<const F> r, const Transcript &tr, span<const Pair> cols) {
        const Shape &s = in.s;
        auto &d = s.dag;
        int low = lg(s.lanes);
        lane = build_eq_fp3(r.first(low));
        gate = build_eq_fp3(r.subspan(low));
        SampleFp3 pin(tr.draw("spliff/paired/pins/v2"));
        Weights outputs(d.outputs), ties(d.ties), io(256);
        for (auto &x : outputs)
            x = pin.field();
        if (in.sha())
            for (unsigned i = 0; i < d.ties; ++i)
                if (fixedInput(i) >= 0)
                    ties[i] = pin.field();
        reverse = rev.apply(gate, outputs, ties);
        auto &adj = rev.adj;
        F constant = adj[1];
        for (unsigned j = 0; j < d.inputs; ++j) {
            F a = adj[2 + j];
            if (j >= d.ties)
                io[j - d.ties] = a;
            else if (!in.sha() || fixedInput(j) < 0)
                adj[d.wbase + j] = adj[d.wbase + j] + a;
            else if (fixedInput(j))
                constant = constant + a;
        }
        for (unsigned j = 0; j < d.outputs; ++j)
            io[256 - d.outputs + j] = F{} - outputs[j];
        gate.assign(adj.begin() + d.wbase, adj.begin() + d.base);
        Weights lut(32 * 256);
        for (int j = 0; j < 32; ++j) {
            auto p = lut.data() + 256 * in.byteAt(8 * j);
            for (int i = 1; i < 256; ++i)
                p[i] = p[i & (i - 1)] + io[8 * j + std::countr_zero(unsigned(i))];
        }
        vector<Pair> sums(s.K);
        par_for(s.K, [&](int j) {
            F acc = constant;
            for (int l = 0; l < s.lanes; ++l) {
                const u8 *row = in.pub.data() + 32 * (j * s.lanes + l);
                F val{};
                for (int k = 0; k < 32; ++k)
                    val = val + lut[k * 256 + row[k]];
                acc = acc + val * lane[l];
            }
            sums[j] = cols[j] * acc;
        });
        for (auto x : sums)
            pub = pub + x;
    }
    Weights expand(int rows) const {
        Weights w(rows);
        par_for(gate.size(), [&](int i) {
            for (size_t j = 0; j < lane.size(); ++j)
                w[i * lane.size() + j] = gate[i] * lane[j];
        });
        return w;
    }
};
} // namespace paired
