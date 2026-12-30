#pragma once
#include "zk_spliff_pcs.hpp"

namespace zkevm {

// The selector depends only on row bits 21 and above. It is constant
// over each stripe, and zero in unused stripes of the table's last box.
// Bits above the table box are already handled by the leaf top mask.
struct GramSelector {
    vector<Fp3> weights;

    void sample(Hash &tr, int epochs) {
        weights.assign(std::bit_ceil(unsigned(epochs)), Fp3::zero());
        for (int i = 0; i < epochs; ++i)
            weights[i] = squeezeFp3(tr, "rho_epoch");
    }

    void fold(int round, Fp3 r) {
        if (round < GramEpoch::LOG_ROWS || weights.size() == 1) return;
        for (size_t i = 0; i < weights.size() / 2; ++i) {
            Fp3 a = weights[2*i], b = weights[2*i+1];
            weights[i] = a + (b-a) * r;
        }
        weights.resize(weights.size() / 2);
    }

    Fp3 eval(const vector<Fp3> &point) const {
        GramSelector copy = *this;
        for (int i = GramEpoch::LOG_ROWS; i < int(point.size()); ++i)
            copy.fold(i, point[i]);
        require(copy.weights.size() == 1, "Gram selector depth");
        return copy.weights.front();
    }
};

using GramSelectors = array<GramSelector, OsakaVk::NUM_TABLES>;

// The symmetric off-diagonal entries occur twice. The diagonal encodes
// the linear claim too, since the committed output columns are binary.
template<class Visit>
inline void visitGramWeights(const array<i8, K_COLS * T_FOLD> &alpha,
                             const array<Fp3, T_FOLD> &a, const array<Fp3, T_FOLD> &d,
                             Fp3 gamma, const GramSelector &rho, int epochs, Visit visit) {
    array<Fp3, K_COLS> uA{}, uD{};
    for (int c = 0; c < K_COLS; ++c)
        for (int j = 0; j < T_FOLD; ++j) {
            int al = alpha[c * T_FOLD + j];
            uA[c] = uA[c] + a[j].scaleInt(al);
            uD[c] = uD[c] + d[j].scaleInt(al);
        }
    int idx = 0;
    for (int r = 0; r < K_COLS; ++r)
        for (int c = r; c < K_COLS; ++c, ++idx) {
            Fp3 w = r == c ? uA[r] * (uD[r] - gamma) : uA[r] * uD[c] + uA[c] * uD[r];
            for (int e = 0; e < epochs; ++e)
                visit(e, idx, rho.weights[e] * w);
        }
}

#ifdef PROVER
// Gather the stripe from each column with the original pitch. Never
// read into the next column when the last stripe has fewer blocks.
inline vector<u32> computeGramEpochs(spliff::SharedBuf<u32> &bits, int rows, bool gpu) {
    require(rows > 0 && rows % H_BLK == 0 && bits.n == size_t(rows/32) * K_COLS,
            "Gram input shape");
    const int count = GramEpoch::count(rows);
    vector<u32> upper(size_t(count) * GramEpoch::UPPER);
    spliff::SharedBuf<u32> gram(K_COLS * K_COLS, gpu), tile;
    if (count > 1) tile.alloc(size_t(GramEpoch::ROWS / 32) * K_COLS, gpu);
    for (int e = 0; e < count; ++e) {
        const int start = e * GramEpoch::ROWS;
        const int len = std::min(GramEpoch::ROWS, rows - start);
        if (count > 1)
            par(K_COLS, [&](int c) {
                std::copy_n(bits.p + size_t(c) * (rows/32) + start/32, len/32,
                            tile.p + size_t(c) * (len/32));
            });
        spliff::compute_gram(count == 1 ? bits : tile, len, K_COLS, gram, !gpu);
        auto dst = upper.begin() + size_t(e) * GramEpoch::UPPER;
        for (int r = 0; r < K_COLS; ++r)
            dst = std::copy_n(gram.p + r * K_COLS + r, K_COLS - r, dst);
    }
    return upper;
}

// Multiply the quadratic leaf product by the selector. Below bit 21,
// every pair and every aligned chunk of pairs has a constant selector.
// Above it there are only as many pairs as remaining epoch indices.
inline CubicRound gramLeafRound(const vector<Fp3> &u, const vector<Fp3> &w,
                                const GramSelector &rho, int round) {
    require(!u.empty() && u.size() == w.size() && std::has_single_bit(u.size()),
            "Gram sumcheck shape");
    const size_t pairs = std::max<size_t>(1, u.size()/2);
    const int low = std::max(0, GramEpoch::LOG_ROWS - round - 1);
    const size_t chunk = size_t(1) << std::min(12, low);
    vector<CubicRound> partial((pairs + chunk - 1) / chunk);
    par(int(partial.size()), [&](int task) {
        size_t first = task * chunk;
        Fp3 c0{}, at1{}, c2{};
        for (size_t i = first; i < std::min(pairs, first + chunk); ++i) {
            Fp3 a = u[2*i], b = w[2*i];
            Fp3 x = u.size() == 1 ? Fp3{} : u[2*i+1];
            Fp3 y = w.size() == 1 ? Fp3{} : w[2*i+1];
            c0 = c0 + a*b;
            at1 = at1 + x*y;
            c2 = c2 + (x-a)*(y-b);
        }
        Fp3 c1 = at1 - c0 - c2;
        bool varies = round >= GramEpoch::LOG_ROWS && rho.weights.size() > 1;
        size_t idx = varies ? 2*first : first >> low;
        Fp3 v = rho.weights[idx], dv = varies ? rho.weights[idx+1] - v : Fp3{};
        partial[task] = {v*c0, v*c1 + dv*c0, v*c2 + dv*c1, dv*c2};
    });
    CubicRound out{};
    for (const auto &p : partial) {
        out.c0 = out.c0 + p.c0;
        out.c1 = out.c1 + p.c1;
        out.c2 = out.c2 + p.c2;
        out.c3 = out.c3 + p.c3;
    }
    return out;
}

// The epoch selector is constant on each group of eight rows. The
// first three sumcheck messages depend only on the 8 by 8 matrix of
// paired sums. Revisit the tiles once at the resulting point.
struct GramPrefix {
    static constexpr int BITS = 3;
    static constexpr int N = 1<<BITS;
    array<array<Fp3,N>,N> cross{};

    QuadRound round(int k) const {
        QuadRound msg;
        for (int i = 0; i < (N>>k); i += 2) {
            msg.at0 = msg.at0+cross[i][i];
            msg.at1 = msg.at1+cross[i+1][i+1];
            msg.quad = msg.quad+cross[i][i]+cross[i+1][i+1]-cross[i][i+1]-cross[i+1][i];
        }
        return msg;
    }
    void fold(int k, Fp3 r) {
        for (int i = 0; i < (N>>(k+1)); ++i)
            for (int j = 0; j < (N>>(k+1)); ++j) {
                auto eval = [&](int row) {
                    Fp3 a = cross[row][2*j];
                    return a+r*(cross[row][2*j+1]-a);
                };
                Fp3 a = eval(2*i);
                cross[i][j] = a+r*(eval(2*i+1)-a);
            }
    }
};

#endif
} // namespace zkevm
