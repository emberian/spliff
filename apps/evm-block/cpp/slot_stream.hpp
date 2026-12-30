#pragma once
#include "prover_tiles.hpp"

namespace zkevm {

// Every U1 plane is a scalar multiple of the same column functional.
// Only the sampled B4 coordinates have additional bridge coefficients.
struct Hop0Slots {
    using Slots = array<K0_36,8>;
    struct Correction { K0_36 scale; int coeff, next; };
    vector<K0_36> tail, key;
    vector<int> head;
    array<vector<Correction>,16> changes;
    vector<K0_36> scales;
    size_t first = 0;
    int planes = 0;

    void init(const PlanarOsakaHop0Layout &layout, const vector<K0_36> &weights) {
        first = size_t(layout.m_u1_cols)*layout.H0_R_COL;
        planes = layout.u1Planes;
        head.assign(first,-1);
        tail.resize((size_t(layout.m0_total_cols)*layout.H0_R_COL-first)*8);
        key.resize(layout.U1_RINGS*8);
        for (auto v : weights)
            for (int i = 0; i < planes; ++i) {
                scales.push_back(v);
                v = v.scale(85);
            }
    }
    void addCorrection(int worker, size_t ring, int coeff, K0_36 scale) {
        // Different workers own disjoint rings. Each dense ring index
        // stores one list, including repeated samples of the same entry.
        auto &list = changes[worker];
        list.push_back({scale,coeff,head[ring]});
        head[ring] = (int(list.size())-1)*16+worker;
    }
    Slots operator()(size_t ring) const {
        using L = PlanarOsakaHop0Layout;
        Slots out{};
        if (ring >= first) {
            std::copy_n(tail.data()+(ring-first)*8,8,out.data());
            return out;
        }
        int r = int(ring%L::H0_R_COL);
        if (r == L::H0_DPC) return out;
        int offset = int(ring/L::H0_R_COL)*L::H0_DPC+r;
        int g = offset/planes;
        if (g >= T_FOLD*L::U1_RINGS) return out;
        auto &factor = scales[(g/L::U1_RINGS)*planes+offset%planes];
        for (int s = 0; s < 8; ++s) out[s] = factor*key[(g%L::U1_RINGS)*8+s];
        for (int i = head[ring]; i >= 0;) {
            auto &x = changes[i%16][i/16];
            i = x.next;
            const auto &basis = slotBasis36(ring36())[x.coeff];
            for (int s = 0; s < 8; ++s) out[s] = out[s]+x.scale*basis[s];
        }
        return out;
    }
};

#ifdef PROVER
// The first three variables stay inside each ring. Their messages are
// determined by sum_r P[r,s] Q[r,t]. Accumulate this 8 by 8 matrix in
// one streaming pass, then revisit the byte digits at the slot point.
template<class Read>
inline void proveStreamedSlots(const i8 *digits, int cols, int rows, Read read,
        K0_36 target, const LibraMaskK0 &mask, Hash &tr, vector<RoundK0_36> &rounds,
        vector<K0_36> &point, vector<u64> &eval, K0_36 &wAt, K0_36 &qAt) {
    using Slots = Hop0Slots::Slots;
    int nr = std::bit_width(unsigned(rows-1)), nc = std::bit_width(unsigned(cols-1));
    require(rows > 1 && cols > 1 && mask.n_vars==3+nr+nc,"streamed slot dimensions");
    tr.put(target);
    auto send = [&](RoundK0_36 msg) {
        int k = int(point.size());
        auto m = mask.round_poly(k,point);
        msg = {msg.at0+m.at0,msg.at1+m.at1,msg.leading+m.leading};
        require(msg.at0+msg.at1==target,"streamed slot round");
        rounds.push_back(msg);
        tr.put(k);
        tr.put(msg.at0);
        tr.put(msg.leading);
        auto x = sample_k0_36(tr,"sc_r",k);
        point.push_back(x);
        target = msg.eval(x);
        return x;
    };
    auto transform = [&](size_t r) {
        u64 poly[64];
        for (int j = 0; j < 64; ++j) poly[j] = q36_from_i64(digits[r*64+j]);
        return ring36().poly_to_slots_k0(poly);
    };
    constexpr int tasks = 24;
    size_t count = size_t(rows)*cols;
    using Matrix = array<Slots,8>;
    array<Matrix,tasks> partial{};
    par(tasks,[&](int task) {
        // One coefficient sums at most 8*count products of 36-bit
        // integers, safely inside the 128-bit dot accumulators.
        SlotDot36 dot[8][8]{};
        for (size_t r = count*task/tasks; r < count*(task+1)/tasks; ++r) {
            auto p = transform(r), q = read(r);
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) dot[i][j].add(p[i],q[j].c.data());
        }
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) partial[task][i][j] = dot[i][j].finish();
    });
    auto reduceMatrix = [&] {
        Matrix mat{};
        for (auto &part : partial)
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) mat[i][j] = mat[i][j]+part[i][j];
        for (int n = 8; n > 1; n /= 2) {
            RoundK0_36 msg{};
            for (int i = 0; i < n; i += 2) {
                msg.at0 = msg.at0+mat[i][i];
                msg.at1 = msg.at1+mat[i+1][i+1];
                msg.leading = msg.leading+mat[i][i]+mat[i+1][i+1]-mat[i+1][i]-mat[i][i+1];
            }
            auto x = send(msg);
            for (int i = 0; i < n/2; ++i)
                for (int j = 0; j < n/2; ++j) {
                    auto line = [&](int l) {
                        return mat[l][2*j]+x*(mat[l][2*j+1]-mat[l][2*j]);
                    };
                    auto a = line(2*i);
                    mat[i][j] = a+x*(line(2*i+1)-a);
                }
        }
    };
    reduceMatrix();
    auto eq = buildEqK0_36(point);
    struct Pair { K0_36 p,q; };
    // Repeat the same reduction for groups of eight rows. Store only
    // the slot evaluations in private tiles until the three row coins
    // arrive. The last group in each column has implicit zero padding.
    constexpr int width = 8;
    const size_t groups = (rows+width-1)/width;
    require(rows > width/2,"row prefix shape");
    array<TileStore<Pair>,tasks> panels;
    parChecked(tasks,[&](int task) {
        SlotDot36 dot[width][width]{};
        vector<Pair> column(groups*width);
        for (int c = cols*task/tasks; c < cols*(task+1)/tasks; ++c) {
            for (int i = 0; i < rows; ++i) {
                size_t r = size_t(c)*rows+i;
                auto p = transform(r), q = read(r);
                SlotDot36 a,b;
                for (int s = 0; s < 8; ++s) {
                    a.add(eq[s],p[s].c.data());
                    b.add(eq[s],q[s].c.data());
                }
                column[i] = {a.finish(),b.finish()};
            }
            for (size_t r = 0; r < column.size(); r += width)
                for (int i = 0; i < width; ++i)
                    for (int j = 0; j < width; ++j)
                        dot[i][j].add(column[r+i].p,column[r+j].q.c.data());
            panels[task].write(size_t(c-cols*task/tasks)*column.size(),column);
        }
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < width; ++j) partial[task][i][j] = dot[i][j].finish();
    });
    reduceMatrix();
    auto eqGroup = buildEqK0_36({point.data()+3,3});
    vector<Pair> data(size_t(cols)*groups);
    parChecked(tasks,[&](int task) {
        vector<Pair> column(groups*width);
        for (int c = cols*task/tasks; c < cols*(task+1)/tasks; ++c) {
            panels[task].read(size_t(c-cols*task/tasks)*column.size(),column);
            for (size_t g = 0; g < groups; ++g) {
                SlotDot36 a,b;
                for (int i = 0; i < width; ++i) {
                    auto &x = column[g*width+i];
                    a.add(eqGroup[i],x.p.c.data());
                    b.add(eqGroup[i],x.q.c.data());
                }
                data[c*groups+g] = {a.finish(),b.finish()};
            }
        }
        panels[task].file.reset();
    });

    // Odd widths have a virtual zero on the right. Each worker compacts
    // its own columns in place, then the column dimension folds serially.
    auto reduce = [&](int m,int pitch,int width) {
        for (; width > 1; width = (width+1)/2) {
            int nt = std::min(tasks,m);
            array<RoundK0_36,tasks> parts{};
            par(nt,[&](int t) {
                SlotDot36 a,b,d;
                for (int c = m*t/nt; c < m*(t+1)/nt; ++c) {
                    auto *row = data.data()+size_t(c)*pitch;
                    for (int i = 0; i < width; i += 2) {
                        auto l = row[i], h = i+1 < width ? row[i+1] : Pair{};
                        a.add(l.p,l.q.c.data());
                        b.add(h.p,h.q.c.data());
                        d.add(h.p-l.p,(h.q-l.q).c.data());
                    }
                }
                parts[t] = {a.finish(),b.finish(),d.finish()};
            });
            RoundK0_36 msg{};
            for (int i = 0; i < nt; ++i) {
                msg.at0 = msg.at0+parts[i].at0;
                msg.at1 = msg.at1+parts[i].at1;
                msg.leading = msg.leading+parts[i].leading;
            }
            auto x = send(msg);
            par(nt,[&](int t) {
                for (int c = m*t/nt; c < m*(t+1)/nt; ++c) {
                    auto *row = data.data()+size_t(c)*pitch;
                    for (int i = 0; i < width; i += 2) {
                        auto l = row[i], h = i+1 < width ? row[i+1] : Pair{};
                        row[i/2] = {l.p+x*(h.p-l.p),l.q+x*(h.q-l.q)};
                    }
                }
            });
        }
    };
    reduce(cols,int(groups),int(groups));
    for (int c = 0; c < cols; ++c) data[c] = data[size_t(c)*groups];
    reduce(1,cols,cols);
    wAt = data[0].p;
    qAt = data[0].q;
    require(wAt*qAt+mask.eval_at_point(point)==target,"streamed slot endpoint");
    auto eqRow = buildEqK0_36({point.data()+3,size_t(nr)});
    eval.resize(size_t(cols)*64);
    par(cols,[&](int c) {
        SlotDot36 dot[8]{};
        for (int i = 0; i < rows; ++i) {
            auto p = transform(size_t(c)*rows+i);
            for (int s = 0; s < 8; ++s) dot[s].add(eqRow[i],p[s].c.data());
        }
        for (int s = 0; s < 8; ++s)
            std::copy_n(dot[s].finish().c.begin(),8,eval.data()+size_t(c)*64+s*8);
    });
}
#endif
} // namespace zkevm
