#pragma once
#include <functional>
#include "zk_spliff_pcs.hpp"

namespace zkevm {

// Each segment reads bounded digits x_j and canonical weights w_j.
// Let r and s denote the signed representations of its incoming and
// outgoing residues. Limb i checks
//   sum_j x_j w_ji + r_i - s_i - p_i q + c_i - 64 c_(i+1) = 0.
// The first r and final s are zero. The target is subtracted in the last
// segment. Both outside carries are zero. Summing with weights 64^i and
// then over segments cancels every internal carry and shared residue.
struct Radix64 {
    static constexpr int LIMBS = 11;
    static constexpr int CAPACITY = PlanarQuoBankLayout::SEGMENT_DIGITS;
    static constexpr int WIDTH = 5;
    static constexpr int STRIDE = LIMBS * (WIDTH+1);
    static_assert(STRIDE == PlanarQuoBankLayout::SEGMENT_AUX);
    static constexpr i64 TOP = 4000000;
    static constexpr i64 BOUND = 42*TOP + (85LL*85*85*85-1)/2;
    static constexpr i64 PLACE[WIDTH] = {1,85,85*85,85*85*85,TOP};
    static_assert(i64(CAPACITY)*42*63 + BOUND*(63+1+64) + 2*42 + 63 < i64(Q36/2));
    static constexpr int limb(u64 x, int i) { return int(x >> (6*i)) & 63; }
    using Digits = array<i8, STRIDE>;
    using Coins = array<array<u64,5>,LIMBS>;
    using Weights = array<u64,5>;
    using Sums = array<i64,LIMBS>;

    static void put(i64 z, i8 *dst) {
        require(std::abs(z / TOP) <= 42, "radix quotient or carry outside range");
        dst[4] = i8(z / TOP);
        decompBase85(z % TOP, 4, dst);
    }

    static Digits encode(Sums sums, u64 p, u64 target, bool last, bool check) {
        i128 total = 0;
        for (int i = LIMBS-1; i >= 0; --i) {
            sums[i] -= limb(target, i);
            total = 64*total + sums[i];
        }
        i64 quotient = i64(total / p);
        i64 residue = i64(total % p);
        if (last && check) require(!residue, "integer bridge divisibility");
        Digits data{};
        put(quotient, data.data());
        i64 carry = 0;
        for (int i = 0; i < LIMBS; ++i) {
            i64 rem = ((residue % 64 + 96) % 64) - 32;
            residue = (residue - rem) / 64;
            if (!last) data[WIDTH*LIMBS+i] = i8(rem);
            i64 diff = sums[i] - rem - limb(p,i)*quotient + carry;
            require(diff % 64 == 0, "integer bridge carry");
            carry = diff/64;
            if (i+1 < LIMBS) put(carry, data.data() + WIDTH*(i+1));
        }
        require(!carry && !residue, "integer bridge high carry");
        return data;
    }

    static Coins sample(const Digest &seed, int equation, size_t segment) {
        Hash h("osaka/radix64/limbs/v4");
        h.put(seed);
        h.put(equation);
        h.put(u64(segment));
        Coins coins;
        for (int i = 0; i < LIMBS; ++i) {
            auto v = sample_k0_36(h, "limb", i);
            std::copy_n(v.c.begin(), 5, coins[i].begin());
        }
        return coins;
    }

    template<int N = LIMBS>
    static void accumulate(Weights &out, const Coins &coins, u64 w) {
        for (int i = 0; i < N; ++i) {
            u64 x = limb(w, i);
            for (int k = 0; k < 5; ++k) out[k] += coins[i][k]*x;
        }
    }

    // A joint Fp3 mix has at most 33 limbs. One fold suffices because
    // the high part is at most 33 * 63 and Q36 = 2^36 - 303.
    static Weights reduce(Weights out) {
        for (auto &v : out)
            v = q36_add(v & ((1ULL<<36)-1),303*(v >> 36));
        return out;
    }

    static Weights mix(const Coins &coins, u64 w) {
        Weights out{};
        if (w < (1ULL<<32)) accumulate<6>(out,coins,w);
        else accumulate(out,coins,w);
        return reduce(out);
    }

    // For an internal boundary the very same signed residue digit occurs
    // negatively here and positively in the next segment.
    template<class Emit>
    static void emit(const Coins &coins, u64 p, const Coins *next, Emit fn) {
        Weights q = mix(coins, p);
        for (int i = 0; i < LIMBS; ++i) {
            Weights w{}, rem{};
            for (int k = 0; k < 5; ++k) {
                w[k] = i ? q36_sub(coins[i][k], q36_mul(64,coins[i-1][k])) : q36_sub(0,q[k]);
                if (next) rem[k] = q36_sub((*next)[i][k],coins[i][k]);
            }
            for (int j = 0; j < WIDTH; ++j) {
                Weights d{};
                for (int k = 0; k < 5; ++k) d[k] = q36_mul(w[k],PLACE[j]);
                fn(i*WIDTH+j,d);
            }
            if (next) fn(WIDTH*LIMBS+i,rem);
        }
    }
};

} // namespace zkevm

namespace zkevm {

// One traversal builds the private carries. After their root is absorbed,
// the same traversal builds the public linear form for each ring.
struct RadixAccumulator {
    struct Ring {
        array<Radix64::Weights,64> w{};
        int lo = 64, hi = 0;
        const auto &operator[](int i) const { return w[i]; }
        bool single() const { return hi == lo+1; }
    };
    static constexpr int WORKERS = 16;
    using Sink = std::function<void(int, size_t, const Ring &)>;
    int worker = 0;
    static constexpr int COUNT = PlanarQuoBankLayout::NUM_QUO_SCALARS;
    static constexpr size_t MASK = SIZE_MAX/2;
    struct Chain {
        int count = 0, group = 0;
        Radix64::Sums sums{};
        Radix64::Coins coins{};
        u64 target = 0;
    };
    const PlanarOsakaHop0Layout &layout;
    const Digest seed;
    const Sink &sink;
    i8 *witness;
    const i8 *libra;
    bool check;
    vector<Chain> chain;
    array<vector<u64>,5> &maskWeights;
    Radix64::Weights &rhs;
    Ring current{};
    size_t position = SIZE_MAX;

    RadixAccumulator(const PlanarOsakaHop0Layout &l, Digest d, const Sink &f,
                     i8 *data, const i8 *masks, bool honest,
                     array<vector<u64>,5> &mw, Radix64::Weights &target)
        : layout(l), seed(d), sink(f), witness(data), libra(masks), check(honest),
          chain(COUNT), maskWeights(mw), rhs(target) {
        if (!witness) {
            rhs = {};
            for (auto &row : maskWeights) row.assign(PlanarOsakaLibraLayout::OFF_K0*64,0);
            for (int i = 0; i < COUNT; ++i) chain[i].coins = Radix64::sample(seed,i,0);
        }
    }
    static u64 modulus(int q) {
        return q < PlanarQuoBankLayout::NUM_V4_SAMPLES ? spliff::P_B4[q&1] : PRIME_P;
    }
    size_t carryPos(size_t r) const {
        return layout.carryRing() + r + r / layout.H0_DPC;
    }
    void advance(int q, bool last) {
        auto &ch = chain[q];
        require(ch.group < layout.segments, "radix segment index");
        size_t base = (size_t(q)*layout.segments + ch.group)*Radix64::STRIDE;
        if (witness) {
            auto digits = Radix64::encode(ch.sums, modulus(q), last ? ch.target : 0, last, check);
            for (int i = 0; i < Radix64::STRIDE; ++i)
                witness[64*carryPos((base+i)/64)+(base+i)%64] = digits[i];
            ch.sums = {};
            if (!last)
                for (int i = 0; i < Radix64::LIMBS; ++i)
                    ch.sums[i] = digits[Radix64::LIMBS*Radix64::WIDTH+i];
        } else {
            auto next = Radix64::sample(seed, q, ch.group+1);
            Radix64::emit(ch.coins, modulus(q), last ? nullptr : &next, [&](int i, auto w) {
                add(carryPos((base+i)/64),int((base+i)%64),w);
            });
            if (last) {
                auto target = Radix64::mix(ch.coins, ch.target);
                for (int k = 0; k < 5; ++k) rhs[k] = q36_add(rhs[k],target[k]);
            }
            ch.coins = next;
        }
        ++ch.group;
        ch.count = 0;
    }

    void flush() {
        if (position == SIZE_MAX) return;
        sink(worker,position,current);
        position = SIZE_MAX;
        std::fill(current.w.begin()+current.lo,current.w.begin()+current.hi,Radix64::Weights{});
        current.lo = 64;
        current.hi = 0;
    }
    void add(size_t ring, int e, const Radix64::Weights &w) {
        if (ring >= MASK) {
            for (int k = 0; k < 5; ++k) {
                auto &x = maskWeights[k][64*(ring-MASK)+e];
                x = q36_add(x,w[k]);
            }
            return;
        }
        if (position != ring) {
            flush();
            position = ring;
        }
        current.lo = std::min(current.lo,e);
        current.hi = std::max(current.hi,e+1);
        for (int k = 0; k < 5; ++k) current.w[e][k] = q36_add(current.w[e][k], w[k]);
    }
    void term(int q, size_t ring, int e, u64 coeff) {
        auto &ch = chain[q];
        if (ch.count == Radix64::CAPACITY) advance(q,false);
        ++ch.count;
        if (!coeff) return;
        if (witness) {
            i64 x = ring >= MASK ? libra[(ring-MASK)*64+e] : witness[ring*64+e];
            if (!x) return;
            for (int i = 0; i < Radix64::LIMBS; ++i)
                ch.sums[i] += x * Radix64::limb(coeff,i);
        } else add(ring,e,Radix64::mix(ch.coins,coeff));
    }
    void term3(int q, size_t ring, int e, Fp3 x) {
        // These three chains always receive one term per field element.
        // Keep the scalar path at boundaries so carries stay in order.
        if (witness || chain[q].count == Radix64::CAPACITY ||
            chain[q+1].count == Radix64::CAPACITY || chain[q+2].count == Radix64::CAPACITY) {
            term(q,ring,e,x.a);
            term(q+1,ring,e,x.b);
            term(q+2,ring,e,x.c);
            return;
        }
        ++chain[q].count;
        ++chain[q+1].count;
        ++chain[q+2].count;
        Radix64::Weights w{};
        Radix64::accumulate(w,chain[q].coins,x.a);
        Radix64::accumulate(w,chain[q+1].coins,x.b);
        Radix64::accumulate(w,chain[q+2].coins,x.c);
        add(ring,e,Radix64::reduce(w));
    }
    void target3(int q, Fp3 x) {
        chain[q].target = x.a;
        chain[q+1].target = x.b;
        chain[q+2].target = x.c;
    }
    // A batch owns disjoint complete rings. All its chains advance by
    // the same number of terms including zeros. Split at every segment
    // boundary so only the calling thread emits carries or changes coins.
    template<class Fn>
    void batch(int groups, int terms, std::initializer_list<int> ids, Fn fn) {
        for (int first = 0; first < groups;) {
            int count = groups-first;
            for (int q : ids)
                count = std::min(count,(Radix64::CAPACITY-chain[q].count)/terms);
            if (count < 4) {
                fn(*this,first++);
                continue;
            }
            if (!witness) flush();
            int tasks = std::min(WORKERS,count);
            array<array<Radix64::Sums,COUNT>,WORKERS> partial{};
            parChecked(tasks,[&](int task) {
                RadixAccumulator part = *this;
                part.worker = task;
                for (int q : ids) part.chain[q].sums = {};
                int begin = first+count*task/tasks, end = first+count*(task+1)/tasks;
                for (int i = begin; i < end; ++i) fn(part,i);
                if (!witness) part.flush();
                for (int q : ids) {
                    require(part.chain[q].count == chain[q].count+(end-begin)*terms,
                            "radix batch length");
                    partial[task][q] = part.chain[q].sums;
                }
            });
            for (int q : ids) {
                chain[q].count += count*terms;
                if (witness)
                    for (int task = 0; task < tasks; ++task)
                        for (int i = 0; i < Radix64::LIMBS; ++i)
                            chain[q].sums[i] += partial[task][q][i];
            }
            first += count;
        }
    }
    void finish() {
        for (int q = 0; q < COUNT; ++q) advance(q,true);
        if (!witness) flush();
    }
};

} // namespace zkevm
