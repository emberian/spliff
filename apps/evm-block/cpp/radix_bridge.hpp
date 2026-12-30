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

    // A joint B4 and Fp3 mix has at most 81 limbs. The high part
    // is at most 81*63 and Q36 = 2^36 - 303.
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

    // Four radix-64 limbs per dot product. Accumulate the five bytes
    // of each coin separately. Even the joint B4/field mix is bounded by
    // 81 * 63 * 255 per lane. The final byte of the fifth coin uses only
    // one lane of the seventh vector.
#ifdef __APPLE__
    struct PackedCoins {
        uint8x16_t rows[3][7]{};
        void init(const Coins &coins) {
            for (int i = 0; i < LIMBS; ++i)
                for (int k = 0; k < 5; ++k)
                    for (int j = 0; j < 5; ++j) {
                        int idx = 5*j+k;
                        rows[i/4][idx/4][(idx%4)*4+i%4] = u8(coins[i][k]>>(8*j));
                    }
        }
    };
    struct JointMix {
        uint32x4_t sums[7]{};
        template<int N = LIMBS>
        inline void add(const PackedCoins &c, u64 x) {
            static_assert(N==LIMBS || N==6);
            if constexpr (N==6) x &= (1ULL<<36)-1;
            auto raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(x),vdup_n_u64(0)));
            const uint8x16_t idx{0,0,1,2,3,3,4,5,6,6,7,8};
            const int8x16_t shift{0,-6,-4,-2,0,-6,-4,-2,0,-6,-4,-2};
            auto a = vshlq_u8(vqtbl1q_u8(raw,idx),shift);
            auto b = vshlq_u8(vqtbl1q_u8(raw,idx+vdupq_n_u8(1)),shift+vdupq_n_s8(8));
            auto limbs = (a|b)&vdupq_n_u8(63);
            for (int j = 0; j < 7; ++j) {
                sums[j] = vdotq_laneq_u32(sums[j],c.rows[0][j],limbs,0);
                sums[j] = vdotq_laneq_u32(sums[j],c.rows[1][j],limbs,1);
                if constexpr (N==LIMBS)
                    sums[j] = vdotq_laneq_u32(sums[j],c.rows[2][j],limbs,2);
            }
        }
        Weights finish() const {
            Weights w{};
            for (int j = 0; j < 5; ++j)
                for (int k = 0; k < 5; ++k) {
                    int idx = 5*j+k;
                    w[k] += u64(sums[idx/4][idx%4])<<(8*j);
                }
            return reduce(w);
        }
    };

#elif !defined(__AVX512IFMA__)
    struct PackedCoins {
        Coins rows{};
        void init(const Coins &coins) { rows = coins; }
    };
    struct JointMix {
        Weights sums{};
        template<int N = LIMBS>
        void add(const PackedCoins &c, u64 x) { accumulate<N>(sums,c.rows,x); }
        Weights finish() const { return reduce(sums); }
    };
#else
    struct PackedCoins {
        alignas(64) u64 rows[LIMBS][8]{};
        void init(const Coins &coins) {
            for (int i = 0; i < LIMBS; ++i) std::copy_n(coins[i].data(),5,rows[i]);
        }
    };
    struct JointMix {
        __m512i sums = _mm512_setzero_si512();
        template<int N = LIMBS>
        void add(const PackedCoins &c, u64 x) {
            for (int i = 0; i < N; ++i)
                sums = _mm512_madd52lo_epu64(sums,_mm512_load_si512(c.rows[i]),
                                               _mm512_set1_epi64(limb(x,i)));
        }
        Weights finish() const {
            Weights w;
            _mm512_mask_storeu_epi64(w.data(),31,sums);
            return reduce(w);
        }
    };

    // Independent chains for four adjacent field elements. A packed
    // row of coins is loaded once and the four multiply-adds can issue
    // independently, including for the 81-limb joint equation.
    struct FourMix {
        __m512i sums[4]{};
        template<int N = LIMBS>
        void add(const PackedCoins &c, const u64 (&values)[4]) {
            for (int i = 0; i < N; ++i) {
                auto row = _mm512_load_si512(c.rows[i]);
                for (int j = 0; j < 4; ++j)
                    sums[j] = _mm512_madd52lo_epu64(sums[j],row,_mm512_set1_epi64(limb(values[j],i)));
            }
        }
        void finish(Weights *out) const {
            for (int j = 0; j < 4; ++j)
                out[j] = JointMix{sums[j]}.finish();
        }
    };
#endif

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
        Radix64::PackedCoins packed{};
        void setCoins(const Radix64::Coins &source) {
            coins = source;
            packed.init(coins);
        }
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
            for (int i = 0; i < COUNT; ++i) chain[i].setCoins(Radix64::sample(seed,i,0));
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
            ch.setCoins(next);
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
        Radix64::JointMix mix;
        mix.add(chain[q].packed,x.a);
        mix.add(chain[q+1].packed,x.b);
        mix.add(chain[q+2].packed,x.c);
        add(ring,e,mix.finish());
    }
    // One segment normally covers an entire ring. Fuse all equations
    // for each coefficient, falling back to scalar carry handling on
    // the ring that straddles a boundary.
    template<class Field, class Prime = std::nullptr_t>
    void dense(int q, size_t ring, Field field, Prime prime = nullptr) {
        constexpr int samples = std::is_same_v<Prime,std::nullptr_t> ? 0 :
                                PlanarQuoBankLayout::NUM_V4_SAMPLES;
        constexpr int fields = std::is_same_v<Field,std::nullptr_t> ? 0 : 3;
        bool simple = !witness;
        for (int k = 0; k < samples; ++k)
            simple &= chain[k].count <= Radix64::CAPACITY-64;
        for (int k = q; k < q+fields; ++k)
            simple &= chain[k].count <= Radix64::CAPACITY-64;
        if (!simple) {
            for (int i = 0; i < 64; ++i) {
                if constexpr (samples)
                    for (int k = 0; k < samples; ++k) term(k,ring,i,prime(k,i));
                if constexpr (fields) term3(q,ring,i,field(i));
            }
            return;
        }
        flush();
        for (int k = 0; k < samples; ++k) chain[k].count += 64;
        for (int k = q; k < q+fields; ++k) chain[k].count += 64;
        Ring out;
        out.lo = 0;
        out.hi = 64;
#if defined(__AVX512IFMA__) && !defined(_WIN32)
        for (int i = 0; i < 64; i += 4) {
            Radix64::FourMix mix;
            if constexpr (samples) {
                for (int k = 0; k < samples; ++k) {
                    u64 v[4];
                    for (int e = 0; e < 4; ++e) v[e] = prime(k,i+e);
                    mix.add<6>(chain[k].packed,v);
                }
            }
            if constexpr (fields) {
                u64 a[4],b[4],c[4];
                for (int e = 0; e < 4; ++e) {
                    auto x = field(i+e);
                    a[e] = x.a;
                    b[e] = x.b;
                    c[e] = x.c;
                }
                mix.add(chain[q].packed,a);
                mix.add(chain[q+1].packed,b);
                mix.add(chain[q+2].packed,c);
            }
            mix.finish(out.w.data()+i);
        }
#else
        for (int i = 0; i < 64; ++i) {
            Radix64::JointMix mix;
            if constexpr (samples)
                for (int k = 0; k < samples; ++k) mix.add<6>(chain[k].packed,prime(k,i));
            if constexpr (fields) {
                Fp3 x = field(i);
                mix.add(chain[q].packed,x.a);
                mix.add(chain[q+1].packed,x.b);
                mix.add(chain[q+2].packed,x.c);
            }
            out.w[i] = mix.finish();
        }
#endif
        sink(worker,ring,out);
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

// Dot up to 320 field scalars against eight coefficients each. With
// h=2^18, xy = lo + h*(sum-lo-hi) + h^2*hi. All three component
// sums fit below 2^47 before the final reconstruction.
struct BridgeBasis {
#ifdef __APPLE__
    struct Half { uint32x4_t low,high,both; };
    struct Entry { Half part[2]; };
    array<array<Entry,5>,64> basis;

    explicit BridgeBasis(const array<array<K0_36,64>,5> &weights) {
        for (int i = 0; i < 64; ++i)
            for (int k = 0; k < 5; ++k)
                for (int j = 0; j < 2; ++j) {
                    u32 l[4],h[4];
                    for (int b = 0; b < 4; ++b) {
                        u64 x = weights[k][i].c[4*j+b];
                        l[b] = x&0x3ffff;
                        h[b] = x>>18;
                    }
                    auto &w = basis[i][k].part[j];
                    w.low = vld1q_u32(l);
                    w.high = vld1q_u32(h);
                    w.both = w.low+w.high;
                }
    }

    K0_36 dot(const RadixAccumulator::Ring &ring) const {
        uint64x2_t lo[4]{},hi[4]{},sum[4]{};
        for (int i = ring.lo; i < ring.hi; ++i)
            for (int k = 0; k < 5; ++k) {
                u64 x = ring[i][k];
                u32 a = x&0x3ffff, b = x>>18;
                for (int j = 0; j < 2; ++j) {
                    const auto &v = basis[i][k].part[j];
                    lo[2*j] = vmlal_n_u32(lo[2*j],vget_low_u32(v.low),a);
                    lo[2*j+1] = vmlal_high_n_u32(lo[2*j+1],v.low,a);
                    hi[2*j] = vmlal_n_u32(hi[2*j],vget_low_u32(v.high),b);
                    hi[2*j+1] = vmlal_high_n_u32(hi[2*j+1],v.high,b);
                    sum[2*j] = vmlal_n_u32(sum[2*j],vget_low_u32(v.both),a+b);
                    sum[2*j+1] = vmlal_high_n_u32(sum[2*j+1],v.both,a+b);
                }
            }
        K0_36 result;
        for (int i = 0; i < 8; ++i) {
            u64 l = lo[i/2][i%2], h = hi[i/2][i%2];
            u64 cross = sum[i/2][i%2]-l-h;
            result.c[i] = q36_reduce(l+(u128(cross)<<18)+(u128(h)<<36));
        }
        return result;
    }
#elif !defined(__AVX512IFMA__)
    array<array<K0_36,64>,5> basis;
    explicit BridgeBasis(const array<array<K0_36,64>,5> &w) : basis(w) {}
    K0_36 dot(const RadixAccumulator::Ring &ring) const {
        u128 acc[8]{};
        for (int i = ring.lo; i < ring.hi; ++i)
            for (int k = 0; k < 5; ++k)
                for (int j = 0; j < 8; ++j)
                    acc[j] += u128(basis[k][i].c[j])*ring[i][k];
        K0_36 r;
        for (int j = 0; j < 8; ++j) r.c[j] = q36_reduce(acc[j]);
        return r;
    }
#else
    // All 320 products are below 2^72. Accumulating both halves
    // independently keeps the low sum below 2^61 and the high below 2^29.
    alignas(64) K0_36 basis[64][5];
    explicit BridgeBasis(const array<array<K0_36,64>,5> &weights) {
        for (int i = 0; i < 64; ++i)
            for (int k = 0; k < 5; ++k) basis[i][k] = weights[k][i];
    }
    K0_36 dot(const RadixAccumulator::Ring &ring) const {
        __m512i low{}, high{};
        for (int i = ring.lo; i < ring.hi; ++i)
            for (int k = 0; k < 5; ++k) {
                auto x = _mm512_set1_epi64(ring[i][k]);
                auto w = _mm512_load_si512(basis[i][k].c.data());
                low = _mm512_madd52lo_epu64(low,w,x);
                high = _mm512_madd52hi_epu64(high,w,x);
            }
        K0_36 result;
        for (int i = 0; i < 8; ++i)
            result.c[i] = q36_reduce(u128(low[i])+(u128(high[i])<<52));
        return result;
    }
#endif
};

} // namespace zkevm
