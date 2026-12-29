#pragma once
#include "common.hpp"
#include "pq_crypto_native.hpp"

// ============================================================================
// Lockstep CRTP Positive-Cone Circuit System (CircuitOps<Derived>):
//   - IrBackend:     records symbolic CompiledDag ONCE during untimed setup.
//   - PackedBackend: executes compiled native ARM64 -O3 64-lane bit-sliced u64
//                    gates directly into rolling L1 sequential u32 column buffers
//                    (zero bytecode interpreter, zero scattered RMW writes!).
//   - Both backends share 100% of constant-folding logic in CircuitOps<Derived>,
//     guaranteeing wire-for-wire lockstep identity across all circuits!
// ============================================================================

struct LinearOp {
    u8 count;
    i8 scale[9];
    i32 src[9];
};

struct CompiledDag {
    int pub_bits = 0;
    int priv_bits = 0;
    int link_man_bits = 0;
    int n = 0; // committed witness bits per instance == cone rows per instance
    int wbase = 0;
    int base = 0;
    vector<LinearOp> ops;
    vector<i32> v; // size == n
    int size() const { return base + int(ops.size()); }
};

template <class Derived> struct CircuitOps {
    Derived &self() { return static_cast<Derived &>(*this); }
    const Derived &self() const { return static_cast<const Derived &>(*this); }

    auto zero() const { return self().zeroVal(); }
    auto one() const { return self().oneVal(); }
    auto bit(bool b) const { return b ? one() : zero(); }

    template <class X> X neg(X x) {
        if (self().isConst0(x))
            return one();
        if (self().isConst1(x))
            return zero();
        return self().rawNeg(x);
    }

    template <class X> std::pair<X, X> gate2(X a, X b) {
        if (self().isConst0(a))
            return {zero(), b};
        if (self().isConst0(b))
            return {zero(), a};
        if (self().isConst1(a))
            return {b, neg(b)};
        if (self().isConst1(b))
            return {a, neg(a)};
        return self().rawGate2(a, b);
    }

    template <class X> X band(X a, X b) { return gate2(a, b).first; }
    template <class X> X bxor(X a, X b) { return gate2(a, b).second; }

    template <class X> std::pair<X, X> gate3(X a, X b, X c) {
        if (self().isConst0(c))
            return gate2(a, b);
        if (self().isConst0(a))
            return gate2(b, c);
        if (self().isConst0(b))
            return gate2(a, c);
        if (self().isConst1(c)) {
            auto [na_nb, xab] = gate2(neg(a), neg(b));
            return {neg(na_nb), neg(xab)};
        }
        if (self().isConst1(a)) {
            auto [nb_nc, xbc] = gate2(neg(b), neg(c));
            return {neg(nb_nc), neg(xbc)};
        }
        if (self().isConst1(b)) {
            auto [na_nc, xac] = gate2(neg(a), neg(c));
            return {neg(na_nc), neg(xac)};
        }
        return self().rawGate3(a, b, c);
    }

    template <class X> X disjOr(X a, X b) {
        if (self().isConst0(a))
            return b;
        if (self().isConst0(b))
            return a;
        if (self().isConst1(a) || self().isConst1(b))
            return one();
        return self().rawDisjOr(a, b);
    }

    template <class X> X mux(X sel, X t_val, X f_val) {
        if (self().isConst1(sel))
            return t_val;
        if (self().isConst0(sel))
            return f_val;
        if (self().isConst0(t_val) && self().isConst0(f_val))
            return zero();
        if (self().isConst1(t_val) && self().isConst1(f_val))
            return one();
        return disjOr(band(sel, t_val), band(neg(sel), f_val));
    }

    template <class X> std::pair<X, X> condSwap(X swap_bit, X a, X b) {
        return {mux(swap_bit, b, a), mux(swap_bit, a, b)};
    }

    template <class X>
    array<X, 3> skip7(X a, X b, X c, X d, X e, X f, X g) {
        X ins[7] = {a, b, c, d, e, f, g};
        X dyn[7];
        int ndyn = 0, ones = 0;
        for (int i = 0; i < 7; i++) {
            if (self().isConst1(ins[i]))
                ones++;
            else if (!self().isConst0(ins[i]))
                dyn[ndyn++] = ins[i];
        }
        if (ndyn + ones <= 3) {
            while (ones > 0) {
                dyn[ndyn++] = one();
                ones--;
            }
            while (ndyn < 3)
                dyn[ndyn++] = zero();
            auto [co, so] = gate3(dyn[0], dyn[1], dyn[2]);
            return {co, zero(), so};
        }
        return self().rawSkip7(ins);
    }

    template <class X> void assertEq(X a, X b) {
        if ((self().isConst0(a) && self().isConst0(b)) ||
            (self().isConst1(a) && self().isConst1(b)))
            return;
        self().rawAssertEq(a, b);
    }
    template <class X> void assertZero(X a) { assertEq(a, zero()); }

    template <class X> array<X, 32> constW32(u32 val) const {
        array<X, 32> w;
        for (int i = 0; i < 32; i++)
            w[i] = ((val >> i) & 1u) ? one() : zero();
        return w;
    }

    template <class X>
    array<X, 32> rotr32(const array<X, 32> &x, int r) const {
        array<X, 32> y;
        for (int i = 0; i < 32; i++)
            y[i] = x[(i + r) & 31];
        return y;
    }

    template <class X>
    array<X, 32> shr32(const array<X, 32> &x, int r) const {
        array<X, 32> y;
        for (int i = 0; i < 32; i++)
            y[i] = (i + r < 32) ? x[i + r] : zero();
        return y;
    }

    template <class X>
    array<X, 32> xorW32(const array<X, 32> &a, const array<X, 32> &b) {
        array<X, 32> y;
        for (int i = 0; i < 32; i++)
            y[i] = bxor(a[i], b[i]);
        return y;
    }

    template <class X>
    array<X, 32> xor3W32(const array<X, 32> &a, const array<X, 32> &b,
                         const array<X, 32> &c) {
        array<X, 32> y;
        for (int i = 0; i < 32; i++)
            y[i] = gate3(a[i], b[i], c[i]).second;
        return y;
    }

    template <class X>
    array<X, 32> addW32(const array<X, 32> &a, const array<X, 32> &b) {
        array<X, 32> y;
        X carry = zero();
        for (int i = 0; i < 32; i++) {
            auto [c, s] = gate3(a[i], b[i], carry);
            carry = c;
            y[i] = s;
        }
        return y;
    }

    template <class X>
    array<X, 32> add3W32(const array<X, 32> &a, const array<X, 32> &b,
                         const array<X, 32> &c) {
        bool c_zero = true;
        for (int i = 0; i < 32; i++)
            if (!self().isConst0(c[i]))
                c_zero = false;
        if (c_zero)
            return addW32(a, b);
        array<X, 32> y;
        X lo = zero(), hi = zero(), prev = zero();
        for (int i = 0; i < 32; i++) {
            auto [l, h, s] = skip7(a[i], b[i], c[i], zero(), zero(), lo, hi);
            lo = l;
            hi = prev;
            prev = h;
            y[i] = s;
        }
        return y;
    }

    template <class X>
    array<X, 32> add4ConstW32(const array<X, 32> &a, const array<X, 32> &b,
                              const array<X, 32> &c, const array<X, 32> &d,
                              u32 k_const) {
        array<X, 32> y;
        X lo = zero(), hi = zero(), prev = zero();
        for (int i = 0; i < 32; i++) {
            auto [l, h, s] =
                skip7(a[i], b[i], c[i], d[i], bit((k_const >> i) & 1u), lo, hi);
            lo = l;
            hi = prev;
            prev = h;
            y[i] = s;
        }
        return y;
    }

    template <class X>
    array<array<X, 32>, 8> sha256Compress(const array<array<X, 32>, 8> &iv,
                                          const array<array<X, 32>, 16> &m_words,
                                          int out_words = 8) {
        using W = array<X, 32>;
        array<W, 64> w;
        for (int i = 0; i < 16; i++)
            w[i] = m_words[i];
        for (int i = 16; i < 64; i++) {
            W s0 = xor3W32(rotr32(w[i - 15], 7), rotr32(w[i - 15], 18),
                           shr32(w[i - 15], 3));
            W s1 = xor3W32(rotr32(w[i - 2], 17), rotr32(w[i - 2], 19),
                           shr32(w[i - 2], 10));
            w[i] = add4ConstW32(w[i - 16], s0, w[i - 7], s1, 0u);
        }
        auto [a, b, c, d, e, f, g, h] = iv;
        for (int i = 0; i < 64; i++) {
            W S1 = xor3W32(rotr32(e, 6), rotr32(e, 11), rotr32(e, 25));
            W ch, maj;
            for (int j = 0; j < 32; j++) {
                ch[j] = disjOr(band(e[j], f[j]), band(neg(e[j]), g[j]));
                maj[j] = gate3(a[j], b[j], c[j]).first;
            }
            W tmp = add4ConstW32(h, S1, ch, w[i], pq_native::SHA256_K[i]);
            W S0 = xor3W32(rotr32(a, 2), rotr32(a, 13), rotr32(a, 22));
            W t2 = addW32(S0, maj);
            W en = addW32(d, tmp);
            W an = addW32(tmp, t2);
            h = g;
            g = f;
            f = e;
            e = en;
            d = c;
            c = b;
            b = a;
            a = an;
        }
        W st_end[8] = {a, b, c, d, e, f, g, h};
        array<W, 8> res{};
        for (int i = 0; i < 8; i++)
            res[i] = (i < out_words) ? addW32(st_end[i], iv[i])
                                     : constW32<X>(0u);
        return res;
    }

    template <class X>
    void blake3G(array<array<X, 32>, 16> &s, int a, int b, int c, int d,
                 const array<X, 32> &mx, const array<X, 32> &my,
                 bool skip_final_b = false) {
        s[a] = add3W32(s[a], s[b], mx);
        s[d] = rotr32(xorW32(s[d], s[a]), 16);
        s[c] = addW32(s[c], s[d]);
        s[b] = rotr32(xorW32(s[b], s[c]), 12);
        s[a] = add3W32(s[a], s[b], my);
        s[d] = rotr32(xorW32(s[d], s[a]), 8);
        s[c] = addW32(s[c], s[d]);
        if (!skip_final_b)
            s[b] = rotr32(xorW32(s[b], s[c]), 7);
    }

    template <class X>
    array<array<X, 32>, 8> blake3Compress(const array<array<X, 32>, 8> &cv,
                                          const array<array<X, 32>, 16> &m,
                                          const array<X, 32> &block_len,
                                          const array<X, 32> &flags,
                                          int out_words = 8) {
        using W = array<X, 32>;
        array<W, 16> s = {cv[0],
                          cv[1],
                          cv[2],
                          cv[3],
                          cv[4],
                          cv[5],
                          cv[6],
                          cv[7],
                          constW32<X>(pq_native::BLAKE3_IV[0]),
                          constW32<X>(pq_native::BLAKE3_IV[1]),
                          constW32<X>(pq_native::BLAKE3_IV[2]),
                          constW32<X>(pq_native::BLAKE3_IV[3]),
                          constW32<X>(0u),
                          constW32<X>(0u),
                          block_len,
                          flags};
        for (int r = 0; r < 7; r++) {
            const u8 *sc = pq_native::BLAKE3_SCHED[r];
            bool last4 = (r == 6 && out_words <= 4);
            blake3G(s, 0, 4, 8, 12, m[sc[0]], m[sc[1]], false);
            blake3G(s, 1, 5, 9, 13, m[sc[2]], m[sc[3]], false);
            blake3G(s, 2, 6, 10, 14, m[sc[4]], m[sc[5]], false);
            blake3G(s, 3, 7, 11, 15, m[sc[6]], m[sc[7]], false);
            blake3G(s, 0, 5, 10, 15, m[sc[8]], m[sc[9]], last4);
            blake3G(s, 1, 6, 11, 12, m[sc[10]], m[sc[11]], last4);
            blake3G(s, 2, 7, 8, 13, m[sc[12]], m[sc[13]], last4);
            blake3G(s, 3, 4, 9, 14, m[sc[14]], m[sc[15]], last4);
        }
        array<W, 8> out{};
        for (int i = 0; i < 8; i++)
            out[i] = (i < out_words) ? xorW32(s[i], s[i + 8]) : constW32<X>(0u);
        return out;
    }
};

// ============================================================================
// 1. Symbolic DAG Backend (runs ONCE at setup to emit CompiledDag)
// ============================================================================
struct IrBackend : CircuitOps<IrBackend> {
    // Tagged IDs before finalize():
    //   0 = const 0, 1 = const 1
    //   [2 .. 2+pub-1] = public inputs
    //   (1 << 29) | w_idx  = committed wire w_idx
    //   (2 << 29) | op_idx = linear op op_idx
    static constexpr i32 TAG_MASK = 3 << 29;
    static constexpr i32 TAG_W = 1 << 29;
    static constexpr i32 TAG_OP = 2 << 29;

    using X = i32;
    int pub_bits = 0;
    int priv_bits = 0;
    int link_man_bits = 0;
    int n_commit = 0;
    vector<LinearOp> ops;
    vector<i32> v_tagged;

    IrBackend() {
        ops.reserve(1 << 22);
        v_tagged.reserve(1 << 22);
    }

    X zeroVal() const { return 0; }
    X oneVal() const { return 1; }
    bool isConst0(X x) const { return x == 0; }
    bool isConst1(X x) const { return x == 1; }

    X pubInput() { return 2 + pub_bits++; }

    X privBit() {
        priv_bits++;
        X wid = TAG_W | (n_commit++);
        v_tagged.push_back(wid);
        return wid;
    }

    X emitOp(std::initializer_list<std::pair<i32, int>> terms) {
        LinearOp op{};
        for (auto [src, sc] : terms) {
            if (src != 0 && sc != 0) {
                op.src[op.count] = src;
                op.scale[op.count] = i8(sc);
                op.count++;
            }
        }
        i32 id = TAG_OP | i32(ops.size());
        ops.push_back(op);
        return id;
    }

    X rawNeg(X x) { return emitOp({{1, 1}, {x, -1}}); }
    X rawDisjOr(X a, X b) { return emitOp({{a, 1}, {b, 1}}); }

    std::pair<X, X> rawGate2(X a, X b) {
        X wid = TAG_W | (n_commit++);
        X xid = emitOp({{a, 1}, {b, 1}, {wid, -2}});
        v_tagged.push_back(xid);
        return {wid, xid};
    }

    std::pair<X, X> rawGate3(X a, X b, X c) {
        X wid = TAG_W | (n_commit++);
        X xid = emitOp({{a, 1}, {b, 1}, {c, 1}, {wid, -2}});
        v_tagged.push_back(xid);
        return {wid, xid};
    }

    array<X, 3> rawSkip7(const X ins[7]) {
        X wlo = TAG_W | (n_commit++);
        X whi = TAG_W | (n_commit++);
        X sid = emitOp({{ins[0], 1},
                        {ins[1], 1},
                        {ins[2], 1},
                        {ins[3], 1},
                        {ins[4], 1},
                        {ins[5], 1},
                        {ins[6], 1},
                        {wlo, -2},
                        {whi, -4}});
        v_tagged.push_back(wlo);
        v_tagged.push_back(sid);
        return {wlo, whi, sid};
    }

    void rawAssertEq(X a, X b) {
        n_commit += 2; // 2 zero committed slots paired with d1 = a - b, d2 = b - a
        X d1 = emitOp({{a, 1}, {b, -1}});
        X d2 = emitOp({{b, 1}, {a, -1}});
        v_tagged.push_back(d1);
        v_tagged.push_back(d2);
    }

    CompiledDag finalize() const {
        CHECK(int(v_tagged.size()) == n_commit);
        CompiledDag d;
        d.pub_bits = pub_bits;
        d.priv_bits = priv_bits;
        d.link_man_bits = link_man_bits;
        d.n = n_commit;
        d.wbase = 2 + pub_bits;
        d.base = d.wbase + n_commit;

        auto untag = [&](i32 x) -> i32 {
            i32 tag = x & TAG_MASK;
            i32 val = x & ~TAG_MASK;
            if (tag == 0)
                return x;
            if (tag == TAG_W)
                return d.wbase + val;
            CHECK(tag == TAG_OP);
            return d.base + val;
        };

        d.ops = ops;
        for (auto &op : d.ops)
            for (int k = 0; k < op.count; k++)
                op.src[k] = untag(op.src[k]);
        d.v.resize(n_commit);
        for (int j = 0; j < n_commit; j++)
            d.v[j] = untag(v_tagged[j]);
        return d;
    }
};

// ============================================================================
// 2. Native Compiled -O3 64-Way Bit-Sliced Trace Backend (PackedBackend)
//    Streams W and V sequentially via L1 register rolling 64-bit accumulators!
// ============================================================================
struct PackedBackend : CircuitOps<PackedBackend> {
    struct X {
        u64 v;
        i8 k; // -1 = dynamic, 0 = const 0, 1 = const 1
    };

    const u64 *pub_in;
    const u64 *priv_in;
    int pub_idx = 0;
    int priv_idx = 0;
    int w_cursor = 0;

    int c_cnt;         // number of columns owned by this task (<= 8)
    int lanes_per_col; // L (<= 32, c_cnt * L <= 64)
    u64 l_mask;
    u64 valid_mask;
    u32 *w_ptrs[64];
    u32 *v_ptrs[64];
    u64 cur_w[64]{};
    u64 cur_v[64]{};
    int bit_fill = 0;
    int word_out_idx = 0;
    u64 bad_mask = 0ull;

    PackedBackend(const u64 *pub_p, const u64 *priv_p, int cols, int lanes,
                  u32 **wp, u32 **vp)
        : pub_in(pub_p), priv_in(priv_p), c_cnt(cols), lanes_per_col(lanes),
          l_mask((lanes == 64) ? ~0ull : ((1ull << lanes) - 1ull)) {
        int tot = cols * lanes;
        valid_mask = (tot == 64) ? ~0ull : ((1ull << tot) - 1ull);
        for (int c = 0; c < cols; c++) {
            w_ptrs[c] = wp[c];
            v_ptrs[c] = vp[c];
        }
    }

    inline void pushWV(u64 wval, u64 vval) {
        w_cursor++;
        if (lanes_per_col == 1) {
            for (int c = 0; c < c_cnt; c++) {
                cur_w[c] |= ((wval >> c) & 1ull) << bit_fill;
                cur_v[c] |= ((vval >> c) & 1ull) << bit_fill;
            }
            if (++bit_fill == 32) {
                for (int c = 0; c < c_cnt; c++) {
                    w_ptrs[c][word_out_idx] = u32(cur_w[c]);
                    v_ptrs[c][word_out_idx] = u32(cur_v[c]);
                    cur_w[c] = 0ull;
                    cur_v[c] = 0ull;
                }
                word_out_idx++;
                bit_fill = 0;
            }
        } else {
            for (int c = 0; c < c_cnt; c++) {
                int sh = c * lanes_per_col;
                cur_w[c] |= ((wval >> sh) & l_mask) << bit_fill;
                cur_v[c] |= ((vval >> sh) & l_mask) << bit_fill;
            }
            bit_fill += lanes_per_col;
            if (bit_fill >= 32) {
                for (int c = 0; c < c_cnt; c++) {
                    w_ptrs[c][word_out_idx] = u32(cur_w[c]);
                    v_ptrs[c][word_out_idx] = u32(cur_v[c]);
                    cur_w[c] >>= 32;
                    cur_v[c] >>= 32;
                }
                word_out_idx++;
                bit_fill -= 32;
            }
        }
    }

    inline void finishFlush() {
        if (bit_fill > 0) {
            for (int c = 0; c < c_cnt; c++) {
                w_ptrs[c][word_out_idx] = u32(cur_w[c]);
                v_ptrs[c][word_out_idx] = u32(cur_v[c]);
                cur_w[c] = 0ull;
                cur_v[c] = 0ull;
            }
            word_out_idx++;
            bit_fill = 0;
        }
    }

    X zeroVal() const { return {0ull, 0}; }
    X oneVal() const { return {~0ull, 1}; }
    bool isConst0(X x) const { return x.k == 0; }
    bool isConst1(X x) const { return x.k == 1; }

    X pubInput() { return {pub_in[pub_idx++], -1}; }

    X privBit() {
        u64 b = priv_in[priv_idx++];
        pushWV(b, b);
        return {b, -1};
    }

    X rawNeg(X x) { return {~x.v, -1}; }
    X rawDisjOr(X a, X b) { return {a.v | b.v, -1}; }

    std::pair<X, X> rawGate2(X a, X b) {
        u64 c = a.v & b.v;
        u64 s = a.v ^ b.v;
        pushWV(c, s);
        return {{c, -1}, {s, -1}};
    }

    std::pair<X, X> rawGate3(X a, X b, X c) {
        u64 ab = a.v ^ b.v;
        u64 carry = (a.v & b.v) | (ab & c.v);
        u64 sum = ab ^ c.v;
        pushWV(carry, sum);
        return {{carry, -1}, {sum, -1}};
    }

    array<X, 3> rawSkip7(const X ins[7]) {
        u64 a = ins[0].v, b = ins[1].v, c = ins[2].v, d = ins[3].v,
            e = ins[4].v, f = ins[5].v, g = ins[6].v;
        u64 u = a ^ b ^ c, w = d ^ e ^ f;
        u64 a1 = (a & b) | ((a ^ b) & c);
        u64 b1 = (d & e) | ((d ^ e) & f);
        u64 c1 = (u & w) | ((u ^ w) & g);
        u64 lo = a1 ^ b1 ^ c1;
        u64 hi = (a1 & b1) | ((a1 ^ b1) & c1);
        u64 sum = u ^ w ^ g;
        pushWV(lo, lo);
        pushWV(hi, sum);
        return {{{lo, -1}, {hi, -1}, {sum, -1}}};
    }

    void rawAssertEq(X a, X b) {
        u64 d1 = a.v & ~b.v;
        u64 d2 = b.v & ~a.v;
        pushWV(0ull, d1);
        pushWV(0ull, d2);
        bad_mask |= (d1 | d2);
    }
};
