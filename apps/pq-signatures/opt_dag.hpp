#pragma once
#include "common.hpp"
#include "pq_crypto_native.hpp"

// ============================================================================
// Lockstep CRTP Positive-Cone Circuit System (CircuitOps<Derived>):
//   - IrBackend:     records symbolic CompiledDag ONCE during untimed setup.
//   - BitSliced: evaluates 128 segment instances in parallel on NEON.
//   - Both backends share 100% of constant-folding logic in CircuitOps<Derived>,
//     guaranteeing wire-for-wire lockstep identity across all circuits!
// ============================================================================

struct LinearOp {
    u8 count;
    i8 scale[9];
    u8 reserved[2]; // explicit zero bytes for canonical DAG hashing
    i32 src[9];
};

struct CompiledDag {
    int pub_bits = 0;
    int priv_bits = 0;
    int link_man_bits = 0;
    int n = 0; // cone rows, including both signs of each assertion
    int opCount = 0;
    int nw = 0; // committed witness rows
    array<u8, 32> dag_sha256{};
    int wbase = 0;
    int base = 0;
    vector<LinearOp> ops;
    vector<i32> v; // size == n
    vector<int> assertions;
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
    array<array<X, 32>, 8> sha256CompressBody(const array<array<X, 32>, 8> &iv,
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
    array<array<X, 32>, 8> sha256Compress(const array<array<X, 32>, 8> &iv,
                                          const array<array<X, 32>, 16> &m_words,
                                          int out_words = 8) {
        if constexpr (requires { self().macroSha256(iv, m_words, out_words); })
            return self().macroSha256(iv, m_words, out_words);
        return sha256CompressBody(iv, m_words, out_words);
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
    array<array<X, 32>, 8> blake3CompressBody(const array<array<X, 32>, 8> &cv,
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

    template <class X>
    array<array<X, 32>, 8> blake3Compress(const array<array<X, 32>, 8> &cv,
                                          const array<array<X, 32>, 16> &m,
                                          const array<X, 32> &block_len,
                                          const array<X, 32> &flags,
                                          int out_words = 8) {
        if constexpr (requires { self().macroBlake3(cv, m, block_len, flags, out_words); })
            return self().macroBlake3(cv, m, block_len, flags, out_words);
        return blake3CompressBody(cv, m, block_len, flags, out_words);
    }
};

// ============================================================================
// 1. Symbolic DAG Backend (runs ONCE at setup to emit CompiledDag)
// ============================================================================
struct Sha256Incremental {
    u32 st[8];
    u8 buf[64]{};
    size_t buf_len = 0;
    u64 total_bytes = 0;

    void init() {
        std::memcpy(st, pq_native::SHA256_IV, 32);
        buf_len = 0;
        total_bytes = 0;
    }
    void update(const void *data, size_t len) {
        const u8 *p = static_cast<const u8 *>(data);
        total_bytes += len;
        if (buf_len > 0 && buf_len + len >= 64) {
            size_t take = 64 - buf_len;
            std::memcpy(buf + buf_len, p, take);
            pq_native::sha256_compress_fast(st, buf);
            p += take;
            len -= take;
            buf_len = 0;
        }
        while (len >= 64) {
            pq_native::sha256_compress_fast(st, p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf + buf_len, p, len);
            buf_len += len;
        }
    }
    void final(u8 out32[32]) {
        u8 tail[128]{};
        if (buf_len > 0) std::memcpy(tail, buf, buf_len);
        tail[buf_len] = 0x80;
        size_t pad_blocks = (buf_len + 9 <= 64) ? 1 : 2;
        u64 bit_len = total_bytes * 8ULL;
        for (int i = 0; i < 8; ++i)
            tail[pad_blocks * 64 - 1 - i] = u8(bit_len >> (8 * i));
        for (size_t b = 0; b < pad_blocks; ++b)
            pq_native::sha256_compress_fast(st, tail + b * 64);
        for (int i = 0; i < 8; ++i)
            pq_native::store_be32(out32 + 4 * i, st[i]);
    }
};

// For the streamed prover, count first, then hash canonical untagged
// operations in emission order. Only V's 32-bit references survive the pass.
enum class Record { Full, Count, Digest };
template<Record mode> struct Symbolic : CircuitOps<Symbolic<mode>> {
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
    vector<int> assertions;

    int nops = 0, rows = 0;
    Sha256Incremental ctx{};
    int wb = 0, ob = 0;
    explicit Symbolic(const CompiledDag *shape = nullptr) {
        if constexpr (mode == Record::Full) {
            ops.reserve(1 << 22);
            v_tagged.reserve(1 << 22);
        } else if constexpr (mode == Record::Digest) {
            wb = shape->wbase;
            ob = shape->base;
            u32 header[] = {u32(shape->pub_bits), u32(shape->priv_bits),
                            u32(shape->link_man_bits), u32(shape->n),
                            u32(shape->nw), u32(shape->opCount)};
            ctx.init();
            ctx.update(header, sizeof(header));
            v_tagged.reserve(shape->n);
        }
    }
    static i32 index(i32 x, int w, int op) {
        int tag = x & TAG_MASK, i = x & ~TAG_MASK;
        return tag == TAG_W ? w+i : tag == TAG_OP ? op+i : x;
    }
    void row(X x) {
        ++rows;
        if constexpr (mode == Record::Full) v_tagged.push_back(x);
        if constexpr (mode == Record::Digest) v_tagged.push_back(index(x, wb, ob));
    }

    X zeroVal() const { return 0; }
    X oneVal() const { return 1; }
    bool isConst0(X x) const { return x == 0; }
    bool isConst1(X x) const { return x == 1; }

    X pubInput() { return 2 + pub_bits++; }

    X privBit() {
        priv_bits++;
        X wid = TAG_W | (n_commit++);
        row(wid);
        return wid;
    }

    X emitOp(std::initializer_list<std::pair<i32, int>> terms) {
        i32 id = TAG_OP | nops++;
        if constexpr (mode == Record::Count) return id;
        LinearOp op{};
        for (auto [src, sc] : terms) {
            if (src != 0 && sc != 0) {
                op.src[op.count] = src;
                op.scale[op.count] = i8(sc);
                op.count++;
            }
        }
        if constexpr (mode == Record::Digest) {
            for (int i = 0; i < op.count; ++i)
                op.src[i] = index(op.src[i], wb, ob);
            ctx.update(&op, sizeof(op));
        } else ops.push_back(op);
        return id;
    }

    X rawNeg(X x) { return emitOp({{1, 1}, {x, -1}}); }
    X rawDisjOr(X a, X b) { return emitOp({{a, 1}, {b, 1}}); }

    std::pair<X, X> rawGate2(X a, X b) {
        X wid = TAG_W | (n_commit++);
        X xid = emitOp({{a, 1}, {b, 1}, {wid, -2}});
        row(xid);
        return {wid, xid};
    }

    std::pair<X, X> rawGate3(X a, X b, X c) {
        X wid = TAG_W | (n_commit++);
        X xid = emitOp({{a, 1}, {b, 1}, {c, 1}, {wid, -2}});
        row(xid);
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
        row(wlo);
        row(sid);
        return {wlo, whi, sid};
    }

    void rawAssertEq(X a, X b) {
        // Assertions consume V rows only. Neither difference needs a witness.
        assertions.push_back(rows);
        X d1 = emitOp({{a, 1}, {b, -1}});
        X d2 = emitOp({{b, 1}, {a, -1}});
        row(d1);
        row(d2);
    }

    CompiledDag finalize() {
        CompiledDag d;
        d.pub_bits = pub_bits;
        d.priv_bits = priv_bits;
        d.link_man_bits = link_man_bits;
        d.n = rows;
        d.opCount = nops;
        d.nw = n_commit;
        d.wbase = 2 + pub_bits;
        d.base = d.wbase + n_commit;

        if constexpr (mode != Record::Full) {
            if constexpr (mode == Record::Digest) {
                ctx.update(v_tagged.data(), size_t(rows) * sizeof(i32));
                ctx.final(d.dag_sha256.data());
            }
            d.assertions = std::move(assertions);
            return d;
        }
        auto untag = [&](i32 x) { return index(x, d.wbase, d.base); };
        d.ops = std::move(ops);
        for (auto &op : d.ops)
            for (int k = 0; k < op.count; k++)
                op.src[k] = untag(op.src[k]);
        d.assertions = std::move(assertions);
        d.v = std::move(v_tagged);
        for (auto &x : d.v) x = untag(x);
        static_assert(sizeof(LinearOp) == 48 && std::endian::native == std::endian::little);
        // The serialized counts fix the boundaries of the two arrays.
        u32 header[] = {u32(pub_bits), u32(priv_bits), u32(link_man_bits),
                        u32(d.n), u32(d.nw), u32(d.ops.size())};
        Sha256Incremental full_ctx;
        full_ctx.init();
        full_ctx.update(header, sizeof(header));
        full_ctx.update(d.ops.data(), d.ops.size() * sizeof(LinearOp));
        full_ctx.update(d.v.data(), d.v.size() * sizeof(i32));
        full_ctx.final(d.dag_sha256.data());
        return d;
    }
};

// ============================================================================
// 2. Native bit-sliced trace backend
// ============================================================================
using IrBackend = Symbolic<Record::Full>;

template<class Sink> struct BitSliced : CircuitOps<BitSliced<Sink>>, Sink {
    using Sink::Sink;
    using Sink::pushWV;
    using Sink::pushV;
    using Sink::bad_mask;
    using Sink::pub_in;
    using Sink::priv_in;
    using Sink::pub_idx;
    using Sink::priv_idx;
    struct X {
        uint32x4_t v = vdupq_n_u32(0);
        i8 k = 0; // -1 = dynamic, 0 = const 0, 1 = const 1
    };

    X zeroVal() const { return {vdupq_n_u32(0), 0}; }
    X oneVal() const { return {vdupq_n_u32(~0u), 1}; }
    bool isConst0(X x) const { return x.k == 0; }
    bool isConst1(X x) const { return x.k == 1; }

    X pubInput() { return {pub_in[pub_idx++], -1}; }

    X privBit() {
        uint32x4_t b = priv_in[priv_idx++];
        pushWV(b, b);
        return {b, -1};
    }

    X rawNeg(X x) { return {~x.v, -1}; }
    X rawDisjOr(X a, X b) { return {a.v | b.v, -1}; }

    std::pair<X, X> rawGate2(X a, X b) {
        uint32x4_t c = a.v & b.v;
        uint32x4_t s = a.v ^ b.v;
        pushWV(c, s);
        return {{c, -1}, {s, -1}};
    }

    std::pair<X, X> rawGate3(X a, X b, X c) {
        uint32x4_t ab = a.v ^ b.v;
        uint32x4_t carry = (a.v & b.v) | (ab & c.v);
        uint32x4_t sum = ab ^ c.v;
        pushWV(carry, sum);
        return {{carry, -1}, {sum, -1}};
    }

    array<X, 3> rawSkip7(const X ins[7]) {
        uint32x4_t a = ins[0].v, b = ins[1].v, c = ins[2].v, d = ins[3].v,
            e = ins[4].v, f = ins[5].v, g = ins[6].v;
        uint32x4_t u = a ^ b ^ c, w = d ^ e ^ f;
        uint32x4_t a1 = (a & b) | ((a ^ b) & c);
        uint32x4_t b1 = (d & e) | ((d ^ e) & f);
        uint32x4_t c1 = (u & w) | ((u ^ w) & g);
        uint32x4_t lo = a1 ^ b1 ^ c1;
        uint32x4_t hi = (a1 & b1) | ((a1 ^ b1) & c1);
        uint32x4_t sum = u ^ w ^ g;
        pushWV(lo, lo);
        pushWV(hi, sum);
        return {{{lo, -1}, {hi, -1}, {sum, -1}}};
    }

    void rawAssertEq(X a, X b) {
        uint32x4_t d1 = a.v & ~b.v;
        uint32x4_t d2 = b.v & ~a.v;
        pushV(d1);
        pushV(d2);
        bad_mask |= (d1 | d2);
    }
};
