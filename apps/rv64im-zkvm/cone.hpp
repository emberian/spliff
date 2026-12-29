#pragma once
#include "vm.hpp"
// The same DAG defines packed witness generation, affine evaluation and the
// reverse pass. IDs 0,1 are constants. Only Raw, Copy and Carry introduce W rows.
using Bit = int;
using Word = array<Bit, 64>;
struct Circuit {
    enum Kind { Copy, Raw, Carry, Plus, Minus };
    struct Node {
        Kind op;
        int x, y, z, w;
    };
    vector<Node> nodes{{Raw, 0, 0, 0, -1}, {Raw, 0, 0, 0, -1}};
    vector<int> cone;
    int w = 0;
    // Return a committed coordinate, even for a derived bus signal.
    int expose(Bit a) {
        if (a < 2)
            return -1 - a;
        if (nodes[a].w >= 0)
            return nodes[a].w;
        Bit b = put(Copy, a, 0, 0, w++);
        eq(a, b);
        return nodes[b].w;
    }
    // Gates.memCheck_cone_no_teleport_iff. For same=1 each bit of
    // the gap must vanish. The top carry forbids modular wraparound.
    void monotone(Word prev, Word next, Bit sameKey, Word gap, int width) {
        v(sameKey);
        for (int j = 0; j < width; ++j) {
            v(gap[j]);
            v(add(sameKey, gap[j]));
        }
        Bit wrap;
        auto calc = adder(prev, gap, inv(sameKey), &wrap, width);
        eq(wrap, 0);
        for (int j = 0; j < width; ++j)
            eq(calc[j], next[j]);
    }
    static Word constant(u64 val) {
        Word r{};
        for (int j = 0; j < 64; ++j)
            r[j] = (val >> j) & 1;
        return r;
    }
    Bit below(Word x, u64 limit) {
        Bit ge;
        adder(x, constant(~limit), 1, &ge);
        return inv(ge);
    }
    Bit put(Kind op, int a, int b = 0, int c = 0, int wi = -1) {
        int id = nodes.size();
        nodes.push_back({op, a, b, c, wi});
        return id;
    }
    Bit v(Bit x) {
        cone.push_back(x);
        return x;
    }
    Bit add(Bit a, Bit b) { return !a ? b : !b ? a : put(Plus, a, b); }
    Bit sub(Bit a, Bit b) { return a == b ? 0 : !b ? a : put(Minus, a, b); }
    Bit inv(Bit a) { return sub(1, a); }
    void eq(Bit a, Bit b) {
        Bit e = sub(a, b);
        if (e)
            v(add(e, e));
    }
    Bit carry(Bit a, Bit b, Bit c = 0) {
        if (!c && (!a || !b))
            return 0;
        if (!c && (a == 1 || b == 1 || a == b))
            return a == 1 ? b : a;
        Bit t = put(Carry, a, b, c, w++);
        auto sum = add(add(a, b), c);
        v(sub(sum, add(t, t)));
        return t;
    }
    Bit land(Bit a, Bit b) { return carry(a, b); }
    Bit lor(Bit a, Bit b) {
        auto s = add(a, b);
        return sub(s, land(a, b));
    }
    Bit xor2(Bit a, Bit b) {
        auto t = land(a, b);
        auto sum = add(a, b);
        return sub(sum, add(t, t));
    }
    Bit mux(Bit s, Bit a, Bit b) {
        if (!s || a == b)
            return b;
        if (s == 1)
            return a;
        auto first = land(s, a);
        return b ? add(first, land(inv(s), b)) : first;
    }
    Word input(int field, int n = 64) {
        Word r{};
        for (int i = 0; i < n; i++)
            r[i] = v(put(Raw, field, i, 0, w++));
        return r;
    }
    Word sel(Bit s, Word a, Word b) {
        Word z;
        for (int i = 0; i < 64; i++)
            z[i] = mux(s, a[i], b[i]);
        return z;
    }
    Word mask(Bit s, Word a) { return sel(s, a, {}); }
    Word plus(Word a, Word b) {
        for (int i = 0; i < 64; i++)
            a[i] = add(a[i], b[i]);
        return a;
    }
    void same(Word a, Word b) {
        for (int i = 0; i < 64; i++)
            eq(a[i], b[i]);
    }
    Word adder(Word a, Word b, Bit c = 0, Bit *last = nullptr, int n = 64) {
        Word z{};
        for (int i = 0; i < n; i++) {
            Bit t = carry(a[i], b[i], c);
            auto sum = add(add(a[i], b[i]), c);
            z[i] = sub(sum, add(t, t));
            c = t;
        }
        if (last)
            *last = c;
        return z;
    }
    Bit zero(Word x) {
        Bit r = 1;
        for (auto a : x)
            r = land(r, inv(a));
        return r;
    }
    Word complement(Word x, Bit s) {
        for (auto &a : x)
            a = xor2(a, s);
        return x;
    }
    Word negif(Word x, Bit s) { return adder(complement(x, s), {}, s); }
    Word perm(Word x, Bit s, int flip) {
        Word u = mask(s, x);
        for (int i = 0; i < 64; i++)
            x[i] = add(sub(x[i], u[i]), u[i ^ flip]);
        return x;
    }
    bool bounded() const {
        // Bound every affine intermediate on arbitrary signed 16-bit openings.
        vector<i64> b{0, 32512};
        for (size_t i = 2; i < nodes.size(); i++) {
            auto n = nodes[i];
            b.push_back(n.w >= 0 ? 32768 : b[n.x] + b[n.y]);
            if (b.back() > INT32_MAX)
                return false;
        }
        return true;
    }
};
enum IField {
    PC,
    X,
    Y,
    Z,
    NEXT,
    ADDR,
    PRE,
    POST,
    INSN,
    IMM,
    OPS,
    TIME,
    S0,
    S1,
    S2,
    S3,
    S4,
    OLD,
    MOP,
    LIVE,
    LAST,
    CLK_NEXT,
    HALT,
    STOP_PC,
    GAP0,
    GAP1,
    GAP2,
    GAP3,
    GAP4,
    BTAG,
    BADDR,
    BVAL,
    BFINAL,
    BTS,
    OUTPUT,
    FIXED_OUT,
    EXTRA,
    EXVAL,
    EXTS,
    PREV,
    EXADDR,
    DELTA,
    MQ,
    MR,
    MC,
    IFIELDS = MC + 12
};
static constexpr int MFIELDS = IFIELDS;
using Inputs = array<u64, MFIELDS>;
static_assert(IFIELDS <= MFIELDS);
struct Ports;
#include "ports.hpp"
#include "decoder.hpp"
