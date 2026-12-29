#pragma once
#include "vm.hpp"
// The same DAG defines packed witness generation, affine evaluation and the
// reverse pass. IDs 0,1 are constants. Only Raw and Carry introduce W rows.
using Bit = int;
using Word = array<Bit, 64>;
struct Circuit {
    enum Kind { Raw, Carry, Plus, Minus };
    struct Node {
        Kind op;
        int x, y, z, w;
    };
    vector<Node> nodes{{Raw, 0, 0, 0, -1}, {Raw, 0, 0, 0, -1}};
    vector<int> cone;
    int w = 0, pub = 0, priv = 0;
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
        v(add(e, e));
    }
    Bit carry(Bit a, Bit b, Bit c = 0) {
        if (!c && (!a || !b))
            return 0;
        if (!c && (a == 1 || b == 1 || a == b))
            return a == 1 ? b : a;
        Bit t = put(Carry, a, b, c, w++);
        v(sub(add(add(a, b), c), add(t, t)));
        return t;
    }
    Bit land(Bit a, Bit b) { return carry(a, b); }
    Bit lor(Bit a, Bit b) { return sub(add(a, b), land(a, b)); }
    Bit xor2(Bit a, Bit b) {
        auto t = land(a, b);
        return sub(add(a, b), add(t, t));
    }
    Bit mux(Bit s, Bit a, Bit b) { return a == b ? a : add(land(s, a), land(inv(s), b)); }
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
            z[i] = sub(add(add(a[i], b[i]), c), add(t, t));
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
    Word shifter(Word a, Word b, Bit left, Bit arith, Bit word) {
        for (int i = 32; i < 64; i++)
            a[i] = mux(word, land(arith, a[31]), a[i]);
        a = perm(a, left, 63);
        Bit sign = land(arith, a[63]);
        b[5] = land(b[5], inv(word));
        for (int r = 0; r < 6; r++) {
            Word u = mask(b[r], a);
            Bit fill = land(b[r], sign);
            for (int i = 0; i < 64; i++) {
                int j = i + (1 << r);
                a[i] = add(sub(a[i], u[i]), j < 64 ? u[j] : fill);
            }
        }
        return perm(a, left, 63);
    }
    void finish() {
        // Bound every affine intermediate on arbitrary signed 16-bit openings.
        vector<i64> b{0, 32512};
        for (size_t i = 2; i < nodes.size(); i++) {
            auto n = nodes[i];
            b.push_back(n.w >= 0 ? 32768 : b[n.x] + b[n.y]);
            CHECK(b.back() <= INT32_MAX);
        }
    }
};
enum IField { PC, X, Y, Z, NEXT, ADDR, PRE, POST, INSN, IMM, OPS, TIME, S0, S1, S2, S3, S4, IFIELDS };
static constexpr int MFIELDS = 4 + 2 + 12;
using Inputs = array<u64, MFIELDS>;
static_assert(IFIELDS <= MFIELDS);
static Circuit makeI() {
    Circuit c;
    auto pc = c.input(PC), x = c.input(X), y = c.input(Y), z = c.input(Z), npc = c.input(NEXT),
         addr = c.input(ADDR), pre = c.input(PRE), post = c.input(POST), insn = c.input(INSN, 32),
         imm = c.input(IMM), op = c.input(OPS, MUL + 1), tm = c.input(TIME, 32);
    Word src[5];
    for (int i = 0; i < 5; i++)
        src[i] = c.input(S0 + i, 32);
    c.pub = c.w;
    auto any = [&](std::initializer_list<Op> xs) {
        Bit a = 0;
        for (auto i : xs)
            a = c.add(a, op[i]);
        return a;
    };
    auto range = [&](Op a, Op b) {
        Bit r = 0;
        for (int i = a; i <= b; i++)
            r = c.add(r, op[i]);
        return r;
    };
    c.eq(range(ADD, MUL), 1);
    // Decoder data are public port openings authenticated by fetch. rs1/rs2
    // are real reads even when unused. Reads of x0 must be zero.
    for (int j = 0; j < 2; j++) {
        Bit r = 1;
        for (int k = 0; k < 5; k++)
            r = c.land(r, c.inv(insn[15 + j * 5 + k]));
        for (Bit bit : j ? y : x)
            c.v(c.add(r, bit));
    }
    // time uses four ticks per cycle. The low two bits are 01.
    for (int j = 0; j < 5; j++) {
        Word now = tm;
        if (j == 2)
            now[0] = 0, now[1] = 1;
        if (j == 3)
            now[1] = 1;
        Word ns{};
        for (int b = 0; b < 32; b++)
            ns[b] = c.inv(src[j][b]);
        Bit carry = 0;
        c.adder(now, ns, 0, &carry, 32);
        c.eq(carry, 1);
    }
    Bit branch = range(BEQ, BGEU), load = range(LB, LWU), store = range(SB, SD), mem = c.add(load, store);
    Bit cmp = c.add(branch, any({SLT, SLTU, SLTI, SLTIU}));
    Bit minus = c.add(cmp, any({SUB, SUBW}));
    Bit useImm = c.add(c.add(range(ADDI, SRAI), range(ADDIW, SRAIW)), c.add(mem, any({JALR, AUIPC})));
    Word a = c.sel(op[AUIPC], pc, x), b = c.sel(useImm, imm, y);
    Bit cout;
    Word sum = c.adder(a, c.complement(b, minus), minus, &cout);
    Bit ult = c.inv(cout), slt = c.mux(c.xor2(x[63], b[63]), x[63], ult);
    Bit equal = c.zero(sum);
    Bit taken = c.add(c.add(c.land(op[BEQ], equal), c.land(op[BNE], c.inv(equal))),
                      c.add(c.add(c.land(op[BLT], slt), c.land(op[BGE], c.inv(slt))),
                            c.add(c.land(op[BLTU], ult), c.land(op[BGEU], c.inv(ult)))));
    Word four{};
    four[2] = 1;
    Word seq = c.adder(pc, four), target = c.adder(pc, imm), indirect = sum;
    indirect[0] = 0;
    c.same(npc, c.sel(op[JALR], indirect, c.sel(c.add(taken, op[JAL]), target, seq)));
    c.eq(npc[0], 0);
    c.eq(npc[1], 0);
    Word va{}, vx{}, vo{};
    for (int i = 0; i < 64; i++) {
        va[i] = c.land(x[i], b[i]);
        Bit s = c.add(x[i], b[i]);
        vx[i] = c.sub(s, c.add(va[i], va[i]));
        vo[i] = c.sub(s, va[i]);
    }
    Bit word = range(ADDW, SRAIW);
    Word shift = c.shifter(x, b, any({SLL, SLLI, SLLW, SLLIW}), any({SRA, SRAI, SRAW, SRAIW}), word);
    // Address and little-endian byte lanes. XOR permutation swaps aligned
    // subwords with the low lane, then restores the original ordering.
    c.same(addr, c.mask(mem, sum));
    Bit wide = any({LD, SD}), half = any({LH, LHU, SH}), fourB = any({LW, LWU, SW});
    c.v(c.add(addr[0], c.add(half, c.add(fourB, wide))));
    c.v(c.add(addr[1], c.add(fourB, wide)));
    c.v(c.add(addr[2], wide));
    Word lane = pre;
    for (int i = 0; i < 3; i++)
        lane = c.perm(lane, addr[i], 8 << i);
    Word ld{}, out{};
    for (int i = 0; i < 64; i++) {
        Bit read = 0;
        for (int j = 0; j < 4; j++) {
            int n = 8 << j;
            if (i < n)
                read = c.add(read, c.land(j < 3 ? c.add(op[LB + j], op[LBU + j]) : op[LD], lane[i]));
            else
                read = c.add(read, c.land(op[LB + j], lane[n - 1]));
        }
        ld[i] = read;
        Bit write = i < 8 ? store : i < 16 ? range(SH, SD) : i < 32 ? range(SW, SD) : op[SD];
        out[i] = c.mux(write, y[i], lane[i]);
    }
    for (int i = 0; i < 3; i++)
        out = c.perm(out, addr[i], 8 << i);
    c.same(out, post);
    Word result = ld;
    auto select = [&](Bit flag, Word v) { result = c.plus(result, c.mask(flag, v)); };
    select(any({ADD, ADDI, ADDW, ADDIW, SUB, SUBW, AUIPC}), sum);
    select(any({SLL, SLLI, SRL, SRLI, SRA, SRAI, SLLW, SLLIW, SRLW, SRLIW, SRAW, SRAIW}), shift);
    select(any({JAL, JALR}), seq);
    select(op[LUI], imm);
    select(any({AND, ANDI}), va);
    select(any({XOR, XORI}), vx);
    select(any({OR, ORI}), vo);
    result[0] = c.add(result[0], c.add(c.land(any({SLT, SLTI}), slt), c.land(any({SLTU, SLTIU}), ult)));
    select(op[MUL], z); // exactly this bus tuple is checked in the unordered table
    for (int i = 32; i < 64; i++)
        result[i] = c.mux(word, result[31], result[i]);
    c.same(result, z);
    c.finish();
    return c;
}
static Circuit makeM() {
    Circuit c;
    auto x = c.input(0), y = c.input(1), z = c.input(2), ops = c.input(3, INVALID - MUL);
    c.pub = c.w;
    auto q = c.input(4), r = c.input(5);
    Word cs[12];
    for (int j = 0; j < 12; j++)
        cs[j] = c.input(6 + j);
    c.priv = c.w - c.pub;
    auto any = [&](std::initializer_list<Op> l) {
        int v = 0;
        for (auto op : l)
            v = c.add(v, ops[op - MUL]);
        return v;
    };
    Bit word = any({MULW, DIVW, DIVUW, REMW, REMUW});
    Bit mul = any({MUL, MULHU, MULH, MULHSU, MULW}), div = c.inv(mul);
    c.eq(c.add(mul, any({DIV, DIVU, REM, REMU, DIVW, DIVUW, REMW, REMUW})), 1);
    Bit sign = any({DIV, REM, DIVW, REMW});
    Bit sx = c.land(sign, c.mux(word, x[31], x[63])), sy = c.land(sign, c.mux(word, y[31], y[63]));
    for (int j = 32; j < 64; j++) {
        x[j] = c.mux(word, sx, x[j]);
        y[j] = c.mux(word, sy, y[j]);
    }
    Word a = c.negif(x, sx), b = c.negif(y, sy);
    Word k = c.sel(div, q, a);
    // 4096 partial products. One parity plus six range bits fixes
    // the outgoing carry for each complete column, including column 127.
    Word lo{}, hi{};
    Bit prev = 0;
    for (int i = 0; i < 128; i++) {
        Bit s = prev;
        for (int j = std::max(0, i - 63); j <= std::min(i, 63); j++)
            s = c.add(s, c.land(k[j], b[i - j]));
        int t = 0;
        for (int j = 5; j >= 0; j--) {
            int off = 6 * i + j;
            t = c.add(c.add(t, t), cs[off / 64][off % 64]);
        }
        (i < 64 ? lo : hi)[i % 64] = c.v(c.sub(s, c.add(t, t)));
        prev = t;
    }
    c.eq(prev, 0);
    Bit carry = 0;
    auto sum = c.adder(lo, r, 0, &carry);
    c.same(c.mask(div, sum), c.mask(div, a));
    for (Bit e : hi)
        c.v(c.add(e, div));
    c.v(c.add(carry, div));
    Bit ge = 0;
    c.adder(r, c.complement(b, 1), 1, &ge);
    Bit bz = c.zero(b);
    c.v(c.add(ge, c.land(div, c.inv(bz))));
    for (Bit t : q)
        c.v(c.add(c.land(div, bz), c.inv(t)));
    // For signed high products subtract y when x is negative and vice versa.
    Word negA = c.mask(c.land(any({MULH, MULHSU}), x[63]), y);
    Word negB = c.mask(c.land(any({MULH}), y[63]), x);
    hi = c.adder(hi, c.complement(negA, 1), 1);
    hi = c.adder(hi, c.complement(negB, 1), 1);
    auto quotient = c.negif(q, c.land(c.inv(bz), c.xor2(sx, sy)));
    auto remainder = c.negif(r, sx);
    Word v = c.sel(mul, c.sel(any({MUL, MULW}), lo, hi),
                   c.sel(any({DIV, DIVU, DIVW, DIVUW}), quotient, remainder));
    for (int j = 32; j < 64; j++)
        v[j] = c.mux(word, v[31], v[j]);
    c.same(z, v);
    c.finish();
    return c;
}
static Inputs openI(const Log &l, size_t i) {
    Step nop{base, 0, 0, 0, 0, base + 4, 0, 0, 0, 0x13, {}};
    const auto &s = i < l.rows.size() ? l.rows[i] : nop;
    Dec d = decode(s.word);
    return {s.pc,
            s.x,
            s.y,
            s.z,
            s.next,
            s.addr,
            s.before,
            s.after,
            s.word,
            d.imm,
            1ull << (d.mul() ? MUL : d.op),
            clockAt(i),
            s.src[0],
            s.src[1],
            s.src[2],
            s.src[3],
            s.src[4]};
}
static Inputs openM(const Log &l, size_t i, bool priv, bool corrupt = false) {
    MRow dummy{0, 0, 0, MUL};
    const auto &m = i < l.m.size() ? l.m[i] : dummy;
    Inputs a{m.x, m.y, m.z, 1ull << (m.op - MUL)};
    if (!priv)
        return a;
    Op op = Op(m.op);
    bool div = op >= DIV && op != MULW, sign = op == DIV || op == REM || op == DIVW || op == REMW;
    auto mag = [&](u64 x) {
        if (op >= MULW)
            x = sign ? sx(x, 32) : u32(x);
        return sign && i64(x) < 0 ? 0 - x : x;
    };
    u64 x = mag(m.x), y = mag(m.y), k = x;
    if (div) {
        a[4] = k = y ? x / y : ~0ull;
        a[5] = y ? x % y : x;
        if (corrupt && y) {
            a[4] = --k;
            a[5] += y;
        }
    }
    u64 rev = __builtin_bitreverse64(y);
    int c = 0;
    for (int j = 0; j < 128; j++) {
        u64 terms = j < 64 ? rev >> (63 - j) : j == 127 ? 0 : rev << (j - 63);
        c = (c + __builtin_popcountll(k & terms)) >> 1;
        int b = 6 * j;
        a[6 + b / 64] |= u64(c) << (b % 64);
        if (b % 64 > 58)
            a[7 + b / 64] |= c >> (64 - b % 64);
    }
    return a;
}
