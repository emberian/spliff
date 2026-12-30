#pragma once
#include "kernels.hpp"

namespace execution {
// Affine ports refer to DAG nodes. They do not copy derived signals to W.
// A limb is always at most 32 bits. Time and gap have separate signs.
using F = paired::F;
using V = paired::Weights;
using Pair = paired::Pair;
using Sheet = paired::Batch;
using spliff::build_eq_fp3;
using std::span;
struct Form {
    struct Part {
        int key, scale;
        vector<int> bits;
    };
    vector<Part> parts;
    void limb(int key, const Word &v, int length = 32, int offset = 0, int scale = 1) {
        while (length && !v[offset + length - 1])
            --length;
        if (length)
            parts.push_back({key, scale, {v.begin() + offset, v.begin() + offset + length}});
    }
    void word(int key, const Word &v) {
        limb(key, v);
        limb(key + 1, v, 32, 32);
    }
    void number(int key, u64 n) { word(key, Circuit::constant(n)); }
};
struct Port {
    Form value;
    int sign;
    Bit frequency = 0;
};
struct Mul {
    Form a, b, result;
};
enum Source {
    Active,
    Clock,
    Register,
    Result,
    ByteCarry,
    Before,
    Gap,
    Quotient,
    Remainder,
    Low,
    High,
    Column,
    Final,
    Stamp,
    Previous,
    Index,
    Difference,
    FixedAddr,
    FixedData,
    Output,
    Flag,
    ByteData,
    ShiftParts,
    AndParts,
    Frequency
};
struct Slot {
    Source type;
    int i, arg;
};
enum TableKind { Code, Boundary, Extra, End, Public, Bytes };
struct Table {
    TableKind kind;
    int id, count, lanes, base = 0, woff = 0, voff = 0, boff = 0, poff = 0;
    Circuit c;
    Bit active = 0;
    vector<Slot> slots;
    vector<Port> ports;
    vector<Mul> products;
    vector<std::pair<Source, Word>> pins;
    Table(TableKind kind, int id, int count)
        : kind(kind), id(id), count(count), lanes(std::bit_ceil(unsigned((count + K - 1) / K))) {}
    Word input(Source s, int j = 0, int n = 64, int arg = 0) {
        slots.push_back({s, j, arg});
        return c.input(int(slots.size() - 1), n);
    }
    Form &event(int tag, int sign) {
        auto &p = ports.emplace_back(Port{{}, sign});
        p.value.number(0, tag);
        return p.value;
    }
    // State = (tag, clock, pc, halt, registers written anywhere in this image).
    void state(int sign, Word clock, int offset, Word pc, int halt, const array<Word, 32> &reg) {
        auto &p = event(1, sign);
        p.limb(1, clock, maxCycleBits);
        p.limb(1, Circuit::constant(offset));
        p.word(2, pc);
        p.number(4, halt);
        for (int j = 1; j < 32; j++)
            p.word(4 + 2 * j, reg[j]);
    }
    // The initial memory version has timestamp zero. At cycle i we
    // consume version i-gap and produce version i+1. A negative source
    // cannot match an initial or produced version.
    Form &ram(int sign, Word addr, Word val, Word time = {}, int offset = 0) {
        auto &p = event(2, sign);
        addr[0] = addr[1] = addr[2] = 0;
        p.word(1, addr);
        p.word(3, val);
        p.limb(5, time, maxCycleBits + 1);
        p.limb(5, Circuit::constant(offset));
        return p;
    }
    Word access(int i, Dec d, Word clock, Word x, Word y, unsigned bits) {
        auto addr = d.imm ? c.adder(x, Circuit::constant(d.imm)) : x;
        int width = d.width() * 8;
        Word pre = input(Before, i), lane = pre;
        for (int b = 0; b < 3; b++) {
            if ((8 << b) < width)
                c.eq(addr[b], 0);
            else
                lane = c.perm(lane, addr[b], 8 << b);
        }
        Word z{}, post = pre;
        if (d.store()) {
            std::copy_n(y.begin(), width, lane.begin());
            for (int b = 2; b >= 0 && (8 << b) >= width; b--)
                lane = c.perm(lane, addr[b], 8 << b);
            post = lane;
        } else {
            std::copy_n(lane.begin(), width, z.begin());
            if (d.op <= LD)
                std::fill(z.begin() + width, z.end(), lane[width - 1]);
        }
        ram(-1, addr, pre, clock, i).limb(5, input(Gap, i, bits), bits, 0, -1);
        ram(1, addr, post, clock, i + 1);
        return z;
    }
    Word add(int i, Word x, Word y, bool sub, bool word) {
        // Keep each byte equation in the integer cone. The residual is
        // doubled, hence it can be Boolean only if the residual is zero.
        int bytes = word ? 4 : 8;
        Word z = input(Result, i, 8 * bytes), carry = input(ByteCarry, i, bytes);
        for (int k = 0; k < bytes; k++) {
            Bit v = carry[k];
            for (int j = k * 8 + 7; j >= k * 8; j--) {
                v = c.add(v, v);
                v = c.add(v, c.sub(z[j], x[j]));
                v = c.sub(v, sub ? c.inv(y[j]) : y[j]);
            }
            c.eq(v, k ? carry[k - 1] : int(sub));
        }
        return z;
    }
    Word multiply(int i, Op op, Word x, Word y) {
        bool div = op >= DIV && op != MULW, word = op >= MULW;
        bool sign = op == DIV || op == REM || op == DIVW || op == REMW;
        if (word) {
            std::fill(x.begin() + 32, x.end(), sign ? x[31] : 0);
            std::fill(y.begin() + 32, y.end(), sign ? y[31] : 0);
        }
        Bit sx = sign ? x[63] : 0, sy = sign ? y[63] : 0;
        Word a = sign ? c.negif(x, sx) : x, b = sign ? c.negif(y, sy) : y;
        Word k = div ? input(Quotient, i) : a, r = div ? input(Remainder, i) : Word{};
        Word lo = div ? a : input(Low, i), hi = div ? Word{} : input(High, i);
        // Evaluate the entire base-2^16 convolution at a fresh field point.
        // A column sum is < 2^35. Carries are unsigned 18-bit integers.
        auto &p = products.emplace_back();
        for (int j = 0; j < 4; j++) {
            p.a.limb(j, k, 16, 16 * j);
            p.b.limb(j, b, 16, 16 * j);
            p.result.limb(j, r, 16, 16 * j, -1);
        }
        for (int j = 0; j < 8; j++) {
            p.result.limb(j, j < 4 ? lo : hi, 16, 16 * (j % 4));
            if (j < 7) {
                auto v = input(Column, i, 18, j);
                p.result.limb(j, v, 18, 0, 65536);
                p.result.limb(j + 1, v, 18, 0, -1);
            }
        }
        if (div) {
            Bit ge, bz = c.zero(b);
            c.adder(r, c.complement(b, 1), 1, &ge);
            c.v(c.add(ge, c.inv(bz)));
            for (Bit bit : k)
                c.v(c.add(bz, c.inv(bit)));
            if (op == REM || op == REMU || op == REMW || op == REMUW)
                return sign ? c.negif(r, sx) : r;
            if (!sign)
                return k;
            auto nonzero = c.inv(bz);
            return c.negif(k, c.land(nonzero, c.xor2(sx, sy)));
        }
        if (op == MUL || op == MULW)
            return lo;
        if (op == MULH || op == MULHSU)
            hi = c.adder(hi, c.complement(c.mask(x[63], y), 1), 1);
        if (op == MULH)
            hi = c.adder(hi, c.complement(c.mask(y[63], x), 1), 1);
        return hi;
    }
    void lookup(bool shift, Word a, Word b, Word result, int offset = 0, Bit frequency = 0) {
        auto &p = event(shift ? 5 : 4, frequency ? -1 : 1);
        p.limb(1, a, 8, offset);
        p.limb(2, b, 8, shift ? 0 : offset);
        p.limb(3, result, shift ? 16 : 8, shift ? 0 : offset);
        ports.back().frequency = frequency;
    }
    Word shiftBytes(int i, Op op, Word x, Word y) {
        bool left = op == SLL || op == SLLW, sign = op == SRA || op == SRAW;
        int width = op >= SLLW ? 32 : 64;
        Word result{};
        for (int j = 0; j < width / 8; j++) {
            auto mode = Circuit::constant(shiftMode(op, j));
            std::copy_n(y.begin(), 3, mode.begin());
            auto pair = input(ShiftParts, i, 16, j);
            lookup(true, x, mode, pair, j * 8);
            for (int k = 0; k < 16; k++) {
                int to = j * 8 + k - (left ? 0 : 8);
                if (to >= 0 && to < width)
                    result[to] = c.add(result[to], pair[k]);
            }
        }
        // Whole-byte routing follows the lookup. Word shifts ignore bit 5.
        for (int b = 3; (1 << b) < width; b++) {
            Word moved{};
            for (int j = 0; j < width; j++)
                moved[j] = c.land(y[b], result[j]);
            Bit fill = sign ? c.land(y[b], x[width - 1]) : 0;
            for (int j = 0; j < width; j++) {
                int from = left ? j - (1 << b) : j + (1 << b);
                result[j] = c.add(c.sub(result[j], moved[j]), from >= 0 && from < width ? moved[from] : fill);
            }
        }
        return result;
    }
    void code(const Layout &l, bool materialize = false) {
        auto [first, len, capacity] = l.runs[id];
        active = input(Active, 0, 1)[0];
        array<Word, 32> reg{};
        for (int j = 1; j < 32; j++)
            if (l.written >> j & 1)
                reg[j] = input(Register, j);
        auto time = input(Clock, 0, l.clockBits());
        u64 pc = l.im.origin + 4 * first;
        state(-1, time, 0, Circuit::constant(pc), 0, reg);
        Word next = Circuit::constant(pc + 4 * len);
        int halt = 0;
        for (u32 i = 0; i < len; i++, pc += 4) {
            Dec d = l.decoded[first + i];
            Word x = reg[d.rs1], y = reg[d.rs2], z{}, imm = Circuit::constant(d.imm);
            Op op = d.op;
            bool immediate = (op >= ADDI && op <= SRAI) || (op >= ADDIW && op <= SRAIW);
            bool word = (op >= ADDW && op <= SRAIW) || op >= MULW;
            Word b = immediate ? imm : y;
            if (d.mul())
                z = multiply(i, op, x, y);
            else if (d.mem())
                z = access(i, d, time, x, y, l.clockBits());
            else if (d.branch() || op == SLTI || op == SLTIU || op == SLT || op == SLTU) {
                Bit test;
                if (op == BEQ || op == BNE) {
                    Word v{};
                    for (int j = 0; j < 64; j++)
                        v[j] = c.xor2(x[j], b[j]);
                    test = c.zero(v);
                } else {
                    if (op == SLT || op == SLTI || op == BLT || op == BGE) {
                        x[63] = c.inv(x[63]);
                        b[63] = c.inv(b[63]);
                    }
                    Bit ge;
                    c.adder(x, c.complement(b, 1), 1, &ge);
                    test = c.inv(ge);
                }
                if (op == BNE || op == BGE || op == BGEU)
                    test = c.inv(test);
                if (d.branch())
                    next = c.sel(test, Circuit::constant(pc + d.imm), next);
                else
                    z[0] = test;
            } else
                switch (op) {
                case ADD:
                case ADDI:
                case ADDW:
                case ADDIW:
                case SUB:
                case SUBW:
                    z = immediate && !d.imm ? x : add(i, x, b, op == SUB || op == SUBW, word);
                    break;
                case LUI:
                    z = imm;
                    break;
                case AUIPC:
                    z = Circuit::constant(pc + d.imm);
                    break;
                case JAL:
                case JALR:
                    z = Circuit::constant(pc + 4);
                    next = op == JAL ? Circuit::constant(pc + d.imm) : c.adder(x, imm);
                    next[0] = 0;
                    break;
                case XOR:
                case XORI:
                case AND:
                case ANDI:
                case OR:
                case ORI:
                    if (l.byteTable) {
                        auto ab = input(AndParts, i);
                        for (int j = 0; j < 64; j += 8)
                            lookup(false, x, b, ab, j);
                        for (int j = 0; j < 64; j++) {
                            auto sum = c.add(x[j], b[j]);
                            z[j] = (op == AND || op == ANDI)
                                       ? ab[j]
                                       : c.sub(sum, (op == OR || op == ORI) ? ab[j] : c.add(ab[j], ab[j]));
                        }
                    } else
                        for (int j = 0; j < 64; j++)
                            z[j] = (op == XOR || op == XORI)   ? c.xor2(x[j], b[j])
                                   : (op == AND || op == ANDI) ? c.land(x[j], b[j])
                                                               : c.lor(x[j], b[j]);
                    break;
                case SLLI:
                case SLLIW:
                case SRLI:
                case SRLIW:
                case SRAI:
                case SRAIW: {
                    int width = word ? 32 : 64, shift = d.imm & (width - 1);
                    for (int j = 0; j < width; j++) {
                        int src = (op == SLLI || op == SLLIW) ? j - shift : j + shift;
                        z[j] = src >= 0 && src < width       ? x[src]
                               : (op == SRAI || op == SRAIW) ? x[width - 1]
                                                             : 0;
                    }
                    break;
                }
                case SLL:
                case SLLW:
                case SRL:
                case SRLW:
                case SRA:
                case SRAW:
                    z = shiftBytes(i, op, x, b);
                    break;
                case ECALL:
                    halt = 1;
                    break;
                case EBREAK:
                    halt = 2;
                    break;
                case FENCE:
                    break;
                default:
                    throw std::runtime_error("uncompiled instruction");
                }
            if (materialize && d.rd) {
                for (int j = 0; j < (word ? 32 : 64); j++) {
                    auto &bit = z[j];
                    if (bit >= 2 && c.nodes[bit].w < 0) {
                        Bit copy = c.put(Circuit::Copy, bit, 0, 0, c.w++);
                        c.eq(bit, copy);
                        bit = copy;
                    }
                }
            }
            if (word)
                std::fill(z.begin() + 32, z.end(), z[31]);
            if (d.rd)
                reg[d.rd] = z;
        }
        c.eq(next[1], 0);
        state(1, time, len, next, halt, reg);
    }
    Table(const Layout &l, TableKind kind, int id, int n) : Table(kind, id, n) {
        if (kind == Code)
            code(l);
        if (kind == Public) {
            array<Word, 32> reg{};
            state(1, {}, 0, Circuit::constant(l.im.entry), 0, reg);
            for (int i = 0; i < 32; i++)
                reg[i] = Circuit::constant(l.st.reg[i]);
            state(-1, {}, l.st.count, Circuit::constant(l.st.pc), l.st.halt, reg);
        }
        if (kind == Bytes) {
            auto fixed = input(ByteData, 0, 40);
            pins = {{ByteData, fixed}};
            Word a{}, b{}, ab{}, shift{};
            std::copy_n(fixed.begin(), 8, a.begin());
            std::copy_n(fixed.begin() + 8, 8, b.begin());
            std::copy_n(fixed.begin() + 16, 8, ab.begin());
            std::copy_n(fixed.begin() + 24, 16, shift.begin());
            lookup(false, a, b, ab, 0, input(Frequency, 0, l.frequencyBits())[0]);
            lookup(true, a, b, shift, 0, input(Frequency, 1, l.frequencyBits())[0]);
        }
        if (kind == Boundary) {
            auto addr = input(FixedAddr), initial = input(FixedData), value = input(Final),
                 ts = input(Stamp, 0, l.clockBits() + 1);
            auto output = input(Output);
            auto io = input(Flag, 0, 1)[0];
            pins = {{FixedAddr, addr}, {FixedData, initial}, {Output, output}};
            Word flag{};
            flag[0] = io;
            pins.push_back({Flag, flag});
            c.same(c.mask(io, value), output);
            ram(1, addr, initial);
            ram(-1, addr, value, ts);
        }
        if (kind == Extra) {
            // The strictly increasing address edges plus a single return
            // to zero enforce uniqueness, even if RAM contains address 0.
            auto prev = input(Previous, 0, 62), next = input(Index, 0, 62), gap = input(Difference, 0, 62);
            c.monotone(prev, next, 0, gap, 62);
            event(3, -1).word(1, prev);
            event(3, 1).word(1, next);
            Word ix = c.adder(next, Circuit::constant(~0ull));
            c.eq(ix[61], 0);
            Word key{};
            for (int i = 3; i < 64; i++)
                key[i] = ix[i - 3];
            auto outside = [&](u64 lo, u64 hi) {
                auto ge = c.inv(c.below(key, lo));
                c.eq(c.land(ge, c.below(key, hi)), 0);
            };
            outside(l.im.origin, l.im.origin + 8 * l.romCells());
            outside(0x300000, 0x300020);
            auto value = input(Final), stamp = input(Stamp, 0, l.clockBits() + 1);
            ram(1, key, {});
            ram(-1, key, value, stamp);
        }
        if (kind == End) {
            event(3, 1);
            event(3, -1).word(1, input(Index, 0, 62));
        }
        if (!c.bounded()) {
            // Long chains of affine results (e.g. XOR with a repeated
            // operand) can exceed the signed-opening bound even when
            // each bit is valid. Cut those chains at register writes.
            require(kind == Code, "affine node range");
            *this = Table(kind, id, n);
            code(l, true);
            require(c.bounded(), "affine node range after register cuts");
        }
    }
};
} // namespace execution
