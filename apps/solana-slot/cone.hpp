#pragma once
#include "base.hpp"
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
#include "trace.hpp"
// The trace already discloses both operands, opcode and result. The scheduler
// binds two additional words (unsigned product halves, or quotient/remainder)
// to the public fold. Seven *private* 19-bit carries are tied after commitment.
static Circuit makeM() {
    Circuit c;
    c.input(0);
    c.input(1);
    c.input(2);
    auto ops = c.input(3, INVALID);
    c.input(4);
    c.input(5);
    c.pub = c.w;
    for (int j = 0; j < 7; j++)
        c.input(6 + j, 19);
    c.priv = c.w - c.pub;
    int n = 0;
    for (int j = 0; j < INVALID; j++)
        n = c.add(n, ops[j]);
    c.eq(n, 1);
    c.finish();
    return c;
}
struct Limbs {
    u64 a, b, rem, lo, hi;
    static u64 digit(u64 x, int j) { return u16(x >> (16 * j)); }
    // d_k + carry_{k-1} - c_k - 65536 carry_k = 0
    i64 coeff(int k) const {
        i64 s = (k < 4 ? digit(rem, k) : 0) - i64(digit(k < 4 ? lo : hi, k & 3));
        for (int j = std::max(0, k - 3); j <= std::min(k, 3); j++)
            s += digit(a, j) * digit(b, k - j);
        return s;
    }
};
// Signed routing, narrowing and remainder bounds are public scheduler checks.
// For multiplication the high signed half is a correction of the unsigned one.
static Limbs relation(const Inputs &a, bool &ok) {
    auto x = a[0], y = a[1];
    int op = std::countr_zero(a[3]);
    ok = std::has_single_bit(a[3]) && op < INVALID;
    bool word = op >= MULW;
    if (word)
        ok &= x == u32(x) && y == u32(y);
    u64 result;
    Limbs m{};
    if (op <= MULH || op == MULW) {
        m = {x, y, 0, a[4], a[5]};
        result = op == MULHU || op == MULH ? m.hi : m.lo;
        if (op == MULH)
            result -= (x >> 63) * y + (y >> 63) * x;
    } else {
        bool sign = op == DIV || op == DIVW || op == REM || op == REMW;
        if (sign && word) {
            x = i64(i32(x));
            y = i64(i32(y));
        }
        bool sx = sign && (x >> 63), sy = sign && (y >> 63);
        m = {a[4], sy ? -y : y, a[5], sx ? -x : x, 0};
        ok &= m.rem < m.b && !(sign && y == UINT64_MAX && x == (word ? u64(i64(INT32_MIN)) : 1ull << 63));
        bool quot = op == DIV || op == DIVU || op == DIVW || op == DIVUW;
        result = quot ? (sx != sy ? -a[4] : a[4]) : (sx ? -a[5] : a[5]);
    }
    ok &= a[2] == (word ? u32(result) : result);
    return m;
}
static Inputs openRow(Tbl tag, const Row &r, bool priv, bool corrupt) {
    Inputs a{};
    std::copy(r.begin(), r.end(), a.begin());
    if (tag != MulDiv64)
        return a;
    int op = std::countr_zero(a[3]);
    bool sign = op == DIV || op == REM || op == DIVW || op == REMW;
    auto mag = [&](u64 x) {
        if (op >= MULW)
            x = sign ? u64(i64(i32(x))) : u32(x);
        return sign && (x >> 63) ? -x : x;
    };
    u64 x = mag(a[0]), y = mag(a[1]);
    if (op >= DIV && op != MULW) {
        require(y, "division by zero");
        a[4] = x / y;
        a[5] = x % y;
    } else {
        u128 v = u128(x) * y;
        a[4] = u64(v);
        a[5] = v >> 64;
    }
    if (priv) {
        bool ok;
        auto m = relation(a, ok);
        u64 carry = 0;
        for (int j = 0; j < 7; j++) {
            carry = (carry + m.coeff(j)) >> 16;
            a[6 + j] = carry;
        }
        if (corrupt)
            a[6] ^= 1;
    }
    return a;
}
static bool validLimbs(const Inputs &a) {
    bool ok;
    auto m = relation(a, ok);
    i64 carry = 0;
    for (int j = 0; j < 8; j++) {
        i64 next = j == 7 ? 0 : a[6 + j];
        if (next < 0 || next >= (1 << 19) || m.coeff(j) + carry != next * 65536)
            return false;
        carry = next;
    }
    return ok;
}
static Circuit makeCircuit(Tbl tag) {
    if (tag == MulDiv64)
        return makeM();
    Circuit c;
    auto bit = [&](int f) { return c.input(f, 1)[0]; };
    auto neq = [&](Word x, Word y) {
        Word u{};
        for (int i = 0; i < 64; i++)
            u[i] = c.xor2(x[i], y[i]);
        return c.inv(c.zero(u));
    };
    auto low = [&](Word x, Word y, Bit narrow) {
        for (int i = 0; i < 32; i++)
            c.eq(x[i], y[i]);
        for (int i = 32; i < 64; i++)
            c.eq(c.land(c.inv(narrow), x[i]), y[i]);
    };
    if (tag == Core) {
        Word p = c.input(0, 24), delta = c.input(1, 24), next = c.input(2, 24), left = c.input(3, 21),
             cost = c.input(4, 21), cu = c.input(5, 21);
        c.same(c.adder(p, delta, 0, nullptr, 24), next);
        Bit ov;
        c.same(c.adder(left, cost, 0, &ov, 21), cu);
        c.eq(ov, 0);
        c.eq(c.zero(cost), 0);
    } else if (tag == Move || tag == Copy) {
        auto x = c.input(0), z = c.input(1);
        if (tag == Copy)
            c.input(2, 4);
        c.same(x, z);
    } else if (tag == Add) {
        auto x = c.input(0), y = c.input(1), z = c.input(2);
        Bit neg = bit(3), narrow = bit(4);
        low(c.adder(x, y, neg), z, narrow);
    } else if (tag == Logic) {
        auto x = c.input(0), y = c.input(1), z = c.input(2), op = c.input(3, 3);
        c.eq(c.add(op[0], c.add(op[1], op[2])), 1);
        for (int i = 0; i < 64; i++) {
            Bit a = c.land(x[i], y[i]), s = c.add(x[i], y[i]), e = c.sub(s, c.add(a, a));
            c.eq(c.add(c.land(a, c.inv(op[1])), c.land(e, c.inv(op[0]))), z[i]);
        }
    } else if (tag == Compare) {
        auto x = c.input(0), y = c.input(1);
        auto eq = bit(2);
        c.eq(c.inv(neq(x, y)), eq);
    } else if (tag == Branch) {
        auto x = c.input(0), y = c.input(1);
        Bit tk = bit(2);
        Word op = c.input(3, 5);
        Bit ge;
        auto d = c.adder(x, c.complement(y, 1), 1, &ge);
        Bit eq = c.zero(d), no = 1;
        for (int i = 0; i < 64; i++)
            no = c.land(no, c.inv(c.land(x[i], y[i])));
        Bit want[] = {eq, c.inv(eq), c.inv(no), c.inv(ge), ge};
        Bit s = 0, onehot = 0;
        for (int i = 0; i < 5; i++) {
            s = c.add(s, c.land(op[i], want[i]));
            onehot = c.add(onehot, op[i]);
        }
        c.eq(onehot, 1);
        c.eq(tk, s);
    } else if (tag == Memory) {
        auto base = c.input(0), off = c.input(1, 16), addr = c.input(2), x = c.input(3), lane = c.input(4),
             w = c.input(5, 4);
        for (int i = 16; i < 64; i++)
            off[i] = off[15];
        c.same(c.adder(base, off), addr);
        Bit s = 0;
        for (int j = 3; j >= 0; j--) {
            s = c.add(s, w[j]);
            for (int i = j ? 4 << j : 0; i < (8 << j); i++)
                c.eq(c.land(s, x[i]), lane[i]);
        }
        c.eq(s, 1);
    } else if (tag == Shift) {
        auto x = c.input(0), y = c.input(1, 6), z = c.input(2), flags = c.input(3, 3);
        low(c.shifter(x, y, flags[0], flags[1], flags[2]), z, flags[2]);
    } else if (tag == SystemCall) {
        c.input(0, 32);
        auto cost = c.input(1, 21);
        c.input(2);
        c.input(3, 24);
        c.input(4);
        c.input(5);
        c.eq(c.zero(cost), 0);
    } else if (tag == Frame) {
        auto before = c.input(0), after = c.input(1), depth = c.input(2, 4);
        c.input(3, 24);
        c.input(4, 8);
        bit(5);
        c.same(before, after);
        c.eq(c.zero(depth), 0);
    } else if (tag == Rights) {
        auto x = c.input(0), y = c.input(1);
        auto wr = bit(2), mine = bit(3), changed = bit(4), spent = bit(5);
        Bit ge;
        c.adder(y, c.complement(x, 1), 1, &ge);
        c.eq(spent, c.inv(ge));
        c.v(c.add(spent, c.inv(mine)));
        c.v(c.add(changed, c.inv(wr)));
        c.v(c.add(changed, c.inv(mine)));
        c.v(c.add(neq(x, y), c.inv(wr)));
    } else if (tag == EdLimb) {
        Word a = c.input(0, 15), b = c.input(1, 15);
        Bit wrap = bit(2);
        Word acc = c.input(3, 40), out = c.input(4, 40);
        Word product{};
        for (int i = 0; i < 15; i++) {
            Word term{};
            for (int j = 0; j < 15; j++)
                term[i + j] = c.land(a[i], b[j]);
            product = c.adder(product, term, 0, nullptr, 30);
        }
        // Expand 19 as 1 + 2 + 16. The public scheduler checks the
        // quotient/remainder wiring between consecutive radix positions.
        Word lo{}, hi{};
        for (int i = 0; i < 30; i++)
            lo[i + 1] = hi[i + 4] = c.land(wrap, product[i]);
        Word term = c.adder(c.adder(product, lo, 0, nullptr, 35), hi, 0, nullptr, 35);
        Bit ov;
        c.same(c.adder(acc, term, 0, &ov, 40), out);
        c.eq(ov, 0);
    } else if (tag == PDA) {
        for (int i = 0; i < 4; i++)
            c.input(i);
        auto off = bit(4), on = bit(5);
        c.eq(c.add(off, on), 1);
    } else if (tag == Fee) {
        auto before = c.input(0), fee = c.input(1), after = c.input(2);
        auto failed = bit(3);
        auto check = c.adder(fee, after);
        c.same(c.mask(failed, before), c.mask(failed, check));
    } else if (tag == LtDelta) {
        auto a = c.input(0), b = c.input(1), d = c.input(2), e = c.input(3);
        for (int i = 0; i < 4; i++) {
            auto lane = [&](Word x) {
                Word z{};
                std::copy_n(x.begin() + 16 * i, 16, z.begin());
                return z;
            };
            c.same(c.adder(lane(a), lane(d), 0, nullptr, 16), c.adder(lane(b), lane(e), 0, nullptr, 16));
        }
    } else if (tag == KeccakParity) {
        auto a = c.input(0), b = c.input(1), d = c.input(2), e = c.input(3), f = c.input(4), z = c.input(5);
        for (int i = 0; i < 64; i++)
            c.eq(c.xor2(c.xor2(c.xor2(a[i], b[i]), c.xor2(d[i], e[i])), f[i]), z[i]);
    } else if (tag == KeccakChi) {
        auto x = c.input(0), y = c.input(1), z = c.input(2), k = c.input(3), out = c.input(4);
        for (int i = 0; i < 64; i++)
            c.eq(c.xor2(c.xor2(x[i], c.land(c.inv(y[i]), z[i])), k[i]), out[i]);
    } else if (tag == BlakeG) {
        Word v[10] = {};
        for (int i = 0; i < 5; i++) {
            auto pair = c.input(i);
            for (int j = 0; j < 64; j++)
                v[i * 2 + j / 32][j % 32] = pair[j];
        }
        auto add = [&](Word x, Word y) { return c.adder(x, y, 0, nullptr, 32); };
        auto rot = [&](Word x, Word y, int n) {
            Word z{};
            for (int i = 0; i < 32; i++) {
                int j = (i + n) % 32;
                z[i] = c.xor2(x[j], y[j]);
            }
            return z;
        };
        auto a = v[0], b = v[1], u = v[2], d = v[3];
        a = add(add(a, b), v[4]);
        d = rot(d, a, 16);
        u = add(u, d);
        b = rot(b, u, 12);
        a = add(add(a, b), v[5]);
        d = rot(d, a, 8);
        u = add(u, d);
        b = rot(b, u, 7);
        c.same(a, v[6]);
        c.same(b, v[7]);
        c.same(u, v[8]);
        c.same(d, v[9]);
    } else if (tag == ShaRound) {
        Word words[12] = {};
        for (int i = 0; i < 6; i++) {
            auto w = c.input(i);
            for (int j = 0; j < 64; j++)
                words[i * 2 + j / 32][j % 32] = w[j];
        }
        auto sigma = [&](Word a, int r, int s, int t) {
            Word o{};
            for (int j = 0; j < 32; j++)
                o[j] = c.xor2(a[(j + r) % 32], c.xor2(a[(j + s) % 32], a[(j + t) % 32]));
            return o;
        };
        Word ch{}, maj{};
        for (int i = 0; i < 32; i++) {
            ch[i] = c.mux(words[4][i], words[5][i], words[6][i]);
            maj[i] = c.carry(words[0][i], words[1][i], words[2][i]);
        }
        auto add = [&](Word x, Word y) { return c.adder(x, y, 0, nullptr, 32); };
        Word t = add(add(add(words[7], sigma(words[4], 6, 11, 25)), ch), add(words[8], words[9]));
        c.same(add(words[3], t), words[11]);
        c.same(add(t, add(sigma(words[0], 2, 13, 22), maj)), words[10]);
    } else
        throw std::runtime_error("unknown table");
    c.pub = 0;
    while (c.pub < c.w && c.nodes[c.pub + 2].op == Circuit::Raw)
        c.pub++;
    require(c.pub > 0, "public width");
    c.finish();
    return c;
}
