#pragma once
#include "common.hpp"
using Bit = int;
using Word = array<Bit, 64>;
using U256 = array<Word, 4>;
using Addr = array<u64, 4>;
struct MaskCode {
    unsigned k, start, lenm1;
    bool bit(unsigned i) const {
        CHECK(k <= 6 && start < (1u << k) && lenm1 < (1u << k));
        return (i + 64 - start) % (1u << k) <= lenm1;
    }
};
// The affine DAG is shared by trace evaluation, the integer verifier and L^t.
// A Gate creates m binary witnesses for floor(sum/2) and a virtual parity.
// For m=1 integrality + Boolean parity suffice. For m>1 also test each digit.
struct WordConeBuilder {
    enum Kind : u8 { Gate, Not, Or, Union, Equal, Pin, Private };
    struct Op {
        int src, out, w;
        Kind kind;
        u8 count, width;
    };
    vector<Op> ops;
    vector<int> args, v;
    int inputs, sz, n = 0, hashBits = 0, sops = 0, gas = 0;
    explicit WordConeBuilder(int words) : inputs(64 * words), sz(2 + inputs) {}
    std::map<int, Word> privateInputs;
    void hide(int slot) {
        CHECK(!privateInputs.contains(slot));
        auto bits = hiddenWord(slot);
        privateInputs.emplace(slot, bits);
    }
    Word input(int slot) const {
        if (auto it = privateInputs.find(slot); it != privateInputs.end())
            return it->second;
        CHECK(slot >= 0 && 64 * slot < inputs);
        Word a;
        for (int i = 0; i < 64; i++)
            a[i] = 2 + 64 * slot + i;
        return a;
    }
    U256 wide(int i) const { return {input(i), input(i + 1), input(i + 2), input(i + 3)}; }
    static Word constant(u64 x) {
        Word a;
        for (int i = 0; i < 64; i++)
            a[i] = (x >> i) & 1;
        return a;
    }
    static U256 lit(u64 x) { return {constant(x), {}, {}, {}}; }
    static Word rsm(const Word &x, int rot, int ash, MaskCode m) {
        CHECK(0 <= rot && rot < 64 && 0 <= ash && ash < 64);
        Word y{};
        for (int i = 0; i < 64; i++)
            if (m.bit(i))
                y[i] = x[(std::min(i + ash, 63) + rot) % 64];
        return y;
    }
    static Word shifted(const Word &x, int tag, int d) {
        Word y{};
        for (int i = 0; i < 64; i++) {
            int l = i & 31, base = i - l;
            switch (tag) {
            case 0:
                CHECK(!d);
                return x;
            case 1:
                if (i >= d)
                    y[i] = x[i - d];
                break;
            case 2:
                if (i + d < 64)
                    y[i] = x[i + d];
                break;
            case 3:
                y[i] = x[std::min(i + d, 63)];
                break;
            case 4:
                y[i] = x[base + (l + d) % 32];
                break;
            case 5:
                y[i] = x[(i + d) % 64];
                break;
            case 6:
                if (l >= d)
                    y[i] = x[i - d];
                break;
            case 7:
                if (l + d < 32)
                    y[i] = x[i + d];
                break;
            default:
                if (tag >= 64 && tag < 128)
                    return rsm(x, 0, d, {6, 0, unsigned(tag - 64)});
                CHECK(tag >= 8 && tag < 16);
                int s = (tag & 4) != 0;
                if (base == ((tag & 2) ? 32 : 0) && l >= s)
                    y[i] = x[(tag & 1) * 32 + (l - s + d) % 32];
            }
        }
        return y;
    }
    static Word mask(Word a, u64 m) {
        for (int i = 0; i < 64; i++)
            if (!((m >> i) & 1))
                a[i] = 0;
        return a;
    }
    Bit emit(Kind k, std::span<const int> a, int width = 0) {
        Bit z = sz;
        ops.push_back({int(args.size()), sz, n, k, u8(a.size()), u8(width)});
        args.insert(args.end(), a.begin(), a.end());
        n += width;
        sz += 1 + (k == Gate ? width : 0);
        if (k == Gate || k == Pin || k == Private || k == Equal)
            v.push_back(z);
        if (k == Gate && width > 1)
            for (int j = 1; j <= width; j++)
                v.push_back(z + j);
        return z;
    }
    Bit pin(Bit a) { return emit(Pin, array{a}, 1); }
    Bit inv(Bit a) { return a < 2 ? 1 - a : emit(Not, array{a}); }
    Bit gate(Bit a, Bit b, Bit c = 0) { return emit(Gate, array{a, b, c}, 1); }
    Bit parity(std::span<const int> xs) {
        CHECK(xs.size() >= 2 && xs.size() <= 10);
        return emit(Gate, xs, std::bit_width(unsigned(xs.size())) - 1);
    }
    Bit land(Bit a, Bit b) {
        return (!a || !b) ? 0 : (a == 1 ? b : (a == b || b == 1 ? a : gate(a, b) + 1));
    }
    Bit xorb(Bit a, Bit b) {
        return a == b ? 0 : !a ? b : !b ? a : a == 1 ? inv(b) : b == 1 ? inv(a) : gate(a, b);
    }
    Bit disjoint(Bit a, Bit b) { return !a ? b : !b ? a : emit(Union, array{a, b}); }
    Bit mux(Bit s, Bit a, Bit b) { return a == b ? a : disjoint(land(s, a), land(inv(s), b)); }
    void same(Bit a, Bit b) {
        if (a != b)
            emit(Equal, array{a, b});
    }
    template <size_t N> void same(const array<int, N> &a, const array<int, N> &b) {
        for (int i = 0; i < int(N); i++)
            same(a[i], b[i]);
    }
    void same(const U256 &a, const U256 &b) {
        for (int j = 0; j < 4; j++)
            same(a[j], b[j]);
    }
    Bit equal(const U256 &a, const U256 &b) {
        Bit e = 1;
        for (int h = 0; h < 4; h++)
            for (int i = 0; i < 64; i++)
                e = land(e, inv(xorb(a[h][i], b[h][i])));
        return e;
    }
    Word and64(Word a, const Word &b) {
        for (int i = 0; i < 64; i++)
            a[i] = land(a[i], b[i]);
        return a;
    }
    Word not64(Word a) {
        for (auto &x : a)
            x = inv(x);
        return a;
    }
    Word xor64(Word a, const Word &b) {
        for (int i = 0; i < 64; i++)
            a[i] = xorb(a[i], b[i]);
        return a;
    }
    Word or64(Word a, const Word &b, const Word &ab) {
        for (int i = 0; i < 64; i++)
            a[i] = emit(Or, array{a[i], b[i], ab[i]});
        return a;
    }
    Word or64(const Word &a, const Word &b) { return or64(a, b, and64(a, b)); }
    Word mux64(Bit s, Word a, const Word &b) {
        for (int i = 0; i < 64; i++)
            a[i] = mux(s, a[i], b[i]);
        return a;
    }
    Word add64(Word a, const Word &b, Bit carry = 0, Bit *last = nullptr) {
        for (int i = 0; i < 64; i++) {
            a[i] = gate(a[i], b[i], carry);
            carry = a[i] + 1;
        }
        if (last)
            *last = carry;
        return a;
    }
    Word sub64(Word a, Word b, Bit *borrow = nullptr) {
        Bit c;
        auto w = add64(a, not64(b), 1, &c);
        if (borrow)
            *borrow = inv(c);
        return w;
    }
    Bit lt64(Word a, Word b) {
        Bit t;
        sub64(a, b, &t);
        return t;
    }
    U256 u256_add(U256 a, U256 b, Bit *last = nullptr, Bit c = 0) {
        for (int i = 0; i < 4; i++)
            a[i] = add64(a[i], b[i], c, &c);
        if (last)
            *last = c;
        return a;
    }
    U256 u256_sub(U256 a, U256 b, Bit *borrow = nullptr) {
        for (auto &x : b)
            x = not64(x);
        Bit t;
        auto r = u256_add(a, b, &t, 1);
        if (borrow)
            *borrow = inv(t);
        return r;
    }
    Bit u256_lt(U256 a, U256 b) {
        Bit t;
        u256_sub(a, b, &t);
        return t;
    }
    // These are witness sources only. No affine edge from the public record.
    Word hiddenWord(int slot) {
        Word word = input(slot);
        for (auto &x : word)
            x = emit(Private, array{x}, 1);
        return word;
    }
    array<Word, 4> mul64x64_128(int base) {

        Word x = hiddenWord(base), y = hiddenWord(base + 1);
        Word lo = hiddenWord(base + 2), hi = hiddenWord(base + 3);
        // Schoolbook partial products with bit-sliced full adders.
        // The previous partial sum has no bit above i + 63.
        array<Bit, 128> product{};
        for (int i = 0; i < 64; ++i) {
            Bit carry = 0;
            for (int j = 0; j < 64; ++j) {
                auto sum = gate(product[i + j], land(x[j], y[i]), carry);
                product[i + j] = sum;
                carry = sum + 1;
            }
            product[i + 64] = carry;
        }
        for (int i = 0; i < 64; ++i) {
            same(lo[i], product[i]);
            same(hi[i], product[64 + i]);
        }
        return {x, y, lo, hi};
    }
    array<Word, 2> mul64x64_128(const Word &a, const Word &b, int base) {
        auto [x, y, lo, hi] = mul64x64_128(base);
        same(a, x);
        same(b, y);
        return {lo, hi};
    }
    // Bit-sliced population count. Lower bits are virtual, carry digits
    // are consecutive witness coordinates. Equal expects the zero row.
    // Padding rows read wire zero. All other witness digits are already
    // in the gate register file, immediately after the parity or at a pin.
    vector<int> witnessRows() const {
        vector<int> ids(n);
        for (auto o : ops)
            for (int j = 0; j < o.width; ++j)
                ids[o.w + j] = o.out + (o.kind == Gate) + j;
        return ids;
    }
    bool evaluate(u64 *mem) const { return evaluate(mem, ops); }
    bool evaluate(u64 *mem, std::span<const Op> program) const {
        mem[0] = 0;
        mem[1] = ~0ull;
        u64 bad = 0;
        for (auto o : program) {
            auto a = args.data() + o.src;
            u64 x = mem[a[0]];
            auto z = mem + o.out;
            switch (o.kind) {
            case Private:
            case Pin:
                *z = x;
                break;
            case Equal:
                bad |= x ^ mem[a[1]];
                *z = 0;
                break;
            case Not:
                *z = ~x;
                break;
            case Union:
            case Or:
                *z = x | mem[a[1]];
                break;
            case Gate:
                if (o.width == 1) {
                    u64 y = mem[a[1]], c = o.count == 3 ? mem[a[2]] : 0;
                    *z = x ^ y ^ c;
                    z[1] = (x & y) | ((x ^ y) & c);
                } else if (o.count == 5 || o.count == 10) {
                    // Two full adders and one half adder count five planes
                    // in each of 64 independent lanes. Theta needs 5 or 10.
                    auto count5 = [&](const int *q) {
                        u64 a = mem[q[0]], b = mem[q[1]], c = mem[q[2]];
                        u64 d = mem[q[3]], e = mem[q[4]];
                        u64 t = a ^ b ^ c;
                        u64 hi = (a & b) | ((a ^ b) & c);
                        u64 lo = (d & e) | ((d ^ e) & t);
                        return array<u64, 3>{t ^ d ^ e, hi ^ lo, hi & lo};
                    };
                    auto x = count5(a);
                    if (o.count == 5) {
                        std::copy_n(x.data(), 3, z);
                    } else {
                        auto y = count5(a + 5);
                        u64 carry = 0;
                        for (int j = 0; j < 3; ++j) {
                            u64 t = x[j] ^ y[j];
                            z[j] = t ^ carry;
                            carry = (x[j] & y[j]) | (t & carry);
                        }
                        z[3] = carry;
                    }
                } else {
                    std::fill_n(z, o.width + 1, 0);
                    for (int j = 0; j < o.count; j++) {
                        u64 c = mem[a[j]];
                        for (int h = 0; h <= o.width; h++) {
                            u64 b = z[h];
                            z[h] ^= c;
                            c &= b;
                        }
                    }
                }
                break;
            }
        }
        return !bad;
    }
    // Enumerate the non-witness terms of an affine definition.
    template <class Fn> void terms(Op o, Fn f) const {
        auto a = args.data() + o.src;
        switch (o.kind) {
        case Private:
        case Pin:
            break;
        case Not:
            f(1, 1);
            f(a[0], -1);
            break;
        case Union:
            f(a[0], 1);
            f(a[1], 1);
            break;
        case Or:
            f(a[0], 1);
            f(a[1], 1);
            f(a[2], -1);
            break;
        case Equal:
            f(a[0], 2);
            f(a[1], -2);
            break;
        case Gate:
            for (int i = 0; i < o.count; i++)
                f(a[i], 1);
            break;
        }
    }
    array<Word, 4> blake3_compress(array<Word, 8> in);
    array<Word, 4> keccak256_perm(array<Word, 25> a);
};
using Dag = WordConeBuilder;
