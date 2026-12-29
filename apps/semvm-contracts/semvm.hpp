#pragma once
#include "hashes.hpp"
// A straight-line SemSrc book. IDs below 17 refer to the record. An effect
// can return several consecutive values, exactly as in the source SSA.
struct SemProgram {
    enum SOp { Const, Xor, Not, Shift, Add, Sub, Mul, Ltu, IsZero, Trap, HashRead, HashAl, HashAlloc };
    struct Op {
        SOp tag;
        int dst, a, b;
    };
    vector<Op> code;
    int next = 17, fuel;
    int emit(SOp tag, int a = 0, int b = 0) {
        int id = next;
        code.push_back({tag, id, a, b});
        next += tag == Trap ? 0 : tag == Mul ? 2 : tag == HashRead || tag == HashAl ? 4 : 1;
        CHECK(next < 80);
        return id;
    }
    SemProgram() {
        auto guard = [&](int mask) { emit(Trap, emit(Not, mask)); };
        auto same = [&](int x, int y) { guard(emit(IsZero, emit(Xor, x, y))); };
        auto high = [&](int sum, int x) { return emit(Shift, emit(Ltu, sum, x)); };
        int cost = emit(Mul, 8, 9);
        guard(emit(IsZero, cost + 1));
        same(0, emit(Const, 1));
        guard(emit(Ltu, cost, 1));
        fuel = emit(Sub, 1, cost);
        int a = emit(Add, 3, 4), b = emit(Add, 5, 6), c = emit(Add, b, 7);
        int hi = high(a, 3), hb = high(b, 5), hc = high(c, b);
        same(a, c);
        same(hi, emit(Add, hb, hc));
        int cur = emit(HashRead, 0, 12);
        int digest = emit(HashAl, 13, cur);
        emit(HashAlloc, 0, digest);
    }
    // Native execution is distinct from the bit-sliced witness generator.
    bool run(u64 *r) const {
        u64 w[80] = {};
        std::copy_n(r, 17, w);
        for (auto [tag, dst, i, j] : code) {
            u64 &y = w[dst], a = w[i], b = w[j];
            switch (tag) {
            case Const:
                y = i;
                break;
            case Xor:
                y = a ^ b;
                break;
            case Not:
                y = ~a;
                break;
            case Shift:
                y = a & 1;
                break;
            case Add:
                y = a + b;
                break;
            case Sub:
                y = a - b;
                break;
            case Mul: {
                u128 p = u128(a) * b;
                r[10] = y = u64(p);
                r[11] = w[dst + 1] = p >> 64;
                break;
            }
            case Ltu:
                y = 0ull - (a < b);
                break;
            case IsZero:
                y = 0ull - (a == 0);
                break;
            case Trap:
                if (a)
                    return false;
                break;
            case HashRead:
                if (!a || b != r[12])
                    return false;
                std::copy_n(r + 25, 4, &y);
                std::copy_n(&y, 4, r + 17);
                break;
            case HashAl: {
                blake3_hasher h;
                blake3_hasher_init(&h);
                blake3_hasher_update(&h, w + i, 32);
                blake3_hasher_update(&h, w + j, 32);
                blake3_hasher_finalize(&h, (u8 *)&y, 32);
                std::copy_n(&y, 4, r + 21);
                break;
            }
            case HashAlloc:
                if (!a)
                    return false;
                y = r[12];
                std::copy_n(w + j, 4, r + 29);
                break;
            }
        }
        r[2] = w[fuel];
        return true;
    }
    void lower(Dag &d) const {
        array<Word, 80> w{};
        auto isZero = [&](const Word &word) {
            Bit z = 1;
            for (Bit x : word)
                z = d.land(z, d.inv(x));
            return z;
        };
        // All four multiplication words live only in W. Subsequent SSA
        // references to the operands and the result use the same wires.
        auto cost = d.mul64x64_128(8);
        for (int i = 0; i < 17; ++i)
            w[i] = (8 <= i && i < 12) ? cost[i - 8] : d.input(i);
        for (auto [tag, dst, i, j] : code) {
            Word &y = w[dst];
            const Word &a = w[i], &b = w[j];
            switch (tag) {
            case Const:
                y = Dag::constant(i);
                break;
            case Xor:
                y = d.xor64(a, b);
                break;
            case Not:
                y = d.not64(a);
                break;
            case Shift:
                y = Dag::rsm(a, 0, 0, {6, 0, 0});
                break;
            case Add:
                y = d.add64(a, b);
                break;
            case Sub:
                y = d.sub64(a, b);
                break;
            case Mul: {
                CHECK(i == 8 && j == 9);
                y = w[10];
                w[dst + 1] = w[11];
                break;
            }
            case Ltu:
                y.fill(d.lt64(a, b));
                break;
            case IsZero:
                y.fill(isZero(a));
                break;
            case Trap:
                d.same(a, Word{});
                break;
            case HashRead:
                d.same(isZero(a), 0);
                d.same(b, d.input(12));
                for (int h = 0; h < 4; h++)
                    w[dst + h] = d.input(17 + h);
                break;
            case HashAl: {
                array<Word, 8> msg;
                for (int h = 0; h < 4; h++) {
                    msg[h] = w[i + h];
                    msg[4 + h] = w[j + h];
                }
                auto z = d.blake3_compress(msg);
                for (int h = 0; h < 4; h++)
                    w[dst + h] = z[h];
                break;
            }
            case HashAlloc:
                d.same(isZero(a), 0);
                y = d.input(12); // next version of the same pair of cells
                for (int h = 0; h < 4; h++)
                    d.same(w[j + h], d.input(21 + h));
                break;
            }
        }
        d.same(w[fuel], d.hiddenWord(2));
        d.sops = code.size();
    }
};
inline const SemProgram paymentBook;
static void payment(Dag &d) {
    paymentBook.lower(d);
}
