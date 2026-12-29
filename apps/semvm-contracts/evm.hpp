#pragma once
#include "regions.hpp"
static U256 literal(const Addr &a) {
    U256 x;
    for (int i = 0; i < 4; i++)
        x[i] = Dag::constant(a[i]);
    return x;
}
static bool fixed(const U256 &a) {
    for (auto &x : a)
        for (int y : x)
            if (y > 1)
                return false;
    return true;
}
static u64 indexOf(const U256 &a) {
    CHECK(fixed(a));
    u64 x = 0;
    for (int i = 0; i < 64; i++)
        x |= u64(a[0][i]) << i;
    CHECK(a == Dag::lit(x));
    return x;
}
static Word swapBytes(Word x) {
    Word y;
    for (int j = 0; j < 64; j++)
        y[j] = x[j ^ 56];
    return y;
}
static U256 mapping(Dag &d, const U256 &addr, const U256 &slot) {
    array<Word, 25> a{};
    for (int j = 0; j < 4; j++) {
        a[j] = swapBytes(addr[3 - j]);
        a[4 + j] = swapBytes(slot[3 - j]);
    }
    a[8][0] = a[16][63] = 1; // Ethereum Keccak pad10*1, 136-byte rate
    auto h = d.keccak256_perm(a);
    U256 k;
    for (int j = 0; j < 4; j++)
        k[3 - j] = swapBytes(h[j]);
    return k;
}
// Symbolically execute the deployed WETH9 happy path. Control-flow decisions
// at JUMPI become constraints, and static addresses must be literal wires.
// Price only distinct cold, clean nonzero slots set to other nonzero values.
static void frame(Dag &d, bool core) {
    CHECK(weth.size() == 3124);
    auto caller = d.wide(0), to = d.wide(4), amount = d.wide(8), value = d.wide(12);
    for (auto ptr : {&caller, &to}) {
        auto &a = *ptr;
        d.same(a[3], Word{});
        d.same(Dag::shifted(a[2], 2, 32), Word{});
        a[3] = {};
        a[2] = Dag::mask(a[2], 0xffffffff);
    }
    auto ka = d.wide(44), kb = d.wide(48);
    d.same(d.equal(ka, kb), 0);
    for (int p : {8, 52, 56, 60, 64})
        d.same(d.equal(d.wide(p), {}), 0);
    Word selector = d.input(16);
    d.same(Dag::shifted(selector, 2, 32), Word{});
    auto calldata = [&](int off) {
        if (off == 4)
            return to;
        if (off == 36)
            return amount;
        CHECK(off == 0);
        U256 a{};
        for (int j = 0; j < 224; j++)
            a[j / 64][j % 64] = to[(j + 32) / 64][(j + 32) % 64];
        for (int j = 0; j < 32; j++)
            a[3][32 + j] = selector[j];
        return a;
    };
    vector<U256> st;
    std::map<int, U256> mem;
    int pc = 0, gas = 0, memWords = 0, hashes = 0, loads = 0, stores = 0, logs = 0;
    auto pop = [&]() {
        CHECK(!st.empty());
        auto a = st.back();
        st.pop_back();
        return a;
    };
    auto push = [&](U256 a) {
        st.push_back(a);
        CHECK(st.size() <= 1024);
    };
    auto flag = [&](int b) {
        U256 a{};
        a[0][0] = b;
        push(a);
    };
    auto jump = [&](int dest) {
        CHECK(weth.at(dest) == 0x5b);
        pc = dest;
    };
    auto expand = [&](int off) {
        CHECK(off >= 0 && off % 32 == 0);
        int n = off / 32 + 1;
        if (n > memWords) {
            gas += 3 * (n - memWords) + n * n / 512 - memWords * memWords / 512;
            memWords = n;
        }
    };
    while (++d.sops <= 600) {
        int at = pc;
        u8 op = weth.at(pc++);
        if (op >= 0x60 && op <= 0x7f) {
            int len = op - 0x5f;
            CHECK(pc + len <= int(weth.size()));
            push(literal(big({weth.data() + pc, size_t(len)})));
            pc += len;
            gas += 3;
            continue;
        }
        if (op >= 0x80 && op <= 0x8f) {
            push(st.at(st.size() - (op - 0x7f)));
            gas += 3;
            continue;
        }
        if (op >= 0x90 && op <= 0x9f) {
            std::swap(st.back(), st.at(st.size() - (op - 0x8e)));
            gas += 3;
            continue;
        }
        switch (op) {
        case 0x01:
        case 0x03: {
            auto x = pop(), y = pop();
            gas += 3;
            if (fixed(x) && fixed(y)) {
                auto l = indexOf(x), r = indexOf(y);
                CHECK(op == 1 ? l + r >= l : l >= r);
                push(Dag::lit(op == 1 ? l + r : l - r));
            } else {
                Bit overflow;
                auto z = op == 1 ? d.u256_add(x, y, &overflow) : d.u256_sub(x, y, &overflow);
                d.same(overflow, 0);
                push(z);
            }
            break;
        }
        case 4: {
            auto x = pop(), y = pop();
            U256 divisor{};
            divisor[3][32] = 1;
            CHECK(y == divisor);
            U256 z{};
            z[0] = Dag::rsm(x[3], 0, 32, {6, 0, 31});
            push(z);
            gas += 5;
            break;
        }
        case 0x10: {
            auto x = pop(), y = pop();
            flag(fixed(x) && fixed(y) ? int(indexOf(x) < indexOf(y)) : d.u256_lt(x, y));
            gas += 3;
            break;
        }
        case 0x14: {
            auto x = pop(), y = pop();
            flag(d.equal(x, y));
            gas += 3;
            break;
        }
        case 0x15:
            flag(d.equal(pop(), {}));
            gas += 3;
            break;
        case 0x16: {
            auto x = pop(), y = pop();
            for (int i = 0; i < 4; i++)
                x[i] = d.and64(x[i], y[i]);
            push(x);
            gas += 3;
            break;
        }
        case 0x20: {
            auto off = indexOf(pop()), len = indexOf(pop());
            CHECK(!off && len == 64 && mem.at(32) == Dag::lit(3));
            bool recipient = hashes == 2;
            CHECK(mem.at(0) == (recipient ? to : caller));
            auto key = recipient ? kb : ka;
            if (!core && hashes != 1)
                d.same(mapping(d, mem.at(0), mem.at(32)), key);
            push(key);
            hashes++;
            gas += 42;
            break;
        }
        case 0x33:
            push(caller);
            gas += 2;
            break;
        case 0x34:
            push(value);
            gas += 2;
            break;
        case 0x35:
            push(calldata(indexOf(pop())));
            gas += 3;
            break;
        case 0x36:
            push(Dag::lit(68));
            gas += 2;
            break;
        case 0x50:
            pop();
            gas += 2;
            break;
        case 0x51: {
            int off = indexOf(pop());
            expand(off);
            push(mem.at(off));
            gas += 3;
            break;
        }
        case 0x52: {
            int off = indexOf(pop());
            expand(off);
            mem[off] = pop();
            gas += 3;
            break;
        }
        case 0x54: {
            CHECK(pop() == (loads == 2 ? kb : ka));
            push(d.wide(loads == 0 ? 52 : loads == 1 ? 68 : 56));
            gas += loads == 1 ? 100 : 2100;
            loads++;
            break;
        }
        case 0x55: {
            CHECK(pop() == (stores ? kb : ka));
            d.same(pop(), d.wide(stores ? 64 : 60));
            gas += 2900;
            stores++;
            break;
        }
        case 0x56:
            jump(indexOf(pop()));
            gas += 8;
            break;
        case 0x57: {
            int dest = indexOf(pop());
            auto c = pop();
            bool take = at >= 152;
            d.same(c, Dag::lit(take));
            if (take)
                jump(dest);
            gas += 10;
            break;
        }
        case 0x5b:
            gas++;
            break;
        case 0xa3: {
            auto offset = indexOf(pop()), len = indexOf(pop());
            CHECK(offset == 96 && len == 32);
            auto topic =
                literal(big(unhex("ddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef")));
            CHECK(pop() == topic);
            d.same(pop(), caller);
            d.same(pop(), to);
            d.same(mem.at(offset), amount);
            gas += 375 * 4 + 8 * len;
            logs++;
            break;
        }
        case 0xf3: {
            int off = indexOf(pop());
            CHECK(indexOf(pop()) == 32 && off == 96);
            U256 ret{};
            ret[0] = d.input(19);
            d.same(mem.at(off), ret);
            d.same(ret, Dag::lit(1));
            CHECK(gas == 12862 && loads == 3 && stores == 2 && hashes == 3 && logs == 1 &&
                  d.sops == 273);
            d.gas = gas;
            Bit under;
            d.same(d.sub64(d.input(17), Dag::constant(gas), &under), d.input(18));
            d.same(under, 0);
            return;
        }
        default:
            CHECK(false);
        }
    }
    CHECK(false);
}
