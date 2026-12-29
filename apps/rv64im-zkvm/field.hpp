#pragma once
#include "vm.hpp"
// q = 2^61 - 1, u^3=5. The product of two canonical residues fits 122 bits.
constexpr u64 q61 = (1ull << 61) - 1;
static inline u64 red(u128 n) {
    u64 x = (u64(n) & q61) + u64(n >> 61);
    x = (x & q61) + (x >> 61);
    return x >= q61 ? x - q61 : x;
}
static inline u64 plusq(u64 x, u64 y) {
    x += y;
    return x >= q61 ? x - q61 : x;
}
static inline u64 subq(u64 x, u64 y) {
    return x < y ? x + q61 - y : x - y;
}
struct E {
    u64 a = 0, b = 0, c = 0;
    E operator+(E y) const { return {plusq(a, y.a), plusq(b, y.b), plusq(c, y.c)}; }
    E operator-(E y) const { return {subq(a, y.a), subq(b, y.b), subq(c, y.c)}; }
    E operator*(E y) const {
        u128 A = a, B = b, C = c;
        // Max numerator <11q^2, hence n>>61 can exceed 64 bits.
        auto rr = [](u128 n) { return red((n & q61) + (n >> 61)); };
        return {rr(A * y.a + 5 * (B * y.c + C * y.b)), rr(A * y.b + B * y.a + 5 * C * y.c),
                red(A * y.c + B * y.b + C * y.a)};
    }
    E times(u64 n) const { return {red(u128(n) * a), red(u128(n) * b), red(u128(n) * c)}; }
    E signedTimes(i64 n) const { return n < 0 ? E{} - times(-n) : times(n); }
    bool operator==(const E &) const = default;
    bool valid() const { return a < q61 && b < q61 && c < q61; }
};
static constexpr E one{1};
struct Coins {
    Hash h;
    u64 ix = 0;
    Coins(Hash transcript, const char *tag) : h(transcript) { h.bytes(tag, strlen(tag) + 1); }
    u64 sample() {
        for (;;) {
            u64 x;
            h.get(&x, 8, ix);
            ix += 8;
            x &= q61;
            if (x < q61)
                return x;
        }
    }
    E next() { return {sample(), sample(), sample()}; }
};
static Digest tree(const void *data, size_t n) {
    constexpr size_t chunk = 1 << 18;
    vector<Digest> leaves((n + chunk - 1) / chunk);
    par(leaves.size(), [&](int j) {
        size_t i = j * chunk;
        Hash h("rv/leaf");
        h.bytes((const u8 *)data + i, std::min(n - i, chunk));
        leaves[j] = h.digest();
    });
    Hash root("rv/tree");
    root.put(n);
    root.bytes(leaves.data(), leaves.size() * 32);
    return root.digest();
}
struct Acc {
    Digest root;
    E end;
};
struct Bus {
    Acc lhs, rhs;
    u64 pairs = 0, loads = 0, stores = 0, br = 0, taken = 0, divs = 0, ramcells = 0, fetchcells = 0;
    bool balanced() const { return lhs.end == rhs.end; }
};
struct Factors {
    E z, g[10];
    explicit Factors(Hash h) {
        Coins r(h, "bus-factors");
        z = r.next();
        for (auto &a : g)
            a = r.next();
    }
    E limb(int i, u64 a) const { return g[i].times(u32(a)) + g[i + 1].times(a >> 32); }
    E cell(int tag, u64 a, u64 v, u32 t) const {
        return z + g[0].times(tag) + limb(1, a) + limb(3, v) + g[5].times(t);
    }
    E mul(const MRow &m) const {
        return z + g[0].times(4) + limb(1, m.x) + limb(3, m.y) + g[5].times(m.op) + limb(6, m.z);
    }
};
// Every running product is committed. The verifier derives the entire opening
// from the disclosed ports. There is no trusted endpoint or quotient oracle.
static Acc prefix(vector<E> &f) {
    constexpr int chunk = 8192;
    int n = (f.size() + chunk - 1) / chunk;
    vector<E> starts(n + 1, one);
    par(n, [&](int k) {
        E p = one;
        for (size_t i = k * chunk; i < std::min(f.size(), size_t(k + 1) * chunk); i++)
            f[i] = p = p * f[i];
        starts[k + 1] = p;
    });
    for (int i = 0; i < n; i++)
        starts[i + 1] = starts[i] * starts[i + 1];
    par(n, [&](int k) {
        for (size_t i = k * chunk; i < std::min(f.size(), size_t(k + 1) * chunk); i++)
            f[i] = starts[k] * f[i];
    });
    return {tree(f.data(), f.size() * sizeof(E)), starts[n]};
}
static Bus memcheck(const Image &im, const State &st, const Log &l, Hash h, bool verify) {
    Factors g(h);
    Bus b{};
    Ram ram = load(im);
    vector<u32> ft(im.code.size());
    u32 rt[32] = {};
    u64 pc = im.entry, halt = 0;
    size_t m = 0;
    vector<Dec> ds;
    ds.reserve(st.count);
    // Public endpoints and port scheduling. No interpreter invocation here.
    for (size_t i = 0; i < st.count; i++) {
        const auto &s = l.rows[i];
        Dec d = decode(s.word);
        ds.push_back(d);
        require(s.pc == pc && !(s.next & 3) && !halt, "pc continuity");
        im.fetch(pc);
        ft[(pc - im.origin) / 4] = clockAt(i);
        pc = s.next;
        rt[d.rs1] = clockAt(i);
        rt[d.rs2] = clockAt(i) + 1;
        rt[d.rd] = clockAt(i) + 2;
        if (d.halt())
            halt = d.op == ECALL ? 1 : 2;
        if (d.branch()) {
            b.br++;
            b.taken += pc != s.pc + 4;
        }
        if (d.mul()) {
            m++;
            if (d.op >= DIV && d.op != MULW)
                b.divs++;
        }
        if (d.mem()) {
            ram[s.addr & ~7ull] = {s.after, clockAt(i)};
            if (d.store())
                b.stores++;
            else
                b.loads++;
        } else
            require(!(s.addr | s.before | s.after | s.src[4]), "unused RAM port");
    }
    require(st.pc == pc && st.halt == halt && st.reg[0] == 0 && st.mem == memory(ram), "public state");
    require(m == l.m.size(), "M count");
    for (auto &r : l.m)
        require(r.op >= MUL && r.op < INVALID, "M opcode");
    vector<E> a, d;
    auto boundary = [&](int tag, u64 addr, u64 init, u64 val, u32 ts) {
        a.push_back(g.cell(tag, addr, init, 0));
        d.push_back(g.cell(tag, addr, val, ts));
    };
    for (size_t i = 0; i < ft.size(); i++)
        if (ft[i]) {
            boundary(1, im.origin + 4 * i, im.code[i], im.code[i], ft[i]);
            b.fetchcells++;
        }
    for (int i = 0; i < 32; i++)
        boundary(2, i, 0, st.reg[i], rt[i]);
    vector<u64> addrs;
    for (auto &[addr, c] : ram)
        if (c.ts)
            addrs.push_back(addr);
    std::sort(addrs.begin(), addrs.end());
    b.ramcells = addrs.size();
    for (auto addr : addrs)
        boundary(3, addr, im.init(addr), ram[addr].val, ram[addr].ts);
    vector<size_t> pos(st.count);
    size_t n = a.size();
    for (size_t i = 0; i < st.count; i++) {
        pos[i] = n;
        n += 4 + ds[i].mem() + ds[i].mul();
    }
    b.pairs = n;
    a.resize(n);
    d.resize(n);
    par((st.count + 4095) / 4096, [&](int k) {
        size_t p = pos[k * 4096];
        for (size_t i = k * 4096; i < std::min(st.count, u64(k + 1) * 4096); i++) {
            auto &s = l.rows[i];
            auto &op = ds[i];
            u32 t = clockAt(i);
            auto rw = [&](int tag, u64 addr, u64 pre, u64 post, int port, u32 now) {
                E common = g.z + g.g[0].times(tag) + g.limb(1, addr), before = g.limb(3, pre);
                a[p] = common + (pre == post ? before : g.limb(3, post)) + g.g[5].times(now);
                d[p++] = common + before + g.g[5].times(s.src[port]);
            };
            rw(1, s.pc, s.word, s.word, 0, t);
            rw(2, op.rs1, s.x, s.x, 1, t);
            rw(2, op.rs2, s.y, s.y, 2, t + 1);
            rw(2, op.rd, s.old, op.rd ? s.z : 0, 3, t + 2);
            if (op.mem())
                rw(3, s.addr & ~7ull, s.before, s.after, 4, t);
            if (op.mul()) {
                a[p] = g.mul({s.x, s.y, s.z, u64(op.op)});
                p++;
            }
        }
    });
    size_t j = 0;
    for (size_t i = 0; i < st.count; i++)
        if (ds[i].mul())
            d[pos[i] + 4] = g.mul(l.m[j++]);
    b.lhs = prefix(a);
    b.rhs = prefix(d);
    if (verify)
        require(b.balanced(), "MemCheck balance");
    return b;
}
