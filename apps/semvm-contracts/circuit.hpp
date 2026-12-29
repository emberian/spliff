#pragma once
#include "field.hpp"
#include "execution.hpp"
struct Shape {
    Mode mode;
    int n, lanes, inputs, m, vm, bits, rows, words;
    Dag d;
    explicit Shape(Mode mode, int l) : mode(mode), lanes(l), words(slots(mode)), d(words) {
        CHECK(std::has_single_bit(unsigned(l)) && l >= 8 && l <= 512);
        if (mode == Mode::Sem)
            payment(d);
        else if (mode == Mode::Spl)
            checked(d);
        else
            frame(d, mode == Mode::Core);
        inputs = d.inputs;
        n = d.n;
        rows = d.v.size();
        m = (n * l + 8191) & ~8191;
        vm = (rows * l + 2047) & ~2047;
        bits = std::bit_width(unsigned(vm - 1));
        CHECK(m <= 4194304 && vm <= 4194304);
    }
    int count() const { return lanes * K; }
    const char *name() const { return names[int(mode)]; }
};
struct Statement : Shape {
    vector<u64> raw;
    vector<u32> pub;
    Statement(Mode which, int l) : Shape(which, l), raw(words * count()), pub(K * lanes * inputs / 32) {}
    const u64 *row(int i) const { return raw.data() + i * words; }
    u64 *row(int i) { return raw.data() + i * words; }
    void generate() {
        par(K, [&](int c) {
            for (int i = c * lanes; i < (c + 1) * lanes; i++)
                prepare(mode, i, row(i));
        });
    }
    void run() {
        par(K, [&](int c) {
            for (int i = c * lanes; i < (c + 1) * lanes; i++)
                execute(mode, row(i));
        });
    }
    // Transpose public words into [column][wire][lane]. Each eight-row
    // group fits in one byte even in the short Keccak batches.
    void pack() {
        par(K, [&](int c) {
            for (int k = 0; k < lanes; k += 8) {
                auto r = row(c * lanes + k);
                auto dst = (u8 *)pub.data() + c * inputs * lanes / 8 + k / 8;
                for (int i = 0; i < words; i++) {
                    u64 x[8];
                    for (int j = 0; j < 8; j++)
                        x[j] = r[i + j * words];
                    for (int j = 0; j < 8; j++) {
                        u64 a = 0;
                        for (int h = 0; h < 8; h++)
                            a |= ((x[h] >> j) & 0x0101010101010101ull) << h;
                        for (int h = 0; h < 8; h++)
                            dst[(64 * i + 8 * h + j) * (lanes / 8)] = a >> (8 * h);
                    }
                }
            }
        });
    }
};
// Process 64 executions at a time across lanes, straddling columns only for
// short batches. The external representation is always column-major.
[[maybe_unused]] static bool trace(const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    int jobs = s.count() / 64;
    vector<u8> ok(jobs);
    auto &d = s.d;
    par(jobs, [&](int b) {
        vector<u64> in(s.inputs), mem(d.sz), z(s.n);
        auto gather = [&]<typename U>() {
            int chunks = 64 / (sizeof(U) * 8);
            for (int j = 0; j < chunks; j++) {
                int idx = 64 * b + j * (64 / chunks), c = idx / s.lanes, k = idx % s.lanes;
                int stride = s.lanes * chunks / 64;
                auto src = (const U *)s.pub.data() + c * s.inputs * stride + k * chunks / 64;
                for (int l = 0; l < s.inputs; l++)
                    in[l] |= u64(src[l * stride]) << (j * 64 / chunks);
            }
            ok[b] = d.run(in.data(), mem.data(), z.data());
            for (int j = 0; j < chunks; j++) {
                int idx = 64 * b + j * (64 / chunks), c = idx / s.lanes, k = idx % s.lanes;
                int stride = s.lanes * chunks / 64;
                auto a = (U *)w.p + c * (s.m * chunks / 64) + k * chunks / 64;
                auto h = (U *)v.p + c * (s.vm * chunks / 64) + k * chunks / 64;
                for (int l = 0; l < s.n; l++)
                    a[l * stride] = z[l] >> (j * 64 / chunks);
                for (int l = 0; l < s.rows; l++)
                    h[l * stride] = mem[d.v[l]] >> (j * 64 / chunks);
            }
        };
        if (s.lanes >= 64)
            gather.template operator()<u64>();
        else
            gather.template operator()<u8>();
    });
    for (int i = 0; i < K; i++) {
        memset((u8 *)w.p + (i * s.m + s.n * s.lanes) / 8, 0, (s.m - s.n * s.lanes) / 8);
        memset((u8 *)v.p + (i * s.vm + s.rows * s.lanes) / 8, 0, (s.vm - s.rows * s.lanes) / 8);
    }
    return std::find(ok.begin(), ok.end(), 0) == ok.end();
}
struct BusSeal {
    array<u8, 32> tree;
    F left, right;
    bool operator==(const BusSeal &) const = default;
};
static_assert(sizeof(BusSeal) == 80);
// Every lane is its own arena/frame, with one initial and final entry per
// live key. Split 64-bit words before mixing to avoid field truncation.
static BusSeal memcheck(const Statement &s, Hash h, bool &valid) {
    h.bytes("port-product", 13);
    Sample sampler(h);
    F coeff[20];
    for (auto &a : coeff)
        a = sampler.field();
    struct Segment {
        F l = ONE, r = ONE;
        array<u8, 32> digest;
        bool ok = true;
    };
    vector<Segment> seg(K);
    par(K, [&](int c) {
        auto &g = seg[c];
        Hash chain("wordcone/segment/1");
        chain.put(c);
        for (int t = c * s.lanes; t < (c + 1) * s.lanes; t++) {
            auto r = s.row(t);
            g.ok &= s.d.checkProducts(r);
            // init and produced versions on the left, consumed and final
            // versions on the right. Each array enumerates the actual SLOADs.
            auto io = [&](const u64 *boundary, const u64 *key, int nk, const u64 *initial,
                          std::initializer_list<const u64 *> reads, const u64 *write, const u64 *final,
                          int nv) {
                auto factor = [&](const u64 *k, const u64 *x, int tick) {
                    Dot a;
                    a.add(coeff[0], 1);
                    a.add(coeff[1], int(s.mode) + 1);
                    a.add(coeff[2], t);
                    a.add(coeff[3], tick);
                    for (int i = 0; i < nk; i++) {
                        a.add(coeff[4 + 2 * i], u32(k[i]));
                        a.add(coeff[5 + 2 * i], k[i] >> 32);
                    }
                    for (int i = 0; i < nv; i++) {
                        a.add(coeff[12 + 2 * i], u32(x[i]));
                        a.add(coeff[13 + 2 * i], x[i] >> 32);
                    }
                    return a.sum();
                };
                auto link = [&](F a, F b) {
                    g.ok &= a != F{} && b != F{};
                    g.l = g.l * a;
                    g.r = g.r * b;
                    chain.put(g.l);
                    chain.put(g.r);
                };
                int tick = 0;
                auto prev = factor(boundary, initial, tick);
                const u64 *last = nullptr;
                for (auto x : reads) {
                    link(prev, factor(key, x, tick));
                    prev = factor(key, x, ++tick);
                    last = x;
                }
                link(prev, factor(key, last, tick));
                ++tick;
                link(factor(key, write, tick), factor(boundary, final, tick));
            };
            if (s.mode == Mode::Sem) {
                for (int side = 0; side < 2; side++) {
                    u64 addr = r[12] ^ side;
                    int i = 2 * side;
                    io(&addr, &addr, 1, r + 25 + i, {r + 17 + i}, r + 21 + i, r + 29 + i, 2);
                }
            } else if (s.mode == Mode::Spl) {
                bool alias = eq4(r + 27, r + 79);
                g.ok &= r[89] == 0 && !eq4(r + 27, r + 48) && !eq4(r + 79, r + 48) &&
                        !eq4(r + 85, r + 27) && !eq4(r + 85, r + 79) && !eq4(r + 85, r + 48);
                if (alias)
                    g.ok &= std::equal(r, r + 31, r + 52) && r[104] == r[105] && r[106] == r[107];
                io(r + 27, r + 27, 4, r + 104, {r + 9}, r + 102, r + 106, 1);
                if (!alias)
                    io(r + 79, r + 79, 4, r + 105, {r + 61}, r + 103, r + 107, 1);
            } else {
                g.ok &= !eq4(r + 20, r + 24) && !eq4(r, r + 4);
                io(r + 20, r + 44, 4, r + 28, {r + 52, r + 68}, r + 60, r + 36, 4);
                io(r + 24, r + 48, 4, r + 32, {r + 56}, r + 64, r + 40, 4);
            }
        }
        g.digest = chain.digest();
    });
    Hash tree("wordcone/bus/1");
    F left = ONE, right = ONE;
    valid = true;
    for (auto &g : seg) {
        tree.put(g.digest);
        left = left * g.l;
        right = right * g.r;
        valid &= g.ok && g.l == g.r;
    }
    return {tree.digest(), left, right};
}
