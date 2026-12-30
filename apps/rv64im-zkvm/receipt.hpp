#define RV_RUNS
#pragma once
#include "../../prover/apple-metal/ring.hpp"
namespace paired {
using spliff::Hash;
}
#include "common.hpp"
#if !defined(CHECK_ONLY) && !defined(RV_CPU_ONLY)
#define RV_METAL_PROVER
#endif
#include "bus_opening.hpp"
#include <iomanip>
#include <limits>
static_assert(sizeof(State) == 312 && sizeof(paired::Round) == 3 * sizeof(paired::F));
struct File {
    std::fstream f;
    bool read;
    u64 bytes = 0;
    File(string path, bool r)
        : f(path, std::ios::binary | (r ? std::ios::in : std::ios::out | std::ios::trunc)), read(r) {
        require(f.good(), "file open");
    }
    void io(void *p, size_t n) {
        if (!n)
            return;
        if (read)
            f.read((char *)p, n);
        else
            f.write((char *)p, n);
        require(bool(f), "receipt I/O");
        bytes += n;
    }
    template <class A> void item(A &x) {
        static_assert(std::is_trivially_copyable_v<A>);
        io(&x, sizeof(x));
    }
    template <class A> void vec(vector<A> &x) { io(x.data(), x.size() * sizeof(A)); }
    void end() {
        if (read)
            require(f.peek() == EOF, "trailing bytes");
        f.close();
        require(!f.bad() && (read || !f.fail()), "file close");
    }
};
struct Timers {
    std::map<string, double> times;
    double prev = ms();
    void split(string label) {
        double t = ms();
        times[label] += t - prev;
        prev = t;
    }
};
struct LeafLoad {
    const paired::Batch &b;
    const Shared<i16> &vf;
    void operator()(size_t off, std::span<paired::Pair> dst) const {
        par(32, [&](int t) {
            for (size_t i = dst.size() * t / 32; i < dst.size() * (t + 1) / 32; ++i)
                dst[i] = paired::contracted(b, vf.p + (off + i) * T);
        });
    }
#ifdef RV_METAL_PROVER
    void device(Buf dst) const {
        Shared<paired::Pair> mix(T), bias(1);
        bias[0] = {{}, b.gamma};
        for (int j = 0; j < T; ++j) {
            mix[j] = b.mix[j];
            bias[0].x = bias[0].x + mix[j].x.times(32512);
            bias[0].y = bias[0].y + mix[j].y.times(32512);
        }
        slices(b.rows / 128, 32768, [&](Batch &batch, u32 start, u32 count) {
            batch.run("rv_contract", count, 1, 1, 128, {vf, mix, bias, dst}, {0, 0, 0, start * 128});
        });
    }
#endif
};
static void receipt(File &f, Hash &h, const Layout &layout, execution::Planes &tab, Timers &tm,
                    const string &fault) {
    const auto &s = tab.s;
    h.put(s.digest());
    paired::Wire wire(!f.read);
    if (f.read) {
        f.f.seekg(0, std::ios::end);
        auto n = f.f.tellg();
        require(n > std::streamoff(f.bytes) && size_t(n) - f.bytes < paired::maxWire, "receipt size");
        f.f.seekg(f.bytes);
        wire.buf.resize(size_t(n) - f.bytes);
        f.vec(wire.buf);
    }
    paired::Batch b(wire, h.digest(), s.m / H, s.n, paired::columns(tab.w.p, s.m));
#ifdef RV_METAL_PROVER
    b.packed = gpu ? tab.w.b : nil;
    if (gpu) {
        // Reserve once for both images, masks, maps and folds.
        size_t perBlock = size_t(K) * paired::D * (4 * paired::rank + 2 * paired::projections) + 2 * H;
        b.g.data.buffer(perBlock * b.blocks + 56 * H);
    }
#endif
#ifdef RV_PM60_IMMA
    b.packedHost = tab.w.p;
#endif
    b.bind();
    Span::mark("wire.bind", wire.pos);
    tm.split("commit");
    execution::Bus bus(s, fault);
    Shared<u32> g(f.read ? 1 : K * K);
#ifndef CHECK_ONLY
    gram(tab.v, s.n, g);
#endif
    b.header(g.p, [&] { bus.commit(b, tab); });
    Span::mark("wire.header", wire.pos);
    tm.split("projection_gram");
    bus.sumcheck(b);
    Span::mark("wire.logup", wire.pos);
    tm.split("logup");
    {
        Shared<i16> vf(f.read ? 1 : size_t(s.n) * T);
#ifndef CHECK_ONLY
        fold(tab.v, s.n, b.alpha, vf);
#endif
        b.sumcheck(g.p, LeafLoad{b, vf});
    }
    Span::mark("wire.leaf", wire.pos);
    tm.split("leaf");
    b.maps.resize(s.mul ? 6 : 3);
    auto known = execution::reverse(b, s);
    bus.maps(b, layout);
    tm.split("transpose");
    b.finish(known, [&](paired::System &eq, auto &coeff) { bus.bind(eq, coeff); });
    if (!f.read) {
        require(!fault.empty() || wire.consistent, "invalid execution relation");
        f.vec(wire.buf);
    }
    h.bytes(wire.buf.data(), wire.buf.size());
    tm.split("opening");
}
