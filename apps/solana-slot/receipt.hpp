#pragma once
#include "leaf.hpp"
#include <iomanip>
#include <limits>
static void bindings(const Shape &s, const vector<Row> &l, const Alpha &a, const i16 *z) {
    int p = s.c.pub * s.h;
    vector<u32> w(size_t(p / 32) * K);
    pack(s, l, w.data(), nullptr);
    vector<i16> publicFold(size_t(p) * T);
    foldCPU(w.data(), p, a, publicFold.data());
    for (int i = 0; i < s.h / 64; i++)
        require(!memcmp(publicFold.data() + i * s.c.pub * 64 * T, z + i * s.c.w * 64 * T,
                        s.c.pub * 64 * T * sizeof(i16)),
                "public port fold");
}
static void openings(const Slab &s, Key &key, Projection &j, const Alpha &a, const u32 *c, const i64 *y,
                     const i16 *z, Timers &tm) {
    int m = s.m;
    vector<i16> col(size_t(m) * T);
    par((m + 4095) / 4096, [&](int b) {
        for (int i = b * 4096; i < std::min(m, b * 4096 + 4096); i++)
            for (int t = 0; t < T; t++)
                col[t * m + i] = z[i * T + t];
    });
    for (int k = 0; k < K; k++) {
        i128 norm = 0;
        for (int j = 0; j < 256; j++) {
            i64 d = y[k * 256 + j];
            require(d >= -i64(m) * 256 && d <= i64(m) * 256, "projection encoding");
            norm += i128(d) * d;
        }
        require(norm <= i128(220) * 220 * m, "V1 composed projection norm");
        for (int j = 0; j < 2048; j++)
            require(c[k * 2048 + j] < P[j / 1024], "noncanonical commitment");
    }
    for (int t = 0; t < T; t++) {
        i64 norm = 0;
        for (int i = 0; i < m; i++) {
            int d = col[t * m + i];
            norm += d * d;
        }
        require(norm <= i64(32512) * 32512 * m, "V3 folded norm");
        for (int i = s.used; i < m; i++)
            require(!col[t * m + i], "W padding");
    }
    tm.split("norm");
    vector<u32> cm(T * 2048);
    rust_folded(key.rust, col.data(), cm.data());
    for (int i = 0; i < 2048; i++)
        for (int t = 0; t < T; t++) {
            i64 sum = 0;
            for (int k = 0; k < K; k++)
                sum += i64(c[k * 2048 + i]) * a[k * T + t];
            require((sum - cm[t * 2048 + i]) % P[i / 1024] == 0, "V4 Ajtai opening");
        }
    tm.split("commit");
    vector<i64> yp(T * 256);
    j.signedMap(col.data(), yp.data());
    for (int i = 0; i < 256; i++)
        for (int t = 0; t < T; t++) {
            i64 sum = 0;
            for (int k = 0; k < K; k++)
                sum += y[k * 256 + i] * a[k * T + t];
            require(sum == yp[t * 256 + i], "V5 projection opening");
        }
    tm.split("projection");
}
struct SlotProverWorkspace {
    Slab slab;
    Shared<u32> params{2048}, c{K * 2048}, g{K * K}, w, v, wt, part;
    Shared<i16> z, vf;
    Shared<i8> alpha{K * T};
    Shared<u32> lut{32 * 256 * 9};
    vector<i64> y = vector<i64>(K * K);
    Key key;
    Projection proj;
    LeafWork work;
    size_t startupCount;
    SlotProverWorkspace(const Tables *t, bool read)
        : slab(t), w(read ? 1 : size_t(K) * slab.m / 32), v(read ? 1 : size_t(K) * slab.n / 32),
          wt(gpu ? w.n : 1), part(gpu ? size_t(2048) * K * ((slab.m / 256 + 255) / 256) : 1),
          z(size_t(slab.m) * T), vf(read ? 1 : size_t(slab.n) * T), key(slab.m, gpu != nil),
          proj(slab.m, !read), work(read ? 0 : slab.n), startupCount(allocations) {
        parameters = &params;
        if (gpu)
            for (auto name : {"swizzle", "compact8", "combine", "project1", "j2packed", "project_sum", "gram",
                              "fold_lut", "fold"})
                pipeline(name);
    }
    void run(const Tables &t, Hash &h, File &f, Timers &tm, bool corrupt, Products &wire, u64 busOffset,
             const std::function<void()> &bindTrace) {
        slab.validate(t);
        int m = slab.m, n = slab.n;
        Alpha a{};
        auto read = f.read;
        if (!read)
            slab.fill(t, w.p, v.p, corrupt);
        tm.split("pack");
        // Fork two domain-separated computations after binding the statement,
        // trace, event stream and layout. Rejoin before sampling leaf challenges.
        double bindMs = 0, busMs = 0;
        auto evaluateBus = [&](Hash transcript) {
            double start = ms();
            transcript.bytes("bus-branch", 11);
            transcript.put(tree(t.ports.data(), t.ports.size() * sizeof(Port)));
            transcript.put(tree(t.sends.data(), t.sends.size() * sizeof(Channel)));
            bindMs = ms() - start;
            auto p = bus(t, transcript);
            busMs = ms() - start - bindMs;
            transcript.put(p);
            return std::make_pair(p, transcript.digest());
        };
        std::future<std::pair<Products, Digest>> background;
        auto fork = [&] {
            bindTrace();
            slab.bind(t, h);
            background = std::async(gpu ? std::launch::async : std::launch::deferred, evaluateBus, h);
            h.bytes("slab-branch", 12);
        };
        if (!gpu)
            fork();
        if (!read) {
            if (gpu) {
                Batch b;
                key.encode(b, w, c, wt, part);
                memset(g.p, 0, g.size());
                b.run("gram", 528, 32, 1, 128, {v, g}, {u32(n / 128), 32, 0, 0});
                b.submit();
                fork();
                tm.split("dispatch_and_bind");
                b.join();
                for (int i = 0; i < K; i++)
                    for (int j = 0; j < i; j++)
                        g[i * K + j] = g[j * K + i];
            } else {
                gramCPU(v, n, g);
                tm.split("gram_cpu");
                rust_commit(key.rust, w.p, c.p);
            }
            tm.split("commit");
            h.put(tree(c.p, c.size()));
            proj.seed1(h);
            if (gpu) {
                Batch b;
                proj.gpu1(b, w);
                b.submit();
                proj.seed2(h);
                b.join();
                tm.split("project1");
                Batch d;
                proj.gpu2(d);
                d.wait();
                std::copy_n(proj.ys.p, K * K, y.data());
            } else {
                proj.seed2(h);
                proj.project(w, y.data());
            }
            tm.split("projection");
            h.put(tree(y.data(), y.size() * 8));
            h.put(tree(g.p, g.size()));
            a = sampleAlpha(h);
            h.put(a);
            if (gpu) {
                memcpy(alpha.p, a.data(), K * T);
                Batch b;
                b.run("fold_lut", 32, 1, 1, 256, {alpha, lut});
                b.run("fold", m / 256, 1, 1, 256, {w, lut, z}, {u32(m / 32), 0, 0, 0});
                b.run("fold", n / 256, 1, 1, 256, {v, lut, vf}, {u32(n / 32), 0, 0, 0});
                b.wait();
            } else {
                foldCPU(w.p, m, a, z.p);
                foldCPU(v.p, n, a, vf.p);
            }
            tm.split("fold");
        }
        f.io(c.p, c.size());
        f.vec(y);
        f.io(g.p, g.size());
        f.io(z.p, z.size());
        tm.split("io");
        if (read) {
            h.put(tree(c.p, c.size()));
            proj.seed1(h);
            proj.seed2(h);
            h.put(tree(y.data(), y.size() * 8));
            h.put(tree(g.p, g.size()));
            a = sampleAlpha(h);
            h.put(a);
        }
        Claim claim(g.p, a, n);
        h.put(tree(z.p, z.size()));
        tm.split("bind_z");
        auto [products, branch] = background.get();
        if (read)
            require(!memcmp(&products, &wire, sizeof(wire)), "bus commitment");
        else
            memcpy(f.dst + busOffset, &products, sizeof(products));
        h.put(branch);
        tm.split("bus_wait");
        tm.times["overlap_hash"] = bindMs;
        tm.times["overlap_bus"] = busMs;
        vector<Round> proof;
        if (read) {
            proof.resize(std::countr_zero(unsigned(padded(n))));
            f.vec(proof);
            for (auto &s : slab.shapes)
                bindings(s, t.rows[s.tag], a, z.p + s.woff * T);
            tm.split("bindings");
            openings(slab, key, proj, a, c.p, y.data(), z.p, tm);
        } else {
            proof = work.prove(slab, vf.p, h, claim, tm, corrupt);
            f.vec(proof);
        }
        verifyLeaf(slab, t, a, z.p, claim, h, proof, corrupt);
        tm.split("transpose");
        if (read) {
            exact(slab, a, z.p, claim);
            tm.split("exact");
        }
        h.bytes(proof.data(), proof.size() * sizeof(Round));
        require(startupCount == allocations, "per-slot Metal allocation");
    }
};
