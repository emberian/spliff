#pragma once
#include "leaf.hpp"
#include <iomanip>
#include <limits>
static_assert(sizeof(Step) == 96 && sizeof(State) == 312 && sizeof(MRow) == 32 && sizeof(Acc) == 56 &&
              sizeof(Round) == 72);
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
static void bindings(const Shape &s, const Log &l, const Alpha &a, const i16 *z) {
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
static void openings(const Shape &s, Key &key, Projection &j, const Alpha &a, const u32 *c, const i64 *y,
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
        for (int i = s.c.w * s.h; i < m; i++)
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
static void table(const Shape &s, const Log &l, Hash &h, File &f, Timers &tm, bool corrupt) {
    @autoreleasepool {
        bool read = f.read;
        Alpha a{};
        h.put(s.mul);
        h.put(s.h);
        h.put(s.m);
        h.put(s.n);
        Shared<u32> c(K * 2048), g(K * K);
        vector<i64> y(K * 256);
        Shared<i16> z(size_t(s.m) * T);
        tm.split("alloc");
#ifdef WARM_RUN
        // One process, one backend. Reuse only the fixed public key by length.
        static std::map<int, std::unique_ptr<Key>> cache;
        auto &entry = cache[s.m];
        if (!entry)
            entry = std::make_unique<Key>(s.m, gpu != nil);
        Key &key = *entry;
#else
        Key key(s.m, gpu != nil);
#endif
        tm.split("key");
        if (!read) {
            Shared<u32> w(size_t(K) * (s.m / 32)), v(size_t(K) * (s.n / 32));
            memset(w.p, 0, w.size());
            memset(v.p, 0, v.size());
            pack(s, l, w.p, v.p, corrupt);
            tm.split("pack");
            key.commit(w, c);
            tm.split("commit");
            h.bytes(c.p, c.size());
            Projection j(h, s.m);
            j.project(w, y.data());
            tm.split("projection");
            gram(v, s.n, g);
            tm.split("gram");
            h.bytes(y.data(), y.size() * 8);
            h.bytes(g.p, g.size());
            a = sampleAlpha(h);
            h.put(a);
            fold(w, s.m, a, z);
            tm.split("fold");
        }
        f.io(c.p, c.size());
        f.vec(y);
        f.io(g.p, g.size());
        f.io(z.p, z.size());
        tm.split("io");
        vector<Round> proof;
        if (read) {
            h.bytes(c.p, c.size());
            Projection j(h, s.m);
            h.bytes(y.data(), y.size() * 8);
            h.bytes(g.p, g.size());
            a = sampleAlpha(h);
            h.put(a);
            Claim claim(g.p, a, s.n);
            h.put(tree(z.p, z.size()));
            proof.resize(std::countr_zero(unsigned(padded(s.h))) +
                         std::countr_zero(unsigned(padded(s.c.cone.size()))));
            f.vec(proof);
            tm.split("hash");
            bindings(s, l, a, z.p);
            tm.split("bind");
            openings(s, key, j, a, c.p, y.data(), z.p, tm);
            verifyLeaf(s, a, z.p, claim, h, proof);
            tm.split("leaf");
            exact(s, a, z.p, claim);
            tm.split("exact");
        } else {
            h.put(tree(z.p, z.size()));
            tm.split("hash");
            proof = sumcheck(s, a, z.p, h);
            f.vec(proof);
            tm.split("leaf");
        }
        h.bytes(proof.data(), proof.size() * sizeof(Round));
    }
}
