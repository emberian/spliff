#pragma once
// Inside paired. Keep Fiat-Shamir on the host. Transfer only the round
// messages once the active table fits in device memory.
using dev::Cfg, dev::scalar;
inline Round aggregate(Ptr parts, int count) {
    Frame frame;
    while (count > 1) {
        int m = ceildiv(count, 128);
        Ptr next = alloc<Round>(m);
        launch("rv_combine", {m}, 128, parts, next, Cfg{u32(count)});
        parts = next;
        count = m;
    }
    return scalar<Round>(parts);
}
template <class Submit> Pair finish_rounds(Ptr a, int n, Round sum, Submit &send, Ptr b = 0) {
    if (!b)
        b = alloc<Pair>(ceildiv(n, 2));
    auto p = alloc<Round>(ceildiv(n, 512));
    while (n > 1) {
        F r = send(sum);
        int count = ceildiv(n, 512);
        launch("rv_next", {count}, 128, a, b, r, p, Cfg{u32(n)});
        n = ceildiv(n, 2);
        std::swap(a, b);
        if (n > 1)
            sum = aggregate(p, count);
    }
    return scalar<Pair>(a);
}

inline F linearRounds(System &sys, const Data &x, Messages &sc) {
    auto &q = sys.q;
    int n = int(q.size());
    require(n % 2 == 0 && n >= 4 && x.n >= size_t(n), "linear length");
    auto send = [&](Round p) { return sc.submit(p); };
    // Keep the first 3 GiB resident through every round. Stream the
    // remaining tiles via the vacated host coefficients. Each first fold
    // consumes exactly two F values and writes one Pair at the same address.
    Frame frame;
    constexpr int resident = 1 << 26, tile = 1 << 25;
    int keep = std::min(2 * resident, n);
    auto a = upload(q.data(), keep);
    Round sum{};
    F r{};
    {
        Frame temp;
        auto b = upload(x.p, keep);
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < n; i += tile) {
                Frame chunk;
                int s = std::min(tile, n - i), m = ceildiv(s, pass ? 512 : 256);
                auto p = alloc<Round>(m);
                auto u = i < keep ? a + i * sizeof(F) : upload(q.data() + i, s);
                auto v = i < keep ? b + i * sizeof(i32) : upload(x.p + i, s);
                if (pass) {
                    launch("linear_second", {m}, 128, u, v, r, p, s);
                    if (i >= keep)
                        read(q.data() + i, u, s);
                } else
                    launch("linear_first", {m}, 128, u, v, p, s);
                sum = add(sum, aggregate(p, m));
            }
            if (!pass) {
                r = send(sum);
                sum = {};
            }
        }
    }
    n /= 2;
    while (n > resident) {
        r = send(sum);
        sum = {};
        for (int i = 0; i < n; i += tile) {
            Frame chunk;
            int s = std::min(tile, n - i), m = ceildiv(s, 512);
            auto p = alloc<Round>(m), out = alloc<Pair>(ceildiv(s, 2));
            auto input = i < resident ? a + i * sizeof(Pair) : upload(q.data() + 2 * i, 2 * s);
            launch("rv_next", {m}, 128, input, out, r, p, Cfg{u32(s)});
            sum = add(sum, aggregate(p, m));
            if (i / 2 < resident)
                check(cuMemcpyDtoD(a + i / 2 * sizeof(Pair), out, ceildiv(s, 2) * sizeof(Pair)));
            else
                read(q.data() + i, out, 2 * ceildiv(s, 2));
        }
        n = ceildiv(n, 2);
    }
    Weights().swap(q);
    return finish_rounds(a, n, sum, send).x;
}
struct Leaf {
    vector<Pair> lut;
    Leaf(const Shape &, bool) : lut(32 * 256) {}
    void initLut(const vector<Pair> &col) {
        for (int j = 0; j < 32; j++)
            for (int k = 1; k < 256; k++)
                lut[256 * j + k] =
                    lut[256 * j + (k & (k - 1))] + col[j * 8 + std::countr_zero(unsigned(k))];
    }
    Pair sumcheck(const Shape &s, SharedBuf<u32> &v, Messages &sc, F gamma, bool) {
        int n = 1 << s.bits;
        auto send = [&](Round p) { return sc.submit(p); };
        // Keep both passes on the card. At 2^27 rows the pair table
        // uses 6 GiB. Reuse the last GiB for the packed input tile,
        // then for the first folded tile. Padding is (0,-gamma).
        Frame frame;
        int tile = std::min(1 << 25, n);
        auto a = alloc<Pair>(n), table = upload(lut.data(), lut.size());
        auto parts = alloc<Round>(tile / 512);
        Round sum{};
        {
            Frame temp;
            auto bits = alloc<u32>(size_t(tile) * 8);
            for (int i = 0; i < n; i += tile) {
                int rows = std::min(tile, std::max(s.m - i, 0));
                if (rows)
                    upload_columns(bits, v, i / 32, rows / 32);
                auto dest = a + size_t(i) * sizeof(Pair);
                launch("row_pairs", {tile / 128}, 128, bits, table, dest, gamma, rows);
                launch("leaf_reduce", {tile / 1024}, 128, dest, parts, Cfg{u32(tile / 2)});
                sum = add(sum, aggregate(parts, tile / 1024));
            }
        }
        auto r = send(sum);
        sum = {};
        {
            Frame temp;
            auto b = alloc<Pair>(tile / 2);
            for (int i = 0; i < n; i += tile) {
                launch("rv_next", {tile / 512}, 128, a + size_t(i) * sizeof(Pair), b, r, parts,
                       Cfg{u32(tile)});
                sum = add(sum, aggregate(parts, tile / 512));
                check(cuMemcpyDtoD(a + size_t(i / 2) * sizeof(Pair), b, size_t(tile / 2) * sizeof(Pair)));
            }
        }
        // Reuse the empty upper half for subsequent folds.
        return finish_rounds(a, n / 2, sum, send, a + size_t(n / 2) * sizeof(Pair));
    }
};

inline void reset_bits(const SharedBuf<u32> &w, const Fold &beta, Section z, Data &x) {
    Frame frame;
    int n = z.n / 64;
    require(n % 128 == 0 && w.n == size_t(n) * 512, "binary reset pitch");
    // Transpose W to one 16,384-bit row per input ring. Each challenge
    // rotation has a positive and negative plane for magnitudes 1 and 2.
    vector<u64> planes(256 * 256);
    for (int i = 0; i < 256; i++)
        for (int k = 0; k < D; k++)
            for (int j = 0; j < D; j++) {
                int v = beta.c[i * D + ((k - j) & 63)];
                if (j > k)
                    v = -v;
                if (v)
                    planes[((std::abs(v) - 1) * 128 + 2 * k + (v < 0)) * 256 + i] |= 1ULL << j;
            }
    auto rows = alloc<u32>(w.n);
    {
        Frame temp;
        launch("transpose_bits", {n / 32, 8}, 256, upload(w.p, w.n), rows, n);
    }
    auto dots = alloc<int>(size_t(n) * 128), p = alloc<int>(z.n);
    launch("reset_bin", {n / 128, 2}, 128, rows, upload(planes.data(), planes.size()), dots);
    launch("reset_combine", {z.n / 256}, 256, dots, p);
    read(x.p + z.off, p, z.n);
}
inline void reset_digits(const Data &x, const Fold &c, Section z, Data &out) {
    Frame frame;
    auto a = upload(x.p, x.n), b = upload(c.c.p, c.c.n), p = alloc<int>(z.len());
    for (int i = 0; i < z.n; i += 16384)
        launch("reset_x", {std::min(16384, z.n - i) / 128}, 128, a, b, p, z.n, int(c.f.size()), z.d, i);
    read(out.p + z.off, p, z.len());
}

inline void fraction_tree(vector<Pair> &tree, int size) {
    Frame frame;
    auto a = upload(tree.data(), tree.size());
    for (int m = size / 2; m; m /= 2)
        launch("rv_fraction", {ceildiv(m, 128)}, 128, a, Cfg{u32(m)});
    read(tree.data(), a, size);
}
inline Pair fraction_round(const vector<Pair> &v, const Weights &weights, F rho) {
    int n = int(weights.size());
    Frame frame;
    Pair sum{};
    vector<Pair> tmp(ceildiv(n, 128) * 4);
    auto a = alloc<Pair>(tmp.size());
    launch("slope", {ceildiv(n, 128)}, 128, upload(v.data(), 4 * n), upload(weights.data(), n), a, rho, n);
    read(tmp.data(), a, tmp.size());
    for (auto p : tmp)
        sum = sum + p;
    return sum;
}
inline void fraction_fold(vector<Pair> &v, int n, F r) {
    Frame frame;
    auto b = alloc<Pair>(2 * n);
    launch("fold_pairs", {ceildiv(2 * n, 128)}, 128, upload(v.data(), 4 * n), b, r, n);
    read(v.data(), b, 2 * n);
}
