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

inline Round pair_sum(Ptr data, int n, Ptr parts) {
    int blocks = ceildiv(n, 1024);
    launch("leaf_reduce", {blocks}, 128, data, parts, Cfg{u32(n / 2)});
    return aggregate(parts, blocks);
}

// Take the sum over the image index before folding the low coordinates.
// Every image receives its own block challenge. At round 16 the
// original pages rejoin the dense tail in their original order.
inline F image_rounds(System &sys, const Data &x, Messages &sc) {
    Frame frame;
    auto &f = sys.images;
    f.validate();
    constexpr int page = ImageTerms::page, width = ImageTerms::terms * page;
    constexpr int slice = ImageTerms::aux_slice, aux = 2 * ImageTerms::aux_stride;
    int blocks = int(f.block_scale.size()), aux_len = blocks * aux;
    int n = int(sys.q.size()) + f.rows, m = width + aux;
    require(n % 4 == 0 && x.n >= size_t(n + f.skip), "native tail extent");
    auto block_weights = upload(f.block_scale.data(), f.block_scale.size());
    auto images = SlotBuffers::digits(x, 0, f.skip);
    auto u = alloc<Pair>(m), v = alloc<Pair>(m / 2);
    auto parts = alloc<Round>(ceildiv(std::max(n, m), 256));
    {
        Frame temp;
        launch("fold_images", {int(f.right.size() / 256)}, 256, images, block_weights,
               upload(f.right.data(), f.right.size()), u, blocks);
        auto lift = SlotBuffers::digits(x, f.skip + f.aux_start, aux_len);
        launch("fold_aux", {aux / 256}, 256, lift, block_weights, upload(f.aux.data(), aux),
               u + width * sizeof(Pair), blocks);
    }
    // After the first interpolation the dense buffer holds n/2 Pairs.
    // The two residual tables and all images fit in the 10 GiB device.
    auto a = f.coefficients;
    // Leave the auxiliary witnesses in place, but zero their dense
    // coefficients until restore_aux. Other equations are disjoint.
    dev::write(a, sys.q.data(), f.aux_start);
    check(cuMemsetD8(a + f.aux_start * sizeof(F), 0, aux_len * sizeof(F)));
    int end = f.aux_start + aux_len;
    dev::write(a + end * sizeof(F), sys.q.data() + end, sys.q.size() - end);
    Weights().swap(sys.q);
    auto b = alloc<Pair>(n / 4);
    auto next = [&](Ptr &src, Ptr &dst, int &len, F r) {
        int count = ceildiv(len, 512);
        launch("rv_next", {count}, 128, src, dst, r, parts, Cfg{u32(len)});
        len = ceildiv(len, 2);
        std::swap(src, dst);
        return aggregate(parts, count);
    };
    Round sum;
    {
        Frame temp;
        auto tail = SlotBuffers::digits(x, f.skip, n);
        int count = ceildiv(n, 256);
        launch("linear_first", {count}, 128, a, tail, parts, n);
        sum = aggregate(parts, count);
        auto r = sc.submit(add(sum, pair_sum(u, m, parts)));
        count = ceildiv(n, 512);
        launch("linear_second", {count}, 128, a, tail, r, parts, n);
        n /= 2;
        sum = aggregate(parts, count);
        sum = add(sum, next(u, v, m, r));
    }
    while (m > ImageTerms::terms) {
        F r = sc.submit(sum);
        sum = next(a, b, n, r);
        Round metadata = next(u, v, m, r);
        if (m == (width + aux) / slice) {
            // The start and end are even at this boundary, so no
            // product straddles the restored range in the next round.
            m = width / slice;
            auto dst = a + f.aux_start / slice * sizeof(Pair);
            launch("restore_aux", {ceildiv(aux_len / slice, 256)}, 256, dst,
                   u + m * sizeof(Pair), block_weights, blocks);
            metadata = add(pair_sum(u, m, parts), pair_sum(dst, aux_len / slice, parts));
        }
        sum = add(sum, metadata);
    }
    // The last within-page interpolation changes the position of the
    // boundary. Recompute its round polynomial after restoring the pages.
    auto within = build_eq_fp3(sc.r);
    require(within.size() == page, "image fold dimension");
    auto table = alloc<Pair>(f.count() + n + 1);
    launch("evaluate_pages", {f.count()}, 256, images, upload(within.data(), page),
           block_weights, u, table);
    check(cuMemcpyDtoD(table + f.count() * sizeof(Pair), a, n * sizeof(Pair)));
    n += f.count();
    if (n & 1) {
        check(cuMemsetD8(table + n * sizeof(Pair), 0, sizeof(Pair)));
        ++n;
    }
    auto send = [&](Round p) { return sc.submit(p); };
    return finish_rounds(table, n, pair_sum(table, n, parts), send).x;
}

inline F linearRounds(System &sys, const Data &x, Messages &sc) {
    if (sys.images.rows)
        return image_rounds(sys, x, sc);
    auto &q = sys.q;
    int n = int(q.size()) + sys.images.skip;
    require(n % 2 == 0 && n >= 4 && x.n >= size_t(n), "linear length");
    Frame frame;
    auto a = sys.images.transposed() ? sys.images.coefficients : alloc<F>(n);
    dev::write(a + sys.images.skip * sizeof(F), q.data(), q.size());
    auto b = SlotBuffers::digits(x, 0, n);
    Weights().swap(q);
    auto parts = alloc<Round>(ceildiv(n, 256));
    launch("linear_first", {ceildiv(n, 256)}, 128, a, b, parts, n);
    auto r = sc.submit(aggregate(parts, ceildiv(n, 256)));
    launch("linear_second", {ceildiv(n, 512)}, 128, a, b, r, parts, n);
    auto send = [&](Round p) { return sc.submit(p); };
    return finish_rounds(a, n / 2, aggregate(parts, ceildiv(n, 512)), send).x;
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
        // Keep the full pair table when it fits. On the larger slot,
        // retain 32 bytes of packed V per row during round zero instead.
        // Its first interpolation writes 24 bytes per original row in
        // ascending tile order, so it cannot overwrite a future input.
        Frame frame;
        constexpr int tile = SlotBuffers::pair_tile;
        auto &buf = *SlotBuffers::active;
        auto a = buf.pairs, table = upload(lut.data(), lut.size());
        require(a && n % tile == 0 && v.n == size_t(s.m) * 8, "resident Gram tiles");
        auto parts = alloc<Round>(tile / 512);
        Round sum{};
        {
            Frame temp;
            bool compact = buf.compact_pairs;
            auto scratch = alloc<Pair>(compact ? tile : 2 * tile / 3 + 1);
            auto unpack = [&](int i) {
                int rows = std::clamp(s.m - i, 0, tile);
                auto src = a + size_t(i) * buf.pair_stride();
                if (!compact && rows)
                    check(cuMemcpyDtoD(scratch, src, size_t(rows) * 32));
                auto dst = compact ? scratch : src;
                launch("row_pairs", {tile / 128}, 128, compact ? src : scratch, table, dst, gamma, rows);
                return dst;
            };
            for (int i = 0; i < n; i += tile) {
                launch("leaf_reduce", {tile / 1024}, 128, unpack(i), parts, Cfg{u32(tile / 2)});
                sum = add(sum, aggregate(parts, tile / 1024));
            }
            if (compact) {
                auto r = send(sum);
                sum = {};
                for (int i = 0; i < n; i += tile) {
                    launch("rv_next", {tile / 512}, 128, unpack(i), a + size_t(i / 2) * sizeof(Pair),
                           r, parts, Cfg{u32(tile)});
                    sum = add(sum, aggregate(parts, tile / 512));
                }
                n /= 2;
            }
            auto r = send(sum);
            sum = {};
            for (int i = 0; i < n; i += tile) {
                launch("rv_next", {tile / 512}, 128, a + size_t(i) * sizeof(Pair), scratch, r, parts,
                       Cfg{u32(tile)});
                sum = add(sum, aggregate(parts, tile / 512));
                check(cuMemcpyDtoD(a + size_t(i / 2) * sizeof(Pair), scratch, size_t(tile / 2) * sizeof(Pair)));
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
    // Transpose one strip at a time, keeping room for the resident
    // native witness even when the input has over a million rings.
    constexpr int tile = 1 << 18;
    auto bits = SlotBuffers::columns(w), table = upload(planes.data(), planes.size());
    auto rows = alloc<u64>(tile * 256), dots = alloc<int>(tile * 128);
    for (int first = 0; first < n; first += tile) {
        int count = std::min(tile, n - first);
        auto dst = SlotBuffers::digits(x, z.off + first * D, count * D);
        launch("transpose_bits", {count / 32, 8}, 256, bits + first * sizeof(u64), rows, n);
        launch("reset_bin", {count / 128, 2}, 128, rows, table, dots);
        launch("reset_combine", {count * D / 256}, 256, dots, dst);
    }
}
inline void reset_digits(const Data &x, const Fold &c, Section z, Data &out) {
    Frame frame;
    auto a = SlotBuffers::digits(x, 0, x.n), b = upload(c.c.p, c.c.n), p = alloc<int>(z.len());
    int cols = int(c.f.size()), parts = ceildiv(cols, 64);
    require(z.n % 4096 == 0 && x.n == size_t(cols) * z.n, "short fold extent");
    auto rotations = alloc<u64>(cols * 512), partial = alloc<i64>(parts * z.n);
    launch("pack_rotations", {cols * 2}, 256, b, rotations);
    launch("fold_columns", {z.n / 4096, parts}, 128, a, rotations, partial, z.n, cols);
    launch("fold_digits", {z.n / 256}, 256, partial, p, z.n, parts, z.d);
    if (getenv("SLOT_SELF_CHECK")) {
        auto reference = alloc<int>(z.len());
        launch("reset_x", {z.n / 128}, 128, a, b, reference, z.n, cols, z.d, 0);
        vector<int> expected(z.len()), actual(z.len());
        read(expected.data(), reference, z.len());
        read(actual.data(), p, z.len());
        require(expected == actual, "short fold parity");
    }
    if (auto dst = SlotBuffers::resident(out, z.off, z.len()))
        check(cuMemcpyDtoD(dst, p, z.len() * sizeof(i32)));
    else
        read(out.p + z.off, p, z.len());
}

// Keep each layer and both interpolation buffers resident. The parent
// table is never overwritten while its children are being opened.
struct FractionTree {
    Frame frame;
    int size;
    Ptr nodes, src, dst, work, eq, next_eq;
    // Once a layer of 2m children is active, the preceding 2m nodes
    // will never be read again. Use that space for the first fold.
    explicit FractionTree(int size) : size(size), nodes(alloc<Pair>(2 * size)), work(nodes) {}
    Ptr leaves(int offset = 0) const { return nodes + (size + offset) * sizeof(Pair); }
    Pair root() const {
        for (int m = size / 2; m; m /= 2)
            launch("rv_fraction", {ceildiv(m, 128)}, 128, nodes, Cfg{u32(m)});
        return scalar<Pair>(nodes + sizeof(Pair));
    }
    void begin(int m) {
        src = nodes + 2 * m * sizeof(Pair);
        dst = work;
    }
    array<Pair, 2> children() const { return scalar<array<Pair, 2>>(src); }

    // Pass only the sampled point as kernel parameters. Build the low and
    // high equality factors on device, then take their tensor product.
    static Ptr equality(span<const F> point) {
        array<F, 30> coords{};
        require(point.size() <= coords.size(), "equality dimension");
        std::copy(point.begin(), point.end(), coords.begin());
        int bits = int(point.size()), n = 1 << bits;
        auto out = alloc<F>(n);
        if (bits <= 8) {
            launch("equality_factors", {1}, 256, out, coords, bits, bits);
        } else {
            int split = bits / 2, low = 1 << split, high = n / low;
            auto factors = alloc<F>(low + high);
            launch("equality_factors", {ceildiv(low + high, 128)}, 128, factors, coords, bits, split);
            launch("rv_equal", {ceildiv(n, 128)}, 128, factors, factors + low * sizeof(F), out,
                   Cfg{u32(n), u32(low)});
        }
        return out;
    }
    template <class Message>
    static Message sum(Ptr p, int count) {
        constexpr int fields = sizeof(Message) / sizeof(F);
        while (count > 1) {
            int m = std::min(256, ceildiv(count, 128));
            auto out = alloc<Message>(m);
            launch("fraction_sum", {m, fields}, 128, p, out, count, fields);
            count = m;
            p = out;
        }
        return scalar<Message>(p);
    }
    Pair round(int n, span<const F> point, F rho) const {
        Frame temp;
        int groups = ceildiv(n, 128);
        auto parts = alloc<Pair>(groups * 4);
        launch("slope", {groups}, 128, src, equality(point), parts, rho, n);
        return sum<Pair>(parts, groups * 4);
    }
    void fold(int n, F r) {
        launch("fold_pairs", {ceildiv(2 * n, 128)}, 128, src, dst, r, n);
        std::swap(src, dst);
    }
    using Cubic = array<F, 4>;
    Cubic cubic(int n, F rho) const {
        Frame temp;
        int groups = ceildiv(n, 128);
        auto parts = alloc<Cubic>(groups * 4);
        launch("fraction_cubic", {groups}, 128, src, eq, parts, rho, n);
        return sum<Cubic>(parts, groups * 4);
    }
    void fold_private(int n, F r) {
        launch("rv_gkr_fold", {ceildiv(n, 128)}, 128, src, eq, dst, next_eq, r, Cfg{u32(n)});
        std::swap(src, dst);
        std::swap(eq, next_eq);
    }
};
