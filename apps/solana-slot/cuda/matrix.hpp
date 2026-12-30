#pragma once
// Included inside paired after Matrix and bitTables.
using dev::Ptr, dev::Frame, dev::launch, dev::upload, dev::alloc, dev::read, dev::check;
inline void digits(Data &dst, int off, span<const u64> src, int planes = limbs) {
    require(off + src.size() * planes <= dst.n && src.size() % D == 0, "digit shape");
    par_for(src.size() / D, [&](int r) {
        for (int k = 0; k < D; k++) {
            i64 v = i64(src[r * D + k]);
            if (v > i64(P / 2))
                v -= P;
            for (int p = 0; p < planes; p++) {
                i16 a = i16(v);
                dst[off + (r * planes + p) * D + k] = a;
                v = (v - a) >> 16;
            }
            SPLIFF_CHECK(!v);
        }
    });
}

inline Values matrix(Ptr a, int n, int h, Ptr input, int cols, int pitch, int start) {
    int slice = pitch || h == 3 ? 3 : h == 1 ? 1 : 10;
    int parts = std::min(256, ceildiv(n, 4));
    parts = std::min(parts, std::max(1, 131072 / (cols * h)));
    if (pitch)
        parts = std::min(1024, ceildiv(n, 4));
    auto tw = upload(twiddles().data(), 32);
    Ptr lut = pitch ? upload(bitTables().p, bitTables().n) : 0;
    auto tmp = alloc<Ring>(size_t(parts) * cols * h);
    auto dst = alloc<Poly>(cols * h);
    const char *fn = pitch ? "mat_bits" : h == 3 ? "mat_short" : h == 1 ? "mat_one" : "mat_wide";
    launch(fn, {cols, parts, ceildiv(h, slice)}, 128, input, a, tw, lut, tmp, n, pitch, start, h);
    launch("mat_finish", {ceildiv(cols * h, 4)}, 128, tmp, tw, dst, parts, cols * h);
    Values v(size_t(cols) * h * D);
    read(v.data(), dst, v.size());
    return v;
}
// Scope device views to one proof. The ordered image prefix is produced
// directly on the GPU. No host consumer needs its digits. Keep W for
// commitments and projection, then for the packed reads and reset. Release
// its storage during the large Boolean sumcheck and the native rounds.
struct SlotBuffers {
    static inline thread_local SlotBuffers *active = nullptr;
    Frame lifetime;
    const i32 *host;
    size_t length, capacity = 0, reset_start = 0;
    Ptr images, bits{}, pairs{};
    static constexpr int pair_tile = 1 << 23;
    const SharedBuf<u32> &w;
    std::optional<Frame> packed;
    SlotBuffers(Data &x, int prefix, const SharedBuf<u32> &w)
        : host(x.p), length(prefix), images(alloc<i32>(prefix)), w(w) {
        require(!active && length <= x.n, "native device prefix");
        load();
        active = this;
    }
    ~SlotBuffers() { active = nullptr; }
    void load() {
        require(!packed, "packed columns already resident");
        packed.emplace();
        bits = upload(w.p, w.n);
    }
    // The Boolean pair table has been released. Extend the prefix in
    // place through the last (possibly short) R36 block. The binary
    // reset writes Z here and the lift reads it without a host copy.
    void reserve_tail(const Data &x, int offset, int padded) {
        require(!packed && x.p == host && size_t(offset) > length, "native tail lifetime");
        reset_start = offset;
        capacity = std::max(x.n, size_t(offset) + padded);
        auto tail = alloc<i32>(capacity - length);
        require(tail == images + length * sizeof(i32), "native tail alignment");
        check(cuMemsetD32(tail, 0, capacity - length));
    }
    void finish_tail() {
        require(length < reset_start && reset_start < capacity, "native tail extent");
        dev::write(images + length * sizeof(i32), host + length, reset_start - length);
        reset_start = 0;
    }
    void reserve_pairs(int n) {
        require(!packed && n % pair_tile == 0, "Boolean tile lifetime");
        packed.emplace();
        pairs = alloc<Pair>(n);
    }
    void release() {
        bits = pairs = 0;
        packed.reset();
    }
    static Ptr columns(const SharedBuf<u32> &src) {
        return active && active->bits && &active->w == &src ? active->bits : upload(src.p, src.n);
    }
    static Ptr digits(const Data &x, size_t start, size_t count) {
        // While the third phase is committing the evaluation columns,
        // only the image prefix and the reset destination are resident.
        if (active && x.p == active->host && active->capacity && start >= active->reset_start) {
            require(start + count <= active->capacity, "resident digit range");
            return active->images + start * sizeof(i32);
        }
        if (!active || x.p != active->host || start >= active->length)
            return upload(x.p + start, count);
        if (start + count <= active->length)
            return active->images + start * sizeof(i32);
        // A batch may straddle the last image and the first dense page.
        auto out = alloc<i32>(count);
        size_t n = active->length - start;
        check(cuMemcpyDtoD(out, active->images + start * sizeof(i32), n * sizeof(i32)));
        dev::write(out + n * sizeof(i32), x.p + active->length, count - n);
        return out;
    }
};
inline Values commit(const Matrix &key, const Data &data, int off = 0, int cols = 1) {
    Frame frame;
    size_t n = size_t(cols) * key.n * D;
    require(off + n <= data.n, "native commitment length");
    return matrix(upload(key.a.p, key.a.n), key.n, key.h, SlotBuffers::digits(data, off, n), cols, 0, 0);
}
inline Ptr row_chunk(const Weights &row, int start, int count) {
    return upload(row.data() + start, count);
}
template <class Row> Ptr row_chunk(const Row &row, int start, int count) {
    return row.chunk(start, count);
}
template <class Row> Values bit_matrix(const Row &row, const SharedBuf<u32> &w, int off) {
    Frame frame;
    int n = int(row.size()) / D;
    require(off % D == 0 && row.size() == size_t(n) * D, "evaluation range");
    auto a = alloc<Ring>(3 * n), tw = upload(twiddles().data(), 32);
    constexpr int tile = 65536;
    for (int i = 0; i < n; i += tile) {
        Frame temp;
        int count = std::min(tile, n - i);
        launch("row_spectra", {ceildiv(count, 4)}, 128, row_chunk(row, i * D, count * D),
               tw, a, n, i, count);
    }
    require(off >= 0 && size_t(off / D + n) * 512 <= w.n, "packed read extent");
    return matrix(a, n, 3, SlotBuffers::columns(w), 256, int(w.n / 512), off / D);
}
inline void compute_gram(const SharedBuf<u32> &v, int rows, int k, SharedBuf<u32> &g, bool) {
    require(k == 256 && rows % 512 == 0 && g.n == 65536, "Gram shape");
    auto slot = SlotBuffers::active;
    if (slot)
        slot->reserve_pairs(1 << lg(rows));
    Frame frame;
    auto y = alloc<u32>(g.n);
    check(cuMemsetD32(y, 0, g.n));
    if (slot) {
        // Each packed V tile fits in its future pair tile. The Gram
        // matrix and Boolean sumcheck share one upload across PCIe.
        for (int i = 0; i < rows; i += SlotBuffers::pair_tile) {
            int count = std::min(SlotBuffers::pair_tile, rows - i);
            Ptr tile = slot->pairs + size_t(i) * sizeof(Pair);
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_HOST;
            copy.srcHost = v.p + i / 32;
            copy.srcPitch = rows / 8;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = tile;
            copy.dstPitch = copy.WidthInBytes = count / 8;
            copy.Height = k;
            check(cuMemcpy2DUnaligned(&copy));
            launch("tensorGram", {2, 2, std::min(256, count / 512)}, 128, tile, y, count / 32, k);
        }
    } else {
        launch("tensorGram", {2, 2, 256}, 128, upload(v.p, v.n), y, rows / 32, k);
    }
    launch("symmetrize", {512}, 128, y, k);
    read(g.p, y, g.n);
}

inline Values project(const SharedBuf<u32> &w, Projection &projection) {
    Frame frame;
    int n = projection.n;
    require(n % 1024 == 0 && w.n == size_t(n) * 512, "Bin1 pitch");
    auto src = SlotBuffers::columns(w), raw = upload(projection.raw.p, projection.raw.n);
    constexpr int batch = 32;
    auto planes = alloc<u64>(size_t(batch) * 512 * 1024);
    auto out = alloc<int>(256 * 256);
    check(cuMemsetD32(out, 0, 65536));
    for (int first = 0; first < n / 1024; first += batch) {
        int count = std::min(batch, n / 1024 - first);
        launch("rotate_bin", {2048, count}, 128, raw, planes, n, first * 1024);
        launch("project_bin", {2, 4, count}, 128, src, planes, out, n * 2, first * 2048);
    }
    vector<i32> sums(65536);
    read(sums.data(), out, sums.size());
    Values v(65536);
    for (int j = 0; j < 65536; j++)
        v[j] = fp61_from_signed(sums[j]);
    return v;
}

template <class Key>
inline void image36(const Key &key, const SharedBuf<u32> &w, int n, int blocks, i32 *dest) {
    Frame frame;
    constexpr int batch = 64, parts = 4, count = 20 * 256 * 64;
    static_assert(u64(P_B4[0]) * P_B4[1] > u64(2048) * 64 * ((1ULL << 36) - 303));
    auto bits = SlotBuffers::columns(w), a = upload(key.freq.p, key.freq.n);
    auto lut = upload(key.lut.p, key.lut.n), inv = upload(key.inverse.p, key.inverse.n);
    auto packed = alloc<u64>(2 * 64 * 3 * 64 * 4 * 32);
    launch("pack36", {64 * 3 * 64 * 32 / 256, 2}, 256, a, packed);
    array<Shoup31, 512> roots{};
    for (int h = 0; h < 2; ++h) {
        NTT256 ntt(P_B4[h]);
        std::copy_n(ntt.z, 256, roots.data() + 256 * h);
    }
    auto tw = upload(roots.data(), roots.size());
    auto partial = alloc<u32>(2 * batch * parts * count);
    auto crt = alloc<u32>(2 * batch * count);
    auto view = SlotBuffers::active;
    require(!view || (view->host == dest && view->length == size_t(blocks) * 2 * count),
            "R36 device image dimensions");
    auto temp = view ? 0 : alloc<int>(2 * batch * count);
    auto scale = mod_pow31(P_B4[0] % P_B4[1], P_B4[1] - 2, P_B4[1]);
    for (int j = 0; j < blocks; j += batch) {
        int len = std::min(batch, blocks - j);
        launch("tensor36", {len * 16, 16, parts}, 512, bits, packed, lut, tw, partial, n, j);
        launch("inverse36", {len * count * 2 / 256}, 256, partial, inv, crt, parts);
        size_t offset = size_t(j) * 2 * count;
        auto out = view ? view->images + offset * sizeof(int) : temp;
        launch("digits36", {len * count / 256}, 256, crt, out, scale);
        if (!view) {
            // The backend check also compares all columns of a dense input
            // and a short last block against the scalar product.
            size_t words = size_t(len) * 2 * count;
            read(dest + offset, out, words);
            launch("block36", {len * 32, 2 * parts}, 128, bits, a, lut, partial, n, j);
            launch("inverse36", {len * count * 2 / 256}, 256, partial, inv, crt, parts);
            launch("digits36", {len * count / 256}, 256, crt, out, scale);
            vector<i32> ref(words);
            read(ref.data(), out, words);
            require(std::equal(ref.begin(), ref.end(), dest + offset), "tensor R36 parity");
        }
    }
}

// Only the leading array of whole R36 images has this factorization.
// The rest of the linear form keeps its native, dense coordinates.
struct ImageTerms {
    static constexpr int page = 131072, pages = 5, terms = pages;
    int skip = 0, rows = 0, base = 0;
    Ptr coefficients = 0;
    ImageTerms(int n, int prefix, int height) : skip(prefix), rows(height), base(n - height) {
        if (skip && !rows) {
            require(skip < n, "image transpose extent");
            coefficients = alloc<F>(n);
        } else if (skip) {
            require(base > skip && rows > 0, "native coefficient dimensions");
            coefficients = alloc<F>(n - skip);
            check(cuMemsetD8(z(base), 0, size_t(rows) * sizeof(F)));
        }
    }
    bool transposed() const { return skip && !rows; }
    void layer(span<const F> row, span<const F> pages) const {
        require(transposed() && row.size() == page && pages.size() * page >= size_t(skip),
                "layer transpose dimensions");
        Frame frame;
        launch("layer_weights", {ceildiv(skip, 256)}, 256, coefficients, upload(row.data(), row.size()),
               upload(pages.data(), pages.size()), skip);
    }
    void transpose(span<const Ring> fold, span<const FR> mask) const {
        require(transposed() && mask.size() == 20 && fold.size() * 20 * D * limbs == size_t(skip),
                "image transpose dimensions");
        Frame frame;
        int rings = skip / (D * limbs);
        launch("image_transpose", {ceildiv(rings, 4)}, 128, coefficients, upload(fold.data(), fold.size()),
               upload(mask.data(), mask.size()), upload(twiddles().data(), 32), rings);
    }
    Ptr z(int start) const {
        require(coefficients && start >= base && start < base + rows, "witness coefficient offset");
        return coefficients + size_t(start - skip) * sizeof(F);
    }
    template <class Row> void adjoint(int off, const Row &row, const array<FR, 3> &masks) const {
        require(row.size() % D == 0 && off + row.size() <= size_t(base + rows), "adjoint extent");
        Frame frame;
        auto roots = upload(twiddles().data(), 32), eta = upload(masks.data(), masks.size());
        constexpr int tile = 1 << 22;
        for (int i = 0; i < int(row.size()); i += tile) {
            Frame temp;
            int count = std::min(tile, int(row.size()) - i);
            launch("row_adjoint", {ceildiv(count, 256)}, 128, row_chunk(row, i, count),
                   roots, z(off + i), eta, count / D);
        }
    }
    void project(const Projection &a, span<const FR> y) const {
        Frame frame;
        require(a.n * D == rows && y.size() == 4, "projection adjoint extent");
        launch("projection_adjoint", {ceildiv(a.n, 4)}, 128, upload(a.raw.p, a.raw.n),
               upload(twiddles().data(), 32), z(base), upload(y.data(), y.size()), a.n);
    }
    void blocks(const Weights &row, const Weights &scale) const {
        Frame frame;
        require(row.size() == page && scale.size() == size_t(ceildiv(rows, page)), "block adjoint extent");
        launch("block_adjoint", {ceildiv(rows, 256)}, 256, upload(row.data(), row.size()),
               upload(scale.data(), scale.size()), z(base), rows);
    }
    Weights right, block_scale;
    int count() const { return skip / page; }
    void validate() const {
        require(skip > 0 && skip % (pages * page) == 0 &&
                    right.size() == pages * page &&
                    block_scale.size() * pages == size_t(count()) && block_scale.size() <= 1024,
                "image factor dimensions");
    }
};
