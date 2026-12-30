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

inline Ptr matrix_device(Ptr a, int n, int h, Ptr input, int cols, int pitch, int start) {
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
    return dst;
}
inline Values matrix(Ptr a, int n, int h, Ptr input, int cols, int pitch, int start, Ptr digits = 0) {
    auto dst = matrix_device(a, n, h, input, cols, pitch, start);
    if (digits) {
        int count = cols * h * D;
        launch("image_limbs", {ceildiv(count, 256)}, 256, dst, digits, count);
        return {};
    }
    Values v(size_t(cols) * h * D);
    read(v.data(), dst, v.size());
    return v;
}
// Scope device views to one proof. The ordered image prefix is produced
// directly on the GPU. No host consumer needs its digits. Keep W for
// all reads in this proof at the high end of the arena. Release its space
// before the first native round. Never reuse a private column across jobs.
struct SlotBuffers {
    static inline thread_local SlotBuffers *active = nullptr;
    Frame lifetime;
    const i32 *host;
    size_t length, capacity = 0, reset_start = 0;
    // The first T is both the input of the phase commitment and the
    // prefix of the next reduction. Keep a single device copy of it.
    const i32 *t_host;
    size_t t_length;
    Ptr t, images, bits{}, pairs{};
    static constexpr int pair_tile = 1 << 22;
    const SharedBuf<u32> &w;
    std::optional<Frame> packed;
    size_t limit = dev::device().capacity;
    bool compact_pairs = false;
    SlotBuffers(Data &x, int prefix, const SharedBuf<u32> &w, Data &first, size_t count)
        : host(x.p), length(prefix), t_host(first.p), t_length(first.n), t(alloc<i32>(first.n)),
          images(alloc<i32>(prefix)), w(w) {
        require(count && count <= first.n, "prefix device allocation");
        auto &d = dev::device();
        require(!active && length <= x.n && w.byte_size() <= limit - d.pos, "native device prefix");
        auto end = (limit - w.byte_size()) & ~size_t(255);
        bits = d.pool + end;
        d.capacity = end;
        active = this;
    }
    ~SlotBuffers() {
        cuStreamSynchronize(dev::device().transfer);
        dev::device().capacity = limit;
        active = nullptr;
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
    void finish_tail(size_t first_lift) {
        require(length < first_lift && first_lift < reset_start && reset_start < capacity, "native tail extent");
        dev::write(images + length * sizeof(i32), host + length, first_lift - length);
        reset_start = 0;
    }
    void reserve_pairs(int n) {
        require(!packed && n % pair_tile == 0, "Boolean tile lifetime");
        packed.emplace();
        auto &d = dev::device();
        compact_pairs = n * sizeof(Pair) + (size_t(pair_tile) * 64) > d.capacity - d.pos;
        pairs = compact_pairs ? alloc<u8>(std::max(w.byte_size(), n / 2 * sizeof(Pair)))
                             : alloc<Pair>(n);
    }
    size_t pair_stride() const { return compact_pairs ? 32 : sizeof(Pair); }
    // Overlay V on the pair array. On the larger capture the fraction
    // tree needs the same space, so defer this upload until it is gone.
    const SharedBuf<u32> *prefetched = nullptr;
    bool pending = false;
    void prefetch(const SharedBuf<u32> &v, int rows, size_t scratch, bool defer = false) {
        if (pairs)
            return;
        auto &d = dev::device();
        int n = 1 << lg(rows);
        size_t need = std::max(v.byte_size(), size_t(n / 2) * sizeof(Pair));
        if (need + scratch > d.capacity - d.pos)
            return;
        reserve_pairs(n);
        if (scratch > d.capacity - d.pos) {
            release_pairs();
            return;
        }
        prefetched = &v;
        if (!defer)
            copy_pairs();
    }
    void copy_pairs() {
        require(!pending && prefetched && pairs, "Gram prefetch state");
        auto &v = *prefetched;
        auto &d = dev::device();
        int rows = int(v.n / 8);
        pending = true;
        for (int i = 0; i < rows; i += pair_tile) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_HOST;
            copy.srcHost = v.p + i / 32;
            copy.srcPitch = rows / 8;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = pairs + size_t(i) * pair_stride();
            copy.dstPitch = copy.WidthInBytes = std::min(pair_tile, rows - i) / 8;
            copy.Height = 256;
            check(cuMemcpy2DAsync(&copy, d.transfer));
        }
    }
    // The default stream may consume batch j while the transfer stream
    // fills the following disjoint strips. A wait captures the latest
    // record of the fence, even when the event is reused for batch j+1.
    void copy_strip(int first, int count) {
        auto &d = dev::device();
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = w.p + 2 * first;
        copy.srcPitch = copy.dstPitch = w.byte_size() / 256;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = bits + first * sizeof(u64);
        copy.WidthInBytes = count * sizeof(u64);
        copy.Height = 256;
        require(first >= 0 && count > 0 && size_t(first + count) * 512 <= w.n, "column strip extent");
        check(cuMemcpy2DAsync(&copy, d.transfer));
        check(cuEventRecord(d.uploaded, d.transfer));
        check(cuStreamWaitEvent(nullptr, d.uploaded, 0));
        if (prefetched && size_t(first + count) * 512 == w.n)
            copy_pairs();
    }
    void await_pairs() {
        require(pending && pairs, "missing Gram upload");
        check(cuStreamSynchronize(dev::device().transfer));
        pending = false;
    }
    void release_pairs() {
        pairs = 0;
        packed.reset();
    }
    void release_bits() {
        require(!pairs, "active Boolean tiles");
        bits = 0;
        dev::device().capacity = limit;
    }
    // The recursive witnesses outlive each temporary matrix product.
    // A frame for the whole job owns them until the terminal bridge.
    struct Resident {
        const i32 *host;
        Ptr ptr;
        size_t n;
    };
    vector<Resident> native;
    void reserve_native(const Data &to, const Data *from) {
        Ptr ptr = alloc<i32>(to.n);
        check(cuMemsetD32(ptr, 0, to.n));
        if (from) {
            require(t_host == from->p && t_length == from->n && from->n < to.n, "prefix move");
            check(cuMemcpyDtoD(ptr, t, from->byte_size()));
        }
        native.push_back({to.p, ptr, to.n});
    }
    static Ptr resident(const Data &data, size_t off, size_t count) {
        if (!active)
            return 0;
        require(off + count <= data.n, "resident page extent");
        if (data.p == active->t_host)
            return active->t + off * sizeof(i32);
        for (const auto &v : active->native)
            if (v.host == data.p) {
                require(data.n == v.n, "native witness dimensions");
                return v.ptr + off * sizeof(i32);
            }
        return 0;
    }
    static void publish(const Data &data, int off, int n) {
        if (auto p = resident(data, off, n))
            dev::write(p, data.p + off, n);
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
        if (auto p = resident(x, start, count))
            return p;
        if (!active || x.p != active->host)
            return upload(x.p + start, count);
        size_t available = active->length;
        auto base = active->images;
        if (start >= available)
            return upload(x.p + start, count);
        if (start + count <= available)
            return base + start * sizeof(i32);
        // A batch may straddle the last image and the first dense page.
        auto out = alloc<i32>(count);
        size_t n = available - start;
        check(cuMemcpyDtoD(out, base + start * sizeof(i32), n * sizeof(i32)));
        dev::write(out + n * sizeof(i32), x.p + available, count - n);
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
// Process at most 65,536 live rings per tile. All subtiles contribute
// to one count matrix, then one negacyclic correlation per column.
struct WeightedBits {
    static constexpr int tile = 65536;
    Frame frame;
    int stride;
    Ptr src, bits = alloc<u32>(256 * D * (tile / 32)), planes = alloc<u32>(256 * (tile / 32));
    Ptr dots = alloc<u32>(256 * D * 256), out = alloc<u64>(256 * 3 * D);
    bool used = false;

    explicit WeightedBits(const SharedBuf<u32> &w) : stride(w.n / 512), src(SlotBuffers::columns(w)) {}

    // The memory table interleaves six rings per access. The lookup
    // and affine masks can have a different stride from their W ring.
    void add(Ptr high, span<const F> lo, int off, int count, int step = 1, int scale_step = 1) {
        require(off >= 0 && count > 0 && off % D == 0 && step > 0 && scale_step > 0 &&
                    off / D + (count - 1) * step < stride && lo.size() == D, "weighted bit dimensions");
        Frame temp;
        check(cuMemsetD32(dots, 0, 256 * D * 256));
        for (int i = 0; i < count; i += tile) {
            int n = std::min(tile, count - i), pitch = ceildiv(n, 512) * 16;
            launch("planes", {pitch / 8, 4}, 256, high + i * scale_step * sizeof(F), planes, n, pitch, scale_step);
            launch("bits", {pitch / 8, 256}, 256, src + off / 8 + i * step * sizeof(u64),
                   bits, n, pitch, stride, step);
            launch("count", {128, 2, std::min(16, pitch / 16)}, 128, bits, planes, dots, pitch);
        }
        launch("finish", {256}, D, dots, upload(lo.data(), lo.size()), out, int(used));
        used = true;
    }
    Values result() const {
        Values v(256 * 3 * D);
        if (used)
            read(v.data(), out, v.size());
        return v;
    }
};

inline void compute_gram(const SharedBuf<u32> &v, int rows, int k, SharedBuf<u32> &g, bool) {
    require(k == 256 && rows % 512 == 0 && g.n == 65536, "Gram shape");
    auto slot = SlotBuffers::active;
    if (slot) {
        slot->prefetch(v, rows, 1 << 20);
        slot->await_pairs();
    }
    Frame frame;
    auto y = alloc<u32>(g.n);
    check(cuMemsetD32(y, 0, g.n));
    if (slot) {
        // Each packed V tile fits in its future pair tile. The Gram
        // matrix and Boolean sumcheck share one upload across PCIe.
        for (int i = 0; i < rows; i += SlotBuffers::pair_tile) {
            int count = std::min(SlotBuffers::pair_tile, rows - i);
            Ptr tile = slot->pairs + size_t(i) * slot->pair_stride();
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

#include "direct36.hpp"
template <class Key>
inline void image36(const Key &key, const SharedBuf<u32> &w, int n, int blocks, i32 *dest) {
    Frame frame;
    constexpr int batch = 32, parts = 4, count = 20 * 256 * 64;
    static_assert(u64(P_B4[0]) * P_B4[1] > u64(2048) * 64 * ((1ULL << 36) - 303));
    auto bits = SlotBuffers::columns(w);
    auto view = SlotBuffers::active;
    require(!view || (view->host == dest && view->length == size_t(blocks) * 2 * count),
            "R36 device image dimensions");
    if (view && getenv("SLOT_Q36_DIRECT")) {
        view->copy_strip(0, n);
        return direct36(key, bits, n, blocks, view->images);
    }
    auto a = upload(key.freq.p, key.freq.n);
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
    auto temp = view ? 0 : alloc<int>(2 * batch * count);
    auto scale = mod_pow31(P_B4[0] % P_B4[1], P_B4[1] - 2, P_B4[1]);
    for (int j = 0; j < blocks; j += batch) {
        int len = std::min(batch, blocks - j);
        if (view)
            view->copy_strip(j * 2048, std::min(n - j * 2048, len * 2048));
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
            require(!j && len == blocks, "direct check extent");
            direct36(key, bits, n, blocks, temp);
            read(ref.data(), temp, words);
            require(std::equal(ref.begin(), ref.end(), dest + offset), "five-plane R36 parity");
        }
    }
}

// Only the leading array of whole R36 images has this factorization.
// The rest of the linear form keeps its native, dense coordinates.
struct ImageTerms {
    static constexpr int page = H, pages = 10, terms = pages;
    int skip = 0, rows = 0, base = 0;
    Ptr coefficients = 0;
    ImageTerms(int n, int prefix, int height) : skip(prefix), rows(height), base(n - height) {
        if (skip && !rows) {
            require(skip < n, "image transpose extent");
            // Every layer, its image, and the T/E transposes accumulate
            // here. The host materializes only the short reset suffix.
            coefficients = alloc<F>(n);
            check(cuMemsetD8(coefficients, 0, size_t(skip) * sizeof(F)));
        } else if (skip) {
            require(base > skip && rows > 0, "native coefficient dimensions");
            coefficients = alloc<F>(n - skip);
            check(cuMemsetD8(z(base), 0, size_t(rows) * sizeof(F)));
        }
    }
    bool transposed() const { return skip && !rows; }
    Ptr prefix(int start, int n) const {
        require(transposed() && start >= 0 && n > 0 && n <= skip - start, "native transpose extent");
        return coefficients + size_t(start) * sizeof(F);
    }
    void add(int start, span<const F> row) const {
        Frame frame;
        int n = int(row.size());
        launch("add_weights", {ceildiv(n, 256)}, 256, prefix(start, n), upload(row.data(), n), n);
    }
    void layer(int start, int n, int out, span<const F> row, span<const F> pages, span<const F> y) const {
        require(row.size() == page && pages.size() == size_t(ceildiv(n, page)) && y.size() == 20 * D,
                "layer transpose dimensions");
        Frame frame;
        auto b = upload(pages.data(), pages.size());
        launch("layer_weights", {ceildiv(n, 256)}, 256, prefix(start, n), upload(row.data(), row.size()), b, n);
        int count = int(pages.size() * y.size());
        launch("layer_images", {ceildiv(count, 256)}, 256, prefix(out, count * limbs), b,
               upload(y.data(), y.size()), count);
    }
    void transpose(int start, span<const Ring> fold, span<const FR> mask, span<const F> col = {}) const {
        int rank = int(mask.size()), rings = int(fold.size()) * rank;
        require((rank == 20 && col.empty()) || (rank == 3 && col.size() >= fold.size()),
                "image transpose dimensions");
        Frame frame;
        auto v = col.empty() ? 0 : upload(col.data(), fold.size());
        launch("image_transpose", {ceildiv(rings, 4)}, 128, prefix(start, rings * D * limbs),
               upload(fold.data(), fold.size()), upload(mask.data(), rank),
               upload(twiddles().data(), 32), rings, rank, v);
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
        require(row.size() == 2 * page && scale.size() == size_t(ceildiv(rows, 2 * page)), "block adjoint extent");
        launch("block_adjoint", {ceildiv(rows, 256)}, 256, upload(row.data(), row.size()),
               upload(scale.data(), scale.size()), z(base), rows);
    }
    static constexpr int aux_stride = 2 * 20 * D, aux_slice = 2 * D;
    int aux_start = -1;
    Weights right, block_scale, aux;
    int count() const { return skip / page; }
    void validate() const {
        require(skip > 0 && skip % (pages * page) == 0 &&
                    right.size() == pages * page && aux.size() == 2 * aux_stride &&
                    aux_start >= 0 && aux_start % (2 * aux_slice) == 0 &&
                    aux_start + int(aux.size() * block_scale.size()) <= base - skip &&
                    block_scale.size() * pages == size_t(count()) && block_scale.size() <= 1024,
                "image factor dimensions");
    }
};
