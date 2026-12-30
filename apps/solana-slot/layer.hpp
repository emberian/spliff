#pragma once

namespace slot::tucked {
#ifdef SPLIFF_ENABLE_METAL
// A page image depends only on its own input column. Bound the temporary
// Metal matrix and the duration of a command buffer on the tall first
// layer. Keep the same column order and signed digit decomposition.
inline void commit_pages(const Matrix &key, const Data &input, int start, int count, Data &out, Section dest) {
    constexpr int batch = 256;
    require(count * key.h * D == dest.n && dest.d == limbs, "native page destination");
    require(size_t(start) + size_t(count) * key.n * D <= input.n, "native page source");
#ifdef SLOT_CUDA
    Frame frame;
    auto a = upload(key.a.p, key.a.n);
#endif
    for (int i = 0; i < count; i += batch) {
        @autoreleasepool {
            int len = std::min(batch, count - i);
#ifdef SLOT_CUDA
            Frame temp;
            auto data = SlotBuffers::digits(input, start + i * key.n * D, size_t(len) * key.n * D);
            auto slot = SlotBuffers::active;
            if (slot && out.p == slot->t_host && dest.off == 0) {
                require(size_t(dest.len()) == slot->t_length, "resident image length");
                auto dst = slot->t + size_t(i) * key.h * D * limbs * sizeof(i32);
                matrix(a, key.n, key.h, data, len, 0, 0, dst);
                continue;
            }
            auto image = matrix(a, key.n, key.h, data, len, 0, 0);
#else
            auto image = commit(key, input, start + i * key.n * D, len);
#endif
            digits(out, dest.off + i * key.h * D * dest.d, image);
        }
    }
}
#endif


// The section fed to a phase can itself be large (in particular the
// ordered C array). Keep a separate image for every page. Only the top
// image is sent to the R36 cap. Each intermediate image is part of x and
// is checked against its own input page in the next native sumcheck.
struct Layer {
    static constexpr int page = page_rings * D;
    Section input, images;
    int count;
    const Matrix &key;

    Layer(Keys &keys, paired::Layout &layout, int start)
        : input{start, layout.size - start, 1}, count(ceildiv(input.n, page)),
          key(keys.get(rank, page_rings)) {
        images = layout.take(count * rank * D);
    }

#ifdef SPLIFF_ENABLE_METAL
    void send(Data &x) const {
        // Pad only the final matrix product, never the next witness.
        // Disjoint output begins immediately after the last live digit.
        int full = input.n / page, tail = input.n % page;
        if (full)
            commit_pages(key, x, input.off, full, x, {images.off, full * rank * D});
        if (!tail)
            return;
        int start = input.off + full * page;
#ifdef SLOT_CUDA
        Frame frame;
        auto data = alloc<i32>(page);
        auto src = SlotBuffers::digits(x, start, tail);
        check(cuMemcpyDtoD(data, src, tail * sizeof(i32)));
        check(cuMemsetD32(data + tail * sizeof(i32), 0, page - tail));
        auto image = matrix(upload(key.a.p, key.a.n), key.n, key.h, data, 1, 0, 0);
#else
        Data data(page, true);
        std::copy_n(x.p + start, tail, data.p);
        std::fill(data.p + tail, data.p + page, 0);
        auto image = commit(key, data);
#endif
        digits(x, images.off + full * rank * D * limbs, image);
    }
#endif

    void bind(System &s) const {
        auto b = s.random(count), y = s.random(rank * D);
        vector<FR> adj(rank);
        for (int k = 0; k < rank; ++k)
            adj[k] = spectra(y.data() + k * D);
        if (auto p = s.point) {
            // Apply A* once, then contract all pages against their own
            // challenge and the multilinear weights at their actual offsets.
            vector<FR> dual(rank);
            Weights right(rank);
            for (int k = 0; k < rank; ++k) {
                dual[k] = p->dual(adj[k]);
                for (int j = 0; j < D; ++j)
                    right[k] = right[k] + p->lo[j] * y[k * D + j];
            }
            auto mix = static_cast<NativePoint *>(p)->pages(input.off / D, 1, count, input.n / D, b);
            Weights terms(page_rings);
            par_for(page_rings, [&](int r) {
                F a{};
                for (int k = 0; k < rank; ++k)
                    a = a + paired::Point::dot(key.at(k, r), dual[k]);
                terms[r] = a * mix[r];
            });
            for (F t : terms)
                p->value = p->value + t;
            for (int i = 0; i < count; ++i)
                for (int k = 0; k < rank; ++k)
                    p->value = p->value - b[i] * right[k] * p->scale(images, i * rank + k);
            return;
        }
        Weights row(page);
        par_for(page_rings, [&](int r) {
            FR acc{};
            for (int k = 0; k < rank; ++k)
                mac(acc, key.at(k, r), adj[k], true);
            decode(acc, row.data() + r * D);
        });
#ifdef SLOT_CUDA
        bool device = s.images.transposed() && !input.off;
        if (device) {
            require(input.n == s.images.skip, "image layer boundary");
            s.images.layer(row, b);
        }
#else
        constexpr bool device = false;
#endif
        par_for(count, [&](int i) {
            if (!device) {
                int n = std::min(page, input.n - i * page);
                F *q = s.q.data() + input.off + i * page;
                for (int j = 0; j < n; ++j)
                    q[j] = q[j] + b[i] * row[j];
            }
            for (int j = 0; j < rank * D; ++j)
                s.add(images, i * rank * D + j, F{} - b[i] * y[j]);
        });
    }
};
} // namespace slot::tucked
