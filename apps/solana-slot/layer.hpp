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
    for (int i = 0; i < count; i += batch) {
        @autoreleasepool {
            int len = std::min(batch, count - i);
            auto image = commit(key, input, start + i * key.n * D, len);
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
    static constexpr int page = period36 * D;
    Section input, images;
    int count;
    const Matrix &key;

    Layer(Keys &keys, paired::Layout &layout, int start)
        : input{start, layout.size - start, 1}, count(ceildiv(input.n, page)),
          key(keys.get(rank, period36)) {
        layout.take(count * page - input.n, 1);
        images = layout.take(count * rank * D);
    }

#ifdef SPLIFF_ENABLE_METAL
    void send(Data &x) const {
        std::fill(x.p + input.off + input.n, x.p + images.off, 0);
        commit_pages(key, x, input.off, count, x, images);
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
            Weights terms(period36);
            par_for(period36, [&](int r) {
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
        par_for(period36, [&](int r) {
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
