#pragma once
// Included inside spliff. The small cap uses the same K0 slot basis
// as the shared verifier, including for the rank-22 first hop.
inline void cap_roots() {
    CUdeviceptr roots;
    size_t bytes;
    dev::check(cuModuleGetGlobal(&roots, &bytes, dev::device().module, "qRoots"));
    SPLIFF_CHECK(bytes == sizeof(ring36().w_pow));
    dev::write(roots, ring36().w_pow, 16);
}

template <class Matrix>
void cap_image(const Matrix &key, int cols, int rings, int rank, const vector<i64> &words,
               vector<u64> &out) {
    dev::Frame frame;
    SPLIFF_CHECK(rings > 0 && rings <= Matrix::SHARED_BLK_RINGS &&
                 words.size() == size_t(cols) * rings * 64);
    vector<u64> slots(size_t(rings) * rank * 64);
    par_for(rank * rings, [&](int i) { key.expand_poly(i / rings, i % rings, slots.data() + 64 * i); });
    cap_roots();
    auto x = dev::alloc<u64>(words.size());
    dev::launch("capForward", {(cols * rings + 7) / 8}, 256, dev::upload(words.data(), words.size()), x,
                cols * rings);
    int count = cols * rank * 64, chunks = (rings + 31) / 32;
    auto partial = dev::alloc<u64>(count * chunks), dst = dev::alloc<u64>(count);
    dev::launch("capMac", {cols * rank * chunks}, 256, x, dev::upload(slots.data(), slots.size()), partial,
                rings, rank, chunks);
    dev::launch("capSum", {(count + 255) / 256}, 256, partial, dst, chunks, count);
    out.resize(count);
    dev::read(out.data(), dst, count);
}
