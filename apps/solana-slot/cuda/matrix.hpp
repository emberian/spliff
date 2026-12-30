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

inline Values matrix(const Matrix &key, Ptr input, int cols, int pitch, int start) {
    int n = key.n, h = key.h;
    int slice = pitch || h == 3 ? 3 : h == 1 ? 1 : 10;
    int parts = std::min(256, ceildiv(n, 4));
    parts = std::min(parts, std::max(1, 131072 / (cols * h)));
    if (pitch)
        parts = std::min(1024, ceildiv(n, 4));
    auto a = upload(key.a.p, key.a.n);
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
inline Values commit(const Matrix &key, const Data &data, int off = 0, int cols = 1) {
    Frame frame;
    size_t n = size_t(cols) * key.n * D;
    require(off + n <= data.n, "native commitment length");
    return matrix(key, upload(data.p + off, n), cols, 0, 0);
}
inline void upload_columns(Ptr dst, const SharedBuf<u32> &w, int first, int words) {
    require(first >= 0 && words > 0 && size_t(first + words) * 256 <= w.n, "column range");
    CUDA_MEMCPY2D c{};
    c.srcMemoryType = CU_MEMORYTYPE_HOST;
    c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    c.srcHost = w.p + first;
    c.dstDevice = dst;
    c.srcPitch = w.byte_size() / 256;
    c.dstPitch = c.WidthInBytes = size_t(words) * 4;
    c.Height = 256;
    check(cuMemcpy2D(&c));
}
inline Values bit_matrix(const Matrix &key, const SharedBuf<u32> &w, int off) {
    Frame frame;
    require(key.h == 3 && off % 64 == 0, "evaluation range");
    auto p = alloc<u64>(size_t(key.n) * 256);
    upload_columns(p, w, off / 32, key.n * 2);
    return matrix(key, p, 256, key.n, 0);
}

inline void compute_gram(const SharedBuf<u32> &v, int rows, int k, SharedBuf<u32> &g, bool) {
    Frame frame;
    require(k == 256 && rows % 512 == 0 && g.n == 65536, "Gram shape");
    auto bits = upload(v.p, v.n), y = alloc<u32>(g.n);
    check(cuMemsetD32(y, 0, g.n));
    launch("tensorGram", {2, 2, 256}, 128, bits, y, rows / 32, k);
    launch("symmetrize", {512}, 128, y, k);
    read(g.p, y, g.n);
}

inline Values project(const SharedBuf<u32> &w, Projection &projection) {
    Frame frame;
    int n = projection.n;
    require(n % 1024 == 0 && w.n == size_t(n) * 512, "Bin1 pitch");
    auto src = upload(w.p, w.n), raw = upload(projection.raw.p, projection.raw.n);
    constexpr int batch = 32;
    auto planes = alloc<u64>(size_t(batch) * 512 * 1024);
    auto out = alloc<int>(256 * 256);
    check(cuMemsetD32(out, 0, 65536));
    for (int first = 0; first < n / 1024; first += batch) {
        int count = std::min(batch, n / 1024 - first);
        launch("rotate_bin", {2048, count}, 128, raw, planes, n, first * 1024);
        launch("project_bin", {2, 4, count}, 128, src, planes, out, n * 2, first * 2048);
    }
    projection.transform();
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
    auto bits = upload(w.p, w.n), a = upload(key.freq.p, key.freq.n);
    auto lut = upload(key.lut.p, key.lut.n), inv = upload(key.inverse.p, key.inverse.n);
    auto partial = alloc<u32>(2 * batch * parts * count);
    auto crt = alloc<u32>(2 * batch * count), out = alloc<int>(2 * batch * count);
    auto scale = mod_pow31(P_B4[0] % P_B4[1], P_B4[1] - 2, P_B4[1]);
    for (int j = 0; j < blocks; j += batch) {
        int len = std::min(batch, blocks - j);
        launch("block36", {len * 32, 2 * parts}, 128, bits, a, lut, partial, n, j);
        launch("inverse36", {len * count * 2 / 256}, 256, partial, inv, crt, parts);
        launch("digits36", {len * count / 256}, 256, crt, out, scale);
        read(dest + size_t(j) * 2 * count, out, size_t(len) * 2 * count);
    }
}
