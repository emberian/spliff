#pragma once
// Conjugate the row spectra for the forward read. For the adjoint, the
// input spectra themselves multiply the three independent rotation masks.
template <int j> FN Z spectrum(const F *row, const Z *roots, int lane) {
    F a = row[lane], b = row[lane + 32];
    return fft<false>({j == 0 ? a.a : j == 1 ? a.b : a.c, j == 0 ? b.a : j == 1 ? b.b : b.c}, roots, lane);
}
ENTRY row_spectra(const F *row, const Z *roots, Z *key, int n, int first, int count) {
    int i = IDX / 32, lane = IDX % 32;
    if (i >= count)
        return;
    row += i * 64;
    key += (first + i) * 32 + lane;
    key[0] = bar(spectrum<0>(row, roots, lane));
    key[n * 32] = bar(spectrum<1>(row, roots, lane));
    key[n * 64] = bar(spectrum<2>(row, roots, lane));
}
ENTRY row_adjoint(const F *row, const Z *roots, F *dst, const Z *eta, int n) {
    int i = IDX / 32, lane = IDX % 32;
    if (i >= n)
        return;
    row += i * 64;
    Z a = spectrum<0>(row, roots, lane), b = spectrum<1>(row, roots, lane),
      c = spectrum<2>(row, roots, lane);
    Z y[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        auto u = eta + 32 * k + lane;
        y[k] = fft<true>(add(times(a, u[0]), add(times(b, u[96]), times(c, u[192]))), roots, lane);
    }
    dst += i * 64 + lane;
    dst[0] = dst[0] + F{y[0].x, y[1].x, y[2].x};
    dst[32] = dst[32] + F{y[0].y, y[1].y, y[2].y};
}

// The projection has four ternary polynomials per input ring. Decode
// both bit planes directly, without a multi-gigabyte host FFT table.
ENTRY projection_adjoint(const ulonglong2 *bits, const Z *roots, F *dst, const Z *mask, int n) {
    int i = IDX / 32, lane = IDX % 32;
    if (i >= n)
        return;
    Z y[3]{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto b = bits[j * n + i];
        auto coeff = [&](int k) { return residue(S((b.x >> k) & 1) - S((b.y >> k) & 1)); };
        auto v = bar(fft<false>({coeff(lane), coeff(lane + 32)}, roots, lane));
#pragma unroll
        for (int k = 0; k < 3; ++k)
            y[k] = add(y[k], times(v, mask[(j * 3 + k) * 32 + lane]));
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)
        y[k] = fft<true>(y[k], roots, lane);
    dst += i * 64 + lane;
    dst[0] = dst[0] + F{y[0].x, y[1].x, y[2].x};
    dst[32] = dst[32] + F{y[0].y, y[1].y, y[2].y};
}
ENTRY block_adjoint(const F *row, const F *weight, F *dst, int n) {
    if (IDX < n)
        dst[IDX] = dst[IDX] + row[IDX % 131072] * weight[IDX / 131072];
}

// Each tile covers a contiguous section of the affine row. The gate
// and lane factors stay separate until the device consumes the tile.
ENTRY expand_plane(F *out, const F *gate, const F *lane, int width, int first, int n) {
    int i = IDX, j = first + i;
    if (i < n)
        out[i] = out[i] + gate[j / width] * lane[j % width];
}

// A memory group has six rings. One launch contributes one term to
// the same destination ring in every group intersecting this tile.
ENTRY expand_memory(F *out, const F *bits, const F *scale, int stride, int offset, int groups, int n) {
    int g = IDX / 64, j = IDX % 64, i = offset + g * 384 + j;
    if (g < groups && i >= 0 && i < n)
        out[i] = out[i] + bits[j] * scale[g * stride];
}

// A native layer and its children share the same additive coefficient
// buffer. Operations run in transcript order on the default stream.
ENTRY add_weights(F *dst, const F *row, int n) {
    if (IDX < n)
        dst[IDX] = dst[IDX] + row[IDX];
}
ENTRY layer_weights(F *dst, const F *row, const F *page, int count) {
    if (IDX < count)
        dst[IDX] = dst[IDX] + row[IDX % H] * page[IDX / H];
}
FN void subtract_field(F *dst, int i, F value) {
    int pos = (i / 64) * 256 + i % 64;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        dst[pos + 64 * d] = dst[pos + 64 * d] - value;
        value = {radix(value.a, 16), radix(value.b, 16), radix(value.c, 16)};
    }
}
ENTRY layer_images(F *dst, const F *weights, const F *y, int count) {
    constexpr int stride = 20 * 64;
    if (IDX < count)
        subtract_field(dst, IDX, weights[IDX / stride] * y[IDX % stride]);
}

// T uses all twenty commitment rows. E uses three component masks
// and adds its column weight only at rotation zero.
ENTRY image_transpose(F *dst, const Z *fold, const Z *mask, const Z *tw, int rings, int rank, const F *col) {
    int r = IDX / 32, lane = IDX % 32;
    if (r >= rings)
        return;
    Z alpha = bar(fold[(r / rank) * 32 + lane]);
    Z v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k)
        v[k] = fft<true>(times(alpha, mask[(r % rank * 3 + k) * 32 + lane]), tw, lane);
    F low{v[0].x, v[1].x, v[2].x};
    if (col && !lane) {
        F a = col[r / 3];
        if (r % 3)
            a = rotate(a);
        if (r % 3 == 2)
            a = rotate(a);
        low = low - a;
    }
    subtract_field(dst, r * 64 + lane, low);
    subtract_field(dst, r * 64 + lane + 32, {v[0].y, v[1].y, v[2].y});
}

// The identity and aggregate bridge share one high scalar per ring.
// Only the descriptor prefix and the private hash paths are dense.
ENTRY affine_prefix(F *dst, const F *lo, const F *hi, const F *bridge, const int *weight,
                    const F *tail, const F *delta, const F *carry, int first, int n, int height,
                    int suffix, int boundary) {
    int i = first + IDX;
    if (IDX >= n)
        return;
    F v = i < suffix ? dst[IDX] : hi[i / 64] * lo[i % 64];
    if (i < height)
        v = weight[i / H] > 0 ? v + bridge[i % H] : v - bridge[i % H];
    else
        v = v + tail[i - height];
    if (i >= suffix && i < boundary)
        v = v + delta[(i - suffix) % 128];
    if (i >= boundary && i < boundary + 64)
        v = v + carry[i - boundary];
    dst[IDX] = v;
}

// Convert canonical field outputs to exactly four balanced signed
// limbs without taking the ordered prefix back across PCIe.
ENTRY image_limbs(const U *values, int *out, int count) {
    int i = IDX;
    if (i >= count)
        return;
    S x = S(values[i]) - (values[i] > P / 2 ? S(P) : 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = int((x + 32768) & 65535) - 32768;
        out[(i / 64 * 4 + k) * 64 + i % 64] = d;
        x = (x - d) >> 16;
    }
}
