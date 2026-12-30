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
