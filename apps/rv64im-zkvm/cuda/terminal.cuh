// One 512-thread block per (column, output ring). Reduce the 16
// independent warp accumulators, then take a single inverse transform.
FN void rv_ring_sum(Z v, const Z *tw, U *out) {
    __shared__ Z partial[512];
    int t = threadIdx.x;
    partial[t] = v;
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (int i = 32; i < 512; i += 32)
            v = add(v, partial[i + t]);
        v = fft<true>(v, tw, t);
        out[t] = v.x;
        out[t + 32] = v.y;
    }
}

// All columns of one prefix are published together. Keep the unexpanded
// digits for the sumcheck and their two spectra for the response. Only
// rank zero writes these scratch arrays. Each rank consumes its own split.
ENTRY rv_seal(const short *src, const short *pad, const Z *key, const Z *tw,
              short *digits, Z *spectra, U *roots, uint4 cfg) {
    int k = blockIdx.x, col = blockIdx.y, lane = threadIdx.x % 32;
    int index = (cfg.z & 65535) + col, capacity = cfg.z >> 16;
    int height = cfg.w & 65535, rows = cfg.w >> 16;
    Z acc{};
    for (int i = threadIdx.x / 32; i < rows / 64; i += 16) {
        int j = i * 64 + lane, offset = col * capacity + j;
        int d[2];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            int l = j + 32*b;
            d[b] = j >= capacity ? pad[col*(rows-capacity) + l-capacity]
                   : offset < cfg.y ? src[cfg.x + offset + 32*b] : 0;
            if (!k && j < height) digits[index*height + l] = d[b];
        }
        int lo = (signed char)d[0], hi = (signed char)d[1];
        Z a = fft<false>({residue(lo), residue(hi)}, tw, lane);
        Z b = fft<false>({residue((d[0]-lo)/256), residue((d[1]-hi)/256)}, tw, lane);
        int pos = i * 64 + lane;
        if (!k) {
            spectra[index*rows + pos] = a;
            spectra[index*rows + pos + 32] = b;
        }
        acc = add(acc, times(a, key[k*rows + pos]));
        acc = add(acc, times(b, key[k*rows + pos + 32]));
    }
    rv_ring_sum(acc, tw, roots + (col*gridDim.x+k)*64);
}

ENTRY rv_dual(const F *v, const Z *tw, Z *out, uint4 cfg) {
    int j = IDX / 32, lane = IDX % 32;
    if (j >= cfg.x) return;
    auto a = v[j*64+lane], b = v[j*64+lane+32];
    out[IDX] = bar(fft<false>({a.a, b.a}, tw, lane));
    out[IDX + cfg.x*32] = bar(fft<false>({a.b, b.b}, tw, lane));
    out[IDX + cfg.x*64] = bar(fft<false>({a.c, b.c}, tw, lane));
}

// The last three output rings evaluate the mask on the final column.
ENTRY rv_tuckeval(const Z *spectra, const Z *row, const Z *mask, const Z *tw, U *out, uint4 cfg) {
    int k = blockIdx.x % 3, col = blockIdx.x / 3 + cfg.w, lane = threadIdx.x % 32;
    bool last = col == cfg.x;
    int n = last ? cfg.z : cfg.y;
    auto key = (last ? mask : row) + k*n*32;
    auto x = spectra + (last ? col-1 : col)*(cfg.y+cfg.z)*64 + (last ? cfg.y*64 : 0);
    Z acc{};
    for (int i = threadIdx.x / 32; i < n; i += 16) {
        Z hi = x[i*64+lane+32];
        auto v = add(x[i*64+lane], {radix(hi.x, 8), radix(hi.y, 8)});
        acc = add(acc, times(v, key[i*32+lane]));
    }
    rv_ring_sum(acc, tw, out + blockIdx.x*64);
}

// Hash inputs A y, row(y), mask(y) in canonical coefficient order.
ENTRY rv_nonce(const S *y, const Z *key, const Z *row, const Z *mask, const Z *tw,
               U *out, uint4 cfg) {
    int k = blockIdx.x, lane = threadIdx.x % 32;
    bool root = k < cfg.x, tail = k >= cfg.x + 3;
    int n = root ? 2*(cfg.y+cfg.z) : tail ? cfg.z : cfg.y;
    if (!root) {
        key = tail ? mask : row;
        if (tail) y += cfg.y*128;
        k = (k-cfg.x) % 3;
    }
    Z acc{};
    for (int i = threadIdx.x / 32; i < n; i += 16) {
        auto v = y + (root ? 64 : 128)*i + lane;
        S a = v[0], b = v[32];
        if (!root) {
            a += 256*v[64];
            b += 256*v[96];
        }
        auto z = fft<false>({residue(a), residue(b)}, tw, lane);
        acc = add(acc, times(z, key[(k*n+i)*32+lane]));
    }
    rv_ring_sum(acc, tw, out + blockIdx.x*64);
}

// Sum the products in the native ring. The centered inverse is exact
// since at most 80 * 64 terms of magnitude <= 256 contribute to a digit.
ENTRY rv_shift(const Z *spectra, const Z *challenges, const Z *tw, S *out, uint4 cfg) {
    int i = IDX/32, lane = IDX%32;
    if (i >= cfg.y) return;
    Z acc{};
    for (int j=0; j<cfg.x; ++j)
        acc = add(acc, times(spectra[(j*cfg.y+i)*32+lane], challenges[j*32+lane]));
    auto z = fft<true>(acc, tw, lane);
    out[64*i+lane] = z.x > P/2 ? S(z.x-P) : S(z.x);
    out[64*i+lane+32] = z.y > P/2 ? S(z.y-P) : S(z.y);
}
