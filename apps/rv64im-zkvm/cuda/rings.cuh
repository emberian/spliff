#pragma once
// The RV wire uses 64-coefficient rings over p61, with 32 conjugate
// pairs. A warp holds one ring. Each block reduces four partial rings.
struct Z {
    U x, y;
};
FN Z add(Z a, Z b) {
    return {canon(a.x + b.x), canon(a.y + b.y)};
}
FN Z bar(Z a) {
    return {a.x, canon(P - a.y)};
}
FN Z sub(Z a, Z b) {
    return {canon(a.x + P - b.x), canon(a.y + P - b.y)};
}
FN Z times(Z a, Z b) {
    return {canon(mul(a.x, b.x) + P - mul(a.y, b.y)), canon(mul(a.x, b.y) + mul(a.y, b.x))};
}
template <bool inverse> FN Z fft(Z x, const Z *tw, int lane) {
#pragma unroll
    for (int j = 0; j < 5; j++) {
        int h = inverse ? 1 << j : 16 >> j;
        Z y{__shfl_xor_sync(~0u, x.x, h), __shfl_xor_sync(~0u, x.y, h)};
        auto root = tw[(16 + lane / 2) / h];
        if (inverse)
            x = (lane & h) ? times(sub(y, x), bar(root)) : add(x, y);
        else {
            auto a = lane & h ? y : x, b = times(lane & h ? x : y, root);
            x = lane & h ? sub(a, b) : add(a, b);
        }
    }
    return inverse ? Z{radix(x.x, 56), radix(x.y, 56)} : x;
}
FN Z unpack(U v, const Z *lut, int lane) {
    U x = 0, y = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        auto a = lut[(j * 256 + int((v >> (8 * j)) & 255)) * 32 + lane];
        x += a.x;
        y += a.y;
    }
    return {norm(x), norm(y)};
}
FN void digits(short *dst, S v, int planes, W *error) {
    for (int j = 0; j < planes; j++) {
        short d = short(v);
        dst[64 * j] = d;
        v = (v - d) >> 16;
    }
    if (v)
        atomicOr(error, 1u);
}
template <int rows, bool packed, bool reset, bool adj>
FN void matrix(const short *x, const Z *key, const Z *lut, const Z *tw, Z *out, uint4 cfg,
               const uint4 *map = nullptr) {
    int t = threadIdx.x, lane = t % 32, col = blockIdx.y + cfg.w, n = cfg.x;
    Z acc[rows] = {};
    for (int i = 4 * blockIdx.x + t / 32; i < n; i += 4 * gridDim.x) {
        Z a;
        if (packed) {
            int j = reset ? i * cfg.y + col
                    : adj ? blockIdx.y * cfg.y + map[cfg.z + i].x
                          : ((col % 256) * cfg.y + col / 256) * 1024 + i;
            U v = reinterpret_cast<const U *>(x)[j];
            if (!v)
                continue;
            a = unpack(v, lut, lane);
        } else {
            int j = reset ? i * cfg.y + col : cfg.z + col * n + i;
            a = fft<false>({residue(x[64 * j + lane]), residue(x[64 * j + lane + 32])}, tw, lane);
        }
#pragma unroll
        for (int k = 0; k < rows; k++) {
            Z b = key[(adj ? k * cfg.w + cfg.z + i : k * n + i) * 32 + lane];
            acc[k] = add(acc[k], times(adj ? bar(b) : b, a));
        }
    }
    __shared__ Z tmp[rows * 128];
    for (int k = 0; k < rows; k++)
        tmp[k * 128 + t] = acc[k];
    __syncthreads();
    for (int j = t; j < rows * 32; j += 128) {
        int k = j / 32 * 128 + lane,
            dst = ((blockIdx.y * rows + j / 32) * gridDim.x + blockIdx.x) * 32 + lane;
        Z a = add(add(tmp[k], tmp[k + 32]), add(tmp[k + 64], tmp[k + 96]));
        out[dst] = adj && cfg.z ? add(out[dst], a) : a;
    }
}
#define MATRIX(name, r, b, c, d)                                                                             \
    ENTRY name(const short *x, const Z *key, const Z *lut, const Z *tw, Z *out, uint4 cfg) {                 \
        matrix<r, b, c, d>(x, key, lut, tw, out, cfg);                                                       \
    }
MATRIX(rv_block, 7, true, false, false)
MATRIX(rv_image, 20, false, false, false)
MATRIX(rv_row, 3, false, false, false)

MATRIX(rv_wfold, 1, true, true, false)
MATRIX(rv_reset, 1, false, true, false)
ENTRY rv_store(const Z *src, const Z *tw, short *dst, W *err, uint4 cfg) {
    W i = IDX / 32, l = IDX % 32;
    if (i >= cfg.y)
        return;
    Z v{};
    for (W j = 0; j < cfg.x; j++)
        v = add(v, src[(i * cfg.x + j) * 32 + l]);
    v = fft<true>(v, tw, l);
    for (int k = 0; k < 2; k++) {
        S s = k ? v.y : v.x;
        if (cfg.w == 2 && s > S(P / 2))
            s -= P;
        digits(dst + cfg.z + i * 64 * cfg.w + l + 32 * k, s, cfg.w, err);
    }
}
// Pre-rotate the four ternary keys, exchanging signs across X^64 = -1.
// The adjacent positive/negative planes now have the native BMMA pitch.
ENTRY rv_rotate_bin(const ulonglong2 *in,U *planes,uint4) {
    int row=IDX/1024, i=IDX%1024, k=row%64;
    auto p=in[row/64*1024+i];
    U x=__brevll(p.x), y=__brevll(p.y);
    x=(x<<((k+1)%64)) | (x>>(63-k));
    y=(y<<((k+1)%64)) | (y>>(63-k));
    U swap=(x^y)&~(~0ull>>(63-k));
    planes[row*2048+i]=x^swap;
    planes[row*2048+1024+i]=y^swap;
}
ENTRY rv_pack_bin(const int *values,short *dst,uint4 c) {
    int col=IDX/256, j=IDX%256;
    int block=col%c.x, lane=col/c.x, v=values[IDX], lo=short(v);
    auto p=dst+c.z+((block*256+lane)*4+j/64)*128+j%64;
    p[0]=lo;
    p[64]=(v-lo)>>16;
}
ENTRY rv_evaluate(const short *x, const Z *key, const Z *lut, const uint4 *map, Z *out, uint4 c) {
    matrix<3, true, false, true>(x, key, lut, nullptr, out, c, map);
}
ENTRY rv_spectra(const uint4 *map, const F *v, const Z *tw, Z *out, uint4 c) {
    W i = IDX / 32, l = IDX % 32;
    if (i >= c.x)
        return;
    uint4 a = map[i];
    F f[2];
    for (W j = 0; j < 2; j++) {
        W k = l + 32 * j;
        f[j] = v[a.y + (k >> a.w)] * v[a.z + (k & ((1u << a.w) - 1))];
    }
    out[i * 32 + l] = fft<false>({f[0].a, f[1].a}, tw, l);
    out[(i + c.x) * 32 + l] = fft<false>({f[0].b, f[1].b}, tw, l);
    out[(i + 2 * c.x) * 32 + l] = fft<false>({f[0].c, f[1].c}, tw, l);
}
ENTRY rv_adjoint(const uint4 *map, const Z *key, const Z *eta, const Z *tw, F *q, uint4 c) {
    W i = IDX / 32, l = IDX % 32;
    if (i >= c.x)
        return;
    Z a[3] = {};
    for (int j = 0; j < 3; j++) {
        auto z = key[(j * c.x + i) * 32 + l];
        for (int k = 0; k < 3; k++)
            a[k] = add(a[k], times(z, eta[(3 * j + k) * 32 + l]));
    }
    for (int k = 0; k < 3; k++)
        a[k] = fft<true>(a[k], tw, l);
    for (int j = 0; j < 2; j++) {
        auto dst = c.y + map[i].x * 128 + l + 32 * j;
        F f = j ? F{a[0].y, a[1].y, a[2].y} : F{a[0].x, a[1].x, a[2].x};
        q[dst] = q[dst] + f;
        q[dst + 64] = q[dst + 64] + f * 65536;
    }
}
