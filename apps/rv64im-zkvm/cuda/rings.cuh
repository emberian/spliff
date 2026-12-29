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
    // Neighbouring CTAs use the same key slice across columns.
    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    int part = tile / gridDim.y, slot = tile % gridDim.y;
    int t = threadIdx.x, lane = t % 32, col = slot + cfg.w, n = cfg.x;
    Z acc[rows] = {};
    for (int i = 4 * part + t / 32; i < n; i += 4 * gridDim.x) {
        Z a;
        if (packed) {
            int j = reset ? i * cfg.y + col
                    : adj ? slot * cfg.y + map[cfg.z + i].x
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
            dst = ((slot * rows + j / 32) * gridDim.x + part) * 32 + lane;
        Z a = add(add(tmp[k], tmp[k + 32]), add(tmp[k + 64], tmp[k + 96]));
        out[dst] = adj && cfg.z ? add(out[dst], a) : a;
    }
}
#define MATRIX(name, r, b, c, d)                                                                             \
    ENTRY name(const short *x, const Z *key, const Z *lut, const Z *tw, Z *out, uint4 cfg) {                 \
        matrix<r, b, c, d>(x, key, lut, tw, out, cfg);                                                       \
    }
MATRIX(rv_block, 7, true, false, false)
// Transpose the reduction: each warp owns one output ring. Share
// the ten input transforms with all ranks in this half of the image.
// Two independent CTAs cover a rank-20 key.
ENTRY rv_image(const short *x, const Z *key, const Z *, const Z *tw, Z *out, uint4 cfg) {
    __shared__ Z a[320];
    int lane = threadIdx.x%32, warp = threadIdx.x/32;
    int slot = blockIdx.x, part = blockIdx.z;
    int k = blockIdx.y*10 + warp;
    int n = cfg.x;
    Z acc{};
    for (int i = 10*part; i < n; i += 10*gridDim.z) {
        int j = i+warp;
        Z v{};
        if (j < n) {
            auto p = x + (cfg.z+(cfg.w+slot)*n+j)*64 + lane;
            v = fft<false>({residue(p[0]), residue(p[32])}, tw, lane);
        }
        __syncthreads();
        a[threadIdx.x] = v;
        __syncthreads();
#pragma unroll
        for (int r=0; r<10; ++r)
            if (i+r < n)
                acc = add(acc, times(a[r*32+lane], key[(k*n+i+r)*32+lane]));
    }
    out[((slot*20+k)*gridDim.z+part)*32+lane] = acc;
}
MATRIX(rv_row, 3, false, false, false)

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

// The witness fold uses a signed quinary key. Pre-rotate it into three
// two's-complement bit planes so BMMA can consume W without an NTT.
ENTRY rv_wkey(const int *c, W *planes, uint4) {
    int k = blockIdx.y, i = IDX / 64, b = IDX % 64;
    int v = c[i*64 + ((k-b)&63)] * (k<b ? -1 : 1);
#pragma unroll
    for (int j=0; j<3; ++j) {
        W p = __ballot_sync(~0u, (v>>j)&1);
        if (!(b%32)) planes[(k*3+j)*512 + IDX/32] = p;
    }
}
ENTRY rv_wdot(const U *w, const W *planes, short *dst, uint4 cfg) {
    __shared__ U tile[32][33];
    int warp = threadIdx.x/32, lane = threadIdx.x%32, g = lane/4, t = lane%4;
    int acc[4][3][2] = {};
    for (int i=0; i<256; i+=32) {
        __syncthreads();
#pragma unroll
        for (int k=warp; k<32; k+=8)
            tile[lane][k] = w[(i+k)*cfg.x + blockIdx.x*32 + lane];
        __syncthreads();
#pragma unroll
        for (int b=0; b<32; b+=2) {
            W y[3];
#pragma unroll
            for (int j=0; j<3; ++j)
                y[j] = planes[((warp*8+g)*3+j)*512 + 2*(i+b) + t];
#pragma unroll
            for (int r=0; r<4; ++r) {
                W x = W(tile[r*8+g][b+t/2] >> (32*(t%2)));
#pragma unroll
                for (int j=0; j<3; ++j) {
                    auto p = acc[r][j];
                    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                                 : "+r"(p[0]), "+r"(p[1]) : "r"(x), "r"(y[j]));
                }
            }
        }
    }
#pragma unroll
    for (int r=0; r<4; ++r)
        for (int j=0; j<2; ++j) {
            int v = acc[r][0][j] + 2*acc[r][1][j] - 4*acc[r][2][j];
            auto p = dst + cfg.y + (blockIdx.x*32+r*8+g)*128 + warp*8 + 2*t+j;
            p[0] = short(v);
            p[64] = (v-short(v))>>16;
        }
}

// For tensors with at least 64 lanes, a whole ring has one gate
// coefficient. Contract the binary witness against a strip of gates
// before transforming it. The lane factor is shared across the strip.
// This saves one 8-table binary transform per nonzero word.
FN Z rv_times5(Z a) { return {norm(5*a.x), norm(5*a.y)}; }
ENTRY rv_gate_eval(const U *w, const uint4 *jobs, const F *coeff, const Z *tw, Z *out, uint4 c) {
    int t = threadIdx.x, lane = t%32, col = blockIdx.y;
    Z acc[3] = {};
    for (int job = blockIdx.x*4+t/32; job < c.x; job += gridDim.x*4) {
        uint4 task = jobs[job];
        int n = task.w & 65535, pitch = task.w >> 16;
        const U *p = w + col*c.y + task.x;
        F a{}, b{};
        for (int i=0; i<n; i+=7) {
#pragma unroll
            for (int j=0; j<7; ++j) {
                if (i+j >= n) break;
                U bits = p[(i+j)*pitch];
                if (!bits) continue;
                F f = coeff[task.y+i+j];
                if ((bits>>lane)&1) {
                    a.a += f.a;
                    a.b += f.b;
                    a.c += f.c;
                }
                if ((bits>>(lane+32))&1) {
                    b.a += f.a;
                    b.b += f.b;
                    b.c += f.c;
                }
            }
            // Seven new terms plus the carried residue fit in 64 bits.
            a = {norm(a.a), norm(a.b), norm(a.c)};
            b = {norm(b.a), norm(b.b), norm(b.c)};
        }
        F r = coeff[task.z+lane], s = coeff[task.z+lane+32];
        Z h = bar(fft<false>({r.a, s.a}, tw, lane));
        Z i = bar(fft<false>({r.b, s.b}, tw, lane));
        Z j = bar(fft<false>({r.c, s.c}, tw, lane));
        Z x = fft<false>({a.a, b.a}, tw, lane);
        Z y = fft<false>({a.b, b.b}, tw, lane);
        Z z = fft<false>({a.c, b.c}, tw, lane);
        acc[0] = add(acc[0], add(times(h,x), rv_times5(add(times(i,z), times(j,y)))));
        acc[1] = add(acc[1], add(add(times(h,y), times(i,x)), rv_times5(times(j,z))));
        acc[2] = add(acc[2], add(add(times(h,z), times(i,y)), times(j,x)));
    }
    __shared__ Z tmp[3*128];
    for (int k=0; k<3; k++) tmp[k*128+t] = acc[k];
    __syncthreads();
    if (t < 96) {
        int k = t/32*128+lane, dst = ((col*3+t/32)*gridDim.x+blockIdx.x)*32+lane;
        Z v = add(add(tmp[k], tmp[k+32]), add(tmp[k+64], tmp[k+96]));
        out[dst] = c.z ? add(out[dst], v) : v;
    }
}
