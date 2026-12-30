#pragma once
FN Pair interp(Pair a, Pair b, F r) {
    return {a.x + (b.x - a.x) * r, a.y + (b.y - a.y) * r};
}
FN Round term(Pair a, Pair b) {
    return {a.x * a.y, b.x * b.y, (b.x - a.x) * (b.y - a.y)};
}
FN void reduce(Round v, Round *dst) {
    __shared__ Round parts[4];
    auto a = warpSum(v);
    if (threadIdx.x % 32 == 0)
        parts[threadIdx.x / 32] = a;
    __syncthreads();
    if (!threadIdx.x)
        *dst = parts[0] + parts[1] + parts[2] + parts[3];
}
ENTRY leaf_reduce(const Pair *src, Round *out, uint4 c) {
    Round p{};
    for (W i = blockIdx.x * 512 + threadIdx.x; i < min(c.x, blockIdx.x * 512 + 512); i += 128)
        p = p + term(src[2 * i], src[2 * i + 1]);
    reduce(p, out + blockIdx.x);
}
ENTRY rv_linear_first(const Pair *q, const short *x, Round *out, uint4 c) {
    W i = IDX + c.w * 128;
    Round p{};
    if (i < c.x / 2) {
        int a = x[2 * i], b = x[2 * i + 1];
        p = {q[i].x * residue(a), q[i].y * residue(b), (q[i].y - q[i].x) * residue(b - a)};
    }
    reduce(p, out + c.w + blockIdx.x);
}
ENTRY rv_linear_second(Pair *q, const short *x, F r, Round *out, uint4 c) {
    W i = (IDX + c.w * 128) * 2;
    Pair a[2] = {};
    if (i < c.x / 2) {
        for (int j = 0; j < 2; j++) {
            Pair b = q[i + j];
            int u = x[2 * (i + j)], v = x[2 * (i + j) + 1];
            a[j] = {b.x + (b.y - b.x) * r, F{residue(u), 0, 0} + r * residue(v - u)};
            q[i + j] = a[j];
        }
    }
    reduce(term(a[0], a[1]), out + c.w + blockIdx.x);
}
ENTRY rv_next(const Pair *src, Pair *dst, F r, Round *out, uint4 c) {
    W i = (IDX + c.w * 128) * 4;
    Pair a{}, b{};
    if (i < c.x) {
        dst[i / 2] = a = interp(src[i], i + 1 < c.x ? src[i + 1] : Pair{}, r);
        if (i + 2 < c.x)
            dst[i / 2 + 1] = b = interp(src[i + 2], i + 3 < c.x ? src[i + 3] : Pair{}, r);
    }
    reduce(term(a, b), out + c.w + blockIdx.x);
}
ENTRY rv_combine(const Round *p, Round *out, uint4 c) {
    reduce(IDX < c.x ? p[IDX] : Round{}, out + blockIdx.x);
}
ENTRY rv_image_weights(const F *row, const F *block, F *out, uint4 c) {
    W i = IDX;
    F v = row[i % c.x] * block[i / c.x];
    if(!c.w) v = F{} - v;
    for (W j = 0; j < c.y; j++) {
        out[c.z + (i / 64 * c.y + j) * 64 + i % 64] = v;
        v = {radix(v.a, 16), radix(v.b, 16), radix(v.c, 16)};
    }
}
ENTRY rv_fraction(Pair *tree, uint4 c) {
    W j = IDX + c.x;
    if (IDX >= c.x)
        return;
    auto a = tree[2 * j], b = tree[2 * j + 1];
    tree[j] = {a.x * b.y + a.y * b.x, a.y * b.y};
}
ENTRY rv_equal(const F *lo, const F *hi, F *dst, uint4 c) {
    if (IDX < c.x)
        dst[IDX] = lo[IDX % c.y] * hi[IDX / c.y];
}
FN F gate(Pair a, Pair b, F rho) {
    return a.x * b.y + (b.x + rho * b.y) * a.y;
}
ENTRY rv_cubic(const Pair *src, const F *eq, F *out, F rho, uint4 c) {
    F z[2] = {};
    for (W i = blockIdx.x * 512 + threadIdx.x; i < min(c.x, blockIdx.x * 512 + 512); i += 128) {
        auto p = src + c.y + 4 * i;
        Pair a = p[0], b = p[1], da{p[2].x - a.x, p[2].y - a.y}, db{p[3].x - b.x, p[3].y - b.y};
        F weight = eq[2 * i] + eq[2 * i + 1];
        z[0] = z[0] + gate(a, b, rho) * weight;
        z[1] = z[1] + gate(da, db, rho) * weight;
    }
    __shared__ F tmp[8];
    for (int j = 0; j < 2; j++) {
        F v = warpSum(z[j]);
        if (threadIdx.x % 32 == 0)
            tmp[2 * (threadIdx.x / 32) + j] = v;
    }
    __syncthreads();
    int j = threadIdx.x;
    if (j < 2)
        out[2 * blockIdx.x + j] = tmp[j] + tmp[2 + j] + tmp[4 + j] + tmp[6 + j];
}
ENTRY rv_gkr_fold(const Pair *src, const F *eq, Pair *out, F *weights, F r, uint4 c) {
    W i = IDX;
    if (i >= c.x)
        return;
    weights[i] = eq[2 * i] + (eq[2 * i + 1] - eq[2 * i]) * r;
    auto p = src + c.y + 4 * i;
    for (int k = 0; k < 2; k++)
        out[2 * i + k] = interp(p[k], p[k + 2], r);
}
ENTRY rv_contract(const short *v, const Pair *mix, const Pair *bias, Pair *dst, uint4 c) {
    W i = c.w + IDX;
    Dot x{}, y{};
    for (int k = 0; k < T; k++) {
        int value = v[i * T + k] + 32512;
        x.mac(mix[k].x, value);
        y.mac(mix[k].y, value);
    }
    dst[i] = {x.sum() - bias->x, y.sum() - bias->y};
}
ENTRY narrow(const int *v, short *z, uint4 c) {
    W i = IDX;
    if (i < c.x)
        for (int k = 0; k < T; k++)
            z[i * T + k] = short(v[k * c.y + i]);
}
ENTRY rv_hom(const Z *key,const Z *ch,const F *bias,const Z *tw,F *q,uint4 c) {
    W i=IDX/32,l=IDX%32;
    if(i>=c.z) return;
    Z f=bar(ch[i/c.x*32+l]),a[3];
    for(int j=0;j<3;j++)
        a[j]=fft<true>(times(f,key[(3*(i%c.x)+j)*32+l]),tw,l);
    for(int j=0;j<2;j++) {
        F v=j?F{a[0].y,a[1].y,a[2].y}:F{a[0].x,a[1].x,a[2].x};
        v=((j|l)?F{}:bias[i])-v;
        for(W k=0;k<c.w;k++){
            q[c.y+(i*c.w+k)*64+l+j*32]=v;
            v={radix(v.a,16),radix(v.b,16),radix(v.c,16)};
        }
    }
}


// Evaluate the cap boundary and write the gate products in place.
// Products for node zero are neutral, exactly as in the host loop.
ENTRY rv_capstart(const Pair *tree, const Pair *weights, Pair *list, Pair *partial, uint4 c) {
    int i = IDX, j = threadIdx.x;
    auto w = weights[i%256], hi = weights[256+i/256], params = weights[c.z];
    auto e = w.y*hi.y, scale = params.x*w.x*hi.x;
    Pair a = i ? tree[2*i] : Pair{}, b = tree[2*i+1], v = tree[c.x+i];
    list[c.y+2*i] = {a.x*scale, b.y};
    list[c.y+2*i+1] = {a.y*scale, b.x+params.y*b.y};
    __shared__ Pair parts[4];
    Pair sum{warpSum(v.x*e), warpSum(v.y*e)};
    if (!(j%32)) parts[j/32] = sum;
    __syncthreads();
    if (!j) {
        for (int k=1; k<4; k++) {
            sum.x = sum.x + parts[k].x;
            sum.y = sum.y + parts[k].y;
        }
        partial[blockIdx.x] = sum;
    }
}

// c.x and c.y count the signed digits of one C and one Y block.
// At most 2048 signed 16-bit terms per dot, below the signed limb bound.
ENTRY rv_contract_blocks(const F *q, const short *digits, const F *weights, Pair *pairs, uint4 c) {
    W i = IDX;
    F v{};
    if (i < c.x + c.y) {
        W stride = i < c.x ? c.x : c.y;
        W start = i < c.x ? i : i + (c.z - 1) * c.x;
        Dot dot{};
        for (W j = 0; j < c.z; ++j)
            dot.mac(weights[j], digits[start + j * stride]);
        v = dot.sum();
    } else {
        v.a = residue(digits[i + (c.x + c.y) * (c.z - 1)]);
    }
    pairs[i] = {q[i], v};
}

// Each warp reconstructs one physical ring after the six low bits.
// The tail has no repeated weights and simply takes its sixth fold.
ENTRY rv_expand_blocks(const Pair *src, const short *digits, const F *weights, const F *row,
                       F r, Pair *dst, uint4 c) {
    W i = IDX / 32, lane = threadIdx.x % 32;
    W first = c.x / 64, second = c.y / 64, total = first + second;
    if (i >= total * c.z) {
        if (!lane) {
            W j = i - total * (c.z - 1);
            dst[i] = interp(src[2 * j], src[2 * j + 1], r);
        }
        return;
    }
    W offset = i < first * c.z ? i : i - first * c.z;
    W stride = i < first * c.z ? first : second;
    W j = offset % stride + (i < first * c.z ? 0 : first);
    Dot dot{};
    dot.mac(row[lane], digits[64 * i + lane]);
    dot.mac(row[lane + 32], digits[64 * i + lane + 32]);
    F v = warpSum(dot.sum());
    if (!lane) {
        F a = src[2 * j].x, b = src[2 * j + 1].x;
        dst[i] = {(a + (b - a) * r) * weights[offset / stride], v};
    }
}
