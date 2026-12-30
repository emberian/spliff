#pragma once
#include "layout.hpp"
namespace pq {
ENTRY endpointsPQ(const int *z, const F *signs, const F *weights, const F *router, Pair *out, Layout s) {
    __shared__ Pair tile[8*65];
    int blocks = s.pitch/H, count = s.copies*s.calls;
    auto call = weights + blocks;
    auto gates = call + count;
    auto col = gates + s.gates;
    for (int j = threadIdx.x; j < 512; j += 128) {
        int i = blockIdx.x*512+j, r = i-2*H;
        F y = signs[i%H] * weights[i/H];
        if (r < 0) {
            int k = i%H;
            if (k < s.copies*s.link) y = y + router[k/s.link*s.wp + i/H*s.link + k%s.link];
        } else if (r < count*s.gates) {
            y = y + call[r/s.gates]*gates[r%s.gates];
        } else {
            r -= count*s.gates;
            if (r < s.copies*s.wp && r%s.wp >= 2*s.link) y = y + router[r];
        }
        Dot x{};
#pragma unroll
        for (int k = 0; k < T; ++k) x.mac(col[k],z[k*s.pitch+i]);
        tile[j+j/64] = {x.sum(),y};
    }
    saveTile(tile,out,H);
}
ENTRY linksPQ(F *q, const F *link, int blocks, int stride) {
    int i = IDX / 256, j = IDX % 256;
    if (i >= K-stride) return;
    auto t = link[i] * link[K+j];
    int src = (i*blocks+1)*256+j, dst = (i+stride)*blocks*256+j;
    q[src] = q[src] + t;
    q[dst] = q[dst] - t;
}
// A tile covers whole columns, each containing 1024 rings. The sumcheck
// visits six ring bits before the remaining pairs fit in the ordinary
// cascade scratch. Fold directly from centered integers and recompute the
// public weights instead of materializing all 24 bytes per coefficient.
FN Pair partialPQ(const int *x, const F *q, const F *eq, int row, int n) {
    int i = row / 64 * 64 * n + row % 64;
    Pair a{};
    if (n == 1) return {{residue(x[i]),0,0},q[i]};
    for (int k = 0; k < n; ++k, i += 64) {
        a.x = a.x + eq[k]*residue(x[i]);
        a.y = a.y + eq[k]*q[i];
    }
    return a;
}
ENTRY prefixPQ(const int *x, const F *q, const F *eq, Round *out, int rows, int n) {
    Round s{};
    for (int j = IDX; j < rows/(2*n); j += gridDim.x*128) {
        int i = j/64*128+j%64;
        Pair a = partialPQ(x,q,eq,i,n), b = partialPQ(x,q,eq,i+64,n);
        s = s + Round{a.x*a.y,b.x*b.y,(a.x-b.x)*(a.y-b.y)};
    }
    blockSum(s,out);
}
ENTRY collapsePQ(const int *x, const F *q, const F *eq, Pair *out) {
    __shared__ Pair tile[8*65];
    for (int j = threadIdx.x; j < 512; j += 128)
        tile[j+j/64] = partialPQ(x,q,eq,blockIdx.x*512+j,64);
    saveTile(tile,out,H/64);
}
} // namespace pq
