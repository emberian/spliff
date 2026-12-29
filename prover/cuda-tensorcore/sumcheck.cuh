#pragma once
#include "cuda_common.cuh"
// All coordinates of a pair are stored in separate planes. The initial
// contraction splits the 61-bit limbs at bit 31. Partial sums fit in i64.
__constant__ F factors[2 * T + 1];
__constant__ F challenges[32];
__device__ __forceinline__ Pair mix18(const i16 *v) {
    i64 lo[6] = {}, hi[6] = {};
#pragma unroll 3
    for (int j = 0; j < T; j++) {
        int a = v[j];
#pragma unroll
        for (int h = 0; h < 6; h++) {
            F f = factors[(h / 3) * T + j];
            u64 x = h % 3 == 0 ? f.a : h % 3 == 1 ? f.b : f.c;
            lo[h] += i64(x & 0x7fffffff) * a;
            hi[h] += i64(x >> 31) * a;
        }
    }
    u64 r[6];
#pragma unroll
    for (int h = 0; h < 6; h++)
        r[h] = fromSigned(i128(lo[h]) + i128(hi[h]) * (1ll << 31));
    return {{r[0], r[1], r[2]}, {r[3], r[4], r[5]}};
}
__device__ __forceinline__ void savePair(u64 *p, int n, int i, Pair v) {
    p[i] = v.x.a;
    p[n + i] = v.x.b;
    p[2 * n + i] = v.x.c;
    p[3 * n + i] = v.y.a;
    p[4 * n + i] = v.y.b;
    p[5 * n + i] = v.y.c;
}
__device__ __forceinline__ Pair readPair(const u64 *p, int n, int i) {
    return {{p[i], p[n + i], p[2 * n + i]}, {p[3 * n + i], p[4 * n + i], p[5 * n + i]}};
}
__device__ __forceinline__ F shflDown(F a, int i) {
    return {__shfl_down_sync(~0u, a.a, i), __shfl_down_sync(~0u, a.b, i), __shfl_down_sync(~0u, a.c, i)};
}
__device__ __forceinline__ Round addRound(Round x, Round y) {
    return {x.at0 + y.at0, x.at1 + y.at1, x.leading + y.leading};
}
__device__ __forceinline__ Round warpRound(Round v) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        v = addRound(v, {shflDown(v.at0, i), shflDown(v.at1, i), shflDown(v.leading, i)});
    return v;
}
__device__ void blockRound(Round v, Round *dest) {
    __shared__ Round s[8];
    int t = threadIdx.x;
    v = warpRound(v);
    if (t % 32 == 0)
        s[t / 32] = v;
    __syncthreads();
    if (t < 32) {
        v = warpRound(t < 8 ? s[t] : Round{});
        if (t == 0)
            *dest = v;
    }
}
__global__ void contract(const i16 *vf, u64 *dst, int m, int n) {
    int j = blockIdx.x * 256 + threadIdx.x;
    Pair x{};
    if (j < m) {
        x = mix18(vf + j * T);
        x.y = x.y - factors[2 * T]; // V6 shift
    }
    savePair(dst, n, j, x);
}
__global__ void evaluate(const u64 *src, int n, Round *partial) {
    Round a = {};
    for (int j = blockIdx.x * 256 + threadIdx.x; j < n / 2; j += gridDim.x * 256) {
        Pair x = readPair(src, n, 2 * j), y = readPair(src, n, 2 * j + 1);
        a = addRound(a, {x.prod(), y.prod(), (y - x).prod()});
    }
    blockRound(a, partial + blockIdx.x);
}
__global__ void finishRound(const Round *src, int blocks, Round *result) {
    Round a = {};
    for (int j = threadIdx.x; j < blocks; j += 256)
        a = addRound(a, src[j]);
    blockRound(a, result);
}
__global__ void collapse(const u64 *src, u64 *dst, int n, F r) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j < n / 2) {
        Pair x = readPair(src, n, 2 * j), y = readPair(src, n, 2 * j + 1);
        savePair(dst, n / 2, j, x + (y - x) * r);
    }
}
struct SumGPU {
    int n;
    Dev<u64> a, b;
    Dev<Round> partial{1024};
    Response<Round> msg{1};
    Response<Pair> terminal{1};
    explicit SumGPU(int bits) : n(1 << bits), a(n * 6), b(n * 3) {}
    void prove(Proof &p, const i16 *vf, Transcript &tr, const Mixer &mix, const Target &goal, F *r) {
        static_assert(sizeof(Mixer) == sizeof(F) * (T * 2 + 1));
        CU(cudaMemcpyToSymbol(factors, &mix, sizeof(mix)));
        F claim = goal.contract(mix);
        contract<<<n / 256, 256>>>(vf, a.p, p.z.n / T, n);
        u64 *in = a.p, *out = b.p;
        for (int i = 0, sz = n; sz > 1; i++, sz /= 2) {
            int blocks = std::min(1024, (sz + 511) / 512);
            evaluate<<<blocks, 256>>>(in, sz, partial.p);
            finishRound<<<1, 256>>>(partial.p, blocks, msg.p);
            auto &m = p.rounds[i];
            msg.get(&m);
            CHECK(m.valid() && m.at0 + m.at1 == claim);
            r[i] = tr.challenge(i, m);
            claim = m.eval(r[i]);
#ifdef REFERENCE_IO
            collapse<<<(sz + 511) / 512, 256>>>(in, out, sz, r[i]);
#else
            collapse<<<(sz + 511) / 512, 256>>>(in, sz == 2 ? (u64 *)terminal.p : out, sz, r[i]);
#endif
            std::swap(in, out);
        }
#ifdef REFERENCE_IO
        CU(cudaMemcpy(&p.end, in, sizeof(Pair), cudaMemcpyDeviceToHost));
#else
        terminal.get(&p.end);
#endif
        CHECK(p.end.prod() == claim);
    }
};
__device__ __forceinline__ Pair warpPair(Pair x) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        x = x + Pair{shflDown(x.x, i), shflDown(x.y, i)};
    return x;
}
__device__ Pair blockPair(Pair x) {
    __shared__ Pair s[8];
    int t = threadIdx.x;
    x = warpPair(x);
    if (t % 32 == 0)
        s[t / 32] = x;
    __syncthreads();
    if (t < 32)
        x = warpPair(t < blockDim.x / 32 ? s[t] : Pair{});
    return x;
}
__device__ __forceinline__ F eqAt(int i, int start, int bits) {
    F one = {1, 0, 0}, v = one;
    for (int j = 0; j < bits; j++) {
        F x = challenges[start + j];
        v = v * ((i >> j) & 1 ? x : one - x);
    }
    return v;
}
__global__ void eqKernel(F *dst, int m, int start, int bits) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < m)
        dst[i] = eqAt(i, start, bits);
}
// The reverse DAG has a single writer per node. A persistent CTA walks
// dependency levels. Constant contributions get a separate parallel reduction.
struct Node {
    int dest, row, begin, end;
};
__global__ void reverseDAG(const Node *nodes, const int2 *edges, const int *offset, int levels,
                           const F *row, F *adj) {
    for (int l = 0; l < levels; l++) {
        for (int k = offset[l] + threadIdx.x; k < offset[l + 1]; k += blockDim.x) {
            Node a = nodes[k];
            F x = a.row >= 0 ? row[a.row] : F{};
            for (int i = a.begin; i < a.end; i++) {
                int2 e = edges[i];
                x = x + adj[e.x].times(e.y);
            }
            adj[a.dest] = x;
        }
        __syncthreads();
    }
}
__global__ void tieRows(const i16 *z, const F *lane, const F *adj, Pair *dest) {
    int j = blockIdx.x, i = threadIdx.x;
    Pair a = blockPair(mix18(z + (j * blockDim.x + i) * T) * lane[i]);
    if (i == 0)
        dest[j] = a * adj[j];
}
__global__ void tieFinish(const Pair *rows, int n, const F *adj, const int2 *constant, int count,
                          Pair sigma, const F *weights, int live, Pair *out) {
    Pair x = {};
    F c = {};
    for (int j = threadIdx.x; j < n; j += 256)
        x = x + rows[j];
    for (int j = threadIdx.x; j < count; j += 256) {
        int2 e = constant[j];
        c = c + adj[e.x].times(e.y);
    }
    F mass{};
    for (int j = threadIdx.x; j < live; j += 256)
        mass = mass + weights[j];
    x.y = x.y - factors[2 * T] * mass;
    x = blockPair(x + sigma * c);
    if (!threadIdx.x)
        *out = x;
}
struct TieGPU {
    Dag d;
    Dev<Node> nodes;
    Dev<int2> edges, constants;
    Dev<int> off;
    Dev<F> row, lane, adj;
    Dev<Pair> rows;
    Response<Pair> result{1};
    int levels, cc;
    TieGPU(Kind k)
        : d(k), nodes(3 * d.n), edges(12 * d.n), constants(3 * d.n), off(3 * d.n), row(d.n),
          lane(d.lanes), adj(3 * d.n), rows(d.n + d.inputs) {
        CHECK(d.lanes > 0 && d.lanes <= 256 && d.lanes % 32 == 0 && d.bits <= 32);
        circuit(d, k);
        vector<vector<int2>> uses(d.size());
        vector<int> depth(d.size()), wire(d.size(), -1);
        for (int i = 0; i < d.n; i++) {
            CHECK(wire[d.v[i]] < 0);
            wire[d.v[i]] = i;
        }
        for (int i = int(d.ops.size()) - 1; i >= 0; i--) {
            auto &o = d.ops[i];
            for (int j = 0; j < o.count; j++) {
                int a = o.src[j];
                uses[a].push_back(make_int2(d.base + i, o.scale[j]));
                depth[a] = std::max(depth[a], depth[d.base + i] + 1);
            }
        }
        levels = *std::max_element(depth.begin(), depth.end()) + 1;
        vector<vector<Node>> layers(levels);
        vector<int2> e;
        for (int i = 2; i < d.size(); i++) {
            int begin = e.size();
            e.insert(e.end(), uses[i].begin(), uses[i].end());
            layers[depth[i]].push_back({i, wire[i], begin, int(e.size())});
        }
        vector<int> o{0};
        vector<Node> n;
        for (auto &l : layers) {
            n.insert(n.end(), l.begin(), l.end());
            o.push_back(n.size());
        }
        cc = uses[1].size();
        if (cc)
            constants.put(uses[1].data(), cc);
        CHECK(d.size() <= int(adj.n));
        nodes.put(n.data(), n.size());
        edges.put(e.data(), e.size());
        off.put(o.data(), o.size());
    }
    Pair check(const F *r, const Mixer &mix, const Target &goal, const i16 *z, const i16 *pub) {
        int low = __builtin_ctz(d.lanes);
        CU(cudaMemcpyToSymbol(challenges, r, d.bits * sizeof(F)));
        eqKernel<<<1, 256>>>(lane.p, d.lanes, 0, low);
        eqKernel<<<(d.n + 255) / 256, 256>>>(row.p, d.n, low, d.bits - low);
        reverseDAG<<<1, 256>>>(nodes.p, edges.p, off.p, levels, row.p, adj.p);
        tieRows<<<d.n, d.lanes>>>(z, lane.p, adj.p + d.wbase, rows.p);
        if (d.sim)
            tieRows<<<d.inputs, d.lanes>>>(pub, lane.p, adj.p + 2, rows.p + d.n);
        tieFinish<<<1, 256>>>(rows.p, d.n + (d.sim ? d.inputs : 0), adj.p, constants.p, cc,
                              mix.dot(goal.sigma), row.p, d.n, result.p);
        Pair out;
        result.get(&out);
        return out;
    }
};
