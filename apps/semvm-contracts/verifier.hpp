#pragma once
#include "ntt.hpp"
#include "leaf.hpp"
// All verifier operations consume only the fixed B4 key, the statement,
// and the proof. W,V, the prover's expanded J and alpha are unavailable.
static bool validateRanges(const Shape &s, const Proof &p) {
    for (int col = 0; col < K; col++) {
        i128 sq = 0;
        for (int i = 0; i < K; i++) {
            auto a = p.g[col * K + i];
            if (a > u32(s.rows * s.lanes) || a != p.g[i * K + col])
                return false;
            i128 y = p.y[col * K + i];
            sq += y * y;
        }
        if (sq > 220ll * 220 * s.m)
            return false;
        for (int i = 0; i < 2048; i++)
            if (p.c[col * 2048 + i] >= P[i / 1024])
                return false;
    }
    // Component bound implies the specified squared column bound.
    int peak = 0;
    for (size_t i = 0; i < p.z.n; i++)
        peak = std::max(peak, std::abs(int(p.z[i])));
    if (peak > 32512)
        return false;
    return true;
}
static bool checkCommit(const Key &key, const Proof &p, const Fold &fold) {
    array<bool, T * 2> ok = {};
    par(T * 2, [&](int h) {
        int t = h / 2, i = h % 2;
        u32 mod = P[i];
        u64 acc[1024] = {};
        for (u32 b = 0; b < key.rings; b++) {
            u32 w[256];
            for (int j = 0; j < 256; j++) {
                int x = p.z[(b * 256 + j) * T + t];
                w[j] = x < 0 ? mod + x : u32(x);
            }
            key.n[i].ntt(w);
            auto a = key.freq.data() + (i * key.rings + b) * 1024;
            for (int j = 0; j < 1024; j++)
                acc[j] += u64(a[j]) * w[j % 256];
            // Four products plus the previous reduced residue fit in u64.
            if (b % 4 == 3)
                for (auto &x : acc)
                    x %= mod;
        }
        for (int j = 0; j < 1024; j++) {
            i64 rhs = 0;
            for (int c = 0; c < K; c++)
                rhs += i64(p.c[c * 2048 + i * 1024 + j]) * fold.alpha[c * T + t];
            if (i64(acc[j]) != (rhs % mod + mod) % mod)
                return;
        }
        ok[h] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool x) { return x; });
}
static bool checkProjection(const Projection &j, const Proof &p, const Fold &fold) {
    vector<i16> mask(4096 * K);
    for (int k = 0; k < K * 4096; k++) {
        u32 x = j.raw[(k / 32) * 2], y = j.raw[(k / 32) * 2 + 1];
        mask[k] = int((x >> (k % 32)) & 1) - int((y >> (k % 32)) & 1);
    }
    vector<i32> u(T * j.len);
    par(j.blocks, [&](int block) {
        // Signed W' -> J1 W'. Exact i32 through all 4096 terms.
        alignas(64) i16 z[T][4096];
        for (int k = 0; k < 4096; k++)
            for (int h = 0; h < T; h++)
                z[h][k] = p.z[(block * 4096 + k) * T + h];
        for (int row = 0; row < K; row++) {
            auto a = mask.data() + row * 4096;
            for (int t = 0; t < T; t++) {
                int32x4_t s = {}, d = {};
                for (int k = 0; k < 4096; k += 8) {
                    auto x = vld1q_s16(z[t] + k), y = vld1q_s16(a + k);
                    s = vmlal_s16(s, vget_low_s16(x), vget_low_s16(y));
                    d = vmlal_high_s16(d, x, y);
                }
                u[t * j.len + block * K + row] = vaddvq_s32(s + d);
            }
        }
    });
    array<bool, K> ok = {};
    par(K, [&](int row) {
        vector<i32> b(j.len);
        for (int k = 0; k < j.len; k += 32) {
            auto r = (row * j.len + k) / 16;
            u32 x = j.j2[r], y = j.j2[r + 1];
            for (int l = 0; l < 32; l++)
                b[k + l] = int((x >> l) & 1) - int((y >> l) & 1);
        }
        for (int t = 0; t < T; t++) {
            i64 lhs = 0, rhs = 0;
            for (int k = 0; k < j.len; k++)
                lhs += i64(b[k]) * u[t * j.len + k];
            for (int c = 0; c < K; c++)
                rhs += i64(fold.alpha[c * T + t]) * p.y[c * K + row];
            if (lhs != rhs)
                return;
        }
        ok[row] = true;
    });
    return std::all_of(ok.begin(), ok.end(), [](bool x) { return x; });
}
// Evaluate L W' + c sigma independently in Z. Reject out-of-range wires
// before reuse. All op sums are consequently safe even on malformed data.
static bool checkInteger(const Shape &s, const Proof &p, const PublicFold &io, const Target &goal) {
    const auto &dag = s.d;
    for (size_t j = size_t(dag.n) * s.lanes * T; j < p.z.n; j++)
        if (p.z[j])
            return false;
    vector<i16> v(T * s.vm);
    constexpr int chunk = 8;
    int groups = s.lanes / chunk;
    vector<u8> ok(T * groups);
    par(T * groups, [&](int task) {
        int t = task / groups, lane = (task % groups) * chunk;
        using Line = array<i32, chunk>;
        vector<Line> mem(dag.sz);
        mem[1].fill(goal.sigma[t]);
        for (int j = 0; j < s.inputs; j++)
            for (int k = 0; k < chunk; k++)
                mem[2 + j][k] = io.v[(j * s.lanes + lane + k) * T + t];
        for (auto o : dag.ops) {
            auto &line = mem[o.out];
            dag.terms(o, [&](int src, int scale) {
                for (int k = 0; k < chunk; k++)
                    line[k] += scale * mem[src][k];
            });
            for (int h = 1; h <= o.width; h++) {
                for (int k = 0; k < chunk; k++) {
                    auto x = p.z[((o.w + h - 1) * s.lanes + lane + k) * T + t];
                    if (o.kind == Dag::Pin) {
                        if (mem[dag.args[o.src]][k] != x)
                            return;
                        line[k] = x;
                    } else {
                        mem[o.out + h][k] = x;
                        line[k] -= (1 << h) * x;
                    }
                }
            }
            for (int x : line)
                if (std::abs(x) > 32512 || (o.kind == Dag::Equal && x != 0))
                    return;
        }
        for (int j = 0; j < s.rows; j++)
            for (int k = 0; k < chunk; k++)
                v[t * s.vm + j * s.lanes + lane + k] = mem[dag.v[j]][k];
        ok[task] = 1;
    });
    if (std::find(ok.begin(), ok.end(), 0) != ok.end())
        return false;
    array<bool, T> valid = {};
    par(T, [&](int a) {
        auto x = v.data() + a * s.vm;
        i64 sum = 0;
        for (int i = 0; i < s.vm; i++)
            sum += x[i];
        if (sum != goal.linear[a])
            return;
        for (int b = a; b < T; b++) {
            auto y = v.data() + b * s.vm;
            int64x2_t a0 = {}, d = {};
            for (int i = 0; i < s.vm; i += 8) {
                auto l = vld1q_s16(x + i), r = vld1q_s16(y + i);
                a0 = vpadalq_s32(a0, vmull_s16(vget_low_s16(l), vget_low_s16(r)));
                d = vpadalq_s32(d, vmull_high_s16(l, r));
            }
            if (vaddvq_s64(a0 + d) != goal.gram[a][b])
                return;
        }
        valid[a] = true;
    });
    return std::all_of(valid.begin(), valid.end(), [](bool x) { return x; });
}
struct Verifier {

    const Key &key;
    Projection j;
    Fold f;
    explicit Verifier(const Shape &s, const Key &key) : key(key), j(s.m) {}
    const char *verify(const Statement &s, Proof &p, bool verbose = false) {
        double t = ms();
        if (!validateRanges(s, p))
            return "range";
        Transcript tr;
        bool valid;
        auto bus = memcheck(s, tr.bindC(s, p), valid);
        if (!valid || bus != p.bus || bus.left != bus.right)
            return "memory/product";
        Hash seed = tr.bindBus(p);
        tr.bindYG(p, f);
        Mixer mix = tr.bindZ(p);
        Target goal(p, f);
        F r[32] = {};
        if (!verifyRounds(p, tr, mix, goal, r))
            return "sumcheck";
        double a = ms();
        PublicFold io(s, f);
        if (!(transposeTie(s, mix, r, goal, io, p.z.p) == p.end))
            return "transpose";
        double b = ms();
        if (!checkCommit(key, p, f))
            return "commitment";
        double c = ms();
        j.expand(seed);
        if (!checkProjection(j, p, f))
            return "projection";
        double d = ms();
        if (!checkInteger(s, p, io, goal))
            return "integer";
        if (verbose)
            printf("verify %s replay=%.3f tie=%.3f AW=%.3f JW=%.3f exact=%.3f\n", s.name(), a - t, b - a,
                   c - b, d - c, ms() - d);
        return nullptr;
    }
};
