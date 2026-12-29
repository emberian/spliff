#pragma once
#include "affine.hpp"
#include "passes.hpp"

static void headerRanges(const Dimensions &s, const Proof &p) {
    for (int c = 0; c < K; c++) {
        i128 sq = 0;
        for (int j = 0; j < K; j++) {
            u32 g = p.g[c * K + j];
            require(g <= u32(s.m) && g == p.g[j * K + c], "Gram range or symmetry");
            i128 y = p.y[c * K + j];
            sq += y * y;
        }
        require(sq <= 220ll * 220 * s.m, "projection norm");
        for (int j = 0; j < 2048; j++)
            require(p.c[c * 2048 + j] < P[j / 1024], "noncanonical C");
    }
}

// Retain exact integer accumulators only. Independent of Metal layout,
// packed witness, and producer seed. See ../apple-metal/verifier.hpp.
struct LinearChecks : RingKey {
    static constexpr int rings = Tile / 256;
    vector<u32> freq = vector<u32>(rings * 2048);
    vector<u64> aw = vector<u64>(2 * T * 1024);
    vector<i16> j1 = vector<i16>(4096 * K);
    vector<i32> u = vector<i32>(T * Terms);
    vector<i64> jw = vector<i64>(K * T);
    Hash j2;
    explicit LinearChecks(const Hash &seed) : j2(seed) {
        j2.put(2u);
        par(K, [&](int r) {
            u32 b[256];
            seed.get(b, sizeof b, r * sizeof b);
            for (int k = 0; k < 4096; k++)
                j1[r * 4096 + k] =
                    int((b[2 * (k / 32)] >> (k % 32)) & 1) - int((b[2 * (k / 32) + 1] >> (k % 32)) & 1);
        });
    }
    void update(const Dimensions &s, int row, const i16 *z) {
        par(2 * rings, [&](int k) {
            frequencies(freq.data() + k * 1024, k / rings, row / 256 + k % rings, s.m / 256);
        });
        par(2 * T, [&](int h) {
            int t = h / 2, i = h % 2;
            u32 mod = P[i];
            auto acc = aw.data() + h * 1024;
            for (int b = 0; b < rings; b++) {
                u32 a[256];
                for (int j = 0; j < 256; j++) {
                    int x = z[(b * 256 + j) * T + t];
                    a[j] = x < 0 ? mod + x : u32(x);
                }
                n[i].ntt(a);
                auto key = freq.data() + (i * rings + b) * 1024;
                for (int j = 0; j < 1024; j++)
                    acc[j] += u64(key[j]) * a[j % 256];
                if (b % 4 == 3)
                    for (int j = 0; j < 1024; j++)
                        acc[j] %= mod;
            }
        });
        par(T * Blocks, [&](int task) {
            int t = task / Blocks, b = task % Blocks;
            i16 col[4096];
            for (int i = 0; i < 4096; i++)
                col[i] = z[(4096 * b + i) * T + t];
            for (int r = 0; r < K; r++) {
                auto mask = j1.data() + 4096 * r;
                int32x4_t a = {}, d = {};
                for (int i = 0; i < 4096; i += 8) {
                    auto x = vld1q_s16(col + i), y = vld1q_s16(mask + i);
                    a = vmlal_s16(a, vget_low_s16(x), vget_low_s16(y));
                    d = vmlal_high_s16(d, x, y);
                }
                u[t * Terms + b * K + r] = vaddvq_s32(a + d);
            }
        });
        par(K, [&](int r) {
            u32 b[Terms / 16];
            j2.get(b, sizeof b, (u64(r) * s.m + row) / 64);
            i32 signs[Terms];
            for (int k = 0; k < Terms; k++)
                signs[k] =
                    int((b[k / 32 * 2] >> (k % 32)) & 1) - int((b[k / 32 * 2 + 1] >> (k % 32)) & 1);
            for (int t = 0; t < T; t++) {
                i64 sum = 0;
                for (int i = 0; i < Terms; i++)
                    sum += i64(signs[i]) * u[t * Terms + i];
                jw[r * T + t] += sum;
            }
        });
    }
    void finish(const Proof &p, const Fold &f) const {
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < 2048; j++) {
                i64 rhs = 0, mod = P[j / 1024];
                for (int c = 0; c < K; c++)
                    rhs += i64(f.alpha[c * T + t]) * p.c[c * 2048 + j];
                require(i64(aw[t * 2048 + j]) == (rhs % mod + mod) % mod, "commitment");
            }
            for (int r = 0; r < K; r++) {
                i64 rhs = 0;
                for (int c = 0; c < K; c++)
                    rhs += i64(f.alpha[c * T + t]) * p.y[c * K + r];
                require(jw[r * T + t] == rhs, "projection");
            }
        }
    }
};

// Bind each stripe separately for the second pass, in addition to the
// canonical transcript. This also detects changed files between passes.
struct Stripes {
    vector<Hash> openings, statements;
    Stripes(const Dimensions &s)
        : openings(s.words, Hash("stream/replay/opening")),
          statements(s.words, Hash("stream/replay/public")) {}
    void opening(const Dimensions &s, const i16 *z) {
        par(s.words, [&](int l) {
            for (int i = l * Slice; i < Tile; i += s.lanes)
                openings[l].bytes(z + i * T, Slice * RowBytes);
        });
    }
    void statement(const Dimensions &s, Channel &in, Transcript &tr) {
        Blob b(tr.h, s.iosize() * 8);
        vector<u64> col(s.colBytes() / 8);
        for (int c = 0; c < K; c++) {
            in.get(col.data(), s.colBytes());
            b.feed(col.data(), s.colBytes());
            for (int l = 0; l < s.words; l++) {
                u64 tmp[1024];
                for (int j = 0; j < s.inputs + s.outputs; j++)
                    tmp[j] = col[j * s.words + l];
                statements[l].bytes(tmp, (s.inputs + s.outputs) * 8);
            }
        }
        b.finish();
        if (!in.pipe)
            in.eof();
    }
    void publicWord(const Dimensions &s, int l, Channel &in, const Fold &f, i16 *dst) const {
        Hash h("stream/replay/public");
        int n = s.inputs + s.outputs;
        vector<u64> col(s.colBytes() / 8), data(K * n);
        for (int c = 0; c < K; c++) {
            if (in.pipe)
                in.get(data.data() + c * n, n * 8, false);
            else {
                in.get(col.data(), s.colBytes(), false, c * s.colBytes());
                for (int j = 0; j < n; j++)
                    data[c * n + j] = col[j * s.words + l];
            }
            h.bytes(data.data() + c * n, n * 8);
        }
        require(h.digest() == statements[l].digest(), "public replay");
        foldBits(f, data.data(), n, dst);
    }
};

struct IntegerChecks {
    i64 gram[T][T] = {}, sum[T] = {};
    vector<i16> columns = vector<i16>(Tile * T);
    void update(const i16 *v, int rows) {
        par(T, [&](int a) {
            auto x = columns.data() + a * Tile;
            i64 total = 0;
            for (int i = 0; i < rows; i++) {
                x[i] = v[i * T + a];
                total += x[i];
            }
            sum[a] += total;
        });
        par(T, [&](int a) {
            auto x = columns.data() + a * Tile;
            for (int b = a; b < T; b++) {
                auto y = columns.data() + b * Tile;
                int64x2_t s = {}, d = {};
                for (int i = 0; i < rows; i += 8) {
                    auto l = vld1q_s16(x + i), r = vld1q_s16(y + i);
                    s = vpadalq_s32(s, vmull_s16(vget_low_s16(l), vget_low_s16(r)));
                    d = vpadalq_s32(d, vmull_high_s16(l, r));
                }
                gram[a][b] += vaddvq_s64(s + d);
            }
        });
    }
    void finish(const Target &goal) const {
        for (int a = 0; a < T; a++) {
            require(sum[a] == goal.linear[a], "linear");
            for (int b = a; b < T; b++)
                require(gram[a][b] == goal.gram[a][b], "integer Gram");
        }
    }
};

static void readStripe(const Dimensions &s, Channel &in, int l, int i, int rows, i16 *dst, i16 *tmp) {
    if (in.pipe) {
        in.get(dst, rows * RowBytes, false);
        return;
    }
    if (s.words == 1) {
        in.get(dst, rows * RowBytes, false, s.header() + i * RowBytes);
        return;
    }
    // Bounded scratch even when the file stride exceeds a single word.
    for (int j = 0; j < rows;) {
        int n = std::min(Tile / s.words, rows - j);
        in.get(tmp, n * s.words * RowBytes, false, s.header() + size_t(i + j) * s.words * RowBytes);
        for (int k = 0; k < n; k += Slice)
            memcpy(dst + (j + k) * T, tmp + (k * s.words + l * Slice) * T, Slice * RowBytes);
        j += n;
    }
}

static void verify(const Dimensions &s, Channel &pub, Channel &wire) {
    Proof p(s);
    Transcript tr(s);
    Stripes stripes(s);
    stripes.statement(s, pub, tr);
    p.head([&](void *p, size_t n) { wire.get(p, n); });
    headerRanges(s, p);
    Hash seed = tr.bindC(p);
    Fold f;
    tr.bindYG(p, f);
    Target goal(p, f);
    vector<i16> z(Tile * T);
    Blob b(tr.h, s.opening());
    {
        LinearChecks linear(seed);
        for (int row = 0; row < s.m; row += Tile) {
            wire.get(z.data(), Tile * RowBytes);
            int peak = 0;
            for (auto x : z)
                peak = std::max(peak, std::abs(int(x)));
            require(peak <= 32512, "opening range");
            b.feed(z.data(), Tile * RowBytes);
            stripes.opening(s, z.data());
            linear.update(s, row, z.data());
        }
        b.finish();
        linear.finish(p, f);
        sampleMemory();
    }
    p.tail([&](void *p, size_t n) { wire.get(p, n); });
    CHECK(wire.bytes == s.wire());
    if (!wire.pipe)
        wire.eof();
    Mixer mix = tr.afterZ();
    F r[32];
    require(verifyRounds(p, tr, mix, goal, r), "sumcheck");
    Tie tie(s, mix, r, goal);
    Affine affine(s.sim);
    IntegerChecks integers;
    vector<i16> io((s.inputs + s.outputs) * Slice * T), tmp(!wire.pipe && s.words > 1 ? Tile * T : 0);
    for (int l = 0; l < s.words; l++) {
        stripes.publicWord(s, l, pub, f, io.data());
        if (s.sim)
            tie.update(l, 0, s.inputs * Slice, io.data(), true);
        affine.begin(goal, io.data());
        Hash h("stream/replay/opening");
        for (int i = 0; i < s.n * Slice; i += Tile) {
            int rows = std::min(Tile, s.n * Slice - i);
            readStripe(s, wire, l, i, rows, z.data(), tmp.data());
            h.bytes(z.data(), rows * RowBytes);
            if (!s.sim && i < s.inputs * Slice)
                require(!memcmp(z.data(), io.data() + i * T,
                                std::min(rows, s.inputs * Slice - i) * RowBytes),
                        "input tie");
            tie.update(l, i, rows, z.data());
            affine.run<true>(i, rows, z.data());
            integers.update(z.data(), rows);
        }
        require(h.digest() == stripes.openings[l].digest(), "opening replay");
        affine.outputs(io.data() + s.inputs * Slice * T);
    }
    if (wire.pipe)
        wire.eof();
    require(tie.total == p.end, "transpose");
    integers.finish(goal);
    printf("VERIFIED commitment=1 projection=1 transpose=1 Gram=171 sums=18 IO=1\n");
}
