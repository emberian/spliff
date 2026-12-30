#pragma once
#include "cone.hpp"
#include "commit.hpp"
#include <memory>

// Sequential scratch keeps the previous round off the process heap. No
// descriptor, witness tile, V tile or private fixture seed goes to disk.
struct Spool {
    FILE *f;
    Spool() {
        char path[] = "pm60-spool-XXXXXX";
        int fd = mkstemp(path);
        check(fd != -1, "scratch");
        unlink(path);
        f = fdopen(fd, "w+b");
        check(f, "scratch stream");
    }
    Spool(const Spool &) = delete;
    ~Spool() { fclose(f); }
    void reset() { check(!fseek(f, 0, SEEK_SET), "seek scratch"); }
    template <class T> void put(const T *x, size_t n) {
        check(fwrite(x, sizeof(T), n, f) == n, "write scratch");
    }
    template <class T> void get(T *x, size_t n) { check(fread(x, sizeof(T), n, f) == n, "read scratch"); }
};

constexpr int PROJ = 128, MAX_T = 19;
using FoldRow = array<i32, MAX_T>;
using Pair = array<Slot, 2>;
struct Shape {
    int instances, k, t, lanes, blocks;
    Shape(const Cone &cone, int count, int arity) : instances(count), k(arity) {
        check((k == 256 || k == 1024) && count >= k && count <= 65536 && std::has_single_bit(unsigned(count)),
              "batch shape");
        t = k == 256 ? 18 : 19;
        lanes = count / k;
        blocks = (lanes * cone.rows + H - 1) / H;
    }
};

// One signed challenge per input column and response. Expand four bits
// at a time, accumulating 16 (or 8) simultaneous response coordinates.
struct Fold {
    int k, t;
    vector<FoldRow> alpha;
    vector<array<i8, 128>> grouped;
    Fold(const Shape &s, Digest seed) : k(s.k), t(s.t), alpha(k), grouped(k / 4) {
        Coins coins("alpha", seed);
        for (int i = 0; i < k; i++)
            for (int j = 0; j < t; j++) {
                int a = coins.byte();
                alpha[i][j] = a;
                grouped[i / 4][4 * j + i % 4] = a;
            }
    }
    void apply(const u64 *w, int first, int width, FoldRow *z, i32 gamma, bool init) const {
        par(L, [&](int l) {
            alignas(64) u32 bits[64];
            alignas(64) i32 acc[64][32]{};
            for (int j = first; j < first + width; j += 4) {
                u64 x[4];
                for (int d = 0; d < 4; d++)
                    x[d] = w[(j - first + d) * L + l];
                for (int b = 0; b < 64; b++)
                    bits[b] = ((x[0] >> b) & 1) | (((x[1] >> b) & 1) << 8) | (((x[2] >> b) & 1) << 16) |
                              (((x[3] >> b) & 1) << 24);
#if defined(__AVX512VNNI__)
                auto a = _mm512_loadu_si512(grouped[j / 4].data());
                auto d = _mm512_loadu_si512(grouped[j / 4].data() + 64);
                for (int b = 0; b < 64; b++) {
                    auto v = _mm512_set1_epi32(bits[b]);
                    _mm512_store_si512(acc[b], _mm512_dpbusd_epi32(_mm512_load_si512(acc[b]), v, a));
                    _mm512_store_si512(acc[b] + 16,
                                       _mm512_dpbusd_epi32(_mm512_load_si512(acc[b] + 16), v, d));
                }
#elif defined(__AVXVNNI__)
                for(int u=0;u<24;u+=8){
                    auto a=_mm256_loadu_si256((const __m256i*)(grouped[j/4].data()+4*u));
                    for(int b=0;b<64;b++){
                        auto p=(__m256i*)(acc[b]+u);
                        *p=_mm256_dpbusd_avx_epi32(*p,_mm256_set1_epi32(bits[b]),a);
                    }
                }
#else
                for(int b=0;b<64;b++)for(int d=0;d<4;d++)if(bits[b]>>(8*d)&1)
                    for(int a=0;a<t;a++)acc[b][a]+=alpha[j+d][a];
#endif
            }
            for (int b = 0; b < 64; b++)
                for (int a = 0; a < t; a++) {
                    auto &v = z[64 * l + b][a];
                    v = (init ? 0 : v) + gamma * acc[b][a];
                }
        });
    }
};
struct LeafInput {
    Digest seed;
    Slot claim{};
    vector<Slot> lambda, mu;
    Slot eta;
    LeafInput(const Fold &fold, const vector<u32> &g, Digest root) : seed(root) {
        int k = fold.k, t = fold.t;
        Coins coins("mix", seed);
        for (int j = 0; j < t; j++) {
            lambda.push_back(coins.slot());
            mu.push_back(coins.slot());
        }
        eta = coins.slot();
        vector<array<i64, MAX_T>> tmp(k);
        par(k, [&](int i) {
            for (int j = 0; j < k; j++)
                for (int a = 0; a < t; a++)
                    tmp[i][a] += i64(g[i * k + j]) * fold.alpha[j][a];
        });
        for (int i = 0; i < t; i++) {
            i64 v6 = 0;
            for (int a = 0; a < k; a++)
                v6 += i64(g[a * k + a]) * fold.alpha[a][i];
            claim = claim - scale(lambda[i] * eta, v6);
            for (int j = 0; j < t; j++) {
                i64 gram = 0;
                for (int a = 0; a < k; a++)
                    gram += i64(fold.alpha[a][i]) * tmp[a][j];
                claim = claim + scale(lambda[i] * mu[j], gram);
            }
        }
    }
    Pair mix(const FoldRow &r) const {
        Pair p;
        for (int j = 0; j < 8; j++) {
            i128 x = 0, y = 0;
            for (size_t i = 0; i < lambda.size(); i++) {
                x += i128(r[i]) * lambda[i].a[j];
                y += i128(r[i]) * mu[i].a[j];
            }
            p[0].a[j] = signed60(x);
            p[1].a[j] = subp(signed60(y), eta.a[j]);
        }
        return p;
    }
};

struct Stage {
    const Cone &cone;
    Shape shape;
    Backend &backend;
    const Key &key;
    Hash fixture{"fixture"}, tr{"prefix"};
    vector<FoldRow> z;
    Image cfold{};
    double commit_ms = 0, counts_ms = 0, fold_ms = 0;
    Stage(const Cone &c, const Shape &s, Backend &b, const Key &a, u64 fixture_id)
        : cone(c), shape(s), backend(b), key(a), z(H) {
        fixture.put(fixture_id);
        tr.put(cone.id);
        tr.put(shape.instances);
        tr.put(shape.k);
        tr.put(fixture_id);
    }

    std::unique_ptr<Fold> challenge;
    Digest output_hash{};
    void mix_tile(const LeafInput &leaf, int b, Pair *mixed, vector<u64> &w, vector<u64> &v,
                  vector<FoldRow> &vf) const {
        for (int j = 0; j < shape.k / PANEL; j++) {
            cone.tile(shape.lanes, b, j, fixture, w.data(), v.data(), nullptr);
            challenge->apply(v.data(), j * PANEL, PANEL, vf.data(), 1, j == 0);
        }
        par(H, [&](int i) { mixed[i] = leaf.mix(vf[i]); });
    }

    LeafInput run(Spool *table) {
        int k = shape.k, t = shape.t, p = k / PANEL, B = shape.blocks;
        vector<u64> w(PANEL * L), out(cone.outputs.size() * shape.instances / 64);
        vector<Image> c(PANEL);
        std::unique_ptr<Spool> images, projections;
        if (table) {
            images = std::make_unique<Spool>();
            projections = std::make_unique<Spool>();
        }
        double start = now();
        for (int b = 0; b < B; b++)
            for (int j = 0; j < p; j++) {
                cone.tile(shape.lanes, b, j, fixture, w.data(), nullptr, out.data());
                backend.commit(w.data(), c.data());
                tr.bind(c);
                if (images)
                    images->put(c.data(), PANEL);
            }
        tr.bind(out);
        Hash output("public-output");
        output.bind(out);
        output_hash = output.digest();
        vector<u64>().swap(out);
        Digest seed = tr.digest();
        commit_ms = now() - start;
        auto projection = [&](int row, u64 *signs) {
            Hash h("bin1");
            h.put(seed);
            h.fill(signs, L * 16, u64(row) * 2 * L * 8);
        };
        vector<u32> gram(k * k);
        vector<u64> signs(16 * L);
        vector<i32> y(PANEL * PROJ);
        auto project = [&](u32 *counts) {
            for (int l = 0; l < PROJ; l += 8) {
                projection(l, signs.data());
                backend.counts(w.data(), PANEL, signs.data(), 16, counts, false);
                for (int i = 0; i < PANEL; i++)
                    for (int h = 0; h < 8; h++)
                        y[i * PROJ + l + h] = int(counts[i * 16 + 2 * h]) - int(counts[i * 16 + 2 * h + 1]);
            }
        };
        {
            vector<u64> v(k * L);
            vector<u32> counts(k * k);
            for (int b = 0; b < B; b++) {
                for (int j = 0; j < p; j++) {
                    cone.tile(shape.lanes, b, j, fixture, w.data(), v.data() + j * PANEL * L, nullptr);
                    project(counts.data());
                    tr.bind(y);
                    if (projections)
                        projections->put(y.data(), y.size());
                }
                backend.counts(v.data(), k, v.data(), k, counts.data(), true);
                for (int i = 0; i < k * k; i++)
                    gram[i] += counts[i];
            }
        }
        tr.bind(gram);
        counts_ms = now() - start - commit_ms;
        challenge = std::make_unique<Fold>(shape, tr.digest());
        const Fold &fold = *challenge;
        Coins coins("block-mix", tr.digest());
        vector<int> gamma(B), beta(t);
        for (int &a : gamma)
            a = coins.byte();
        for (int &a : beta)
            a = coins.byte();
        vector<i64> weights(k);
        for (int j = 0; j < k; j++)
            for (int a = 0; a < t; a++)
                weights[j] += fold.alpha[j][a] * beta[a];
        if (table) {
            images->reset();
            projections->reset();
        }
        vector<u32> scratch(PANEL * 16);
        i128 target[RANK * D] = {};
        array<i64, PROJ> projected{};
        for (int b = 0; b < B; b++)
            for (int j = 0; j < p; j++) {
                cone.tile(shape.lanes, b, j, fixture, w.data(), nullptr, nullptr);
                if (table) {
                    images->get(c.data(), PANEL);
                    projections->get(y.data(), y.size());
                } else {
                    backend.commit(w.data(), c.data());
                    project(scratch.data());
                }
                fold.apply(w.data(), j * PANEL, PANEL, z.data(), gamma[b], false);
                for (int i = 0; i < PANEL; i++) {
                    i64 factor = gamma[b] * weights[j * PANEL + i];
                    for (int r = 0; r < RANK; r++)
                        for (int d = 0; d < D; d++)
                            target[r * D + d] += i128(c[i][r].a[d]) * factor;
                    for (int l = 0; l < PROJ; l++)
                        projected[l] += factor * y[i * PROJ + l];
                }
            }
        vector<i64> column(H);
        for (int i = 0; i < H; i++)
            for (int j = 0; j < t; j++)
                column[i] += i64(z[i][j]) * beta[j];
        cfold = action(key, column.data());
        for (int i = 0; i < RANK * D; i++)
            check(signed60(target[i]) == cfold[i / D].a[i % D], "V4 fold");
        for (int l = 0; l < PROJ; l += 8) {
            projection(l, signs.data());
            for (int j = 0; j < 8; j++) {
                i64 a = 0;
                for (int i = 0; i < H; i++) {
                    auto bit = [&](int s) { return int(signs[s * L + i / 64] >> (i % 64) & 1); };
                    a += column[i] * (bit(j * 2) - bit(j * 2 + 1));
                }
                check(a == projected[l + j], "V5 projection");
            }
        }
        tr.put(cfold);
        tr.bind(z);
        LeafInput leaf(fold, gram, tr.digest());
        if (table) {
            vector<FoldRow> vf(H);
            vector<Pair> mixed(H);
            vector<u64> v(PANEL * L);
            for (int b = 0; b < B; b++) {
                mix_tile(leaf, b, mixed.data(), w, v, vf);
                table->put(mixed.data(), H);
            }
        }
        fold_ms = now() - start - commit_ms - counts_ms;
        return leaf;
    }
};
