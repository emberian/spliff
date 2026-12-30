// Private R36 opening. Only the prover receives preimages. The verifier
// derives every size, matrix and linear functional from the public shape.
#include <cstdlib>
#include <spliff/outer_pcs.hpp>

extern "C" void spark_seed(uint8_t *);
extern "C" void spark_noise(int64_t *, size_t, uint32_t, uint32_t, const uint8_t *);
extern "C" bool spark_accept(const int64_t *, const int64_t *, size_t, uint64_t, uint64_t, uint64_t);
namespace {
using namespace spliff;
using K = K0_36;
using Slots = array<K, 8>;
using Seed = array<u8, 32>;
using Digits = vector<i64>;
using Vec = vector<K>;
using Image = vector<u64>;
constexpr int C = 7 * 256, Blind = 23, Root = 6, FinalRoot = 7;
constexpr int Base = 149, Planes = 5;
constexpr u64 P = (1ULL << 61) - 49663;
static_assert(149ULL * 149 * 149 * 149 * 149 > Q36);
// Magnitude limits of honest coefficients: a balanced base-85 digit or uniform
// blind, a balanced base-149 digit, and the l1 norm of one fold challenge
// (31 coefficients of magnitude 1, eight of 2 and one of 3).
constexpr i64 Small = 42, Digit = Base / 2, ChallengeL1 = 31 + 2 * 8 + 3;
// The same limits as squared l2 norms of one 64-coefficient ring.
constexpr u64 Small2 = 64 * Small * Small, Digit2 = 64 * Digit * Digit;
// The last of five base-149 planes of a centered residue is no larger than a digit.
static_assert(((((i64(Q36 / 2) + Digit) / Base + Digit) / Base + Digit) / Base + Digit) / Base <= Digit);
// Every fold challenge c satisfies |c(zeta)|^2 <= ColumnOp for all roots zeta of
// X^64 + 1, so ||c w|| <= 17 ||w|| and a difference of two challenges has
// operator norm at most 34. Of the 2^129.04 weight patterns over half pass,
// leaving more than 2^128 challenges per column.
constexpr u64 ColumnOp = 289;
// A row of m challenges also satisfies sum_j |c_j(zeta)|^2 <= row_op(m), which
// gives ||sum_j c_j w_j||^2 <= row_op(m) sum_j ||w_j||^2 by Cauchy-Schwarz.
// About 40% of rows of accepted columns pass on the first draw.
constexpr u64 row_op(int m) {
    constexpr int width[] = {2, 3, 4, 5, 6, 8, 12, 16, 24, 32};
    constexpr u64 limit[] = {356, 472, 580, 688, 790, 992, 1378, 1756, 2492, 3210};
    for (size_t i = 0; i < std::size(width); i++)
        if (width[i] == m)
            return limit[i];
    return 0;
}
// The terminal variance is at least alpha^2 = (Wide / WideDen)^2 times the largest
// squared shift, and rejection uses ln M = 12 / alpha + 1 / (2 alpha^2).
constexpr u64 Wide = 7, WideDen = 2;
constexpr u64 LogM = 24 * Wide * WideDen + WideDen * WideDen, LogMDen = 2 * Wide * Wide;
// Terminal columns end in uniform base-85 rings. Those beyond the commitment
// rank are the Module-LWE secret that hides the column images.
constexpr int LeafRank = 27, LeafSecret = 24, LeafBlind = LeafRank + LeafSecret;
void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("invalid opening");
}
// Prover-side facts that hold for every honest input. A violation ends the
// proof. It is never a reason to draw again.
void invariant(bool ok) {
    if (!ok)
        throw std::logic_error("opening invariant");
}
int lg(int n) { return std::bit_width(unsigned(n - 1)); }
constexpr int ceildiv(int n, int d) { return (n + d - 1) / d; }
K scalar(u64 x) {
    K v{};
    v.c[0] = x;
    return v;
}
K residue(const u64 *p) {
    K a;
    std::copy_n(p, 8, a.c.begin());
    return a;
}
Slots to_slots(const i64 *p) {
    u64 a[64];
    for (int i = 0; i < 64; i++)
        a[i] = q36_from_signed(p[i]);
    return ring36().poly_to_slots_k0(a);
}
// One independent stream for each 2,048-ring block. A single StreamMatrix36
// repeats its columns with that period, and two rings one period apart could
// then exchange contents without changing the image.
struct Key {
    static constexpr int Period = StreamMatrix36::SHARED_BLK_RINGS;
    static constexpr int Page = StreamMatrix36::PAGE;
    vector<StreamMatrix36> blocks;
    vector<std::shared_ptr<StreamMatrix36::Page>> pages;
    int cached_rank = 0;
    Key(int id, int rings, int rank_for_pages = 0) {
        require(id >= 0 && id < 4096 && rings > 0);
        static std::mutex lock;
        static std::unordered_map<int, StreamMatrix36> pool;
        blocks.resize((rings + Period - 1) / Period);
        {
            std::lock_guard<std::mutex> guard(lock);
            for (size_t b = 0; b < blocks.size(); b++) {
                int key_id = id + 4096 * int(b);
                auto it = pool.find(key_id);
                if (it == pool.end())
                    it = pool.emplace(key_id, StreamMatrix36("sparkprove/r36/matrix/v4", key_id)).first;
                blocks[b] = it->second;
            }
        }
        if (rank_for_pages > 0) {
            cached_rank = rank_for_pages;
            int total_pages = (rings + Page - 1) / Page;
            pages.resize(total_pages);
            for (int pg = 0; pg < total_pages; pg++) {
                int r0 = pg * Page;
                int blk_idx = r0 / Period;
                int local_r0 = r0 % Period;
                pages[pg] = blocks[blk_idx].page(local_r0, Page, rank_for_pages);
            }
        }
    }
    void expand(int k, int r, u64 *out) const { blocks[r / Period].expand_poly(k, r % Period, out); }
    inline const Slots &cached_slots(int r, int k) const {
        return pages[r / Page]->slots[(r % Page) * cached_rank + k];
    }
};
Seed secret() {
    Seed s;
    spark_seed(s.data());
    return s;
}
void randomize(i64 *v, int n) {
    CdtGaussianSampler r(secret());
    for (int i = 0; i < n; i++) {
        u64 x;
        do {
            x = u64(r.next_u128());
        } while (x >= UINT64_MAX / 85 * 85);
        v[i] = i64(x % 85) - Small;
    }
}
// Each plane is a complete coefficient ring. The top limb is kept as
// an integer, never narrowed or silently reduced on a large fold.
void split(i64 x, i64 *out, int planes, int base) {
    for (int i = 0; i < planes - 1; i++) {
        i64 d = x % base;
        if (d > base / 2)
            d -= base;
        if (d < -base / 2)
            d += base;
        out[64 * i] = d;
        x = (x - d) / base;
    }
    out[64 * (planes - 1)] = x;
}
void pack(const K *v, i64 *out) {
    Slots a;
    std::copy_n(v, 8, a.begin());
    u64 p[64];
    ring36().k0_slots_to_poly(a, p);
    for (int j = 0; j < 64; j++)
        split(p[j] > Q36 / 2 ? i64(p[j]) - i64(Q36) : i64(p[j]), out + j, Planes, Base);
}
void pack_image(const Image &img, i64 *out) {
    for (size_t j = 0; j < img.size() / 64; j++) {
        Slots s;
        for (int i = 0; i < 8; i++)
            s[i] = residue(&img[64 * j + 8 * i]);
        pack(s.data(), out + 64 * j * Planes);
    }
}
// Postpone reduction until the complete inner product is accumulated.
// Even 2^20 products have fewer than 2^95 in any convolution limb.
struct Dot {
    u128 limbs[15] = {};
    inline void add(const K &a, const u64 *b) {
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                limbs[i + j] += u128(a.c[i]) * b[j];
    }
    K value() const {
        K x{};
        for (int j = 0; j < 7; j++)
            x.c[j] = q36_reduce(limbs[j] + u128(OMEGA36) * q36_reduce(limbs[j + 8]));
        x.c[7] = q36_reduce(limbs[7]);
        return x;
    }
};
// Stream matrix rows directly into slot accumulators. The singleton
// response has a much larger range than a digit and stays all-integer.
template <typename T>
Image commit(int id, const T *x, int m, int h, int rank, bool sparse, bool cache_pages = true) {
    const Key matrix(id, h, cache_pages ? rank : 0);
    const int workers = std::min(12, h), width = m * rank * 8;
    vector<Vec> parts(workers, Vec(width));
    par_for(workers, [&](int tid) {
        vector<Dot> sums(width);
        vector<Slots> columns(m);
        vector<int> active(m);
        u64 raw[64];
        for (int r = tid * h / workers; r < (tid + 1) * h / workers; r++) {
            int count = 0;
            for (int j = 0; j < m; j++) {
                const T *p = x + 64 * (j * h + r);
                if (sparse && std::all_of(p, p + 64, [](T v) { return !v; }))
                    continue;
                active[count++] = j;
                u64 poly[64];
                for (int i = 0; i < 64; i++)
                    poly[i] = q36_from_signed(p[i]);
                columns[j] = ring36().poly_to_slots_k0(poly);
            }
            if (!count)
                continue;
            if (cache_pages) {
                for (int k = 0; k < rank; k++) {
                    const Slots &sl = matrix.cached_slots(r, k);
                    for (int i = 0; i < count; i++) {
                        const int j = active[i];
                        for (int s = 0; s < 8; s++)
                            sums[(j * rank + k) * 8 + s].add(columns[j][s], sl[s].c.data());
                    }
                }
            } else {
                for (int k = 0; k < rank; k++) {
                    matrix.expand(k, r, raw);
                    for (int i = 0; i < count; i++) {
                        const int j = active[i];
                        for (int s = 0; s < 8; s++)
                            sums[(j * rank + k) * 8 + s].add(columns[j][s], raw + 8 * s);
                    }
                }
            }
        }
        for (int i = 0; i < width; i++)
            parts[tid][i] = sums[i].value();
    });
    Image image(width * 8);
    for (int i = 0; i < width; i++) {
        K sum{};
        for (auto &part : parts)
            sum = sum + part[i];
        std::copy_n(sum.c.data(), 8, &image[i * 8]);
    }
    return image;
}

// Only the deferred roots have strictly base-85 inputs. Use pre-cached 12-bit
// Toeplitz limb pages (`prepare_limbs`) + batched Apple AMX `cblas_sgemm` across
// 256-ring pages (`commit_amx`), avoiding per-ring key expansion and NTT inversion.
Image bind_amx(int id, const i8 *x, int h, int rank, bool sparse) {
    static_assert(64 * 4095 * Small < (1 << 24));
    require(rank == Root || rank == FinalRoot);
    const Key matrix(id, h);
    vector<i64> sum(size_t(rank) * 64, 0);
    constexpr int Page = StreamMatrix36::PAGE;
    for (int first = 0; first < h; first += Page) {
        int n = std::min(Page, h - first);
        const auto &blk = matrix.blocks[first / Key::Period];
        int local_first = first % Key::Period;
        auto p = blk.page(local_first, Page, rank);
        blk.prepare_limbs(*p);
        if (sparse) {
            bool any = false;
            for (int i = 0; i < n * 64; i++) {
                if (x[first * 64 + i] != 0) {
                    any = true;
                    break;
                }
            }
            if (!any)
                continue;
        }
        StreamMatrix36::commit_amx(*p, x + size_t(first) * 64, n, 1, sum);
    }
    Image image(rank * 64);
    for (int k = 0; k < rank; k++) {
        u64 poly[64];
        for (int d = 0; d < 64; d++) {
            i64 v = sum[(k * 8 + d % 8) * 8 + d / 8];
            poly[d] = q36_from_signed(v);
        }
        auto slots = ring36().poly_to_slots_k0(poly);
        for (int s = 0; s < 8; s++)
            std::copy_n(slots[s].c.data(), 8, &image[k * 64 + 8 * s]);
    }
    return image;
}
struct Wire {
    bool prove, sparse;
    BitReader in;
    BitWriter out;
#ifdef SPARK_PLANE_LIFT
    Hash tr{"sparkprove/r36/cascade/v5"};
#else
    Hash tr{"sparkprove/r36/cascade/v4"};
#endif
    double start = now_ms();
    Wire(bool p, bool ct, const u8 *seed, u8 *bytes, size_t n)
        : prove(p), sparse(p && !ct), in(bytes, n) {
        tr.bytes(seed, 32);
    }
    void profile(const char *tag) const {
        if (std::getenv("CONE_PROFILE"))
            fprintf(stderr, "cap=%s bytes=%zu ms=%.3f\n", tag, prove ? out.buf.size() : in.byte_pos,
                    now_ms() - start);
    }
    void field(u64 *a, int n) {
        if (prove)
            out.put_u36_vec(a, n);
        else
            require(in.get_u36_vec(a, n));
        tr.bytes(a, n * sizeof(u64));
    }
    void send(K &x) { field(x.c.data(), 8); }
    Image image(int id, const i64 *x, int m, int h, int rank) {
        Image v(m * rank * 64);
        if (prove)
            v = commit(id, x, m, h, rank, sparse);
        field(v.data(), int(v.size()));
        return v;
    }
    K coin(const char *tag, int j = 0) const { return sample_k0_36(tr, tag, j); }
};
using Alpha = vector<Slots>;
Alpha coins(const Wire &t, int id, int rank) {
    Alpha a(rank);
    for (int i = 0; i < rank * 8; i++)
        a[i / 8][i % 8] = t.coin("matrix", id * 4096 + i);
    return a;
}
void project(int id, int n, const Alpha &alpha, K *dst) {
    const int rank = int(alpha.size());
    const Key matrix(id, n);
    par_for(n, [&](int r) {
        Dot dot[8];
        u64 raw[64];
        for (int k = 0; k < rank; k++) {
            matrix.expand(k, r, raw);
            for (int s = 0; s < 8; s++)
                dot[s].add(alpha[k][s], raw + 8 * s);
        }
        for (int s = 0; s < 8; s++)
            dst[r * 8 + s] = dot[s].value();
    });
}
struct Form {
    Vec q;
    K target{};
    explicit Form(int rings = 0) : q(8 * rings) {}
    void plane(int r, int s, K x, int planes = Planes, int radix = Base) {
        for (int d = 0; d < planes; d++) {
            int j = (r + d) * 8 + s;
            q[j] = q[j] + x;
            x = x.scale(radix);
        }
    }
    void bind(const Wire &t, int id, int r, int len, const u64 *image, int rank = Root) {
        auto a = coins(t, id, rank);
        project(id, len, a, &q[r * 8]);
        for (int j = 0; j < rank * 8; j++)
            target = target + a[j / 8][j % 8] * residue(image + 8 * j);
    }
};

#ifdef SPARK_PLANE_LIFT
#include "plane_lift.hpp"
#else
// Cross-field equality. For each of the three F_p components, split
// canonical weights, the target and p into eleven radix-64 limbs.
//    sum x_j w_{ji} - target_i - p_i quotient + carry_i = 64 carry_{i+1}
// Both outside carries are zero. Quotient and internal carries are hidden
// in the first column commitment before the random equation batch.
constexpr int Limbs = 11, Reps = 5, Checks = 3 * Limbs;
constexpr int Aux = ceildiv(Checks * 5, 64), Pad = Planes;
constexpr i64 Top = 4000000;
constexpr i64 MaxAux = Top * 42 + (85LL * 85 * 85 * 85 - 1) / 2;
static_assert(2000000LL * 42 * 63 + MaxAux * (63 + 65) + 63 < i64(Q36 / 2));
constexpr u64 limb(u64 x, int i) { return (x >> (6 * i)) & 63; }
struct Bridge {
    int count, prefix, last_digits, digits, rings;
    const u64 *images, *raw_weights, *target;
    vector<array<u64, 3>> weights;
    Digits witness;
    Bridge(const Wire &io, const i8 *x, const u64 *img, const u64 *w, const u64 *v, int cnt, int n, int folded)
        : count(cnt), prefix(n - 2 * folded), last_digits(3 * prefix + 5 * folded),
          digits(cnt * (10 * C + 64 * Blind) + last_digits + 64 * Blind),
          rings(digits / 64 + Aux + Pad), images(img), raw_weights(w), target(v) {
        require(prefix >= 0 && folded > 0 && digits % 64 == 0 && digits <= 2000000);
        if (!io.prove)
            return;
        weights.resize(digits);
        par_for(count + 1, [&](int i) {
            auto *dst = &weights[i * (10 * C + 64 * Blind)];
            for (int j = 0; j < (i < count ? C : prefix + folded); j++) {
                int l = i < count ? 10 : (j < prefix ? 3 : 5);
                auto y = w + 3 * (i * C + j);
                for (int c = 0; c < 3; c++) {
                    u64 a = y[c];
                    for (int k = 0; k < l; k++) {
                        dst[k][c] = a;
                        u128 t = u128(a) * 85;
                        u64 s = (u64(t) & ((1ULL << 61) - 1)) + u64(t >> 61) * 49663;
                        a = s >= P ? s - P : s;
                    }
                }
                dst += l;
            }
        });
        witness.resize(rings * 64);
        std::copy_n(x, digits, witness.begin());
        for (int c = 0; c < 3; c++) {
            i128 total = -i128(target[c]);
            array<i64, Limbs> sums{};
            for (int j = 0; j < digits; j++) {
                if (io.sparse && !x[j])
                    continue;
                auto a = weights[j][c];
                total += i128(a) * x[j];
                for (int i = 0; i < Limbs; i++)
                    sums[i] += i64(limb(a, i)) * x[j];
            }
            // An inconsistent witness still yields a transcript. The
            // verifier derives the expected zero residual independently.
            i64 quotient = i64(total / P), carry = 0;
            for (int i = 0; i < Limbs; i++) {
                i64 z = i ? carry : quotient;
                auto dst = &witness[digits + 5 * (c * Limbs + i)];
                dst[4] = z / Top;
                z %= Top;
                for (int k = 0; k < 4; k++) {
                    dst[k] = ((z % 85 + 127) % 85) - 42;
                    z = (z - dst[k]) / 85;
                }
                require(!z && std::abs(dst[4]) <= 42);
                carry = (sums[i] - i64(limb(target[c], i)) - i64(limb(P, i)) * quotient + carry) / 64;
            }
        }
        // Independent post-commitment multipliers check the zero constant
        // coordinate of each lift pad. Its seven other coordinates are fresh.
        Hash h("sparkprove/r36/lift/v4");
        h.put(secret());
        Slots pad;
        for (int i = 0; i < 8; i++) {
            pad[i] = sample_k0_36(h, "pad", i);
            pad[i].c[0] = 0;
        }
        pack(pad.data(), &witness[digits + Aux * 64]);
    }
    Form equations(Wire &t) const {
        Form f(rings);
        const int stride_r = C * 10 / 64 + Blind;
        const int data_rings = digits / 64;
        vector<Alpha> bind_alphas(count + 1);
        vector<Key> bind_keys;
        bind_keys.reserve(count + 1);
        for (int i = 0; i <= count; i++) {
            int r0 = i * stride_r;
            int len = i < count ? stride_r : data_rings - r0;
            int rank = i < count ? Root : FinalRoot;
            bind_alphas[i] = coins(t, i, rank);
            bind_keys.emplace_back(i, len);
            const u64 *img = images + i * 64 * Root;
            for (int j = 0; j < rank * 8; j++)
                f.target = f.target + bind_alphas[i][j / 8][j % 8] * residue(img + 8 * j);
        }
        par_for(data_rings, [&](int r) {
            int i = std::min(count, r / stride_r);
            int local_r = r - i * stride_r;
            Dot dot[8];
            u64 raw[64];
            const auto &alpha = bind_alphas[i];
            const auto &mat = bind_keys[i];
            const int rank = int(alpha.size());
            for (int k = 0; k < rank; k++) {
                mat.expand(k, local_r, raw);
                for (int s = 0; s < 8; s++)
                    dot[s].add(alpha[k][s], raw + 8 * s);
            }
            for (int s = 0; s < 8; s++)
                f.q[r * 8 + s] = dot[s].value();
        });

        if (!t.prove) {
            array<array<u64, Checks>, Reps> betas;
            array<array<u64, Aux * 64>, Reps> extras{};
            array<K, Reps> lift{};
            array<u64, Reps> pad_weight{};
            for (int rep = 0; rep < Reps; rep++) {
                for (int i = 0; i < Checks; i++)
                    betas[rep][i] = t.coin("limb equation", rep * Checks + i).c[0];
                for (int c = 0; c < 3; c++)
                    for (int i = 0; i < Limbs; i++) {
                        int j = c * Limbs + i;
                        lift[rep].c[0] = q36_add(lift[rep].c[0], q36_mul(betas[rep][j], limb(target[c], i)));
                        auto add = [&](int index, i64 scale) {
                            const u64 a = q36_mul(betas[rep][j], q36_from_signed(scale));
                            constexpr u64 power[] = {1, 85, 85 * 85, 85 * 85 * 85, Top};
                            for (int k = 0; k < 5; k++)
                                extras[rep][5 * index + k] =
                                    q36_add(extras[rep][5 * index + k], q36_mul(a, power[k]));
                        };
                        add(c * Limbs, -i64(limb(P, i)));
                        if (i)
                            add(j, 1);
                        if (i + 1 < Limbs)
                            add(j + 1, -64);
                    }
                pad_weight[rep] = t.coin("zero trace", rep).c[0];
            }
            for (auto &v : lift)
                t.field(v.c.data() + 1, 7);
            array<K, Reps> mu;
            for (int rep = 0; rep < Reps; rep++) {
                mu[rep] = t.coin("combine lifts", rep);
                f.plane(data_rings + Aux, rep, mu[rep].scale(pad_weight[rep]));
                f.target = f.target + mu[rep] * lift[rep];
            }
            constexpr u64 pow85[10] = {
                1ULL,
                85ULL,
                7225ULL,
                614125ULL,
                52200625ULL,
                4437053125ULL,
                377149515625ULL,
                32057708828125ULL,
                2724905250390625ULL,
                231616946283203125ULL,
            };
            auto mul_p61 = [](u64 a, u64 b) -> u64 {
                u128 prod = u128(a) * b;
                u128 y = (prod & ((1ULL << 61) - 1)) + (prod >> 61) * 49663;
                u64 s = u64(y & ((1ULL << 61) - 1)) + u64(y >> 61) * 49663;
                return s >= P ? s - P : s;
            };
            const int total_r = data_rings + Aux;
            par_for(total_r, [&](int r) {
                array<u64, 64> v_rep[Reps];
                if (r >= data_rings) {
                    int off = (r - data_rings) * 64;
                    for (int rep = 0; rep < Reps; rep++)
                        std::copy_n(&extras[rep][off], 64, v_rep[rep].data());
                } else {
                    int blk = std::min(count, r / stride_r);
                    int in_blk_dig = (r - blk * stride_r) * 64;
                    int active_lim = blk < count ? 10 * C : last_digits;
                    if (in_blk_dig >= active_lim)
                        return;
                    for (int rep = 0; rep < Reps; rep++)
                        v_rep[rep].fill(0);
                    for (int j = 0; j < 64 && in_blk_dig + j < active_lim; j++) {
                        int d_idx = in_blk_dig + j;
                        bool z = blk == count && d_idx >= 3 * prefix;
                        int l = blk < count ? 10 : (z ? 5 : 3);
                        int off = z ? d_idx - 3 * prefix : d_idx;
                        int w_idx = (z ? prefix : 0) + off / l;
                        int p_idx = off % l;
                        const u64 *src = raw_weights + 3 * (blk * C + w_idx);
                        u64 wc0 = p_idx ? mul_p61(src[0], pow85[p_idx]) : src[0];
                        u64 wc1 = p_idx ? mul_p61(src[1], pow85[p_idx]) : src[1];
                        u64 wc2 = p_idx ? mul_p61(src[2], pow85[p_idx]) : src[2];
                        u64 z0 = 0, z1 = 0, z2 = 0, z3 = 0, z4 = 0;
                        const u64 wcs[3] = {wc0, wc1, wc2};
                        for (int c = 0; c < 3; c++) {
                            u64 val = wcs[c];
                            int base_i = Limbs * c;
                            for (int i = 0; i < Limbs; i++) {
                                u64 lb = (val >> (6 * i)) & 63;
                                if (!lb)
                                    continue;
                                int bi = base_i + i;
                                z0 += lb * betas[0][bi];
                                z1 += lb * betas[1][bi];
                                z2 += lb * betas[2][bi];
                                z3 += lb * betas[3][bi];
                                z4 += lb * betas[4][bi];
                            }
                        }
                        v_rep[0][j] = q36_reduce(z0);
                        v_rep[1][j] = q36_reduce(z1);
                        v_rep[2][j] = q36_reduce(z2);
                        v_rep[3][j] = q36_reduce(z3);
                        v_rep[4][j] = q36_reduce(z4);
                    }
                }
                Slots s_rep[Reps];
                for (int rep = 0; rep < Reps; rep++)
                    s_rep[rep] = ring36().vec64_to_k0_dual(v_rep[rep].data());
                for (int s = 0; s < 8; s++) {
                    Dot dot;
                    for (int rep = 0; rep < Reps; rep++)
                        dot.add(mu[rep], s_rep[rep][s].c.data());
                    f.q[8 * r + s] = f.q[8 * r + s] + dot.value();
                }
            });
            return f;
        }

        const int total_r = digits / 64 + Aux;
        Vec row(8 * total_r);
        par_for(total_r, [&](int r) {
            auto v = to_slots(&witness[64 * r]);
            std::copy(v.begin(), v.end(), row.begin() + 8 * r);
        });
        // Lift each independent scalar equation into K via the dual
        // transform. Only the masked nonconstant coordinates travel.
        array<array<u64, Checks>, Reps> betas;
        array<array<u64, Aux * 64>, Reps> extras{};
        array<Vec, Reps> dual;
        array<K, Reps> lift{};
        array<u64, Reps> pad_weight{};
        for (int rep = 0; rep < Reps; rep++) {
            for (int i = 0; i < Checks; i++)
                betas[rep][i] = t.coin("limb equation", rep * Checks + i).c[0];
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < Limbs; i++) {
                    int j = c * Limbs + i;
                    lift[rep].c[0] = q36_add(lift[rep].c[0], q36_mul(betas[rep][j], limb(target[c], i)));
                    auto add = [&](int index, i64 scale) {
                        const u64 a = q36_mul(betas[rep][j], q36_from_signed(scale));
                        constexpr u64 power[] = {1, 85, 85 * 85, 85 * 85 * 85, Top};
                        for (int k = 0; k < 5; k++)
                            extras[rep][5 * index + k] =
                                q36_add(extras[rep][5 * index + k], q36_mul(a, power[k]));
                    };
                    add(c * Limbs, -i64(limb(P, i)));
                    if (i)
                        add(j, 1);
                    if (i + 1 < Limbs)
                        add(j + 1, -64);
                }
            pad_weight[rep] = t.coin("zero trace", rep).c[0];
            dual[rep].resize(row.size());
        }
        const int workers = std::min(12, total_r);
        vector<array<Dot, Reps>> sums(workers);
        par_for(workers, [&](int tid) {
            for (int r = tid * total_r / workers; r < (tid + 1) * total_r / workers; r++) {
                array<u64, 64> v_rep[Reps];
                if (64 * r >= digits) {
                    int off = 64 * r - digits;
                    for (int rep = 0; rep < Reps; rep++)
                        std::copy_n(&extras[rep][off], 64, v_rep[rep].data());
                } else {
                    for (int j = 0; j < 64; j++) {
                        auto w = weights[r * 64 + j];
                        u64 z0 = 0, z1 = 0, z2 = 0, z3 = 0, z4 = 0;
                        for (int c = 0; c < 3; c++) {
                            u64 val = w[c];
                            int base_i = Limbs * c;
                            for (int i = 0; i < Limbs; i++) {
                                u64 lb = (val >> (6 * i)) & 63;
                                if (!lb)
                                    continue;
                                int bi = base_i + i;
                                z0 += lb * betas[0][bi];
                                z1 += lb * betas[1][bi];
                                z2 += lb * betas[2][bi];
                                z3 += lb * betas[3][bi];
                                z4 += lb * betas[4][bi];
                            }
                        }
                        v_rep[0][j] = q36_reduce(z0);
                        v_rep[1][j] = q36_reduce(z1);
                        v_rep[2][j] = q36_reduce(z2);
                        v_rep[3][j] = q36_reduce(z3);
                        v_rep[4][j] = q36_reduce(z4);
                    }
                }
                for (int rep = 0; rep < Reps; rep++) {
                    auto s = ring36().vec64_to_k0_dual(v_rep[rep].data());
                    std::copy(s.begin(), s.end(), dual[rep].begin() + 8 * r);
                    for (int k = 0; k < 8; k++)
                        sums[tid][rep].add(s[k], row[8 * r + k].c.data());
                }
            }
        });
        for (int rep = 0; rep < Reps; rep++) {
            K full{};
            for (int tid = 0; tid < workers; tid++)
                full = full + sums[tid][rep].value();
            u64 pad = pad_weight[rep];
            for (int i = 0; i < Planes; i++) {
                full = full + to_slots(&witness[digits + (Aux + i) * 64])[rep].scale(pad);
                pad = q36_mul(pad, Base);
            }
            for (int i = 1; i < 8; i++)
                lift[rep].c[i] = full.c[i];
        }
        for (auto &v : lift)
            t.field(v.c.data() + 1, 7);
        array<K, Reps> mu;
        for (int rep = 0; rep < Reps; rep++) {
            mu[rep] = t.coin("combine lifts", rep);
            f.plane(digits / 64 + Aux, rep, mu[rep].scale(pad_weight[rep]));
            f.target = f.target + mu[rep] * lift[rep];
        }
        par_for(int(row.size() / 8), [&](int r) {
            for (int j = 8 * r; j < 8 * r + 8; j++) {
                Dot dot;
                for (int rep = 0; rep < Reps; rep++)
                    dot.add(mu[rep], dual[rep][j].c.data());
                f.q[j] = f.q[j] + dot.value();
            }
        });
        return f;
    }
};

#endif

struct Layout {
    int id, m, h, rank, dz, rows, slots, vars, nmask, maskrings, n, off, cm, ev, next;
    bool leaf;
    Layout(int step, int rings, int columns, int kb, int nd)
        : id(100 + 4 * step), m(columns), h(ceildiv(rings, m)), rank(kb), dz(nd), rows(lg(h)),
          slots(rows + 3), vars(slots + lg(m)), nmask(nd ? 2 * vars : slots + vars),
          maskrings(ceildiv(nmask, 8) * Planes), n(h + (nd ? 1 : maskrings + LeafBlind)), off(n * dz),
          cm(m * rank * Planes + maskrings + Blind), ev(m * Planes + Blind), next(off + cm + ev),
          leaf(!nd) {}
};
struct End {
    Vec er, es, ec, mask;
    K coeff{}, claim{};
};
using Challenges = vector<array<i8, 64>>;
// c(X) c(1/X) in Z[X]/(X^64+1). At a root zeta of X^64+1 its value is |c(zeta)|^2.
using Gram = array<i128, 64>;
Gram gram(const array<i8, 64> &c) {
    Gram g{};
    for (int a = 0; a < 64; a++)
        for (int b = 0; c[a] && b < 64; b++)
            if (a >= b)
                g[a - b] += c[a] * c[b];
            else
                g[a - b + 64] -= c[a] * c[b];
    return g;
}
// g is fixed by X -> 1/X, so every g(zeta) is real and g(zeta)^8 = (g^8)(zeta)
// is at most the l1 norm of g^8. That norm being at most limit^8 therefore
// bounds g at every root, in integers and without rounding. A coefficient of
// g^k is an average of g(zeta)^k over the roots. Callers keep g(zeta) below
// 64 * ColumnOp, so no partial sum reaches 2^122.
bool below(Gram g, u64 limit) {
    for (int round = 0; round < 3; round++) {
        Gram sq{};
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++)
                if (i + j < 64)
                    sq[i + j] += g[i] * g[j];
                else
                    sq[i + j - 64] -= g[i] * g[j];
        g = sq;
    }
    u128 l1 = 0, cap = 1;
    for (i128 v : g)
        l1 += u128(v < 0 ? -v : v);
    for (int i = 0; i < 8; i++)
        cap *= limit;
    return l1 <= cap;
}
static_assert(u128(ChallengeL1) * ChallengeL1 <= 64 * ColumnOp);
// Counters separate rows and candidates. Each loop stops at its first accepted
// draw, which depends on the transcript alone.
Challenges draw(const Hash &tr, int m) {
    const u64 row = row_op(m);
    require(row && m <= 64);
    Challenges a(m);
    vector<Gram> grams(m);
    for (int epoch = 0;; epoch++) {
        require(epoch < 256);
        vector<int> failed(m);
        auto sample_col = [&](int i) {
            for (int attempt = 0; attempt < 256; attempt++) {
                a[i] = sample_challenge_c64(tr, "fold", (epoch << 14) | (attempt << 6) | i);
                i64 l1 = 0;
                for (i8 c : a[i])
                    l1 += std::abs(c);
                grams[i] = gram(a[i]);
                if (l1 == ChallengeL1 && below(grams[i], ColumnOp))
                    return;
            }
            failed[i] = 1;
        };
        if (m >= 8)
            par_for(m, sample_col);
        else
            for (int i = 0; i < m; i++)
                sample_col(i);
        Gram total{};
        for (int i = 0; i < m; i++) {
            require(!failed[i]);
            for (int k = 0; k < 64; k++)
                total[k] += grams[i][k];
        }
        if (below(total, row))
            return a;
    }
}
u64 ring_norm(const i64 *x) {
    u128 sum = 0;
    for (int k = 0; k < 64; k++)
        sum += u128(i128(x[k]) * x[k]);
    return sum > UINT64_MAX ? UINT64_MAX : u64(sum);
}
// Smallest integer whose square is at least x.
u64 root_up(u128 x) {
    u64 r = u64(std::sqrt(double(x)));
    while (u128(r) * r < x)
        r++;
    while (r && u128(r - 1) * (r - 1) >= x)
        r--;
    return r;
}
Digits fold(const Digits &w, int n, const Challenges &a, bool sparse) {
    Digits z(n * 64);
    par_for(n, [&](int r) {
        for (size_t j = 0; j < a.size(); j++) {
            auto x = &w[64 * (j * n + r)];
            if (sparse && std::all_of(x, x + 64, [](i64 v) { return !v; }))
                continue;
            negacyclic_mul64_i64(a[j].data(), x, &z[64 * r]);
        }
    });
    return z;
}
struct Hop : Layout {
    Digits w, raw;
    Vec masks;
    Image t, cm_root, ev_root;
    End end;
    Challenges a;
    // Public limits on squared l2 norms: `in` per ring of the input vector,
    // `sum[r]` for ring r summed over the columns. The terminal response
    // variance follows from them.
    vector<u64> in, sum;
    u64 var = 0;
    u128 shift = 0;
    int threes = 0, twos = 0;
    explicit Hop(Layout l) : Layout(l) {}
    // Limit on the squared norm of ring r of column j: input rings first,
    // then the packed terminal mask planes, then uniform blinds.
    u64 limit(int j, int r) const {
        if (r < h) {
            size_t i = size_t(j) * h + r;
            return i < in.size() ? in[i] : 0;
        }
        return leaf && r < h + maskrings ? Digit2 : Small2;
    }
    // Ring r of fold(w, n, a) has squared norm at most row_op(m) * sum[r] for
    // every accepted challenge row. Returns the limits of the rings of `raw`:
    // each balanced division by the base adds at most a ring of digits to the
    // norm before dividing it. At the leaf the same bound, summed over the
    // rings, limits the squared shift. The response variance is the smallest
    // value of the sampler's schedule that is at least alpha^2 times that
    // limit, whatever the witness and the challenge.
    vector<u64> bound(vector<u64> limits) {
        in = std::move(limits);
        sum.assign(n, 0);
        for (int j = 0; j < m; j++)
            for (int r = 0; r < n; r++)
                sum[r] += limit(j, r);
        const u64 row = row_op(m);
        require(row);
        vector<u64> out;
        if (!leaf) {
            out.assign(next, Digit2);
            for (int r = 0; r < n; r++) {
                u64 norm = root_up(u128(row) * sum[r]);
                for (int i = 0; i + 1 < dz; i++)
                    norm = (norm + 8 * Digit + Base - 1) / Base;
                require(norm < (1ULL << 31));
                out[r * dz + dz - 1] = norm * norm;
            }
            std::fill_n(out.begin() + off + cm - Blind, Blind, Small2);
            std::fill_n(out.begin() + next - Blind, Blind, Small2);
            return out;
        }
        for (u64 v : sum)
            shift += u128(row) * v;
        const u128 need = (shift * Wide * Wide + WideDen * WideDen - 1) / (WideDen * WideDen);
        // Radix-three steps first, then at most six radix-two steps.
        for (int a = 0; a <= 24; a++) {
            u128 v = 64;
            for (int i = 0; i < a; i++)
                v = 9 * v + 64;
            for (int b = 0; b <= 6; b++, v = 4 * v + 64)
                if (v >= need && v < (u128(1) << 62) && (!var || v < var))
                    var = u64(v), threes = a, twos = b;
        }
        // Covered, and fourteen standard deviations stay below q/2.
        require(var && u128(var) * WideDen * WideDen >= shift * Wide * Wide &&
                196 * u128(var) < u128(Q36 / 2) * (Q36 / 2));
        return out;
    }
    // The commitment root includes the zero-sum mask before any
    // coefficient of this step's linear combination is drawn.
    void bind(Wire &io, const Digits &x) {
        if (io.prove) {
            w.resize(m * n * 64);
            masks.resize((leaf ? m : 1) * maskrings / Planes * 8);
            Hash random("sparkprove/r36/libra/v4");
            random.put(secret());
            for (size_t j = 0; j < masks.size(); j++)
                masks[j] = sample_k0_36(random, "coefficient", j);
            for (int j = 0; j < m; j++) {
                int start = j * h * 64;
                i64 *dst = &w[j * n * 64];
                if (start < int(x.size()))
                    std::copy_n(&x[start], std::min(h * 64, int(x.size()) - start), dst);
                if (leaf)
                    for (int b = 0; b < maskrings / Planes; b++)
                        pack(&masks[(j * (maskrings / Planes) + b) * 8], dst + (h + b * Planes) * 64);
                const int blind = leaf ? LeafBlind : 1;
                randomize(dst + (n - blind) * 64, blind * 64);
                for (int r = 0; r < n; r++)
                    invariant(ring_norm(dst + r * 64) <= limit(j, r));
            }
        }
        if (leaf) {
            t = io.image(id, w.data(), m, n, rank);
        } else {
            if (io.prove) {
                raw.resize(next * 64);
                auto c = commit(id, w.data(), m, n, rank, io.sparse);
                auto dst = raw.data() + off * 64;
                pack_image(c, dst);
                for (int b = 0; b < maskrings / Planes; b++)
                    pack(&masks[b * 8], dst + (m * rank + b) * Planes * 64);
                randomize(dst + (cm - Blind) * 64, Blind * 64);
            }
            cm_root = io.image(id + 1, io.prove ? &raw[off * 64] : nullptr, 1, cm, Root);
        }
    }
    // Row first, then the eight slots, then the column. This leaves
    // each column's ring evaluation in place at the row boundary.
    void reduce(Wire &io, Form f) {
        const int count = 1 << lg(m), height = 1 << rows, width = 1 << vars;
        Vec q, p, eval;
        if (io.prove) {
            q.resize(width);
            for (int j = 0; j < m; j++)
                for (int r = 0; r < h && 8 * (j * h + r) < int(f.q.size()); r++)
                    for (int s = 0; s < 8; s++)
                        q[(j * 8 + s) * height + r] = f.q[(j * h + r) * 8 + s];
        }
        Vec avg(2 * vars), local(count);
        int ms = maskrings / Planes * 8;
        if (io.prove) {
            p.resize(width);
            par_for(m, [&](int j) {
                for (int r = 0; r < h; r++) {
                    auto y = to_slots(&w[(j * n + r) * 64]);
                    for (int s = 0; s < 8; s++)
                        p[(j * 8 + s) * height + r] = y[s];
                }
            });
            if (leaf) {
                masks.resize(count * ms);
                for (int j = 0; j < m; j++)
                    for (int i = 0; i < 2 * slots; i++)
                        avg[i] = avg[i] + masks[j * ms + i];
                for (K &v : avg)
                    v = v.scale(Q36 - (Q36 - 1) / count);
            } else
                avg = masks;
        }
        end.claim = f.target;
        Vec r;
        K prev{};
        for (int i = 0, len = width; i < vars; i++, len /= 2) {
            bool cubic = leaf && i >= slots;
            K at{}, leading{}, third{};
            if (io.prove) {
                int blocks = std::max(1, len / 4096);
                vector<array<K, 2>> parts(blocks);
                par_for(blocks, [&](int b) {
                    K x{}, y{};
                    for (int j = len * b / blocks; j < len * (b + 1) / blocks; j += 2) {
                        x = x + p[j] * q[j];
                        y = y + (p[j + 1] - p[j]) * (q[j + 1] - q[j]);
                    }
                    parts[b] = {x, y};
                });
                for (auto &part : parts) {
                    at = at + part[0];
                    leading = leading + part[1];
                }
                if (!cubic) {
                    at = at + (prev - avg[2 * i].scale((Q36 + 1) / 2)).scale(len / 2);
                    leading = leading + avg[2 * i + 1].scale(len / 2);
                } else
                    for (int j = 0; j < len; j += 2) {
                        at = at + local[j];
                        leading = leading + masks[j * ms + slots + i];
                        third = third + (masks[(j + 1) * ms + slots + i] - masks[j * ms + slots + i]);
                    }
            }
            io.send(at);
            io.send(leading);
            if (cubic)
                io.send(third);
            K x = io.coin("round", i), b = x * (x - K::one()), u = x - scalar((Q36 + 1) / 2);
            end.claim = at + x * (end.claim - at - at) + b * (leading + x * third);
            r.push_back(x);
            if (!cubic)
                end.mask.push_back(u);
            end.mask.push_back(b);
            if (!io.prove)
                continue;
            if (!cubic) {
                prev = prev + u * avg[2 * i] + b * avg[2 * i + 1];
                if (leaf)
                    for (int j = 0; j < m; j++)
                        local[j] = local[j] + u * masks[j * ms + 2 * i] + b * masks[j * ms + 2 * i + 1];
            } else
                for (int j = 0; j < len / 2; j++) {
                    for (int k = slots + i; k < nmask; k++) {
                        K y = masks[2 * j * ms + k];
                        masks[j * ms + k] = y + x * (masks[(2 * j + 1) * ms + k] - y);
                    }
                    local[j] = local[2 * j] + x * (local[2 * j + 1] - local[2 * j]) +
                               b * masks[j * ms + slots + i];
                }
            // Power-of-two waves avoid overlapping reads and writes.
            auto compact = [&](int j) {
                p[j] = p[2 * j] + x * (p[2 * j + 1] - p[2 * j]);
                q[j] = q[2 * j] + x * (q[2 * j + 1] - q[2 * j]);
            };
            int prefix = std::min(2048, len / 2);
            for (int j = 0; j < prefix; j++)
                compact(j);
            for (int j = prefix; j < len / 2; j *= 2)
                par_for(j, [&](int k) { compact(j + k); });
            if (i + 1 == rows)
                eval.assign(p.begin(), p.begin() + m * 8);
        }
        end.er = build_eq_k0_36({r.data(), size_t(rows)});
        end.es = build_eq_k0_36({r.data() + rows, 3});
        end.ec = build_eq_k0_36({r.data() + slots, size_t(vars - slots)});
        if (io.prove)
            end.coeff = q[0];
        else {
            Vec partial(m);
            par_for(m, [&](int j) {
                K v{};
                for (int s = 0; s < 8; s++) {
                    Dot dot;
                    int used = std::min(h, int(f.q.size() / 8) - j * h);
                    for (int a = 0; a < used; a++)
                        dot.add(end.er[a], f.q[8 * (j * h + a) + s].c.data());
                    v = v + dot.value() * end.es[s];
                }
                partial[j] = v * end.ec[j];
            });
            for (K v : partial)
                end.coeff = end.coeff + v;
        }
        if (leaf)
            return;
        if (io.prove) {
            for (int j = 0; j < m; j++)
                pack(&eval[8 * j], &raw[(off + cm + j * Planes) * 64]);
            randomize(&raw[(next - Blind) * 64], Blind * 64);
        }
        ev_root = io.image(id + 2, io.prove ? &raw[(off + cm) * 64] : nullptr, 1, ev, Root);
        a = draw(io.tr, m);
        if (io.prove) {
            auto z = fold(w, n, a, io.sparse);
            for (int j = 0; j < n * 64; j++)
                split(z[j], &raw[(j / 64 * dz) * 64 + j % 64], dz, Base);
            Digits().swap(w);
        }
    }
    Form equations(const Wire &io) const {
        Form f(next);
        f.bind(io, id + 1, off, cm, cm_root.data());
        f.bind(io, id + 2, off + cm, ev, ev_root.data());
        K b = io.coin("sumcheck endpoint");
        f.target = f.target + b * end.claim;
        for (int j = 0; j < nmask; j++)
            f.plane(off + (m * rank + j / 8) * Planes, j % 8, b * end.mask[j]);
        auto alpha = coins(io, id, rank);
        Vec adj(8 * n);
        project(id, n, alpha, adj.data());
        auto y = coins(io, id + 3, 1)[0];
        for (int r = 0; r < n; r++)
            for (int s = 0; s < 8; s++)
                f.plane(r * dz, s, adj[8 * r + s] + (r < h ? y[s] * end.er[r] : K{}), dz);
        for (int j = 0; j < m; j++) {
            i64 c[64];
            std::copy_n(a[j].data(), 64, c);
            auto freq = to_slots(c);
            for (int s = 0; s < 8; s++) {
                for (int k = 0; k < rank; k++)
                    f.plane(off + (j * rank + k) * Planes, s, K{} - alpha[k][s] * freq[s]);
                f.plane(off + cm + j * Planes, s, b * end.coeff * end.ec[j] * end.es[s] - y[s] * freq[s]);
            }
        }
        return f;
    }
    // The same slot functional acts on a data column, the Gaussian
    // nonce and the response. The last LeafBlind rings only blind the image.
    Slots evaluate(const i64 *x) const {
        Slots out{};
        for (int r = 0; r < h; r++) {
            auto v = to_slots(x + 64 * r);
            for (int s = 0; s < 8; s++)
                out[s] = out[s] + v[s] * end.er[r];
        }
        for (int s = 0; s < 8; s++)
            out[s] = out[s] * end.es[s] * end.coeff;
        for (int r = 0; r < maskrings; r += Planes) {
            Slots m{};
            for (int j = Planes - 1; j >= 0; j--) {
                auto v = to_slots(x + (h + r + j) * 64);
                for (int s = 0; s < 8; s++)
                    m[s] = m[s].scale(Base) + v[s];
            }
            for (int s = 0; s < 8 && r / Planes * 8 + s < nmask; s++)
                out[s] = out[s] + m[s] * end.mask[r / Planes * 8 + s];
        }
        return out;
    }
    Seed digest(const Wire &io, const Image &a, const Slots &b) const {
        Hash h = io.tr;
        h.bytes(a.data(), a.size() * sizeof(u64));
        h.put(b);
        return h.digest();
    }
    bool bounded(const Digits &z) const {
        u128 total = 0;
        for (i64 v : z) {
            u128 sq = u128(i128(v) * v);
            if (sq > 196 * u128(var))
                return false;
            total += sq;
        }
        return 3 * total <= 4 * u128(z.size()) * var;
    }
    void finish(Wire &io) const {
        vector<Slots> e(m);
        K result{};
        for (int j = 0; j < m; j++) {
            if (io.prove)
                e[j] = evaluate(&w[j * n * 64]);
            for (auto &a : e[j]) {
                io.send(a);
                result = result + a * end.ec[j];
            }
        }
        if (!io.prove)
            require(result == end.claim);
        io.profile("leaf");
        Seed d{};
        Digits z(64 * n);
        if (io.prove) {
            // An attempt ends in acceptance with probability 1/M up to the
            // negligible tails cut by `bounded`, whatever the witness and the
            // challenge. With ln M < 6.2 the cap fails with probability below 2^-190.
            static_assert(LogM * 10 < 62 * LogMDen);
            for (int tries = 0;; tries++) {
                invariant(tries < 65536);
                // Assign independent seeds to stripes before dispatch. Worker
                // scheduling must not affect which stream a stripe uses.
                array<Seed, 12> seeds;
                for (auto &s : seeds)
                    s = secret();
                par_for(12, [&](int i) {
                    auto l = i * z.size() / 12, r = (i + 1) * z.size() / 12;
                    spark_noise(z.data() + l, r - l, threes, twos, seeds[i].data());
                });
                auto c = commit(id, z.data(), 1, n, rank, false);
                d = digest(io, c, evaluate(z.data()));
                Hash h = io.tr;
                h.put(d);
                auto offset = fold(w, n, draw(h, m), io.sparse);
                u128 norm = 0;
                for (int r = 0; r < n; r++) {
                    u64 ring = ring_norm(&offset[64 * r]);
                    invariant(ring <= u128(row_op(m)) * sum[r]);
                    norm += ring;
                }
                for (size_t j = 0; j < z.size(); j++)
                    z[j] += offset[j];
                // Implied by the line above and the choice of var. Which
                // challenge was drawn never decides whether to draw again.
                invariant(norm <= shift && norm * Wide * Wide <= u128(var) * WideDen * WideDen);
                if (bounded(z) && spark_accept(z.data(), offset.data(), z.size(), var, LogM, LogMDen))
                    break;
            }
            io.out.put_bytes(d.data(), 32);
            io.out.put_golomb_rice(z.data(), z.size());
        } else {
            require(io.in.get_bytes(d.data(), 32));
            size_t pos = io.in.byte_pos;
            require(io.in.get_golomb_rice(z.data(), z.size()) && io.in.at_exact_end() && bounded(z));
            // Enforce the shortest Rice parameter as well as zero tail padding.
            BitWriter canonical;
            canonical.put_golomb_rice(z.data(), z.size());
            require(canonical.buf.size() == io.in.len - pos &&
                    std::equal(canonical.buf.begin(), canonical.buf.end(), io.in.data + pos));
            auto c = commit(id, z.data(), 1, n, rank, false, false);
            auto b = evaluate(z.data());
            Hash h = io.tr;
            h.put(d);
            auto chal = draw(h, m);
            for (int j = 0; j < m; j++) {
                i64 v[64];
                std::copy_n(chal[j].data(), 64, v);
                auto freq = to_slots(v);
                for (int s = 0; s < 8; s++) {
                    b[s] = b[s] - freq[s] * e[j][s];
                    for (int k = 0; k < rank; k++) {
                        auto x = c.data() + 64 * k + 8 * s;
                        auto y = residue(x) - freq[s] * residue(&t[64 * (j * rank + k) + 8 * s]);
                        std::copy(y.c.begin(), y.c.end(), x);
                    }
                }
            }
            require(d == digest(io, c, b));
        }
        io.profile("response");
    }
};
void cascade(Wire &io, const Bridge &bridge) {
    constexpr int cols[] = {32, 12, 8, 6, 3}, ranks[] = {5, 5, 5, 5, LeafRank}, planes[] = {3, 2, 2, 2, 0};
    std::unique_ptr<Hop> prev;
    // Base-85 data, quotient and carry digits, then the base-149 lift pad.
    vector<u64> limits(bridge.rings, Small2);
    std::fill(limits.end() - Pad, limits.end(), Digit2);
    for (int step = 0; step < 5; step++) {
        auto hop = std::make_unique<Hop>(
            Layout(step, prev ? prev->next : bridge.rings, cols[step], ranks[step], planes[step]));
        limits = hop->bound(std::move(limits));
        if (std::getenv("CONE_PROFILE"))
            fprintf(stderr, "cap=shape step=%d rings=%d m=%d h=%d n=%d rank=%d next=%d var=%llu threes=%d twos=%d shift=%.0f\n",
                    step, prev ? prev->next : bridge.rings, hop->m, hop->h, hop->n, hop->rank, hop->next,
                    (unsigned long long)hop->var, hop->threes, hop->twos, double(hop->shift));
        hop->bind(io, prev ? prev->raw : bridge.witness);
        Form f = prev ? prev->equations(io) : bridge.equations(io);
        hop->reduce(io, std::move(f));
        io.profile("fold");
        if (hop->leaf)
            hop->finish(io);
        prev = std::move(hop);
    }
}
} // namespace
extern "C" bool spark_plane_lift() {
#ifdef SPARK_PLANE_LIFT
    return true;
#else
    return false;
#endif
}
extern "C" bool spark_bind(size_t index, const int8_t *digits, size_t len, size_t rank, uint64_t *out,
                           bool constant_time_zk, bool amx) noexcept {
    try {
        require(len && len % 64 == 0 && len <= 2000000 && (int(rank) == Root || int(rank) == FinalRoot));
        if (amx)
            require(std::all_of(digits, digits + len, [](i8 v) { return -Small <= v && v <= Small; }));
        auto image = amx ? bind_amx(int(index), digits, int(len / 64), int(rank), !constant_time_zk)
                         : commit(int(index), digits, 1, int(len / 64), int(rank), !constant_time_zk);
        std::copy(image.begin(), image.end(), out);
        return true;
    } catch (...) {
        return false;
    }
}
extern "C" size_t spark_open(bool prove, bool constant_time_zk, const uint8_t *seed, const int8_t *data,
                             const uint64_t *images, const uint64_t *weights, const uint64_t *target,
                             size_t count, size_t len, size_t folded, uint8_t *bytes, size_t size) noexcept {
    try {
        Wire io(prove, constant_time_zk, seed, bytes, size);
        Bridge bridge(io, data, images, weights, target, int(count), int(len), int(folded));
        io.profile("prepare");
        cascade(io, bridge);
        if (!prove)
            return io.in.byte_pos;
        require(io.out.buf.size() <= size);
        std::copy(io.out.buf.begin(), io.out.buf.end(), bytes);
        return io.out.buf.size();
    } catch (...) {
        return 0;
    }
}
