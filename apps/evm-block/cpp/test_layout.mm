#include "protocol_engine.hpp"
#include <gmpxx.h>

using namespace zkevm;

static void checkScatter() {
    constexpr int wires = 71;
    for (int lanes = 1; lanes <= 256; lanes *= 2) {
        int stride = (wires * lanes + 31) / 32 + 1;
        vector<u32> w(K_COLS * stride), v(w.size());
        vector<u64> a(wires), b(wires);
        for (int base = 0; base < K_COLS * lanes; base += 64) {
            for (int i = 0; i < wires; ++i) {
                a[i] = 0xa369edc38c9c8d71ULL * (base + i + 1);
                b[i] = ~std::rotl(a[i], 7);
            }
            scatterPack64(a, b, lanes, base, stride, w.data(), v.data());
            for (int i = 0; i < wires; ++i) {
                require(gatherPack64(w.data(), stride, lanes, base, i) == a[i], "W gather");
                require(gatherPack64(v.data(), stride, lanes, base, i) == b[i], "V gather");
            }
            for (int l = 0; l < 64; ++l)
                for (int i = 0; i < wires; ++i) {
                    int col = (base+l) / lanes, row = i * lanes + (base+l) % lanes;
                    int idx = col * stride + row / 32;
                    require(((w[idx] >> (row % 32)) & 1) == ((a[i] >> l) & 1), "W scatter");
                    require(((v[idx] >> (row % 32)) & 1) == ((b[i] >> l) & 1), "V scatter");
                }
        }
        for (int c = 0; c < K_COLS; ++c)
            require(!(w[(c+1)*stride-1] | v[(c+1)*stride-1]), "scatter crossed padding");
    }
}

static void checkHints() {
    for (int start = 0; start < 64; ++start) {
        u64 src[80]{}, ref[80]{};
        HintCursor a{src, u32(start)}, b{ref, u32(start)};
        for (int width = 0; width <= 64; ++width) {
            u64 x = 0xc10653f75d238affULL * (width+1);
            a.putU64(x, width);
            for (int j = 0; j < width; ++j) b.putBit((x >> j) & 1);
        }
        Digest d{};
        for (int i = 0; i < 32; ++i) d[i] = i + 97;
        a.putU256BE(d);
        a.putBytesRaw(d.data(), 29);
        for (int i = 31; i >= 0; --i)
            for (int j = 0; j < 8; ++j) b.putBit((d[i] >> j) & 1);
        for (int i = 0; i < 29; ++i)
            for (int j = 0; j < 8; ++j) b.putBit((d[i] >> j) & 1);
        require(a.bitPos == b.bitPos && memcmp(src, ref, sizeof(src)) == 0, "hint packing");
    }
}

static mpz_class big(i128 x) {
    u128 mag = x < 0 ? u128(-(x+1))+1 : u128(x);
    mpz_class z;
    mpz_import(z.get_mpz_t(), 1, 1, sizeof(mag), 0, 0, &mag);
    return x < 0 ? -z : z;
}

static void checkLift() {
    const i128 p = PRIME_P;
    Fp3 m{PRIME_P - 1, PRIME_P - 19, PRIME_P - 5};
    DotFp3 d{p * 32512 * 4000000 + 22, -p * 456789123 - 50, -p * 321 - 55};
    ExactP61Dot z;
    z.add(m, d);
    require(z.value() == m * d.finish(), "residue mismatch");
    mpz_class ref[] = {
        big(m.a)*big(d.a) + big(5*m.c%p)*big(d.b) + big(5*m.b%p)*big(d.c),
        big(m.b)*big(d.a) + big(m.a)*big(d.b) + big(5*m.c%p)*big(d.c),
        big(m.c)*big(d.a) + big(m.b)*big(d.b) + big(m.a)*big(d.c)
    };
    for (int i = 0; i < 3; ++i) {
        require(big(z.quot[i])*big(p) + big(z.rem[i]) == ref[i], "lift mismatch");
        i8 dig[PlanarQuoBankLayout::R_QUO_DATA];
        decompBase85(z.quot[i], int(sizeof(dig)), dig);
        i128 q = 0;
        for (int k = int(sizeof(dig)); k-- > 0;) q = q*85 + dig[k];
        require(q == z.quot[i], "quotient plane mismatch");
    }
}

static void checkFold() {
    vector<Fp3> v(65536), tmp;
    Sample rnd{Hash("osaka/test/fold")};
    for (auto &x : v) x = rnd.field();
    vector<Fp3> ref = v;
    while (v.size() > 1) {
        Fp3 x = rnd.field();
        foldPairs(v, x, tmp);
        for (size_t j = 0; j < v.size(); ++j)
            ref[j] = ref[2*j] + (ref[2*j+1] - ref[2*j]) * x;
        require(std::equal(v.begin(), v.end(), ref.begin()), "parallel fold");
    }
}

static void checkBackends(bool gpu) {
    constexpr int cols = 8, words = H_BLK / 32;
    spliff::SharedBuf<u32> w(cols * words, gpu), c(cols * B4_CW, gpu), tmp(cols * words, gpu);
    std::fill_n(w.p, w.n, 0u);
    for (int col = 1; col < cols; ++col)
        for (int r : {0, 17, 63, 143, 255})
            for (int k = 0; k < 8; ++k)
                w[col * words + r * 8 + k] = 0xab62df91u * (r + k + col);
    std::fill_n(w.p + words, words, ~0u);
    spliff::SharedBlockB4Key key(B4_RANK, gpu);
    vector<u32> sparse(c.n);
    commitSparseB4(key, w.p, cols, sparse.data());
    key.commit_blocks(w, cols, c, !gpu, tmp);
    require(std::equal(sparse.begin(), sparse.end(), c.p), "B4 mismatch");

    spliff::SharedBlockBin1 bin(gpu);
    bin.expand(spliff::Hash("osaka/test/bin1"));
    spliff::SharedBuf<i32> y(cols * BIN1_ROWS, gpu);
    vector<i32> blas(y.n);
    bin.project_blocks(w, cols, y, !gpu);
    projectBlas(bin, w.p, cols, blas.data());
    require(std::equal(blas.begin(), blas.end(), y.p), "Bin1 mismatch");

    constexpr int rows = 1024;
    spliff::Int8Folder fold(K_COLS, T_FOLD, rows, gpu);
    spliff::SharedBuf<u32> fw(K_COLS * rows / 32, gpu);
    spliff::SharedBuf<i32> z(rows * T_FOLD, gpu);
    for (size_t i = 0; i < fw.n; ++i)
        fw[i] = (i/8 % 4 == 1 || i/32 % 5 == 0) ? 0 : u32(i) * 0xc7d34619u;
    fold.sample(spliff::Hash("osaka/test/alpha"));
    fold.fold_bits(fw, z, rows, !gpu);
    blas.resize(z.n);
    foldBlas(fw.p, fold.alpha.p, rows, blas.data());
    require(std::equal(blas.begin(), blas.end(), z.p), "INT8 fold mismatch");
}

// A non-power-of-two outer table exercises the padded K0 sumcheck and
// its verifier replay with a direct reference for both endpoint values.
static void checkSumcheck() {
    constexpr int m = 19, r = 47, nr = 6, nc = 5, nv = 3 + nr + nc;
    vector<i8> digits(m * r * 64);
    Hash seed("osaka/test/sumcheck");
    Sample rng(seed);
    rng.sampleSmallMatrix(digits.data(), digits.size(), 42);
    vector<K0_36> w(1 << nv), q(1 << nv);
    K0_36 target{};
    for (int c = 0; c < m; ++c)
        for (int j = 0; j < r; ++j) {
            u64 poly[64];
            for (int i = 0; i < 64; ++i)
                poly[i] = q36_from_i64(digits[(c*r+j)*64+i]);
            auto slots = ring36().poly_to_slots_k0(poly);
            for (int s = 0; s < 8; ++s) {
                size_t idx = (c * (1 << nr) + j) * 8 + s;
                w[idx] = slots[s];
                q[idx] = sample_k0_36(seed, "q", idx);
                target = target + w[idx] * q[idx];
            }
        }
    LibraMaskK0 mask(nv, seed.digest(), 1);
    Hash tr = seed;
    auto work = q;
    vector<RoundK0_36> rounds;
    vector<K0_36> point, replay;
    vector<u64> eval;
    K0_36 wAt, qAt, end;
    prove_k0_slot_sumcheck(digits.data(), digits.size(), m, r, work, target,
                           mask, tr, rounds, point, eval, wAt, qAt);
    require(replay_k0_slot_sumcheck(target, rounds, seed, replay, end), "outer replay");
    require(point == replay && end == wAt * qAt + mask.eval_at_point(point), "outer endpoint");
    auto eq = buildEqK0_36(point);
    K0_36 refW{}, refQ{};
    for (size_t i = 0; i < eq.size(); ++i) {
        refW = refW + w[i] * eq[i];
        refQ = refQ + q[i] * eq[i];
    }
    require(refW == wAt && refQ == qAt, "outer direct evaluation");
    auto eqR = buildEqK0_36(std::span<const K0_36>(point.data() + 3, nr));
    for (int c = 0; c < m; ++c)
        for (int s = 0; s < 8; ++s) {
            K0_36 ref{};
            for (int j = 0; j < r; ++j)
                ref = ref + eqR[j] * w[(c * (1 << nr) + j) * 8 + s];
            require(std::equal(ref.c.begin(), ref.c.end(), eval.data() + 64*c + 8*s),
                    "outer column evaluation");
        }
}

static void checkOuter() {
    StreamKey36 key("osaka/test/outer", 2);
    constexpr int m = 64, r = 17, k = 9;
    vector<i8> w(m * r * 64);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = i < r*64 ? 42 : (i < 2*r*64 ? -42 : i8(int((i*2797) % 85) - 42));
    vector<u64> ref, blas;
    key.commit_cols_fast_slots(w.data(), w.size(), m, r, k, ref);
    commitBlas36(key, w.data(), m, r, k, blas);
    require(ref == blas, "R36 mismatch");
}

int main(int argc, char **argv) {
    try {
        checkScatter();
        checkHints();
        checkLift();
        checkFold();
        checkOuter();
        checkSumcheck();
        checkBackends(false);
        if (argc == 2) {
            spliff::metal_ctx().init(argv[1]);
            checkBackends(true);
        }
        printf("PASS scatter, hints, exact lift, parallel fold, sumcheck, R36, B4, Bin1, INT8 (%s)\n",
               argc == 2 ? "CPU + Accelerate + Metal" : "CPU + Accelerate");
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
