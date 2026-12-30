#include "protocol_engine.hpp"
#include <gmpxx.h>

using namespace zkevm;

static void checkRadixBridge() {
    PlanarOsakaHop0Layout layout;
    layout.carryBegin = layout.carryCols = 1;
    layout.segments = 2;
    vector<i8> digits(2 * layout.H0_R_COL * 64);
    digits[0] = -42;
    digits[1] = 42;
    array<vector<u64>,5> masks;
    Radix64::Weights target{};
    auto run = [&](RadixAccumulator &a) {
        for (int q : {0,1,8}) {
            u64 p = a.modulus(q);
            int i = q == 1;
            for (int j = 0; j < Radix64::CAPACITY; ++j)
                a.term(q,0,i,p-1);
            a.term(q,0,1-i,p-17);
            i64 total = i64(digits[i])*(17-Radix64::CAPACITY);
            a.chain[q].target = (i64(p)+total)%p;
        }
        a.finish();
    };
    RadixAccumulator::Sink none;
    RadixAccumulator gen(layout,{},none,digits.data(),nullptr,true,masks,target);
    run(gen);
    auto valid = [&]() {
        Radix64::Weights actual{};
        RadixAccumulator::Sink evaluate = [&](size_t ring, const RadixAccumulator::Ring &weights) {
            for (int i = 0; i < 64; ++i)
                for (int k = 0; k < 5; ++k)
                    actual[k] = q36_add(actual[k],q36_mul(q36_from_i64(digits[ring*64+i]),weights[i][k]));
        };
        RadixAccumulator replay(layout,Hash("osaka/test/limbs").digest(),evaluate,
                                nullptr,nullptr,false,masks,target);
        run(replay);
        return actual == target;
    };
    require(valid(), "radix-64 segmented bridge");
    size_t base = 64*layout.carryRing();
    for (int offset : {0,Radix64::WIDTH,Radix64::WIDTH*Radix64::LIMBS}) {
        auto &d = digits[base+offset];
        i8 save = d;
        d = d == 42 ? 41 : d+1;
        require(!valid(), "radix-64 changed quotient, carry or residue");
        d = save;
    }
}

static void checkPacks() {
    TableRowBuffer rows;
    rows.init(5517);
    rows.useSparsePacks(128);
    for (int i = 0; i < 129; ++i) {
        u64 *row = rows.appendRow();
        row[i % rows.hintWords64] = 1 + i;
    }
    TableRowBuffer bulk;
    bulk.init(5517);
    bulk.fillSparseRows(129, [&](size_t i, u64 *row) { row[i % bulk.hintWords64] = 1+i; });
    require(rows.packedRows == bulk.packedRows && rows.rows == bulk.rows, "bulk hint packs");
    vector<u64> tmp;
    for (int i = 0; i < 129; ++i) {
        const u64 *row = rows.readPack(i/64, tmp) + (i%64)*rows.hintWords64;
        for (u32 j = 0; j < rows.hintWords64; ++j)
            require(row[j] == (j == i%rows.hintWords64 ? u64(i+1) : 0), "sparse hint pack");
    }
}

static void checkGramEpochs(bool gpu) {
    static_assert(GramEpoch::count(46313472) == 23 && GramEpoch::count(92626944) == 45);
    static_assert(GramEpoch::count(GramEpoch::ROWS) == 1);
    constexpr int pitch = (GramEpoch::ROWS + H_BLK) / 32;
    spliff::SharedBuf<u32> v(K_COLS * pitch, gpu);
    std::fill_n(v.p, v.n, 0u);
    for (int c = 0; c < K_COLS; ++c) {
        u32 *col = v.p + c*pitch;
        std::fill_n(col, GramEpoch::ROWS / 32, c % 2 ? 0x55555555u : ~0u);
        std::fill_n(col + GramEpoch::ROWS / 32, H_BLK/32, (1u << (c%31)) - 1);
    }
    auto upper = computeGramEpochs(v, 32*pitch, gpu);
    require(upper.size() == 2 * GramEpoch::UPPER, "Gram shape");
    int pos = 0;
    for (int r = 0; r < K_COLS; ++r)
        for (int c = r; c < K_COLS; ++c, ++pos) {
            require(upper[pos] == u32(GramEpoch::ROWS >> ((r|c)&1)), "full Gram epoch");
            require(upper[GramEpoch::UPPER + pos] == u32(H_BLK/32 * std::min(r%31,c%31)),
                    "tail Gram epoch");
        }
}

static void checkGramSelector() {
    Hash tr("osaka/test/gram");
    GramSelector rho;
    rho.sample(tr, 3);
    Sample rng(tr);
    auto selector = rho;
    vector<Fp3> u(16), w(16), point(19), scratch;
    for (auto &x : u) x = rng.field();
    for (auto &x : w) x = rng.field();
    Fp3 claim{};
    for (int i = 0; i < 16; ++i) claim = claim + u[i]*w[i]*rho.weights[i/4];
    for (int k = 19; k < 25; ++k) {
        auto msg = gramLeafRound(u, w, selector, k);
        require(msg.c0 + msg.eval(Fp3::one()) == claim, "Gram polynomial sum");
        Fp3 r = rng.field();
        point.push_back(r);
        claim = msg.eval(r);
        selector.fold(k, r);
        for (auto *a : {&u,&w}) {
            if (a->size() > 1) foldPairs(*a, r, scratch);
            else (*a)[0] = (*a)[0]*(Fp3::one()-r);
        }
    }
    auto eq = buildEqTable(point.data()+GramEpoch::LOG_ROWS, 2);
    Fp3 expected{};
    for (int e = 0; e < 3; ++e) expected = expected + rho.weights[e]*eq[e];
    require(rho.eval(point) == expected && u.front()*w.front()*expected == claim,
            "Gram selector at leaf endpoint");
}

static void checkBlockImages() {
    constexpr int r = StreamKey36::CHUNK + 1;
    OuterPublicKeys pk(1);
    u64 a[64], b[64];
    pk.col_u1.expand_poly(0, 0, a);
    pk.col_u1.expand_poly(0, r-1, b);
    require(!std::equal(a,a+64,b), "distinct key chunks");
    PlanarOsakaHop0Layout h0;
    h0.nBlks.fill(1);
    h0.nBlks[2] = 1414;
    BlockCombineWeights w;
    w.initPostJ(Hash("osaka/test/image").digest(), h0);
    auto weights = w.wBlkC[2];
    std::sort(weights.begin(), weights.end());
    require(std::adjacent_find(weights.begin(), weights.end()) == weights.end(), "opening indices");
    vector<i8> x(2*r*64);
    Sample(Hash("osaka/test/digits")).sampleSmallMatrix(x.data(), x.size(), 42);
    vector<u64> tag, ref, root, other;
    pk.col_u1.commit_cols_fast_slots(x.data(), x.size(), 2, r, 8, tag);
    vector<i64> folded(r*64);
    for (size_t i = 0; i < folded.size(); ++i)
        folded[i] = i64(w.wBlkC[2][0])*x[i] + i64(w.wBlkC[2][1])*x[i + folded.size()];
    pk.col_u1.commit_cols_fast_slots(folded.data(), folded.size(), 1, r, 8, ref);
    for (size_t i = 0; i < ref.size(); ++i) {
        u64 v = q36_from_i128(i128(w.wBlkC[2][0])*tag[i] +
                              i128(w.wBlkC[2][1])*tag[i+ref.size()]);
        require(v == ref[i], "block image fold");
    }
    vector<i8> input(h0.u1Tag(2, 0)*64);
    for (int i = 0; i < 16; ++i)
        pack_ring_planar_u36_slots(tag.data()+64*i, input.data()+6*64*i);
    pk.root_u1.commit_cols_fast_slots(input.data(), input.size(), 1, int(input.size()/64), 6, root);
    std::rotate(input.begin(), input.begin()+input.size()/2, input.end());
    pk.root_u1.commit_cols_fast_slots(input.data(), input.size(), 1, int(input.size()/64), 6, other);
    require(root != other, "ordered block image root");
}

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
    for (u64 p : {PRIME_P,u64(spliff::P_B4[0]),u64(spliff::P_B4[1])}) {
        for (int sign : {-1,1}) {
            Radix64::Sums sums{};
            mpz_class exact;
            for (int j = 0; j < 100; ++j) {
                i64 x = sign*42*(Radix64::CAPACITY/100);
                u64 w = p-1-17*j;
                exact += big(x)*big(w);
                for (int i = 0; i < Radix64::LIMBS; ++i)
                    sums[i] += x*Radix64::limb(w,i);
            }
            auto digits = Radix64::encode(sums,p,0,false,true);
            i64 q = 0, r = 0;
            for (int i = 0; i < Radix64::WIDTH; ++i)
                q += digits[i]*Radix64::PLACE[i];
            for (int i = Radix64::LIMBS; i-- > 0;)
                r = 64*r + digits[Radix64::WIDTH*Radix64::LIMBS+i];
            require(big(q)*big(p)+big(r) == exact && std::abs(r) < i64(p), "GMP radix lift");
        }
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
        checkRadixBridge();
        checkPacks();
        checkGramSelector();
        checkBlockImages();
        checkGramEpochs(false);
        checkScatter();
        checkHints();
        checkLift();
        checkFold();
        checkOuter();
        checkSumcheck();
        checkBackends(false);
        if (argc == 2) {
            spliff::metal_ctx().init(argv[1]);
            checkGramEpochs(true);
            checkBackends(true);
        }
        printf("PASS segmented radix-64 bridge, Gram epochs, block images, sparse packs, scatter, hints, exact lift, parallel fold, sumcheck, R36, B4, Bin1, INT8 (%s)\n",
               argc == 2 ? "CPU + Accelerate + Metal" : "CPU + Accelerate");
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
