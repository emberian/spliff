#include "fold_diagnostic.hpp"
#include <gmpxx.h>

using namespace zkevm;

// Encode at every admissible parameter independently of the production
// writer. This covers both tie directions and the quotient cutoff.
static void checkRice() {
    auto test = [](const vector<i64> &v) {
        const int best = computeOptimalGolombK(v.data(),v.size());
        for (int k = 0; k <= 44; ++k) {
            BitWriter w;
            w.putByte(u8(k));
            bool fits = true;
            for (auto x : v) {
                u64 z = x < 0 ? u64(-x)*2-1 : u64(x)*2;
                if ((z>>k) > 4096) { fits = false; break; }
                for (u64 i = z>>k; i; --i) w.putBits(1,1);
                w.putBits(0,1);
                if (k) w.putBits(z&((1ULL<<k)-1),k);
            }
            if (!fits) continue;
            w.flushBits();
            vector<i64> decoded(v.size());
            BitReader r(w.buf.data(),w.buf.size());
            bool ok = r.getGolombRice(decoded.data(),v.size()) && r.atExactEnd();
            require(ok == (k == best) && (!ok || decoded == v),"Rice first minimum");
        }
    };
    for (int x = -24; x <= 24; ++x) test({x,0,-1,1,x/3});
    test({0}); test({-1}); test({-2}); test({i64(1)<<55});
    vector<i64> sparse(5000);
    sparse.back() = 2048;
    test(sparse);
    sparse.back() = -2049;
    test(sparse);
    for (vector<u8> data : {vector<u8>{0,2}, {45,0}, {0,0,0}, {0,255}}) {
        i64 out;
        BitReader r(data.data(),data.size());
        require(!r.getGolombRice(&out,1) || !r.atExactEnd(),"noncanonical Rice stream");
    }
}

static void checkRadixBridge() {
    // Compare the fused three-equation mix to unreduced integer sums,
    // including a full low limb and the highest possible input bit.
    for (u64 value : array<u64,6>{0,1,UINT32_MAX,1ULL<<32,PRIME_P-1,UINT64_MAX}) {
        Radix64::Weights combined{}, reference{};
        Radix64::JointMix mix;
        for (int q = 8; q < 11; ++q) {
            auto coins = Radix64::sample({},q,1);
            Radix64::PackedCoins packed;
            packed.init(coins);
            mix.add(packed,value);
            Radix64::accumulate(combined,coins,value);
            auto single = Radix64::mix(coins,value);
            for (int k = 0; k < 5; ++k) {
                u64 sum = 0;
                for (int l = 0; l < Radix64::LIMBS; ++l)
                    sum += coins[l][k]*Radix64::limb(value,l);
                require(single[k]==sum%Q36,"radix scalar mix");
                reference[k] = (reference[k]+sum)%Q36;
            }
        }
        require(Radix64::reduce(combined)==reference && mix.finish()==reference,"radix joint mix");
        for (int q = 0; q < 8; ++q) {
            auto coins = Radix64::sample({},q,1);
            Radix64::PackedCoins packed;
            packed.init(coins);
            mix.add<6>(packed,value);
            Radix64::accumulate<6>(combined,coins,value);
        }
        require(Radix64::reduce(combined)==mix.finish(),"radix field and B4 mix");
    }
#if defined(__AVX512IFMA__) && !defined(_WIN32)
    {
        Radix64::FourMix mix;
        Radix64::Weights expected[4]{}, actual[4];
        for (int q = 0; q < 11; ++q) {
            auto coins = Radix64::sample({},q,7);
            Radix64::PackedCoins packed;
            packed.init(coins);
            u64 v[] = {UINT64_MAX, PRIME_P-q, u64(q)*85400127, 0};
            if (q < 8) mix.add<6>(packed,v);
            else mix.add(packed,v);
            for (int e = 0; e < 4; ++e) {
                if (q < 8) Radix64::accumulate<6>(expected[e],coins,v[e]);
                else Radix64::accumulate(expected[e],coins,v[e]);
            }
        }
        mix.finish(actual);
        for (int i = 0; i < 4; ++i)
            require(actual[i] == Radix64::reduce(expected[i]),"batched radix mixing");
    }
#endif
    // Compare dense bridge contraction against direct u128 products,
    // with all coefficients near the modulus and with random inputs.
    Hash seed("osaka/test/bridge_dot");
    Sample sample(seed);
    for (bool random : {false,true}) {
        array<array<K0_36,64>,5> weights;
        RadixAccumulator::Ring ring;
        ring.lo = random ? 11 : 0;
        ring.hi = random ? 57 : 64;
        K0_36 sum{};
        for (int k = 0; k < 5; ++k)
            for (int e = 0; e < 64; ++e) {
                for (auto &x : weights[k][e].c) x = random ? sample.limbFp()%Q36 : Q36-1;
                ring.w[e][k] = random ? sample.limbFp()%Q36 : Q36-1;
                if (e >= ring.lo && e < ring.hi) sum = sum+weights[k][e].scale(ring.w[e][k]);
            }
        require(BridgeBasis(weights).dot(ring)==sum,"bridge basis dot");
    }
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
        RadixAccumulator::Sink evaluate = [&](int, size_t ring, const RadixAccumulator::Ring &weights) {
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
    DiagnosticBlockWeights w;
    w.init(Hash("osaka/test/image").digest(), h0);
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
    constexpr int cols = 128, words = H_BLK / 32;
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
#if defined(__AVX512F__) && !defined(OSAKA_CUDA)
    vector<i32> noise(cols*BlockImage::blindSize);
    for (size_t i = 0; i < noise.size(); ++i) noise[i] = int((i*31771)%655361)-327680;
    spliff::blindColumns(key,BlockImage::blindMatrix(key).data(),noise.data(),cols,c.p);
    for (int i = 0; i < cols; ++i)
        key.add_mlwe_blinding(noise.data()+i*BlockImage::blindSize,sparse.data()+i*B4_CW);
    require(std::equal(sparse.begin(),sparse.end(),c.p),"AVX-512 MLWE blind mismatch");
#endif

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
#ifdef OSAKA_CUDA
    // Cross-check all XOF signs and CDT draws, both blinded NTT images,
    // the balanced decomposition and the entire polynomial-basis tag.
    {
        BlockImage a(false), ref(false);
        OuterPublicKeys pk(1);
        vector<u32> data(size_t(K_COLS)*words*2);
        for (size_t i = 0; i < data.size(); ++i) data[i] = u32(i)*0x733167abu;
        auto secret = Hash("osaka/test/blinding").digest();
        vector<u64> tag, expected;
        a.buildAndTag(key,data.data(),2,1,37,secret,false,pk.col_u1,tag);
        ref.build(key,data.data(),2,1,37,secret,false);
        require(a.blinds == ref.blinds,"CUDA CDT-7 mismatch");
        require(a.digits == ref.digits,"CUDA image digits mismatch");
        pk.col_u1.commit_cols_fast_slots(ref.digits.data(),ref.digits.size(),1,
            BlockImage::Layout::U1_RINGS,BlockImage::Layout::U1_RANK,expected);
        require(tag == expected,"CUDA image tag mismatch");
    }
    // Independently evaluate the LogUp polynomial at four points.
    Sample rng{Hash("osaka/test/cuda_logup")};
    constexpr int n = 32768;
    vector<Fp3> h(2*n), t(2*n), m(2*n), e(2*n);
    for (auto v : {&h,&t,&m,&e}) for (auto &x : *v) x = rng.field();
    Fp3 channel = rng.field(), eta = rng.field(), zeta = rng.field();
    vector<CubicRound> partial(1024);
    spliff::cudaCheck(osakaBus(h.data(),t.data(),m.data(),e.data(),n,&zeta,&channel,&eta,partial.data()));
    for (int k = 0; k < 4; ++k) {
        Fp3 x = Fp3::fromU64(k), ref{}, result{};
        for (auto &s : partial) result = result+s.eval(x);
        for (int i = 0; i < 2*n; i += 2) {
            auto value = [&](auto &p) { return p[i]+x*(p[i+1]-p[i]); };
            ref = ref+channel*value(h)+eta*value(e)*(value(h)*(zeta-value(t))-value(m));
        }
        require(result == ref,"CUDA LogUp polynomial");
    }
#endif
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
    Hash streamed = seed;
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
    vector<RoundK0_36> compact;
    vector<K0_36> challenges;
    vector<u64> images;
    K0_36 a,b;
    auto read = [&](size_t i) {
        Hop0Slots::Slots out{};
        std::copy_n(q.data()+((i/r)*(1<<nr)+i%r)*8,8,out.data());
        return out;
    };
    proveStreamedSlots(digits.data(),m,r,read,target,mask,streamed,compact,challenges,images,a,b);
    require(streamed.digest()==tr.digest() && challenges==point && a==wAt && b==qAt &&
            images==eval,"streamed outer transcript");
    for (int k = 0; k < nv; ++k)
        require(compact[k].at0==rounds[k].at0 && compact[k].at1==rounds[k].at1 &&
                compact[k].leading==rounds[k].leading,"streamed outer polynomial");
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

// Direct reference with both partial blocks and unaligned table starts.
// Some tables have fewer than eight lanes and one has 65536 lanes.
static void checkBlockTranspose() {
    OsakaVk vk;
    OsakaZkProof proof;
    TableArray<FoldMatrix> alpha;
    TableArray<FoldPoint> a,d;
    TableArray<Fp3> top,mask;
    TableArray<vector<Fp3>> lf,bp,wl,wb;
    TableArray<vector<i16>> scales;
    Hash tr("osaka/test/block_point");
    Sample rnd(tr);
    struct Data { PackedEpochs wBits; };
    TableArray<Data> data;
    struct Hit { int t,b,c,i; };
    vector<Hit> hits;
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        int k = t%17;
        int n = t == 9 ? 311 : t == 15 ? 65 : 3+(t%3);
        vk.tables[t].n = n;
        proof.log2Lanes[t] = k;
        rnd.sampleSmallMatrix(alpha[t].data(),alpha[t].size(),127);
        top[t] = rnd.field();
        mask[t] = rnd.field();
        for (auto &x : a[t]) x = rnd.field();
        for (auto &x : d[t]) x = rnd.field();
        for (int i = 0; i < n; ++i) {
            wl[t].push_back(rnd.field());
            wb[t].push_back(rnd.field());
        }
        for (auto *v : {&lf[t],&bp[t]}) {
            vector<Fp3> r(k);
            for (auto &x : r) x = rnd.field();
            *v = buildEqTable(r.data(),k);
        }
    }
    PlanarOsakaHop0Layout h;
    h.init(vk,proof.log2Lanes);
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        spliff::SharedBuf<u32> bits;
        bits.alloc(size_t(h.nBlks[t])*K_COLS*(H_BLK/32),false);
        std::fill_n(bits.p,bits.n,0);
        for (int b = 0; b < h.nBlks[t]; ++b) {
            scales[t].push_back(i16(b+2));
            int rows = std::min(H_BLK,int(vk.tables[t].n<<proof.log2Lanes[t])-b*H_BLK);
            for (int c : {1,13,255}) {
                int i = c == 1 ? rows-1 : int(rnd.limbFp()%rows);
                bits[(c*h.nBlks[t]+b)*(H_BLK/32)+i/32] |= 1u<<(i%32);
                hits.push_back({t,b,c,i});
            }
        }
        data[t].wBits.allocate(h.nBlks[t],false);
        data[t].wBits.visit([&](int start,int n,auto &tile) {
            for (int c = 0; c < K_COLS; ++c)
                std::copy_n(bits.p+(c*h.nBlks[t]+start)*(H_BLK/32),n*(H_BLK/32),
                            tile.p+c*n*(H_BLK/32));
        });
    }
    spliff::SharedBlockBin1 key(false);
    key.expand(spliff::Hash("osaka/test/block_bin"));
    BlockTranspose v;
    v.init(tr,key,scales,top,mask,a,d,lf,bp,wl,wb);
    for (int i = 0; i < H_BLK; i += 113) {
        Fp3 ref{};
        for (int j = 0; j < BIN1_ROWS; ++j) {
            auto *src = key.raw.p+j*2*(H_BLK/32);
            if ((src[i/32]>>(i%32))&1) ref = ref+v.binRow[j];
            if ((src[i/32+H_BLK/32]>>(i%32))&1) ref = ref-v.binRow[j];
        }
        require(ref==v.bin[i],"Bin1 transpose reference");
    }
    Hash replay = tr;
    LibraMaskFp3 libra;
    libra.sampleRandom(h.blockDepth(),tr.digest(),"osaka/test/block_mask");
    BlockProver prover(h,v,alpha);
    prover.prove(tr,data,libra,proof);
    prover.opening.finish(tr,h,v,proof);
    BlockOpening check;
    check.replay(replay,h,v,proof);
    require(replay.digest()==tr.digest() && check.point==prover.opening.point &&
            check.end==prover.opening.end && check.beta==prover.opening.beta,
            "block challenge replay");

    Fp3 start = v.lambda*libra.hypercubeSum();
    Fp3 end = v.lambda*libra.evalPoint(check.point);
    for (auto [t,b,c,i] : hits) {
        int g = h.blkOff[t]+b;
        size_t lanes = lf[t].size(), row = b*H_BLK+i;
        Fp3 x = lf[t][row%lanes]*wl[t][row/lanes];
        Fp3 y = bp[t][row%lanes]*wb[t][row/lanes];
        Fp3 z = v.bin[i].scaleInt(scales[t][b]);
        const auto &u = v.tables[t];
        require(prover.evaluations[g*K_COLS+c]==check.eqIn[i],"raw evaluation row");
        for (int j = 0; j < T_FOLD; ++j) {
            int f = alpha[t][c*T_FOLD+j];
            start = start+(x*u.leaf[j]+y*u.bus[j]+z*u.bin[j]).scaleInt(f);
            end = end+(check.eqBlock[g]*check.eqIn[i]*check.vEnd[j]).scaleInt(f);
        }
    }
    require(start==proof.blockMaskedClaim && end==check.end,"block inner product reference");
    proof.blockRounds[16].quad = proof.blockRounds[16].quad+Fp3::one();
    Hash altered("osaka/test/block_point");
    BlockTranspose other;
    other.init(altered,key,scales,top,mask,a,d,lf,bp,wl,wb);
    BlockOpening changed;
    changed.replay(altered,h,other,proof);
    require(changed.point[16]!=check.point[16] && changed.beta!=check.beta,"block round binding");
}

static void checkContraction() {
    K0_36 x;
    x.c.fill(Q36-1);
    SlotDot36 dot;
    K0_36 ref{};
    for (int i = 0; i < 19*8; ++i) {
        dot.add(x,x.c.data());
        ref = ref+x*x;
    }
    require(dot.finish()==ref,"delayed slot reduction");
    auto product = x*x;
    for (int i = 0; i < 65537; ++i) {
        dot.add(x,x.c.data());
        ref = ref+product;
    }
    require(dot.finish()==ref,"long streamed slot reduction");
    const int r = 272, kb = 19;
    Hash h("osaka/test/slot_dot");
    StreamKey36 key("osaka/test/slot_matrix",1);
    vector<array<K0_36,8>> alpha(kb);
    array<K0_36,8> slot{};
    vector<K0_36> row(r), q(r*8);
    for (int i = 0; i < kb; ++i)
        for (int j = 0; j < 8; ++j)
            alpha[i][j] = sample_k0_36(h,"a",8*i+j);
    for (int i = 0; i < r; ++i) row[i] = sample_k0_36(h,"r",i);
    for (int j = 0; j < 8; ++j) slot[j] = sample_k0_36(h,"s",j);
    key.build_slot_functional(r,kb,alpha,q.data());
    ref = {};
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < 8; ++j)
            ref = ref+row[i]*slot[j]*q[i*8+j];
    require(key.contract_verifier_fast_slots(r,kb,row.data(),slot.data(),alpha)==ref,
            "key row contraction");
}

static void checkOuter() {
    StreamKey36 key("osaka/test/outer", 2);
    constexpr int m = 64, r = 17, k = 9;
    vector<i8> w(m * r * 64);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = i < r*64 ? 42 : (i < 2*r*64 ? -42 : i8(int((i*2797) % 85) - 42));
    vector<u64> ref, blas;
    key.commit_cols_fast_slots(w.data(), w.size(), m, r, k, ref);
#ifdef __APPLE__
    commitBlas36(key, w.data(), m, r, k, blas);
#else
    // Direct degree-eight products, independent of the IFMA accumulators.
    blas.resize(ref.size());
    for (int col = 0; col < m; ++col) {
        array<K0_36,k*8> sums{};
        for (int row = 0; row < r; ++row) {
            u64 raw[64];
            for (int i = 0; i < 64; ++i)
                raw[i] = q36_from_i64(w[(col*r+row)*64+i]);
            auto slots = ring36().poly_to_slots_k0(raw);
            for (int j = 0; j < k; ++j) {
                key.expand_poly(j,row,raw);
                for (int i = 0; i < 8; ++i) {
                    K0_36 a;
                    std::copy_n(raw+8*i,8,a.c.begin());
                    sums[j*8+i] = sums[j*8+i] + a*slots[i];
                }
            }
        }
        for (int i = 0; i < k*8; ++i)
            std::copy_n(sums[i].c.data(),8,blas.data()+(col*k*8+i)*8);
    }
#endif
    require(ref == blas, "R36 mismatch");
}

int main(int argc, char **argv) {
    try {
        checkRice();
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
        checkContraction();
        checkSumcheck();
        checkBlockTranspose();
        checkBackends(false);
#ifdef SPLIFF_ENABLE_METAL
        if (argc == 2) {
            spliff::metal_ctx().init(argv[1]);
            checkGramEpochs(true);
            checkBackends(true);
        }
        const char *backend = argc == 2 ? "CPU + Accelerate + Metal" : "CPU + Accelerate";
#else
        (void)argc;
        (void)argv;
#ifdef OSAKA_CUDA
        const char *backend = "CUDA + CPU";
#else
        const char *backend = "CPU + AVX512";
#endif
#endif
        printf("PASS segmented radix-64 bridge, Gram epochs, block images, sparse packs, scatter, hints, exact lift, parallel fold, block transpose, sumcheck, R36, B4, Bin1, INT8 (%s)\n",
               backend);
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
