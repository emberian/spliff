#define CAP_TEST 1
#include "zen.hpp"
#include "bridge.hpp"
#include "target.hpp"
#include <limits>

static void arithmetic() {
    auto hi = std::numeric_limits<i128>::max(), lo = std::numeric_limits<i128>::min();
    for (i128 n : {lo, lo + 1, -i128(prime), i128(-1), i128(0), i128(prime), hi})
        CHECK(fromSigned(n) == u64((n % prime + prime) % prime));
    Sample s(Hash("field checks"));
    Dot d;
    F expected{};
    for (int i = 0; i < 512; i++) {
        auto x = s.field();
        CHECK((inverse(x) * x) == ONE);
        for (i64 k : array<i64, 10>{INT64_MIN, INT64_MAX, -4, -3, -1, 0, 1, 2, 3, 71}) {
            auto y = x * F::from(k);
            CHECK(y == x.times(k));
            expected = expected + y;
            d.add(x, k);
            CHECK(d.sum() == expected);
        }
    }
    // Constructor must prepare IFMA even for a hand-built mixer.
    Factors a{}, b{};
    for (auto &x : a)
        x = s.field();
    for (auto &x : b)
        x = s.field();
    Mixer mix(a, b, ONE);
    i16 v[T];
    for (int j = 0; j < T; j++)
        v[j] = (j & 1) ? INT16_MAX : INT16_MIN;
    CHECK(mix.dot(v) == mix.dot<i16>(v));
    CHECK(mix.value(mix.dot(v)) == mix.dot(v).prod() - mix.dot(v).x);
}
static void folds() {
    Fold f(0);
    Hash h("fold test");
    f.sample(h);
    // Include scalar, SIMD and 512-row boundaries and extra stride padding.
    for (size_t n : {1, 15, 16, 17, 31, 32, 33, 511, 512, 513, 543, 1025}) {
        size_t stride = (n + 31) / 32 + 2;
        vector<u32> w(stride * K);
        h.get(w.data(), w.size() * 4);
        vector<Folded> z(n * T + 1);
        z.back() = 42;
        f.cpu(w.data(), z.data(), n, stride);
        CHECK(z.back() == 42);
        for (size_t i = 0; i < n; i++)
            for (int t = 0; t < T; t++) {
                i32 sum = 0;
                for (int c = 0; c < K; c++)
                    if ((w[c * stride + i / 32] >> (i % 32)) & 1)
                        sum += f.alpha[c * T + t];
                CHECK(z[i * T + t] == sum);
            }
    }
    std::fill_n(f.alpha.p, f.alpha.n, -127);
    vector<u32> w(K, ~0u);
    array<Folded, 32 * T> z;
    f.cpu(w.data(), z.data(), 32);
    for (auto x : z)
        CHECK(x == -Zmax);
    vector<u32> g(K * K, 1);
    Target target(g.data(), f);
    CHECK(target.linear[0] == -Zmax && target.gram[0][0] == i64(Zmax) * Zmax);
    Factors unit{};
    unit[0] = ONE;
    Mixer mix(unit, unit, ONE);
    auto q = target.contract(mix);
    target.linear[0]++;
    CHECK(target.contract(mix) == q - ONE);
    target.gram[0][0]++;
    CHECK(target.contract(mix) == q);
}
static void matrices() {
    Key key(H);
    CHECK(key.compressed.size() == size_t(Rank) * 512 * 1024);
    for (auto &n : key.n) {
        array<u32, 256> a;
        Hash("B4 inversion").expand(a.data(), sizeof(a));
        for (auto &x : a)
            x %= n.p;
        auto copy = a;
        n.ntt(a.data());
        n.inverse(a.data());
        CHECK(a == copy);
    }
    Projection j;
    CHECK(j.raw.size() == 4 * 1024 * 1024);
    j.expand(Hash("projection"));
    Shared<u32> w(K * H / 32), c(K * CW);
    Hash("matrix test").expand(w.p, w.size());
#ifdef ZEN
    ZenCommit cm(key);
    cm.run(w.p, c.p);
#else
    commitCPU(key, w.p, c.p, 1);
#endif
#ifdef ZEN
    // Feed coset-major words straight to the VNNI path. Include both
    // extreme binary panels, one isolated bit per coset and dense inputs.
    vector<u64> cosets(16 * H / 64);
    Hash("coset panels").expand(cosets.data(), cosets.size() * 8);
    std::fill_n(cosets.begin(), H / 64, 0);
    std::fill_n(cosets.begin() + H / 64, H / 64, ~0ull);
    for (int s = 0; s < 4; ++s) {
        auto p = &cosets[(s + 2) * H / 64];
        std::fill_n(p, H / 64, 0);
        p[H / 64 - 4 + s] = 1ull << 63;
    }
    vector<u32> got(16 * CW);
    BinaryCommit(key).run(cosets.data(), 16, got.data());
    for (int j = 0; j < 16; ++j) {
        array<u32, CW> ref;
        imageBoth(key, L, [&](int i) {
            return int((cosets[j * H / 64 + i / 256 * 4 + i % 4] >> (i % 256 / 4)) & 1);
        }, ref.data());
        CHECK(std::equal(ref.begin(), ref.end(), got.begin() + j * CW));
    }
#endif
    // The separate block B4 map must commute with folding at every
    // coordinate of both moduli, including the last polynomial.
    static_assert(CW == 2 * Rank * 256 && Rank == (K == 256 ? 7 : 8));
    Fold f(H);
    f.sample(Hash("B4 fold"));
    vector<Folded> z(H * T);
    f.cpu(w.p, z.data(), H);
    par(T, [&](int t) {
        array<u32, CW> folded;
        imageBoth(key, L, [&](int i) { return int(z[i * T + t]); }, folded.data());
        for (int i = 0; i < CW; ++i) {
            i64 sum = 0;
            for (int j = 0; j < K; ++j)
                sum += i64(c[j * CW + i]) * f.alpha[j * T + t];
            i64 p = P[i / Row];
            CHECK(folded[i] == (sum % p + p) % p);
        }
    });
    Shared<i32> y(K * R);
    projectCPU(j, w.p, y.p, 1);
    for (int b : {0, 1, K - 1}) {
        auto src = w.p + size_t(b) * H / 32;
        for (int k : {1, 3, 5, 256}) {
            u32 result[CW];
            imageBoth(key, k, [&](int i) { return int((src[i / 32] >> (i % 32)) & 1); }, result);
            if (k == 256)
                CHECK(!memcmp(result, c.p + b * CW, sizeof(result)));
            for (int i = 0; i < 2; i++) {
                array<u32, Row> ref{};
                for (int r = 0; r < k; r++) {
                    u32 input[256];
                    for (int t = 0; t < 256; t++)
                        input[t] = (src[r * 8 + t / 32] >> (t % 32)) & 1;
                    key.n[i].ntt(input);
                    for (int t = 0; t < Row; t++)
                        ref[t] = (ref[t] + u64(input[t % 256]) * key.freq[(i * L + r) * Row + t]) % P[i];
                }
                CHECK(!memcmp(ref.data(), result + i * Row, sizeof(ref)));
            }
        }
        for (int r : {0, 1, 175, 255}) {
            int sum = 0;
            auto p = j.raw.p + size_t(2 * r) * H / 32;
            for (int bit = 0; bit < H; bit++)
                if ((src[bit / 32] >> (bit % 32)) & 1) {
                    sum += int((p[bit / 32] >> (bit % 32)) & 1) -
                           int((p[H / 32 + bit / 32] >> (bit % 32)) & 1);
                }
            CHECK(sum == y[b * R + r]);
        }
    }
}
// Compare the degree-256 product in each B4 prime to the degree-64
// action used by the carry equations. Exercise all four cosets and
// both signs of the negacyclic wrap independently of the swizzle.
static void b4Basis() {
    using namespace pcs;
    KeyMap map(0);
    auto &key = *map.b4;
    array<u32, H / 32> words;
    Hash("basis switch").expand(words.data(), sizeof(words));
    auto bit = [&](int i) { return int((words[i / 32] >> (i % 32)) & 1); };
    array<u32, CW> cm;
    imageBoth(key, L, bit, cm.data());
    for (int k = 0; k < CW; k += 256)
        key.n[k / Row].inverse(cm.data() + k);
    par(CW / D, [&](int out) {
        i64 sum[D]{};
        for (int t = 0; t < H / D; ++t) {
            i64 a[D];
            Ring x{};
            for (int i = 0; i < D; i++) {
                a[i] = map.a[t * CW + out * D + i];
                x[i] = bit((t / 4) * 256 + 4 * i + t % 4);
            }
            shift(x, a, sum);
        }
        i64 p = modulus(0, out * D);
        for (int i = 0; i < D; i++)
            CHECK((sum[i] % p + p) % p == cm[out / 4 * 256 + 4 * i + out % 4]);
    });
}
static void libra() {
    // Exercise more than 22 coordinates, with no large fixture needed.
    Tape w(true);
    Libra mask(33), hidden(33);
    Coins coins({}, true);
    mask.sample(coins);
    Sample rand(coins.next());
    Sum prover(w, mask, {}, Pair{rand.field(), rand.field()});
    for (int i = 0; i < 32; ++i)
        prover.consume({});
    Pair end = prover.finish({});
    Tape reader(true);
    reader.prove = false;
    reader.buf = w.buf;
    Sum verifier(reader, hidden, {}, {});
    CHECK(end == verifier.finish({}));
    CHECK(w.h.digest() == reader.h.digest() && verifier.prefix == prover.prefix);
    reader.end();
    CDT cdt;
    Short z(4096);
    cdt.draw(z, coins);
    for (auto x : z)
        CHECK(std::abs(x) <= 14 * Sigma);
    CHECK(cdt.accept(0, coins) && !cdt.accept(1ll << CDT::factorCount, coins));
}
static void terminalChecks() {
    using namespace pcs;
    CHECK(allowedShift(variance / 144));
    CHECK(!allowedShift(variance / 144 + 1));
    KeyMap key(last);
    CHECK(blindOnto(key));
    std::fill(key.a.end() - blind * pcs::rank, key.a.end(), 0);
    CHECK(!blindOnto(key));
    array<F, 3> basis{ONE, F{0, 1, 0}, F{0, 0, 1}};
    CHECK(spansCubic(basis));
    basis[2] = basis[0] + basis[1];
    CHECK(!spansCubic(basis));
    Ring c{};
    i32 x[D];
    i64 actual[D] = {}, expected[D] = {};
    for (int i = 0; i < D; i++) {
        c[i] = i % 16 - 8;
        x[i] = i % 2 ? -Zmax : Zmax;
    }
    shift(c, x, actual);
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++)
            expected[(i + j) % D] += i64(i + j < D ? c[i] : -c[i]) * x[j];
    CHECK(!memcmp(actual, expected, sizeof(actual)));
}
static void rings() {
    using namespace pcs;
    static_assert(D == 64 && width == 1280);
    Sample s(Hash("ring unit test"));
    for (int b : {8, 16})
        for (i64 v : array<i64, 7>{-127, -1, 0, 1, 32768, -32768, i64(prime) - 1}) {
            i32 z[8];
            split(v, b, 64 / b, z);
            i128 total = 0;
            for (int i = 64 / b; i-- > 0;)
                total = total * (1 << b) + z[i];
            CHECK(total == v);
        }
    // Balanced low limbs can carry into a top digit of 512.
    array<i64, D> images{};
    for (int j = 0; j < D; j++)
        images[j] = j < 8 ? array<i64, 8>{0, 255, 256, 511, 512, 131072, Q36 / 2, Q36 - 1}[j]
                          : s.limb() % Q36;
    auto digits9 = Engine::reset(images.data(), D, 9, 4);
    for (int j = 0; j < D; j++) {
        i64 y = digits9[4 * j + 3];
        CHECK(0 <= y && y <= 512);
        for (int k = 2; k >= 0; k--) {
            int v = digits9[4 * j + k];
            CHECK(-256 <= v && v < 256);
            y = 512 * y + v;
        }
        CHECK(y == images[j]);
    }
    Ring one{};
    CHECK(!unit(one));
    one[0] = 1;
    CHECK(unit(one));
    array<u64, D> f{};
    for (auto &x : f)
        x = s.limb() % Q36;
    auto p = f;
    transform(p.data());
    for (int i = 0; i < slots; i++)
        for (int j = 0; j < degree; j++) {
            u64 t = 0;
            for (int k = slots; k-- > 0;)
                t = (u128(t) * twist(i) + f[k * degree + j]) % Q36;
            CHECK(t == p[i * degree + j]);
        }
    transform(p.data(), true);
    CHECK(p == f);

    // Compare the IFMA and scalar partial products with an independent
    // signed negacyclic convolution, including the last input ring.
    KeyMap key(3);
    vector<i32> x(key.n);
    for (int t : {0, 2, key.n / D - 1})
        for (int k = 0; k < D; k++)
            x[t * D + k] = int(s.limb() & 65535) - 32768;
    Image cm = key.apply(x.data());
#if defined(__AVX512IFMA__)
    // Compare all digit extremes, dense products and a partially filled
    // final tile against the one-column path with scalar reductions.
    for (int level : {1, last}) {
        KeyMap m(level);
        vector<i32> columns(4 * m.n);
        Hash("Q36 dense columns").expand(columns.data(), columns.size() * sizeof(i32));
        std::fill_n(columns.begin(), m.n, INT32_MIN);
        std::fill_n(columns.begin() + m.n, m.n, INT32_MAX);
        array<Image, 4> got;
        FourImages tile;
        tile.apply(columns.data(), m.n, m.freq.data(), got.data());
        for (int j = 0; j < 4; ++j)
            CHECK(m.apply(columns.data() + j * m.n) == got[j]);
    }
#endif
    vector<i64> z(x.begin(), x.end()), sum(cm.begin(), cm.end());
    for (int i = 0; i < width; i++) {
        i128 v = 0;
        for (int t : {0, 2, key.n / D - 1})
            for (int j = 0; j < D; j++) {
                int off = i % D - j;
                i128 a = key.a[t * width + i / D * D + (off + D) % D];
                v += (off < 0 ? -a : a) * x[t * D + j];
            }
        CHECK(cm[i] == u64((v % Q36 + Q36) % Q36));
    }
    // Contract the carry equations in both directions.
    int next = key.step + 1, nd = liftDigits(next);
    Table lifted(key.n * planes(next));
    int offset = lifted.size();
    lift(key, z, sum, lifted);
    auto w = randoms(s, width * limbs);
    auto dual = transpose(key, w);
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    CHECK(packedTranspose(key, w) == dual);
#endif
    Dot contracted, expected;
    for (int j = 0; j < key.n; j++)
        contracted.add(dual[j], z[j]);
    for (int i = 0; i < width; i++) {
        expected.add(w[i], sum[i]);
        for (int l = 0; l < limbs; l++) {
            i64 v = 0;
            for (int j = nd; j-- > 0;)
                v = v * (1ll << bits(next)) + lifted[offset + (i * limbs + l) * nd + j];
            contracted.add(carryWeight(key, w, i, l), v);
        }
    }
    CHECK(contracted.sum() == expected.sum());
    auto c = draw(Hash("contraction"), 1).front();
    Dot check;
    for (int j = 0; j < D; j++)
        check.add(w[j], c[j]);
    CHECK(ShortDot(w.data())(c) == check.sum());
    for (int edge : {-128, -8, 0, 7, 127}) {
        array<F, D> boundary;
        c.fill(edge);
        Dot ref;
        for (int j = 0; j < D; j++) {
            boundary[j] = {prime - 1, j % 2 ? 0 : prime - 1, 1ull << 60};
            ref.add(boundary[j], edge);
        }
        CHECK(ShortDot(boundary.data())(c) == ref.sum());
    }
    Eval corr;
    correlate(w.data(), w.data() + D, corr.data());
    for (int k = 0; k < D; k++) {
        F v{};
        for (int j = 0; j < D; j++) {
            auto t = w[j] * w[D + (k + j) % D];
            v = k + j < D ? v + t : v - t;
        }
        CHECK(v == corr[k]);
    }
}
#ifdef SPLIFF_Q36_CAP
namespace cap = compact36;
// Independent full negacyclic squares check the half-width autocorrelation
// path used by the deterministic challenge sampler.
static void checkGram() {
    Hash seed("Q36 test samples");
    cap::Dot dot;
    cap::K reference{};
    for (int i = 0; i < 768; ++i) {
        auto x = cap::cap_k0(seed, "a", i);
        auto y = cap::cap_k0(seed, "b", i);
        if (i % 3 == 0) {
            x.c.fill(cap::Q36 - 1);
            y.c.fill(cap::Q36 - 1);
        }
        dot.add(x, y.c.data());
        reference = reference + x * y;
        CHECK(dot.value() == reference);
    }
    for (int m : cap::cols) {
        cap::Gram row{};
        for (int i = 0; i < m; i++) {
            auto c = cap::cap_challenge(seed, "test", i);
            auto g = cap::gram(c);
            for (int j = 0; j < 64; j++)
                row[j] += g[j];
        }
        auto v = row;
        for (int k = 0; k < 3; k++) {
            cap::Gram square{};
            for (int i = 0; i < 64; i++)
                for (int j = 0; j < 64; j++)
                    square[(i + j) % 64] += v[i] * (i + j < 64 ? v[j] : -v[j]);
            v = square;
        }
        u128 norm = 0;
        for (auto x : v)
            norm += x < 0 ? -x : x;
        for (u64 limit : {cap::row_op(m) / 2, cap::row_op(m), cap::row_op(m) * 2}) {
            u128 bound = 1;
            for (int j = 0; j < 8; j++)
                bound *= limit;
            CHECK(cap::below(row, limit) == (norm <= bound));
        }
        seed.put(m);
    }
}

// Compare the streaming decoder with the exhaustive cost search, including
// a tie at k=0 and vectors where the quotient cap excludes small k.
static void checkRice() {
    for (auto zz : {vector<u64>{0}, vector<u64>{1}, vector<u64>{2},
                    vector<u64>{4096, 4097, 0, 0, 0, 0}, vector<u64>{(1ull << 39) - 1, 1ull << 39},
                    vector<u64>{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 63}}) {
        int best = cap::golomb_rice_canonical_k(zz.data(), zz.size());
        for (int k = 0; k <= cap::GOLOMB_RICE_MAX_K; ++k) {
            if ((*std::max_element(zz.begin(), zz.end()) >> k) > cap::GOLOMB_RICE_MAX_Q)
                continue;
            cap::BitWriter writer;
            writer.put_byte(k);
            for (u64 v : zz) {
                for (u64 j = 0; j < (v >> k); ++j)
                    writer.put_bits(1, 1);
                writer.put_bits(0, 1);
                if (k)
                    writer.put_bits(v & ((1ull << k) - 1), k);
            }
            int pad = writer.bits;
            writer.flush_bits();
            auto decode = [&](size_t n) {
                cap::BitReader reader(writer.buf.data(), n);
                vector<i64> values(zz.size());
                if (!reader.get_golomb_rice(values.data(), values.size()) || !reader.at_exact_end())
                    return false;
                for (size_t j = 0; j < zz.size(); ++j)
                    CHECK(cap::golomb_rice_zigzag(values[j]) == zz[j]);
                return true;
            };
            CHECK(decode(writer.buf.size()) == (best == k));
            CHECK(!decode(writer.buf.size() - 1));
            if (pad) {
                writer.buf.back() |= 128;
                CHECK(!decode(writer.buf.size()));
            }
        }
    }
    vector<u8> malformed(515, 255);
    malformed[0] = 0;
    cap::BitReader reader(malformed.data(), malformed.size());
    i64 x;
    CHECK(!reader.get_golomb_rice(&x, 1));
}
static void prefixOpening() {
    using Root = array<u8, cap::Opening::rootBytes>;
    array<Root, 2> roots{};
    array<i32, 2 * 64> x;
    array<F, 3 * 64> weights{};
    Sample rng(Hash("Q36 lift test"));
    Dot dot;
    cap::Opening writer;
    for (int j = 0; j < 2; j++) {
        int bound = j ? 128 : 512;
        for (int i = 0; i < 64; i++) {
            x[j * 64 + i] = i % 2 ? bound : -bound;
            auto &w = weights[j * 128 + i];
            w = rng.field();
            dot.add(w, x[j * 64 + i]);
        }
        writer.append(true, &x[j * 64], 64, 128 * j, bound, roots[j].data());
    }
    // Keep the seed constant to test the actual prefix equations in
    // isolation, including non-contiguous offsets and both digit limits.
    auto seed = Hash("Q36 fixed opening transcript").digest();
    vector<u8> wire;
    size_t pos = 0;
    int tries = writer.finish(true, seed, std::span<const F>(weights), dot.sum(), wire, pos);
    CHECK(tries > 0 && pos == wire.size() && pos < Tape::limit);
    auto accepts = [&](F target) {
        cap::Opening reader;
        for (int j = 0; j < 2; j++)
            reader.append<i32>(false, nullptr, 64, 128 * j, j ? 128 : 512, roots[j].data());
        size_t at = 0;
        try {
            reader.finish(false, seed, std::span<const F>(weights), target, wire, at);
            return at == wire.size();
        } catch (const std::invalid_argument &) {
            return false;
        }
    };
    CHECK(accepts(dot.sum()));
    CHECK(!accepts(dot.sum() + ONE));
    std::swap(roots[0], roots[1]);
    CHECK(!accepts(dot.sum()));
    std::swap(roots[0], roots[1]);
    weights[128] = weights[128] + ONE;
    CHECK(!accepts(dot.sum()));
    weights[128] = weights[128] - ONE;
    wire.push_back(0);
    CHECK(!accepts(dot.sum()));
}
#endif
int main() {
    u64 xy[] = {0x6373656420737265, 0x6c6c657661727420}, rs[2];
    simon(xy, rs);
    CHECK(rs[0] == 0x49681b1e1e54fe3f && rs[1] == 0x65aa832af84e0bbc);
    arithmetic();
    folds();
    matrices();
    b4Basis();
    libra();
    rings();
    terminalChecks();
#ifdef SPLIFF_Q36_CAP
    checkGram();
    checkRice();
    prefixOpening();
    printf("PASS K=%d Q36 row bounds, signed prefix lift, target, order and framing\n", K);
#endif
    printf("PASS K=%d arithmetic, mixer, signed tails, B4, Q36, partial NTT, carries, "
           "Bin1, Libra, CDT, shift and rank\n",
           K);
}
