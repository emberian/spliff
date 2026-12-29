#include "zen.hpp"
#include "bridge.hpp"
#include "image.hpp"
#include "partial.hpp"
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
                        ref[t] =
                            (ref[t] + u64(input[t % 256]) * key.freq[(i * L + r) * Row + t]) % P[i];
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
    CHECK(cdt.accept(0, coins) && !cdt.accept(1ll << 54, coins));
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
    pcs::KeyMap key(3);
    vector<i32> x(key.n);
    Sample s(Hash("ring unit test"));
    auto w = pcs::randoms(s, pcs::width);
    for (auto &v : x)
        v = int(s.limb() & 65535) - 32768;
    auto u = key.apply([&](int j) { return x[j]; });
    auto a = key.transpose(w);
    Dot p, q;
    for (int j = 0; j < pcs::width; j++)
        p.add(w[j], u[j]);
    for (int j = 0; j < key.n; j++)
        q.add(a[j], x[j]);
    CHECK(p.sum() == q.sum());
    for (int b : {8, 16})
        for (i64 v : array<i64, 7>{-127, -1, 0, 1, 32768, -32768, i64(prime) - 1}) {
            i32 z[8];
            pcs::split(v, b, 64 / b, z);
            i128 total = 0;
            for (int i = 64 / b; i-- > 0;)
                total = total * (1 << b) + z[i];
            CHECK(total == v);
        }
}
// Check the previous partial transform against a direct convolution.
static void partialNTT() {
    using namespace pcs;
    KeyMap key(3);
    PartialNTT plan(key);
    constexpr int n = PartialNTT::N, offset = PartialNTT::lutSize;
    auto &t = plan.data;
    for (u32 word : {0U, 1U, 0x80000000U, 0xbab3a105U, ~0U}) {
        auto ref = key.apply([&](int j) { return j < D ? (word >> j) & 1U : 0U; });
        Quadratic transformed[n] = {};
        for (int k = 0; k < n; k++) {
            Quadratic x{}, y{};
            for (int plane = 0; plane < 4; plane++) {
                x = x + t[(plane * 16 + ((word >> (4 * plane)) & 15)) * n + k];
                y = y + t[(plane * 16 + ((word >> (16 + 4 * plane)) & 15)) * n + k];
            }
            transformed[k] = x + y * Quadratic{0, 1};
        }
        for (int poly = 0; poly < pcs::rank; poly++)
            for (int j = 0; j < n; j++) {
                Quadratic v{};
                for (int k = 0; k < n; k++)
                    v = v + transformed[k] * t[offset + n * n + poly * n + k] * t[offset + j * n + k];
                CHECK(v.a == ref[poly * D + j] && v.b == ref[poly * D + j + n]);
            }
    }
}
// Decode the Vulkan byte layout and evaluate the interpolation polynomial
// directly. The zero case isolates the correction for complemented bits.
static void binaryImage() {
    using namespace pcs;
    KeyMap key(0);
    BinaryPlan plan(key);
    const auto &a = plan.data;
    constexpr int basis[3][3] = {{1, -1, 0}, {0, -1, 1}, {0, 1, 0}};
    constexpr u32 masks[] = {5, 10, 15, 3, 12, 15};
    array<u32, H / D> w{};
    for (int trial = 0; trial < 3; ++trial) {
        if (trial == 1)
            w.fill(~0u);
        if (trial == 2)
            Hash("binary image test").expand(w.data(), sizeof(w));
        auto ref = key.apply([&](int i) { return (w[i / D] >> (i % D)) & 1u; });
        i128 result[width] = {};
        for (int t = 0; t < BinaryPlan::products; ++t) {
            int h = t / 9, lo = t % 3, hi = t / 3 % 3;
            u32 mask = (masks[lo] & masks[hi + 3]) * 0x11111111u;
            i128 sums[pcs::rank] = {};
            auto bytes = a.data() + BinaryPlan::header + t * BinaryPlan::words;
            for (int r = 0; r < H / D; ++r) {
                u32 x = ((w[r] & a[h]) ^ a[32 + h]) & mask;
                int v = 0;
                for (; x; x &= x - 1) {
                    int j = std::countr_zero(x) / 4 % 4;
                    v += h % 7 < 4 ? 1 : 1 << (h % 7 == 6 ? 3 - j : j);
                }
                CHECK(v <= 120);
                for (int k = 0; k < 32; ++k) {
                    u32 pack = bytes[r / 16 * 128 + k * 4 + r / 4 % 4];
                    sums[k % 4] += i128(v * u8(pack >> (8 * (r % 4)))) << (8 * (k / 4));
                }
            }
            for (int j = 0; j < pcs::rank; ++j) {
                int off = 512 + (4 * t + j) * 2;
                sums[j] -= a[off] | (u64(a[off + 1]) << 32);
                for (int m = 0; m < 8; ++m)
                    for (int u = 0; u < 3; ++u)
                        for (int v = 0; v < 3; ++v) {
                            int k = 4 * m + 2 * u + v;
                            int f = i32(a[64 + 32 * m + h]) * basis[hi][u] * basis[lo][v];
                            result[j * D + k % D] += sums[j] * (k < D ? f : -f);
                        }
            }
        }
        for (int i = 0; i < width; ++i)
            CHECK(fromSigned(result[i]) == ref[i]);
    }
}
int main() {
    u64 xy[] = {0x6373656420737265, 0x6c6c657661727420}, rs[2];
    simon(xy, rs);
    CHECK(rs[0] == 0x49681b1e1e54fe3f && rs[1] == 0x65aa832af84e0bbc);
    arithmetic();
    folds();
    matrices();
    libra();
    rings();
    partialNTT();
    binaryImage();
    terminalChecks();
    printf("PASS K=%d arithmetic, mixer, signed tails, B4, V6/V7, partial NTT, binary image, "
           "Bin1, Libra, CDT, shift and rank\n", K);
}
