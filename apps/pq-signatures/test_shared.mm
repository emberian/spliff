// The direct computation deliberately does not use any bridge weights or
// decomposition helpers. Padding contains nonzero data to test exclusion.
#include <spliff/streamed_relation.hpp>
#include <cstdio>

using namespace spliff;

static void check(int k, int lanes) {
    Hash seed("spliff/test/shared-rows/v1");
    seed.put(k);
    SampleFp3 rand(seed);
    StreamedRelation rel(k, lanes, 65536 / lanes + 3, 1, seed.digest(), {},
                         StreamedRelation::V8::SharedRows);
    auto &s = rel.shape;
    auto h = rel.layout();
    StreamedDigits compact(h, k, true);
    auto compare = [&](int first, int count, const i64 *x) {
        i8 expected[5 * 64], actual[64];
        pack_ring_planar_i64(x, count, expected);
        for (int l = 0; l < count; ++l) {
            auto plane = compact.ring(first + l, actual);
            SPLIFF_CHECK(std::equal(plane, plane + 64, expected + 64 * l));
        }
    };
    for (int first : {0, h.r_u1_c - 5}) {
        u32 residues[64];
        i64 values[64];
        for (int i = 0; i < 64; ++i)
            values[i] = residues[i] = rand.limb() % P_B4[i % 2];
        values[0] = residues[0] = P_B4[0] - 1;
        values[1] = residues[1] = P_B4[1] - 1;
        values[2] = residues[2] = 42;
        values[3] = residues[3] = 43;
        compact.put_image(first, residues);
        compare(first, 5, values);
    }
    KroneckerAdjointWeights kw;
    kw.adj_w.zero(s.n);
    for (int i = 0; i < s.n; ++i) kw.adj_w[i] = rand.field();
    for (int i = 0; i < lanes; ++i) kw.eq_lane.push_back(rand.field());
    vector<Fp3> a(s.T), d(s.T);
    auto scale = rand.field();
    PairFp3 direct{};
    for (int t = 0; t < s.T; ++t) {
        a[t] = rand.field();
        d[t] = rand.field();
        Fp3 dot{};
        for (int row = 0; row < s.m_padded; row += 64) {
            i64 z[64];
            for (int e = 0; e < 64; ++e) {
                int i = row + e;
                z[e] = e == 0 ? s.z_max : e == 1 ? -s.z_max :
                       i64(rand.limb() % (2 * s.z_max + 1)) - s.z_max;
                if (i < s.m)
                    dot = dot + (kw.adj_w[i / lanes] * kw.eq_lane[i % lanes]).times(z[e]);
            }
            int first = h.r_z_start + (t * s.m_padded + row) / 64 * 3;
            compact.put_fold(first, z);
            compare(first, 3, z);
        }
        direct = direct + PairFp3{a[t], d[t]} * (scale * dot);
    }
    SharedV8 v8(a, d);
    vector<i64> sums(h.r_dv8 / 5 * 64);
    v8.pack(s, h, kw, scale, compact, sums);
    for (int i = 0; i < h.r_dv8 / 5; ++i)
        pack_ring_planar_i64(&sums[i * 64], 5, &compact[size_t(h.r_dv8_start + 5 * i) * 64]);
    array<array<i128, 60>, 3> x{}, y{};
    v8.accumulate(s.B_blks, h.r_dv8_start, compact, x, y);
    auto reconstruct = [](const auto &limbs) {
        Fp3 f{};
        for (int i = 59; i >= 0; --i)
            f = f.times(4) + Fp3{fp61_from_signed(limbs[0][i]), fp61_from_signed(limbs[1][i]),
                                 fp61_from_signed(limbs[2][i])};
        return f;
    };
    SPLIFF_CHECK(direct.x == reconstruct(x) && direct.y == reconstruct(y));
    printf("PASS shared V8 K=%d T=%d lanes=%d blocks=%d\n", k, s.T, lanes, s.B_blks);
}

int main() {
    for (size_t j = 0; j < std::size(CDT_CUTS); ++j) {
        auto x = CDT_CUTS[j].cut;
        SPLIFF_CHECK(streamed_magnitude(x - 1) == int(j));
        SPLIFF_CHECK(streamed_magnitude(x) == int(j + 1));
    }
    SPLIFF_CHECK(streamed_magnitude(~u128{}) == std::size(CDT_CUTS));
    auto seed = Hash("spliff/test/b4-coins").digest();
    vector<i32> chunks(4096 * 17 + 43);
    vector<i64> scalar(chunks.size());
    CdtGaussianSampler(seed).fill_gaussian(scalar.data(), scalar.size(), 7);
    streamed_b4_coins(seed, chunks);
    SPLIFF_CHECK(std::equal(scalar.begin(), scalar.end(), chunks.begin()));
    check(64, 1);
    check(256, 11);
    check(1024, 512);
}
