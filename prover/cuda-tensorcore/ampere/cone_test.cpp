// Link against the exact public parameter object used by the reader.
// The forward implementation below exists only in this diagnostic.
#define CONE_TEST
#include "zen.hpp"
#include "adjoint.hpp"

// Check the independent ripple solver against every original signed op,
// including negative Horner temporaries, for one slice per packing.
template<class U>
static void checkSlice(const Dag &d, const Statement &s) {
    auto p = reinterpret_cast<const U *>(s.pub.data());
    int stride = s.lanes / (8 * sizeof(U));
    vector<U> w(s.n * stride), v(s.n * stride);
    referencePlanes(d, p, w.data(), v.data(), stride);
    vector<i64> x(d.size());
    x[1] = 1;
    for (int b = 0; b < int(8 * sizeof(U)); ++b) {
        auto bit = [&](U a) { return i64(a >> b & 1); };
        for (int i = 0; i < s.inputs; ++i)
            x[2 + i] = bit(p[i * stride]);
        for (int i = 0; i < s.n; ++i)
            x[d.wbase + i] = bit(w[i * stride]);
        int id = d.base;
        for (auto &op : d.ops) {
            i64 acc = 0;
            for (int j = 0; j < op.count; ++j)
                acc += x[op.src[j]] * op.scale[j];
            x[id++] = acc;
        }
        for (int i = 0; i < s.n; ++i)
            CHECK(x[d.v[i]] == bit(v[i * stride]));
        for (int i = 0; i < s.outputs; ++i)
            CHECK(x[d.out[i]] == bit(p[(s.inputs + i) * stride]));
    }
}

static void transposeTest(Kind kind) {
    Statement s(kind);
    Dag d(kind);
    loadCircuit(d, kind);
    auto digest = coneDigest(d);
    CHECK(!memcmp(digest.data(), pcs::public_parameters + 4 * int(kind), digest.size()));
    Hash seed("spliff/test/transpose");
    seed.put(digest);
    if (s.work.stem) {
        vector<u8> secret(size_t(s.count()) * s.secretBytes());
        if (!secret.empty())
            seed.expand(secret.data(), secret.size());
        if (s.sim)
            seed.expand(s.records.data(), s.records.size());
        s.prepare(secret, true);
        if (s.lanes == 16)
            checkSlice<u16>(d, s);
        else
            checkSlice<u64>(d, s);
    }
    Sample sm(seed);
    int lo = std::countr_zero(unsigned(s.lanes));
    F factor = sm.field();
    vector<F> r(s.bits), out(s.outputs), x(d.size());
    for (auto *v : {&r, &out})
        for (auto &z : *v)
            z = sm.field();
    // Arbitrary extension-field values exercise signed intermediate wires,
    // without assuming the forward assignment satisfies the relation.
    for (int j = 1; j < d.base; j++)
        x[j] = sm.field();
    int j = d.base;
    for (auto &op : d.ops) {
        for (int k = 0; k < op.count; k++)
            x[j] = x[j] + F::from(op.scale[k]) * x[op.src[k]];
        j++;
    }
    auto weights = eq(r.data() + lo, s.bits - lo);
    F lhs{}, rhs{};
    for (int i = 0; i < d.n; ++i)
        lhs = lhs + weights[i] * x[d.v[i]] * factor;
    for (int i = 0; i < s.outputs; ++i)
        lhs = lhs + out[i] * x[d.out[i]];
    std::function<void(vector<F> &)> reverse;
    auto a = pcs::adjoint(d, s, r, lo, factor, reverse, out);
    reverse(a);
    for (int i = 0; i < d.base; ++i)
        rhs = rhs + a[i] * x[i];
    CHECK(lhs == rhs);
    // V1 and V3 are per H-bit block. V2/V6/V7 count Boolean rows
    // only. Bound both Gram arms, folded sums, and the signed limb MACs.
    constexpr u64 z = K * 127, pitch = H;
    static_assert(B_proj_sq == 9216ull * 9216 && R == 256);
    static_assert(z == Zmax && pitch * z * z == (256 * z) * (256 * z));
    static_assert(u64(H) * H * R < (1ull << 63));
    static_assert(u64(H) * P[0] < (1ull << 48)); // B4 binary dot, each residue
    static_assert(u64(H) * z < prime / 2);        // V5 signed projection
    u64 padded = s.blocks() * pitch;
    CHECK(padded * K < (1ull << 31));             // V7 signed 32-bit limb dot
    // Integer lift guard for honest Boolean V and |G| <= m. These
    // hypotheses are independent of the folded W coordinate bound.
    CHECK(2 * ((1ull << s.bits) + s.m) * z * z < prime);
    CHECK(2 * ((1ull << s.bits) + s.m) * z < prime);
    CHECK(padded * (K / 256) < (1ull << 30));     // FastBool Hamming distances
    CHECK(s.blocks() * H >= s.m && s.m % 32 == 0);
    printf("PASS %s K=%d slots=%d blocks=%d transpose and bounds\n", s.name(), K, s.n, s.blocks());
}

int main() {
    for (int i = 0; i < workCount; ++i)
        transposeTest(Kind(i));
}
