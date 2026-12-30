// Run from the staged tensor build. Compare the fast paths to independent
// integer implementations, including encodings a canonical writer never emits.
#include "common.hpp"
#include "compact36.hpp"
#include <random>

namespace c = compact36;
static void rice(const vector<u64> &zz) {
    int best = c::golomb_rice_canonical_k(zz.data(), zz.size());
    auto accepts = [&](const vector<u8> &buf) {
        c::BitReader in(buf.data(), buf.size());
        vector<i64> v(zz.size());
        if (!in.get_golomb_rice(v.data(), v.size()) || !in.at_exact_end())
            return false;
        for (size_t j = 0; j < v.size(); ++j)
            CHECK(c::golomb_rice_zigzag(v[j]) == zz[j]);
        return true;
    };
    for (int k = 0; k <= c::GOLOMB_RICE_MAX_K; ++k) {
        c::BitWriter out;
        out.put_byte(u8(k));
        bool feasible = true;
        for (auto x : zz) {
            u64 q = x >> k;
            if (q > c::GOLOMB_RICE_MAX_Q) {
                feasible = false;
                break;
            }
            for (u64 i = 0; i < q; ++i)
                out.put_bits(1, 1);
            out.put_bits(0, 1);
            out.put_bits(x, k);
        }
        if (!feasible)
            continue;
        bool padding = out.bits % 8;
        out.flush_bits();
        CHECK(accepts(out.buf) == (best == k));
        if (k != best)
            continue;
        if (padding) {
            out.buf.back() |= 128;
            CHECK(!accepts(out.buf));
            out.buf.back() &= 127;
        }
        out.buf.push_back(0);
        CHECK(!accepts(out.buf));
        out.buf.resize(out.buf.size() - 2);
        CHECK(!accepts(out.buf));
    }
}

static void gram(const array<i8, 64> &a) {
    c::Gram g{};
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 64; ++j)
            g[(i - j + 64) % 64] += (i < j ? -1 : 1) * a[i] * a[j];
    CHECK(g == c::gram(a));
    for (int round = 0; round < 3; ++round) {
        c::Gram next{};
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j)
                next[(i + j) % 64] += (i + j < 64 ? 1 : -1) * g[i] * g[j];
        if (round < 2)
            c::gram_square<i64>(g);
        else
            c::gram_square<i128>(g);
        CHECK(g == next);
    }
}

int main() {
    auto rejects = [](const vector<u8> &buf) {
        c::BitReader in(buf.data(), buf.size());
        i64 x;
        CHECK(!in.get_golomb_rice(&x, 1));
    };
    rejects({u8(c::GOLOMB_RICE_MAX_K + 1), 0});
    vector<u8> excessive(2 + c::GOLOMB_RICE_MAX_Q / 8, 255);
    excessive.front() = 0;
    excessive.back() = 1;
    rejects(excessive);
    rice({});
    rice({0});
    rice({1}); // equal bit cost at k = 0 and 1
    rice({4096});
    rice({4097});
    rice({c::GOLOMB_RICE_MAX_Q << c::GOLOMB_RICE_MAX_K});
    // A lower-cost left neighbour is inadmissible at the quotient ceiling.
    vector<u64> sparse(8192);
    sparse.back() = 4097;
    rice(sparse);
    std::mt19937_64 gen(42);
    for (int i = 0; i < 256; ++i) {
        array<i8, 64> a{};
        for (auto &x : a)
            x = i8(gen() % 7) - 3;
        gram(a);
        vector<u64> zz(1 + gen() % 32);
        for (auto &x : zz)
            x = gen() >> (12 + i % 52);
        rice(zz);
        u64 v[64];
        for (auto &x : v)
            x = gen() % c::Q36;
        CHECK(c::readerDual(v) == c::ring36().vec64_to_k0_dual(v));
#if defined(__AVX512IFMA__) && defined(CAP_EMBEDDED)
        u64 wide[64];
        for (int j = 0; j < 64; ++j)
            wide[j] = v[j] + c::Q36 * (33 * 63 - 1);
        CHECK(c::readerDual(wide) == c::ring36().vec64_to_k0_dual(v));
#endif
        c::ReaderDot dot;
        c::Dot reference;
        for (int j = 0; j < 6; ++j) {
            c::Multiplier twist;
            auto x = c::residue(v + 8 * j);
            twist.set(x);
            dot.add(twist, v + 8 * (j + 1));
            reference.add(x, v + 8 * (j + 1));
        }
        CHECK(dot.value() == reference.value());
    }
#if defined(__AVX512IFMA__) && defined(CAP_EMBEDDED)
    c::Vec coeff(275), q(8 * 275), slots(8);
    for (auto vector : {&coeff, &q, &slots})
        for (auto &x : *vector)
            for (auto &y : x.c)
                y = c::Q36 - 1 - gen() % 1024;
    c::RowDot product(coeff);
    for (int n : {0, 1, 127, 128, 129, 275}) {
        c::K expected{};
        for (int j = 0; j < 8; ++j) {
            c::Dot sum;
            for (int i = 0; i < n; ++i)
                sum.add(coeff[i], q[i * 8 + j].c.data());
            expected = expected + sum.value() * slots[j];
        }
        CHECK(product(q, 0, n, slots) == expected);
    }
#endif
    puts("PASS Rice, Gram, dual and slot products");
}
