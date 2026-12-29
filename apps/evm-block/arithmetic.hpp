#pragma once
#include <gmpxx.h>
using Z = mpz_class;
using Digest = array<u8, 32>;
using Wide = array<u64, 8>;
struct Signature {
    Digest z, r, s, x, y;
    u8 v, kind, pad[6];
};
struct ALU {
    u32 clock, op;
    Digest a, b, c, z;
};
struct Reduction {
    Wide multiple, remainder, product;
};
struct Multiply {
    array<u64, 4> a, b;
    Wide result;
};
struct Logic {
    array<u64, 4> a, b, xr, both;
};
struct Addition {
    array<u64, 4> a, b, sum;
};
static Z integer(const Digest &x) {
    Z r;
    mpz_import(r.get_mpz_t(), 32, 1, 1, 0, 0, x.data());
    return r;
}
template <size_t N> static array<u64, N> limbs(const Z &x) {
    CHECK(x >= 0 && mpz_sizeinbase(x.get_mpz_t(), 2) <= 64 * N);
    array<u64, N> a{};
    mpz_export(a.data(), nullptr, -1, 8, 0, 0, x.get_mpz_t());
    return a;
}
static Z mod(const Z &a, const Z &m) {
    Z r;
    mpz_mod(r.get_mpz_t(), a.get_mpz_t(), m.get_mpz_t());
    return r;
}
static const Z radix = Z(1) << 256, mask = radix - 1;
static const Z Pcurve("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16);
static const Z Ncurve("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141", 16);
// Exact four-by-four products, verified on public operands. The cone adder
// proves every bit of the carry chain in q*m + r = a*b.
static Wide product(const Z &a, const Z &b) {
    auto x = limbs<4>(a), y = limbs<4>(b);
    Wide v{};
    for (int i = 0; i < 4; i++) {
        u128 carry = 0;
        for (int j = 0; j < 4; j++) {
            u128 w = u128(x[i]) * y[j] + v[i + j] + carry;
            v[i + j] = u64(w);
            carry = w >> 64;
        }
        v[i + 4] = u64(carry);
    }
    return v;
}
struct Arithmetic {
    vector<Reduction> reductions, constants;
    vector<Multiply> products;
    size_t fp = 0, fq = 0;
    Z mul(const Z &a, const Z &b, const Z &m) {
        Z ab = a * b, q, r;
        mpz_fdiv_qr(q.get_mpz_t(), r.get_mpz_t(), ab.get_mpz_t(), m.get_mpz_t());
        Wide v = product(a, b);
        CHECK(v == limbs<8>(ab));
        Wide d = m == radix ? limbs<8>(q << 256) : product(q, m);
        products.push_back({limbs<4>(a), limbs<4>(b), v});
        if (m == Pcurve)
            constants.push_back({d, limbs<8>(q), limbs<8>(q << 256)});
        else if (m != radix)
            products.push_back({limbs<4>(q), limbs<4>(m), d});
        reductions.push_back({d, limbs<8>(r), v});
        if (m == Pcurve)
            fp++;
        if (m == Ncurve)
            fq++;
        return r;
    }
    Z inv(const Z &a, const Z &m) {
        Z r;
        CHECK(mpz_invert(r.get_mpz_t(), a.get_mpz_t(), m.get_mpz_t()));
        CHECK(mul(a, r, m) == 1);
        return r;
    }
    struct Point {
        Z x, y;
        bool inf = false;
    };
    Point plus(const Point &a, const Point &b) {
        if (a.inf)
            return b;
        if (b.inf)
            return a;
        const Z &p = Pcurve;
        bool dbl = a.x == b.x;
        if (dbl && a.y != b.y) {
            CHECK(mod(a.y + b.y, p) == 0);
            return {0, 0, true};
        }
        Z den = dbl ? mod(2 * a.y, p) : mod(b.x - a.x, p);
        Z num = dbl ? mod(3 * mul(a.x, a.x, p), p) : mod(b.y - a.y, p);
        // The slope itself is the witness. A nonzero denominator and
        // slope*den = num replace separate inverse and multiply rows.
        Z inverse;
        CHECK(mpz_invert(inverse.get_mpz_t(), den.get_mpz_t(), p.get_mpz_t()));
        Z slope = mod(num * inverse, p);
        CHECK(mul(slope, den, p) == num);
        Z x = mod(mul(slope, slope, p) - a.x - b.x, p);
        return {x, mod(mul(slope, mod(a.x - x, p), p) - a.y, p)};
    }
    void verify(const Signature &s) {
        const Z &p = Pcurve, &n = Ncurve;
        Point g{Z("79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798", 16),
                Z("483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8", 16)};
        Point pub{integer(s.x), integer(s.y)};
        Z r = integer(s.r), b = integer(s.s);
        CHECK(r > 0 && r < n && b > 0 && b < n && pub.x < p && pub.y < p);
        CHECK(mul(pub.y, pub.y, p) == mod(mul(mul(pub.x, pub.x, p), pub.x, p) + 7, p));
        Z w = inv(b, n), u = mul(integer(s.z), w, n), v = mul(r, w, n);
        Point table[] = {{0, 0, true}, g, pub, plus(g, pub)}, acc{0, 0, true};
        for (int j = 255; j >= 0; j--) {
            int ix = mpz_tstbit(u.get_mpz_t(), j) + 2 * mpz_tstbit(v.get_mpz_t(), j);
            acc = plus(plus(acc, acc), table[ix]);
        }
        CHECK(!acc.inf && acc.x == r && mpz_tstbit(acc.y.get_mpz_t(), 0) == s.v);
    }
};
struct Tables : Arithmetic {
    vector<Logic> logic;
    vector<Addition> add;
    size_t evm = 0;
    void plus256(const Z &a, const Z &b, const Z &z) {
        CHECK(((a + b) & mask) == z);
        add.push_back({limbs<4>(a), limbs<4>(b), limbs<4>(z)});
    }
    void op(const ALU &r) {
        Z a = integer(r.a), b = integer(r.b), c = integer(r.c), z = integer(r.z);
        auto signedWord = [](const Z &x) -> Z { return x >= radix / 2 ? Z(x - radix) : x; };
        auto count = [](const Z &x) { return x >= 256 ? 256u : unsigned(x.get_ui()); };
        switch (r.op) {
        case 1:
            plus256(a, b, z);
            break;
        case 2:
            CHECK(mul(a, b, radix) == z);
            break;
        case 3:
            plus256(b, z, a);
            break;
        case 4:
        case 5:
        case 6:
        case 7: {
            if (!b) {
                CHECK(!z);
                break;
            }
            if (r.op & 1) {
                a = signedWord(a);
                b = signedWord(b);
            }
            Z q = a / b, rem = a % b;
            CHECK(((r.op <= 5 ? q : rem) & mask) == z);
            Z u = mul(abs(q), abs(b), radix);
            plus256(u, abs(rem), abs(a));
            break;
        }
        case 8: {
            if (!c) {
                CHECK(!z);
                break;
            }
            Z q = (a + b) / c;
            CHECK(z < c && q * c + z == a + b);
            products.push_back({limbs<4>(q), limbs<4>(c), product(q, c)});
            reductions.push_back({product(q, c), limbs<8>(z), limbs<8>(a + b)});
            break;
        }
        case 9:
            if (c) {
                CHECK(mul(a, b, c) == z);
            } else
                CHECK(!z);
            break;
        case 10: {
            Z p = 1;
            while (b != 0) {
                if (mpz_odd_p(b.get_mpz_t()))
                    p = mul(p, a, radix);
                b >>= 1;
                if (b != 0)
                    a = mul(a, a, radix);
            }
            CHECK(p == z);
            break;
        }
        case 11: {
            if (a < 32) {
                unsigned n = (a.get_ui() + 1) * 8;
                Z m = (Z(1) << n) - 1;
                if (mpz_tstbit(b.get_mpz_t(), n - 1))
                    b |= mask ^ m;
                else
                    b &= m;
            }
            CHECK(b == z);
            break;
        }
        case 0x10:
        case 0x11:
        case 0x12:
        case 0x13: {
            if (r.op & 2) {
                a ^= radix / 2;
                b ^= radix / 2;
            }
            if (r.op & 1)
                swap(a, b);
            Z d = (a - b) & mask;
            plus256(b, d, a);
            CHECK(z == (b + d >= radix));
            break;
        }
        case 0x14:
        case 0x15:
        case 0x16:
        case 0x17:
        case 0x18:
        case 0x19: {
            if (r.op == 0x15)
                b = 0;
            if (r.op == 0x19)
                b = mask;
            Z x = a ^ b, y = a & b;
            logic.push_back({limbs<4>(a), limbs<4>(b), limbs<4>(x), limbs<4>(y)});
            if (r.op <= 0x15)
                CHECK(z == (!x));
            else if (r.op == 0x16)
                CHECK(z == y);
            else if (r.op == 0x17)
                CHECK(z == x + y);
            else
                CHECK(z == x);
            break;
        }
        case 0x1a:
            CHECK(z == (a >= 32 ? Z(0) : Z((b >> (8 * (31 - a.get_ui()))) & 255)));
            break;
        case 0x1b:
            CHECK(z == ((b << count(a)) & mask));
            break;
        case 0x1c:
            CHECK(z == (b >> count(a)));
            break;
        case 0x1d:
            CHECK(z == ((signedWord(b) >> count(a)) & mask));
            break;
        case 0x1e:
            CHECK(z == (a == 0 ? 256 : 256 - mpz_sizeinbase(a.get_mpz_t(), 2)));
            break;
        default:
            CHECK(false);
        }
    }
    void build(std::span<const ALU> rows, std::span<const Signature> sigs) {
        constexpr int ALU_CHUNK = 8192;
        int nAluChunks = int((rows.size() + ALU_CHUNK - 1) / ALU_CHUNK);
        vector<Tables> aluParts(std::max(1, nAluChunks));
        par(nAluChunks, [&](int c) {
            size_t beg = size_t(c) * ALU_CHUNK, end = std::min(rows.size(), beg + ALU_CHUNK);
            for (size_t i = beg; i < end; i++)
                aluParts[c].op(rows[i]);
        });
        size_t totalAdd = 0, totalLogic = 0;
        for (int c = 0; c < nAluChunks; c++) {
            totalAdd += aluParts[c].add.size();
            totalLogic += aluParts[c].logic.size();
            evm += aluParts[c].reductions.size();
        }
        add.reserve(totalAdd);
        logic.reserve(totalLogic);
        vector<Arithmetic> parts(sigs.size());
        par(int(parts.size()), [&](int i) { parts[i].verify(sigs[i]); });
        size_t n = evm;
        for (auto &p : parts)
            n += p.reductions.size();
        reductions.reserve(n);
        constants.reserve(n);
        products.reserve(n + 2048);
        for (int c = 0; c < nAluChunks; c++) {
            add.insert(add.end(), aluParts[c].add.begin(), aluParts[c].add.end());
            logic.insert(logic.end(), aluParts[c].logic.begin(), aluParts[c].logic.end());
            constants.insert(constants.end(), aluParts[c].constants.begin(), aluParts[c].constants.end());
            products.insert(products.end(), aluParts[c].products.begin(), aluParts[c].products.end());
            fp += aluParts[c].fp;
            fq += aluParts[c].fq;
            reductions.insert(reductions.end(), aluParts[c].reductions.begin(),
                              aluParts[c].reductions.end());
        }
        for (auto &p : parts) {
            constants.insert(constants.end(), p.constants.begin(), p.constants.end());
            products.insert(products.end(), p.products.begin(), p.products.end());
            fp += p.fp;
            fq += p.fq;
            reductions.insert(reductions.end(), p.reductions.begin(), p.reductions.end());
        }
        printf("ARITH add256=%zu logic=%zu evm_reduce=%zu secp_p=%zu secp_n=%zu total_512=%zu\n",
               add.size(), logic.size(), evm, fp, fq, n);
    }
};
