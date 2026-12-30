#pragma once
#include "common.hpp"
#include <cerrno>
#include <fcntl.h>

namespace spliff {

// Magnitude CDF for exp(-x^2 / 128), with an independent sign bit.
// Rounded to 128 bits using tables() in prover/streaming-low-ram/make_cdt.py.
// Stop before the first value that rounds to 2^128.
inline constexpr struct {
    u128 cut;
    u64 live;
} CDT_CUTS[] = {
    {(u128(0x0cc42299ea1b2846ULL) << 64) | 0x87e59e2805d5c718ULL, 1},
    {(u128(0x26198a31e7087b94ULL) << 64) | 0x5b31b96bef25a05eULL, 1},
    {(u128(0x3ed8b5d2ebc74806ULL) << 64) | 0x8dafccb5d40b70b2ULL, 1},
    {(u128(0x56a52f21ad2a4858ULL) << 64) | 0xb95eb15861884a42ULL, 1},
    {(u128(0x6d2d6c23cdb0f482ULL) << 64) | 0x04e80beb74b674c7ULL, 1},
    {(u128(0x822e0300bd88bcbfULL) << 64) | 0xc92aa154f211e02fULL, 1},
    {(u128(0x9573d8f06abcd14dULL) << 64) | 0x7a84d16992a9aa44ULL, 1},
    {(u128(0xa6dd324e9aaf56fbULL) << 64) | 0x37d6051ee6785f4eULL, 1},
    {(u128(0xb659a515b43af2b3ULL) << 64) | 0x999c7e469f33d347ULL, 1},
    {(u128(0xc3e90825cd5ead68ULL) << 64) | 0x601b254792222befULL, 1},
    {(u128(0xcf998defe657113cULL) << 64) | 0x171bedb7bac2efd6ULL, 1},
    {(u128(0xd98546808e29d7d6ULL) << 64) | 0xc469e0e9f81e50a9ULL, 1},
    {(u128(0xe1cf4aabf7391a0cULL) << 64) | 0x3ff3bdfb9c9e6373ULL, 1},
    {(u128(0xe8a0d08e50659d90ULL) << 64) | 0x878396915885b063ULL, 1},
    {(u128(0xee2661dc002b2881ULL) << 64) | 0xce4ec232d69078adULL, 1},
    {(u128(0xf28d606945e1dfa9ULL) << 64) | 0x77232002589917ecULL, 1},
    {(u128(0xf601f6f022e93a37ULL) << 64) | 0x43721b93932cce73ULL, 1},
    {(u128(0xf8ad856ef1d09c3aULL) << 64) | 0xa44dc3faa16f9ae6ULL, 1},
    {(u128(0xfab58b2e9988d070ULL) << 64) | 0xd345788def477a14ULL, 1},
    {(u128(0xfc3b05c2c1bdd130ULL) << 64) | 0xbbc5275a8a3d7ca7ULL, 1},
    {(u128(0xfd5a34c819b2f693ULL) << 64) | 0x0516f6822b2bf355ULL, 1},
    {(u128(0xfe2aadde0e9c88cfULL) << 64) | 0x95a89b34043b8bf3ULL, 1},
    {(u128(0xfebfab0871b697efULL) << 64) | 0x03ff4ace05d14cfaULL, 1},
    {(u128(0xff287eb1d119d0c5ULL) << 64) | 0xa6893ccbc726c849ULL, 1},
    {(u128(0xff711b36d077aae8ULL) << 64) | 0x07568f0b44d5dfb4ULL, 1},
    {(u128(0xffa29f7bab6d7553ULL) << 64) | 0xe5d9d458a23cece7ULL, 1},
    {(u128(0xffc3dded6e81c594ULL) << 64) | 0x6d0a2c2346d54d6fULL, 1},
    {(u128(0xffd9d6fcdb6a40cbULL) << 64) | 0xc5b65074ec245ee0ULL, 1},
    {(u128(0xffe82348c40e33dbULL) << 64) | 0x5d6b80a481b2f669ULL, 1},
    {(u128(0xfff14c288123bbb2ULL) << 64) | 0x24fe99ac26ecd4ccULL, 1},
    {(u128(0xfff7130d3c4e6596ULL) << 64) | 0x51aba24379ece1b6ULL, 1},
    {(u128(0xfffaa9514aa8a6ddULL) << 64) | 0x6f57e7673dc80075ULL, 1},
    {(u128(0xfffcdaa46700bd73ULL) << 64) | 0xfc9cb37c87c731ebULL, 1},
    {(u128(0xfffe2c740ced1a5bULL) << 64) | 0xc5e281ff5d2fca48ULL, 1},
    {(u128(0xfffef4998bdc60c0ULL) << 64) | 0xde698304d2d25abbULL, 1},
    {(u128(0xffff69581cee7c64ULL) << 64) | 0x74d867e919c8fa3fULL, 1},
    {(u128(0xffffac62863b7093ULL) << 64) | 0x88a2c579eb2ce40aULL, 1},
    {(u128(0xffffd249459f1834ULL) << 64) | 0x5321b61e7f81a09cULL, 1},
    {(u128(0xffffe761aa0ed340ULL) << 64) | 0xbf1534dbf881b0b7ULL, 1},
    {(u128(0xfffff2f0d5ca70c6ULL) << 64) | 0x68db9d56f2e85e8fULL, 1},
    {(u128(0xfffff92d3023a305ULL) << 64) | 0xb8a4af7bcced7810ULL, 1},
    {(u128(0xfffffc7d0132d284ULL) << 64) | 0xd429298009660ba9ULL, 1},
    {(u128(0xfffffe384bbeb4ebULL) << 64) | 0xa278af962187c71bULL, 1},
    {(u128(0xffffff1c7b8db7f1ULL) << 64) | 0xa95f3825a39b7ddfULL, 1},
    {(u128(0xffffff901f3e9c85ULL) << 64) | 0xcf3412d85c5190f9ULL, 1},
    {(u128(0xffffffc9d112f309ULL) << 64) | 0xaea5f0522ac22174ULL, 1},
    {(u128(0xffffffe627c53f5dULL) << 64) | 0x0a9b5711ca884ed8ULL, 1},
    {(u128(0xfffffff3dbe998abULL) << 64) | 0x6c89aeb543716dd0ULL, 1},
    {(u128(0xfffffffa6209d79fULL) << 64) | 0x8e88c0425918f336ULL, 1},
    {(u128(0xfffffffd70cf8bffULL) << 64) | 0x51806cd140c76cf7ULL, 1},
    {(u128(0xfffffffeda003464ULL) << 64) | 0x4bc8232c96d83d74ULL, 1},
    {(u128(0xffffffff7e142b29ULL) << 64) | 0xaa44e9ec7fceab8eULL, 1},
    {(u128(0xffffffffc77580d5ULL) << 64) | 0x3c3ecde972f54f9fULL, 1},
    {(u128(0xffffffffe7c492fcULL) << 64) | 0x28d890bb3b5f7f3bULL, 1},
    {(u128(0xfffffffff5c5d169ULL) << 64) | 0xa7b4878f3efc421dULL, 1},
    {(u128(0xfffffffffbbfcff2ULL) << 64) | 0x763b1411b2dccb50ULL, 1},
    {(u128(0xfffffffffe429c70ULL) << 64) | 0xd9f13d6bc8cc970aULL, 1},
    {(u128(0xffffffffff4c7bf6ULL) << 64) | 0xdd3d4d3441e0a5feULL, 1},
    {(u128(0xffffffffffb8bfccULL) << 64) | 0xd1d3ed486f9fdd53ULL, 1},
    {(u128(0xffffffffffe426ddULL) << 64) | 0x66ac2a3c936c608bULL, 1},
    {(u128(0xfffffffffff54825ULL) << 64) | 0x990415dd0403f305ULL, 1},
    {(u128(0xfffffffffffbf015ULL) << 64) | 0x76416907f7af585fULL, 1},
    {(u128(0xfffffffffffe7be5ULL) << 64) | 0xd75bb4b8728ebe95ULL, 1},
    {(u128(0xffffffffffff715fULL) << 64) | 0x8ad395447e1fc46aULL, 1},
    {(u128(0xffffffffffffcc63ULL) << 64) | 0x07bbba654fdecb6bULL, 1},
    {(u128(0xffffffffffffed9bULL) << 64) | 0xbac8499e08f6bd5dULL, 1},
    {(u128(0xfffffffffffff98bULL) << 64) | 0xf513cdd08c98975fULL, 1},
    {(u128(0xfffffffffffffdc5ULL) << 64) | 0x3561fb787b152e3bULL, 1},
    {(u128(0xffffffffffffff3dULL) << 64) | 0xcf46be25b5732ec3ULL, 1},
    {(u128(0xffffffffffffffbeULL) << 64) | 0xf25bc1f1588cd1edULL, 1},
    {(u128(0xffffffffffffffeaULL) << 64) | 0x8a9d18e040601652ULL, 1},
    {(u128(0xfffffffffffffff9ULL) << 64) | 0x07bd686d75ab5875ULL, 1},
    {(u128(0xfffffffffffffffdULL) << 64) | 0xc55c800c1c399f0bULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0x4c4ce41a9b9f2792ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xc847935d04c3c7ecULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xeefce051ab3fcaaeULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfae2becd79d503b0ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfe7c742ffe164c4aULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xff8f0c1ab7acf7f5ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffdf95d4b43e09a5ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfff6d73cfaf2df7fULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffd73a4edfc83c8ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffff4d4b5f05a080ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffcfcc7b8d18d2ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffff332f298ba9aULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffca718768683ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffff2361669550ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffc812d7b75fULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffff20a885ad0ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffc91d2cd30ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffff2b8367beULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffcd60cae8ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffff4203a7bULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffffd41f743ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffff605d54ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffffdc4296ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffffff81f2cULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffffffe4a48ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffffffa277ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffffffec52ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffffffffbecULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffffffff2bULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xffffffffffffffd5ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffffffffff8ULL, 1},
    {(u128(0xffffffffffffffffULL) << 64) | 0xfffffffffffffffeULL, 1},
};

// 256-bit unsigned arithmetic for exact Q192 Taylor rejection (`exp(-x)` with 40 terms + 10 squarings!).
struct U256 {
    u64 w[4] = {}; // little-endian limbs: w[0] + w[1]*2^64 + w[2]*2^128 + w[3]*2^192
    static constexpr U256 zero() { return {{0, 0, 0, 0}}; }
    static constexpr U256 unit192() { return {{0, 0, 0, 1}}; }

    bool lt(const U256 &b) const {
        for (int i = 3; i >= 0; --i)
            if (w[i] != b.w[i])
                return w[i] < b.w[i];
        return false;
    }
    U256 add(const U256 &b) const {
        U256 r;
        u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            u128 s = u128(w[i]) + b.w[i] + c;
            r.w[i] = u64(s);
            c = s >> 64;
        }
        return r;
    }
    U256 sub(const U256 &b) const {
        U256 r;
        u128 borrow = 0;
        for (int i = 0; i < 4; ++i) {
            u128 ai = w[i], bi = u128(b.w[i]) + borrow;
            r.w[i] = u64(ai - bi);
            borrow = (ai < bi) ? 1 : 0;
        }
        return r;
    }
    U256 neg() const { return zero().sub(*this); }
    U256 shr(int k) const {
        U256 r;
        int limb_s = k / 64, bit_s = k % 64;
        for (int i = 0; i < 4 - limb_s; ++i) {
            r.w[i] = w[i + limb_s] >> bit_s;
            if (bit_s > 0 && i + limb_s + 1 < 4)
                r.w[i] |= w[i + limb_s + 1] << (64 - bit_s);
        }
        return r;
    }
    U256 div_u64(u64 d) const {
        U256 q;
        u128 rem = 0;
        for (int i = 3; i >= 0; --i) {
            u128 cur = (rem << 64) | w[i];
            q.w[i] = u64(cur / d);
            rem = cur % d;
        }
        return q;
    }
    // Fixed-point Q192 multiply: `(a * b) >> 192`
    U256 mul_q192(const U256 &b) const {
        u64 prod[8] = {};
        for (int i = 0; i < 4; ++i) {
            u128 c = 0;
            for (int j = 0; j < 4; ++j) {
                u128 s = u128(w[i]) * b.w[j] + prod[i + j] + c;
                prod[i + j] = u64(s);
                c = s >> 64;
            }
            prod[i + 4] = u64(c);
        }
        return {{prod[3], prod[4], prod[5], prod[6]}};
    }
};

// Divide `(num_abs << 192) / denom` (`denom < 2^64`) into U256!
inline U256 div_shl192_u128(u128 num_abs, u64 denom) {
    u64 limbs[5] = {0, 0, 0, u64(num_abs), u64(num_abs >> 64)};
    u64 q[5] = {};
    u128 rem = 0;
    for (int i = 4; i >= 0; --i) {
        u128 cur = (rem << 64) | limbs[i];
        q[i] = u64(cur / denom);
        rem = cur % denom;
    }
    return {{q[0], q[1], q[2], q[3]}};
}

inline array<u8, 32> os_urandom_32() {
    array<u8, 32> out;
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    SPLIFF_CHECK(fd >= 0);
    size_t got = 0;
    while (got < out.size()) {
        ssize_t n = read(fd, out.data() + got, out.size() - got);
        if (n < 0 && errno == EINTR)
            continue;
        SPLIFF_CHECK(n > 0);
        got += size_t(n);
    }
    close(fd);
    return out;
}

struct CdtGaussianSampler {
    Hash xof{"libspliff/cdt_gaussian/v2"};
    u8 buf[8192];
    size_t pos = 8192;
    u64 seek_off = 0;
    u64 signs = 0;
    int rem_signs = 0;

    explicit CdtGaussianSampler(const array<u8, 32> &seed) { xof.bytes(seed.data(), 32); }

    inline u128 next_u128() {
        if (pos == sizeof(buf)) {
            xof.get(buf, sizeof(buf), seek_off);
            seek_off += sizeof(buf);
            pos = 0;
        }
        u64 lo, hi;
        memcpy(&lo, buf + pos, 8);
        memcpy(&hi, buf + pos + 8, 8);
        pos += 16;
        return (u128(hi) << 64) | u128(lo);
    }

    inline i64 sample_base_sigma8() {
        if (rem_signs == 0) {
            signs = u64(next_u128());
            rem_signs = 64;
        }
        i64 sign = -i64(signs & 1ULL);
        signs >>= 1;
        --rem_signs;
        u128 x = next_u128();
        i64 mag = 0;
        constexpr int N_CDT = int(sizeof(CDT_CUTS) / sizeof(CDT_CUTS[0]));
        while (mag < N_CDT && x >= CDT_CUTS[mag].cut)
            ++mag;
        return (mag ^ sign) - sign;
    }

    static u64 variance_for_level(int level) {
        u64 v = 64;
        for (int i = 0; i < level; ++i)
            v = 9 * v + 64;
        return v;
    }

    void fill_gaussian(i64 *out, size_t n, int radix3_level) {
        for (size_t i = 0; i < n; ++i) {
            i64 x = sample_base_sigma8();
            for (int l = 0; l < radix3_level; ++l)
                x = 3 * x + sample_base_sigma8();
            out[i] = x;
        }
    }

    // Exact Q192 Taylor rejection test for `z = y + shift` (`y ~ D_{sigma}`, `z` target centered at 0):
    // Accepts with probability `min(1, (1/M) * exp( (-<shift, 2*z - shift>) / (2 * var) ))`,
    // where `M = exp(1 + 1/288) approx 2.728`!
    bool accept_shifted(const i64 *z, const i64 *shift, size_t n, u64 variance) {
        i128 num = 0;
        for (size_t i = 0; i < n; ++i) {
            i128 si = shift[i];
            i128 zi = z[i];
            num += si * (2 * zi - si);
        }
        // Target / (M * proposal) = exp(-(1 + 1/288 + <shift, 2*z - shift> / (2 * variance))).
        U256 x = U256::unit192().add(U256::unit192().div_u64(288));
        u128 abs_num = (num < 0) ? u128(-num) : u128(num);
        U256 term = div_shl192_u128(abs_num, 2ULL * variance);
        x = (num >= 0) ? x.add(term) : x.sub(term);

        // If x < 0 (two's complement sign bit w[3] >> 63 == 1), exp(-x) >= 1 -> accept unconditionally!
        if (x.w[3] >> 63)
            return true;
        // If x >= 89, exp(-x) < 2^-128 -> threshold = 0 -> reject!
        if (x.w[3] >= 89ULL)
            return false;

        U256 xs = x.shr(10);
        U256 p = U256::unit192();
        for (u64 i = 40; i >= 1; --i) {
            U256 mp = xs.mul_q192(p).div_u64(i);
            p = U256::unit192().sub(mp);
        }
        for (int s = 0; s < 10; ++s)
            p = p.mul_q192(p);

        if (p.w[3] != 0)
            return true;
        u128 limit = (u128(p.w[2]) << 64) | u128(p.w[1]);
        return next_u128() < limit;
    }
};

// ============================================================================
// Canonical Little-Endian Bit Codec with Strict Zero-Padding & Exact-EOF Check
// ============================================================================
constexpr int GOLOMB_RICE_MAX_K = 40;
constexpr u64 GOLOMB_RICE_MAX_Q = 4096;

inline u64 golomb_rice_zigzag(i64 v) {
    return v >= 0 ? (u64(v) << 1) : ((u64(-(v + 1)) << 1) | 1ULL);
}

// The one Rice parameter a vector may be coded with: the smallest k of least
// total cost. The reader recomputes it, so a vector has exactly one encoding.
// Returns -1 when no k keeps every quotient within GOLOMB_RICE_MAX_Q.
inline int golomb_rice_canonical_k(const u64 *zz, size_t n) {
    u64 max_zz = 0;
    for (size_t i = 0; i < n; ++i)
        max_zz = std::max(max_zz, zz[i]);
    int best_k = -1;
    u64 best_cost = ~0ULL;
    for (int k = 0; k <= GOLOMB_RICE_MAX_K; ++k) {
        if ((max_zz >> k) > GOLOMB_RICE_MAX_Q)
            continue;
        u64 cost = 0;
        for (size_t i = 0; i < n; ++i)
            cost += (zz[i] >> k) + 1 + u64(k);
        if (cost < best_cost) {
            best_cost = cost;
            best_k = k;
        }
    }
    return best_k;
}

struct BitWriter {
    vector<u8> buf;
    u64 acc = 0;
    int bits = 0;

    void flush_bits() {
        if (bits > 0) {
            buf.push_back(u8(acc & 0xff));
            acc = 0;
            bits = 0;
        }
    }
    void put_byte(u8 b) {
        SPLIFF_CHECK(bits == 0);
        buf.push_back(b);
    }
    void put_bytes(const void *p, size_t n) {
        SPLIFF_CHECK(bits == 0);
        const u8 *s = static_cast<const u8 *>(p);
        buf.insert(buf.end(), s, s + n);
    }
    template <class U> void put_pod(const U &x) {
        static_assert(std::is_trivially_copyable_v<U>);
        put_bytes(&x, sizeof(x));
    }
    inline void put_bits(u64 val, int nb) {
        if (nb == 0)
            return;
        if (nb < 64)
            val &= (1ULL << nb) - 1ULL;
        int rem = nb;
        while (rem > 0) {
            int take = std::min(rem, 64 - bits);
            if (take == 64)
                acc = val;
            else
                acc |= (val & ((1ULL << take) - 1ULL)) << bits;
            bits += take;
            val >>= take;
            rem -= take;
            while (bits >= 8) {
                buf.push_back(u8(acc & 0xff));
                acc >>= 8;
                bits -= 8;
            }
        }
    }
    void put_u61_vec(const u64 *v, size_t n) {
        flush_bits();
        for (size_t i = 0; i < n; ++i) {
            SPLIFF_CHECK(v[i] < PRIME61);
            put_bits(v[i], 61);
        }
        flush_bits();
    }
    void put_fp3_tight(const Fp3 &f) {
        u64 tmp[3] = {f.a, f.b, f.c};
        put_u61_vec(tmp, 3);
    }
    // Elide at1 (since at0 + at1 == running_claim in Fp3!), packing ONLY at0 & leading in 6 x 61 = 366 bits (46 B/round!):
    void put_round_fp3_elided(const RoundFp3 &r) {
        u64 tmp[6] = {r.at0.a, r.at0.b, r.at0.c, r.leading.a, r.leading.b, r.leading.c};
        put_u61_vec(tmp, 6);
    }
    void put_u36_vec(const u64 *v, size_t n) {
        flush_bits();
        for (size_t i = 0; i < n; ++i) {
            SPLIFF_CHECK(v[i] < Q36);
            put_bits(v[i], 36);
        }
        flush_bits();
    }
    void put_k0_36(const K0_36 &x) { put_u36_vec(x.c.data(), 8); }
    // Elide at1 (since at0 + at1 == claim in K0_36, sending ONLY at0 & leading = 16 * 36b = 72 B/round!):
    void put_round_k0_elided(const RoundK0_36 &r) {
        u64 tmp[16];
        std::copy_n(r.at0.c.data(), 8, tmp);
        std::copy_n(r.leading.c.data(), 8, tmp + 8);
        put_u36_vec(tmp, 16);
    }
    void put_golomb_rice(const i64 *v, size_t n) {
        flush_bits();
        vector<u64> zz(n);
        for (size_t i = 0; i < n; ++i)
            zz[i] = golomb_rice_zigzag(v[i]);
        int best_k = golomb_rice_canonical_k(zz.data(), n);
        SPLIFF_CHECK(best_k >= 0);
        put_byte(u8(best_k));
        for (size_t i = 0; i < n; ++i) {
            u64 q = zz[i] >> best_k;
            u64 r = best_k > 0 ? (zz[i] & ((1ULL << best_k) - 1ULL)) : 0;
            while (q >= 32) {
                put_bits(0xffffffffULL, 32);
                q -= 32;
            }
            if (q > 0)
                put_bits((1ULL << q) - 1ULL, int(q));
            put_bits(0, 1);
            if (best_k > 0)
                put_bits(r, best_k);
        }
        flush_bits();
    }
};

struct BitReader {
    const u8 *data = nullptr;
    size_t len = 0;
    size_t byte_pos = 0;
    int bit_pos = 0;
    bool ok = true;

    BitReader(const u8 *d, size_t l) : data(d), len(l) {}

    bool get_byte(u8 &out) {
        if (!ok || bit_pos != 0 || byte_pos >= len)
            return (ok = false);
        out = data[byte_pos++];
        return true;
    }
    bool get_bytes(void *dst, size_t n) {
        if (!ok || bit_pos != 0 || byte_pos + n > len)
            return (ok = false);
        memcpy(dst, data + byte_pos, n);
        byte_pos += n;
        return true;
    }
    template <class U> bool get_pod(U &x) { return get_bytes(&x, sizeof(x)); }

    inline bool get_bit(int &b) {
        if (byte_pos >= len)
            return (ok = false);
        b = (data[byte_pos] >> bit_pos) & 1;
        if (++bit_pos == 8) {
            bit_pos = 0;
            ++byte_pos;
        }
        return true;
    }
    inline bool get_bits(u64 &out, int nb) {
        out = 0;
        int shift = 0;
        while (shift < nb) {
            if (byte_pos >= len)
                return (ok = false);
            int avail = 8 - bit_pos;
            int take = std::min(nb - shift, avail);
            u64 chunk = (data[byte_pos] >> bit_pos) & ((1u << take) - 1u);
            out |= chunk << shift;
            shift += take;
            bit_pos += take;
            if (bit_pos == 8) {
                bit_pos = 0;
                ++byte_pos;
            }
        }
        return true;
    }
    bool align_byte_canonical() {
        if (!ok)
            return false;
        if (bit_pos == 0)
            return true;
        if (byte_pos >= len)
            return (ok = false);
        u8 high_mask = u8(0xffu << bit_pos);
        if ((data[byte_pos] & high_mask) != 0)
            return (ok = false);
        bit_pos = 0;
        ++byte_pos;
        return true;
    }
    bool get_u61_vec(u64 *out, size_t n) {
        if (bit_pos != 0)
            return (ok = false);
        for (size_t i = 0; i < n; ++i) {
            u64 v = 0;
            if (!get_bits(v, 61) || v >= PRIME61)
                return (ok = false);
            out[i] = v;
        }
        return align_byte_canonical();
    }
    bool get_fp3_tight(Fp3 &f) {
        u64 tmp[3];
        if (!get_u61_vec(tmp, 3))
            return false;
        f = {tmp[0], tmp[1], tmp[2]};
        return true;
    }
    bool get_round_fp3_elided(RoundFp3 &r) {
        u64 tmp[6];
        if (!get_u61_vec(tmp, 6))
            return false;
        r.at0 = {tmp[0], tmp[1], tmp[2]};
        r.leading = {tmp[3], tmp[4], tmp[5]};
        return true;
    }
    bool get_u36_vec(u64 *out, size_t n) {
        if (bit_pos != 0)
            return (ok = false);
        for (size_t i = 0; i < n; ++i) {
            u64 v = 0;
            if (!get_bits(v, 36) || v >= Q36)
                return (ok = false);
            out[i] = v;
        }
        return align_byte_canonical();
    }
    bool get_k0_36(K0_36 &x) { return get_u36_vec(x.c.data(), 8); }
    bool get_round_k0_elided(RoundK0_36 &r) {
        u64 tmp[16];
        if (!get_u36_vec(tmp, 16))
            return false;
        std::copy_n(tmp, 8, r.at0.c.data());
        std::copy_n(tmp + 8, 8, r.leading.c.data());
        return true;
    }
    bool get_golomb_rice(i64 *out, size_t n) {
        u8 k_u8 = 0;
        if (!get_byte(k_u8) || k_u8 > GOLOMB_RICE_MAX_K)
            return (ok = false);
        int k = int(k_u8);
        // C(k) - C(k+1) = sum ceil(q_i/2) - n, q_i = zz_i >> k.
        // The difference decreases with k and feasible k form a suffix.
        // A tie with a feasible left neighbour belongs to that neighbour.
        u64 left = 0, right = 0, max_prev = 0;
        for (size_t i = 0; i < n; ++i) {
            u64 q = 0;
            for (;;) {
                int b = 0;
                if (!get_bit(b))
                    return false;
                if (b == 0)
                    break;
                if (++q > GOLOMB_RICE_MAX_Q)
                    return (ok = false);
            }
            u64 r = 0;
            if (k > 0 && !get_bits(r, k))
                return false;
            u64 zz = (q << k) | r;
            u64 prev = (q << 1) | ((r << 1) >> k);
            max_prev = std::max(max_prev, prev);
            left += (prev + 1) >> 1;
            right += (q + 1) >> 1;
            out[i] = (zz & 1ULL) ? -i64(zz >> 1) - 1 : i64(zz >> 1);
        }
        if ((k && max_prev <= GOLOMB_RICE_MAX_Q && left <= n) ||
            (k < GOLOMB_RICE_MAX_K && right > n))
            return (ok = false);
        return align_byte_canonical();
    }
    bool at_exact_end() const { return ok && bit_pos == 0 && byte_pos == len; }
};

} // namespace spliff
