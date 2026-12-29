#pragma once
#include "common.hpp"
#include <bit>
#include <span>
#include <fcntl.h>
#include <cerrno>

// Compact v4 uses one NTT-friendly prime for both sumcheck and outer images.
// p = 1 mod 1536, 3 is a cubic nonresidue. No change of field at an opening.
namespace compact {
using std::span;
using Digest = array<u8, 32>;
constexpr size_t Limit = 105000;
constexpr u64 Q = (1ull << 61) - 6655, Psi = 502364153934162438ull;
inline void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline Digest randomSeed() {
    Digest d;
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "entropy");
    size_t n = 0;
    while (n < d.size()) {
        auto r = read(fd, d.data() + n, d.size() - n);
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            break;
        n += r;
    }
    close(fd);
    require(n == d.size(), "entropy");
    return d;
}
inline u64 norm(u64 x) { return x >= Q ? x - Q : x; }
inline u64 red(u128 x) {
    constexpr u64 mask = (1ull << 61) - 1;
    u128 y = (u64(x) & mask) + (x >> 61) * 6655;
    return norm((u64(y) & mask) + u64(y >> 61) * 6655);
}
inline u64 mul(u64 a, u64 b) { return red(u128(a) * b); }
inline u64 powq(u64 a, u64 n) {
    u64 r = 1;
    for (; n; n >>= 1, a = mul(a, a))
        if (n & 1)
            r = mul(r, a);
    return r;
}
inline u64 residue(i64 x) { return x < 0 ? Q + x : x; }
struct E {
    u64 a = 0, b = 0, c = 0;
    bool valid() const { return a < Q && b < Q && c < Q; }
    bool operator==(const E &) const = default;
    E operator+(E y) const { return {norm(a + y.a), norm(b + y.b), norm(c + y.c)}; }
    E operator-(E y) const { return {norm(a + Q - y.a), norm(b + Q - y.b), norm(c + Q - y.c)}; }
    E operator*(E y) const {
        u128 x = a, v = b, w = c;
        return {red(x * y.a + 3 * (v * y.c + w * y.b)), red(x * y.b + v * y.a + 3 * w * y.c),
                red(x * y.c + v * y.b + w * y.a)};
    }
    E scale(u64 x) const { return {mul(a, x), mul(b, x), mul(c, x)}; }
    E times(i64 x) const { return scale(residue(x)); }
    E &operator+=(E x) { return *this = *this + x; }
    E &operator-=(E x) { return *this = *this - x; }
};
constexpr E One{1}, Basis[3] = {{1}, {0, 1}, {0, 0, 1}};
static_assert(sizeof(E) == 24);
inline int lg(size_t n) { return int(std::bit_width(n - 1)); }
inline vector<E> eqv(span<const E> r) {
    vector<E> w(size_t(1) << r.size());
    w[0] = One;
    size_t n = 1;
    for (E x : r) {
        for (size_t i = 0; i < n; ++i) {
            w[i + n] = w[i] * x;
            w[i] -= w[i + n];
        }
        n *= 2;
    }
    return w;
}
inline E dot(span<const E> a, span<const E> b) {
    E x{};
    for (size_t i = 0; i < a.size(); ++i)
        x += a[i] * b[i];
    return x;
}
struct Stream {
    Hash h;
    array<u64, 256> buf;
    size_t pos = 256, off = 0;
    Stream(const Hash &tr, const char *purpose) : h(PC_WIRE_PREFIX "/cuda/expand/v4") {
        h.put(tr.digest());
        h.bytes(purpose, strlen(purpose) + 1);
    }
    u64 word() {
        if (pos == buf.size()) {
            h.get(buf.data(), sizeof(buf), off);
            off += sizeof(buf);
            pos = 0;
        }
        return buf[pos++];
    }
    u64 scalar() {
        for (;;) {
            u64 x = word() >> 3;
            if (x < Q)
                return x;
        }
    }
    E field() { return {scalar(), scalar(), scalar()}; }
    vector<E> fields(size_t n) {
        vector<E> x(n);
        for (auto &v : x)
            v = field();
        return x;
    }
};
struct Tape {
    bool sending;
    Hash tr{PC_WIRE_PREFIX "/cuda/private/v4"};
    vector<u8> data;
    size_t off = 0;
    Tape() : sending(true) { data.reserve(Limit); }
    explicit Tape(vector<u8> bytes) : sending(false), data(std::move(bytes)) {
        require(data.size() < Limit, "size");
    }
    void io(void *ptr, size_t n) {
        require(n < Limit && off < Limit - n, "proof limit");
        if (sending)
            data.insert(data.end(), (u8 *)ptr, (u8 *)ptr + n);
        else {
            require(off + n <= data.size(), "truncated proof");
            memcpy(ptr, data.data() + off, n);
        }
        tr.bytes(ptr, n);
        off += n;
    }
    E field(E v = {}) {
        io(&v, sizeof(v));
        require(v.valid(), "field encoding");
        return v;
    }
    void residues(vector<u64> &v) {
        io(v.data(), v.size() * 8);
        for (u64 x : v)
            require(x < Q, "ring encoding");
    }
    E point() { return Stream(tr, "coordinate").field(); }
    void finish() { require(off == data.size(), "trailing data"); }
};

// Negacyclic transforms in bit-reversed order, for degree 64 and 256.
template <int D> struct Transform {
    u64 z[D], iz[D], inv = powq(D, Q - 2);
    Transform() {
        for (int i = 1; i < D; i++) {
            z[i] = powq(Psi, rev8(i));
            iz[i] = powq(z[i], Q - 2);
        }
    }
    void forward(u64 *x) const {
        int k = 1;
        for (int l = D / 2; l; l /= 2)
            for (int b = 0; b < D; b += l * 2) {
                u64 w = z[k++];
                for (int j = b; j < b + l; j++) {
                    u64 a = x[j], v = mul(x[j + l], w);
                    x[j] = norm(a + v);
                    x[j + l] = norm(a + Q - v);
                }
            }
    }
    void inverse(u64 *x) const {
        int k = D;
        for (int l = 1; l < D; l *= 2)
            for (int b = D - 2 * l; b >= 0; b -= 2 * l) {
                u64 w = iz[--k];
                for (int j = b; j < b + l; j++) {
                    u64 a = x[j], v = x[j + l];
                    x[j] = norm(a + v);
                    x[j + l] = mul(norm(a + Q - v), w);
                }
            }
        for (int j = 0; j < D; j++)
            x[j] = mul(x[j], inv);
    }
    // Transpose of forward for an extension-valued linear form.
    void adjoint(E *x) const {
        int k = D;
        for (int l = 1; l < D; l *= 2)
            for (int b = D - 2 * l; b >= 0; b -= 2 * l) {
                u64 w = z[--k];
                for (int j = b; j < b + l; j++) {
                    E a = x[j], v = x[j + l];
                    x[j] = a + v;
                    x[j + l] = (a - v).scale(w);
                }
            }
    }
};
inline const Transform<64> ring;
inline const Transform<256> block;
} // namespace compact
