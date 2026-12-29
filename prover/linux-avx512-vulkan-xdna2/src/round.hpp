#pragma once
#include "field.hpp"
#include "passes.hpp"
struct Round {
    F at0, at1, leading;
    F eval(F r) const { return at0 + r * (at1 - at0 + (r - ONE) * leading); }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};
static_assert(sizeof(Round) == 72);
// Chunked hashing with explicit framing. All fields little-endian on this platform.
struct Blob {
    size_t size;
    vector<Digest> parts;
    explicit Blob(size_t n) : size(n), parts((n + 65535) / 65536) {}
    void bind(Hash &h) const {
        h.put(u64(size));
        h.bytes(parts.data(), parts.size() * 32);
    }
    void hash(const void *ptr) {
        size_t n = size;
        constexpr int chunk = 65536;

        par(parts.size(), [&](int i) {
            Hash b(PC_WIRE_PREFIX "/blob/v1");
            b.put(i);
            size_t off = size_t(i) * chunk;
            b.bytes((const u8 *)ptr + off, std::min(n - off, size_t(chunk)));
            parts[i] = b.digest();
        });
    }
};
static void bindBlob(Hash &h, const void *ptr, size_t n) {
    Blob b(n);
    b.hash(ptr);
    b.bind(h);
}
inline Round operator+(Round x, Round y) {
    return {x.at0 + y.at0, x.at1 + y.at1, x.leading + y.leading};
}
inline Round operator-(Round x, Round y) {
    return {x.at0 - y.at0, x.at1 - y.at1, x.leading - y.leading};
}
inline Round operator*(Round x, F k) {
    return {x.at0 * k, x.at1 * k, x.leading * k};
}
