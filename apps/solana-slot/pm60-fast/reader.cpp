#include "statement.hpp"
#include "rice.hpp"

extern "C" const Key60 slot_public_key;
extern "C" bool check_aggregate(const u8 *header, const u8 *body, size_t size, size_t n) {
    using namespace receipt;
    if (n < 4112 || size < n + sizeof(Frame) + 32)
        return false;
    Frame f;
    memcpy(&f, body + n, sizeof f);
    for (auto &r : f.root)
        if (!valid60(r.a, 64))
            return false;
    for (int i = 0; i < 2; i++) {
        u64 sum = 0;
        for (int j = 0; j < 64; j++)
            sum += f.sums[i][j];
        if (sum != load64(i ? body + n - 4104 : header + 152))
            return false;
    }
    auto *p = body + n + sizeof f;
    Seed d;
    memcpy(&d, p, 32);
    p += 32;
    std::vector<i64> z(WIDE);
    if (!unpack(p, body + size - p, z.data()))
        return false;
    Actions t = targets(f, body + n - 2048), nonce = receipt::apply(slot_public_key, z.data());
    int8_t c[64];
    unit_poly(d, 0, c);
    Ring neg;
    for (int j = 0; j < 64; j++)
        neg.a[j] = residue(-c[j]);
    transform(&neg, 0);
    for (int i = 0; i < int(t.size()); i++)
        ring_mac(&nonce[i], &t[i], &neg);
    Seed expected = challenge(statement(header, body, n, f), nonce);
    return !memcmp(&d, &expected, 32);
}
