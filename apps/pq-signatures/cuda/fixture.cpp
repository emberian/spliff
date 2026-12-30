// Signing is a separate executable. Its output also exercises the external input path.
#include <span>
#include "common.hpp"
#define SPLIFF_CHECK CHECK
using uint32x4_t = u32 __attribute__((vector_size(16)));
static uint32x4_t vdupq_n_u32(u32 x) { return uint32x4_t{x, x, x, x}; }
#include "pq_crypto_native.hpp"
extern "C" int openssl_slh(const void *, const void *, const void *);

int main(int argc, char **argv) {
    using namespace pq_native;
    static_assert(sizeof(LeanXmssSig) == 2404 && sizeof(SlhSig) == 7856);
    CHECK(argc == 3);
    string profile = argv[1];
    bool slh = profile == "slh-dsa-64", sha = profile == "leanxmss-sha256";
    CHECK(slh || sha || profile == "leanxmss-blake3");
    int count = slh ? 64 : 1408, pitch = 64 + (slh ? 7856 : 2404);
    vector<u8> data(count * pitch);
    vector<LeanXmssValidator> validators(slh ? 0 : 4);
    for (int i = 0; i < int(validators.size()); ++i)
        validators[i].init(sha, 100 + i, i + 1);
    par(count, [&](int i) {
        auto p = data.data() + i * pitch;
        Hash hash(slh ? "ef_pq/slh_dsa/msg" : "ef_pq/leanxmss/msg");
        if (!slh) hash.put(u32(sha));
        hash.put(u32(i));
        hash.get(p + 32, 32);
        if (slh) {
            auto sk = slh_keygen(5000 + i);
            auto sig = slh_sign(sk, p + 32);
            memcpy(p, sk.pk.seed, 16);
            memcpy(p + 16, sk.pk.root, 16);
            CHECK(slh_verify_native(sk.pk, p + 32, sig));
            CHECK(openssl_slh(p, p + 32, &sig) == 1);
            memcpy(p + 64, &sig, sizeof(sig));
            sig.ht[0].auth[0][0] ^= 1;
            CHECK(openssl_slh(p, p + 32, &sig) == 0);
        } else {
            auto &v = validators[i % 4];
            auto sig = v.sign(i / 4, p + 32);
            CHECK(leanxmss_verify_native(sha, v.pk, p + 32, sig));
            memcpy(p, v.pk.P, 16);
            memcpy(p + 16, v.pk.root, 16);
            memcpy(p + 64, &sig, sizeof(sig));
        }
    });
    FILE *f = fopen(argv[2], "wbx");
    CHECK(f && fwrite(data.data(), 1, data.size(), f) == data.size() && !fclose(f));
    printf("%s %d records %zu bytes\n", argv[1], count, data.size());
}
