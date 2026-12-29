#include "pq_crypto_native.hpp"
#include <openssl/core_names.h>
#include <openssl/evp.h>
#include <openssl/params.h>

// Reuse only fixture key bytes. OpenSSL independently computes the entire
// deterministic signature, including the pure-mode prefix, FORS and hypertree.
int main() {
    using namespace pq_native;
    auto sk = slh_keygen(5000);
    static_assert(sizeof(sk) == 64);
    EVP_PKEY *key = EVP_PKEY_new_raw_private_key_ex(nullptr, "SLH-DSA-SHA2-128s",
        nullptr, reinterpret_cast<const u8 *>(&sk), sizeof(sk));
    CHECK(key);
    array<u8, 32> msg{};
    std::iota(msg.begin(), msg.end(), 1);
    vector<u8> context(256);
    std::iota(context.begin(), context.end(), 0);
    for (size_t len : {0, 4, 255}) {
        Context ctx(context.data(), len);
        auto local = slh_sign(sk, msg.data(), ctx);
        int deterministic = 1;
        OSSL_PARAM params[] = {
            OSSL_PARAM_int(OSSL_SIGNATURE_PARAM_DETERMINISTIC, &deterministic),
            OSSL_PARAM_octet_string(OSSL_SIGNATURE_PARAM_CONTEXT_STRING,
                                    context.data(), len),
            OSSL_PARAM_END
        };
        EVP_MD_CTX *md = EVP_MD_CTX_new();
        CHECK(md && EVP_DigestSignInit_ex(md, nullptr, nullptr, nullptr, nullptr,
                                          key, params) == 1);
        SlhSig other;
        size_t n = sizeof(other);
        CHECK(EVP_DigestSign(md, reinterpret_cast<u8 *>(&other), &n, msg.data(),
                             msg.size()) == 1);
        EVP_MD_CTX_free(md);
        CHECK(n == sizeof(local) && memcmp(&local, &other, n) == 0);
        CHECK(slh_verify_native(sk.pk, msg.data(), other, nullptr, ctx));
        CHECK(!slh_verify_native(sk.pk, msg.data(), other, nullptr,
                                 Context(context.data(), len + 1)));
        printf("PASS OpenSSL SLH-DSA-SHA2-128s context=%zu bytes=%zu\n", len, n);
    }
    EVP_PKEY_free(key);
    try {
        (void)slh_sign(sk, msg.data(), context);
        CHECK(false);
    } catch (const std::invalid_argument &) {}
}
