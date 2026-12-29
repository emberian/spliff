// Fixed public matrix entries only. Encrypt consecutive big-endian
// block counters under the domain-separated, public 256-bit seed.
// The enclosing module sampler rejects residues outside the prime field.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#ifdef __APPLE__
#include <CommonCrypto/CommonCryptor.h>
#else
#include <openssl/evp.h>
#endif

int compact_matrix_blocks(const unsigned char key[32], uint64_t first, unsigned char *out, int bytes) {
    if (bytes < 0 || bytes % 16)
        return 0;
#ifdef __APPLE__
    for (int i = 0; i < bytes; i += 16) {
        uint64_t counter[2] = {0, __builtin_bswap64(first++)};
        memcpy(out + i, counter, sizeof(counter));
    }
    size_t used = 0;
    return CCCrypt(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, key, 32, NULL, out, bytes, out, bytes,
                   &used) == kCCSuccess &&
           used == (size_t)bytes;
#else
    uint64_t iv[2] = {0, __builtin_bswap64(first)};
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (!ctx)
        return 0;
    memset(out, 0, bytes);
    int used = 0, tail = 0;
    int ok = EVP_EncryptInit_ex(ctx, EVP_aes_256_ctr(), NULL, key, (unsigned char *)iv) &&
             EVP_EncryptUpdate(ctx, out, &used, out, bytes) &&
             EVP_EncryptFinal_ex(ctx, out + used, &tail) && used + tail == bytes;
    EVP_CIPHER_CTX_free(ctx);
    return ok;
#endif
}
