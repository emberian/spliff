// Sum the little-endian 16-bit words of each account's 2048-byte BLAKE3 XOF.
#include "blake3.h"
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    static_assert(std::endian::native == std::endian::little);
    std::array<uint16_t, 1024> bank{};
    for (;;) {
        uint32_t n;
        if (fread(&n, sizeof n, 1, stdin) != 1 || n > (1u << 26))
            return 1;
        if (!n)
            break;
        std::vector<uint8_t> data(n);
        if (fread(data.data(), 1, n, stdin) != n)
            return 1;
        blake3_hasher h;
        blake3_hasher_init(&h);
        blake3_hasher_update(&h, data.data(), n);
        std::array<uint8_t, 2048> bytes;
        blake3_hasher_finalize(&h, bytes.data(), bytes.size());
        for (size_t i = 0; i < bank.size(); ++i)
            bank[i] += bytes[2*i] | (bytes[2*i+1] << 8);
    }
    return fwrite(bank.data(), sizeof(uint16_t), bank.size(), stdout) != bank.size();
}
