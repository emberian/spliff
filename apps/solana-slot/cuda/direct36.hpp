#pragma once
// The two halves have independent key rows. Transform public coefficients
// into the untwisted slot basis used by qTiles and pack the 8x8 twisted
// multiplication matrices in the shared qProduct fragment order.
template <class Key> vector<u32> direct_key(const Key &key) {
    constexpr int half = 1024, words = 8 * 20 * 256 * 5 * 32 * 2;
    vector<u32> out(2 * words);
    par_for(2 * 20, [&](int job) {
        int side = job / 20, k = job % 20;
        for (int r = 0; r < half; ++r) {
            auto a = key.poly(k, side * half + r);
            ring36().partial_ntt(a.data());
            for (int s = 0; s < 8; ++s) {
                u64 twist = ring36().w_pow[Ring36::EXP[s]];
                auto base = out.data() + side * words + ((s * 20 + k) * 256 + r / 4) * 5 * 64;
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j < 8; ++j) {
                        u64 v = a[8 * s + ((i - j) & 7)];
                        if (j > i)
                            v = q36_mul(v, twist);
                        int lane = i * 4 + (r % 2) * 2 + j / 4;
                        for (int h = 0; h < 5; ++h, v >>= 8)
                            base[h * 64 + lane * 2 + r % 4 / 2] |= u32(v & 255) << (8 * (j % 4));
                    }
            }
        }
    });
    return out;
}

template <class Key> void direct36(const Key &key, Ptr bits, int n, int blocks, Ptr out) {
    Frame frame;
    // A row of 8192 products is the accumulator limit of qProduct.
    // Batch four complete blocks without expanding packed W on the host.
    constexpr int batch = 4, count = 20 * 256 * D;
    static const auto packed = direct_key(key);
    auto keys = upload(packed.data(), packed.size());
    auto tiles = alloc<u8>(batch * 256 * H * 5);
    auto parts = alloc<u64>(batch * 2 * count);
    for (int b = 0; b < blocks; b += batch) {
        int m = std::min(batch, blocks - b);
        for (int h = 0; h < 2; ++h) {
            launch("qTiles", {m * 16, 256}, 512, bits, tiles, m * 256, n, b * 2048 + h * 1024);
            launch("qProduct", {m * 8, 8, 5}, 256, tiles, keys + h * packed.size() / 2 * sizeof(u32),
                   parts, m * 256, h);
        }
        launch("qDigits", {m * count / 2 / 256}, 256, parts, out + size_t(b) * 2 * count * sizeof(i32));
    }
}
