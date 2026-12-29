#pragma once

// Canonical, lossless transport for the explicit openings. All sizes except
// the literal count are determined by the statement. The transcript always
// hashes the expanded arrays. These encodings do not hide their contents.
template <class IO> struct PackedOpening {
    bool read;
    IO io;

    void commitments(u32 *c, size_t n) {
        // Both CRT moduli fit 31 bits. Distribute every 32nd residue
        // across the high bits of the preceding 31 words.
        constexpr size_t slab = 8192;
        static_assert(CW % 32 == 0);
        CHECK(n % slab == 0);
        vector<u32> buf(slab / 32 * 31);
        for (size_t i = 0; i < n; i += slab) {
            if (read)
                io(buf.data(), buf.size() * 4);
            for (size_t j = 0; j < slab / 32; ++j) {
                auto a = c + i + j * 32;
                auto b = buf.data() + j * 31;
                u32 high = 0;
                for (int k = 0; k < 31; ++k) {
                    if (read) {
                        high |= (b[k] >> 31) << k;
                        a[k] = b[k] & 0x7fffffffu;
                    } else {
                        b[k] = a[k] | ((a[31] >> k) << 31);
                    }
                }
                if (read)
                    a[31] = high;
            }
            if (!read)
                io(buf.data(), buf.size() * 4);
        }
    }

    void projection(i32 *y, size_t n) {
        // The checked norm gives |Y_i| <= 36 sqrt(H) = 9216.
        vector<i16> buf(n);
        if (!read) {
            for (size_t i = 0; i < n; ++i) {
                CHECK(y[i] >= -9216 && y[i] <= 9216);
                buf[i] = i16(y[i]);
            }
        }
        io(buf.data(), n * 2);
        if (read)
            std::copy_n(buf.data(), n, y);
    }

    void gram(u32 *g) {
        for (int i = 0; i < K; ++i) {
            io(g + i * K + i, (K - i) * 4);
            for (int j = i + 1; j < K; ++j) {
                if (read)
                    g[j * K + i] = g[i * K + j];
                else
                    CHECK(g[j * K + i] == g[i * K + j]);
            }
        }
    }

    void noise(vector<i32> &r) {
        // An alpha-weighted sum is bounded by 112 * 32512 in magnitude.
        vector<u8> bytes(3 * r.size());
        if (!read)
            for (size_t i = 0; i < r.size(); ++i) {
                CHECK(r[i] >= -112 * 32512 && r[i] <= 112 * 32512);
                for (int k = 0; k < 3; ++k)
                    bytes[3 * i + k] = u8(u32(r[i]) >> (8 * k));
            }
        io(bytes.data(), bytes.size());
        if (read)
            for (size_t i = 0; i < r.size(); ++i) {
                auto p = bytes.data() + 3 * i;
                r[i] = p[0] + 256 * p[1] + 65536 * int(i8(p[2]));
            }
    }

    // A repeated full 18-coordinate row is common in padded and idle
    // execution. Prefer zero, then the preceding lane, then the preceding
    // group of 64. Check this order on decode so each row has one encoding.
    void rows(i16 *z, size_t n) {
        constexpr int slab = 16384;
        static_assert(H % slab == 0);
        CHECK(n % slab == 0);
        constexpr size_t width = T * sizeof(i16);
        vector<i16> literal(slab * T);
        array<u8, slab / 4> tags;
        const i16 zero[T]{};
        for (size_t off = 0; off < n; off += slab) {
            size_t count = 0;
            if (read) {
                io(tags.data(), tags.size());
                for (u8 x : tags)
                    count += std::popcount(unsigned(x & (x >> 1) & 0x55));
                io(literal.data(), count * width);
            } else
                tags.fill(0);
            size_t pos = 0;
            for (size_t i = 0; i < slab; ++i) {
                auto row = z + (off + i) * T;
                int shift = (i % 4) * 2;
                u8 tag = (tags[i / 4] >> shift) & 3;
                if (read) {
                    require((tag != 1 || i >= 1) && (tag != 2 || i >= 64), "row reference");
                    auto src = tag == 0   ? zero
                               : tag == 1 ? row - T
                               : tag == 2 ? row - 64 * T
                                          : literal.data() + pos++ * T;
                    memcpy(row, src, width);
                }
                int code = !memcmp(row, zero, width)                      ? 0
                           : i && !memcmp(row, row - T, width)            ? 1
                           : i >= 64 && !memcmp(row, row - 64 * T, width) ? 2
                                                                          : 3;
                if (read)
                    require(code == tag, "noncanonical row");
                else {
                    tags[i / 4] |= u8(code << shift);
                    if (code == 3)
                        memcpy(literal.data() + pos++ * T, row, width);
                }
            }
            if (!read) {
                io(tags.data(), tags.size());
                io(literal.data(), pos * width);
            }
        }
    }
};
