    // C(k)-C(k+1) = sum ceil((zz >> k)/2) - n decreases with k.
    // Feasible parameters form a suffix. Checking both neighbours
    // therefore selects the smallest minimum in constant space.
    bool get_golomb_rice(i64 *out, size_t n) {
        u8 k;
        if (!get_byte(k) || k > GOLOMB_RICE_MAX_K)
            return ok = false;
        u64 left = 0, right = 0, maxLeft = 0;
        for (size_t i = 0; i < n; ++i) {
            unsigned q = 0;
            while (true) {
                if (byte_pos >= len)
                    return ok = false;
                unsigned bits = unsigned(data[byte_pos]) >> bit_pos;
                unsigned ones = std::countr_one(bits);
                q += ones;
                if (q > GOLOMB_RICE_MAX_Q)
                    return ok = false;
                bit_pos += ones;
                if (bit_pos < 8) {
                    ++bit_pos;
                    byte_pos += bit_pos / 8;
                    bit_pos %= 8;
                    break;
                }
                ++byte_pos;
                bit_pos = 0;
            }
            u64 r = 0;
            if (len - byte_pos >= sizeof(r)) {
                memcpy(&r, data + byte_pos, sizeof(r));
                r = (r >> bit_pos) & ((1ull << k) - 1);
                bit_pos += k;
                byte_pos += bit_pos / 8;
                bit_pos %= 8;
            } else if (!get_bits(r, k))
                return false;
            u64 zz = (u64(q) << k) | r;
            out[i] = zz & 1 ? -i64(zz >> 1) - 1 : i64(zz >> 1);
            u64 previous = (zz << 1) >> k;
            maxLeft = std::max(maxLeft, previous);
            left += (previous + 1) >> 1;
            right += (q + 1) >> 1;
        }
        if ((k && maxLeft <= GOLOMB_RICE_MAX_Q && left <= n) ||
            (k < GOLOMB_RICE_MAX_K && right > n))
            return ok = false;
        return align_byte_canonical();
    }
