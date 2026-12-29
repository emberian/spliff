#pragma once
// Each transaction starts at a word boundary. Default steps use one two-bit
// selector. Explicit rows include the original 21-bit PC, target, meter and
// terminal flag, including transitions across nested invocations.
struct PackedTx {
    vector<u64> steps, explicit_rows;
    vector<u8> memory, operands;
    vector<Row> mul;
    void encode(const Trace &t) {
        const auto *fetch = static_cast<const u64 *>(t.fetched.buffer().contents);
        steps.assign((t.fetched.size + 31) / 32, 0);
        explicit_rows.clear();
        constexpr u64 mask = (1u << 21) - 1;
        u64 prev = 0;
        for (size_t i = 0; i < t.fetched.size; i++) {
            u64 word = fetch[2 * i], state = fetch[2 * i + 1];
            u64 pc = state & mask, next = (state >> 21) & mask;
            bool contiguous = i && pc == ((prev >> 21) & mask) &&
                              (state >> 42) + 1 == (prev >> 42) && !(prev >> 63) && !(state >> 63);
            u64 code = 3;
            if (contiguous) {
                if (next == pc + 1)
                    code = 0;
                else if (next == pc + 1 + u64(i64(i16(word >> 16))))
                    code = 1;
                else if (next == pc + 2)
                    code = 2;
            }
            if (code == 3)
                explicit_rows.push_back(state);
            steps[i / 32] |= code << (2 * (i % 32));
            prev = state;
        }
        // Address deltas are local to a guest region. Stores and loads commit
        // the effective low bytes; a barrier occupies the reserved tag 0.
        memory.clear();
        memory.reserve(10 * t.accesses.size);
        auto integer = [](vector<u8> &dst, i64 x) {
            u64 z = (u64(x) << 1) ^ u64(x >> 63);
            while (z >= 128) {
                dst.push_back(u8(z) | 128);
                z >>= 7;
            }
            dst.push_back(u8(z));
        };
        auto *access = static_cast<const u64 *>(t.accesses.buffer().contents);
        u32 last[5]{};
        for (size_t i = 0; i < t.accesses.size; i++) {
            u64 packed = access[2 * i], value = access[2 * i + 1];
            if (!packed) {
                memory.push_back(0);
                continue;
            }
            unsigned op = packed >> 56, region = u8(packed >> 32);
            // slot_memory has already rejected regions above four.
            unsigned size = (op >> 3) & 3;
            constexpr int widths[] = {32, 16, 8, 64};
            memory.push_back(u8((region << 4) | (size << 2) | (op & 3)));
            integer(memory, i32(u32(packed) - last[region]));
            last[region] = u32(packed);
            int shift = 64 - widths[size];
            integer(memory, i64(value << shift) >> shift);
        }
        mul.clear();
        operands.clear();
        operands.reserve(8 * t.ops.size);
        auto *ops = static_cast<const u64 *>(t.ops.buffer().contents);
        for (size_t i = 0; i < t.ops.size; i++) {
            u64 op = ops[4 * i + 3] >> 4;
            if (op == 2 || op == 3 || op == 9)
                mul.push_back({ops[4 * i], ops[4 * i + 1], ops[4 * i + 2], ops[4 * i + 3]});
            else {
                operands.push_back(u8(ops[4 * i + 3]));
                integer(operands, i64(ops[4 * i]));
                integer(operands, i64(ops[4 * i + 1]));
            }
        }
    }
};

// Word-aligned, self-delimiting input sections. Pad with zeros, stripe 256
// words across the leaf and preserve the same placement in W and V.
struct ExtraTables {
    vector<PackedTx> tx;
    struct Part {
        const u8 *data;
        size_t bytes;
        size_t word;
    };
    vector<Part> parts;
    size_t words = 0;
    void add(const void *p, size_t bytes) {
        parts.push_back({static_cast<const u8 *>(p), bytes, words});
        words += 1 + (bytes + 7) / 8;
    }
    vector<std::array<u32, 16>> messages;
    void prepare(const Job &j, const Metrics &metrics) {
        words = 0;
        parts.clear();
        tx.resize(j.traces_n);
        par_for(j.traces_n, [&](int i) { tx[i].encode(j.traces[i]); });
        add(&j.traces_n, sizeof(size_t));
        add(j.rom, j.rom_n);
        // Permission flags occupy a dedicated stripe next to the Edwards rows.
        size_t products = 0;
        for (size_t i = 0; i < tx.size(); i++) {
            auto &x = tx[i];
            add(&j.traces[i].fetched.size, sizeof(size_t));
            add(x.steps.data(), x.steps.size() * 8);
            add(x.explicit_rows.data(), x.explicit_rows.size() * 8);
            add(x.memory.data(), x.memory.size());
            add(x.operands.data(), x.operands.size());
            add(x.mul.data(), x.mul.size() * sizeof(Row));
            products += x.mul.size();
        }
        require(products == metrics.counts.muldiv, "MulDiv row count");
        add(j.sha, j.sha_n * sizeof(*j.sha));
        add(j.paths, j.paths_n * sizeof(*j.paths));
        // LtHash contributions have a dedicated uncompressed stripe.
        add(j.points, j.points_n * sizeof(*j.points));
        // BLAKE3 message block for each compression, including parent and
        // XOF blocks. The host retains the expanded states for GPU checking.
        messages.resize(j.b3_n);
        par_for(j.b3_n, [&](int i) { memcpy(messages[i].data(), j.b3[i].data() + 16, 64); });
        add(messages.data(), j.b3_n * 64);
    }
    // Read the length-prefixed input in 256-word tiles. Each successive
    // group of four transposed words is exactly one B4 ring. The final
    // group is zero padded. No compressed copy or decode buffer is needed.
    size_t depth() const { return ((words + K * 256 - 1) / (K * 256)) * 256; }
    void pack(u64 *w, u64 *v, size_t pitch, size_t off, bool self_check) const {
        require(off + depth() <= pitch, "extra table capacity");
        std::atomic<bool> match = true;
        par_for((words + 255) / 256, [&](int tile) {
            size_t first = size_t(tile) * 256;
            auto it = std::upper_bound(parts.begin(), parts.end(), first,
                                       [](size_t i, const Part &p) { return i < p.word; }) -
                      1;
            alignas(64) u64 a[256]{};
            for (; it != parts.end() && it->word < first + 256; ++it) {
                if (it->word >= first)
                    a[it->word - first] = it->bytes;
                size_t start = std::max(it->word + 1, first);
                size_t skip = 8 * (start - it->word - 1);
                if (skip < it->bytes)
                    memcpy(a + (start - first), it->data + skip,
                           std::min(it->bytes - skip, 8 * (first + 256 - start)));
            }
            u64 original[256];
            if (self_check)
                memcpy(original, a, sizeof a);
            size_t k = (tile % K) * pitch + off + (tile / K) * 256;
            for (int lane = 0; lane < 4; ++lane) {
                transpose64(a + 64 * lane);
                for (int bit = 0; bit < 64; ++bit)
                    w[k + 4 * bit + lane] = a[64 * lane + bit];
            }
            memcpy(v + k, w + k, sizeof a);
            if (self_check) {
                for (int lane = 0; lane < 4; ++lane) {
                    for (int bit = 0; bit < 64; ++bit)
                        a[64 * lane + bit] = v[k + 4 * bit + lane];
                    transpose64(a + 64 * lane);
                }
                if (memcmp(original, a, sizeof a))
                    match = false;
            }
        });
        require(match, "bit plane round trip");
    }
};
