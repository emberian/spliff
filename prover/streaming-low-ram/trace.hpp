#pragma once
namespace forest {
// Included in the prover only. A column is a complete heap plus one
// tail input. The secret seed and the tail are fixed across proof reads.
struct Trace {
    const Forest &forest;
    Digest seed = os_urandom_32();
    vector<Input> last;
    Digest digest;

    explicit Trace(const Forest &f, bool broken)
        : forest(f), digest(f.prepare(seed, last, broken)) {}

    // Transpose 32 32-bit words per NEON lane. Bit zero of each
    // output wire is the first node in the group.
    template <int D = 16> static void transpose(uint32x4_t *x) {
        for (int i = 0; i < 32; i += 2 * D)
            for (int j = i; j < i + D; ++j) {
                auto &a = x[j], &b = x[j + D];
                auto swap = (vshrq_n_u32(a, D) ^ b) & vdupq_n_u32(~0u / ((1u << D) + 1));
                a ^= vshlq_n_u32(swap, D);
                b ^= swap;
            }
        if constexpr (D > 1)
            transpose<D / 2>(x);
    }

    vector<Input> inputs(int col) const {
        State root;
        auto nodes = forest.heap(col, seed, root);
        nodes.back() = last[col];
        return nodes;
    }

    static void slice(std::span<const Input> nodes, uint32x4_t *in) {
        for (int k = 0; k < 24; ++k) {
            uint32x4_t tile[32]{};
            for (size_t i = 0; i < nodes.size(); ++i)
                tile[i % 32][i / 32] = nodes[i][k];
            transpose(tile);
            memcpy(in + k * 32, tile, sizeof(tile));
        }
    }

    // Each callback requests a row interval shared by all columns.
    // Walk the pinned solver backwards once to drop gates that cannot
    // reach these wires. Keep only this interval's plan in memory.
    struct Plan {
        struct Gate {
            u16 dst, lo, hi, arg[7];
        };
        vector<Gate> gates;
        vector<u16> outputs;

        Plan(const Forest &f, bool side, int block) {
            auto &d = f.cone;
            SPLIFF_CHECK(d.total_wires() <= 65536 && d.inputs == 768 && d.outputs == 256);
            int height = 65536 / f.lanes;
            u32 first = block * height;
            SPLIFF_CHECK(first < d.n + d.outputs);
            vector<u8> needed(d.total_wires());
            for (u32 r = first; r < std::min(first + height, d.n + d.outputs); ++r) {
                u32 id = side ? (r < d.n ? d.v_rows[r] : 0)
                              : (r < d.n ? d.wbase + r : d.out_wires[r - d.n]);
                outputs.push_back(u16(id));
                needed[id] = 1;
            }
            gates.reserve(d.steps.size());
            for (int i = int(d.steps.size()) - 1; i >= 0; --i) {
                auto &op = d.steps[i];
                u32 dst = d.base + i;
                if (!needed[dst] && !(op.w_lo && needed[op.w_lo]) && !(op.w_hi && needed[op.w_hi]))
                    continue;
                Gate gate{u16(dst), u16(op.w_lo), u16(op.w_hi), {}};
                int limit = gate.hi ? 7 : gate.lo ? 3 : 2;
                SPLIFF_CHECK(op.known_cnt <= limit);
                for (int j = 0; j < op.known_cnt; ++j) {
                    SPLIFF_CHECK(op.known_scale[j] == 1 || (!gate.lo && op.known_scale[j] == -1));
                    needed[op.known_src[j]] = 1;
                    gate.arg[j] = u16(op.known_src[j]);
                }
                gates.push_back(gate);
            }
            std::reverse(gates.begin(), gates.end());
        }

        void run(uint32x4_t *x) const {
            // The low bit of a signed sum of unit terms is their XOR.
            // Only the positive carry gates need higher bit planes.
            for (auto &g : gates) {
                auto a = x[g.arg[0]], b = x[g.arg[1]];
                if (!g.lo) {
                    x[g.dst] = a ^ b;
                    continue;
                }
                auto c = x[g.arg[2]], s = a ^ b ^ c, p = (a & b) | ((a ^ b) & c);
                if (!g.hi) {
                    x[g.dst] = s;
                    x[g.lo] = p;
                    continue;
                }
                auto d = x[g.arg[3]], e = x[g.arg[4]], f = x[g.arg[5]], z = x[g.arg[6]];
                auto t = d ^ e ^ f, q = (d & e) | ((d ^ e) & f);
                auto r = (s & t) | ((s ^ t) & z);
                x[g.dst] = s ^ t ^ z;
                x[g.lo] = p ^ q ^ r;
                x[g.hi] = (p & q) | ((p ^ q) & r);
            }
        }

        void fill(const Trace &trace, int col, uint32x4_t *x, u32 *dst) const {
            auto nodes = trace.inputs(col);
            auto &f = trace.forest;
            x[0] = {};
            x[1] = vdupq_n_u32(~0u);
            if (outputs.size() * f.lanes < 65536 || f.lanes < 32)
                std::fill_n(dst, 2048, 0);
            for (int base = 0; base < f.lanes; base += 128) {
                slice(std::span(nodes).subspan(base, std::min(128, f.lanes - base)), x + 2);
                std::copy_n(x + 2, 768, x + f.cone.wbase);
                run(x);
                for (size_t j = 0; j < outputs.size(); ++j) {
                    int bit = j * f.lanes + base;
                    auto y = x[outputs[j]];
                    if (f.lanes >= 128)
                        vst1q_u32(dst + bit / 32, y);
                    else if (f.lanes >= 32)
                        memcpy(dst + bit / 32, &y, f.lanes / 8);
                    else
                        dst[bit / 32] |= (y[0] & ((1u << f.lanes) - 1)) << (bit % 32);
                }
            }
        }
    };

    void operator()(bool side, int block, std::span<u32> dst) const {
        SPLIFF_CHECK(block >= 0 && dst.size() == size_t(forest.k) * 2048);
        Plan plan(forest, side, block);
        int workers = std::min(g_max_threads, forest.k);
        par_for(workers, [&](int t) {
            vector<uint32x4_t> wires(forest.cone.total_wires());
            for (int c = t; c < forest.k; c += workers)
                plan.fill(*this, c, wires.data(), dst.data() + 2048 * c);
        });
    }

    // Independent full-column reference. The library solves every
    // gate and checks the signed row ranges before returning W and V.
    struct Column {
        vector<u64> scratch, narrowW, narrowV;
        vector<u32> w, v;
        void fill(const Trace &trace, int col) {
            auto nodes = trace.inputs(col);
            auto &f = trace.forest;
            auto &d = f.cone;
            int stride = (f.lanes + 63) / 64;
            // Full words already have the destination layout. Only a
            // sub-word column needs a separate gather buffer.
            auto storage = [&](vector<u32> &dst, vector<u64> &narrow) {
                if (f.lanes >= 64)
                    return reinterpret_cast<u64 *>(dst.data());
                narrow.resize(d.n + 256);
                return narrow.data();
            };
            u64 *a = storage(w, narrowW), *b = storage(v, narrowV);
            for (int base = 0; base < f.lanes; base += 128) {
                uint32x4_t in[768];
                int live = std::min(128, f.lanes - base);
                slice(std::span(nodes).subspan(base, live), in);
                for (int i = 0; i < live; i += 64) {
                    int at = (base + i) / 64;
                    array<u64, 512> out;
                    d.eval_64lanes(reinterpret_cast<const u64 *>(in) + i / 64, 2, a + at,
                                   b + at, stride, out.data(), scratch);
                    for (int j = 0; j < 256; ++j)
                        a[(d.n + j) * stride + at] = out[2 * j];
                }
            }
            auto pack = [&](auto &out, auto &raw) {
                std::fill(out.begin(), out.end(), 0);
                for (size_t j = 0; j < raw.size(); ++j) {
                    int bit = j * f.lanes;
                    out[bit / 32] |= u32(raw[j] & ((1ull << f.lanes) - 1)) << (bit % 32);
                }
            };
            if (f.lanes < 64) {
                pack(w, narrowW);
                pack(v, narrowV);
            }
        }

    };

    // The reference emits columns, whereas the prover requests blocks.
    // Compare the entire padded streams with one digest per column.
    void compare(const vector<array<Digest, 2>> &expected, int blocks) const {
        vector<u32> block(size_t(forest.k) * 2048);
        for (bool side : {false, true}) {
            vector<Hash> columns(forest.k, Hash("spliff/forest/check-column/v1"));
            for (int i = 0; i < blocks; ++i) {
                (*this)(side, i, block);
                for (int c = 0; c < forest.k; ++c)
                    columns[c].bytes(block.data() + 2048 * c, 2048 * sizeof(u32));
            }
            for (int c = 0; c < forest.k; ++c)
                if (columns[c].digest() != expected[c][side])
                    throw std::runtime_error("streamed trace differs from the SHA reference");
        }
    }

    // Standalone exercise of the signed bit-plane reset. Each epoch
    // has room for 1024 SHA witnesses, or 342 carry planes and 682
    // fresh witnesses. This is a local check, never a proof message.
    struct Epochs {
        static constexpr int K = 1024, T = 19, width = 18;
        static constexpr int shift = 1 << (width - 1);
        static_assert(K * 127 < shift && width * T < K);
        const int rows, words;
        Int8Folder folder;
        vector<u32> packed;
        vector<i32> folded;
        int used = 0, number = 0;

        explicit Epochs(int n)
            : rows(n), words(n / 32), folder(K, T, n), packed(K * words), folded(T * rows) {
            SPLIFF_CHECK(n % 32 == 0);
        }

        void reset() {
            std::fill(packed.begin() + used * words, packed.end(), 0);
            Hash h("spliff/forest/check-reset/v1");
            h.put(number);
            h.bytes(packed.data(), packed.size() * sizeof(u32));
            folder.sample(h);
            folder.fold_cpu_raw(packed.data(), folded.data(), rows);
            // Check a different row of the AMX product against an exact dot product.
            int sample = (number * 7919) % rows;
            for (int t = 0; t < T; ++t) {
                int sum = 0;
                for (int c = 0; c < used; ++c)
                    if ((packed[c * words + sample / 32] >> (sample % 32)) & 1)
                        sum += folder.alpha[c * T + t];
                SPLIFF_CHECK(folded[sample * T + t] == sum);
            }

            // Transpose four coordinates at once. Store only 18 planes,
            // then recompose from those stored words and check all rows.
            for (int t = 0; t < T; t += 4)
                for (int w = 0; w < words; ++w) {
                    uint32x4_t tile[32]{};
                    int live = std::min(4, T - t);
                    for (int j = 0; j < 32; ++j)
                        for (int k = 0; k < live; ++k)
                            tile[j][k] = folded[(32 * w + j) * T + t + k] + shift;
                    transpose(tile);
                    for (int b = 0; b < width; ++b)
                        for (int k = 0; k < live; ++k)
                            packed[((t + k) * width + b) * words + w] = tile[b][k];
                    std::fill_n(tile, 32, uint32x4_t{});
                    for (int b = 0; b < width; ++b)
                        for (int k = 0; k < live; ++k)
                            tile[b][k] = packed[((t + k) * width + b) * words + w];
                    transpose(tile);
                    for (int j = 0; j < 32; ++j)
                        for (int k = 0; k < live; ++k)
                            SPLIFF_CHECK(int(tile[j][k]) - shift == folded[(32 * w + j) * T + t + k]);
                }
            ++number;
            used = T * width;
        }

        void append(std::span<const u32> w, int lanes) {
            // Reorient [row][lane] into [lane][row]. An epoch may
            // end in the middle of a heap, even within a 32-lane word.
            for (int base = 0; base < lanes;) {
                int n = std::min({lanes - base, K - used, 128 - (base % 128)});
                for (int r = 0; r < rows; r += 32) {
                    uint32x4_t tile[32]{};
                    for (int j = 0; j < 32; ++j) {
                        int bit = (r + j) * lanes;
                        if (lanes >= 128)
                            tile[j] = vld1q_u32(w.data() + bit / 32 + (base / 128) * 4);
                        else if (lanes == 64)
                            memcpy(tile + j, w.data() + bit / 32, sizeof(u64));
                        else
                            tile[j][0] = w[bit / 32] >> (bit % 32);
                    }
                    transpose(tile);
                    for (int j = 0; j < n; ++j) {
                        int lane = (base % 128) + j;
                        packed[(used + j) * words + r / 32] = tile[lane % 32][lane / 32];
                    }
                }
                base += n;
                used += n;
                if (used == K)
                    reset();
            }
        }
    };

    // Visit each reference column once. Only digests survive the column,
    // including for links whose other endpoint is in a later heap.
    int check(const StreamedRelation &rel, bool reset) const {
        std::optional<Epochs> epochs;
        if (reset)
            epochs.emplace(rel.shape.n);
        auto &bus = rel.bus;
        vector<vector<Digest>> ports(bus.rows.size(), vector<Digest>(forest.k));
        vector<array<Digest, 2>> expected(reset ? 0 : forest.k);
        auto hash = [](const vector<u8> &bits) {
            Hash h("spliff/forest/check-port/v1");
            h.bytes(bits.data(), bits.size());
            return h.digest();
        };
        int workers = reset ? 1 : g_max_threads;
        par_for(workers, [&](int task) {
            Column column;
            column.w.resize(rel.shape.m_padded / 32);
            column.v.resize(column.w.size());
            vector<u8> bits;
            bits.reserve(bus.width());
            for (int c = task; c < forest.k; c += workers) {
                column.fill(*this, c);
                if (epochs)
                    epochs->append(column.w, forest.lanes);
                else
                    for (bool side : {false, true}) {
                        Hash h("spliff/forest/check-column/v1");
                        auto &data = side ? column.v : column.w;
                        h.bytes(data.data(), data.size() * sizeof(u32));
                        expected[c][side] = h.digest();
                    }
                for (size_t p = 0; p < bus.rows.size(); ++p) {
                    bits.clear();
                    for (int row : bus.rows[p])
                        bits.push_back((column.w[row / 32] >> (row % 32)) & 1);
                    ports[p][c] = hash(bits);
                }
            }
        });
        vector<Digest> pins;
        for (auto &value : bus.values)
            pins.push_back(hash(value));
        for (auto [p, c, q, d] : bus.links)
            if (ports[p][c] != (q < 0 ? pins[d] : ports[q][d]))
                throw std::runtime_error("inconsistent trace link");
        if (!epochs)
            compare(expected, rel.shape.B_blks);
        if (epochs && (!epochs->number || epochs->used > Epochs::T * Epochs::width))
            epochs->reset();
        return epochs ? epochs->number : 0;
    }
};
} // namespace forest
