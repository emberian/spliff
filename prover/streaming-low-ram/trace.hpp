#pragma once
#include <spliff/epoch_fold.hpp>
namespace forest {
// Included in the prover only. A column is a complete heap plus one
// tail input. The secret seed and the tail are fixed across proof reads.
struct Trace {
    const Forest &forest;
    Digest seed = os_urandom_32();
    vector<Input> last;
    Digest digest;
    double read_ms = 0;
    // One block of lookahead per side. Consecutive requests can share
    // a heap, transpose and backwards slice, including a partial tail.
    struct Next {
        int block = -1;
        vector<u32> data;
    } next[2];

    explicit Trace(const Forest &f, bool broken)
        : forest(f), digest(f.prepare(seed, last, broken)) {}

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
            transpose_bit_planes(tile);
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

        Plan(const Forest &f, bool side, int block, bool pair) {
            auto &d = f.cone;
            SPLIFF_CHECK(d.total_wires() <= 65536 && d.inputs == 768 && d.outputs == 256);
            int height = 65536 / f.lanes;
            u32 first = block * height;
            SPLIFF_CHECK(first < d.n + d.outputs);
            vector<u8> needed(d.total_wires());
            for (u32 r = first; r < std::min(first + height * (pair ? 2 : 1), d.n + d.outputs); ++r) {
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

        void fill(const Trace &trace, int col, uint32x4_t *x, u32 *dst, u32 *lookahead) const {
            auto nodes = trace.inputs(col);
            auto &f = trace.forest;
            x[0] = vdupq_n_u32(0);
            x[1] = vdupq_n_u32(~0u);
            if (outputs.size() * f.lanes < 65536 || f.lanes < 32)
                std::fill_n(dst, 2048, 0);
            if (lookahead && (outputs.size() * f.lanes < 131072 || f.lanes < 32))
                std::fill_n(lookahead, 2048, 0);
            for (int base = 0; base < f.lanes; base += 128) {
                slice(std::span(nodes).subspan(base, std::min(128, f.lanes - base)), x + 2);
                std::copy_n(x + 2, 768, x + f.cone.wbase);
                run(x);
                for (size_t j = 0; j < outputs.size(); ++j) {
                    int bit = j * f.lanes + base;
                    auto out = bit < 65536 ? dst : lookahead;
                    bit %= 65536;
                    auto y = x[outputs[j]];
                    if (f.lanes >= 128)
                        vst1q_u32(out + bit / 32, y);
                    else if (f.lanes >= 32)
                        memcpy(out + bit / 32, &y, f.lanes / 8);
                    else
                        out[bit / 32] |= (y[0] & ((1u << f.lanes) - 1)) << (bit % 32);
                }
            }
        }
    };

    void release() {
        for (auto &c : next) {
            c.block = -1;
            vector<u32>().swap(c.data);
        }
    }

    void operator()(bool side, int block, std::span<u32> dst) {
        double start = now_ms();
        SPLIFF_CHECK(block >= 0 && dst.size() == size_t(forest.k) * 2048);
        auto &other = next[!side];
        if (other.block < 0 && !other.data.empty())
            vector<u32>().swap(other.data);
        auto &cache = next[side];
        if (block == cache.block) {
            std::copy_n(cache.data.data(), dst.size(), dst.data());
            cache.block = -1;
            if ((block + 1) * (65536 / forest.lanes) >= int(forest.cone.n + forest.cone.outputs))
                vector<u32>().swap(cache.data);
            read_ms += now_ms() - start;
            return;
        }
        bool pair = (block + 1) * (65536 / forest.lanes) < int(forest.cone.n + forest.cone.outputs);
        cache.block = pair ? block + 1 : -1;
        if (pair) cache.data.resize(dst.size());
        else vector<u32>().swap(cache.data);
        Plan plan(forest, side, block, pair);
        int workers = std::min(g_max_threads, forest.k);
        par_for(workers, [&](int t) {
            vector<uint32x4_t> wires(forest.cone.total_wires());
            for (int c = t; c < forest.k; c += workers)
                plan.fill(*this, c, wires.data(), dst.data() + 2048 * c,
                          pair ? cache.data.data() + 2048 * c : nullptr);
        });
        read_ms += now_ms() - start;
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
    void compare(const vector<array<Digest, 2>> &expected, int blocks) {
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
            next[side] = {};
        }
    }

    struct Epochs : CheckedEpochFold<1024, 19, 18> {
        static_assert(K * 127 < shift);
        explicit Epochs(int n) : CheckedEpochFold(n, "spliff/forest/check-reset/v1") {}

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
                    transpose_bit_planes(tile);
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
    int check(const StreamedRelation &rel, bool reset) {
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
        if (epochs) {
            if (epochs->used > Epochs::T * Epochs::width) epochs->reset();
            constexpr int fresh = Epochs::K - Epochs::T * Epochs::width;
            SPLIFF_CHECK(epochs->number == (forest.k * forest.lanes + fresh - 1) / fresh);
        }
        return epochs ? epochs->number : 0;
    }
};
} // namespace forest
