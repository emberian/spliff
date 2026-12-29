#pragma once
#include "fixture.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace bands {
using pq_circuits::WorkloadBatch;
using Slice = uint32x4_t;
constexpr int words = BLOCK_BITS / 32;

// Four 32x32 transposes in parallel. With two lanes per column stop at
// pairs so the low bit of each pair remains lane zero.
template <int L, int D = 16> inline void transpose(Slice *x) {
    constexpr u32 mask = ~0u / ((1u << D) + 1);
    for (int i = 0; i < 32 / L; i += 2 * D / L)
        for (int j = i; j < i + D / L; ++j) {
            Slice &a = x[j], &b = x[j + D / L];
            Slice swap = (vshrq_n_u32(a, D) ^ b) & vdupq_n_u32(mask);
            a ^= vshlq_n_u32(swap, D);
            b ^= swap;
        }
    if constexpr (D > L)
        transpose<L, D / 2>(x);
}

// Each worker owns whole columns, including the last partial vector.
// Emit directly into [block][column][256-bit ring][word] order.
template <int L>
inline void pack32(const Slice *rows, u32 *out, int count) {
    if constexpr (L == 1 || L == 2) {
        for (int i = 0; i < L; ++i) {
            Slice tile[32 / L];
            memcpy(tile, rows + i * (32 / L), sizeof(tile));
            transpose<L>(tile);
            for (int c = 0; c < count; ++c)
                out[c * words + i] = tile[c % (32 / L)][c / (32 / L)];
        }
    } else {
        // Four columns per vector. Gather the bytes containing each
        // field, then discard the neighbouring bits before concatenation.
        for (int c = 0; c < count; c += 4) {
            uint8x16_t index{};
            int32x4_t shift{};
            for (int j = 0; j < 4; ++j) {
                int start = (c + j) * L;
                shift[j] = -(start % 8);
                for (int k = 0; k < 4; ++k)
                    index[4 * j + k] = start / 8 + k;
            }
            Slice acc{};
            int used = 0, offset = 0;
            for (int i = 0; i < 32; ++i) {
                Slice x = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(rows[i]), index));
                x = vshlq_u32(x, shift) & vdupq_n_u32((1u << L) - 1);
                acc |= vshlq_u32(x, vdupq_n_s32(used));
                used += L;
                if (used >= 32) {
                    for (int j = 0; j < std::min(count - c, 4); ++j)
                        out[(c + j) * words + offset] = acc[j];
                    ++offset;
                    used -= 32;
                    acc = vshlq_u32(x, vdupq_n_s32(used - L));
                }
            }
        }
    }
}

// Fixture bits are unpacked bytes. Pack eight segments per byte,
// then transpose 16 groups of 16 bytes into 16 consecutive slices.
inline void packInputs(const vector<vector<u8>> &src, int first, int count, vector<Slice> &dst) {
    size_t j = 0;
    for (; j + 16 <= dst.size(); j += 16) {
        uint8x16_t buf[2][16]{};
        for (int i = 0; i < count; ++i) {
            auto bits = vld1q_u8(src[first + i].data() + j);
            buf[0][i / 8] |= vshlq_u8(bits, vdupq_n_s8(i % 8));
        }
        for (int pass = 0; pass < 4; ++pass) {
            auto in = buf[pass & 1], out = buf[1 - (pass & 1)];
            for (int i = 0; i < 8; ++i) {
                out[2 * i] = vzip1q_u8(in[i], in[i + 8]);
                out[2 * i + 1] = vzip2q_u8(in[i], in[i + 8]);
            }
        }
        memcpy(dst.data() + j, buf[0], sizeof(buf[0]));
    }
    for (; j < dst.size(); ++j)
        for (int i = 0; i < count; ++i)
            dst[j][i / 32] |= u32(src[first + i][j]) << (i % 32);
}

// The library samples J after the last commitment, and alpha after Y
// and G. Preserve both packed sides across those transcript barriers.
// Alternate banks let Stage 1 consume completed blocks while the workers
// fill the next ones. No callback can restart a circuit.
class Reader {
    const WorkloadBatch &batch;
    const CompiledDag &dag;
    const int blocks, tasks;
    const size_t blockWords;
    Shared<u32> banks[2][2];
    vector<int> ready;
    std::thread driver;
    std::mutex mutex;
    std::condition_variable wake;
    std::exception_ptr error;
    bool done = false;

    u32 *block(bool v, int b) {
        return banks[v][b & 1].p + size_t(b / 2) * blockWords;
    }
    void publish(bool v, int b) {
        std::lock_guard lock(mutex);
        if (++ready[2 * b + v] == tasks)
            wake.notify_one();
    }

    struct Rows {
        Reader &reader;
        int first, count, lanes;
        bool side;
        int n = 0;
        Slice tile[32];
        void push(Slice value) {
            tile[n % 32] = value;
            if (++n % 32 == 0)
                flush();
        }
        __attribute__((noinline)) void flush() {
            int begin = (n - 32) * lanes;
            int b = begin / BLOCK_BITS, offset = (begin % BLOCK_BITS) / 32;
            u32 *dst = reader.block(side, b) + first * words + offset;
            if (lanes == 1)
                pack32<1>(tile, dst, count);
            else if (lanes == 2)
                pack32<2>(tile, dst, count);
            else if (lanes == 11 && offset + 11 <= words)
                pack32<11>(tile, dst, count);
            else {
                // Scalar reference for other test widths and the single
                // tile straddling each non-aligned block boundary.
                int split = words - offset;
                for (int c = 0; c < count; ++c) {
                    u64 acc = 0;
                    int bits = 0, at = 0;
                    for (auto row : tile) {
                        u128 x;
                        memcpy(&x, &row, sizeof(x));
                        acc |= u64((x >> (c * lanes)) & ((1u << lanes) - 1)) << bits;
                        bits += lanes;
                        if (bits >= 32) {
                            if (at < split)
                                dst[c * words + at] = u32(acc);
                            else if (b + 1 < reader.blocks)
                                reader.block(side, b + 1)[(first + c) * words + at - split] = u32(acc);
                            ++at;
                            acc >>= 32;
                            bits -= 32;
                        }
                    }
                }
            }
            if (offset + lanes >= words)
                reader.publish(side, b);
        }
        void finish(int expected) {
            CHECK(n == expected);
            while (n % 32)
                push({});
            for (int pos = n * lanes; pos < reader.batch.m;) {
                int b = pos / BLOCK_BITS, off = (pos % BLOCK_BITS) / 32;
                for (int c = first; c < first + count; ++c)
                    std::fill_n(reader.block(side, b) + c * words + off, words - off, 0u);
                reader.publish(side, b);
                pos = (b + 1) * BLOCK_BITS;
            }
        }
    };
    struct Sink {
        Rows w, v;
        const Slice *pub_in, *priv_in;
        int pub_idx = 0, priv_idx = 0;
        Slice bad_mask{};
        Sink(Reader &r, int first, int count, const Slice *pub, const Slice *priv)
            : w{r, first, count, r.batch.lanes_per_col, false, 0, {}},
              v{r, first, count, r.batch.lanes_per_col, true, 0, {}},
              pub_in(pub), priv_in(priv) {}
        void pushV(Slice x) { v.push(x); }
        void pushWV(Slice x, Slice y) { w.push(x); v.push(y); }
    };

    void produce(int task) {
        const int L = batch.lanes_per_col, cols = 128 / L;
        int first = task * cols, count = std::min(cols, batch.cfg.K - first);
        vector<Slice> pub(dag.pub_bits), priv(dag.priv_bits);
        Slice active{};
        for (int i = 0; i < count * L; ++i)
            active[i / 32] |= 1u << (i % 32);
        packInputs(batch.inst_pub_bits, first * L, count * L, pub);
        if (batch.privateWords.empty())
            packInputs(batch.inst_priv_bits, first * L, count * L, priv);
        else {
            // A vector can straddle three source words. Only live bits
            // participate in the output or the assertion check.
            int start = first * L / 64, shift = first * L % 64;
            for (int j = 0; j < dag.priv_bits; ++j) {
                auto word = [&](int offset) {
                    int k = start + offset;
                    return k < int(batch.privateWords.size()) ? batch.privateWords[k][j] : u64(0);
                };
                uint64x2_t x{word(0), word(1)};
                if (shift)
                    x = (x >> shift) | (uint64x2_t{word(1), word(2)} << (64 - shift));
                priv[j] = vreinterpretq_u32_u64(x);
            }
        }
        BitSliced<Sink> runner(*this, first, count, pub.data(), priv.data());
        runSegment(runner, batch);
        runner.w.finish(dag.nw);
        runner.v.finish(dag.n);
        require(!vmaxvq_u32(runner.bad_mask & active), "unsatisfied signature constraints");
    }
    void run() {
        double start = ms();
        par(tasks, [&](int task) {
            try {
                produce(task);
            } catch (...) {
                std::lock_guard lock(mutex);
                error = std::current_exception();
                wake.notify_all();
            }
        });
        std::lock_guard lock(mutex);
        generation_ms = ms() - start;
        done = true;
        wake.notify_all();
    }

  public:
    int generations = 0;
    double generation_ms = 0;
    static size_t bytes(const WorkloadBatch &b) { return size_t(b.cfg.K) * b.m / 4; }
    Reader(const WorkloadBatch &b, const CompiledDag &d, bool metal = false)
        : batch(b), dag(d), blocks(b.m / BLOCK_BITS), tasks((b.cfg.K - 1) / (128 / b.lanes_per_col) + 1),
          blockWords(size_t(b.cfg.K) * words), ready(2 * blocks) {
        for (auto &side : banks)
            for (int i = 0; i < 2; ++i)
                side[i].alloc(size_t((blocks + 1 - i) / 2) * blockWords, metal);
        // Start early so public key setup and digit allocation overlap generation.
        driver = std::thread(&Reader::run, this);
        ++generations;
    }
    Reader(const Reader &) = delete;
    ~Reader() {
        if (driver.joinable())
            driver.join();
    }
    void finish() {
        if (driver.joinable())
            driver.join();
        if (error)
            std::rethrow_exception(error);
    }
    void release() {
        finish();
        for (auto &side : banks)
            for (auto &bank : side)
                bank = {};
    }
    void operator()(bool v, int b, std::span<u32> dst) {
        CHECK(b >= 0 && b < blocks && dst.size() == blockWords);
        std::unique_lock lock(mutex);
        require(banks[v][b & 1].p != nullptr, "trace read after the adjoint");
        wake.wait(lock, [&] { return ready[2 * b + v] == tasks || error || done; });
        if (error)
            std::rethrow_exception(error);
        require(ready[2 * b + v] == tasks, "incomplete trace");
        lock.unlock();
        memcpy(dst.data(), block(v, b), dst.size_bytes());
    }
};
} // namespace bands
