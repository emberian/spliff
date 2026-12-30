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
#if defined(__aarch64__) || defined(_M_ARM64)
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
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
            alignas(16) u8 idx_bytes[16];
            alignas(16) u32 rsh_lanes[4];
            for (int j = 0; j < 4; ++j) {
                int start = (c + j) * L;
                rsh_lanes[j] = u32(start % 8);
                for (int k = 0; k < 4; ++k) {
                    int bi = start / 8 + k;
                    idx_bytes[4 * j + k] = (bi < 16) ? u8(bi) : u8(0x80);
                }
            }
            const __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i *>(idx_bytes));
            const __m128i rsh = _mm_load_si128(reinterpret_cast<const __m128i *>(rsh_lanes));
            const __m128i lmask = _mm_set1_epi32((1u << L) - 1u);
            __m128i acc = _mm_setzero_si128();
            int used = 0, offset = 0;
            for (int i = 0; i < 32; ++i) {
                __m128i r_vec;
                __builtin_memcpy(&r_vec, &rows[i], 16);
                __m128i x = _mm_and_si128(_mm_srlv_epi32(_mm_shuffle_epi8(r_vec, shuf), rsh), lmask);
                acc = _mm_or_si128(acc, _mm_slli_epi32(x, used));
                used += L;
                if (used >= 32) {
                    alignas(16) u32 lanes4[4];
                    _mm_store_si128(reinterpret_cast<__m128i *>(lanes4), acc);
                    for (int j = 0; j < std::min(count - c, 4); ++j)
                        out[(c + j) * words + offset] = lanes4[j];
                    ++offset;
                    used -= 32;
                    acc = (used > 0) ? _mm_srli_epi32(x, L - used) : _mm_setzero_si128();
                }
            }
#else
            for (int j = 0; j < std::min(count - c, 4); ++j) {
                u64 acc = 0;
                int used = 0, offset = 0;
                for (int i = 0; i < 32; ++i) {
                    u128 r128;
                    __builtin_memcpy(&r128, &rows[i], 16);
                    u64 x = u64((r128 >> ((c + j) * L)) & ((1u << L) - 1u));
                    acc |= x << used;
                    used += L;
                    if (used >= 32) {
                        out[(c + j) * words + offset++] = u32(acc);
                        acc >>= 32;
                        used -= 32;
                    }
                }
            }
#endif
        }
    }
}

// Fixture bits are unpacked bytes. Pack eight segments per byte,
// then transpose 16 groups of 16 bytes into 16 consecutive slices.
inline void packInputs(const vector<vector<u8>> &src, int first, int count, vector<Slice> &dst) {
    size_t j = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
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
#elif defined(__x86_64__) || defined(_M_X64)
    for (; j + 16 <= dst.size(); j += 16) {
        __m128i buf[2][16]{};
        for (int i = 0; i < count; ++i) {
            __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src[first + i].data() + j));
            __m128i shifted = _mm_and_si128(_mm_slli_epi16(bits, i % 8), _mm_set1_epi8(char(1u << (i % 8))));
            buf[0][i / 8] = _mm_or_si128(buf[0][i / 8], shifted);
        }
        for (int pass = 0; pass < 4; ++pass) {
            auto in = buf[pass & 1], out = buf[1 - (pass & 1)];
            for (int i = 0; i < 8; ++i) {
                out[2 * i] = _mm_unpacklo_epi8(in[i], in[i + 8]);
                out[2 * i + 1] = _mm_unpackhi_epi8(in[i], in[i + 8]);
            }
        }
        memcpy(dst.data() + j, buf[0], sizeof(buf[0]));
    }
#endif
    for (; j < dst.size(); ++j)
        for (int i = 0; i < count; ++i)
            dst[j][i / 32] |= u32(src[first + i][j]) << (i % 32);
}

// The challenges after C and after (Y,G) force revisits. A side has
// two slots, independent of trace height. A producer may already have
// written the start of block b+1 when it publishes b (eleven lanes).
// It cannot touch b+2 until the consumer has copied b.
class Reader {
    const WorkloadBatch &batch;
    const CompiledDag &dag;
    const int blocks, tasks;
    const size_t blockWords;
    struct Pass {
        vector<u32> storage;
        vector<std::thread> workers;
        std::mutex mutex;
        std::condition_variable ready, released;
        std::exception_ptr error;
        int current = 0, published = 0;
        bool drain = false;
    } pass[2];
    bool closed = false;

    u32 *block(bool v, int b) {
        return pass[v].storage.data() + (b & 1) * blockWords;
    }
    void publish(bool v, int b) {
        auto &p = pass[v];
        std::unique_lock lock(p.mutex);
        if (p.drain) return;
        CHECK(p.current == b);
        if (++p.published == tasks) p.ready.notify_one();
        p.released.wait(lock, [&] { return p.drain || p.current > b; });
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
                push(vdupq_n_u32(0));
            for (int pos = n * lanes; pos < reader.batch.m;) {
                int b = pos / BLOCK_BITS, off = (pos % BLOCK_BITS) / 32;
                for (int c = first; c < first + count; ++c)
                    std::fill_n(reader.block(side, b) + c * words + off, words - off, 0u);
                reader.publish(side, b);
                pos = (b + 1) * BLOCK_BITS;
            }
        }
    };
    template <bool V> struct Sink {
        Rows rows;
        const Slice *pub_in, *priv_in;
        int pub_idx = 0, priv_idx = 0;
        Slice bad_mask{};
        Sink(Reader &r, int first, int count, const Slice *pub, const Slice *priv)
            : rows{r, first, count, r.batch.lanes_per_col, V, 0, {}},
              pub_in(pub), priv_in(priv) {}
        void pushV(Slice x) { if constexpr (V) rows.push(x); }
        void pushWV(Slice x, Slice y) { rows.push(V ? y : x); }
    };

    template <bool V> void produce(int task) {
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
        BitSliced<Sink<V>> runner(*this, first, count, pub.data(), priv.data());
        runSegment(runner, batch);
        runner.rows.finish(V ? dag.n : dag.nw);
        Slice bad = runner.bad_mask & active;
        require((bad[0] | bad[1] | bad[2] | bad[3]) == 0, "unsatisfied signature constraints");
    }
    void join(Pass &p) {
        {
            std::lock_guard lock(p.mutex);
            p.drain = true;
            p.released.notify_all();
        }
        for (auto &thread : p.workers) thread.join();
        p.workers.clear();
    }
    void start(bool v) {
        auto &p = pass[v];
        p.storage.resize(2 * blockWords);
        p.current = p.published = 0;
        p.drain = false;
        ++generations;
        // Every vector must reach publish before the consumer can advance.
        // A bounded dispatch pool could block with jobs still queued.
        for (int task = 0; task < tasks; ++task)
            p.workers.emplace_back([this, v, task, &p] {
                try {
                    if (v) produce<true>(task);
                    else produce<false>(task);
                } catch (...) {
                    std::lock_guard lock(p.mutex);
                    p.error = std::current_exception();
                    p.ready.notify_one();
                }
            });
    }
    void take(bool v, int b, u32 *dst) {
        auto &p = pass[v];
        std::unique_lock lock(p.mutex);
        p.ready.wait(lock, [&] { return p.error || p.published == tasks; });
        if (p.error) std::rethrow_exception(p.error);
        CHECK(p.current == b);
        if (dst) memcpy(dst, block(v, b), blockWords * sizeof(u32));
        p.published = 0;
        ++p.current;
        p.released.notify_all();
    }

  public:
    int generations = 0;
    // Time the consumer spends servicing reads, excluding overlapped work.
    double generation_ms = 0;
    static size_t bytes(const WorkloadBatch &b) { return size_t(4) * b.cfg.K * words * sizeof(u32); }
    Reader(const WorkloadBatch &b, const CompiledDag &d)
        : batch(b), dag(d), blocks(b.m / BLOCK_BITS), tasks((b.cfg.K - 1) / (128 / b.lanes_per_col) + 1),
          blockWords(size_t(b.cfg.K) * words) {}
    Reader(const Reader &) = delete;
    ~Reader() { for (auto &p : pass) join(p); }
    void finish() {
        if (!generations) start(false);
        for (auto &p : pass) {
            join(p);
            if (p.error) std::rethrow_exception(p.error);
        }
        closed = true;
    }
    void release() {
        finish();
        for (auto &p : pass) vector<u32>().swap(p.storage);
    }
    void operator()(bool v, int b, std::span<u32> dst) {
        CHECK(b >= 0 && b < blocks && dst.size() == blockWords);
        require(!closed, "trace read after the adjoint");
        double start_ms = ms();
        auto &p = pass[v];
        if (!p.workers.empty() && b < p.current) {
            join(p);
            if (p.error) std::rethrow_exception(p.error);
        }
        if (p.workers.empty()) start(v);
        while (p.current < b) take(v, p.current, nullptr);
        take(v, b, dst.data());
        if (b + 1 == blocks) {
            join(p);
            if (p.error) std::rethrow_exception(p.error);
        }
        if (!v && generations >= 4 && pass[1].workers.empty() && !pass[1].storage.empty())
            vector<u32>().swap(pass[1].storage);
        generation_ms += ms() - start_ms;
    }
};
} // namespace bands
