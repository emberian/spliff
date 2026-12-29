#pragma once
#include "fixture.hpp"
#include <barrier>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <thread>

// Each worker owns 64 consecutive segment instances. Only one integral number
// of 65536-bit blocks per column is live. Park the native circuit at the
// boundary, preserving its stack (chaining values, message schedule, etc.).
namespace bands {
using pq_circuits::CircuitKind;
using pq_circuits::WorkloadBatch;

struct Window {
    const WorkloadBatch &wb;
    const CompiledDag &dag;
    const int tasks, rows, bands, stride, height;
    Shared<u64> rawW, rawV;
    Shared<u32> w, v;
    std::barrier<> barrier;
    vector<u64> bad;
    Window(const WorkloadBatch &b, const CompiledDag &d)
        : wb(b), dag(d), tasks(b.cfg.K * b.lanes_per_col / 64),
          rows(b.lanes_per_col == 11 ? BLOCK_BITS : 4 * BLOCK_BITS), bands((d.n + rows - 1) / rows),
          stride(rows + d.n - d.nw), height(rows * b.lanes_per_col), rawW(size_t(tasks) * stride),
          rawV(size_t(tasks) * stride), w(size_t(b.cfg.K) * height / 32), v(size_t(b.cfg.K) * height / 32),
          barrier(tasks + 1), bad(tasks) {
        CHECK(d.n >= d.nw && b.cfg.K * b.lanes_per_col == tasks * 64);
        CHECK(height % BLOCK_BITS == 0);
    }
    void fence() { barrier.arrive_and_wait(); }

    // The CPU reference uses independent bit extraction across u64 boundaries.
    void pack(const Shared<u64> &raw, Shared<u32> &dst) {
        int L = wb.lanes_per_col;
        par(wb.cfg.K, [&](int c) {
            constexpr size_t words = BLOCK_BITS / 32;
            auto out = dst.p + size_t(c) * words;
            size_t packed = 0;
            auto in = raw.p + size_t(c * L / 64) * stride;
            int shift = (c * L) % 64;
            u64 acc = 0;
            int bits = 0;
            for (int j = 0; j < rows; ++j) {
                u64 x = in[j] >> shift;
                if (shift + L > 64)
                    x |= in[j + stride] << (64 - shift);
                acc |= (x & ((1u << L) - 1)) << bits;
                bits += L;
                if (bits >= 32) {
                    out[(packed / words) * wb.cfg.K * words + packed % words] = u32(acc);
                    ++packed;
                    bits -= 32;
                    acc >>= 32;
                }
            }
        });
    }
    template <class Fn> void each(Fn consume);
};

// V can run ahead of W by two rows per assertion. Preserve its suffix in
// the next window. In particular, the wrap point need not be a gate boundary.
struct RowSink {
    Window &win;
    const u64 *pub_in, *priv_in;
    int pub_idx = 0, priv_idx = 0;
    u64 *w, *v;
    int nw = 0, nv = 0, emitted = 0;
    u64 bad_mask = 0;
    RowSink(Window &b, int i, const u64 *pub, const u64 *priv)
        : win(b), pub_in(pub), priv_in(priv), w(b.rawW.p + size_t(i) * b.stride),
          v(b.rawV.p + size_t(i) * b.stride) {}
    __attribute__((noinline)) void flush() {
        std::fill(w + nw, w + win.rows, 0);
        if (nv < win.rows)
            std::fill(v + nv, v + win.rows, 0);
        win.fence();
        win.fence();
        ++emitted;
        nv = std::max(0, nv - win.rows);
        nw = 0;
        if (nv)
            memmove(v, v + win.rows, nv * sizeof(u64));
    }
    inline void pushV(u64 y) {
        v[nv] = y;
        ++nv;
    }
    inline void pushWV(u64 x, u64 y) {
        w[nw] = x;
        pushV(y);
        if (++nw == win.rows)
            flush();
    }
    void finish() {
        CHECK(emitted * win.rows + nw == win.dag.nw && emitted * win.rows + nv == win.dag.n);
        while (emitted < win.bands)
            flush();
    }
};

static void produce(Window &win, int task) {
    const auto &b = win.wb;
    const auto &d = win.dag;
    vector<u64> pub(d.pub_bits), priv(b.privateWords.empty() ? d.priv_bits : 0);
    for (int i = 0; i < 64; ++i) {
        int j = task * 64 + i;
        const auto &p = b.inst_pub_bits[j];
        for (int k = 0; k < d.pub_bits; ++k)
            pub[k] |= u64(p[k]) << i;
        if (!priv.empty()) {
            const auto &s = b.inst_priv_bits[j];
            for (int k = 0; k < d.priv_bits; ++k)
                priv[k] |= u64(s[k]) << i;
        }
    }
    const auto &words = priv.empty() ? b.privateWords[task] : priv;
    BitSliced<RowSink> runner(win, task, pub.data(), words.data());
    runSegment(runner, b);
    runner.finish();
    win.bad[task] = runner.bad_mask;
}

template <class Fn> void Window::each(Fn consume) {
    vector<std::thread> workers;
    workers.reserve(tasks);
    std::exception_ptr error;
    try {
        for (int i = 0; i < tasks; ++i)
            workers.emplace_back(produce, std::ref(*this), i);
    } catch (...) {
        error = std::current_exception();
        for (int i = int(workers.size()); i < tasks; ++i)
            barrier.arrive_and_drop();
    }
    for (int band = 0; band < bands; ++band) {
        fence();
        if (!error)
            try {
                @autoreleasepool {
                    pack(rawW, w);
                    pack(rawV, v);
                }
            } catch (...) {
                error = std::current_exception();
            }
        // Once packed, the consumer can read w/v independently of the next
        // row-major trace. No producer can wrap twice without our fence.
        fence();
        if (!error)
            try {
                @autoreleasepool {
                    consume(band * height, std::min(height, wb.m - band * height));
                }
            } catch (...) {
                error = std::current_exception();
            }
    }
    for (auto &worker : workers)
        worker.join();
    if (error)
        std::rethrow_exception(error);
    if (std::any_of(bad.begin(), bad.end(), [](u64 v) { return v != 0; }))
        throw std::runtime_error("unsatisfied signature constraints");
}
// Serves the prover's block reads from live producers. Nothing is stored
// beyond one packed band of W and V. A read that returns to an earlier
// band runs the circuit again, so each pass costs one trace generation.
class Reader {
    Window win;
    const int perBand;
    const size_t words;
    std::thread driver;
    std::mutex mutex;
    std::condition_variable wake;
    int live = -1, wanted = 0;
    bool running = false;
    std::exception_ptr error;

    void run() {
        std::exception_ptr failure;
        try {
            win.each([&](int off, int) {
                std::unique_lock lock(mutex);
                live = off / win.height;
                wake.notify_all();
                wake.wait(lock, [&] { return wanted > live; });
            });
        } catch (...) {
            failure = std::current_exception();
        }
        std::lock_guard lock(mutex);
        error = failure;
        running = false;
        live = -1;
        wake.notify_all();
    }
    // Let the producers run to the end of the circuit. Their final
    // constraint check is reported here.
    void stop(std::unique_lock<std::mutex> &lock) {
        wanted = INT_MAX;
        wake.notify_all();
        wake.wait(lock, [&] { return !running; });
        lock.unlock();
        if (driver.joinable())
            driver.join();
        lock.lock();
        if (error)
            std::rethrow_exception(std::exchange(error, nullptr));
    }

  public:
    int generations = 0;
    Reader(const WorkloadBatch &batch, const CompiledDag &dag)
        : win(batch, dag), perBand(win.height / BLOCK_BITS), words(size_t(batch.cfg.K) * (BLOCK_BITS / 32)) {}
    Reader(const Reader &) = delete;
    ~Reader() {
        try {
            finish();
        } catch (...) {
        }
    }
    void finish() {
        std::unique_lock lock(mutex);
        stop(lock);
    }
    void operator()(bool v, int block, std::span<u32> dst) {
        CHECK(block >= 0 && block < win.wb.m / BLOCK_BITS && dst.size() == words);
        int band = block / perBand;
        std::unique_lock lock(mutex);
        if (!running || band < live) {
            stop(lock);
            live = -1;
            running = true;
            ++generations;
            wanted = band;
            driver = std::thread(&Reader::run, this);
        }
        wanted = band;
        wake.notify_all();
        wake.wait(lock, [&] { return live == band || !running; });
        if (!running) {
            if (error)
                std::rethrow_exception(std::exchange(error, nullptr));
            throw std::runtime_error("trace band was not produced");
        }
        memcpy(dst.data(), (v ? win.v : win.w).p + size_t(block % perBand) * words, dst.size_bytes());
    }
};
} // namespace bands
