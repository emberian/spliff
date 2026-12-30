#pragma once
#include <cuda.h>
#include <unordered_map>

inline void driver(CUresult res) {
    if (res != CUDA_SUCCESS) {
        const char *s = nullptr;
        cuGetErrorString(res, &s);
        throw std::runtime_error(s ? s : "CUDA failure");
    }
}
struct Grid {
    unsigned x, y, z;
    Grid(int a, int b = 1, int c = 1) : x(a), y(b), z(c) { CHECK(a > 0 && b > 0 && c > 0); }
};
struct Context {
    CUcontext ctx{};
    CUstream stream{};
    // Pointers handed to CUDA must survive the asynchronous copy. Reuse
    // the upload arena only after the stream has consumed it.
    static constexpr size_t capacity = 16 << 20;
    u8 *pinned{};
    size_t next = 0;
    void sync() {
        driver(cuStreamSynchronize(stream));
        next = 0;
    }
    void upload(CUdeviceptr dst, const void *data, size_t n) {
        CHECK(n <= capacity);
        if (next + n > capacity)
            sync();
        memcpy(pinned + next, data, n);
        driver(cuMemcpyHtoDAsync(dst, pinned + next, n, stream));
        next += n;
    }
    void download(void *dst, CUdeviceptr src, size_t n) {
        CHECK(n <= capacity);
        driver(cuMemcpyDtoHAsync(pinned + capacity, src, n, stream));
        sync();
        memcpy(dst, pinned + capacity, n);
    }
    CUmodule module{};
    std::unordered_map<string, CUfunction> kernels;
    size_t allocated = 0;
    Context() {
        driver(cuInit(0));
        driver(cuDevicePrimaryCtxRetain(&ctx, 0));
        driver(cuCtxSetCurrent(ctx));
        driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        driver(cuMemAllocHost(reinterpret_cast<void **>(&pinned), 2 * capacity));
        driver(cuModuleLoad(&module, ("kernels" + std::to_string(K) + ".cubin").c_str()));
    }
    ~Context() {
        cuStreamSynchronize(stream);
        OPENSSL_cleanse(pinned, 2 * capacity);
        cuMemFreeHost(pinned);
        cuStreamDestroy(stream);
        cuModuleUnload(module);
        cuDevicePrimaryCtxRelease(0);
    }
    template <class... A> void run(const char *name, Grid grid, int block, A... args) {
        auto &kernel = kernels[name];
        if (!kernel)
            driver(cuModuleGetFunction(&kernel, module, name));
        void *argv[] = {&args...};
        driver(cuLaunchKernel(kernel, grid.x, grid.y, grid.z, block, 1, 1, 0, stream, argv, nullptr));
    }
};
struct Buffer {
    CUdeviceptr p = 0;
    Context *owner{};
    size_t bytes = 0;
    bool owned = false;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    ~Buffer() {
        if (owned)
            cuMemFree(p);
    }
    void alloc(Context &ctx, size_t n) {
        CHECK(!bytes && n);
        bytes = n;
        owner = &ctx;
        {
            size_t avail = 0, total = 0;
            driver(cuMemGetInfo(&avail, &total));
            // Leave room for driver allocations, even on a busy GPU.
            require(n + (512ull << 20) < avail, "device memory budget");
            driver(cuMemAlloc(&p, n));
            owned = true;
            ctx.allocated += n;
        }
    }
    void view(const Buffer &base, size_t off, size_t n) {
        CHECK(!bytes && n);
        p = base.at(off, n);
        owner = base.owner;
        bytes = n;
    }
    CUdeviceptr at(size_t off, size_t n) const {
        CHECK(p && off <= bytes && n <= bytes - off);
        return p + off;
    }
    void put(const void *src, size_t n, size_t off = 0) const {
        if (n)
            owner->upload(at(off, n), src, n);
    }
    template <class C> void upload(const C &a, size_t off = 0) const {
        put(a.data(), a.size() * sizeof(*a.data()), off);
    }
    void get(void *dst, size_t n) const { owner->download(dst, at(0, n), n); }
    void clear(size_t off, size_t n) const {
        if (n)
            driver(cuMemsetD8Async(at(off, n), 0, n, owner->stream));
    }
};
struct Gpu : Context, pcs::Device {
#ifdef CUDA_R36_CAP
    std::unique_ptr<compact36::Device> capDevice;
#endif
    Shape shape;
    CUmodule traces{};
    CUfunction compiled{};
    Buffer io, w, v, slice, g, raw, y, z, vf, alpha, a, b, imagesBuf, partial, params, values, signs,
        columns, row, coeff, challenges, poly, lut, b4Key, b4Tile, b4Lut, inverse, keys[pcs::last + 1],
        layer[pcs::last + 1], bad;
    Buffer liftKeys[pcs::last], saved[pcs::last];
    int blocks, pitch;
    bool binary = false;
    int digitLayer = 0;
    Round *messages{};
    CUdeviceptr mapped{};
    // Time only device intervals. All Fiat-Shamir work, transfers and
    // waiting are included independently in the enclosing wall times.
    CUevent start{}, stop{}, inputsReady{}, outputsReady{};
    CUstream transfer{};
    u8 *planes{};
    struct Interval {
        CUevent begin{}, end{};
    };
    array<Interval, 128> intervals{};
    int queued = 0;
    double dispatchMs = 0;
    template <class Fn> void timed(Fn fn) {
        CHECK(queued < int(intervals.size()));
        auto &e = intervals[queued++];
        driver(cuEventRecord(e.begin, stream));
        fn();
        driver(cuEventRecord(e.end, stream));
    }
    // Defer event collection across dependent kernels until the
    // enclosing stage needs its time or an actual host result.
    double elapsed() {
        if (queued)
            driver(cuEventSynchronize(intervals[queued - 1].end));
        for (int i = 0; i < queued; ++i) {
            float ms;
            driver(cuEventElapsedTime(&ms, intervals[i].begin, intervals[i].end));
            dispatchMs += ms;
        }
        queued = 0;
        return std::exchange(dispatchMs, 0.);
    }
    ~Gpu() {
        cuStreamSynchronize(transfer);
        cuStreamSynchronize(stream);
        if (traces)
            cuModuleUnload(traces);
        cuStreamDestroy(transfer);
        cuEventDestroy(inputsReady);
        cuEventDestroy(outputsReady);
        for (auto &e : intervals) {
            cuEventDestroy(e.begin);
            cuEventDestroy(e.end);
        }
        OPENSSL_cleanse(planes, io.bytes);
        cuMemFreeHost(planes);
        OPENSSL_cleanse(messages, 32 * sizeof(Round));
        cuMemFreeHost(messages);
        cuEventDestroy(start);
        cuEventDestroy(stop);
    }
    Gpu(const Dag &s, const vector<pcs::KeyMap> &maps)
        : shape(s), blocks(s.blocks()), pitch(blocks * H) {
        using namespace pcs;
        static_assert(D == 64 && rank == 20 && width == 1280 && last == 5);
        if (s.work.stem) {
            driver(cuModuleLoad(&traces, "traces.cubin"));
            driver(cuModuleGetFunction(&compiled, traces, (string("trace_") + s.work.stem).c_str()));
        }
        driver(cuStreamCreate(&transfer, CU_STREAM_NON_BLOCKING));
        driver(cuEventCreate(&inputsReady, CU_EVENT_DISABLE_TIMING));
        driver(cuEventCreate(&outputsReady, CU_EVENT_DISABLE_TIMING));
        for (auto &e : intervals) {
            driver(cuEventCreate(&e.begin, 0));
            driver(cuEventCreate(&e.end, 0));
        }
        driver(cuEventCreate(&start, 0));
        driver(cuEventCreate(&stop, 0));
        size_t packed = size_t(K) * pitch / 8, leaves = (size_t(1) << s.bits) * (K / 256);
        io.alloc(*this, s.iosize() * sizeof(u16));
        driver(cuMemAllocHost(reinterpret_cast<void **>(&planes), io.bytes));
        size_t stage = leaves * sizeof(Pair);
        int cols = K * blocks;
        int entries = cols * (CW + R + D * 12) + 2 * K * K + 8 * H;
        for (int step = 1; step < last; step++) {
            int h = height[step];
            cols = ceildiv(entries, h);
            layer[step].alloc(*this, size_t(cols) * h * 4);
            leaves = std::max(leaves, size_t(cols) * h / 2);
            entries = cols * (width * imageDigits(step + 1) + D * 3 * digits(step + 1)) +
                      liftLength(step + 1) + (2 * step + 6) * height[step + 1];
        }
        layer[last].alloc(*this, (1u << terms) / std::bit_ceil(unsigned(active)) * responseN * 4);
        leaves = std::max(leaves, size_t(1) << terms);
        for (int i = 1; i <= last; i++) {
            auto &key = maps[i].freq;
            if (i == 1) {
                installQ(key);
                continue;
            }
            keys[i].alloc(*this, key.size() * 8);
            for (size_t j = 0; j < key.size(); j += capacity / 8)
                keys[i].put(key.data() + j, std::min(capacity, (key.size() - j) * 8), j * 8);
        }
        for (int step = 0; step < last; step++) {
            const auto &key = maps[step].a;
            liftKeys[step].alloc(*this, key.size() * 8);
            for (size_t j = 0; j < key.size(); j += capacity / 8)
                liftKeys[step].put(key.data() + j, std::min(capacity, (key.size() - j) * 8), j * 8);
        }
        installB4(*maps[0].b4);
        // The large buffer first holds stage-one planes and folded columns.
        // Its low end is the output of the first leaf and bridge reductions.
        // sideWeights runs only after the last W/Z read. From there the
        // cascade owns the entire buffer, including the two in-place folds.
        size_t folded = size_t(T) * pitch * 4;
        size_t off = stage / 2;
        b.alloc(*this, std::max(leaves * sizeof(Pair), off + 3 * packed + 2 * folded));
        for (auto buf : {&w, &v, &slice, &z, &vf}) {
            buf->view(b, off, buf == &z || buf == &vf ? folded : packed);
            off += buf->bytes;
        }
        // The first transform uses five byte planes per digit in
        // 16-column tiles. Later transforms use one u64. After three
        // in-place folds only one pair per eight digits remains.
        size_t transform = ((layer[1].bytes / (4 * H) + 15) / 16) * 16 * H * 5;
        for (int i = 2; i <= last; ++i)
            transform = std::max(transform, 2 * layer[i].bytes);
        a.alloc(*this, std::max({stage, transform, leaves * sizeof(Pair) / 4,
                                 size_t(128) << 20}));
        partial.alloc(*this, 8192 * sizeof(Round));
        driver(cuMemHostAlloc(reinterpret_cast<void **>(&messages), 32 * sizeof(Round),
                              CU_MEMHOSTALLOC_DEVICEMAP));
        driver(cuMemHostGetDevicePointer(&mapped, messages, 0));
        raw.alloc(*this, R * H / 4);
        y.alloc(*this, R * K * blocks * 4);
        g.alloc(*this, K * K * 4);
        alpha.alloc(*this, K * 24);
        bad.alloc(*this, 4);
        size_t maxCols = size_t(blocks) * K;
        params.alloc(*this, 1 << 20);
        coeff.alloc(*this, layer[1].bytes / (4 * H) * sizeof(pcs::Eval));
        challenges.alloc(*this, maxCols * sizeof(pcs::Ring));
        poly.alloc(*this, maxCols * D * sizeof(i32));
        lut.alloc(*this, 1 << 20);
        signs.alloc(*this, H * sizeof(F));
        columns.alloc(*this, K * sizeof(F));
        row.alloc(*this, H * sizeof(F));
        // Row openings need 64 cubic fields per column. The largest
        // image batch has one rank-20 image per first-layer column.
        imagesBuf.alloc(*this, std::max({maxCols * sizeof(pcs::Eval),
            layer[1].bytes / (4 * H) * sizeof(Image), size_t(4) << 20}));
        // Keep the canonical images in a separate region. The low
        // scratch also holds five masks per FastBool challenge.
        values.alloc(*this, 80 << 20);
        for (int i = 1; i < last; ++i)
            saved[i].alloc(*this, layer[i].bytes / (4 * height[i]) * sizeof(Image));
        sync();
#ifdef CUDA_R36_CAP
        // Prefix commits use the cap's private buffers. The dual tensors
        // are first needed after the last synchronous prefix and lift readback.
        if (!getenv("SPLIFF_CPU_CAP"))
            capDevice = std::make_unique<compact36::Device>(
                module, dispatchMs, a.at(0, 8 * compact36::Device::bytes));
#endif
    }
    size_t deviceBytes() const {
#ifdef CUDA_R36_CAP
        if (capDevice)
            return allocated + capDevice->allocated();
#endif
        return allocated;
    }
    // Prepack the public key once per job in the B-fragment order of
    // m16n8k32. Each lane holds four adjacent reduction bytes from
    // each of two rings. There are no per-proof key transforms.
    void installQ(const vector<u64> &freq) {
        constexpr int rings = H / 64;
        static_assert(rings == 1024 && pcs::rank == 20);
        vector<u32> packed(8 * 20 * (rings / 4) * 5 * 32 * 2);
        par(8 * 20, [&](int job) {
            int slot = job / 20, row = job % 20;
            for (int r = 0; r < rings; ++r) {
                auto p = freq.data() + ((8 * row + slot) * rings + r) * 16 + 8;
                for (int k = 0; k < 8; ++k)
                    for (int j = 0; j < 8; ++j) {
                        int lane = k * 4 + r % 2 * 2 + j / 4;
                        u64 v = p[k - j];
                        for (int i = 0; i < 5; ++i, v >>= 8)
                            packed[(((job * 256 + r / 4) * 5 + i) * 32 + lane) * 2 + r % 4 / 2] |=
                                u32(v & 255) << (8 * (j % 4));
                    }
            }
        });
        auto &dst = keys[1];
        dst.alloc(*this, packed.size() * 4);
        for (size_t off = 0; off < dst.bytes; off += capacity)
            dst.put(packed.data() + off / 4, std::min(capacity, dst.bytes - off), off);
    }
    void installB4(const Key &key) {
        vector<u32> ordered(key.compressed.n);
        for (int q = 0; q < 2; ++q)
            for (int r = 0; r < 256; ++r)
                for (int h = 0; h < Rank; ++h)
                    for (int f = 0; f < 256; ++f)
                        ordered[((q * 256 + r) * Rank + h) * 256 + f] =
                            key.compressed[(((q * 32 + f / 8) * 256 + r) * 8 + f % 8) * Rank + h];
        b4Key.alloc(*this, key.compressed.size());
        b4Key.upload(ordered);
        vector<u32> table(2 * 16 * 512), packed(2 * 256 * 8 * 4 * 32 * 2);
        for (int q = 0; q < 2; ++q) {
            for (int g = 0; g < 16; ++g) {
                auto &ntt = key.n[q];
                u32 y = power(ntt.root, 16 + 2 * rev8(g), ntt.p), a = 1;
                for (int j = 0; j < 16; ++j) {
                    auto p = &table[(q * 16 + g) * 512 + j / 8 * 256];
                    for (int b = 0; b < 256; ++b)
                        if (b & (1 << (j % 8)))
                            p[b] = (p[b] + a) % ntt.p;
                    a = u64(a) * y % ntt.p;
                }
            }
            for (int r = 0; r < 256; ++r)
                for (int h = 0; h < Rank; ++h)
                    for (int f = 0; f < 256; ++f) {
                        u32 v = key.freq[((q * 256 + r) * Rank + h) * 256 + f];
                        int lane = h * 4 + r / 4 % 4;
                        for (int j = 0; j < 4; ++j, v >>= 8)
                            packed[((((q * 256 + f) * 8 + r / 32) * 4 + j) * 32 + lane) * 2 + r / 16 % 2] |=
                                (v & 255) << (8 * (r % 4));
                    }
        }
        b4Tile.alloc(*this, packed.size() * 4);
        b4Tile.upload(packed);
        b4Lut.alloc(*this, table.size() * 4);
        b4Lut.upload(table);
        inverse.alloc(*this, key.tw.size());
        for (int q = 0; q < 2; ++q)
            inverse.put(key.n[q].inv, sizeof(key.n[q].inv), q * sizeof(key.n[q].inv));
        auto constant = [&](const char *name, const void *pointer, size_t n) {
            CUdeviceptr dst;
            size_t size;
            driver(cuModuleGetGlobal(&dst, &size, module, name));
            CHECK(size == n);
            upload(dst, pointer, size);
        };
        constant("tw", key.tw.p, key.tw.size());
        constant("qRoots", pcs::roots.data(), sizeof(pcs::roots));
    }
    // Optional KAT diagnostic, outside the measured benchmark. Compare
    // the full padded W/V planes and every first-layer balanced digit.
    void checkTrace(const Dag &d, const Statement &s, pcs::Engine &engine) {
        Shared<u32> left(w.bytes / 4), right(v.bytes / 4);
        referenceTrace(d, s, left, right);
        constexpr int tile = 1024;
        vector<u32> packed(tile * H / 32);
        for (auto *buf : {&w, &v}) {
            auto expected = buf == &w ? left.p : right.p;
            for (size_t off = 0; off < w.bytes; off += packed.size() * 4) {
                size_t size = std::min(w.bytes - off, packed.size() * 4);
                download(packed.data(), buf->at(off, size), size);
                require(!memcmp(packed.data(), expected + off / 4, size), "trace plane");
            }
        }
        vector<i32> got(tile * CW);
        for (int col = 0; col < K * blocks; col += tile) {
            int count = std::min(tile, K * blocks - col);
            auto ref = engine.b4Images(reinterpret_cast<const i32 *>(left.p + col * (H / 32)), count);
            size_t bytes = count * CW * sizeof(i32);
            download(got.data(), layer[1].at(col * CW * sizeof(i32), bytes), bytes);
            require(std::equal(ref.begin(), ref.end(), got.begin()), "B4 trace image");
        }
        printf("PARITY,%s,%d,%zu,%d\n", s.name(), K, w.bytes + v.bytes, K * blocks * CW);
    }
    void stagePlanes(const Statement &s) {
        size_t input = s.inputs * s.words * sizeof(u16);
        size_t output = s.outputs * s.words * sizeof(u16);
        CHECK((input + output) * K == io.bytes);
        par(K, [&](int c) {
            auto src = reinterpret_cast<const u8 *>(s.pub.data()) + c * (input + output);
            memcpy(planes + c * input, src, input);
            memcpy(planes + K * input + c * output, src + input, output);
        });
        driver(cuMemcpyHtoDAsync(io.p, planes, K * input, transfer));
        driver(cuEventRecord(inputsReady, transfer));
        driver(cuMemcpyHtoDAsync(io.p + K * input, planes + K * input, K * output, transfer));
        driver(cuEventRecord(outputsReady, transfer));
    }
    double traceDevice(const Statement &s) {
        double previous = elapsed();
        driver(cuStreamWaitEvent(stream, inputsReady, 0));
        bad.clear(0, 4);
        timed([&] {
            CHECK(a.bytes >= w.bytes && s.m % 32 == 0 &&
                  (s.lanes == 16 || s.lanes == 64 || s.lanes == 256));
            if (compiled) {
                int lanes = s.lanes;
                void *args[] = {&io.p, &slice.p, &a.p, &values.p, &lanes};
                driver(cuLaunchKernel(compiled, s.count() / 1024, 1, 1, 32, 1, 1, 0, stream, args, nullptr));
            } else {
                run("traceBits", s.count() / 1024, 32, io.p, slice.p, a.p, bad.p, values.p, int(s.kind),
                    s.inputs, s.outputs, s.lanes, s.n);
            }
            Grid tiles(pitch / s.lanes / 32, s.count() / 1024);
            run("traceLayout", tiles, 256, slice.p, w.p, s.n, pitch / 32, s.lanes);
            run("traceLayout", tiles, 256, a.p, v.p, s.n, pitch / 32, s.lanes);
        });
        driver(cuStreamWaitEvent(stream, outputsReady, 0));
        timed([&] {
            int words = s.count() / 32 * s.outputs;
            run("traceCheck", words / 256, 256, values.p, io.at(io.bytes - words * 4, words * 4), bad.p);
        });
        u32 flag;
        bad.get(&flag, 4);
        require(!flag, "circuit trace");
        double trace = elapsed();
        dispatchMs = previous;
        return trace;
    }
    void project(const Hash &seed) {
        const auto &c = seed.h.chunk;
        CHECK(!seed.h.cv_stack_len && !c.blocks_compressed && !c.chunk_counter && !c.flags &&
              c.buf_len <= 64);
        struct {
            u32 msg[16], size;
        } block{};
        block.size = c.buf_len;
        memcpy(block.msg, c.buf, c.buf_len);
        bad.clear(0, 4);
        timed([&] {
            run("expandBin", raw.bytes / 64 / 128, 128, block, raw.p);
            if (getenv("SPLIFF_POP_BIN"))
                run("bin1", {64, K * blocks / 4}, 32, w.p, raw.p, y.p);
            else
                run("tensorBin", {K * blocks / 128, 4}, 128, w.p, raw.p, y.p);
            run("checkNorm", K * blocks / 128, 128, y.p, bad.p);
        });
        u32 flag;
        bad.get(&flag, 4);
        require(!flag, "projection norm");
    }
    void checkProjection(const Projection &ref) {
        vector<u32> got(ref.raw.n);
        raw.get(got.data(), raw.bytes);
        require(!memcmp(got.data(), ref.raw.p, raw.bytes), "projection stream");
        run("bin1", {64, K * blocks / 4}, 32, w.p, raw.p, values.p);
        for (size_t off = 0; off < y.bytes; off += raw.bytes) {
            size_t size = std::min(y.bytes - off, raw.bytes);
            download(got.data(), values.at(off, size), size);
            vector<u32> actual(size / 4);
            download(actual.data(), y.at(off, size), size);
            require(!memcmp(got.data(), actual.data(), size), "projection coordinate");
        }
        printf("BIN1,%d,%zu\n", K, y.bytes / 4);
    }
    void gram(int n, u32 *out, bool fast) {
        g.clear(0, g.bytes);
        timed([&] {
            if (fast)
                run("sliceBits", v.bytes / 4096, 256, v.p, slice.p, int(v.bytes / 8192));
            run("tensorGram", {n / 128, n / 128, n == 256 ? 256 : 32}, 128, fast ? slice.p : v.p, g.p,
                int(v.bytes / n / 4), n);
            run("symmetrize", n * n / 256, 256, g.p, n);
        });
        if (fast)
            g.get(out, n * n * 4);
    }
    void fold(const Fold &f, bool cone) {
        if (!cone) {
            vector<u32> pack(K / 4 * 24);
            for (int i = 0; i < K; i++)
                for (int j = 0; j < T; j++)
                    pack[i / 4 * 24 + j] |= u32(u8(f.alpha[i * T + j])) << (8 * (i % 4));
            alpha.upload(pack);
        }
        timed([&] {
            run("foldBits", pitch / 1024, 256, cone ? v.p : w.p, alpha.p, cone ? vf.p : z.p, pitch / 32);
        });
    }
    F target(const Fold &f, const Mixer &m) {
        array<Pair, K> factors;
        for (int i = 0; i < K; i++)
            factors[i] = m.dot(&f.alpha[i * T]);
        params.upload(factors);
        timed([&] { run("gramTarget", K / 128, 128, g.p, params.p, m.gamma, values.p); });
        array<F, K> out;
        values.get(out.data(), sizeof(out));
        F result{};
        for (auto x : out)
            result = result + x;
        return result;
    }
    void contract(const Mixer &m, F gamma) {
        params.upload(m.a);
        params.upload(m.d, T * sizeof(F));
        params.put(&gamma, sizeof(F), 2 * T * sizeof(F));
        timed(
            [&] { run("mixLeaf", (1 << shape.bits) / 256, 256, vf.p, params.p, a.p, shape.m, pitch); });
    }
    void hamming(const F *table) {
        lut.put(table, 8192 * sizeof(F));
        timed([&] {
            run("hamming", (1 << shape.bits) / 256 * (K / 256), 256, slice.p, lut.p, a.p, blocks * 256,
                pitch / 32 * (K / 256), 1 << (shape.bits - 8));
        });
    }
    Pair rounds(int n, const std::function<F(Round)> &consume) {
        return linear(n, pcs::lg(n), consume).front();
    }
    void decompose(int step, int dst, int n, int planes) {
        using namespace pcs;
        int h = height[step], start = dst / h * stride(step), len = n * planes;
        CHECK(dst % h == 0 && size_t(n) * 8 <= imagesBuf.bytes);
        auto &out = layer[step];
        auto p = out.at(4ull * start, 4ull * ceildiv(len, h) * stride(step));
        if (len % h)
            out.clear((start + len / h * stride(step) + len % h) * 4, (h - len % h) * 4);
        run("digits", ceildiv(n, 256), 256, imagesBuf.p, p, n, planes, bits(step), h, stride(step));
    }
    void qImages(int step, int off, int n) {
        using namespace pcs;
        int rings = stride(step) / D, count = n * width, len = n * stride(step);
        int chunks = std::clamp(8192 / n, 1, 64);
        auto x = layer[step].at(size_t(off) * 4, size_t(len) * 4);
        CHECK((step == 1 || size_t(len) * 8 <= a.bytes) && size_t(count) * chunks * 8 <= values.bytes &&
              size_t(count) * 8 <= imagesBuf.bytes && len % 128 == 0);
        if (step == 1) {
            CHECK(rings == 1024 && size_t(ceildiv(n, 16)) * 16 * H * 5 <= a.bytes);
            chunks = 1;
            run("qTiles", {ceildiv(n, 16), 256}, 512, x, a.p, n);
            run("qProduct", {ceildiv(n, 32), 8, 5}, 256, a.p, keys[step].p, values.p, n);
        } else {
            run("qForward", len / 128, 64, x, a.p);
            run("qMac", {ceildiv(n, 4) * (width / 128), chunks}, 128, a.p, keys[step].p,
                values.p, rings, count);
        }
        run("qInverse", count / 256, 128, values.p, imagesBuf.p, count, chunks);
    }
    void images(int step, int off, int n, int dst, vector<pcs::Image> &rawImages) override {
        using namespace pcs;
        if (!step) {
            CHECK(!off && !dst && n == K * blocks && n % 4 == 0 && n * CW % H == 0 && size_t(n) * CW * 4 <= a.bytes);
            timed([&] {
                if (getenv("SPLIFF_SCALAR_B4")) {
                    run("interleaveB4", n * 1024 / 256, 256, w.p, slice.p);
                    run("b4Image", n / 4, 256, slice.p, b4Key.p, a.p);
                } else {
                    run("b4Pack", n * 1024 / 256, 256, w.p, slice.p);
                    run("b4Product", {n / 16, 16, 2}, 512, slice.p, b4Tile.p, b4Lut.p, a.p);
                }
                run("inverseB4", n * CW / 256, 128, a.p, inverse.p, layer[1].at(0, size_t(n) * CW * 4));
            });
            return;
        }
        timed([&] {
            qImages(step, off, n);
            decompose(step + 1, dst, n * width, imageDigits(step + 1));
        });
        size_t bytes = n * sizeof(Image);
        auto p = saved[step].at(size_t(off / height[step]) * sizeof(Image), bytes);
        driver(cuMemcpyDtoDAsync(p, imagesBuf.p, bytes, stream));
    }
    vector<i64> qSum(int step, const vector<pcs::Ring> &c) override {
        constexpr int width = pcs::width;
        int chunks = std::min(512, int(c.size()));
        // combine() has already uploaded precisely this column challenge.
        auto p = saved[step].at(0, c.size() * sizeof(pcs::Image));
        timed([&] {
            run("combineQ", {width / 128, chunks}, 128, p, challenges.p, a.p, int(c.size()));
            run("foldFinish", width / 128, 128, a.p, imagesBuf.p, width, chunks);
        });
        vector<i64> out(width);
        imagesBuf.get(out.data(), width * sizeof(i64));
        return out;
    }
    vector<i64> liftParts(const pcs::KeyMap &key, const vector<i64> &x) override {
        int cols = key.cols, chunks = 64;
        CHECK(key.n == int(x.size()) && size_t(cols) * 6 * chunks * 8 <= values.bytes);
        params.upload(x);
        timed([&] {
            run("liftParts", {cols / 128, chunks}, 128, liftKeys[key.step].p, params.p, values.p,
                key.n / 64, cols);
            run("liftMerge", cols * 6 / 128, 128, values.p, imagesBuf.p, cols, chunks);
        });
        vector<i64> out(cols * 6);
        imagesBuf.get(out.data(), out.size() * 8);
        return out;
    }
    vector<F> liftTranspose(const pcs::KeyMap &key, const vector<F> &weights) override {
        CHECK(weights.size() == size_t(3 * key.cols));
        params.upload(weights);
        timed([&] {
            run("liftTranspose", key.n / 4, 128, liftKeys[key.step].p, params.p, values.p, key.cols);
        });
        vector<F> out(key.n);
        values.get(out.data(), out.size() * sizeof(F));
        return out;
    }
    void uploadDigits(int step, int off, const pcs::Table &digits) override {
        using namespace pcs;
        int h = height[step];
        for (int i = 0; i < int(digits.size()); i += h) {
            int len = std::min(h, int(digits.size()) - i);
            size_t pos = size_t((off + i) / h) * stride(step);
            layer[step].put(digits.data() + i, len * 4, pos * 4);
            layer[step].clear((pos + len) * 4, (h - len) * 4);
        }
    }
    vector<pcs::Image> terminal(int off, int n, const pcs::Table &x) override {
        using namespace pcs;
        int start = off ? height[last] : 0;
        for (int i = 0; i < n; i++)
            layer[last].put(x.data() + i * responseN + start, (responseN - start) * 4,
                            ((off + i) * responseN + start) * 4);
        timed([&] { qImages(last, off * responseN, n); });
        vector<Image> cm(n);
        imagesBuf.get(cm.data(), n * sizeof(Image));
        return cm;
    }
#ifdef CUDA_R36_CAP
    u64 prefix(int off, pcs::Table &out) override {
        constexpr int h = pcs::height[pcs::last];
        auto &x = layer[pcs::last];
        size_t bytes = out.size() * sizeof(i32);
        CHECK(out.size() % h == 0 && bytes <= capacity);
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcPitch = pcs::responseN * sizeof(i32);
        copy.WidthInBytes = copy.dstPitch = h * sizeof(i32);
        copy.Height = out.size() / h;
        copy.srcDevice = x.at(size_t(off) * copy.srcPitch, copy.Height * copy.srcPitch);
        if (capDevice) {
            // The cap uses stream zero, this stream is nonblocking.
            sync();
            return copy.srcDevice;
        }
        copy.dstMemoryType = CU_MEMORYTYPE_HOST;
        copy.dstHost = pinned + capacity;
        driver(cuMemcpy2DAsync(&copy, stream));
        sync();
        memcpy(out.data(), copy.dstHost, bytes);
        return 0;
    }
#endif
    void terminalValues(pcs::Table &out) override { layer[pcs::last].get(out.data(), out.size() * 4); }
    void auxiliary(int dst, int ng, const pcs::Table &tail) override {
        auto &x = layer[1];
        int ny = y.bytes / 4, n = ny + 2 * ng + tail.size();
        x.clear((dst + n) * 4, (pcs::ceildiv(n, H) * H - n) * 4);
        driver(cuMemcpyDtoDAsync(x.at(dst * 4, y.bytes), y.p, y.bytes, stream));
        x.upload(tail, (dst + ny + 2 * ng) * 4);
        if (ng)
            timed([&] { run("auxGram", ng / 128, 128, g.p, x.at((dst + ny) * 4, ng * 8)); });
    }
    void bridge(const vector<F> &wj, const vector<F> &block, const vector<F> &lane, const F *gate,
                const vector<F> &col, bool fast) override {
        binary = fast;
        vector<F> weights(block);
        weights.insert(weights.end(), lane.begin(), lane.end());
        weights.insert(weights.end(), gate, gate + shape.n);
        weights.insert(weights.end(), col.begin(), col.end());
        params.upload(weights);
        row.upload(wj);
        if (fast) {
            vector<F> t(K / 8 * 256);
            par(K / 8, [&](int j) {
                F *p = &t[256 * j];
                for (unsigned i = 1; i < 256; i++)
                    p[i] = p[i & (i - 1)] + col[j * 8 + std::countr_zero(i)];
            });
            lut.upload(t);
        }
        timed([&] {
            run("signs", H / 128, 128, raw.p, row.p, signs.p);
            run("bridgePairs", pitch / 512, 128, w.p, z.p, signs.p, params.p, lut.p, a.p, shape.m, pitch,
                shape.lanes, int(fast));
        });
    }
    void sideWeights(int dst, const vector<F> &weights, int ng, F expected) override {
        int ny = blocks * K * R, fixed = 3 * K + blocks + R + 2, tail = weights.size() - fixed,
            len = ny + 2 * ng + tail;
        // imageWeights overwrites every B4 entry before the sumcheck.
        CHECK(dst == blocks * K * CW);
        b.clear(dst * sizeof(F), pcs::ceildiv(len, H) * H * sizeof(F));
        auto q = b.at(dst * sizeof(F), len * sizeof(F));
        params.put(weights.data(), fixed * sizeof(F));
        b.put(weights.data() + fixed, tail * sizeof(F), (dst + ny + 2 * ng) * sizeof(F));
        timed([&] {
            run("side", (ny + ng) / 128, 128, params.p, q, blocks, ng);
            run("checkSide", 256, 128, layer[1].at(dst * 4, len * 4), q, partial.p, len);
        });
        array<F, 1024> sums;
        partial.get(sums.data(), sizeof(sums));
        F t{};
        for (auto f : sums)
            t = t + f;
        require(t == expected, "aux check");
    }
    CUdeviceptr source(int step) { return step ? layer[step].p : (binary ? w.p : z.p); }
    void openRows(int step, int cols, int dst, const vector<F> &r) override {
        int n = cols * pcs::D, chunks = std::min(64, std::max(1, 262144 / n));
        row.upload(r);
        CHECK(size_t(n) * chunks * sizeof(F) <= values.bytes);
        timed([&] {
            if (!step && binary) {
                run("rowTable", 128, 256, row.p, lut.p);
                run("binaryRows", pcs::ceildiv(n, 128), 128, w.p, lut.p, imagesBuf.p);
            } else {
                run("openRows", {pcs::ceildiv(n, 128), chunks}, 128, source(step), row.p,
                    chunks > 1 ? values.p : imagesBuf.p, int(r.size()), cols, int(step == 1));
                if (chunks > 1)
                    run("mergeRows", pcs::ceildiv(n, 128), 128, values.p, imagesBuf.p, n, chunks);
            }
            decompose(step + 1, dst, n * 3, pcs::digits(step + 1));
        });
    }
    void combine(int step, vector<i64> &out, const vector<pcs::Ring> &c) override {
        int h = pcs::height[step], chunks = std::min(128, int(c.size()));
        CHECK(size_t(h) * chunks * 8 <= a.bytes);
        challenges.upload(c);
        timed([&] {
            if (!step && binary) {
                CHECK(h == H && c.size() * 5 * 64 * sizeof(u64) <= values.bytes);
                run("binaryMasks", int(c.size()) * 8, 256, challenges.p, values.p);
                run("combineBinary", {h / 128, chunks}, 128, w.p, values.p, a.p, int(c.size()));
            } else {
                run("combineZ", {h / 128, chunks}, 128, source(step), challenges.p, a.p, int(c.size()), h, 0);
            }
            run("foldFinish", h / 128, 128, a.p, imagesBuf.p, h, chunks);
        });
        imagesBuf.get(out.data(), h * 8);
    }
    vector<i64> b4Sum(const vector<i32> &c) override {
        int chunks = 1024;
        CHECK(size_t(CW) * chunks * 8 <= a.bytes);
        poly.upload(c);
        timed([&] {
            run("combineB4", {CW / 128, chunks}, 128, layer[1].p, poly.p, a.p, K * blocks, CW);
            run("foldFinish", CW / 128, 128, a.p, imagesBuf.p, CW, chunks);
        });
        vector<i64> out(CW);
        imagesBuf.get(out.data(), CW * 8);
        return out;
    }
    void equations(int step, int cols, const pcs::Carry &prev, const vector<F> &weights,
                   const vector<F> &yWeight, F scale, const vector<int> &counts, std::span<const F> bank,
                   const vector<F> &reset) override {
        using namespace pcs;
        int h = height[step], n = prev.c.size(), d = digits(step);
        int size = imageWidth(step - 1), nd = imageDigits(step);
        bool final = step == last;
        int rows = final ? active : h, padded = std::bit_ceil(unsigned(rows));
        CHECK(size_t(padded) * cols * sizeof(F) <= b.bytes);
        if (final)
            CHECK(size_t(padded) * cols * sizeof(Pair) <= a.bytes);
        int first = step == 1 ? prev.ev : 0;
        b.clear(first * h * sizeof(F), (cols - first) * h * sizeof(F));
        b.upload(reset, prev.z * h * sizeof(F));
        // The fold uploaded c and the B4 sum uploaded its alpha pullback.
        params.put(weights.data(), size * sizeof(F));
        lut.upload(yWeight);
        coeff.upload(prev.coeff);
        if (step == 1)
            columns.upload(prev.columns);
        if (final)
            poly.upload(bank);
        auto q = [&](int offset) { return b.at(offset * h * sizeof(F), h * sizeof(F)); };
        timed([&] {
            if (final)
                run("bankWeights", ceildiv(bank.size(), 128), 128, poly.p, b.p, int(bank.size()));
            int col = 0, off = prev.cm + int(final);
            for (int count : counts) {
                if (step == 1) {
                    CHECK(count % 16 == 0 && nd == 1 && col == 0);
                    run("adjointKey", size * 64 / 128, 128, params.p, values.p);
                    run("adjointB4", {count / 16, size / 8}, 256, poly.p, values.p, q(off), size);
                } else {
                    run("imageWeights", count * size / 128, 128, challenges.p + col * D,
                        CUdeviceptr{}, params.p, q(off), nd, size);
                }
                col += count;
                off += ceildiv(count * size * nd, h);
            }
            CHECK(col == (step == 1 ? K * blocks : n));
            run("evaluationWeights", ceildiv(n * D, 128), 128, challenges.p, lut.p, coeff.p, columns.p,
                scale, q(prev.ev), n * D, step == 1 ? blocks * D : 0, d);
            if (final)
                run("packPairs", cols * padded / 512, 128, layer[step].p, b.p, a.p, padded, stride(step),
                    rows, h);
            else
                digitLayer = step;
        });
    }
    vector<Pair> linear(int len, int count, const std::function<F(Round)> &consume) override {
        Buffer *in = &a, *out = &b;
        int digits = std::exchange(digitLayer, 0);
        int bit = 0;
        F previous{};
        if (digits) {
            CHECK(count >= 3 && len % 4096 == 0 && size_t(len) * sizeof(F) <= b.bytes &&
                  size_t(len / 8) * sizeof(Pair) <= a.bytes);
        } else
            CHECK(size_t(len) * sizeof(Pair) <= a.bytes);
        driver(cuEventRecord(start, stream));
        while (count > 0 && len > 256) {
            --count;
            int next = (len + 1) / 2, groups = std::min(8192, pcs::ceildiv(next, 512));
            // At most 32 endpoints are written directly to host-visible
            // memory. The host reads them only after the producing event.
            int size = groups > 32 ? pcs::ceildiv(groups, 512) : groups;
            auto dst = groups > 32 ? partial.p : mapped;
            if (digits && !bit)
                run("digitRound", groups, 128, layer[digits].p, b.p, dst, len);
            else if (digits && bit == 1)
                run("secondRound", groups, 128, layer[digits].p, b.p, previous, dst, len);
            else if (digits)
                run("thirdRound", groups, 128, b.p, previous, dst, len);
            else
                run("reducePairs", groups, 128, in->p, dst, len);
            if (groups > 32)
                run("aggregate", size, 128, partial.p, mapped, groups);
            driver(cuEventRecord(stop, stream));
            driver(cuEventSynchronize(stop));
            float dt;
            driver(cuEventElapsedTime(&dt, start, stop));
            dispatchMs += dt;
            Round msg{};
            for (int i = 0; i < size; i++)
                msg = msg + messages[i];
            // consume absorbs the message before deriving the next point.
            F r = consume(msg);
            driver(cuEventRecord(start, stream));
            if (digits && bit < 2) {
                previous = r;
                ++bit;
            } else if (digits) {
                run("ringTranspose", next / 512, 128, b.p, a.p, r, pcs::height[digits]);
                digits = 0;
            } else {
                run("interpolate", pcs::ceildiv(next, 128), 128, in->p, out->p, r, len);
                std::swap(in, out);
            }
            len = next;
        }
        vector<Pair> end(len);
        driver(cuEventRecord(stop, stream));
        in->get(end.data(), len * sizeof(Pair));
        float dt;
        driver(cuEventElapsedTime(&dt, start, stop));
        dispatchMs += dt;
        // Once the whole remaining table fits in 12 KiB, finish it
        // here. Keep the same message-before-challenge ordering and
        // implicit zero partner on an odd last row.
        while (count-- > 0) {
            Round msg{};
            int next = (len + 1) / 2;
            if (len % 2)
                end.push_back({});
            for (int i = 0; i < len; i += 2) {
                Pair x = end[i], y = end[i + 1];
                msg = msg + Round{x.prod(), y.prod(), (x - y).prod()};
            }
            F r = consume(msg);
            for (int i = 0; i < next; ++i)
                end[i] = end[2 * i] + (end[2 * i + 1] - end[2 * i]) * r;
            end.resize(next);
            len = next;
        }
        return end;
    }
};
