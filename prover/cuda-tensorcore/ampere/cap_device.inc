// One context per CUDA job, active only on the prover. CPU verification
// deliberately uses the independent scalar slot transform.
#if defined(RV_DISCRETE) || (defined(CUDA_R36_CAP) && !defined(VERIFIER_ONLY) && defined(CUDA_PROVER))
#define CAP_DEVICE 1
struct Device {
    CUmodule module;
    // The synchronous copies below use stream zero. Use it for the
    // dependent kernels too, including when the main stream is nonblocking.
    CUstream stream = nullptr;
    double &ms;
    CUevent start{}, stop{};
    CUdeviceptr data{}, slots{}, scratch{}, out{}, dual{}, columns{};
    // The column commitment, sumcheck and short fold consume exactly
    // the same padded table. Keep it alive across the intervening roots.
    const i64 *columnSource{};
    size_t columnBytes{}, prefixDigits{};
    K *prefixBase{};
    size_t prefixBytes{};
    bool merged = false;
    static constexpr size_t uploadBytes = 2 << 20;
    u8 *upload{};
    size_t used = 0;
    void put(CUdeviceptr dst, const void *src, size_t n) {
        if (n > uploadBytes - used) {
            check(cuMemcpyHtoD(dst, src, n));
            return;
        }
        std::memcpy(upload + used, src, n);
        check(cuMemcpyHtoDAsync(dst, upload + used, n, stream));
        used += n;
    }
    static constexpr size_t downloadBytes = 1 << 20;
    void *download{};
    static constexpr size_t bytes = (size_t(1) << 21) * sizeof(i64);
    struct Cache {
        CUdeviceptr p{};
        int n{}, rank{};
    };
    std::map<int, Cache> keys;
    static inline thread_local Device *active = nullptr;
    static void check(CUresult err) {
        if (err != CUDA_SUCCESS) {
            const char *message = nullptr;
            cuGetErrorString(err, &message);
            throw std::runtime_error(message ? message : "cap CUDA error");
        }
    }
    bool ownDual;
    Device(CUmodule mod, double &ms, CUdeviceptr workspace = 0)
        : module(mod), ms(ms), dual(workspace), ownDual(!workspace) {
        check(cuMemAllocHost(&download, downloadBytes));
        check(cuMemAllocHost(reinterpret_cast<void **>(&upload), uploadBytes));
        check(cuEventCreate(&start, 0));
        check(cuEventCreate(&stop, 0));
        for (auto p : {&data, &slots, &scratch, &out, &columns})
            check(cuMemAlloc(p, bytes));
        if (ownDual)
            check(cuMemAlloc(&dual, 8 * bytes));
        CUdeviceptr tw;
        size_t size;
        check(cuModuleGetGlobal(&tw, &size, module, "qRoots"));
        require(size == sizeof(ring36().w_pow));
        check(cuMemcpyHtoD(tw, ring36().w_pow, size));
        active = this;
    }
    size_t allocated() const {
        size_t total = (ownDual ? 13 : 5) * bytes;
        for (const auto &[id, key] : keys)
            total += size_t(key.rank) * key.n * sizeof(Slots);
        return total;
    }
    ~Device() {
        active = nullptr;
        for (auto &entry : keys)
            cuMemFree(entry.second.p);
        if (ownDual)
            cuMemFree(dual);
        for (auto p : {data, slots, scratch, out, columns})
            cuMemFree(p);
        OPENSSL_cleanse(upload, uploadBytes);
        cuMemFreeHost(upload);
        OPENSSL_cleanse(download, downloadBytes);
        cuMemFreeHost(download);
        cuEventDestroy(start);
        cuEventDestroy(stop);
    }
    template <class... T> void run(const char *name, int blocks, T... args) {
        CUfunction fn;
        check(cuModuleGetFunction(&fn, module, name));
        void *params[] = {&args...};
        check(cuLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, stream, params, nullptr));
    }
    bool pending = false;
    void begin() {
        if (!pending)
            check(cuEventRecord(start, stream));
        pending = true;
    }
    void end(void *dst, size_t n) {
        check(cuEventRecord(stop, stream));
        // Fence a short readback and its producer together. Large transfers
        // go straight to the final buffer instead of through a second copy.
        if (n && n <= downloadBytes) {
            check(cuMemcpyDtoHAsync(download, out, n, stream));
            check(cuStreamSynchronize(stream));
            std::memcpy(dst, download, n);
        } else if (n)
            check(cuMemcpyDtoH(dst, out, n));
        else
            check(cuEventSynchronize(stop));
        pending = false;
        used = 0;
        float dt;
        check(cuEventElapsedTime(&dt, start, stop));
        ms += dt;
    }
    Cache install(const Key &key, int n, int rank) {
        auto &cache = keys[key.id];
        if (cache.n < n || cache.rank != rank) {
            if (cache.p)
                check(cuMemFree(cache.p));
            cache = {0, n, rank};
            check(cuMemAlloc(&cache.p, size_t(rank) * n * sizeof(Slots)));
            for (int k = 0; k < rank; k++)
                check(cuMemcpyHtoD(cache.p + size_t(k) * n * sizeof(Slots), &key.cached_slots(0, k),
                                   n * sizeof(Slots)));
        }
        return cache;
    }
    Image commit(const Key &key, const i64 *x, int m, int n, int rank) {
        auto ptr = install(key, n, rank);
        size_t size = size_t(m) * n * 64 * sizeof(i64);
        require(size <= bytes);
        if (m > 1) {
            columnSource = x;
            columnBytes = size;
        }
        auto src = m > 1 ? columns : data;
        if (key.id < 64) {
            // Each prefix is already uploaded for its binding root.
            // Retain the unpadded digits until the lift consumes them.
            if (key.id == 0)
                prefixDigits = 0;
            require(m == 1 && prefixDigits * sizeof(i64) + size <= bytes);
            src = columns + prefixDigits * sizeof(i64);
            prefixDigits += size / sizeof(i64);
        }
        put(src, x, size);
        Image result(m * rank * 64);
        begin();
        run("capForward", ceildiv(m * n, 8), src, slots, m * n);
        int chunks = std::min({256, ceildiv(n, 16), std::max(1, 2048 / (m * rank))});
        require(result.size() * chunks * sizeof(u64) <= bytes);
        run("capMac", m * rank * chunks, slots, ptr.p, chunks > 1 ? scratch : out, n, rank, chunks,
            ptr.n);
        if (chunks > 1)
            run("capSum", ceildiv(int(result.size()), 256), scratch, out, chunks, int(result.size()));
        end(result.data(), result.size() * 8);
        return result;
    }
    array<array<i64, 11>, 3> totals(const auto &prefixes, const u64 *raw, int count, int digits) {
        require(size_t(digits) == prefixDigits && size_t(count) * 24 <= 3 * bytes);
        static_assert(Blind == 23 && Small == 42);
        vector<array<int, 4>> layout(digits / 64);
        for (auto &p : prefixes) {
            for (int i = 0; i < p.len; i += 64)
                layout[(p.start + i) / 64] = {i < p.len - 64 * Blind ? p.offset : -1, i, p.planes, 0};
        }
        int blocks = ceildiv(digits, 256);
        put(dual + 3 * bytes, raw, count * 24);
        put(scratch, layout.data(), layout.size() * sizeof(layout[0]));
        begin();
        run("capWeights", blocks, dual + 3 * bytes, scratch, columns, dual, data, digits);
        run("capTotals", 1, data, out, blocks);
        // The first column commitment reuses columns with a padded pitch.
        // Save the original layout above the dead raw weights for capForward.
        check(cuMemcpyDtoDAsync(dual + 6 * bytes, columns, prefixDigits * sizeof(i64), stream));
        array<array<i64, 11>, 3> sums;
        end(&sums, sizeof(sums));
        return sums;
    }
    // The first form consists of disjoint prefix projections followed
    // by the carry and pad rows. Materialize only the latter on the CPU.
    void prefixes(Vec &form) {
        prefixBase = form.data();
        prefixBytes = form.size() * sizeof(K);
        require(prefixBytes <= bytes);
        check(cuMemsetD8Async(data, 0, prefixBytes, stream));
    }
    void project(int id, int n, const vector<Slots> &alpha, K *dst) {
        int rank = int(alpha.size());
        Key matrix(id, n, rank);
        auto key = install(matrix, n, rank);
        if (prefixBase) {
            size_t off = size_t(dst - prefixBase) * sizeof(K);
            require(off + n * sizeof(Slots) <= prefixBytes);
            put(scratch, alpha.data(), rank * sizeof(Slots));
            begin();
            run("capProject", ceildiv(n, 4), key.p, scratch, data + off, n, rank, key.n);
            return;
        }
        put(data, alpha.data(), rank * sizeof(Slots));
        begin();
        run("capProject", ceildiv(n, 4), key.p, data, out, n, rank, key.n);
        end(dst, n * sizeof(Slots));
    }
    // Lift the p61 equation in five independent projections. Keep the
    // five dual slot tensors until the masked totals have been absorbed.
    array<K, 5> lift(const Digits &w, int rings, const auto &betas,
                     const auto &extras) {
        int groups = ceildiv(rings, 4);
        size_t size = size_t(rings) * sizeof(Slots);
        require(size <= bytes && sizeof(betas) == 165 * 8 && sizeof(extras) == 5 * 192 * 8);
        require(prefixBase && size == (prefixDigits + 3 * 64) * sizeof(i64));
        put(dual + 6 * bytes + prefixDigits * 8, w.data() + prefixDigits, 3 * 64 * 8);
        put(scratch, &betas, sizeof(betas));
        put(scratch + sizeof(betas), &extras, sizeof(extras));
        vector<array<K, 5>> parts(groups);
        begin();
        run("capForward", ceildiv(rings, 8), dual + 6 * bytes, slots, rings);
        run("capDual", ceildiv(rings, 8), dual, scratch, dual + 3 * bytes, int(prefixDigits), rings);
        run("capLiftDot", groups, dual + 3 * bytes, slots, out, rings);
        end(parts.data(), parts.size() * sizeof(parts[0]));
        array<K, 5> values{};
        for (const auto &p : parts)
            for (int j = 0; j < 5; j++)
                values[j] = values[j] + p[j];
        return values;
    }
    void merge(Vec &q, const array<K, 5> &mu, int rings) {
        size_t size = size_t(rings) * sizeof(Slots);
        require(prefixBase == q.data() && size <= prefixBytes);
        prefixBase = nullptr;
        put(scratch, mu.data(), sizeof(mu));
        put(dual + size, q.data() + rings * 8, prefixBytes - size);
        begin();
        // The lift consumed the scalar weights. Reuse that region for
        // the merged form and pass it directly to the first pack.
        run("capMerge", ceildiv(rings, 4), dual + 3 * bytes, scratch, data, dual, rings);
        merged = true;
    }
    CUdeviceptr p{}, q{}, p2{}, q2{};
    bool prepare(const Digits &w, const Vec &weights, int width, int height,
                 int h, int n, int m) {
        if (width < 1024 || size_t(width) * sizeof(K) > bytes) {
            require(!merged);
            return false;
        }
        require(w.size() == size_t(m) * n * 64 && w.size() * sizeof(i64) <= bytes &&
                weights.size() * sizeof(K) <= bytes);
        p = data;
        q = scratch;
        p2 = slots;
        q2 = dual;
        require(columnSource == w.data() && columnBytes == w.size() * sizeof(i64));
        if (!merged)
            put(dual, weights.data(), weights.size() * sizeof(K));
        else
            require(prefixBytes == weights.size() * sizeof(K));
        merged = false;
        begin();
        run("capForward", ceildiv(m * n, 8), columns, slots, m * n);
        run("capPack", ceildiv(width, 256), slots, dual, p, q, width, height, h, n, m,
            int(weights.size() / 8));
        // The first reduction follows on this stream.
        return true;
    }
    void round(int n, K &at, K &lead) {
        int count = std::min(256, ceildiv(n, 64));
        array<array<K, 2>, 256> part;
        begin();
        run("capRound", count, p, q, out, n);
        end(part.data(), count * sizeof(part[0]));
        for (int j = 0; j < count; j++) {
            at = at + part[j][0];
            lead = lead + part[j][1];
        }
    }
    void interpolate(int n, Vec &x, Vec &y, K r, bool eval) {
        begin();
        run("capInterpolate", ceildiv(n, 64), p, q, p2, q2, r, n);
        std::swap(p, p2);
        std::swap(q, q2);
        // The next reduction consumes the interpolated buffers in stream
        // order. Only the row boundary or scalar tail needs a fence.
        if (!eval && n != 1024)
            return;
        end(nullptr, 0);
        if (eval || n == 1024)
            check(cuMemcpyDtoH(x.data(), p, n / 2 * sizeof(K)));
        if (n == 1024)
            check(cuMemcpyDtoH(y.data(), q, n / 2 * sizeof(K)));
    }
    Digits fold(const Digits &w, int n, const vector<array<i8, 64>> &c) {
        require(w.size() * 8 <= bytes && w.size() == 64 * n * c.size());
        require(columnSource == w.data() && columnBytes == w.size() * sizeof(i64));
        put(scratch, c.data(), c.size() * 64);
        Digits z(n * 64);
        begin();
        run("capFold", ceildiv(n, 4), columns, scratch, out, n, int(c.size()));
        end(z.data(), z.size() * 8);
        return z;
    }
};
#endif
