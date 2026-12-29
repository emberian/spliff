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
    CUdeviceptr data{}, slots{}, scratch{}, out{}, dual{};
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
    Device(CUmodule mod, double &ms) : module(mod), ms(ms) {
        check(cuEventCreate(&start, 0));
        check(cuEventCreate(&stop, 0));
        for (auto p : {&data, &slots, &scratch, &out})
            check(cuMemAlloc(p, bytes));
        check(cuMemAlloc(&dual, 8 * bytes));
        CUdeviceptr tw;
        size_t size;
        check(cuModuleGetGlobal(&tw, &size, module, "qRoots"));
        require(size == sizeof(ring36().w_pow));
        check(cuMemcpyHtoD(tw, ring36().w_pow, size));
        active = this;
    }
    ~Device() {
        active = nullptr;
        for (auto &entry : keys)
            cuMemFree(entry.second.p);
        for (auto p : {data, slots, scratch, out, dual})
            cuMemFree(p);
        cuEventDestroy(start);
        cuEventDestroy(stop);
    }
    template <class... T> void run(const char *name, int blocks, T... args) {
        CUfunction fn;
        check(cuModuleGetFunction(&fn, module, name));
        void *params[] = {&args...};
        check(cuLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, stream, params, nullptr));
    }
    void begin() { check(cuEventRecord(start, stream)); }
    void end(void *dst, size_t n) {
        check(cuEventRecord(stop, stream));
        check(cuEventSynchronize(stop));
        float dt;
        check(cuEventElapsedTime(&dt, start, stop));
        ms += dt;
        if (n)
            check(cuMemcpyDtoH(dst, out, n));
    }
    CUdeviceptr install(const Key &key, int n, int rank) {
        auto &cache = keys[key.id];
        if (cache.n != n || cache.rank != rank) {
            if (cache.p)
                check(cuMemFree(cache.p));
            cache = {0, n, rank};
            check(cuMemAlloc(&cache.p, size_t(rank) * n * sizeof(Slots)));
            for (int k = 0; k < rank; k++)
                check(cuMemcpyHtoD(cache.p + size_t(k) * n * sizeof(Slots), &key.cached_slots(0, k),
                                   n * sizeof(Slots)));
        }
        return cache.p;
    }
    Image commit(const Key &key, const i64 *x, int m, int n, int rank) {
        auto ptr = install(key, n, rank);
        size_t size = size_t(m) * n * 64 * sizeof(i64);
        require(size <= bytes);
        check(cuMemcpyHtoD(data, x, size));
        Image result(m * rank * 64);
        begin();
        run("capForward", ceildiv(m * n, 8), data, slots, m * n);
        run("capMac", m * rank, slots, ptr, out, n, rank);
        end(result.data(), result.size() * 8);
        return result;
    }
    void project(int id, int n, const vector<Slots> &alpha, K *dst) {
        int rank = int(alpha.size());
        Key matrix(id, n, rank);
        auto key = install(matrix, n, rank);
        check(cuMemcpyHtoD(data, alpha.data(), rank * sizeof(Slots)));
        begin();
        run("capProject", ceildiv(n, 4), key, data, out, n, rank);
        end(dst, n * sizeof(Slots));
    }
    // Lift the p61 equation in five independent projections. Keep the
    // five dual slot tensors until the masked totals have been absorbed.
    array<K, 5> lift(const Digits &w, const vector<array<u64, 3>> &weights, int rings, const auto &betas,
                     const auto &extras) {
        int groups = ceildiv(rings, 4);
        size_t size = size_t(rings) * sizeof(Slots);
        require(size <= bytes && sizeof(betas) == 165 * 8 && sizeof(extras) == 5 * 192 * 8);
        check(cuMemcpyHtoD(data, w.data(), size));
        check(cuMemcpyHtoD(dual, weights.data(), weights.size() * 24));
        check(cuMemcpyHtoD(scratch, &betas, sizeof(betas)));
        check(cuMemcpyHtoD(scratch + sizeof(betas), &extras, sizeof(extras)));
        vector<array<K, 5>> parts(groups);
        begin();
        run("capForward", ceildiv(rings, 8), data, slots, rings);
        run("capDual", ceildiv(rings, 8), dual, scratch, dual + 3 * bytes, int(weights.size()), rings);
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
        check(cuMemcpyHtoD(data, q.data(), size));
        check(cuMemcpyHtoD(scratch, mu.data(), sizeof(mu)));
        begin();
        run("capMerge", ceildiv(rings, 4), dual + 3 * bytes, scratch, data, out, rings);
        end(q.data(), size);
    }
    CUdeviceptr p{}, q{}, p2{}, q2{};
    bool round(int n, Vec &x, Vec &y, K &at, K &lead) {
        if (n < 1024 || x.size() * sizeof(K) > bytes)
            return false;
        if (n == int(x.size())) {
            p = data;
            q = slots;
            p2 = scratch;
            q2 = dual;
            check(cuMemcpyHtoD(p, x.data(), n * sizeof(K)));
            check(cuMemcpyHtoD(q, y.data(), n * sizeof(K)));
        }
        int count = std::min(256, ceildiv(n, 64));
        array<array<K, 2>, 256> part;
        begin();
        run("capRound", count, p, q, out, n);
        end(part.data(), count * sizeof(part[0]));
        for (int j = 0; j < count; j++) {
            at = at + part[j][0];
            lead = lead + part[j][1];
        }
        return true;
    }
    void interpolate(int n, Vec &x, Vec &y, K r, bool eval) {
        begin();
        run("capInterpolate", ceildiv(n, 64), p, q, p2, q2, r, n);
        std::swap(p, p2);
        std::swap(q, q2);
        end(nullptr, 0);
        if (eval || n == 1024)
            check(cuMemcpyDtoH(x.data(), p, n / 2 * sizeof(K)));
        if (n == 1024)
            check(cuMemcpyDtoH(y.data(), q, n / 2 * sizeof(K)));
    }
    Digits fold(const Digits &w, int n, const vector<array<i8, 64>> &c) {
        require(w.size() * 8 <= bytes && w.size() == 64 * n * c.size());
        check(cuMemcpyHtoD(data, w.data(), w.size() * 8));
        check(cuMemcpyHtoD(scratch, c.data(), c.size() * 64));
        Digits z(n * 64);
        begin();
        run("capFold", ceildiv(n, 4), data, scratch, out, n, int(c.size()));
        end(z.data(), z.size() * 8);
        return z;
    }
};
#endif
