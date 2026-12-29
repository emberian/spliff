// Uniform slot matrices. Index by (key, row, absolute ring) so long
// columns do not repeat. Cache only public polynomials.
struct PublicRows {
    u64 offset, height, rank;
};
static_assert(sizeof(PublicRows) * 128 == 3072 && sizeof(Slots) == 512);
#ifdef VERIFIER_ONLY
extern "C" const PublicRows cap_directory[128];
extern "C" const Slots cap_rows[];
#endif
struct Key {
    using Row = vector<Slots>;
    vector<std::shared_ptr<Row>> rows;
    int id, n;
    static Slots generate(int id, int k, int r) {
        Hash h("spliff/r36/prefix/key/v1");
        h.put(id);
        h.put(k);
        h.put(r);
        Slots a;
        int j = 0;
        for (u64 off = 0; j < 64; off += 512) {
            u64 v[64];
            h.get(v, sizeof(v), off);
            for (auto x : v) {
                x &= (1ull << 36) - 1;
                if (x < Q36) {
                    a[j / 8].c[j % 8] = x;
                    if (++j == 64)
                        break;
                }
            }
        }
        return a;
    }
    Key(int id, int n, int rank = 0) : id(id), n(n) {
        if (!rank)
            return;
        static std::mutex lock;
        static std::map<std::pair<int, int>, std::shared_ptr<Row>> cache;
        std::lock_guard guard(lock);
        for (int k = 0; k < rank; k++) {
            auto &v = cache[{id, k}];
            if (!v || int(v->size()) < n) {
                auto next = std::make_shared<Row>(n);
                par_for(n, [&](int r) { (*next)[r] = generate(id, k, r); });
                v = std::move(next);
            }
            rows.push_back(v);
        }
    }
    const Slots &cached_slots(int r, int k) const { return (*rows[k])[r]; }
    void expand(int k, int r, u64 *out) const {
#ifdef VERIFIER_ONLY
        if (unsigned(id) < 128) {
            auto map = cap_directory[id];
            if (unsigned(r) < map.height && unsigned(k) < map.rank) {
                std::memcpy(out, &cap_rows[map.offset + r * map.rank + k], sizeof(Slots));
                return;
            }
        }
#endif
        auto s = generate(id, k, r);
        std::memcpy(out, s.data(), 64 * sizeof(u64));
    }
};

// Proof-local randomness. Draw all worker seeds on the calling thread.
struct Coins {
    Hash seed{"spliff/r36/prefix/random/v1"};
    u64 seq = 0;
    static inline thread_local Coins *current = nullptr;
    ~Coins() { OPENSSL_cleanse(&seed, sizeof(seed)); }
    struct Scope {
        Coins *prior;
        explicit Scope(Coins *c) : prior(std::exchange(current, c)) {}
        ~Scope() { current = prior; }
    };
};
Seed secret() {
    auto *c = Coins::current;
    require(c != nullptr);
    auto h = c->seed;
    h.put(c->seq++);
    return h.digest();
}
void spark_noise(i64 *v, size_t n, int threes, int twos, const u8 *seed) {
    Seed s;
    std::memcpy(s.data(), seed, s.size());
    CdtGaussianSampler g(s);
    g.fill_gaussian(v, n, threes);
    for (int j = 0; j < twos; ++j)
        for (size_t i = 0; i < n; ++i)
            v[i] = 2 * v[i] + g.sample_base_sigma8();
}
bool spark_accept(const i64 *v, const i64 *delta, size_t n, u64 var, u64 num, u64 den) {
    return CdtGaussianSampler(secret()).accept_shifted(v, delta, n, var, num, den);
}
