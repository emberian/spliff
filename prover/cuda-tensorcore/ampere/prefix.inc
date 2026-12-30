struct Prefix {
    int id, start, len, planes, offset;
    Image root;
};
struct Bridge {
    int digits, rings;
    const vector<Prefix> &prefixes;
    const u64 *target;
    using Weight = array<u64, 3>;
    std::unique_ptr<Weight[]> storage;
    std::span<Weight> weights;
    const u64 *raw;
    Digits witness;
    void initialize(const Wire &io, Digits &data, int size) {
        require(digits > 0 && digits % 64 == 0 && digits <= 2000000);
        for (const auto &p : prefixes)
            require(p.offset + (p.len - Blind * 64) / p.planes <= size);
        if (!io.prove)
            return;
        require(int(data.size()) == digits);
        witness = std::move(data);
#ifdef CAP_DEVICE
        if (!Device::active)
#endif
            expand(raw);
    }
    void expand(const u64 *w) {
        storage = std::make_unique_for_overwrite<Weight[]>(digits);
        weights = {storage.get(), size_t(digits)};
        for (const auto &p : prefixes) {
            std::fill_n(weights.data() + p.start + p.len - Blind * 64, Blind * 64, Weight{});
            int n = (p.len - Blind * 64) / p.planes;
            par_for(ceildiv(n, 512), [&](int block) {
                for (int j = block * 512; j < std::min(n, (block + 1) * 512); j++) {
                    for (int c = 0; c < 3; c++) {
                        u64 a = w[3 * (p.offset + j) + c];
                        for (int l = 0; l < p.planes; l++) {
                            weights[p.start + j * p.planes + l][c] = a;
                            u128 t = u128(a) * 85;
                            a = (u64(t) & P) + u64(t >> 61);
                            if (a >= P)
                                a -= P;
                        }
                    }
                }
            });
        }
    }
    Bridge(const Wire &io, Digits &data, const vector<Prefix> &list, const u64 *w, const u64 *v,
           int size)
        : digits(list.back().start + list.back().len), rings(digits / 64 + Aux + Pad), prefixes(list),
          target(v), raw(w) {
        initialize(io, data, size);
        if (!io.prove)
            return;
