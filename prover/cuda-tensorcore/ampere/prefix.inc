struct Prefix {
    int id, start, len, planes, offset;
    Image root;
};
struct Bridge {
    int digits, rings;
    const vector<Prefix> &prefixes;
    const u64 *target;
    vector<array<u64, 3>> weights;
    Digits witness;
    Bridge(const Wire &io, const Digits &data, const vector<Prefix> &list, const u64 *w, const u64 *v,
           int size)
        : digits(list.back().start + list.back().len), rings(digits / 64 + Aux + Pad), prefixes(list),
          target(v), weights(digits) {
        require(digits > 0 && digits % 64 == 0 && digits <= 2000000);
        for (const auto &p : list) {
            int n = (p.len - Blind * 64) / p.planes;
            require(p.offset + n <= size);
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
        if (!io.prove)
            return;
        require(int(data.size()) == digits);
        const i64 *x = data.data();
