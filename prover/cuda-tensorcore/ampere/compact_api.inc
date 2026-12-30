// Seal before returning to the caller. Independent prefix keys preserve
// message order across projection, sumcheck and reset challenges.
struct Opening {
    Coins coins;
    vector<Prefix> list;
    Digits data;
    static constexpr int rootBytes = Root * 64 * 36 / 8;
    template <class T> void append(bool prove, const T *x, int n, int offset, int planes, u8 *encoded,
                                   u64 grid = 0, int height = 1, int pitch = 1) {
        require(n > 0 && n % 64 == 0 && list.size() < 64 && (planes == 2 || planes == 3));
        int start = list.empty() ? 0 : list.back().start + list.back().len;
        int len = n * planes + 64 * Blind;
        require(start + len <= 2000000);
        auto &p =
            list.emplace_back(Prefix{int(list.size()), start, len, planes, offset, Image(Root * 64)});
        if (prove) {
            Coins::Scope scope(&coins);
            // Reserve the common layout once, with room for the lift tail.
            if (list.size() == 1)
                data.reserve(1 << 20);
            data.resize(start + len);
            auto dst = data.data() + start;
            require(!grid || (planes == 3 ? sizeof(T) == 2 : sizeof(T) == 4));
            if (!grid) par_for(ceildiv(n, 512), [&](int block) {
                for (int j = block * 512; j < std::min(n, (block + 1) * 512); j++) {
                    i64 a = x[j];
                    for (int k = 0; k < planes; k++) {
                        i64 d = ((a % 85 + 127) % 85) - 42;
                        dst[planes * j + k] = d;
                        a = (a - d) / 85;
                    }
                    invariant(!a);
                }
            });
            randomize(dst + n * planes, 64 * Blind);
#ifdef CAP_DEVICE
            if (grid) {
                require(Device::active);
                p.root = Device::active->commit(Key(p.id, len / 64, Root), dst, 1, len / 64,
                                                Root, grid, planes, height, pitch);
            } else
#endif
            {
                require(!grid);
                p.root = commit(p.id, dst, 1, len / 64, Root, false);
            }
            BitWriter out;
            out.put_u36_vec(p.root.data(), p.root.size());
            invariant(out.buf.size() == rootBytes);
            std::memcpy(encoded, out.buf.data(), rootBytes);
        } else {
            BitReader in(encoded, rootBytes);
            require(in.get_u36_vec(p.root.data(), p.root.size()) && in.at_exact_end());
        }
    }
    template <class F>
    int finish(bool prove, Seed seed, const vector<F> &q, const F &target, vector<u8> &buf,
               size_t &pos) {
        static_assert(sizeof(F) == 3 * sizeof(u64));
        require(!list.empty() && pos <= buf.size());
        Coins::Scope scope(prove ? &coins : nullptr);
        Wire io(prove, true, seed.data(), prove ? nullptr : buf.data() + pos, buf.size() - pos);
        for (const auto &p : list) {
            io.tr.put(p.id);
            io.tr.put(p.len);
            io.tr.put(p.planes);
            io.tr.put(p.offset);
        }
        if (std::getenv("CONE_PROFILE"))
            for (const auto &p : list)
                fprintf(stderr, "cap=prefix id=%d rings=%d\n", p.id, p.len / 64);
        Bridge bridge(io, data, list, reinterpret_cast<const u64 *>(q.data()),
                      reinterpret_cast<const u64 *>(&target), int(q.size()));
        io.profile("bridge");
        cascade(io, bridge);
        if (prove) {
            require(pos == buf.size());
            buf.insert(buf.end(), io.out.buf.begin(), io.out.buf.end());
        } else
            require(io.in.at_exact_end());
        pos = buf.size();
        return io.attempts;
    }
};
