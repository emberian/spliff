// Per-proof workspace. Only the public key and twiddles survive a proof.
struct Terminal {
    static constexpr int limit = 80;
    ::Shared<i16> digits{limit * height};
    ::Shared<Ring> spectra{limit * stride / D}, row{3 * height / D}, pad{3 * maskRows / D};

    static Buf matrix() {
        auto &a = key();
        return device::keyBuffer({a.a.p, a.a.n});
    }
    void publish(Buf src, u32 start, u32 n, int first, int count, span<const i16> mask, auto &columns) {
        static_assert(rows < 65536 && capacity < 65536);
        ::Shared<i16> padding(count * (rows - capacity));
        for (int i = 0; i < count; ++i) {
            auto p = padding.p + i * (rows - capacity);
            Hash seed("rv64/tucked/blind/v9");
            seed.put(os_urandom_32());
            seed.get(p, (height-capacity) * sizeof(i16));
            std::fill_n(p + height-capacity, maskRows, i16{});
        }
        std::copy(mask.begin(), mask.end(), padding.p + padding.n - mask.size());
        ::Shared<u64> roots(count * rank * D);
        ::Batch b;
        b.run("rv_seal", rank, count, 1, 512, {src, padding, matrix(), device::tw(), digits, spectra, roots},
              {start, n, u32(first) | (u32(capacity)<<16), height | (u32(rows)<<16)});
        b.readback(roots);
        b.wait();
        for (int i = 0; i < count; ++i)
            std::copy_n(roots.p + i * rank * D, rank * D, columns[first+i].root.begin());
    }

    void evaluate(span<const F> r, vector<Values> &e) {
        int m = e.size();
        auto hi = build_eq_fp3(r.subspan(6));
        ::Shared<FR> lo(1);
        lo[0] = paired::spectra(build_eq_fp3(r.first(6)).data());
        ::Shared<F> high(height / D);
        std::copy_n(hi.data(), high.n, high.p);
        ::Shared<u64> values(3 * D * m);
        ::Batch b;
        b.run("rv_rowkey", ceildiv(height/D, 4), 1, 1, 128, {lo, high, row}, {height/D});
        b.run("rv_tuckeval", 3*m, 1, 1, 512, {spectra, row, row, device::tw(), values},
              {u32(m), height/D, maskRows/D});
        b.readback(values);
        b.wait();
        for (int i = 0; i < m; ++i)
            std::copy_n(values.p + i*3*D, 3*D, e[i].begin());
    }
    void evaluateMask(span<const F> mask, int m, Values &maskEval) {
        ::Shared<F> coeff(maskRows);
        std::copy(mask.begin(), mask.end(), coeff.p);
        ::Shared<u64> values(3*D);
        ::Batch b;
        b.run("rv_dual", ceildiv(maskRows/D, 4), 1, 1, 128, {coeff, device::tw(), pad}, {maskRows/D});
        b.run("rv_tuckeval", 3, 1, 1, 512, {spectra, row, pad, device::tw(), values},
              {u32(m), height/D, maskRows/D, u32(m)});
        b.readback(values);
        b.wait();
        std::copy_n(values.p, 3*D, maskEval.begin());
    }

    Digest nonce(Hash h, span<const i64> y) {
        ::Shared<i64> src(stride);
        std::copy(y.begin(), y.end(), src.p);
        ::Shared<u64> values((rank+6)*D);
        ::Batch b;
        b.run("rv_nonce", rank+6, 1, 1, 512, {src, matrix(), row, pad, device::tw(), values},
              {rank, height/D, maskRows/D});
        b.readback(values);
        b.wait();
        h.bytes(values.p, values.size());
        return h.digest();
    }
    void combine(span<i64> dst, span<const Ring> c) {
        ::Shared<Ring> ch(c.size());
        std::copy(c.begin(), c.end(), ch.p);
        ::Shared<i64> result(stride);
        ::Batch b;
        b.run("rv_shift", ceildiv(stride/D, 4), 1, 1, 128, {spectra, ch, device::tw(), result},
              {u32(c.size()), stride/D});
        b.readback(result);
        b.wait();
        std::copy_n(result.p, stride, dst.begin());
    }
};
