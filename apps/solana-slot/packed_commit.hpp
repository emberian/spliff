#pragma once
#ifdef SPLIFF_ENABLE_METAL
namespace slot {
using namespace paired;
inline void packed_commit(const Matrix &key, const SharedBuf<u32> &tile, Data &x, Section dest) {
    int parts = key.n > 16384 ? 256 : 64;
    auto failure = [](id<MTLCommandBuffer> task) -> string {
        [task waitUntilCompleted];
        if (task.status == MTLCommandBufferStatusCompleted)
            return {};
        const char *message = task.error.localizedDescription.UTF8String;
        return message ? message : "Metal";
    };
    auto finish = [&](id<MTLCommandBuffer> task, const char *name) {
        if (auto why = failure(task); !why.empty())
            throw std::runtime_error(string(name) + " failed: " + why);
    };
    const int h = key.h;
    require(key.n % 1024 == 0 && (h == 3 || h == 20) && dest.n == 256 * h * D,
            "packed column key dimensions");
    SharedBuf<Ring> tmp(size_t(parts) * h * 256, true);
    SharedBuf<Poly> out(256 * h, true);
    // One transform feeds all ranks. Bound the active work so the
    // interactive GPU can service other clients between pages.
    int step = key.n > 16384 ? 4 : parts;
    auto name = h == 3 ? "slot_bits3" : "slot_bits20";
    // Every page assigns its own slice of tmp, so a page the GPU watchdog
    // aborted under contention can be dispatched again, one page at a time.
    auto pages = [&](int start, int count) {
        return submit(name, 64, count, {tile.mtl, key.a.mtl, bitTables().mtl, tmp.mtl},
                      {u32(key.n), u32(parts), u32(key.n / parts), u32(start)});
    };
    int aborted = 0;
    for (int start = 0; start < parts; start += step) {
        if (failure(pages(start, step)).empty())
            continue;
        ++aborted;
        for (int page = start; page < start + step; ++page) {
            string why;
            for (int attempt = 0; attempt < 4 && !(why = failure(pages(page, 1))).empty(); ++attempt)
                usleep(50000 << attempt);
            if (!why.empty())
                throw std::runtime_error(string(name) + " failed: " + why);
        }
    }
    if (aborted && getenv("SLOT_PROFILE"))
        fprintf(stderr, "%s redispatched %d of %d batches\n", name, aborted, parts / step);
    finish(submit("matrix_reduce", h * 64, 1, {tmp.mtl, twBuffer().mtl, out.mtl},
                  {u32(parts), u32(h * 256), 0, 0}),"matrix_reduce");
    finish(submit("slot_digits", h * 128, 1, {out.mtl, x.mtl},
                  {u32(h), u32(h), 0, u32(dest.off)}),"slot_digits");
}
// Independent CPU transform of column zero, including all CRT bridge
// rows. Reconstruct the Metal output from its four signed digit planes.
inline void check_column(const Matrix &key, const SharedBuf<u32> &w, const Data &x, Section c) {
    vector<Ring> freq(key.n);
    par_for(key.n, [&](int j) {
        Poly p;
        for (int i = 0; i < 64; ++i)
            p[i] = (w[2 * j + i / 32] >> (i % 32)) & 1;
        freq[j] = fft(p);
    });
    std::atomic<bool> ok = true;
    par_for(key.h, [&](int k) {
        Ring sum{};
        for (int i = 0; i < key.n; ++i)
            mac(sum, key.at(k, i), freq[i]);
        auto a = ifft(sum);
        for (int i = 0; i < D; ++i) {
            i64 z = 0;
            for (int d = limbs - 1; d >= 0; --d)
                z = 65536 * z + x[c.ix(k * D + i) + d * D];
            if (a[i] != fp61_from_signed(z))
                ok = false;
        }
    });
    require(ok, "Metal p61 column parity");
}
inline void evaluate_bits(const SharedBuf<u32> &tile, Data &x, Section dest, const Weights &row) {
    int n = row.size() / D;
    Matrix key(3, n);
    par_for(n, [&](int i) {
        auto q = spectra(row.data() + D * i);
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 32; ++k)
                key.a[j * n + i][k] = q[j][k].bar();
    });
    packed_commit(key, tile, x, dest);
}
} // namespace slot
#endif
