#pragma once
#ifdef SPLIFF_ENABLE_METAL
namespace slot {
using namespace paired;
inline void packed_commit(const Matrix &key, const SharedBuf<u32> &tile, Data &x, Section dest, int offset) {
    require(offset % D == 0 && size_t(offset / D + key.n) * 512 <= tile.n, "bit read offset");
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
    require(key.n % 1024 == 0 && h == 3 && dest.n == 256 * h * D,
            "packed column key dimensions");
    SharedBuf<Ring> tmp(size_t(parts) * h * 256, true);
    SharedBuf<Poly> out(256 * h, true);
    // One transform feeds all ranks. Bound the active work so the
    // interactive GPU can service other clients between pages.
    int step = key.n > 16384 ? 4 : parts;
    auto name = "slot_bits3";
    // Every page assigns its own slice of tmp, so a page the GPU watchdog
    // aborted under contention can be dispatched again, one page at a time.
    auto pages = [&](int start, int count) {
        return submit(name, 64, count, {tile.mtl, key.a.mtl, bitTables().mtl, tmp.mtl},
                      {u32(tile.n / (2 * 256)), u32(parts), u32(key.n / parts), u32(start) | (u32(offset / D) << 8)});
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
inline void evaluate_bits(const SharedBuf<u32> &tile, Data &x, Section dest, const Weights &row, int offset = 0) {
    int n = row.size() / D;
    Matrix key(3, n);
    par_for(n, [&](int i) {
        auto q = spectra(row.data() + D * i);
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 32; ++k)
                key.a[j * n + i][k] = q[j][k].bar();
    });
    packed_commit(key, tile, x, dest, offset);
}
} // namespace slot
#endif
