#pragma once

#ifdef SPLIFF_ENABLE_METAL
namespace slot::tucked {
// For the first native reduction the q vector already occupies several
// GiB. Each pair of coefficients can hold its folded (q,x) pair in place.
// Keep independent 2^14-entry tiles until their last variable is folded,
// then finish on the compact tile endpoints.
inline F tiled_rounds(System &sys, const Data &x, Messages &sc) {
    constexpr int page = 16384;
    auto &q = sys.q;
    int n = int(q.size());
    require(n % 2 == 0 && n >= page, "native linear dimensions");
    int blocks = ceildiv(n, page);
    vector<Round> parts(blocks);
    par_for(blocks, [&](int i) {
        Dot lo, hi, top;
        for (int j = i * page; j < std::min(n, (i + 1) * page); j += 2) {
            lo.add(q[j], x[j]);
            hi.add(q[j + 1], x[j + 1]);
            top.add(q[j + 1] - q[j], i64(x[j + 1]) - x[j]);
        }
        parts[i] = {lo.value(), hi.value(), top.value()};
    });
    auto submit = [&] {
        Round p{};
        for (auto &part : parts)
            p = add(p, part);
        return sc.submit(p);
    };
    F r = submit();
    vector<Pair> ends(blocks);
    for (int step = 2; step <= page; step *= 2) {
        par_for(blocks, [&](int i) {
            int start = i * page;
            int len = ceildiv(std::min(page, n - start), step);
            auto src = q.data() + start;
            auto fold = [&](int j) {
                if (j >= len)
                    return Pair{};
                auto p = src + (step == 2 ? 2 : 4) * j;
                if (step == 2) {
                    auto a = x[start + 2 * j], b = x[start + 2 * j + 1];
                    return Pair{p[0] + (p[1] - p[0]) * r, F::from(a) + r.times(i64(b) - a)};
                }
                Pair a{p[0], p[1]}, b{};
                if ((2 * j + 1) * (step / 2) < n - start)
                    b = {p[2], p[3]};
                return a + (b - a) * r;
            };
            if (step == page) {
                ends[i] = fold(0);
                return;
            }
            Round sum{};
            for (int j = 0; j < len; j += 2) {
                auto a = fold(j), b = fold(j + 1);
                sum = add(sum, products(a, b));
                src[2 * j] = a.x;
                src[2 * j + 1] = a.y;
                if (j + 1 < len) {
                    src[2 * j + 2] = b.x;
                    src[2 * j + 3] = b.y;
                }
            }
            parts[i] = sum;
        });
        if (step != page)
            r = submit();
    }
    Weights().swap(q);
    for (int m = blocks; m > 1; m = ceildiv(m, 2)) {
        auto other = [&](int j) { return j + 1 < m ? ends[j + 1] : Pair{}; };
        Round sum{};
        for (int j = 0; j < m; j += 2)
            sum = add(sum, products(ends[j], other(j)));
        r = sc.submit(sum);
        for (int j = 0; j < m; j += 2)
            ends[j / 2] = ends[j] + (other(j) - ends[j]) * r;
    }
    return ends[0].x;
}
} // namespace slot::tucked
#endif
