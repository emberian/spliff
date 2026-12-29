#include "private.hpp"

namespace paired {
static void boundary() {
    constexpr size_t limit = 1ULL << 32;
    Grid grid;
    Section t = grid.take(1 << 30, 4);
    require(grid.n == limit && dimension(limit) == 32, "32-variable layout");
    bool caught = false;
    try {
        dimension(limit + 1);
    } catch (const std::runtime_error &) {
        caught = true;
    }
    require(caught, "33-variable layout");
    Transcript tr;
    System rng(tr);
    auto r = rng.random(32);
    Point pt(r);
    // Evaluate the very last four rings with a scalar equality product.
    F last{};
    for (int d = 3; d >= 0; --d) {
        size_t j = limit - (4 - d) * D + 53;
        F value = F::one();
        for (int k = 0; k < 32; ++k)
            value = value * ((j >> k) & 1 ? r[k] : F::one() - r[k]);
        last = last.times(65536) + value;
    }
    require(last == pt.lo[53] * pt.scale(t, t.n / D - 1), "top ring");
    puts("PASS 32-variable boundary and scalar evaluation");
}

static void tensors() {
    Transcript tr;
    System rng(tr);
    auto r = rng.random(19);
    auto eq = build_eq_fp3(r);
    auto eta = randomEta(rng);
    for (int lanes : {1, 8, 16, 64, 128, 1024}) {
        for (int start : {0, D}) {
            System dense(tr);
            Point p(r);
            System fast(tr, &p);
            Section z{H * 2, H * 2, 2};
            Tensor map;
            map.add(start, rng.random(97), rng.random(lanes));
            map.add(D, rng.random(125), rng.random(lanes));
            map.adjoint(dense, z, eta);
            map.adjoint(fast, z, eta);
            Weights buf(z.len());
            dense.fill(z.off, buf);
            F sum{};
            for (size_t i = 0; i < z.len(); ++i)
                sum = sum + eq[z.off + i] * buf[i];
            require(sum == p.value, "tensor adjoint");
        }
    }
    for (int rows : {7, 8}) {
        System dense(tr);
        Matrix a(rows, H / D);
        a.expand(128);
        Values out(width * rows * D);
        vector<u64> bits(width * H / D);
        bits[0] = 1;
        bits[H / D - 1] = 1;
        blockImage(a, bits.data(), out);
        vector<i16> x(H);
        x[0] = x[H - D] = 1;
        auto scalar = image(a, x.data());
        require(std::equal(scalar.begin(), scalar.end(), out.begin()), "packed image");
        auto block = rng.random(3);
        Section c{0, 3 * width * rows * D, 4}, z{0, 3 * H, 2};
        // Overlap the tables intentionally to test accumulation.
        Fold fold(width, tr.draw("test/shared-fold"));
        repeated(dense, z, a, c, fold, block);
        auto big = rng.random(21);
        Point q(big);
        System test(tr, &q);
        repeated(test, z, a, c, fold, block);
        Weights buf(c.len());
        dense.fill(0, buf);
        auto expanded = build_eq_fp3(big);
        F sum{};
        for (size_t i = 0; i < buf.size(); ++i)
            sum = sum + expanded[i] * buf[i];
        require(sum == q.value, "block-summed adjoint");
    }
    puts("PASS tensor, packed rank-7/8 and block adjoints against dense expansions");
}

static void roundtrip(Wire &w) {
    w.pos = 0;
    Cascade c(w, {});
    auto &g = c.level[0];
    auto s = g.take(100000);
    if (w.prove)
        g.set(s, Values(s.n, 3));
    c.seal(0, 0);
    auto x = g.take(65536, 2);
    if (w.prove)
        g.set(x, Values(x.n, 7));
    c.descend(0, [&](System &eq) {
        eq.add(s, 31, F::one());
        eq.add(x, 400, F::one());
        eq.rhs = eq.rhs + F::from(10);
    });
    require(w.consistent && w.pos == w.buf.size(), "six-hop framing");
}
} // namespace paired
int main() {
    using namespace paired;
    boundary();
    tensors();
    Wire w(true), fresh(true);
    roundtrip(w);
    roundtrip(fresh);
    require(w.buf != fresh.buf && w.buf.size() < 105000, "fresh blinding or wire size");
    w.prove = false;
    roundtrip(w);
    w.buf.back() ^= 1;
    bool caught = false;
    try {
        roundtrip(w);
    } catch (const std::runtime_error &) {
        caught = true;
    }
    require(caught, "altered response");
    printf("PASS six-hop opening, fresh coins and rejection, %zu B\n", w.buf.size());
}
