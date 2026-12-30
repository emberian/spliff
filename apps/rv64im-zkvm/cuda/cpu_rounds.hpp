#pragma once
// Same contraction as the CUDA linear rounds. At a fixed weight row,
// all three coefficients of the round are linear in the digit column.
// Splitting off the repeated C and Y arrays avoids a full Pair per
// signed digit (over 39 GB at 196 blocks with the PM60 field).
inline F hostRepeated(Wire &w, Messages &sc, size_t n, const i16 *digits, const System &eq) {
    size_t blocks = eq.blockWeights.size(), first = eq.firstStride, second = eq.secondStride;
    size_t end = first + second, length = n - eq.omitted();
    constexpr size_t tile = 2048;
    require(first % tile == 0 && second % tile == 0 && length % tile == 0 &&
            end * blocks <= n && n % D == 0, "host block reduction shape");
    vector<Pair> pairs(length);
    int chunks = int(length / tile);
    par_for(chunks, [&](int chunk) {
        size_t start = chunk * tile, stride = start < first ? first : second;
        size_t off = start;
        if (start >= first)
            off += (blocks - 1) * (start < end ? first : end);
        array<F, tile> weights;
        eq.fill(off, weights);
        for (size_t i = 0; i < tile; ++i) {
            if (start >= end) {
                pairs[start+i] = {weights[i], F::from(digits[off+i])};
            } else {
                Dot x;
                for (size_t b = 0; b < blocks; ++b)
                    x.add(eq.blockWeights[b], digits[off+i+b*stride]);
                pairs[start+i] = {weights[i], x.value()};
            }
        }
    });
    vector<Round> parts(chunks);
    for (int step = 1; step < D; step *= 2) {
        par_for(chunks, [&](int chunk) {
            Round msg{};
            auto p = pairs.data() + chunk * tile;
            for (size_t j = 0; j < tile; j += 2 * step) {
                auto interp = [&](size_t k) {
                    if (step == 1)
                        return p[k];
                    return p[k] + (p[k+step/2] - p[k]) * sc.r.back();
                };
                auto a = interp(j), b = interp(j+step);
                p[j] = a;
                p[j+step] = b;
                msg = add(msg, products(a, b));
            }
            parts[chunk] = msg;
        });
        Round msg{};
        for (auto &v : parts)
            msg = add(msg, v);
        if (step == 1) {
            auto actual = msg.at0 + msg.at1;
            w.consistent &= sc.claim == actual;
            sc.claim = actual;
            w.field(sc.claim);
            sc.tr.h.put(sc.claim);
        }
        sendRound(w, sc, msg);
    }
    auto low = build_eq_fp3(sc.r);
    Pair result;
    openRounds(w, sc, n / D, false, [&](size_t offset, span<Pair> out) {
        par_for(int(out.size()), [&](int i) {
            size_t at = (offset+i)*D;
            bool image = at < end * blocks;
            size_t stride = at < first*blocks ? first : second;
            size_t local = at < first*blocks ? at : at - first*blocks;
            size_t j = image ? (at < first*blocks ? 0 : first) + local % stride : at - eq.omitted();
            auto &a = pairs[j], &b = pairs[j + D/2];
            auto p = a + (b-a) * sc.r[5];
            if (image) {
                Dot y;
                for (int k = 0; k < D; ++k)
                    y.add(low[k], digits[at+k]);
                p = {p.x * eq.blockWeights[local/stride], y.value()};
            }
            out[i] = p;
        });
    }, &result);
    require(result.prod() + sc.mask.eval_at_point(sc.r) == sc.claim, "host block opening terminal");
    return result.x;
}
