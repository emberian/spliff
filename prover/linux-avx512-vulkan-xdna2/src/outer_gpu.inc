// Keep the signed column table on the device through the complete
// opening. The child gets a separate image for every padded block.
void allocateOuter(const vector<pcs::KeyMap> &keys, VkDeviceSize &leaves) {
    using namespace pcs;
    int cols = K * shape.blocks();
    int entries = cols * (CW + R + D * 12) + 2 * K * K + 8 * H;
    for (int step = 1; step < last; step++) {
        int h = height[step];
        cols = ceildiv(entries, h);
        alloc(layer[step], VkDeviceSize(cols) * h * 4);
        // The first interpolant has half as many pairs as digits.
        leaves = std::max(leaves, VkDeviceSize(cols) * h / 2);
        entries = cols * (width * imageDigits(step + 1) + D * 3 * digits(step + 1)) +
                  liftLength(step + 1) + (2 * step + 6) * height[step + 1];
    }
    alloc(layer[last], (1u << terms) / std::bit_ceil(unsigned(active)) * responseN * 4);
    leaves = std::max(leaves, VkDeviceSize(1) << terms);
    for (int i = 1; i <= last; i++)
        alloc(keysGPU[i], keys[i].freq.size() * 8);
    alloc(params, 4 << 20);
    alloc(mixColumns, K * sizeof(F));
    alloc(challenges, 8 << 20);
    alloc(poly, 8 << 20);
    alloc(signs, H * sizeof(F));
}
void clearRange(Buffer &dst, size_t off, size_t bytes) {
    CHECK(off + bytes <= dst.bytes);
    for (size_t i = 0; i < bytes; i += fillCap)
        vkCmdFillBuffer(cmd, dst.handle, off + i, std::min<size_t>(fillCap, bytes - i), 0);
}
void padTable(int level, int dst, int len) {
    int h = pcs::height[level], pad = pcs::ceildiv(len, h) * h - len;
    clearRange(layer[level], size_t(dst + len) * 4, size_t(pad) * 4);
}
void decompose(int level, int dst, int n, int planes) {
    auto &out = layer[level];
    int len = n * planes, h = pcs::height[level];
    if (level == pcs::last) {
        // Reserve the random pad, mask and blind suffix after every
        // terminal column. Only the final payload may need zero padding.
        int col = (dst + len) / h, end = len % h;
        if (end)
            clearRange(out, size_t(col * pcs::responseN + end) * 4, (h - end) * 4);
        CHECK(size_t(pcs::ceildiv(dst + len, h)) * pcs::responseN * 4 <= out.bytes);
    } else {
        padTable(level, dst, len);
    }
    CHECK(size_t(n) * 8 <= imageBuf.bytes);
    int bits = level == pcs::last && planes == pcs::imageDigits(level) ? pcs::imageBits(level) : pcs::bits(level);
    run("DIGITS", (n + 255) / 256, 1, 1, {&imageBuf, &out},
        {u32(n), u32(bits), u32(planes), u32(dst)});
}
void qImages(int step, int off, int n, vector<pcs::Image> &cm) {
    using namespace pcs;
    u32 rows = stride(step) / D, len = n * rows * D, count = n * width;
    u32 chunks = std::clamp(8192u / u32(n), 1u, 64u);
    CHECK(size_t(len) * 8 <= a.bytes && size_t(count) * 8 * chunks <= values.bytes);
    CHECK(size_t(count) * 8 <= imageBuf.bytes && (off + size_t(len)) * 4 <= layer[step].bytes);
    run("QFORWARD", rows * D / 128, n, 1, {&layer[step], &a}, {len, 0, 0, u32(off)});
    run("QMAC", 10 * ceildiv(n, 4), chunks, 1, {&a, &keysGPU[step], &values}, {rows, chunks, count});
    run("QINVERSE", count / 128, 1, 1, {&values, &imageBuf}, {count, chunks});
    cm.resize(n);
}
void images(int step, int off, int n, int dst, vector<pcs::Image> &cm) override {
    using namespace pcs;
    begin();
    timer();
    if (!step) {
        CHECK(!off && !dst && n % 256 == 0 && size_t(n) * CW * 4 <= layer[1].bytes);
        run("SWIZZLE", L / 32, 32, batches, {&w, &wt}, {L});
        run(Rank == 7 ? "COMMIT7" : "COMMIT8", 32, 2, batches * 16, {&wt, &b4Key, &b4Lut, &b4Tw, &a}, {L});
        run("B4INV", n, 2 * Rank, 1, {&a, &b4Inv, &layer[1]}, {Rank});
        padTable(1, 0, n * CW);
        if (getenv("CONE_PROFILE")) {
            submit();
            wait();
            fprintf(stderr, "B4 GPU %.3f ms\n", dispatchMs);
        }
        return;
    }
    qImages(step, off, n, cm);
    decompose(step + 1, dst, n * width, imageDigits(step + 1));
    submit(&imageBuf, n * sizeof(Image));
    wait(cm.data(), n * sizeof(Image));
}
void uploadDigits(int step, int off, const pcs::Table &v) override {
    using namespace pcs;
    begin();
    int h = height[step];
    if (step == last) {
        for (int i = 0; i < int(v.size()); i += h) {
            int n = std::min(h, int(v.size()) - i);
            int pos = ((off + i) / h) * responseN;
            push(layer[step], v.data() + i, size_t(n) * 4, size_t(pos) * 4);
            clearRange(layer[step], size_t(pos + n) * 4, size_t(h - n) * 4);
        }
    } else {
        push(layer[step], v.data(), v.size() * 4, size_t(off) * 4);
        padTable(step, off, v.size());
    }
}
vector<pcs::Image> terminal(int off, int n, const pcs::Table &x, int used) override {
    using namespace pcs;
    vector<Image> cm;
    begin();
    for (int j = 0; j < n; j++) {
        int start = std::clamp(used - j * height[last], 0, height[last]);
        push(layer[last], x.data() + j * responseN + start, size_t(responseN - start) * 4,
             size_t((off + j) * responseN + start) * 4);
    }
    timer();
    qImages(last, off * responseN, n, cm);
    submit(&imageBuf, n * sizeof(Image));
    wait(cm.data(), n * sizeof(Image));
    return cm;
}
void terminalValues(pcs::Table &out) override {
    begin();
    submit(&layer[pcs::last], out.size() * 4);
    wait(out.data(), out.size() * 4);
}
void auxiliary(int dst, int ng, const pcs::Table &tail) override {
    auto &x = layer[1];
    int ny = y.bytes / 4;
    begin();
    padTable(1, dst, ny + 2 * ng + tail.size());
    VkBufferCopy region{0, VkDeviceSize(dst) * 4, y.bytes};
    vkCmdCopyBuffer(cmd, y.handle, x.handle, 1, &region);
    push(x, tail.data(), tail.size() * 4, size_t(dst + ny + 2 * ng) * 4);
    timer();
    if (ng)
        run("AUX", ng / 128, 1, 1, {&g, &x}, {u32(ng), K, 0, u32(dst + ny)});
}
void bridge(const vector<F> &wj, const vector<F> &block, const vector<F> &lane, const F *gate,
            const vector<F> &col, bool fast) override {
    binaryOpening = fast;
    u32 len = shape.blocks() * H;
    vector<F> weights(block);
    weights.insert(weights.end(), lane.begin(), lane.end());
    weights.insert(weights.end(), gate, gate + shape.n);
    weights.insert(weights.end(), col.begin(), col.end());
    begin();
    push(params, weights.data(), weights.size() * sizeof(F));
    push(hamlut, wj.data(), wj.size() * sizeof(F));
    if (fast) {
        vector<F> table(K / 8 * 256);
        par(K / 8, [&](int i) {
            auto p = &table[i * 256];
            for (unsigned m = 1; m < 256; m++)
                p[m] = p[m & (m - 1)] + col[i * 8 + std::countr_zero(m)];
        });
        push(values, table.data(), table.size() * sizeof(F));
    }
    timer();
    run("SIGNS", H / 128, 1, 1, {&raw, &hamlut, &signs});
    if (fast)
        run("BITCOL", len / 128, 1, 1, {&w, &values, &b}, {u32(shape.stride()), K});
    run("BRIDGE", len / 256, 1, 1, {&z, &signs, &params, &b, &a},
        {u32(shape.m), len, u32(shape.lanes), fast ? 0u : T});
}
void sideWeights(int dst, const vector<F> &weights, int ng, F expected) override {
    // The second interpolation buffer is scratch for the linear form
    // until the first digit round consumes it. No full-size coefficient table crosses PCIe.
    int B = shape.blocks(), ny = B * K * R, fixed = 3 * K + B + R + 2;
    int tail = weights.size() - fixed, len = ny + 2 * ng + tail;
    begin();
    clearRange(b, 0, size_t(dst + pcs::ceildiv(len, H) * H) * sizeof(F));
    barrier();
    push(params, weights.data(), fixed * sizeof(F));
    push(b, weights.data() + fixed, tail * sizeof(F), size_t(dst + ny + 2 * ng) * sizeof(F));
    timer();
    run("SIDE", (ny + ng) / 128, 1, 1, {&params, &b}, {u32(B), K, u32(ng), u32(dst)});
    array<F, 512> sums;
    run("CHECKSIDE", sums.size(), 1, 1, {&layer[1], &b, &partial}, {u32(len), 0, 0, u32(dst)});
    submit(&partial, sizeof(sums));
    wait(sums.data(), sizeof(sums));
    F total{};
    for (auto f : sums)
        total = total + f;
    require(total == expected, "aux check");
}
Buffer &source(int step) { return step ? layer[step] : (binaryOpening ? w : z); }
void openRows(int step, int cols, int dst, const vector<F> &row) override {
    int count = cols * pcs::D;
    begin();
    push(values, row.data(), row.size() * sizeof(F));
    timer();
    if (!step && binaryOpening) {
        run("ROWTABLE", 256, 1, 1, {&values, &params});
        run("BITROW", count / 128, 1, 1, {&w, &params, &imageBuf});
    } else {
        u32 chunks = std::clamp(262144 / count, 1, 64);
        CHECK(size_t(chunks) * count * sizeof(F) <= b.bytes);
        run("OPENROW", (count + 127) / 128, chunks, 1,
            {&source(step), &values, chunks == 1 ? &imageBuf : &b},
            {u32(row.size()), u32(cols), chunks, u32(step == 1)});
        if (chunks > 1)
            run("MERGEROW", (count + 127) / 128, 1, 1, {&b, &imageBuf}, {u32(count), chunks});
    }
    decompose(step + 1, dst, count * 3, pcs::digits(step + 1));
}
void uploadRings(const vector<pcs::Ring> &c) {
    vector<i32> wide(c.size() * pcs::D);
    for (size_t i = 0; i < c.size(); ++i)
        std::copy_n(c[i].data(), pcs::D, &wide[i * pcs::D]);
    push(challenges, wide.data(), wide.size() * 4);
}
void combine(int step, vector<i64> &out, const vector<pcs::Ring> &c) override {
    u32 h = pcs::height[step];
    begin();
    uploadRings(c);
    timer();
    bool binary = !step && binaryOpening;
    u32 chunks = std::min(128u, u32(c.size()));
    CHECK(size_t(h) * chunks * 8 <= a.bytes);
    if (binary) {
        CHECK(c.size() * 128 * sizeof(u32) <= values.bytes);
        run("BITROT", c.size(), 1, 1, {&challenges, &values});
        run("BITFOLD", H / 1024, chunks, 1, {&w, &values, &a}, {u32(c.size()), chunks});
    } else {
        run("COMBINEZ", h / 128, chunks, 1, {&source(step), &challenges, &a}, {u32(c.size()), h, chunks});
    }
    run("FOLDSUM", h / 128, 1, 1, {&a, &imageBuf}, {chunks, h});
    submit(&imageBuf, h * 8);
    wait(out.data(), h * 8);
}
vector<i64> b4Sum(const vector<i32> &c) override {
    u32 n = K * shape.blocks(), chunks = 1024;
    begin();
    push(poly, c.data(), c.size() * 4);
    timer();
    run("COMBINEZ", CW / 128, chunks, 1, {&layer[1], &poly, &a}, {n, CW, chunks});
    run("FOLDSUM", CW / 128, 1, 1, {&a, &imageBuf}, {chunks, CW});
    vector<i64> out(CW);
    submit(&imageBuf, CW * 8);
    wait(out.data(), CW * 8);
    return out;
}
vector<i64> liftProducts(int step, const vector<i64> &z) override {
    u32 width = pcs::imageWidth(step), chunks = 128, stride = 6 * width;
    CHECK(z.size() == size_t(pcs::height[step]) && size_t(chunks) * stride * 8 <= values.bytes);
    begin();
    push(params, z.data(), z.size() * 8);
    timer();
    run("LIFT", width / 128, chunks, 1, {&coeff[step], &params, &values},
        {u32(z.size() / pcs::D), width, chunks});
    run("FOLDSUM", stride / 128, 1, 1, {&values, &imageBuf}, {chunks, stride});
    vector<i64> out(stride);
    submit(&imageBuf, stride * 8);
    wait(out.data(), stride * 8);
    return out;
}
vector<F> transposeProducts(int step, const vector<F> &w) override {
    vector<F> out(pcs::height[step]);
    begin();
    push(params, w.data(), w.size() * sizeof(F));
    timer();
    run("DUAL", out.size() / 128, 1, 1, {&coeff[step], &params, &imageBuf},
        {u32(out.size()), u32(pcs::imageWidth(step))});
    submit(&imageBuf, out.size() * sizeof(F));
    wait(out.data(), out.size() * sizeof(F));
    return out;
}
void equations(int step, int cols, const pcs::Carry &prev, const vector<F> &weight,
               const vector<F> &yWeight, F scale, const vector<int> &counts, int bankOffset, std::span<const F> bank,
               const vector<F> &reset) override {
    using namespace pcs;
    int h = height[step];
    int n = prev.c.size();
    bool final = step == last;
    u32 rows = final ? active : h, padded = std::bit_ceil(rows), d = pcs::digits(step);
    CHECK(size_t(padded) * cols * (final ? sizeof(Pair) : sizeof(F)) <= a.bytes);
    begin();
    if (step == 1)
        clearRange(b, size_t(prev.ev * h) * sizeof(F), size_t((cols - prev.ev) * h) * sizeof(F));
    else
        clearRange(b, 0, size_t(cols * h) * sizeof(F));
    barrier();
    push(b, reset.data(), reset.size() * sizeof(F), size_t(prev.z * h) * sizeof(F));
    int width = imageWidth(step - 1), nd = imageDigits(step);
    uploadRings(prev.c);
    push(params, weight.data(), width * sizeof(F));
    push(hamlut, yWeight.data(), D * sizeof(F));
    push(hamlut, &scale, sizeof(F), D * sizeof(F));
    push(values, prev.coeff.data(), prev.coeff.size() * sizeof(Eval));
    if (step == 1)
        push(mixColumns, prev.columns.data(), prev.columns.size() * sizeof(F));

    if (final)
        push(poly, bank.data(), bank.size_bytes());
    timer();
    if (final)
        run("BANKQ", (bank.size() + 127) / 128, 1, 1, {&poly, &b}, {u32(bank.size()), u32(bankOffset)});
    Buffer *c = step == 1 ? &poly : &challenges;
    int col = 0, offset = prev.cm;
    for (int count : counts) {
        run("IMGQ", count, width / 128, 1, {c, &params, &b},
            {u32(width), u32(col), u32(nd), u32(offset * h)});
        col += count;
        int extra = final && !offset ? int(bank.size()) * 24 : 0;
        offset += ceildiv(count * width * nd + extra, h);
    }
    CHECK(col == (c == &poly ? K * shape.blocks() : n));
    u32 span = step == 1 ? u32(shape.blocks() * D) : 0;
    run("EVALQ", (n * D + 127) / 128, 1, 1, {&challenges, &hamlut, &values, &b, &mixColumns},
        {u32(n * D), span, d, u32(prev.ev * h)});
    if (final)
        run("PACK", cols * padded / 512, 1, 1, {&layer[step], &b, &a},
            {padded, u32(stride(step)), rows, u32(h)});
    else
        digitLayer = step;
}
// Reduce partial messages on device. Each challenge is still drawn on
// the CPU from the transcript after absorption of this round's message.
vector<Pair> linear(int len, int count, const std::function<F(Round)> &consume) override {
    Buffer *in = &a, *out = &b;
    begin();
    timer();
    int digits = std::exchange(digitLayer, 0);
    while (count > 0 && len > 256) {
        --count;
        u32 next = (len + 1) / 2;
        u32 groups = (next + 511) / 512;
        // Write the last reduction straight to persistent host-visible
        // storage. Publish it to the CPU before deriving this round's point.
        array<Round, 384> sums;
        Buffer *result = groups > sums.size() ? &partial : &readback;
        u32 slices = (groups + 65534) / 65535, gx = (groups + slices - 1) / slices;
        if (digits)
            run("DIGITROUND", gx, slices, 1, {&layer[digits], result, &b}, {next});
        else
            run("REDUCE", gx, slices, 1, {in, result}, {next, u32(len)});
        if (result == &partial) {
            run("AGGREGATE", (groups + 511) / 512, 1, 1, {&partial, &readback}, {groups});
            groups = (groups + 511) / 512;
        }
        CHECK(groups <= sums.size());
        submit(&readback, groups * sizeof(Round));
        wait(sums.data(), groups * sizeof(Round));
        Round msg{};
        for (u32 j = 0; j < groups; j++)
            msg = msg + sums[j];
        auto r = consume(msg);
        begin();
        vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 16, sizeof(F), &r);
        timer();
        u32 blocks = (next + 127) / 128;
        u32 tiles = (blocks + 65534) / 65535;
        if (digits) {
            CHECK(len % 1024 == 0 && size_t(len) * sizeof(F) <= b.bytes);
            run("DIGITINTERP", gx, slices, 1, {&layer[digits], &b, &a},
                {u32(pcs::height[digits] / 2), u32(len / 1024)});
            digits = 0;
        } else {
            run("INTERP", (blocks + tiles - 1) / tiles, tiles, 1, {in, out}, {next, u32(len)});
            std::swap(in, out);
        }
        len = next;
    }
    vector<Pair> end(len);
    submit(in, len * sizeof(Pair));
    wait(end.data(), len * sizeof(Pair));
    // The remaining table fits in 12 KiB. Finish locally, preserving
    // the transcript order and implicit zero partner on an odd tail.
    while (count-- > 0) {
        Round msg{};
        if (end.size() % 2)
            end.push_back({});
        for (size_t i = 0; i < end.size(); i += 2) {
            Pair x = end[i], y = end[i + 1];
            msg = msg + Round{x.prod(), y.prod(), (x - y).prod()};
        }
        F r = consume(msg);
        for (size_t i = 0; i < end.size() / 2; i++)
            end[i] = end[2 * i] + (end[2 * i + 1] - end[2 * i]) * r;
        end.resize(end.size() / 2);
    }
    return end;
}
