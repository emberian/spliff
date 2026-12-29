// Part of Gpu. A level has a single coefficient arena. All additions
// to it are append-only until its opening and signed fold have finished.
void allocateOuter(const vector<pcs::KeyMap> &keys, VkDeviceSize &leaves) {
    using namespace pcs;
    int cols = K * shape.blocks();
    // Images, Bin1, Gram, evaluations, three fold planes and alignment.
    int entries = cols * (width * 4 + R + D * 12) + 2 * K * K + 8 * H;
    for (int step = 1; step < last; ++step) {
        int h = height[step];
        cols = ceildiv(entries, h);
        alloc(layer[step], VkDeviceSize(cols) * h * 4);
        leaves = std::max(leaves, VkDeviceSize(cols) * h);
        // Each child image run occupies at most one extra aligned column.
        entries = cols * (width * 4 + D * 12) + 3 * h + (2 * step + 6) * height[step + 1];
    }
    alloc(layer[last], (1u << terms) / std::bit_ceil(unsigned(active)) * responseN * 4);
    for (int i = 0; i <= last; ++i)
        alloc(keysGPU[i], keys[i].a.size() * 8);
    alloc(params, 4 << 20);
    alloc(mixColumns, K * sizeof(F));
    alloc(challenges, 4 << 20);
    alloc(poly, 4 << 20);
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
    run("DIGITS", (n + 255) / 256, 1, 1, {&imageBuf, &out},
        {u32(n), u32(pcs::bits(level)), u32(planes), u32(dst)});
}
void images(int step, int off, int n, int dst, const i32 *packed) override {
    using namespace pcs;
    begin();
    if (!step) {
        CHECK(!packed);
        timer();
        CHECK(!dst && n % 32 == 0 && size_t(n) * BinaryPlan::products * rank * 8 <= a.bytes);
        CHECK(size_t(n) * width * 16 <= layer[1].bytes);
        run(oneRead ? "ONEREAD" : "BMAC", oneRead ? n / 8 : n / 32 * BinaryPlan::factors, 1, 1,
            {&w, &binaryKey, &a});
        run("IMAGE", n / 32, rank, 1, {&a, &binaryKey, &layer[1]});
        return;
    } else {
        // Split tall signed MACs across independent groups. One reduced
        // residue per group also bounds the signed limb accumulators.
        u32 chunks = std::min(64, height[step] / D);
        CHECK(size_t(n) * chunks * sizeof(Image) <= values.bytes);
        CHECK(size_t(off + n * height[step]) * 4 <= layer[step].bytes);
        timer();
        // Layer 1 is balanced radix 2^16 except for Bin1, whose
        // checked norm bounds each coordinate by 9216.
        static_assert(B_proj_sq < (1u << 30) && H == 65536);
        if (step == 1 && n >= 8)
            run("DENSE", (n + 3) / 4, chunks, 1, {&layer[1], &denseKey, &values, &denseBias},
                {0, chunks, u32(off), u32(n)});
        else
            run("RMAC", (n + 3) / 4, chunks, 1, {&layer[step], &keysGPU[step], &values},
                {u32(height[step] / D), chunks, u32(off), u32(n)});
        run("MERGE", n, 1, 1, {&values, &imageBuf}, {chunks});
    }
    decompose(step + 1, dst, n * width, pcs::digits(step + 1));
}
vector<pcs::Image> terminal(int off, int n, const pcs::Table &x) override {
    using namespace pcs;
    constexpr u32 chunks = 64;
    vector<Image> cm(n);
    begin();
    int start = off ? height[last] : 0;
    for (int j = 0; j < n; ++j)
        push(layer[last], x.data() + j * responseN + start, size_t(responseN - start) * 4,
             size_t((off + j) * responseN + start) * 4);
    timer();
    run("RMAC", (n + 3) / 4, chunks, 1, {&layer[last], &keysGPU[last], &values},
        {responseN / D, chunks, u32(off * responseN), u32(n)});
    run("MERGE", n, 1, 1, {&values, &imageBuf}, {chunks});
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
void bridge(const vector<F> &wj, const vector<F> &block, const vector<F> &lane,
            const F *gate, const vector<F> &col, bool fast) override {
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
        run("ROWTABLE", 512, 1, 1, {&values, &params});
        run("BITROW", count / 128, 1, 1, {&w, &params, &imageBuf});
    } else {
        u32 chunks = std::clamp(262144 / count, 1, 64);
        CHECK(size_t(chunks) * count * sizeof(F) <= b.bytes);
        run("OPENROW", (count + 127) / 128, chunks, 1,
            {&source(step), &values, chunks == 1 ? &imageBuf : &b},
            {u32(row.size()), u32(cols), chunks});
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
void combine(int step, int dst, const vector<pcs::Ring> &c) override {
    int h = pcs::height[step];
    begin();
    uploadRings(c);
    timer();
    bool binary = !step && binaryOpening;
    u32 chunks = binary ? 64 : pcs::ceildiv(c.size(), 32);
    CHECK(size_t(h) * chunks * 4 <= vf.bytes);
    if (binary) {
        CHECK(c.size() * 1024 <= values.bytes);
        run("ROTATE", c.size() * 2, 1, 1, {&challenges, &values});
        run("BITFOLD", H / 1024, chunks, 1, {&w, &values, &vf}, {u32(c.size()), chunks});
    } else {
        run("COMBINEZ", h / 128, chunks, 1, {&source(step), &challenges, &vf},
            {u32(c.size()), u32(h), chunks});
    }
    run("FOLDSUM", h / 128, 1, 1, {&vf, &imageBuf}, {chunks, u32(h)});
    decompose(step + 1, dst, h, step + 1 == pcs::last ? 5 : 3);
}
void equations(int step, int cols, const pcs::Carry &prev, const vector<F> &weight,
               const vector<F> &yWeight, F scale, const vector<int> &counts,
               std::span<const F> bank) override {
    using namespace pcs;
    int h = height[step], prior = height[step - 1];
    int n = prev.c.size();
    bool final = step == last;
    u32 rows = final ? active : h, padded = std::bit_ceil(rows), d = pcs::digits(step);
    CHECK(size_t(padded) * cols * sizeof(Pair) <= a.bytes);
    begin();
    if (step == 1)
        clearRange(b, size_t(prev.ev * h) * sizeof(F), size_t((cols - prev.ev) * h) * sizeof(F));
    else
        clearRange(b, 0, size_t(cols * h) * sizeof(F));
    uploadRings(prev.c);
    push(params, weight.data(), width * sizeof(F));
    push(hamlut, yWeight.data(), D * sizeof(F));
    push(hamlut, &scale, sizeof(F), D * sizeof(F));
    push(values, prev.coeff.data(), prev.coeff.size() * sizeof(Eval));
    if (step == 1)
        push(mixColumns, prev.columns.data(), prev.columns.size() * sizeof(F));
    push(signs, prev.row.data(), prev.row.size() * sizeof(F));
    if (final)
        push(poly, bank.data(), bank.size_bytes());
    timer();
    if (final)
        run("BANKQ", (bank.size() + 127) / 128, 1, 1, {&poly, &b}, {u32(bank.size())});
    Buffer *c = &challenges;
    if (step == 1 && !binaryOpening) {
        run("POLY", K * shape.blocks() * D / 128, 1, 1, {&challenges, &alpha, &poly},
            {u32(K * shape.blocks()), u32(shape.blocks()), T});
        c = &poly;
    }
    int col = 0, offset = prev.cm + int(final);
    for (int count : counts) {
        run("IMGQ", count, 1, 1, {c, &params, &b}, {0, u32(col), d, u32(offset * h)});
        col += count;
        offset += ceildiv(count * width * d, h);
    }
    CHECK(col == (c == &poly ? K * shape.blocks() : n));
    u32 span = step == 1 ? u32(shape.blocks() * D) : 0;
    run("EVALQ", (n * D + 127) / 128, 1, 1, {&challenges, &hamlut, &values, &b, &mixColumns},
        {u32(n * D), span, d, u32(prev.ev * h)});
    run("RESETQ", prior / 128, 1, 1, {&keysGPU[step - 1], &params, &hamlut, &signs, &b},
        {0, 0, final ? 5u : 3u, u32(prev.z * h)});
    if (final)
        run("PACK", cols * padded / 1024, 1, 1, {&layer[step], &b, &a},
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
        array<Round, 64> sums;
        Buffer *result = groups > sums.size() ? &partial : &readback;
        if (digits)
            run("DIGITROUND", groups, 1, 1, {&layer[digits], result, &b}, {next});
        else
            run("REDUCE", groups, 1, 1, {in, result}, {next, u32(len)});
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
            run("DIGITINTERP", len / 1024, 1, 1, {&layer[digits], &b, &a},
                {u32(pcs::height[digits] / 2)});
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
