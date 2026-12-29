#pragma once
// Encode all transaction buffers into one command buffer. The captured
// allocations stay owned by Rust until this command buffer completes.
struct DeviceChecks {
    SharedBuf<u64> lut{H, true};
    SharedBuf<u32> shards{H * 64, true}, requests{H * 32, true}, counts{H * 3, true}, status{8, true};
    SharedBuf<edwards::Cell> cells;
    DeviceChecks() {
        kernel("byte_table", H / 128, 128, H, [&](auto e) { [e setBuffer:lut.mtl offset:0 atIndex:0]; });
        for (u32 i = 0; i < H; ++i)
            require(lut[i] == byte_pair(i), "byte table generation");
    }

    void run(const Job &j, Metrics &m) {
        auto &ctx = metal_ctx();
        if (cells.n < j.points_n * edwards::per)
            cells.alloc(j.points_n * edwards::per, true);
        edwards::check({j.points, j.points_n}, j.fault, cells.p);
        auto cb = [ctx.queue commandBuffer];
        auto clear = [cb blitCommandEncoder];
        [clear fillBuffer:shards.mtl range:NSMakeRange(0, shards.byte_size()) value:0];
        [clear fillBuffer:requests.mtl range:NSMakeRange(0, requests.byte_size()) value:0];
        [clear fillBuffer:status.mtl range:NSMakeRange(0, status.byte_size()) value:0];
        [clear endEncoding];
        auto enc = [cb computeCommandEncoder];
        string_view fault(j.fault);
        u32 mutation = fault == "alu"      ? 1
                       : fault == "shift"  ? 2
                       : fault == "muldiv" ? 4
                       : fault == "rom"    ? 16
                       : fault == "step"   ? 32
                       : fault == "cpi"    ? 128
                                           : 0;
        [enc setBuffer:status.mtl offset:0 atIndex:1];
        [enc setBuffer:lut.mtl offset:0 atIndex:2];
        [enc setBuffer:shards.mtl offset:0 atIndex:3];
        auto launch = [&](id<MTLBuffer> buf, size_t n, size_t off) {
            if (!n)
                return;
            require(buf && n + off < UINT32_MAX, "trace geometry");
            u32 cfg[4]{u32(n), mutation, u32(off), 0};
            [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto batch = [&](const char *name, View Trace::*field) {
            [enc setComputePipelineState:ctx.pipeline(name)];
            size_t off = 0;
            for (size_t i = 0; i < j.traces_n; ++i) {
                auto v = j.traces[i].*field;
                launch(v.buffer(), v.size, off);
                off += v.size;
            }
            return off;
        };
        size_t ops = batch("slot_ops", &Trace::ops);
        require(ops <= UINT32_MAX / 16, "multiplicity range");
        [enc setBuffer:requests.mtl offset:0 atIndex:3];
        batch("slot_requests", &Trace::ops);
        batch("slot_steps", &Trace::fetched);
        batch("slot_memory", &Trace::accesses);
        [enc setComputePipelineState:ctx.pipeline("slot_cpi")];
        if (j.priv_n) {
            auto flags =
                [ctx.dev newBufferWithBytes:j.privs length:j.priv_n options:MTLResourceStorageModeShared];
            launch(flags, j.priv_n, 0);
        }
        auto table = [&](const char *name, const auto *p, size_t n) {
            if (n == 0)
                return;
            [enc setComputePipelineState:ctx.pipeline(name)];
            auto buf =
                [ctx.dev newBufferWithBytes:p length:n * sizeof(*p) options:MTLResourceStorageModeShared];
            launch(buf, n, 0);
        };
        table("slot_sha", j.sha, j.sha_n);
        table("slot_lt", j.lt, j.lt_n);
        table("slot_shred", j.paths, j.paths_n);
        table("slot_b3", j.b3, j.b3_n);
        [enc setComputePipelineState:ctx.pipeline("slot_ed")];
        launch(cells.mtl, j.points_n * edwards::per, 0);
        [enc setComputePipelineState:ctx.pipeline("slot_counts")];
        [enc setBuffer:shards.mtl offset:0 atIndex:0];
        [enc setBuffer:counts.mtl offset:0 atIndex:1];
        [enc setBuffer:requests.mtl offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, "Metal trace command failed");
        constexpr const char *errors[]{
            "ALU cone",         "shift cone",      "MulDiv limb cone",    "endian permutation",
            "ROM decode cone",  "step meter cone", "memory address cone", "CPI privilege cone",
            "SHA-256 cone",     "BLAKE3 G cone",   "LtHash cone",         "shred sibling routing",
            "Edwards limb cone"};
        for (unsigned i = 0; i < std::size(errors); i++)
            require(!(status[0] & (1u << i)), errors[i]);
        m.counts = {status[1], status[2], status[3], status[4]};
        for (int i = 0; i < H; ++i) {
            m.lookups += counts[3 * i + 2];
            m.distinct += counts[3 * i + 2] != 0;
        }
        if (fault == "byte_count")
            counts[2] ^= 1;
    }
};
