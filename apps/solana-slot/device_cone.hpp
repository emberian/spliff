#pragma once
// The loader has already verified the topological ordering. Materialize
// each instruction as [count, carry wires, (wire, scale) pairs] in i32.
struct DeviceCone {
    bool self_check = false;
    using Sample = IO<6, 3>;
    SharedBuf<Sample> inputs;
    SharedBuf<i32> code{21 * 1024 + 2048, true};
    SharedBuf<u32> bad{1, true};
    template <size_t N, size_t M, typename Generate>
    bool evaluate(const ConeDesc &d, size_t n, Generate gen, SharedBuf<u32> &w, SharedBuf<u32> &v,
                  size_t pitch, size_t off) {
        static_assert(N <= 6 && M <= 3 && sizeof(Sample) == 9 * 8);
        require(n && d.inputs <= 64 * N && d.outputs <= 64 * M && d.total_wires() <= 2048 &&
                    d.steps.size() <= 1024 && d.n + d.outputs <= 2048,
                "device cone dimensions");
        size_t width = (d.n + 63) / 64;
        require(off + ((n + K - 1) / K) * width <= pitch, "device cone capacity");
        if (inputs.n < n)
            inputs.alloc(n, true);
        for (size_t i = 0; i < n; i++) {
            auto row = gen(i);
            std::copy_n(row.in.data(), N, inputs[i].in.data());
            std::copy_n(row.out.data(), M, inputs[i].out.data());
        }
        i32 *p = code.p;
        for (const auto &st : d.steps) {
            p[0] = st.known_cnt;
            p[1] = st.kind == SolveKind::PureLinear ? 0 : st.w_lo;
            p[2] = st.kind == SolveKind::Skip24 ? st.w_hi : 0;
            for (int i = 0; i < st.known_cnt; i++) {
                p[3 + 2 * i] = st.known_src[i];
                p[4 + 2 * i] = st.known_scale[i];
            }
            p += 21;
        }
        std::copy_n(d.v_rows.data(), d.n, p);
        std::copy_n(d.out_wires.data(), d.outputs, p + d.n);
        u32 params[] = {d.inputs, d.ties, d.n, d.outputs, u32(d.steps.size()), u32(pitch), u32(off)};
        bad[0] = 0;
        kernel("slot_cone", (n + 63) / 64, 64, n, [&](auto enc) {
            [enc setBuffer:inputs.mtl offset:0 atIndex:0];
            [enc setBuffer:code.mtl offset:0 atIndex:1];
            [enc setBuffer:bad.mtl offset:0 atIndex:2];
            [enc setBytes:params length:sizeof(params) atIndex:3];
            [enc setBuffer:w.mtl offset:0 atIndex:4];
            [enc setBuffer:v.mtl offset:0 atIndex:5];
        });
        if (bad[0])
            return false;
        if (!self_check)
            return true;
        // Cross-check one group, including every projected V wire.
        size_t count = std::min(n, size_t(64));
        vector<u64> rw(count * width), rv(count * width);
        if (!::evaluate<N, M>(d, count, gen, rw.data(), rv.data(), width, 0))
            return false;
        for (size_t i = 0; i < count; i++) {
            size_t pos = i * pitch + off;
            if (memcmp((u64 *)w.p + pos, rw.data() + i * width, width * 8) ||
                memcmp((u64 *)v.p + pos, rv.data() + i * width, width * 8))
                return false;
        }
        return true;
    }
};
