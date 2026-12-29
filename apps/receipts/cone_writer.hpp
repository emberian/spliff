#pragma once
#include "receipt.hpp"

namespace receipt {
// A CONE1 emitter. Keep virtual IDs separate until the final carry count
// fixes the offset of the operation table. Parsing and solving belong to
// ConeDesc, including its range and topological checks.
struct ConeWriter {
    static constexpr u32 temp = 1u << 24;
    u32 inputs;
    vector<u32> rows, outputs;
    vector<ConeOp> ops;

    explicit ConeWriter(u32 n) : inputs(n), rows(n) {
        for (u32 j = 0; j < n; ++j) rows[j] = input(j);
    }
    u32 input(u32 j) const { return 2 + inputs + j; } // leading tied W rows
    u32 op(std::initializer_list<std::pair<u32, i8>> terms) {
        auto &a = ops.emplace_back();
        for (auto [id, scale] : terms) {
            a.src[a.count] = id;
            a.scale[a.count++] = scale;
        }
        return temp + u32(ops.size() - 1);
    }
    std::pair<u32, u32> add(u32 a, u32 b, u32 c = 0) {
        u32 carry = input(u32(rows.size()));
        u32 lo = c ? op({{a,1},{b,1},{c,1},{carry,-2}}) : op({{a,1},{b,1},{carry,-2}});
        rows.push_back(lo);
        return {lo, carry};
    }
    Bytes emit(const string &key) const {
        BitWriter w;
        auto header = "CONE1 " + key + "\n";
        w.put_bytes(header.data(), header.size());
        w.put_pod(u32(rows.size()));
        w.put_pod(inputs);
        w.put_pod(u32(outputs.size()));
        w.put_pod(inputs);
        w.put_pod(u32(ops.size()));
        auto wire = [&](u32 id) {
            w.put_pod(id < temp ? id : input(u32(rows.size())) + (id - temp));
        };
        for (auto id : rows) wire(id);
        for (auto id : outputs) wire(id);
        for (auto &a : ops) {
            w.put_byte(a.count);
            for (int j = 0; j < a.count; ++j) {
                wire(a.src[j]);
                w.put_byte(u8(a.scale[j]));
            }
        }
        return std::move(w.buf);
    }
};

inline B4Prefix extract_prefix(const WorkloadShape &s, std::span<const u32> c, int blocks) {
    B4Prefix result;
    int cw = 512 * s.Rank;
    require(blocks <= s.B_blks, "prefix shape");
    result.images.reserve(size_t(blocks) * s.K * cw);
    for (int b = 0; b < blocks; ++b)
        for (int col = 0; col < s.K; ++col) {
            auto block = c.subspan(size_t(col * s.B_blks + b) * cw, cw);
            result.images.insert(result.images.end(), block.begin(), block.end());
        }
    return result;
}
} // namespace receipt
