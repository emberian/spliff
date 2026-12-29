#pragma once
#include "engine.hpp"

namespace spliff {

// Optional statement extension for clients which already have blinded B4
// images of the leading witness blocks. Images are in (block, column,
// prime, frequency coordinate) order, exactly as in the planar C table.
// The application fixes the prefix length and authenticates the statement.
struct B4Prefix {
    vector<u32> images;
    array<u8, 32> context{};

    bool bind(TranscriptV2 &tr, const WorkloadShape &sh) const {
        const size_t row = 256 * sh.Rank;
        const size_t block = 2 * row * sh.K;
        if (images.empty() || images.size() % block || images.size() / block > size_t(sh.B_blks))
            return false;
        for (size_t j = 0; j < images.size(); ++j)
            if (images[j] >= P_B4[(j / row) % 2]) return false;
        tr.h.put(u32(0x31503442)); // B4P1, before J
        tr.h.put(context);
        bind_blob(tr.h, images.data(), images.size() * sizeof(u32));
        return true;
    }

    // Add <weights, C - images> = 0 to each existing hop-zero scalar
    // equation. The single-cone arm leaves g_node_w unused. Its independent
    // samples are drawn after u_pre and seed fresh weights for every entry.
    template<class Fn>
    void visit(const ScalarBridgeChallenges &sc, Fn fn) const {
        for (int rep = 0; rep < 5; ++rep) {
            Hash h(PC_WIRE_PREFIX "/b4_prefix/v1");
            h.put(rep);
            h.put(sc.g_node_w[rep]);
            array<u64, 1024> buf;
            size_t pos = buf.size();
            u64 seek = 0;
            for (size_t start = 0; start < images.size(); start += 64) {
                array<u64, 64> weights;
                for (auto &w : weights) {
                    do {
                        if (pos == buf.size()) {
                            h.get(buf.data(), sizeof(buf), seek);
                            seek += sizeof(buf);
                            pos = 0;
                        }
                        w = buf[pos++] & ((1ULL << 36) - 1);
                    } while (w >= Q36);
                }
                fn(rep, start, weights);
            }
        }
    }

    void add_rhs(const ScalarBridgeChallenges &sc, array<u64, 5> &rhs,
                 ProverHop0BridgeBuf *bridge = nullptr) const {
        constexpr u64 p85[] = {1, 85, 7225, 614125, 52200625};
        visit(sc, [&](int rep, size_t start, const auto &weights) {
            u128 acc = rhs[rep];
            for (int j = 0; j < 64; ++j) {
                acc += u128(images[start + j]) * weights[j];
                if (bridge) bridge->add_planar(rep, int(start / 64) * 5, j, 5, weights[j], p85);
            }
            rhs[rep] = q36_reduce(acc);
        });
    }

    K0_36 contract(const ScalarBridgeChallenges &sc, int r_col, const vector<K0_36> &eq_c,
                   const vector<K0_36> &eq_r, const array<array<K0_36, 64>, 5> &eq_c64) const {
        K0_36 result{};
        visit(sc, [&](int rep, size_t start, const auto &weights) {
            u128 sums[8]{};
            for (int j = 0; j < 64; ++j)
                for (int d = 0; d < 8; ++d)
                    sums[d] += u128(weights[j]) * eq_c64[rep][j].c[d];
            K0_36 value{}, planes{};
            for (int d = 0; d < 8; ++d) value.c[d] = q36_reduce(sums[d]);
            for (int l = 4; l >= 0; --l) {
                auto [col, row] = map_active_ring(int(start / 64) * 5 + l, r_col);
                planes = planes.scale(85) + eq_c[col] * eq_r[row];
            }
            result = result + planes * value;
        });
        return result;
    }
};

// This callback runs only on the prover. The borrowed views of W and the
// mask are private and expire at return. Neither enters the public file.
using B4PrefixBuilder = std::function<B4Prefix(
    const WorkloadShape &, std::span<const u32> commitments,
    std::span<const u32> packed_witness, std::span<const i32> blinding)>;

} // namespace spliff
