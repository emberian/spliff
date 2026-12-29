#pragma once
#include "relation.hpp"
#include "cone_writer.hpp"

namespace opt {
using namespace receipt;
inline Kind parse(const string &name) {
    if (name == "auction") return Auction;
    if (name == "flow") return Flow;
    if (name == "ilp" || name == "packing") return Packing;
    throw std::runtime_error("unknown workload");
}

// All witness bits, including the problem input, come first. The public
// fields are tied W rows returned as outputs. Each remaining output is a
// constraint bit fixed by the verifier, never supplied by the prover.
struct Circuit : ConeWriter {
    vector<u64> expected;
    Bytes bytes;
    ConeDesc cone;

    void expect(u32 wire, bool bit) {
        outputs.push_back(wire);
        expected.push_back(bit ? ~0ULL : 0);
    }
    u32 complement(u32 x) { return op({{1, 1}, {x, -1}}); }

    // Compile sum c_i x_i = 0 without truncating the signed coefficients
    // to CONE1's i8. Substitute (1-x) for each negative occurrence and
    // compare every bit, including the last carry, against the offset.
    void equality(const Row &r) {
        array<vector<u32>, 32> columns;
        unsigned target = 0;
        for (auto [i, k] : r) {
            unsigned weight = std::abs(k);
            REQUIRE(std::has_single_bit(weight));
            u32 x = u32(i) == inputs ? 1 : input(i);
            if (k < 0) {
                target += weight;
                if (x == 1) continue;
                x = complement(x);
            }
            columns[std::countr_zero(weight)].push_back(x);
        }
        for (unsigned b = 0; b < columns.size(); ++b) {
            auto &v = columns[b];
            auto pop = [&] { auto x = v.back(); v.pop_back(); return x; };
            while (v.size() > 1) {
                auto x = pop();
                auto y = pop();
                auto [lo, hi] = add(x, y, v.empty() ? 0 : pop());
                v.push_back(lo);
                columns.at(b + 1).push_back(hi);
            }
            bool bit = (target >> b) & 1;
            if (!v.empty()) expect(v.front(), bit);
            else REQUIRE(!bit);
        }
    }

    explicit Circuit(const Dag &d) : ConeWriter(d.n + d.inputs) {
        for (int i = 0; i < d.inputs; ++i) outputs.push_back(input(d.n + i));
        for (auto &r : d.cone) {
            REQUIRE((r.size() == 2 || r.size() == 3) && r[0].scale == 1 && r[1].scale == 1);
            u32 x = input(r[0].src), y = input(r[1].src);
            if (r.size() == 2) {
                expect(add(x, y).second, false); // x+y <= 1
            } else {
                REQUIRE(r[2].scale == -1);
                // x+y-z is Boolean iff x+y+(1-z) is 1 or 2.
                auto [lo, hi] = add(x, y, complement(input(r[2].src)));
                expect(add(lo, hi).first, true);
            }
        }
        for (auto &r : d.linear) equality(r);
        bytes = emit("optimization-" + string(d.name()));
        cone = ConeDesc::from_bytes(bytes).with_pub_inputs(0);
    }

    void constants(u64 *dst) const { std::copy(expected.begin(), expected.end(), dst); }
};

constexpr u32 magic = 0x3154504f; // OPT1
struct Job {
    Dag dag;
    Circuit circuit;
    PublicStatement pub;
    B4Prefix pin;
    explicit Job(Kind k) : dag(k), circuit(dag), pub(statement(circuit.cone)) {}
    int blocks() const { return dag.prefix / 1024; } // 1024 rows x 64 lanes
    size_t image_count() const { return size_t(blocks()) * pub.shape.K * 512 * pub.shape.Rank; }

    Bytes encode() const {
        BitWriter w;
        w.buf.reserve(sizeof(magic) + 1 + size_t(pub.shape.K) * dag.inputs * sizeof(u64)
                      + image_count() * sizeof(u32) + sizeof(Digest));
        w.put_pod(magic);
        w.put_byte(dag.kind);
        for (int col = 0; col < pub.shape.K; ++col)
            w.put_bytes(pub.pub.data() + col * pub.shape.outputs, dag.inputs * sizeof(u64));
        require(pin.images.size() == image_count(), "input commitment size");
        if (blocks()) w.put_bytes(pin.images.data(), image_count() * sizeof(u32));
        return std::move(w.buf);
    }
    void decode(View bytes) {
        BitReader r(bytes.data(), bytes.size());
        u32 tag;
        u8 k;
        require(r.get_pod(tag) && tag == magic && r.get_byte(k) && k == dag.kind, "OPT1 header");
        for (int col = 0; col < pub.shape.K; ++col) {
            auto dst = pub.pub.data() + col * pub.shape.outputs;
            require(r.get_bytes(dst, dag.inputs * sizeof(u64)), "public fields");
            circuit.constants(dst + dag.inputs);
        }
        pin.images.resize(image_count());
        if (blocks()) require(r.get_bytes(pin.images.data(), image_count() * sizeof(u32)), "input pins");
        require(r.at_exact_end(), "trailing data");
    }
};
} // namespace opt
