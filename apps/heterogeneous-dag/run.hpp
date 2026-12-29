#pragma once
#include "receipt.hpp"

namespace dag {
using namespace receipt;
extern "C" const u8 fee_rollback[], fee_rollback_end[], votor_quorum[], votor_quorum_end[],
                    bls384_canon[], bls384_canon_end[], sbpf_alu64[], sbpf_alu64_end[],
                    sbpf_shift64[], sbpf_shift64_end[], simon128[], simon128_end[],
                    rv64im[], rv64im_end[];
constexpr int K = 64, lanes = 64;
constexpr u32 magic = 0x31474144; // DAG1
enum Node { Alu, Shift, Fee, Vote, Canon, Simon, Rv };
struct Route { Node src, dst; u32 offset, width; };

struct Graph {
    bool wide;
    vector<DagNodePublic> nodes;
    vector<Route> routes;
    vector<DagEdgeTie> edges;

    u32 index(Node n) const { return wide ? u32(n) : u32(n - Fee); }
    DagNodePublic &operator[](Node n) { return nodes.at(index(n)); }

    explicit Graph(bool wide) : wide(wide) {
        nodes.reserve(wide ? 7 : 3);
        auto add = [&](Node n, const u8 *begin, const u8 *end, int pub) {
            require(index(n) == nodes.size(), "node order");
            auto &node = nodes.emplace_back();
            node.cone = ConeDesc::from_bytes(View(begin, end)).with_pub_inputs(pub);
            node.stmt = statement(node.cone, K, lanes);
            node.vk = VerificationKey::from_cone_desc(node.cone, K, K * lanes);
        };
        if (wide) {
            add(Alu, sbpf_alu64, sbpf_alu64_end, 0);
            add(Shift, sbpf_shift64, sbpf_shift64_end, 64);
            routes = {{Alu, Shift, 0, 64}, {Shift, Fee, 0, 64}};
        }
        add(Fee, fee_rollback, fee_rollback_end, wide ? 64 : 0);
        add(Vote, votor_quorum, votor_quorum_end, 4);
        add(Canon, bls384_canon, bls384_canon_end, 129);
        routes.insert(routes.end(), {{Fee, Vote, 0, 4}, {Vote, Canon, 0, 129}});
        if (wide) {
            add(Simon, simon128, simon128_end, 128);
            add(Rv, rv64im, rv64im_end, 192);
            routes.insert(routes.end(), {{Vote, Simon, 0, 128}, {Simon, Rv, 0, 128},
                                         {Shift, Rv, 128, 64}});
        }
        // Both sides derive every endpoint. No prover-selected topology.
        size_t bits = 0;
        for (auto r : routes) {
            require(index(r.src) < index(r.dst) && r.width <= (*this)[r.src].cone.outputs &&
                    r.offset + r.width <= (*this)[r.dst].cone.pub_in_bits, "edge shape");
            bits += r.width;
        }
        // Preserve the wire order [route][column][lane][bit]. Each
        // column owns a disjoint interval in each route's edge table.
        edges.resize(K * lanes * bits);
        par_for(K, [&](u32 col) {
            size_t base = 0;
            for (auto r : routes) {
                auto edge = edges.data() + base + col * lanes * r.width;
                u32 src = index(r.src), dst = index(r.dst);
                for (u32 lane = 0; lane < lanes; ++lane)
                    for (u32 j = 0; j < r.width; ++j)
                        *edge++ = {src, col, lane, j, dst, col, lane, r.offset + j};
                base += K * lanes * r.width;
            }
        });
    }
    Bytes encode(const Digest &root) const {
        BitWriter w;
        size_t bytes = sizeof(magic) + 1 + sizeof(root);
        for (const auto &n : nodes) bytes += n.stmt.pub.size() * sizeof(u64);
        w.buf.reserve(bytes + sizeof(Digest)); // receipt::save appends the pair ID
        w.put_pod(magic);
        w.put_byte(wide);
        w.put_pod(root); // The prover already hashed every edge.
        for (auto &n : nodes) write_planes(w, n.stmt);
        return std::move(w.buf);
    }
    static Graph decode(View bytes) {
        BitReader r(bytes.data(), bytes.size());
        Digest root;
        u32 tag;
        u8 profile{};
        require(r.get_pod(tag) && tag == magic && r.get_byte(profile) && profile < 2, "DAG header");
        Graph g(profile);
        require(r.get_pod(root) && root == compute_dag_vk_root(g.nodes, g.edges, K), "DAG schema");
        for (auto &n : g.nodes) read_planes(r, n.stmt);
        require(r.at_exact_end(), "trailing statement bytes");
        return g;
    }
};
} // namespace dag
