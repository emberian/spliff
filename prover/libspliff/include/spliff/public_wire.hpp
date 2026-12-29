#pragma once
#include "heterogeneous_dag.hpp"

namespace spliff {

// ============================================================================
// Canonical Non-Malleable Public Statement Bundle (`SPUB` v3 — [P0-5 FIX]!)
//
// Carries ONLY `PublicStatement` (`pub_in_bits` + `outputs`, e.g.:
//   - SIMON128/128: `pub_in_bits = 0, outputs = 128` -> ONLY 128-bit ciphertexts,
//                   ZERO bits of the 128-bit secret plaintext/key!
//   - SHA-256:      `pub_in_bits = 256, outputs = 256` -> ONLY 256-bit IV + digest,
//                   ZERO bits of the 512-bit secret message preimage!
//   - RV64IM:       `pub_in_bits = 0, outputs = 64` -> ONLY 64-bit destination register!)
// `spliff_verify` NEVER receives `WitnessInputs` and CANNOT replay `trace_cone`!
// ============================================================================
constexpr u32 SPLIFF_PUB_MAGIC = 0x42555053u; // "SPUB"
constexpr u8 SPLIFF_PUB_VERSION = 3;

inline vector<u8> read_binary_file(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open file: " + path.string());
    std::streamsize sz = in.tellg();
    if (sz < 0)
        throw std::runtime_error("Invalid file size: " + path.string());
    in.seekg(0, std::ios::beg);
    vector<u8> buf(static_cast<size_t>(sz));
    if (sz > 0 && (!in.read(reinterpret_cast<char *>(buf.data()), sz) || in.peek() != EOF))
        throw std::runtime_error("Failed reading file: " + path.string());
    return buf;
}

inline void write_binary_file(const std::filesystem::path &path, std::span<const u8> data) {
    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out)
        throw std::runtime_error("Cannot write file: " + path.string());
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out)
        throw std::runtime_error("Failed writing file: " + path.string());
}

inline vector<u8> serialize_single_public_bundle(std::span<const u8> raw_cone_bytes,
                                                 u32 pub_in_bits,
                                                 const PublicStatement &stmt) {
    BitWriter bw;
    bw.put_pod(SPLIFF_PUB_MAGIC);
    bw.put_byte(SPLIFF_PUB_VERSION);
    bw.put_byte(0); // kind = 0 (single circuit)
    bw.put_pod(u16(stmt.shape.K));
    bw.put_pod(u32(stmt.shape.total_instances));
    bw.put_pod(pub_in_bits);
    bw.put_pod(u32(raw_cone_bytes.size()));
    bw.put_bytes(raw_cone_bytes.data(), raw_cone_bytes.size());
    SPLIFF_CHECK(stmt.pub.size() == stmt.shape.pub_u64_count());
    if (!stmt.pub.empty())
        bw.put_bytes(reinterpret_cast<const u8 *>(stmt.pub.data()), stmt.pub.size() * sizeof(u64));
    return bw.buf;
}

inline bool deserialize_single_public_bundle(std::span<const u8> raw, ConeDesc &cone_out,
                                             PublicStatement &stmt_out) {
    BitReader br(raw.data(), raw.size());
    u32 magic = 0;
    u8 ver = 0, kind = 255;
    u16 arity_k = 0;
    u32 total_inst = 0, pub_in_bits = 0, cone_len = 0;
    if (!br.get_pod(magic) || magic != SPLIFF_PUB_MAGIC)
        return false;
    if (!br.get_byte(ver) || ver != SPLIFF_PUB_VERSION)
        return false;
    if (!br.get_byte(kind) || kind != 0)
        return false;
    if (!br.get_pod(arity_k) || !(arity_k == 64 || arity_k == 256 || arity_k == 1024))
        return false;
    if (!br.get_pod(total_inst) || total_inst < u32(arity_k) * 64u ||
        (total_inst % (u32(arity_k) * 64u)) != 0)
        return false;
    if (!br.get_pod(pub_in_bits) || !br.get_pod(cone_len) ||
        cone_len <= 16 || cone_len > (64u << 20))
        return false;
    vector<u8> cone_bytes(cone_len);
    if (!br.get_bytes(cone_bytes.data(), cone_len))
        return false;
    try {
        ConeDesc base_c = ConeDesc::from_bytes(cone_bytes);
        if (pub_in_bits > base_c.inputs)
            return false;
        cone_out = base_c.with_pub_inputs(pub_in_bits);
    } catch (...) {
        return false;
    }
    stmt_out.shape = WorkloadShape(cone_out, int(arity_k), int(total_inst));
    stmt_out.pub.resize(stmt_out.shape.pub_u64_count());
    if (!stmt_out.pub.empty() &&
        !br.get_bytes(reinterpret_cast<u8 *>(stmt_out.pub.data()),
                      stmt_out.pub.size() * sizeof(u64)))
        return false;
    return br.at_exact_end();
}

inline vector<u8> serialize_dag_public_bundle(int arity_k,
                                              std::span<const vector<u8>> raw_cones,
                                              std::span<const DagNodePublic> nodes,
                                              std::span<const DagEdgeTie> edges) {
    SPLIFF_CHECK(raw_cones.size() == nodes.size());
    BitWriter bw;
    bw.put_pod(SPLIFF_PUB_MAGIC);
    bw.put_byte(SPLIFF_PUB_VERSION);
    bw.put_byte(1); // kind = 1 (heterogeneous DAG)
    bw.put_pod(u16(arity_k));
    bw.put_pod(u16(nodes.size()));
    bw.put_pod(u32(edges.size()));
    for (const auto &e : edges)
        bw.put_pod(e);
    for (size_t v = 0; v < nodes.size(); ++v) {
        const auto &nd = nodes[v];
        bw.put_pod(u32(nd.stmt.shape.total_instances));
        bw.put_pod(nd.cone.pub_in_bits);
        bw.put_pod(nd.vk);
        bw.put_pod(u32(raw_cones[v].size()));
        bw.put_bytes(raw_cones[v].data(), raw_cones[v].size());
        SPLIFF_CHECK(nd.stmt.pub.size() == nd.stmt.shape.pub_u64_count());
        if (!nd.stmt.pub.empty())
            bw.put_bytes(reinterpret_cast<const u8 *>(nd.stmt.pub.data()),
                         nd.stmt.pub.size() * sizeof(u64));
    }
    return bw.buf;
}

inline bool deserialize_dag_public_bundle(std::span<const u8> raw, int &arity_k_out,
                                          vector<DagNodePublic> &nodes_out,
                                          vector<DagEdgeTie> &edges_out) {
    BitReader br(raw.data(), raw.size());
    u32 magic = 0;
    u8 ver = 0, kind = 255;
    u16 arity_k = 0, n_nodes = 0;
    u32 n_edges = 0;
    if (!br.get_pod(magic) || magic != SPLIFF_PUB_MAGIC)
        return false;
    if (!br.get_byte(ver) || ver != SPLIFF_PUB_VERSION)
        return false;
    if (!br.get_byte(kind) || kind != 1)
        return false;
    if (!br.get_pod(arity_k) || !(arity_k == 64 || arity_k == 256 || arity_k == 1024))
        return false;
    if (!br.get_pod(n_nodes) || n_nodes == 0 || n_nodes > 16)
        return false;
    if (!br.get_pod(n_edges) || n_edges > (1u << 22))
        return false;
    edges_out.resize(n_edges);
    for (u32 i = 0; i < n_edges; ++i)
        if (!br.get_pod(edges_out[i]))
            return false;

    nodes_out.resize(n_nodes);
    for (u16 v = 0; v < n_nodes; ++v) {
        u32 total_inst = 0, pub_in_bits = 0, cone_len = 0;
        if (!br.get_pod(total_inst) || total_inst < u32(arity_k) * 64u ||
            (total_inst % (u32(arity_k) * 64u)) != 0)
            return false;
        if (!br.get_pod(pub_in_bits))
            return false;
        if (!br.get_pod(nodes_out[v].vk))
            return false;
        if (!br.get_pod(cone_len) || cone_len <= 16 || cone_len > (64u << 20))
            return false;
        vector<u8> cone_bytes(cone_len);
        if (!br.get_bytes(cone_bytes.data(), cone_len))
            return false;
        try {
            ConeDesc base_c = ConeDesc::from_bytes(cone_bytes);
            if (pub_in_bits > base_c.inputs)
                return false;
            nodes_out[v].cone = base_c.with_pub_inputs(pub_in_bits);
        } catch (...) {
            return false;
        }
        if (!(nodes_out[v].vk ==
              VerificationKey::from_cone_desc(nodes_out[v].cone, int(arity_k), int(total_inst))))
            return false;
        nodes_out[v].stmt.shape = WorkloadShape(nodes_out[v].cone, int(arity_k), int(total_inst));
        nodes_out[v].stmt.pub.resize(nodes_out[v].stmt.shape.pub_u64_count());
        if (!nodes_out[v].stmt.pub.empty() &&
            !br.get_bytes(reinterpret_cast<u8 *>(nodes_out[v].stmt.pub.data()),
                          nodes_out[v].stmt.pub.size() * sizeof(u64)))
            return false;
    }
    if (!br.at_exact_end())
        return false;
    arity_k_out = int(arity_k);
    return true;
}

} // namespace spliff
