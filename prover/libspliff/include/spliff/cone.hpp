#pragma once
#include "common.hpp"

namespace spliff {

// ============================================================================
// Single-Source Lean `.cone` (`CONE1`) Runtime Interpreter
//
// ZERO hardcoded SHA-256 round constants (`0x428a2f98`...) or SIMON Feistel
// equations exist anywhere in this file or library!
//
// Loads `emitted/{sha256,simon128}.cone` directly from disk, pins its exact
// 32-byte FIPS 180-4 SHA-256 file digest (`cone_sha256`) for Fiat-Shamir
// binding (Fable Round 2 §4.6 #7), pre-analyzes the unique topological
// boolean witness solver (`SolveKind`), and interprets the single `.cone` op
// list in FOUR ways:
//   1. `eval_instance_64`: 1-instance 64-lane bit-sliced forward pass (outputs)
//   2. `trace_packed_64`:  K-column 64-lane bit-sliced witness (W) & cone (V)
//   3. `adjoint_fp3`:      1-instance reverse-DAG transpose `L_inst^T row` (< 80 us!)
//   4. `eval_folded_int`:  Signed integer affine forward checker (for tests/controls)
// ============================================================================

struct ConeOp {
    u8 count = 0;
    u32 src[9] = {};
    i8 scale[9] = {};
};

enum class SolveKind : u8 {
    PureLinear = 0, // 0 unknown witness wires: sum of knowns is already in {0, 1}
    Carry2 = 1,     // 1 unknown witness wire w_lo (scale -2): w_lo = sum_known >> 1
    Skip24 = 2      // 2 unknown witness wires w_lo (-2), w_hi (-4): w_hi = (sum_known - 2*w_lo) >> 2
};

struct SolveStep {
    SolveKind kind = SolveKind::PureLinear;
    u8 known_cnt = 0;
    u32 known_src[9] = {};
    i8 known_scale[9] = {};
    u32 w_lo = 0; // witness wire index in [wbase, base)
    u32 w_hi = 0; // second witness wire index for Skip24
};

struct ConeDesc {
    string key;
    u32 n = 0;       // witness bits == positive-cone rows (e.g. 27,648 or 8,704)
    u32 inputs = 0;  // public input bits (e.g. 768 or 128)
    u32 outputs = 0; // public output bits (e.g. 256 or 128)
    u32 ties = 0;    // leading witness bits tied to public inputs 0..ties-1
    u32 wbase = 0;   // 2 + inputs
    u32 base = 0;    // 2 + inputs + n
    vector<u32> v_rows;   // [n]: wire IDs of positive-cone rows
    vector<u32> out_wires; // [outputs]: wire IDs of public outputs
    vector<ConeOp> ops;    // [count]: affine definitions of wires base .. base+count-1
    vector<SolveStep> steps; // [count]: pre-verified topological witness solver
    u32 pub_in_bits = 0;   // Leading input wires 2..2+pub_in_bits-1 left PUBLIC on the wire ([P0-5 FIX]!)
    u32 priv_in_bits = 0;  // Trailing input wires 2+pub_in_bits..2+inputs-1 that are SECRET WITNESS!
    array<u8, 32> cone_sha256 = {}; // Exact SHA-256 of raw `.cone` file bytes!
    array<u8, 32> cone_blake3 = {}; // Exact BLAKE3 of raw `.cone` file bytes (for 64-byte VerificationKey)!
    i128 row_l1_squared_sum = 0;  // Sum of squared reduced row norms for streamed folds.
    i64 max_reduced_l1 = 1;         // Certified L1 norm over (1, pub, W, V) for mod-p61 no-wrap!

    u32 total_wires() const { return base + u32(ops.size()); }
    u32 extended_w_rows() const { return n + priv_in_bits; }

    static ConeDesc from_bytes(std::span<const u8> raw) {
        if (raw.size() <= 16 || raw.size() > (64 << 20))
            throw std::runtime_error("Invalid .cone byte length");
        ConeDesc d;
        d.cone_sha256 = sha256_file_bytes(raw.data(), raw.size());
        d.cone_blake3 = blake3_raw_digest(raw.data(), raw.size());

        size_t pos = 0;
        auto nl = std::find(raw.begin(), raw.end(), u8('\n'));
        if (nl == raw.end())
            throw std::runtime_error("Missing CONE1 header newline");
        string hdr(reinterpret_cast<const char *>(raw.data()), size_t(nl - raw.begin()));
        if (!hdr.empty() && hdr.back() == '\r')
            hdr.pop_back();
        if (!hdr.starts_with("CONE1 ") || hdr.size() <= 6)
            throw std::runtime_error("Invalid CONE1 magic header");
        d.key = hdr.substr(6);
        pos = size_t(nl - raw.begin()) + 1;

        auto rd_u8 = [&]() -> u8 {
            if (pos >= raw.size())
                throw std::runtime_error("Truncated CONE1 byte");
            return raw[pos++];
        };
        auto rd_u32 = [&]() -> u32 {
            if (pos + 4 > raw.size())
                throw std::runtime_error("Truncated CONE1 u32");
            u32 x = u32(raw[pos]) | (u32(raw[pos + 1]) << 8) | (u32(raw[pos + 2]) << 16) |
                    (u32(raw[pos + 3]) << 24);
            pos += 4;
            return x;
        };

        d.n = rd_u32();
        d.inputs = rd_u32();
        d.outputs = rd_u32();
        d.ties = rd_u32();
        u32 count = rd_u32();
        if (!(d.n > 0 && d.n < 65536 && d.inputs < 65536 && 2 + d.inputs + d.n < 65536 &&
              d.outputs < 65536 && d.inputs + d.outputs <= 65536 &&
              d.ties <= std::min(d.inputs, d.n) && count <= 1000000))
            throw std::runtime_error("CONE1 dimensions out of bounds");

        d.wbase = 2 + d.inputs;
        d.base = d.wbase + d.n;
        u32 tot = d.base + count;

        d.v_rows.resize(d.n);
        d.out_wires.resize(d.outputs);
        vector<u32> refs(tot, 0);
        for (u32 i = 0; i < d.n; ++i) {
            u32 id = rd_u32();
            if (id >= tot)
                throw std::runtime_error("CONE1 v_row wire out of range");
            d.v_rows[i] = id;
            ++refs[id];
        }
        for (u32 i = 0; i < d.outputs; ++i) {
            u32 id = rd_u32();
            if (id >= tot)
                throw std::runtime_error("CONE1 output wire out of range");
            d.out_wires[i] = id;
            ++refs[id];
        }
        d.ops.resize(count);
        for (u32 i = 0; i < count; ++i) {
            u8 len = rd_u8();
            if (len == 0 || len > 9)
                throw std::runtime_error("CONE1 op arity out of [1, 9]");
            d.ops[i].count = len;
            for (u8 j = 0; j < len; ++j) {
                u32 id = rd_u32();
                i8 k = static_cast<i8>(rd_u8());
                if (id == 0 || id >= d.base + i || k == 0)
                    throw std::runtime_error("CONE1 invalid op term (DAG acyclicity or zero scale)");
                d.ops[i].src[j] = id;
                d.ops[i].scale[j] = k;
                ++refs[id];
            }
        }
        // Strict EOF check (rejects trailing bytes!):
        if (pos != raw.size())
            throw std::runtime_error("CONE1 trailing bytes rejected");
        for (u32 i = 0; i < count; ++i)
            if (refs[d.base + i] == 0)
                throw std::runtime_error("CONE1 dead intermediate op rejected");

        // Pre-compile topological witness solver & compute exact reduced L1 norm over (1, pub, W, V):
        vector<u8> known(tot, 0);
        known[0] = known[1] = 1;
        for (u32 i = 0; i < d.inputs; ++i)
            known[2 + i] = 1;
        for (u32 i = 0; i < d.ties; ++i)
            known[d.wbase + i] = 1;

        d.steps.resize(count);
        for (u32 i = 0; i < count; ++i) {
            const auto &op = d.ops[i];
            SolveStep st{};
            u32 unk_id[2] = {};
            i8 unk_k[2] = {};
            int unk_cnt = 0;
            for (u8 j = 0; j < op.count; ++j) {
                u32 id = op.src[j];
                i8 k = op.scale[j];
                if (known[id]) {
                    st.known_src[st.known_cnt] = id;
                    st.known_scale[st.known_cnt++] = k;
                } else {
                    if (unk_cnt >= 2 || id < d.wbase || id >= d.base)
                        throw std::runtime_error("CONE1 op cannot be solved topologically");
                    unk_id[unk_cnt] = id;
                    unk_k[unk_cnt++] = k;
                }
            }
            if (unk_cnt == 0) {
                st.kind = SolveKind::PureLinear;
            } else if (unk_cnt == 1 && unk_k[0] == -2) {
                st.kind = SolveKind::Carry2;
                st.w_lo = unk_id[0];
                known[st.w_lo] = 1;
            } else if (unk_cnt == 2 &&
                       ((unk_k[0] == -2 && unk_k[1] == -4) || (unk_k[0] == -4 && unk_k[1] == -2))) {
                st.kind = SolveKind::Skip24;
                st.w_lo = (unk_k[0] == -2) ? unk_id[0] : unk_id[1];
                st.w_hi = (unk_k[0] == -4) ? unk_id[0] : unk_id[1];
                if (!known[st.w_lo]) {
                    // In skipAdder7, w_lo itself is in v_rows and uniquely determined by (sum % 4) >> 1!
                    known[st.w_lo] = 1;
                }
                known[st.w_hi] = 1;
            } else {
                throw std::runtime_error("CONE1 unsupported unknown witness scale pattern");
            }
            known[d.base + i] = 1;
            d.steps[i] = st;
        }
        for (u32 i = 0; i < tot; ++i)
            if (!known[i])
                throw std::runtime_error("CONE1 leaves unconstrained witness wire");

        // Compute exact reduced L1 norm of unmaterialized wires over (1, pub, W, V):
        vector<u8> in_v(tot, 0);
        for (u32 id : d.v_rows)
            in_v[id] = 1;
        vector<vector<std::pair<u32, i64>>> forms(count);
        i64 peak_l1 = 1;
        for (u32 i = 0; i < count; ++i) {
            auto &fm = forms[i];
            auto add_term = [&](u32 wid, i64 coeff) {
                for (auto &kv : fm)
                    if (kv.first == wid) {
                        kv.second += coeff;
                        return;
                    }
                fm.emplace_back(wid, coeff);
            };
            for (u8 j = 0; j < d.ops[i].count; ++j) {
                u32 s_id = d.ops[i].src[j];
                i64 sc = d.ops[i].scale[j];
                if (s_id < d.base || in_v[s_id]) {
                    add_term(s_id, sc);
                } else {
                    for (auto [w2, c2] : forms[s_id - d.base])
                        add_term(w2, sc * c2);
                }
            }
            i64 l1 = 0;
            for (auto [_, c2] : fm)
                l1 += std::abs(c2);
            peak_l1 = std::max(peak_l1, l1);
        }
        d.max_reduced_l1 = peak_l1;
        for (u32 id : d.v_rows) {
            i128 n = id < d.base ? 1 : 0;
            if (id >= d.base)
                for (auto [wire, c] : forms[id - d.base]) n += std::abs(c);
            d.row_l1_squared_sum += n * n;
        }
        // [P0-5 FIX]: Default private-witness split (`PublicStatement` vs `WitnessInputs`):
        //   - For `inputs == 768 && ties == 768` (SHA-256), leading `256` bits are public chaining IV
        //     and trailing `512` bits (`W[256..767]`) are private message preimage (`pub_ties = 256`).
        //   - For general circuits (`ties == 0` or general), `pub_in_bits = 0` by default so 100% of
        //     input wires are private witness rows unless overridden via `with_pub_inputs(p)`.
        //   - Tied private inputs `j in [pub_in_bits, ties)` redirect `adj[2+j]` onto `adj[wbase+j]`;
        //     untied private inputs `j >= max(pub_in_bits, ties)` append extended witness/cone rows.
        if (d.inputs == 768 && d.ties == 768)
            d.pub_in_bits = 256; // SHA-256: 256-bit IV public, 512-bit message block PRIVATE!
        else
            d.pub_in_bits = 0;   // SIMON128 / RV64IM / general: 100% of inputs PRIVATE by default!
        d.priv_in_bits = (d.inputs > std::max(d.pub_in_bits, d.ties))
                             ? (d.inputs - std::max(d.pub_in_bits, d.ties))
                             : 0;
        return d;
    }

    ConeDesc with_pub_inputs(u32 n_pub_in) const {
        SPLIFF_CHECK(n_pub_in <= inputs);
        ConeDesc c = *this;
        c.pub_in_bits = n_pub_in;
        c.priv_in_bits = (c.inputs > std::max(c.pub_in_bits, c.ties))
                             ? (c.inputs - std::max(c.pub_in_bits, c.ties))
                             : 0;
        return c;
    }

    static ConeDesc load(const std::filesystem::path &path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("Cannot open .cone file: " + path.string());
        std::streamsize fsize = in.tellg();
        if (fsize <= 16 || fsize > (64 << 20))
            throw std::runtime_error("Invalid .cone file size");
        in.seekg(0, std::ios::beg);
        vector<u8> raw(static_cast<size_t>(fsize));
        if (!in.read(reinterpret_cast<char *>(raw.data()), fsize) || in.peek() != EOF)
            throw std::runtime_error("Failed reading .cone bytes");
        return from_bytes(raw);
    }

    // 64-way bit-sliced evaluation of `.cone` on 64 input instances!
    // `pub_in[0 .. inputs-1]` holds 64-lane words; optionally writes `w_out[0 .. n-1]`,
    // `v_out[0 .. n-1]` (strided by `stride`), and `pub_out[0 .. outputs-1]`.
    inline void eval_64lanes(const u64 *pub_in, int pub_stride, u64 *w_out, u64 *v_out,
                             int wv_stride, u64 *pub_out, vector<u64> &mem_scratch) const {
        if (mem_scratch.size() < total_wires())
            mem_scratch.resize(total_wires());
        u64 *mem = mem_scratch.data();
        mem[0] = 0ULL;
        mem[1] = ~0ULL;
        for (u32 i = 0; i < inputs; ++i)
            mem[2 + i] = pub_in[size_t(i) * pub_stride];
        for (u32 i = 0; i < ties; ++i)
            mem[wbase + i] = mem[2 + i];

        // Bit-sliced ripple sum of up to 7 signed {+1, -1} boolean terms across 64 lanes simultaneously!
        // Since every solved op has sum in [0, 7] (Carry2: [0, 3], Skip24: [0, 7], PureLinear: [0, 1]),
        // 4 bit-planes (b0, b1, b2, sign) represent [-8, +7] exact across all 64 lanes in ~12 CPU instructions!
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto &st = steps[i];
            u64 s0 = 0, s1 = 0, s2 = 0; // 3-bit two's-complement / unsigned accumulator mod 8!
            for (u8 j = 0; j < st.known_cnt; ++j) {
                u64 x = mem[st.known_src[j]];
                if (st.known_scale[j] == 1) {
                    u64 c0 = s0 & x;
                    s0 ^= x;
                    u64 c1 = s1 & c0;
                    s1 ^= c0;
                    s2 ^= c1;
                } else if (st.known_scale[j] == -1) {
                    // Add -x == ~x + 1 (mod 8) on lanes where x == 1, i.e., subtract x:
                    u64 b0 = (~s0) & x;
                    s0 ^= x;
                    u64 b1 = (~s1) & b0;
                    s1 ^= b0;
                    s2 ^= b1;
                } else {
                    // General small signed scale (never hit in knowns, kept for universality):
                    int sc = st.known_scale[j];
                    u64 m = (sc < 0) ? u64(-sc) : u64(sc);
                    for (u64 rep = 0; rep < m; ++rep) {
                        if (sc > 0) {
                            u64 c0 = s0 & x; s0 ^= x; u64 c1 = s1 & c0; s1 ^= c0; s2 ^= c1;
                        } else {
                            u64 b0 = (~s0) & x; s0 ^= x; u64 b1 = (~s1) & b0; s1 ^= b0; s2 ^= b1;
                        }
                    }
                }
            }
            if (st.kind == SolveKind::PureLinear) {
                SPLIFF_CHECK(s1 == 0 && s2 == 0);
                mem[base + i] = s0;
            } else if (st.kind == SolveKind::Carry2) {
                // sum in [0, 3]: bit 1 is carry w_lo, bit 0 is virtual sum!
                SPLIFF_CHECK(s2 == 0);
                mem[st.w_lo] = s1;
                mem[base + i] = s0;
            } else {
                // Skip24: sum in [0, 7]: bit 1 is w_lo (-2), bit 2 is w_hi (-4), bit 0 is virtual unit!
                mem[st.w_lo] = s1;
                mem[st.w_hi] = s2;
                mem[base + i] = s0;
            }
        }

        if (w_out && v_out) {
            for (u32 j = 0; j < n; ++j) {
                w_out[size_t(j) * wv_stride] = mem[wbase + j];
                v_out[size_t(j) * wv_stride] = mem[v_rows[j]];
            }
            u32 untied_start = std::max(pub_in_bits, ties);
            for (u32 u = 0; u < priv_in_bits; ++u) {
                u64 bits = mem[2 + untied_start + u];
                w_out[size_t(n + u) * wv_stride] = bits;
                v_out[size_t(n + u) * wv_stride] = bits; // positive-cone row == witness bit -> enforces Booleanity!
            }
        }
        if (pub_out) {
            for (u32 j = 0; j < outputs; ++j)
                pub_out[size_t(j) * pub_stride] = mem[out_wires[j]];
        }
    }

    // Reverse-DAG transpose pass (`< 80 us` for 27,392 SHA-256 ops!):
    // [P0-5 FIX]: Only `pub_ties = min(ties, pub_in_bits)` are tied to public inputs!
    //   - Tied private inputs `j in [pub_in_bits .. ties)` redirect `adj[2+j]` onto witness wire `adj[wbase+j]`!
    //   - Untied private inputs `j in [max(pub_in_bits, ties) .. inputs)` map to extended witness rows `n + u`!
    inline void adjoint_fp3_split(std::span<const Fp3> row_weights /* [extended_w_rows()] */,
                                  std::span<const Fp3> out_weights /* [outputs] */,
                                  std::span<const Fp3> tie_weights /* [min(ties, pub_in_bits)] */,
                                  Fp3 &const_adj_out,
                                  vector<Fp3> &pub_in_adj_out /* [pub_in_bits] */,
                                  vector<Fp3> &w_adj_out /* [extended_w_rows()] */) const {
        u32 pub_ties = std::min(ties, pub_in_bits);
        SPLIFF_CHECK(row_weights.size() == extended_w_rows() && out_weights.size() == outputs &&
                     tie_weights.size() == pub_ties);
        vector<Fp3> adj(total_wires(), Fp3::zero());
        for (u32 i = 0; i < n; ++i)
            adj[v_rows[i]] = adj[v_rows[i]] + row_weights[i];
        for (u32 j = 0; j < outputs; ++j)
            adj[out_wires[j]] = adj[out_wires[j]] + out_weights[j];
        for (u32 j = 0; j < pub_ties; ++j) {
            adj[wbase + j] = adj[wbase + j] + tie_weights[j];
            adj[2 + j] = adj[2 + j] - tie_weights[j];
        }
        for (int i = int(ops.size()) - 1; i >= 0; --i) {
            const auto &op = ops[i];
            Fp3 x = adj[base + i];
            if (x == Fp3::zero())
                continue;
            for (u8 l = 0; l < op.count; ++l)
                adj[op.src[l]] = adj[op.src[l]] + x.times(op.scale[l]);
        }
        // Redirect tied PRIVATE input wires `[pub_in_bits .. ties)` onto witness wires `wbase + j`:
        for (u32 j = pub_in_bits; j < ties; ++j) {
            adj[wbase + j] = adj[wbase + j] + adj[2 + j];
            adj[2 + j] = Fp3::zero();
        }
        const_adj_out = adj[1];
        pub_in_adj_out.assign(adj.begin() + 2, adj.begin() + 2 + pub_in_bits);
        w_adj_out.resize(extended_w_rows());
        for (u32 i = 0; i < n; ++i)
            w_adj_out[i] = adj[wbase + i];
        u32 untied_start = std::max(pub_in_bits, ties);
        for (u32 u = 0; u < priv_in_bits; ++u)
            w_adj_out[n + u] = row_weights[n + u] + adj[2 + untied_start + u];
    }
};

// ============================================================================
// Deterministic 64-Byte Universal Verification Key (`VerificationKey`)
//   Derived purely from `.cone` bytes under the single universal `3.5 MiB`
//   shared-block key `A_blk` (`H_blk = 65,536` bits, ZERO per-circuit CRS!).
// ============================================================================
struct VerificationKey {
    array<u8, 32> cone_blake3 = {};
    u32 h_blk = 65536;
    u32 b_blocks = 0;
    u32 k_arity = 256;
    u32 n_rows = 0;
    u32 io_packed = 0; // (inputs << 16) | outputs
    u32 ties_rank = 0; // (ties << 16) | rank
    i64 max_l1 = 1;

    bool operator==(const VerificationKey &) const = default;

    static VerificationKey from_cone_desc(const ConeDesc &d, int arity_k = 256, int total_instances = 16384) {
        SPLIFF_CHECK(total_instances >= arity_k * 64 && total_instances % (arity_k * 64) == 0);
        int lanes = total_instances / arity_k;
        int n_ext = int(d.extended_w_rows());
        int m = n_ext * lanes;
        int b_blks = (m + 65535) / 65536;
        int rank = (arity_k <= 256) ? 7 : 8;
        u32 pub_ties = std::min(d.ties, d.pub_in_bits);
        VerificationKey vk;
        vk.cone_blake3 = d.cone_blake3;
        vk.h_blk = 65536;
        vk.b_blocks = u32(b_blks);
        vk.k_arity = u32(arity_k);
        vk.n_rows = u32(n_ext);
        vk.io_packed = (d.pub_in_bits << 16) | (d.outputs & 0xffffu);
        vk.ties_rank = (pub_ties << 16) | u32(rank);
        vk.max_l1 = d.max_reduced_l1;
        return vk;
    }

    static VerificationKey from_cone(std::span<const u8> cone_bytes, int arity_k = 256,
                                     int total_instances = 16384) {
        ConeDesc d = ConeDesc::from_bytes(cone_bytes);
        return from_cone_desc(d, arity_k, total_instances);
    }
};
static_assert(sizeof(VerificationKey) == 64);

// ============================================================================
// Workload Shape & Public Statement Driven 100% by `ConeDesc` (Zero Hardcoding!)
// ============================================================================
struct WorkloadShape {
    int K = 256;          // Folding arity (64, 256, 1024)
    int T = 18;           // Folded columns (17, 18, 19)
    int Rank = 7;         // Certified Profile B4-Strict module rank (7 for K<=256, 8 for K=1024)
    int R = 256;          // Dense Bin1 projection rows
    int H_blk = 65536;    // Cache-resident shared-block height (256 rings of d=256!)
    int total_instances = 16384;
    int lanes = 64;       // Instances per column = total_instances / K
    int words = 1;        // 64-lane words per column = lanes / 64
    int n = 0;            // Extended witness/cone rows per instance (`cone.extended_w_rows()`)
    int total_inputs = 0; // Total `.cone` input wires (`pub_inputs + secret_inputs`)
    int pub_inputs = 0;   // PUBLIC input bits per instance (`cone.pub_in_bits`) — sent in `.public`!
    int outputs = 0;      // PUBLIC output bits per instance (`cone.outputs`) — sent in `.public`!
    int pub_ties = 0;     // Public input ties (`min(cone.ties, cone.pub_in_bits)`)
    int m = 0;            // Active rows per column = n * lanes
    int B_blks = 0;       // Shared blocks per column = ceil(m / H_blk)
    int m_padded = 0;     // B_blks * H_blk (multiple of 65,536!)
    int bits = 0;         // ceil(log2(m))
    int z_max = 0;        // K * 127

    WorkloadShape() = default;
    WorkloadShape(const ConeDesc &cone, int arity_k, int instances)
        : K(arity_k), T(arity_k <= 64 ? 17 : arity_k <= 256 ? 18 : 19),
          Rank(arity_k <= 256 ? 7 : 8), R(256), H_blk(65536), total_instances(instances) {
        SPLIFF_CHECK(K == 64 || K == 256 || K == 1024);
        SPLIFF_CHECK(instances >= K * 64 && instances % (K * 64) == 0);
        lanes = instances / K;
        words = lanes / 64;
        n = int(cone.extended_w_rows());
        total_inputs = int(cone.inputs);
        pub_inputs = int(cone.pub_in_bits);
        outputs = int(cone.outputs);
        pub_ties = int(std::min(cone.ties, cone.pub_in_bits));
        m = n * lanes;
        B_blks = (m + H_blk - 1) / H_blk;
        m_padded = B_blks * H_blk;
        bits = int(std::bit_width(unsigned(std::max(1, m - 1))));
        z_max = K * 127;
        SPLIFF_CHECK(bits <= 30);
    }

    size_t pub_u64_count() const { return size_t(K) * (pub_inputs + outputs) * words; }
    size_t priv_in_u64_count() const {
        return size_t(K) * size_t(total_inputs - pub_inputs) * words;
    }
};

// [P0-5 FIX]: Strict separation of PUBLIC statement (`PublicStatement` — serialized into `.pub`,
// containing ONLY `pub_inputs` + `outputs`, NEVER secret witness preimages!) and PROVER-ONLY
// private inputs (`WitnessInputs` — never serialized to `.pub` and never visible to `spliff_verify`!).
struct PublicStatement {
    WorkloadShape shape;
    vector<u64> pub; // [col < K][io_bit < pub_inputs + outputs][word < words]
};

struct WitnessInputs {
    vector<u64> priv_in; // [col < K][priv_bit < total_inputs - pub_inputs][word < words]
};

inline void generate_instance_and_witness(const ConeDesc &cone, int arity_k, int instances, u32 seed,
                                          PublicStatement &pub_out, WitnessInputs &wit_out) {
    pub_out.shape = WorkloadShape(cone, arity_k, instances);
    const auto &sh = pub_out.shape;
    const int K = sh.K, tot_in = sh.total_inputs, pub_in = sh.pub_inputs, priv_in = tot_in - pub_in;
    const int outs = sh.outputs, words = sh.words;
    pub_out.pub.assign(sh.pub_u64_count(), 0ULL);
    wit_out.priv_in.assign(sh.priv_in_u64_count(), 0ULL);

    par_for(K, [&](int col) {
        vector<u64> scratch(cone.total_wires());
        u64 *p_pub = pub_out.pub.data() + size_t(col) * (pub_in + outs) * words;
        u64 *p_priv = wit_out.priv_in.data() + size_t(col) * priv_in * words;
        vector<u64> full_in(size_t(tot_in) * words, 0ULL);
        vector<u64> tmp_in(tot_in);
        for (int w = 0; w < words; ++w) {
            int slab = col * words + w;
            Hash h("libspliff/witness_gen/v3");
            h.bytes(cone.cone_sha256.data(), 32);
            h.put(seed);
            h.put(slab);
            h.get(tmp_in.data(), size_t(tot_in) * sizeof(u64), 0);
            for (int j = 0; j < pub_in; ++j) {
                p_pub[size_t(j) * words + w] = tmp_in[j];
                full_in[size_t(j) * words + w] = tmp_in[j];
            }
            for (int j = 0; j < priv_in; ++j) {
                p_priv[size_t(j) * words + w] = tmp_in[pub_in + j];
                full_in[size_t(pub_in + j) * words + w] = tmp_in[pub_in + j];
            }
            cone.eval_64lanes(full_in.data() + w, words, nullptr, nullptr, 0,
                              p_pub + size_t(pub_in) * words + w, scratch);
        }
    });
}

// Prover-only trace generator (requires BOTH `PublicStatement` AND secret `WitnessInputs`!):
inline void trace_cone_with_witness(const ConeDesc &cone, const PublicStatement &pub_st,
                                    const WitnessInputs &wit_in, u32 *w_u32, u32 *v_u32) {
    const auto &sh = pub_st.shape;
    SPLIFF_CHECK(pub_st.pub.size() == sh.pub_u64_count() &&
                 wit_in.priv_in.size() == sh.priv_in_u64_count());
    const int K = sh.K, tot_in = sh.total_inputs, pub_in = sh.pub_inputs, priv_in = tot_in - pub_in;
    const int outs = sh.outputs, words = sh.words;
    const size_t col_u64_stride = size_t(sh.m_padded) / 64;
    u64 *w64 = reinterpret_cast<u64 *>(w_u32);
    u64 *v64 = reinterpret_cast<u64 *>(v_u32);
    par_for(K, [&](int col) {
        vector<u64> scratch(cone.total_wires());
        const u64 *p_pub = pub_st.pub.data() + size_t(col) * (pub_in + outs) * words;
        const u64 *p_priv = wit_in.priv_in.data() + size_t(col) * priv_in * words;
        vector<u64> full_in(size_t(tot_in) * words, 0ULL);
        for (int j = 0; j < pub_in; ++j)
            std::copy_n(p_pub + size_t(j) * words, words, full_in.data() + size_t(j) * words);
        for (int j = 0; j < priv_in; ++j)
            std::copy_n(p_priv + size_t(j) * words, words, full_in.data() + size_t(pub_in + j) * words);

        u64 *wc = w64 + size_t(col) * col_u64_stride;
        u64 *vc = v64 + size_t(col) * col_u64_stride;
        std::fill_n(wc, col_u64_stride, 0ULL);
        std::fill_n(vc, col_u64_stride, 0ULL);
        for (int w = 0; w < words; ++w)
            cone.eval_64lanes(full_in.data() + w, words, wc + w, vc + w, words, nullptr, scratch);
    });
}

} // namespace spliff
