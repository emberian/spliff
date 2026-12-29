#pragma once
#include "engine.hpp"
#include <functional>
#include <cstdio>
#include <stdexcept>

namespace spliff {

// A block has K columns of 65,536 bits, least significant bit first.
// Only the prover owns this callback. It must return the same zero-padded
// W (false) or V (true) on each visit, including after Fiat-Shamir draws.
using ReadTraceBlock = std::function<void(bool, int, std::span<u32>)>;

// Scratch for producers whose natural traversal is by column or by band.
// tmpfile unlinks the file on open. Holes represent zero padding.
class PackedTrace {
    FILE *file;
    int k, blocks;
    static constexpr size_t bytes = 65536 / 8;
    off_t offset(bool v, int b, int c) const { return ((off_t(v) * blocks + b) * k + c) * bytes; }

  public:
    explicit PackedTrace(const WorkloadShape &s) : file(tmpfile()), k(s.K), blocks(s.B_blks) {
        if (!file)
            throw std::runtime_error("cannot create trace scratch");
        if (ftruncate(fileno(file), offset(true, blocks, 0))) {
            fclose(file);
            throw std::runtime_error("cannot size trace scratch");
        }
    }
    PackedTrace(const PackedTrace &) = delete;
    PackedTrace &operator=(const PackedTrace &) = delete;
    ~PackedTrace() { fclose(file); }

    void write(bool v, int c, size_t pos, std::span<const u8> data) {
        SPLIFF_CHECK(c >= 0 && c < k && pos + data.size() <= blocks * bytes);
        while (!data.empty()) {
            size_t n = std::min(bytes - pos % bytes, data.size());
            if (pwrite(fileno(file), data.data(), n, offset(v, pos / bytes, c) + pos % bytes) != ssize_t(n))
                throw std::runtime_error("writing trace scratch");
            data = data.subspan(n);
            pos += n;
        }
    }
    // A band producer can pack straight into [block][column][word]
    // order. Write the whole band without a syscall per column.
    void write_blocks(bool v, int first, std::span<const u32> band) {
        SPLIFF_CHECK(first >= 0 && first < blocks && band.size_bytes() % (k * bytes) == 0);
        SPLIFF_CHECK(band.size_bytes() <= size_t(blocks - first) * k * bytes);
        if (pwrite(fileno(file), band.data(), band.size_bytes(), offset(v, first, 0)) !=
            ssize_t(band.size_bytes()))
            throw std::runtime_error("writing trace band");
    }
    void operator()(bool v, int b, std::span<u32> dst) const {
        SPLIFF_CHECK(b >= 0 && b < blocks && dst.size_bytes() == k * bytes);
        if (pread(fileno(file), dst.data(), dst.size_bytes(), offset(v, b, 0)) != ssize_t(dst.size_bytes()))
            throw std::runtime_error("reading trace scratch");
    }
};

// A port is an ordered selection of private W bits, repeated in each
// column. Commit projections after C but before alpha, alongside G.
// Equalities and public pins are batched with Z = W alpha in the same
// five scalar bridge equations as the other hop-zero relations.
struct ColumnBus {
    static constexpr int reps = 5;
    struct Link {
        int p, a, q, b;
    };
    vector<vector<int>> rows;
    vector<vector<u8>> values;
    vector<Link> links;
    int port(vector<int> indices) {
        rows.push_back(std::move(indices));
        return int(rows.size()) - 1;
    }
    void link(int p, int a, int q, int b) {
        SPLIFF_CHECK(rows.at(p).size() == rows.at(q).size());
        links.push_back({p, a, q, b});
    }
    void pin(int p, int a, vector<u8> bits) {
        SPLIFF_CHECK(rows.at(p).size() == bits.size());
        links.push_back({p, a, -1, int(values.size())});
        values.push_back(std::move(bits));
    }
    void pin_all(int p, int k, vector<u8> bits) {
        SPLIFF_CHECK(rows.at(p).size() == bits.size());
        for (int a = 0; a < k; ++a)
            links.push_back({p, a, -1, int(values.size())});
        values.push_back(std::move(bits));
    }
    int entries(int k) const { return 2 * reps * k * int(rows.size()); }
    size_t index(int k, int p, int a, int j) const { return k * k + 2 * ((p * reps + j) * k + a); }
    static vector<u64> weights(const Hash &seed, size_t n) {
        Hash h(PC_WIRE_PREFIX "/column_bus/v1");
        h.put(seed.digest());
        vector<u64> w(n);
        if (n)
            h.get(w.data(), w.size() * 8);
        for (auto &x : w)
            x %= Q36;
        return w;
    }
    size_t width() const {
        size_t m = 0;
        for (auto &r : rows)
            m = std::max(m, r.size());
        return m;
    }
    void project(const WorkloadShape &sh, int block, const u32 *w, std::span<const u64> coeff,
                 vector<i64> &g) const {
        // Select the local rows once, then read each packed column in
        // isolation. The selected entries can span multiple blocks.
        vector<size_t> selected;
        for (int p = 0; p < int(rows.size()); ++p) {
            selected.clear();
            for (size_t i = 0; i < rows[p].size(); ++i) {
                int r = rows[p][i];
                SPLIFF_CHECK(r >= 0 && r < sh.m);
                if (r / 65536 == block)
                    selected.push_back(i);
            }
            if (selected.empty())
                continue;
            par_for(sh.K, [&](int a) {
                array<u128, reps> sum{};
                for (size_t i : selected) {
                    int r = rows[p][i] % 65536;
                    if ((w[2048 * a + r / 32] >> (r % 32)) & 1)
                        for (int j = 0; j < reps; ++j)
                            sum[j] += coeff[i * reps + j];
                }
                for (int j = 0; j < reps; ++j) {
                    size_t m = index(sh.K, p, a, j);
                    u64 x = q36_reduce(sum[j] + g[m] + (g[m + 1] << 18));
                    g[m] = x & 0x3ffff;
                    g[m + 1] = x >> 18;
                }
            });
        }
    }

    vector<array<u64, reps>> pin_values(std::span<const u64> coeff) const {
        vector<array<u64, reps>> pins(values.size());
        for (size_t b = 0; b < values.size(); ++b)
            for (size_t i = 0; i < values[b].size(); ++i)
                if (values[b][i])
                    for (int j = 0; j < reps; ++j)
                        pins[b][j] = q36_add(pins[b][j], coeff[i * reps + j]);
        return pins;
    }
    // Report an invalid source trace before proving. Both sides also
    // enforce these constraints independently through equations().
    void check(int k, std::span<const u64> coeff, const vector<i64> &g) const {
        auto pins = pin_values(coeff);
        auto get = [&](int p, int a, int j) {
            size_t m = index(k, p, a, j);
            return u64(g.at(m)) + (u64(g.at(m + 1)) << 18);
        };
        for (auto [p, a, q, b] : links)
            for (int j = 0; j < reps; ++j)
                if (get(p, a, j) != (q < 0 ? pins.at(b)[j] : get(q, b, j)))
                    throw std::runtime_error("inconsistent trace link");
    }

    template <class Emit>
    void equations(const PlanarHop0Layout &h, const Int8Folder &folder, const Hash &seed,
                   const ScalarBridgeChallenges &sc, array<u64, 5> &rhs, Emit emit,
                   bool rhs_only = false) const {
        if (rows.empty())
            return;
        int k = folder.K, t = folder.T;
        auto coeff = weights(seed, width() * reps);
        auto pins = pin_values(coeff);
        for (int rep = 0; rep < reps; ++rep) {
            Hash batch(PC_WIRE_PREFIX "/column_bus/rlc/v1");
            batch.put(sc.g_node_w[rep]);
            auto mix = weights(batch, (links.size() + rows.size() * t) * reps);
            size_t off = 0;
            vector<u64> projected(rows.size() * reps * k, 0);
            auto add = [&](int p, int a, int j, u64 x) {
                SPLIFF_CHECK(a >= 0 && a < k);
                auto &s = projected[(p * reps + j) * k + a];
                s = q36_add(s, x);
            };
            for (auto [p, a, q, b] : links)
                for (int j = 0; j < reps; ++j) {
                    u64 x = mix[off++];
                    add(p, a, j, x);
                    if (q >= 0)
                        add(q, b, j, q36_sub(0, x));
                    else
                        rhs[rep] = q36_add(rhs[rep], q36_mul(pins[b][j], x));
                }
            if (rhs_only)
                continue;
            auto planar = [&](int base, int planes, int elem, u64 wt) {
                for (int n = 0; n < planes; ++n, wt = q36_mul(wt, 85))
                    emit(rep, base + n, elem, wt);
            };
            for (int p = 0; p < int(rows.size()); ++p) {
                for (int f = 0; f < t; ++f) {
                    for (int a = 0; a < k; ++a)
                        for (int j = 0; j < reps; ++j)
                            add(p, a, j, q36_mul(mix[off + j], q36_from_signed(-folder.alpha[a * t + f])));
                    for (size_t i = 0; i < rows[p].size(); ++i) {
                        u128 acc = 0;
                        for (int j = 0; j < reps; ++j)
                            acc += u128(mix[off + j]) * coeff[i * reps + j];
                        int r = rows[p][i];
                        planar(h.r_z_start + f * (h.r_z / t) + 3 * (r / 64), 3, r % 64, q36_reduce(acc));
                    }
                    off += reps;
                }
            }
            for (size_t j = 0; j < projected.size(); ++j)
                for (int high = 0; high < 2; ++high) {
                    int r = k * k + 2 * j + high;
                    planar(h.r_u2_start + h.r_u2_y + (r / 64) * 5, 5, r % 64,
                           q36_mul(projected[j], high ? 1 << 18 : 1));
                }
        }
    }
};

// Public, verifier-reconstructed linear map. The callback writes L^T eq
// and returns the two public terms. Lanes need not fill a power of two.
struct StreamedRelation {
    using Adjoint = std::function<PairFp3(std::span<const Fp3>, std::span<const Fp3>, const vector<PairFp3> &,
                                          const Hash &, ScratchTable<Fp3> &)>;
    WorkloadShape shape;
    ConeDesc descriptor;
    ColumnBus bus;
    Adjoint transpose;
    // Optional reproducible coins for an externally opened prefix. The
    // callback is prover-only. All other masks use the fresh proof seed.
    std::function<array<u8, 32>(int, std::span<const u32>)> prefix_coins;
    StreamedRelation(int k, int lanes, int rows, i64 max_l1, const array<u8, 32> &statement, Adjoint adj)
        : transpose(std::move(adj)) {
        SPLIFF_CHECK(k == 64 || k == 256 || k == 1024);
        SPLIFF_CHECK(lanes > 0 && rows > 0 && i64(lanes) * rows <= (1 << 30) && max_l1 > 0);
        auto &s = shape;
        s.K = k;
        s.T = k == 64 ? 17 : k == 256 ? 18 : 19;
        s.Rank = k == 1024 ? 8 : 7;
        s.lanes = lanes;
        s.words = (lanes + 63) / 64;
        s.total_instances = k * lanes;
        s.n = rows;
        s.m = lanes * rows;
        s.B_blks = (s.m + 65535) / 65536;
        s.m_padded = s.B_blks * 65536;
        s.bits = std::bit_width(unsigned(rows - 1)) + std::bit_width(unsigned(lanes - 1));
        SPLIFF_CHECK(s.bits > 0 && s.bits <= 30);
        s.z_max = k * 127;
        descriptor.max_reduced_l1 = max_l1;
        descriptor.row_l1_squared_sum = i128(rows) * max_l1 * max_l1;
        Hash h(PC_WIRE_PREFIX "/streamed_relation/r20/v1");
        h.put(statement);
        h.put(max_l1);
        descriptor.cone_sha256 = h.digest();
    }
    // For a binary column each signed fold lies between the sum of
    // negative coefficients and the sum of positive coefficients. Apply
    // the row-wise triangle bound before summing the squared row bounds.
    // Keep the full K*127 Gram term. Both peers check the actual draw.
    bool fits_field(const Int8Folder &folder) const {
        i64 bound = 0;
        for (int t = 0; t < shape.T; ++t) {
            i64 pos = 0, neg = 0;
            for (int a = 0; a < shape.K; ++a) {
                int x = folder.alpha[a * shape.T + t];
                if (x > 0)
                    pos += x;
                else
                    neg -= x;
            }
            bound = std::max({bound, pos, neg});
        }
        i128 sum = descriptor.row_l1_squared_sum * shape.lanes;
        i128 gram = i128(shape.m) * shape.z_max * shape.z_max;
        return 2 * (sum * bound * bound + gram) < i128(PRIME61);
    }
    // What the prover holds for the whole proof: the base-85 digits of
    // every commitment, projection and folded row.
    size_t witness_digit_bytes() const { return size_t(layout().total_rings) * 64; }
    // The prover writes no scratch files. Callers that printed the old lower bound still build.
    size_t min_scratch_bytes() const { return 0; }
    PlanarHop0Layout layout() const {
        auto &s = shape;
        return {s.Rank, s.K, s.T, s.B_blks, s.R, s.m_padded, s.K * s.K + bus.entries(s.K)};
    }
    OuterCascadeSpec spec() const {
        auto sp = make_planar_cascade_spec(layout(), shape.K, shape.bits + 1, 2);
        sp.kb_leaf = 20;
        return sp;
    }
    KroneckerAdjointWeights adjoint(std::span<const Fp3> r, const Int8Folder &folder, const vector<Fp3> &a,
                                    const vector<Fp3> &d, const Hash &transcript) const {
        auto &s = shape;
        KroneckerAdjointWeights kw;
        kw.n = s.n;
        kw.lanes = s.lanes;
        int bits = std::bit_width(unsigned(s.lanes - 1));
        kw.eq_lane = build_eq_fp3(r.first(bits));
        kw.eq_lane.resize(s.lanes);
        auto gates = r.subspan(bits);
        auto low = build_eq_fp3(gates.first(gates.size() / 2));
        auto high = build_eq_fp3(gates.subspan(gates.size() / 2));
        Fp3 lanes{}, active{};
        for (auto x : kw.eq_lane)
            lanes = lanes + x;
        for (int i = 0; i < s.n; ++i)
            active = active + low[i % low.size()] * high[i / low.size()];
        kw.active_gate_sum = lanes * active;
        vector<PairFp3> col(s.K);
        for (int c = 0; c < s.K; ++c)
            for (int t = 0; t < s.T; ++t)
                col[c] = col[c] + PairFp3{a[t], d[t]} * Fp3::from(folder.alpha[c * s.T + t]);
        kw.adj_w.zero(s.n);
        auto pub = transpose(gates, kw.eq_lane, col, transcript, kw.adj_w);
        SPLIFF_CHECK(kw.adj_w.size() == size_t(s.n));
        kw.pub_in_term_a = pub.x;
        kw.pub_in_term_d = pub.y;
        return kw;
    }
};
} // namespace spliff
