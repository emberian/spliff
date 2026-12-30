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

// Find the number of cuts below the entire high-byte bucket. Check
// the remaining cuts at full precision, including the far tail.
inline i32 streamed_magnitude(u128 x) {
    static constexpr auto lower = [] {
        array<u8, 256> first{};
        u8 n = 0;
        for (int i = 0; i < 256; ++i) {
            while (n < std::size(CDT_CUTS) && (CDT_CUTS[n].cut >> 120) < u128(i)) ++n;
            first[i] = n;
        }
        return first;
    }();
    unsigned mag = lower[x >> 120];
    while (mag < std::size(CDT_CUTS) && x >= CDT_CUTS[mag].cut) ++mag;
    return i32(mag);
}

#ifdef SPLIFF_B4_NEON
extern "C" void spliff_b4_xof_neon(const blake3_chunk_state *, u64, u8 *, size_t);
#endif

// An exact slice of the level-7 CDT stream. Each coefficient consumes
// eight magnitudes, with one additional 128-bit sign draw per 64 of
// those magnitudes. A chunk ends at a sign boundary and an XOF page
// boundary. Seeking preserves the scalar sequence on both proof passes.
inline void streamed_b4_coins(const array<u8, 32> &seed, std::span<i32> out) {
    constexpr size_t chunk = 4096;
    constexpr size_t magnitudes = 8 * chunk;
    constexpr size_t stride = (magnitudes + magnitudes / 64) * sizeof(u128);
    static_assert(magnitudes % 64 == 0 && stride % sizeof(CdtGaussianSampler::buf) == 0);
    par_for(int((out.size() + chunk - 1) / chunk), [&](int i) {
        CdtGaussianSampler cdt(seed);
        cdt.seek_off = size_t(i) * stride;
        auto draw = [&]() -> u128 {
#ifdef SPLIFF_B4_NEON
            // Only this short domain and seed form the root block.
            // Preserve the general sampler for any longer input.
            const auto &h = cdt.xof.h;
            static_assert(sizeof(cdt.buf) % 256 == 0);
            if (cdt.pos == sizeof(cdt.buf) && h.cv_stack_len == 0 && !h.chunk.blocks_compressed &&
                !h.chunk.chunk_counter) {
                spliff_b4_xof_neon(&h.chunk, cdt.seek_off / 64, cdt.buf, sizeof(cdt.buf) / 256);
                cdt.seek_off += sizeof(cdt.buf);
                cdt.pos = 0;
            }
#endif
            return cdt.next_u128();
        };
        size_t start = size_t(i) * chunk, n = std::min(chunk, out.size() - start);
        for (size_t j = 0; j < n; ++j) {
            if (j % 8 == 0) cdt.signs = u64(draw());
            i32 x = 0;
            for (int digit = 0; digit < 8; ++digit) {
                i32 mag = streamed_magnitude(draw());
                x = 3 * x + (cdt.signs & 1 ? -mag : mag);
                cdt.signs >>= 1;
            }
            out[start + j] = x;
        }
    });
}

// Preserve the logical ring coordinates used by all three commitments
// and by the cascade. Keep the two large sections in their native widths
// until a consumer requests a ring. No digit table or temporary file for
// C or Z. Only the remaining sections can be addressed by byte offset.
class StreamedDigits {
    const PlanarHop0Layout &h;
    vector<u32> images;
    vector<u16> folded;
    vector<u8> high;
    vector<i8> other;

    // For odd radix 85, the quotient before taking digit j is the
    // nearest integer to x/85^j. C is nonnegative and less than 2^31.
    template <unsigned Div>
    static void image_plane(const u32 *src, i8 *out) {
        for (int i = 0; i < 64; ++i)
            out[i] = int(((src[i] + Div / 2) / Div + 42) % 85) - 42;
    }
    size_t offset(size_t pos) const {
        if (images.empty()) return pos;
        size_t r = pos / 64;
        SPLIFF_CHECK(r >= size_t(h.r_u1_c) && (r < size_t(h.r_z_start) || r >= size_t(h.r_rfold_start)));
        return pos - 64 * (size_t(h.r_u1_c) + (r < size_t(h.r_z_start) ? 0 : h.r_z));
    }

  public:
    static size_t bytes(const PlanarHop0Layout &h, int k) {
        size_t n = size_t(h.total_rings) * 64;
        if (!h.shared_v8) return n;
        return n - size_t(h.r_u1_c / 5) * 64 - size_t(h.r_z / 3) * (k == 1024 ? 48 : 64);
    }
    StreamedDigits(const PlanarHop0Layout &layout, int k, bool compact) : h(layout) {
        if (compact) {
            images.resize(size_t(h.r_u1_c / 5) * 64);
            folded.resize(size_t(h.r_z / 3) * 64);
            if (k == 1024) high.resize(folded.size() / 4);
        }
        other.resize(size_t(h.total_rings - (compact ? h.r_u1_c + h.r_z : 0)) * 64);
    }
    void release() {
        vector<u32>().swap(images);
        vector<u16>().swap(folded);
        vector<u8>().swap(high);
        vector<i8>().swap(other);
    }
    i8 &operator[](size_t i) { return other[offset(i)]; }
    const i8 &operator[](size_t i) const { return other[offset(i)]; }

    void put_image(size_t ring, const u32 *src) {
        if (!images.empty()) {
            std::copy_n(src, 64, images.data() + ring / 5 * 64);
        } else {
            i64 x[64];
            std::copy_n(src, 64, x);
            pack_ring_planar_i64(x, 5, other.data() + ring * 64);
        }
    }
    void put_fold(int ring, const i64 *x) {
        if (folded.empty()) {
            pack_ring_planar_i64(x, 3, other.data() + size_t(ring) * 64);
            return;
        }
        size_t base = size_t((ring - h.r_z_start) / 3) * 64;
        const int bias = high.empty() ? 32768 : 131072;
        for (int j = 0; j < 64; j += 4) {
            u8 bits = 0;
            for (int i = 0; i < 4; ++i) {
                auto v = x[j + i] + bias;
                SPLIFF_CHECK(v >= 0 && v < 2 * bias);
                folded[base + j + i] = u16(v);
                bits |= u8((v >> 16) << (2 * i));
            }
            if (!high.empty()) high[(base + j) / 4] = bits;
        }
    }
    const i8 *ring(size_t r, i8 *scratch) const {
        if (!images.empty() && r < size_t(h.r_u1_c)) {
            const auto *src = images.data() + r / 5 * 64;
            switch (r % 5) {
            case 0: image_plane<1>(src, scratch); break;
            case 1: image_plane<85>(src, scratch); break;
            case 2: image_plane<7225>(src, scratch); break;
            case 3: image_plane<614125>(src, scratch); break;
            default: image_plane<52200625>(src, scratch);
            }
            return scratch;
        }
        if (!folded.empty() && r >= size_t(h.r_z_start) && r < size_t(h.r_rfold_start)) {
            size_t z = r - h.r_z_start, base = z / 3 * 64;
            // The balanced three-digit bias is (85^3-1)/2.
            const int bias = high.empty() ? 32768 : 131072;
            for (int j = 0; j < 64; ++j) {
                int hi = high.empty() ? 0 : (high[(base + j) / 4] >> (2 * (j % 4))) & 3;
                int v = folded[base + j] + (hi << 16) - bias + 307062;
                scratch[j] = (z % 3 == 0 ? v : z % 3 == 1 ? v / 85 : v / 7225) % 85 - 42;
            }
            return scratch;
        }
        return &(*this)[r * 64];
    }
};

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

    // A large forest selects hundreds of thousands of rows. Expanding
    // each into T * 5 * 3 entries before sorting takes over a GiB. Keep
    // one index per row and regenerate only the weights of the live tile.
    struct RowWeights {
        struct Selected { int row, port, index; };
        vector<Selected> selected;
        vector<u64> coeff;
        vector<array<array<u64, reps>, reps>> mix;
        int t = 0;

        void prepare(const ColumnBus &bus, int folds, vector<u64> weights) {
            t = folds;
            coeff = std::move(weights);
            mix.resize(t * bus.rows.size());
            for (int p = 0; p < int(bus.rows.size()); ++p)
                for (int i = 0; i < int(bus.rows[p].size()); ++i)
                    selected.push_back({bus.rows[p][i], p, i});
            std::sort(selected.begin(), selected.end(), [](auto x, auto y) { return x.row < y.row; });
        }
        void fill(const PlanarHop0Layout &h, ProverHop0BridgeBuf &out) const {
            if (selected.empty() || out.lo >= h.r_rfold_start || out.hi <= h.r_z_start) return;
            static constexpr u64 powers[] = {1, 85, 7225};
            int stride = h.r_z / t;
            for (int f = 0; f < t; ++f) {
                int base = h.r_z_start + f * stride;
                if (out.lo >= base + stride || out.hi <= base) continue;
                int first = std::max(0, out.lo - base) / 3 * 64;
                auto it = std::lower_bound(selected.begin(), selected.end(), first,
                                           [](auto x, int r) { return x.row < r; });
                for (; it != selected.end(); ++it) {
                    int ring = base + 3 * (it->row / 64);
                    if (ring >= out.hi) break;
                    const auto &m = mix[it->port * t + f];
                    for (int rep = 0; rep < reps; ++rep) {
                        u128 sum = 0;
                        for (int j = 0; j < reps; ++j)
                            sum += u128(m[rep][j]) * coeff[it->index * reps + j];
                        out.add_planar(rep, ring, it->row % 64, 3, q36_reduce(sum), powers);
                    }
                }
            }
        }
    };

    template <class Emit>
    void equations(const PlanarHop0Layout &h, const Int8Folder &folder, const Hash &seed,
                   const ScalarBridgeChallenges &sc, array<u64, 5> &rhs, Emit emit,
                   bool rhs_only = false, RowWeights *tiles = nullptr) const {
        if (rows.empty())
            return;
        int k = folder.K, t = folder.T;
        auto coeff = weights(seed, width() * reps);
        auto pins = pin_values(coeff);
        if (tiles) tiles->prepare(*this, t, std::move(coeff));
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
                if constexpr (std::is_invocable_v<Emit, int, int, int, int, u64>)
                    emit(rep, base, elem, planes, wt);
                else
                    for (int n = 0; n < planes; ++n, wt = q36_mul(wt, 85))
                        emit(rep, base + n, elem, wt);
            };
            for (int p = 0; p < int(rows.size()); ++p) {
                for (int f = 0; f < t; ++f) {
                    for (int a = 0; a < k; ++a)
                        for (int j = 0; j < reps; ++j)
                            add(p, a, j, q36_mul(mix[off + j], q36_from_signed(-folder.alpha[a * t + f])));
                    if (tiles) {
                        std::copy_n(mix.data() + off, reps, tiles->mix[p * t + f][rep].begin());
                    } else for (size_t i = 0; i < rows[p].size(); ++i) {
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

    // Evaluate the same equations as fill(), collecting all selected
    // coefficients of a ring before applying its three plane weights.
    // The forest has many adjacent rows with identical ring coordinates.
    K0_36 contract(const PlanarHop0Layout &h, const Int8Folder &folder, const Hash &seed,
                   const ScalarBridgeChallenges &sc, int r_col, const vector<K0_36> &eq_c,
                   const vector<K0_36> &eq_r, const array<array<K0_36, 64>, reps> &eq_elem) const {
        auto weight = [&](int ring, int planes) {
            K0_36 w{};
            for (int j = planes - 1; j >= 0; --j) {
                auto [c, r] = map_active_ring(ring + j, r_col);
                w = w.scale(85) + eq_c[c] * eq_r[r];
            }
            return w;
        };
        RowWeights selected;
        array<u64, reps> rhs{};
        K0_36 projected{}, dot{}, previous{};
        int last = -1;
        // G entries are emitted in increasing order within a repetition.
        equations(h, folder, seed, sc, rhs, [&](int rep, int ring, int elem, int planes, u64 w) {
            if (last != ring) {
                projected = projected + previous * dot;
                previous = weight(ring, planes);
                last = ring;
                dot = {};
            }
            dot = dot + eq_elem[rep][elem].scale(w);
        }, false, &selected);
        projected = projected + previous * dot;
        if (selected.selected.empty()) return projected;
        vector<int> starts{0};
        for (int i = 1; i < int(selected.selected.size()); ++i)
            if (selected.selected[i].row / 64 != selected.selected[i - 1].row / 64)
                starts.push_back(i);
        int groups = int(starts.size());
        starts.push_back(int(selected.selected.size()));
        return projected + par_sum_k0(groups * folder.T, [&](int idx, K0_36 &total) {
            int f = idx / groups, group = idx % groups;
            int rb = selected.selected[starts[group]].row / 64;
            u128 sum[8]{};
            for (int i = starts[group]; i < starts[group + 1]; ++i) {
                auto [row, port, offset] = selected.selected[i];
                const auto &mix = selected.mix[port * folder.T + f];
                for (int rep = 0; rep < reps; ++rep) {
                    u128 acc = 0;
                    for (int j = 0; j < reps; ++j)
                        acc += u128(mix[rep][j]) * selected.coeff[offset * reps + j];
                    u64 w = q36_reduce(acc);
                    const auto &e = eq_elem[rep][row % 64];
                    for (int d = 0; d < 8; ++d) sum[d] += u128(w) * e.c[d];
                }
            }
            K0_36 inner{};
            for (int d = 0; d < 8; ++d) inner.c[d] = q36_reduce(sum[d]);
            total = total + weight(h.r_z_start + f * (h.r_z / folder.T) + 3 * rb, 3) * inner;
        });
    }
};

// Fast `256`-row chunked multilinear weight evaluator for `<w_col, eq(r_in, r_blk)>`
// across arbitrary `lanes >= 1` (`21x` faster at `lanes = 11`, `512x` faster at `lanes = 512`).
struct WitnessMleWeights {
    int lanes = 1, m_rows = 0, max_chunks = 1;
    vector<Fp3> eq_lo8, eq_b_hi, sc_lane;
    vector<Fp3> chunk_tab; // [256 * max_chunks]

    WitnessMleWeights(int l_cnt, int m_tot, const vector<Fp3> &eq_lane,
                      std::span<const Fp3> r_in, std::span<const Fp3> r_blk, Fp3 scale)
        : lanes(l_cnt), m_rows(m_tot), max_chunks(((255 + l_cnt - 1) >> 8) + 1),
          eq_lo8(build_eq_fp3(r_in.first(8))), sc_lane(l_cnt),
          chunk_tab(size_t(256) * max_chunks, Fp3::zero()) {
        auto eq_hi8 = build_eq_fp3(r_in.subspan(8));
        vector<Fp3> eq_b = r_blk.empty() ? vector<Fp3>{Fp3::one()} : build_eq_fp3(r_blk);
        eq_b_hi.resize(eq_b.size() * 256);
        for (size_t b = 0; b < eq_b.size(); ++b)
            for (int h = 0; h < 256; ++h)
                eq_b_hi[b * 256 + h] = eq_b[b] * eq_hi8[h];
        for (int l = 0; l < lanes; ++l)
            sc_lane[l] = scale * eq_lane[l];
        for (int p0 = 0; p0 < 256; ++p0)
            for (int l = 0; l < lanes; ++l) {
                int dh = (p0 + l) >> 8;
                Fp3 &dst = chunk_tab[size_t(p0) * max_chunks + dh];
                dst = dst + sc_lane[l] * eq_lo8[(p0 + l) & 255];
            }
    }

    inline Fp3 operator()(int gw) const {
        int r0 = gw * lanes;
        if (r0 >= m_rows) return Fp3::zero();
        if (r0 + lanes <= m_rows) {
            int h0 = r0 >> 8, p0 = r0 & 255;
            int n_ch = ((p0 + lanes - 1) >> 8) + 1;
            const Fp3 *ct = &chunk_tab[size_t(p0) * max_chunks];
            Fp3 s = eq_b_hi[h0] * ct[0];
            for (int dh = 1; dh < n_ch; ++dh)
                s = s + eq_b_hi[h0 + dh] * ct[dh];
            return s;
        }
        Fp3 s = Fp3::zero();
        int lend = m_rows - r0;
        for (int l = 0; l < lend; ++l) {
            int row = r0 + l;
            s = s + sc_lane[l] * (eq_b_hi[row >> 8] * eq_lo8[row & 255]);
        }
        return s;
    }
};

// Sum `eq(gates, i)` over `0 <= i < n_rows` in `O(sqrt(n_rows))` using `sum_j low[j] == 1`:
inline Fp3 sum_active_eq_prefix(int n_rows, const vector<Fp3> &low, const vector<Fp3> &high) {
    const int ls = std::countr_zero(low.size());
    const int full_hi = n_rows >> ls;
    const int rem_lo = n_rows & int(low.size() - 1);
    Fp3 low_all = Fp3::zero();
    for (Fp3 x : low) low_all = low_all + x;
    Fp3 hi_sum = Fp3::zero();
    for (int h = 0; h < full_hi; ++h) hi_sum = hi_sum + high[h];
    Fp3 res = hi_sum * low_all;
    if (rem_lo > 0) {
        Fp3 part_lo = Fp3::zero();
        for (int j = 0; j < rem_lo; ++j) part_lo = part_lo + low[j];
        res = res + high[full_hi] * part_lo;
    }
    return res;
}

struct StreamedVerifierClaims {
    PairFp3 pub_terms{};
    Fp3 active_gate_sum{};
    Fp3 u1_mle{};
};

struct StreamedAdjointEval {
    PairFp3 pub_terms{};
    Fp3 active_gate_sum{};
    vector<Fp3> eq_lane;
    // Fill block `b`'s 65,536 row weights `u_b[idx] = scale * eq_lane[row % lanes] * adj_w[row / lanes]`
    // (0 for `row >= m`).
    std::function<void(int /*b*/, Fp3 /*scale*/, std::span<Fp3> /*out65536*/)> fill_block;
    // Evaluate `scale * sum_{row < m} eq_lane[row % lanes] * adj_w[row / lanes] * eq((r_in, r_blk), row)`.
    std::function<Fp3(std::span<const Fp3> /*r_in*/, std::span<const Fp3> /*r_blk*/, Fp3 /*scale*/)> eval_mle;
};

// Public, verifier-reconstructed linear map. The callback writes L^T eq
// and returns the two public terms. Lanes need not fill a power of two.
struct StreamedRelation {
    enum class V8 { PerEndpoint, SharedRows };
    using Adjoint = std::function<PairFp3(std::span<const Fp3>, std::span<const Fp3>, const vector<PairFp3> &,
                                          const Hash &, ScratchTable<Fp3> &)>;
    using StreamedAdjointFactory = std::function<StreamedAdjointEval(
        std::span<const Fp3>, const Int8Folder &, const vector<Fp3> &, const vector<Fp3> &, const Hash &)>;
    using VerifierClaimsEval = std::function<StreamedVerifierClaims(
        std::span<const Fp3> /*r_s1*/, std::span<const Fp3> /*r_in*/, std::span<const Fp3> /*r_blk*/,
        Fp3 /*scale_data1*/, const Int8Folder &, const vector<Fp3> & /*mix_a*/,
        const vector<Fp3> & /*mix_d*/, const Hash & /*tr_s1_end*/)>;
    WorkloadShape shape;
    ConeDesc descriptor;
    ColumnBus bus;
    Adjoint transpose;
    StreamedAdjointFactory streamed_adjoint;
    VerifierClaimsEval verifier_claims;
    V8 v8;
    // Optional reproducible coins for an externally opened prefix. The
    // callback is prover-only. All other masks use the fresh proof seed.
    std::function<array<u8, 32>(int, std::span<const u32>)> prefix_coins;
    StreamedRelation(int k, int lanes, int rows, i64 max_l1, const array<u8, 32> &statement, Adjoint adj,
                     V8 mode = V8::PerEndpoint)
        : transpose(std::move(adj)), v8(mode) {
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
        Hash h(v8 == V8::SharedRows ? PC_WIRE_PREFIX "/streamed_relation/shared_v8/v1"
                                    : PC_WIRE_PREFIX "/streamed_relation/r20/v1");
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

    struct BlockFoldMeta {
        static constexpr int KB_COL = 18;
        static constexpr int M1_RINGS_COL = KB_COL * 6; // 108
        static constexpr int KB_BLK = 16;
        static constexpr int DIG_RINGS = KB_BLK * 6;    // 96
        static constexpr int PERIOD = PlanarHop0Layout::U_BLK_RINGS; // 2048

        int K = 0, T = 0, Rank = 0, B = 0, num_ports = 0;
        int cw = 0, rc_col = 0, blind_b4 = 0;
        int n_m1_ch = 0, n_y_ch = 0;
        int d_B = 0, n_s1_rounds = 0, n_s2_rounds = 0;

        int off_u1_digests = 0, off_u1_masks = 0;
        int off_u2_digests = 0, off_u2_g = 0, n_g_tri = 0, n_bus_limbs = 0, r_u2_g = 0;
        int off_ev8 = 0, r_ev8 = 0, off_ev5 = 0, r_ev5 = 0, off_p61_pre = 0, r_p61_pre = 12 * 5;
        int off_ev8_star = 0, r_ev8_star = 30 * 4;
        int off_m1_star = 0, r_m1_star = 0;
        int off_m1_mid_star = 0, r_m1_mid_star = 0;
        int off_dc_fold = 0, r_dc_fold = 0;
        int off_y_star = 0, r_y_star = 0;
        int off_y_mid_star = 0, r_y_mid_star = 0;
        int off_z_star = 0, r_z_star = 0;
        int off_r_star = 0, r_r_star = 0;
        int off_dc_one = 0, r_dc_one = 0;
        int off_dz4_one = 0, r_dz4_one = 0;
        int off_dr4_one = 0, r_dr4_one = 0;
        int off_v4_carries = 0, r_v4_carries = 16 * 5;
        int off_dz_v8_one = 0, r_dz_v8_one = 0;
        int off_p61_post = 0, r_p61_post = 6 * 5;

        PlanarHop0Layout h0{7, 64, 17, 1, 256, 65536, 64 * 64, false};

        BlockFoldMeta(const WorkloadShape &s, int ports) {
            K = s.K; T = s.T; Rank = s.Rank; B = s.B_blks; num_ports = ports;
            cw = 512 * Rank;
            rc_col = (cw / 64) * 5;
            blind_b4 = 2 * Rank;
            n_m1_ch = (K * M1_RINGS_COL + PERIOD - 1) / PERIOD;
            n_y_ch = (K * 12 + PERIOD - 1) / PERIOD;
            d_B = (B <= 1) ? 0 : int(std::bit_width(unsigned(B - 1)));
            n_s1_rounds = s.bits + 1;
            n_s2_rounds = 16 + d_B + 1;

            // 1. Section 1 (`u_1`, pre-`J`):
            off_u1_digests = 0;
            off_u1_masks = B * DIG_RINGS;
            h0.cw = cw;
            h0.blind_b4 = blind_b4;
            h0.shared_v8 = false;
            h0.r_u1_c = B * DIG_RINGS;
            h0.r_u1_masks = 5;
            h0.r_u1_raw = h0.r_u1_c + h0.r_u1_masks;
            h0.n_u1_blks = (h0.r_u1_raw + PERIOD - 1) / PERIOD;
            h0.r_u1_mid = h0.n_u1_blks * PlanarHop0Layout::U_BLK_KB * 6;
            h0.r_u1_top_tot = h0.r_u1_mid + PlanarHop0Layout::R_ROOT_BLIND;
            h0.r_u1_tot = h0.r_u1_raw + h0.r_u1_top_tot;

            // 2. Section 2 (`u_2`, post-`J`, pre-`Alpha`):
            h0.r_u2_start = h0.r_u1_tot;
            off_u2_digests = h0.r_u2_start;
            off_u2_g = off_u2_digests + B * DIG_RINGS;
            n_g_tri = K * (K + 1) / 2;
            n_bus_limbs = num_ports * K * 6;
            r_u2_g = ((n_g_tri + n_bus_limbs + 63) / 64) * 5;
            h0.r_u2_y = B * DIG_RINGS;
            h0.r_u2_g = r_u2_g;
            h0.r_u2_raw = h0.r_u2_y + h0.r_u2_g;
            h0.n_u2_blks = (h0.r_u2_raw + PERIOD - 1) / PERIOD;
            h0.r_u2_mid = h0.n_u2_blks * PlanarHop0Layout::U_BLK_KB * 6;
            h0.r_u2_blind = PlanarHop0Layout::R_ROOT_BLIND + PlanarHop0Layout::R_OTP_RINGS;
            h0.r_u2_tot = h0.r_u2_raw + h0.r_u2_mid + h0.r_u2_blind;

            // 3. Section 3 (`u_3`, post-Stage-2, pre-`c_b`):
            h0.r_u3_start = h0.r_u2_start + h0.r_u2_tot;
            off_ev8 = h0.r_u3_start;
            r_ev8 = B * 30;
            off_ev5 = off_ev8 + r_ev8;
            r_ev5 = B * 60;
            off_p61_pre = off_ev5 + r_ev5;
            h0.r_z_start = h0.r_u3_start;
            h0.r_z = r_ev8;
            h0.r_rfold_start = off_ev5;
            h0.r_rfold = r_ev5;
            h0.r_dv8_start = off_p61_pre;
            h0.r_dv8 = 0;
            h0.r_p61_carries_start = off_p61_pre;
            h0.r_p61_carries = r_p61_pre;
            h0.r_u3_raw = r_ev8 + r_ev5 + r_p61_pre;
            h0.n_u3_blks = (h0.r_u3_raw + PERIOD - 1) / PERIOD;
            h0.r_u3_mid = h0.n_u3_blks * PlanarHop0Layout::U_BLK_KB * 6;
            h0.r_u3_top_tot = h0.r_u3_mid + PlanarHop0Layout::R_ROOT_BLIND;
            h0.r_u3_tot = h0.r_u3_raw + h0.r_u3_top_tot;

            // 4. Section 4 (post-`u_3` / post-`c_b` single folded terminal block):
            h0.r_dc_start = h0.r_u3_start + h0.r_u3_tot;
            off_ev8_star = h0.r_dc_start;
            off_m1_star = off_ev8_star + r_ev8_star;
            r_m1_star = K * M1_RINGS_COL * 4;
            off_m1_mid_star = off_m1_star + r_m1_star;
            r_m1_mid_star = n_m1_ch * DIG_RINGS * 4;
            off_dc_fold = off_m1_mid_star + r_m1_mid_star;
            r_dc_fold = T * rc_col * 6;
            off_y_star = off_dc_fold + r_dc_fold;
            r_y_star = K * 12 * 4;
            off_y_mid_star = off_y_star + r_y_star;
            r_y_mid_star = (n_y_ch > 1) ? (n_y_ch * DIG_RINGS * 4) : 0;
            off_z_star = off_y_mid_star + r_y_mid_star;
            r_z_star = T * 1024 * 6;
            off_r_star = off_z_star + r_z_star;
            r_r_star = T * (8 * Rank) * 7;
            off_dc_one = off_r_star + r_r_star;
            r_dc_one = ((16 * T * 30 + 63) / 64) * 5;
            off_dz4_one = off_dc_one + r_dc_one;
            r_dz4_one = ((16 * T * 24 + 63) / 64) * 5;
            off_dr4_one = off_dz4_one + r_dz4_one;
            r_dr4_one = ((16 * T * 28 + 63) / 64) * 5;
            off_v4_carries = off_dr4_one + r_dr4_one;
            off_dz_v8_one = off_v4_carries + r_v4_carries;
            r_dz_v8_one = ((6 * T * 42 + 63) / 64) * 5;
            off_p61_post = off_dz_v8_one + r_dz_v8_one;
            h0.total_rings = off_p61_post + r_p61_post;
        }

        size_t compact_resident_bytes() const {
            // Compact `14`-bit `M*_1` + `i64` `D^(Z)*_C` + `i32` `Z*` + remaining `i8` rings:
            size_t m1_b = (size_t(K) * M1_RINGS_COL * 64 * 7) / 4;
            size_t dc_b = size_t(T) * rc_col * 64 * sizeof(i64);
            size_t z_b = size_t(T) * 65536 * sizeof(i32);
            size_t other_rings = size_t(h0.total_rings - r_m1_star - r_dc_fold - r_z_star);
            return m1_b + dc_b + z_b + other_rings * 64;
        }

        OuterCascadeSpec make_spec() const {
            OuterCascadeSpec sp;
            sp.r0_rings = h0.total_rings;
            constexpr int ms[] = {256, 36, 10, 5, 5, 5};
            auto &bank = sp.bank;
            bank.s1_rings = PlanarLibraBankLayout::coeff_rings(n_s1_rounds + n_s2_rounds, 2);
            bank.first_var.fill(0);
            int rc_cur = 0;
            for (;;) {
                int committed = bank.committed();
                rc_cur = sp.r0_rings;
                sp.steps.clear();
                for (int m : ms) {
                    int r = (rc_cur + m - 1) / m + 3;
                    if (sp.steps.empty())
                        r = ((r - 3 + 63) / 64) * 64 + 3;
                    int dz = m >= 6 ? 3 : 2;
                    int kb = (dz == 3) ? (m > 128 ? 18 : 17) : 10;
                    size_t i = sp.steps.size();
                    int vars = 3 + int(std::bit_width(unsigned(r - 1))) + int(std::bit_width(unsigned(m - 1)));
                    bank.first_var[i + 1] = bank.first_var[i] + vars;
                    sp.steps.push_back({m, r, kb, 6, dz});
                    rc_cur = PlanarStepInputLayout(m, r, kb, dz).total_active_rings + committed;
                }
                if (bank.committed() == committed) break;
            }
            int leaf_active = rc_cur + PlanarLibraBankLayout::R_S1_QUO + 2;
            sp.m_leaf = 5;
            sp.r_leaf = (leaf_active + sp.m_leaf - 1) / sp.m_leaf + 36;
            sp.kb_leaf = 20;
            sp.cdt_level = 11;
            sp.leaf_var = CdtGaussianSampler::variance_for_level(sp.cdt_level);
            sp.leaf_linf_bound = 14500000;
            size_t n_leaf_scalars = size_t(sp.r_leaf) * 64;
            sp.leaf_l2_sq_bound = (u128(sp.leaf_var) * u128(n_leaf_scalars) * 135ULL) / 100ULL;
            return sp;
        }
    };

    BlockFoldMeta block_fold_meta() const { return BlockFoldMeta(shape, int(bus.rows.size())); }

    // Resident representation of the first opening, excluding scratch.
    size_t witness_digit_bytes() const {
        if (v8 == V8::SharedRows)
            return block_fold_meta().compact_resident_bytes();
        return StreamedDigits::bytes(layout(), shape.K);
    }
    // The prover writes no scratch files. Callers that printed the old lower bound still build.
    size_t min_scratch_bytes() const { return 0; }
    PlanarHop0Layout layout() const {
        auto &s = shape;
        return {s.Rank, s.K, s.T, s.B_blks, s.R, s.m_padded, s.K * s.K + bus.entries(s.K),
                v8 == V8::SharedRows};
    }
    OuterCascadeSpec spec() const {
        if (v8 == V8::SharedRows)
            return block_fold_meta().make_spec();
        auto sp = make_planar_cascade_spec(layout(), shape.K, shape.bits + 1, 2);
        sp.kb_leaf = 20;
        return sp;
    }
    StreamedAdjointEval make_adjoint_eval(std::span<const Fp3> r, const Int8Folder &folder,
                                          const vector<Fp3> &a, const vector<Fp3> &d,
                                          const Hash &transcript) const {
        if (streamed_adjoint)
            return streamed_adjoint(r, folder, a, d, transcript);
        auto kw_ptr = std::make_shared<KroneckerAdjointWeights>(adjoint(r, folder, a, d, transcript));
        StreamedAdjointEval ev;
        ev.pub_terms = {kw_ptr->pub_in_term_a, kw_ptr->pub_in_term_d};
        ev.active_gate_sum = kw_ptr->active_gate_sum;
        ev.eq_lane = kw_ptr->eq_lane;
        const int lanes = shape.lanes, m = shape.m;
        ev.fill_block = [kw_ptr, lanes, m](int b, Fp3 scale, std::span<Fp3> out) {
            std::fill(out.begin(), out.end(), Fp3::zero());
            int base = b * 65536, end = std::min(m, base + 65536);
            if (base >= end) return;
            vector<Fp3> sc_lane(lanes);
            for (int k = 0; k < lanes; ++k) sc_lane[k] = scale * kw_ptr->eq_lane[k];
            int gate = base / lanes, k = base % lanes;
            for (int i = base; i < end; ++i) {
                out[i - base] = kw_ptr->adj_w[gate] * sc_lane[k];
                if (++k == lanes) { k = 0; ++gate; }
            }
        };
        ev.eval_mle = [kw_ptr, lanes, m](std::span<const Fp3> r_in, std::span<const Fp3> r_blk, Fp3 scale) {
            WitnessMleWeights wmle(lanes, m, kw_ptr->eq_lane, r_in, r_blk, scale);
            const int nt = (kw_ptr->n >= 4096) ? std::max(1, std::min(12, g_max_threads)) : 1;
            vector<Fp3> parts(nt, Fp3::zero());
            par_for(nt, [&](int tid) {
                Fp3 loc = Fp3::zero();
                int g0 = int(i64(kw_ptr->n) * tid / nt), g1 = int(i64(kw_ptr->n) * (tid + 1) / nt);
                for (int gate = g0; gate < g1; ++gate) {
                    Fp3 aw = kw_ptr->adj_w[gate];
                    if (!(aw == Fp3::zero()))
                        loc = loc + aw * wmle(gate);
                }
                parts[tid] = loc;
            });
            Fp3 acc = Fp3::zero();
            for (Fp3 p : parts) acc = acc + p;
            return acc;
        };
        return ev;
    }
    StreamedVerifierClaims eval_verifier_claims(
        std::span<const Fp3> r_s1, std::span<const Fp3> r_in, std::span<const Fp3> r_blk,
        Fp3 scale_data1, const Int8Folder &folder, const vector<Fp3> &a,
        const vector<Fp3> &d, const Hash &tr_s1_end) const {
        if (verifier_claims)
            return verifier_claims(r_s1, r_in, r_blk, scale_data1, folder, a, d, tr_s1_end);
        auto ev = make_adjoint_eval(r_s1, folder, a, d, tr_s1_end);
        StreamedVerifierClaims out;
        out.pub_terms = ev.pub_terms;
        out.active_gate_sum = ev.active_gate_sum;
        out.u1_mle = ev.eval_mle(r_in, r_blk, scale_data1);
        return out;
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
        Fp3 lanes_sum{};
        for (auto x : kw.eq_lane)
            lanes_sum = lanes_sum + x;
        kw.active_gate_sum = lanes_sum * sum_active_eq_prefix(s.n, low, high);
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
