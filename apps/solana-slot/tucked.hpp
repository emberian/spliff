#pragma once
#include "../../prover/apple-metal/split.hpp"
#include <spliff/libspliff.hpp>

// The packed Metal kernels and their adjoints work over p61. Keep that
// arithmetic private. A phase publishes a blinded R36 root of its p61
// commitment before any dependent challenges. At the field boundary,
// check both the R36 opening and the p61 sumcheck's initial equation.
namespace slot {
using namespace paired;

// Match the shared codec's 183-bit field encoding, including its
// canonical zero padding. Absorb the full reconstructed round in p61.
struct RowWire : paired::Wire {
    void field(F &x) {
        if (gpu) {
            BitWriter enc;
            enc.put_fp3_tight(x);
            data(enc.buf.data(), enc.buf.size());
        } else {
            array<u8, 23> buf;
            data(buf.data(), buf.size());
            BitReader dec(buf.data(), buf.size());
            require(dec.get_fp3_tight(x) && dec.at_exact_end(), "field encoding");
        }
    }
    void rounds(Messages &sc, int count) {
        for (int i = 0; i < count; ++i) {
            if (gpu) {
                field(sc.rounds.at(i).at0);
                field(sc.rounds.at(i).leading);
            } else {
                Round r{};
                field(r.at0);
                field(r.leading);
                r.at1 = sc.claim - r.at0;
                sc.rounds.push_back(r);
                sc.submit({});
            }
        }
    }
};
} // namespace slot

namespace slot::tucked {
using namespace paired;
using Bank = PlanarLibraBankLayout;
using Plan = PlanarHop0Layout;
using Root36 = array<u64, 6 * D>;
constexpr int rank = 20, planes = 10, blind61 = (rank + 28) * D;
constexpr int rootRings = rank * planes + Plan::R_ROOT_BLIND;
// A native column covers one half of the R36 key. Both halves of
// each ordered block get independent rotation challenges.
constexpr int fold_rows = 65536;
constexpr int heights61[] = {fold_rows, fold_rows, fold_rows, 32768};
constexpr int widths[] = {10, 7, 6, 5};
constexpr int fold_planes = 5;
static_assert(85LL * 85 * 85 * 85 * 85 / 2 > 32768LL * 65537);
// The response is a sum across all leaf columns. More columns shorten
// that sum's vector, at a cost of m*rank + m*m published rings.
constexpr int max_leaf_columns = 3;
static_assert(36 - rank - max_leaf_columns >= 11);
constexpr int depth = std::size(heights61);
constexpr int early = 3 + 2 * (depth - 1);
static_assert(D == 64 && rankFirst == rank && Q36 == (1ULL << 36) - 303);
static_assert(SPLIFF_WIRE_VERSION == 4 && Plan::R_CARRY_GRP == 5);
static_assert(std::size(widths) <= Bank::MAX_K0_STEPS);
// Each column uses at most one block of public key material.
constexpr int period36 = StreamMatrix36::SHARED_BLK_RINGS;
static_assert(rootRings <= period36 && Bank::U_LIBRA_RINGS <= period36 &&
              Plan::U_BLK_RINGS <= period36);
inline void one_period(int rings) { require(rings <= period36, "R36 column exceeds one block"); }

// Native verification uses the same coordinates for key pages,
// image blocks and execution planes. Preserve both Kronecker factors.
struct NativePoint : paired::Point {
    span<const F> coords;
    Weights within, page;
    // Number of leading rings contracted directly, outside Point::hi.
    int origin = 0;
    explicit NativePoint(span<const F> r) : paired::Point(r.first(6)), coords(r),
        within(build_eq_fp3(r.subspan(6, 11))), page(build_eq_fp3(r.subspan(17))) {}

#ifndef SPLIFF_ENABLE_METAL
    // Stream exactly the XOF ranges used by Projection::expand. Decode
    // the 64 low weights once for each output. The 32 byte differences
    // per ring need at most 67 bits before reducing modulo p61.
    void project_stream(const Hash &seed, Section z, span<const FR> y) {
        constexpr int chunk = 256;
        int n = z.n / D;
        require(int(y.size()) == projections && z.d == 1, "projection shape");
        Weights lut(projections * 8 * 256);
        for (int k = 0; k < projections; ++k) {
            F w[D];
            decode(dual(y[k]), w);
            for (int b = 0; b < 8; ++b) {
                auto v = lut.data() + (8 * k + b) * 256;
                for (int i = 1; i < 256; ++i)
                    v[i] = v[i & (i - 1)] + w[8 * b + std::countr_zero(unsigned(i))].times(32);
            }
        }
        Weights partial(ceildiv(n, chunk));
        par_for(partial.size(), [&](int task) {
            array<u64, 2> planes[projections][chunk];
            int first = task * chunk, len = std::min(n - first, chunk);
            for (int k = 0; k < projections; ++k)
                seed.get(planes[k], len * 16, 16ULL * (k * n + first));
            F acc{};
            for (int j = 0; j < len; ++j) {
                u128 a = 0, b = 0, c = 0;
                for (int k = 0; k < projections; ++k) {
                    auto [x, d] = planes[k][j];
                    for (int i = 0; i < 8; ++i) {
                        auto v = lut.data() + (8 * k + i) * 256;
                        auto pos = v[u8(x >> (8 * i))], neg = v[u8(d >> (8 * i))];
                        a += pos.a + P - neg.a;
                        b += pos.b + P - neg.b;
                        c += pos.c + P - neg.c;
                    }
                }
                acc = acc + scale(z, first + j) * F{fp61_reduce(a), fp61_reduce(b), fp61_reduce(c)};
            }
            partial[task] = acc;
        });
        for (F v : partial)
            value = value + v;
    }
#endif

    // Contract a sequence of evenly spaced pages with a possibly short
    // final page. Each column weight is independent of its page number.
    Weights pages(int base, int stride, int count, int length, span<const F> mix) const {
        base += origin;
        int first = base / period36, shift = base % period36;
        int tail = length - (count - 1) * period36;
        require(tail > 0 && tail <= period36, "native page tail");
        F sums[2]{};
        for (int i = 0; i < count - 1; ++i) {
            sums[0] = sums[0] + mix[i] * page[first + i * stride];
            if (shift)
                sums[1] = sums[1] + mix[i] * page[first + i * stride + 1];
        }
        Weights out(period36);
        for (int i = 0; i < period36; ++i) {
            int j = i + shift;
            F x = sums[j / period36];
            if (i < tail)
                x = x + mix[count - 1] * page[first + (count - 1) * stride + j / period36];
            out[i] = x * within[j % period36];
        }
        return out;
    }
};

inline void parameters(Hash &tr) {
    tr.put(PRIME61);
    tr.put(Q36);
    tr.put(period36);
    tr.put(heights61);
    tr.put(widths);
    tr.put(rank);
    tr.put(planes);
    tr.put(fold_planes);
    tr.put(blind61);
    tr.put(rootRings);
    tr.put(SPLIFF_WIRE_VERSION);
}

inline void blind85(i8 *dst, size_t n) {
    // Rejection keeps all 85 digits equiprobable.
    array<u8, 1024> buf;
    while (n) {
        arc4random_buf(buf.data(), buf.size());
        for (u8 b : buf)
            if (b != 255) {
                *dst++ = i8(int(b % 85) - 42);
                if (!--n)
                    return;
            }
    }
}

template <size_t N> void publish(Wire &w, Transcript &tr, array<u64, N> &v) {
    static_assert(N % 2 == 0);
    if (gpu) {
        BitWriter enc;
        enc.put_u36_vec(v.data(), N);
        w.data(enc.buf.data(), enc.buf.size());
    } else {
        array<u8, N * 36 / 8> packed;
        w.data(packed.data(), packed.size());
        BitReader dec(packed.data(), packed.size());
        require(dec.get_u36_vec(v.data(), N) && dec.at_exact_end(), "R36 root encoding");
    }
    tr.h.put(v);
}

// We commit one randomised inner image per phase. The actual images, their
// digit planes and the opening randomness stay in the hop-zero witness.
struct Phases {
    bool self_check = false;
    int omitted = 0;
    u8 columns = max_leaf_columns;
    void profile(Wire &wire, Transcript &tr) {
#ifdef SPLIFF_ENABLE_METAL
        if (auto requested = getenv("SLOT_LEAF_COLUMNS")) {
            require(std::string_view(requested) == "2" || std::string_view(requested) == "3",
                    "SLOT_LEAF_COLUMNS must be 2 or 3");
            columns = requested[0] - '0';
        }
#endif
        wire.data(&columns, 1);
        require(columns == 2 || columns == max_leaf_columns, "terminal profile");
        tr.h.put(columns);
    }
    StreamMatrix36 key{"solcap/slot/phase/v4", 0};
    vector<Root36> roots;
    vector<i8> digits;
    struct Claim61 {
        Weights y;
        vector<int> roots;
        F target{};
    };
    vector<Claim61> claims;
    void start() { claims.emplace_back(); }
    void finish(F difference) { claims.back().target = difference; }
};

} // namespace slot::tucked
#include "layer.hpp"

namespace slot::tucked {
struct Phase {
    vector<Layer> layers;
    int start, offset, index = -1;
    Matrix *matrix;
    Values image;
    Phase(Keys &keys, paired::Layout &layout, int first) : start(first) {
        while (layout.size - start + blind61 > Layer::page) {
            layers.emplace_back(keys, layout, start);
            start = layers.back().images.off;
        }
        offset = layout.take(blind61, 1).off;
        matrix = &keys.get(rank, (layout.size - start) / D);
    }

    void send(Phases &ph, Data &x, Wire &wire, Transcript &tr) {
        index = int(ph.roots.size());
        auto &root = ph.roots.emplace_back();
#ifdef SPLIFF_ENABLE_METAL
        for (const auto &layer : layers)
            layer.send(x);
        randomDigits(x.p + offset, blind61);
        image = commit(*matrix, x, start);
        size_t first = ph.digits.size();
        ph.digits.resize(first + rootRings * D);
        i8 *dst = ph.digits.data() + first;
        for (int i = 0; i < rank; ++i) {
            i64 poly[D];
            for (int j = 0; j < D; ++j) {
                u64 v = image[i * D + j];
                poly[j] = i64(v) - (v > P / 2 ? i64(P) : 0);
            }
            pack_ring_planar_i64(poly, planes, dst + i * planes * D);
        }
        blind85(dst + rank * planes * D, Plan::R_ROOT_BLIND * D);
        Values out;
        ph.key.commit_cols_fast_slots(dst, rootRings * D, 1, rootRings, 6, out);
        std::copy(out.begin(), out.end(), root.begin());
#else
        (void)x;
#endif
        publish(wire, tr, root);
    }

    // Retain the wire index even when a root opens in a later reduction.
    // The verifier checks the claimed value in the exact integer bridge.
    void bind(Phases &ph, System &eq) const {
        for (const auto &layer : layers)
            layer.bind(eq);
        auto y = eq.random(rank * D);
        auto &claim = ph.claims.back();
        claim.roots.push_back(index);
        claim.y.insert(claim.y.end(), y.begin(), y.end());
        vector<FR> adj(rank);
        for (int i = 0; i < rank; ++i)
            adj[i] = spectra(y.data() + i * D);
#ifndef SPLIFF_ENABLE_METAL
        eq.point->key(*matrix, {start, matrix->n * D, 1}, adj);
#else
        DotFp3 dot;
        for (int i = 0; i < rank * D; ++i)
            dot.add(y[i], image[i]);
        claim.target = claim.target + dot.sum();
        eq.rhs = eq.rhs + dot.sum();
        par_for(matrix->n, [&](int i) {
            FR acc{};
            for (int k = 0; k < rank; ++k)
                mac(acc, matrix->at(k, i), adj[k], true);
            F row[D];
            decode(acc, row);
            for (int j = 0; j < D; ++j) {
                auto &q = eq.q[start + D * i + j];
                q = q + row[j];
            }
        });
#endif
    }
};

// The last native fold lands directly in the three libspliff sections.
// u1 holds T and the linear mask, u2 the evaluations, u3 the folded
// digits and earlier images. The three carry chains follow u3 so their
// weights are drawn only once the first cascade commitment binds them.
struct Cap {
    Plan h{0, 0, 0, 0, 0, 0, 0};
    OuterCascadeSpec spec;
    // Reuse only the public page and limb tables between resident proofs.
    // The masks, seed, digit planes and response belong to this instance.
    // libspliff uses the final key in the vector for the leaf equations,
    // so the cache must have precisely the selected number of hops.
    static const OuterPublicKeys &public_keys(int columns) {
        require(columns == 2 || columns == max_leaf_columns, "terminal columns");
        static thread_local const OuterPublicKeys keys(std::size(widths), gpu);
        return keys;
    }
    const OuterPublicKeys &pk;
    SuccinctProofWire proof;
    vector<i8> w, bank;
    vector<LibraMaskK0> masks;
    Digest seed{};
    int images, carries;
    Cap(int nt, int ne, int nz, int columns) : pk(public_keys(columns)) {
        constexpr int block = Plan::U_BLK_RINGS, mid = Plan::U_BLK_KB * 6;
        require(nt % (D * limbs) == 0 && ne % (D * limbs) == 0 && nz % (2 * D) == 0,
                "terminal plane alignment");
        h.r_u1_raw = nt / (D * limbs) * planes;
        h.n_u1_blks = ceildiv(h.r_u1_raw, block);
        h.r_u1_mid = h.n_u1_blks * mid;
        h.r_u1_top_tot = h.r_u1_mid + Plan::R_ROOT_BLIND;
        h.r_u1_tot = h.r_u1_raw + h.r_u1_top_tot;
        h.r_u2_start = h.r_u1_tot;
        h.r_u2_tot = ne / (D * limbs) * planes + h.r_u2_blind;
        h.r_u3_start = h.r_u2_start + h.r_u2_tot;
        images = h.r_u3_start + nz / (2 * D) * fold_planes;
        h.r_u3_raw = images - h.r_u3_start + early * rootRings;
        h.n_u3_blks = ceildiv(h.r_u3_raw, block);
        h.r_u3_mid = h.n_u3_blks * mid;
        h.r_u3_top_tot = h.r_u3_mid + Plan::R_ROOT_BLIND;
        h.r_u3_tot = h.r_u3_raw + h.r_u3_top_tot;
        carries = h.r_u3_start + h.r_u3_tot;
        // The library opens u3 on the flat rings below r_dc_start.
        h.r_dc_start = carries;
        h.r_p61_carries_start = carries;
        h.r_p61_carries = 3 * Plan::R_CARRY_GRP;
        h.total_rings = carries + h.r_p61_carries;

        // Only active K0 rounds enter this bank. The native p61 masks
        // are already in the exact bridge. The rounded bank size affects
        // subsequent heights, so solve the small monotone recurrence.
        spec.r0_rings = h.total_rings;
        auto &masks_layout = spec.bank;
        masks_layout.s1_rings = 0;
        masks_layout.first_var.fill(0);
        int n;
        for (;;) {
            int reserved = masks_layout.committed();
            n = h.total_rings;
            spec.steps.clear();
            auto hops = span(widths).first(pk.hop_keys.size());
            for (int m : hops) {
                int r = ceildiv(n, m) + 3;
                int kb = spec.steps.empty() ? 22 : rank;
                int dz = m >= 12 ? 3 : 2;
                size_t i = spec.steps.size();
                int count = 3 + lg(r) + lg(m);
                require(count <= Bank::capacity(i), "Libra capacity");
                masks_layout.first_var[i + 1] = masks_layout.first_var[i] + count;
                spec.steps.push_back({m, r, kb, 6, dz});
                PlanarStepInputLayout step(m, r, kb, dz);
                require(r * D <= fold_rows, "R36 fold height");
                one_period(step.u_pre_rings);
                one_period(step.u_post_rings);
                n = step.total_active_rings + reserved;
            }
            auto &offset = masks_layout.first_var;
            std::fill(offset.begin() + spec.steps.size() + 1, offset.end(), offset[spec.steps.size()]);
            if (reserved == masks_layout.committed())
                break;
        }
        spec.m_leaf = columns;
        spec.kb_leaf = rank;
        spec.r_leaf = ceildiv(n + Bank::R_S1_QUO + 2, spec.m_leaf) + 36;
        one_period(h.r_u1_top_tot);
        one_period(h.r_u2_tot);
        one_period(h.r_u3_top_tot);
        require(spec.r_leaf * D <= fold_rows, "R36 leaf height");
        spec.cdt_level = 11;
        spec.leaf_var = CdtGaussianSampler::variance_for_level(spec.cdt_level);
        spec.leaf_linf_bound = 14500000;
        spec.leaf_l2_sq_bound = u128(spec.leaf_var) * spec.r_leaf * D * 135 / 100;
        if (!gpu)
            return;
        seed = os_urandom_32();
        w.resize(h.total_rings * D);
        bank.resize(masks_layout.total() * D);
        for (auto &s : spec.steps)
            masks.emplace_back(3 + lg(s.r_col) + lg(s.m_cols), seed, 100 + int(masks.size()));
        masks_layout.pack(masks, bank);
        blind85(bank.data() + masks_layout.blind_offset() * D, Bank::R_ULIB_LHL * D);
        Hash otp("solcap/slot/libra-otp/v4");
        otp.put(seed);
        pack_otp_7coords_planar(otp, bank.data() + masks_layout.otp_offset() * D);
        Values out;
        pk.root_ulibra.commit_cols_fast_slots(bank.data(), masks_layout.committed() * D, 1,
                                              masks_layout.committed(), 10, out);
        std::copy(out.begin(), out.end(), proof.u_libra.begin());
    }

    // U selects the first m independent blinding coordinates in each
    // column. Check that the remaining coordinates span every T coordinate over
    // each of the eight fields. The two cancellation rings are data.
    void check_blinding() const {
        // For both profiles check a sufficient common subset of the
        // free blinding rings, disjoint from all evaluation columns.
        constexpr int free_cols = 36 - max_leaf_columns;
        using Row = array<K0_36, free_cols>;
        vector<array<Row, rank>> a(8);
        for (int k = 0; k < rank; ++k)
            for (int j = 0; j < free_cols; ++j) {
                u64 raw[D];
                pk.leaf_key.expand_poly(k, spec.r_leaf - free_cols + j, raw);
                for (int s = 0; s < 8; ++s)
                    std::copy_n(raw + 8 * s, 8, a[s][k][j].c.data());
            }
        for (auto &slot : a) {
            int row = 0;
            for (int j = 0; j < free_cols && row < rank; ++j) {
                int pivot = row;
                while (pivot < rank && slot[pivot][j] == K0_36{})
                    ++pivot;
                if (pivot == rank)
                    continue;
                std::swap(slot[row], slot[pivot]);
                for (int i = row + 1; i < rank; ++i)
                    for (int k = j + 1; k < free_cols; ++k)
                        slot[i][k] = slot[i][k] * slot[row][j] - slot[row][k] * slot[i][j];
                ++row;
            }
            require(row == rank, "leaf blinding span");
        }
    }

    // R36 is a product of fields. Check the actual leaf challenges in
    // all eight factors using the library's Schnorr expansion.
    void check_units() const {
        Hash xof(PC_WIRE_PREFIX "/schnorr_leaf_c/v4");
        xof.put(proof.leaf_chal_seed);
        for (int j = 0; j < spec.m_leaf; ++j) {
            auto c = sample_challenge_c64(xof, "leaf_c", j);
            u64 poly[D];
            for (int k = 0; k < D; ++k)
                poly[k] = q36_from_signed(c[k]);
            for (auto v : ring36().poly_to_slots_k0(poly))
                require(!(v == K0_36{}), "nonunit leaf challenge");
        }
    }

    // T, E and the mask are centered p61 values in four signed
    // base-65536 limbs. The short fold has two limbs. Recompose each
    // integer once before changing radix, including negative carries.
    void pack(const Data &x, Section src, int dst, int count) {
        require(src.off + src.len() <= int(x.n), "terminal plane range");
        par_for(src.n / D, [&](int r) {
            i64 v[D]{};
            for (int limb = src.d - 1; limb >= 0; --limb) {
                auto p = x.p + src.off + (r * src.d + limb) * D;
                for (int j = 0; j < D; ++j)
                    v[j] = v[j] * 65536 + p[j];
            }
            pack_ring_planar_i64(v, count, w.data() + (dst + count * r) * D);
        });
    }
    void pre(const Data &x, int n, Wire &wire, Transcript &tr) {
        tr.h.put(h.total_rings);
        tr.h.put(spec.bank.first_var);
        tr.h.put(spec.bank.committed());
        for (auto step : spec.steps) {
            tr.h.put(step.m_cols);
            tr.h.put(step.r_col);
            tr.h.put(step.kb);
            tr.h.put(step.kb0);
            tr.h.put(step.dz);
        }
        tr.h.put(spec.m_leaf);
        tr.h.put(spec.kb_leaf);
        tr.h.put(spec.r_leaf);
        tr.h.put(spec.cdt_level);
        tr.h.put(spec.leaf_var);
        tr.h.put(spec.leaf_linf_bound);
        tr.h.put(spec.leaf_l2_sq_bound);
        if (gpu) {
            pack(x, {0, n / limbs, limbs}, 0, planes);
            commit_two_tier_planar(pk.root_u1_blk, pk.root_u1, 0, h.r_u1_raw, h.n_u1_blks, h.r_u1_mid,
                                   h.r_u1_top_tot, "solcap/slot/pre/v4", seed, w, proof.u1_pre_j);
        }
        publish(wire, tr, proof.u1_pre_j);
        publish(wire, tr, proof.u_libra);
    }
    void post(const Data &x, Section e, Wire &wire, Transcript &tr) {
        if (gpu) {
            pack(x, e, h.r_u2_start, planes);
            i8 *p = w.data() + (h.r_u3_start - h.r_u2_blind) * D;
            blind85(p, Plan::R_ROOT_BLIND * D);
            Hash otp("solcap/slot/otp/v4");
            otp.put(seed);
            pack_otp_7coords_planar(otp, p + Plan::R_ROOT_BLIND * D);
            Values out;
            pk.root_u2.commit_cols_fast_slots(w.data() + h.r_u2_start * D, h.r_u2_tot * D, 1, h.r_u2_tot,
                                              6, out);
            std::copy(out.begin(), out.end(), proof.u2_post_j.begin());
        }
        publish(wire, tr, proof.u2_post_j);
    }

    void folded(const Data &x, Section z, const Phases &ph, Wire &wire, Transcript &tr) {
        require(ph.roots.size() == early && ph.claims.size() == depth, "phase count");
        if (gpu) {
            pack(x, z, h.r_u3_start, fold_planes);
            std::copy(ph.digits.begin(), ph.digits.end(), w.begin() + images * D);
            commit_two_tier_planar(pk.root_u3_blk, pk.root_u3, h.r_u3_start, h.r_u3_raw, h.n_u3_blks,
                                   h.r_u3_mid, h.r_u3_top_tot, "solcap/slot/fold/v4", seed, w,
                                   proof.u3_post_s1);
        }
        publish(wire, tr, proof.u3_post_s1);
    }

    // Locally fixed lengths and previously transmitted roots replace the
    // generic cone header. All residues, padding and Rice parameters are
    // decoded by the same canonical library codec.
    void encode(Wire &wire) const {
        BitWriter b;
        b.put_u36_vec(proof.hop0_lifts.data(), proof.hop0_lifts.size());
        for (const auto &hop : proof.hops) {
            b.put_u36_vec(hop.u_pre.data(), hop.u_pre.size());
            for (const auto &round : hop.rounds)
                b.put_round_k0_elided(round);
            b.put_u36_vec(hop.u_post.data(), hop.u_post.size());
        }
        b.put_u36_vec(proof.leaf_s1_lifts.data(), proof.leaf_s1_lifts.size());
        b.put_u36_vec(proof.leaf_t.data(), proof.leaf_t.size());
        b.put_u36_vec(proof.leaf_z_eval.data(), proof.leaf_z_eval.size());
        b.put_bytes(proof.leaf_chal_seed.data(), 32);
        size_t prefix = b.buf.size();
        b.put_golomb_rice(proof.z_terminal.data(), proof.z_terminal.size());
        if (getenv("SLOT_PROFILE"))
            fprintf(stderr, "native %zu B, R36 %zu B, response %zu B (%d rings from %d)\n", wire.pos,
                    prefix, b.buf.size() - prefix, spec.r_leaf, h.total_rings);
        wire.data(b.buf.data(), b.buf.size());
    }

    void decode_wire(Wire &wire) {
        BitReader b(wire.buf.data() + wire.pos, wire.buf.size() - wire.pos);
        auto read = [&](auto &x) { require(b.get_u36_vec(x.data(), x.size()), "R36 encoding"); };
        read(proof.hop0_lifts);
        for (auto &s : spec.steps) {
            auto &hop = proof.hops.emplace_back();
            hop.u_pre.resize(6 * D);
            hop.u_post.resize(6 * D);
            read(hop.u_pre);
            hop.rounds.resize(3 + lg(s.r_col) + lg(s.m_cols));
            for (auto &round : hop.rounds)
                require(b.get_round_k0_elided(round), "R36 sumcheck round");
            read(hop.u_post);
        }
        read(proof.leaf_s1_lifts);
        proof.leaf_t.resize(spec.m_leaf * spec.kb_leaf * D);
        proof.leaf_z_eval.resize((spec.m_leaf * spec.m_leaf * 8 - 1) * 8);
        read(proof.leaf_t);
        read(proof.leaf_z_eval);
        proof.z_terminal.resize(spec.r_leaf * D);
        require(b.get_bytes(proof.leaf_chal_seed.data(), 32) &&
                    b.get_golomb_rice(proof.z_terminal.data(), proof.z_terminal.size()) &&
                    b.at_exact_end(),
                "R36 terminal encoding");
        wire.pos = wire.buf.size();
    }
};
} // namespace slot::tucked
