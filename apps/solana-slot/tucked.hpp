#pragma once
#include "../../prover/apple-metal/split.hpp"
#include <spliff/outer_pcs.hpp>

// The same generated p61-prefix adapter as the RV64 prover. Only the
// CUDA writer instantiates its device workspace. Both readers use the
// host code and derive their parameters from the public shape.
using spliff::i8, spliff::u8, spliff::u16, spliff::u32, spliff::i32,
      spliff::i64, spliff::u64, spliff::u128, spliff::i128;
inline double ms() { return spliff::now_ms(); }
#define RV_RUNS
#ifdef SLOT_CUDA
#define RV_DISCRETE
#endif
#include "compact36.hpp"
#undef RV_RUNS
#ifdef SLOT_CUDA
#undef RV_DISCRETE
#endif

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
constexpr int rank = 20, blind61 = (rank + 28) * D;
// A native column covers one half of the R36 key. Both halves of
// each ordered block get independent rotation challenges.
constexpr int fold_rows = 65536, page_rings = fold_rows / D;
// The next witness contains many four-limb T and E images. Pair
// adjacent pages in its column fold without changing the page key
// used to bind the original block images.
constexpr int heights61[] = {fold_rows, 2 * fold_rows, fold_rows, 32768};
constexpr int depth = std::size(heights61);
constexpr int early = 3 + 2 * (depth - 1);
constexpr int period36 = StreamMatrix36::SHARED_BLK_RINGS;
static_assert(D == 64 && rankFirst == rank && Q36 == compact36::Q36);
static_assert(PRIME61 == compact36::P && compact36::cols[4] == 3);
static_assert(compact36::LeafRank == 27 && compact36::Wide == 12);

#ifndef SPLIFF_ENABLE_METAL
extern "C" void slot_projection_xof(const blake3_hasher *, void *, size_t, uint64_t);
#endif

// Native verification uses the same coordinates for key pages,
// image blocks and execution planes. Preserve both Kronecker factors.
struct NativePoint : paired::Point {
    span<const F> coords;
    Weights within, page;
    // Number of leading rings contracted directly, outside Point::hi.
    int origin = 0;
    explicit NativePoint(span<const F> r) : paired::Point(r.first(6)), coords(r),
        within(build_eq_fp3(r.subspan(6, 10))), page(build_eq_fp3(r.subspan(16))) {}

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
#if defined(__AVX2__)
        // Thirty-two positive and negative byte lookups per ring. Store
        // the low 56 bits of each coordinate in independent SIMD lanes.
        // The fourth lane packs their high five bits into 16-bit fields.
        // A bias of 1024 prevents borrowing between those fields because
        // 32 * 31 = 992. Each signed low sum fits in 61 bits.
        using Packed = u64 __attribute__((vector_size(32)));
        constexpr u64 mask = (1ULL << 56) - 1;
        static_assert(projections == 4);
        auto packed = std::make_unique_for_overwrite<Packed[]>(lut.size());
        for (size_t i = 0; i < lut.size(); ++i) {
            F t = lut[i];
            packed[i] = Packed{t.a & mask, t.b & mask, t.c & mask,
                               (t.a >> 56) | ((t.b >> 56) << 16) | ((t.c >> 56) << 32)};
        }
#endif
        Weights partial(ceildiv(n, chunk));
        par_for(partial.size(), [&](int task) {
            array<u64, 2> planes[projections][chunk];
            int first = task * chunk, len = std::min(n - first, chunk);
            for (int k = 0; k < projections; ++k)
                slot_projection_xof(&seed.h, planes[k], len * 16, 16ULL * (k * n + first));
            F acc{};
            for (int j = 0; j < len; ++j) {
#if defined(__AVX2__)
                Packed sum{0, 0, 0, 0x040004000400ULL};
                for (int k = 0; k < projections; ++k) {
                    auto [x, d] = planes[k][j];
                    for (int i = 0; i < 8; ++i) {
                        auto v = packed.get() + (8 * k + i) * 256;
                        sum += v[u8(x >> (8 * i))] - v[u8(d >> (8 * i))];
                    }
                }
                auto coord = [&](int i) {
                    i64 high = i64((sum[3] >> (16 * i)) & 65535) - 1024;
                    return fp61_from_signed(i64(sum[i]) + i128(high) * (i128(1) << 56));
                };
                acc = acc + scale(z, first + j) * F{coord(0), coord(1), coord(2)};
#else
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
#endif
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
        require(stride == 1 || stride == 2, "native page stride");
        int width = page_rings * stride;
        int first = base / page_rings, shift = base % page_rings;
        int tail = length - (count - 1) * width;
        require(tail > 0 && tail <= width, "native page tail");
        F sums[3]{};
        for (int i = 0; i < count - 1; ++i)
            for (int j = 0; j < stride + (shift != 0); ++j)
                sums[j] = sums[j] + mix[i] * page[first + i * stride + j];
        Weights out(width);
        for (int i = 0; i < width; ++i) {
            int j = i + shift;
            F x = sums[j / page_rings];
            if (i < tail)
                x = x + mix[count - 1] * page[first + (count - 1) * stride + j / page_rings];
            out[i] = x * within[j % page_rings];
        }
        return out;
    }
};

inline void parameters(Hash &tr) {
    tr.put(PRIME61);
    tr.put(Q36);
    tr.put(period36);
    tr.put(page_rings);
    tr.put(heights61);
    tr.put(rank);
    tr.put(blind61);
    tr.put(compact36::Root);
    tr.put(compact36::Blind);
    tr.put(compact36::cols);
    tr.put(compact36::ranks);
    tr.put(compact36::planes);
    tr.put(compact36::Wide);
    tr.put(compact36::LeafBlind);
}

#ifdef SLOT_CUDA
inline double cap_ms;
inline void start_device() {
    static thread_local compact36::Device device(dev::device().module, cap_ms);
    cap_ms = 0;
}
#endif

// All offsets refer to one append-only vector. First come the blinded
// p61 images in wire order, then the last sumcheck's T, mask, E and Z.
// The first dependent challenge always sees the entire encoded root.
struct Phases {
    int omitted = 0, bound = 0;
    bool self_check = false;
    compact36::Opening proof;
    // Five balanced base-7225 limbs fit every centered p61 scalar and
    // map exactly to ten base-85 digits in the shared two-plane codec.
    static constexpr int base = 85 * 85, digits61 = 5;
    static constexpr int image_length = rank * D * digits61;
    static void split(i64 v, i32 *dst) {
        for (int i = 0; i < digits61; ++i) {
            int d = int(v % base);
            d += d < -base / 2 ? base : d > base / 2 ? -base : 0;
            dst[i] = d;
            v = (v - d) / base;
        }
        require(v == 0, "p61 image range");
    }
    void profile(Wire &wire, Transcript &tr) {
        u8 columns = compact36::cols[4];
        wire.fixed(columns);
        tr.h.put(columns);
#ifdef SLOT_CUDA
        start_device();
#endif
        if (gpu)
            proof.coins.seed.put(os_urandom_32());
    }
    void seal(const i32 *x, int n, int planes, Wire &wire, Transcript &tr) {
        require(n > 0 && n % D == 0, "R36 prefix alignment");
        array<u8, compact36::Opening::rootBytes> root{};
        if (!gpu)
            wire.data(root.data(), root.size());
        proof.append(gpu, x, n, bound, planes, root.data());
        if (gpu)
            wire.data(root.data(), root.size());
        tr.h.put(bound);
        tr.h.put(n);
        tr.h.put(planes);
        tr.h.put(root);
        bound += n;
    }
    void fields(const Data &x, Section s, Wire &wire, Transcript &tr) {
        require(s.d == limbs && s.n % D == 0, "field prefix extent");
        vector<i32> data(gpu ? s.n * digits61 : 0);
        if (gpu) {
            par_for(s.n / D, [&](int r) {
                for (int j = r * D; j < (r + 1) * D; ++j) {
                    i64 v = 0;
                    for (int k = limbs; k-- > 0;)
                        v = 65536 * v + x.p[s.ix(j) + k * D];
                    split(v, data.data() + j * digits61);
                }
            });
        }
        seal(data.data(), s.n * digits61, 2, wire, tr);
    }
    // Five signed digits span the entire two-limb reset, including
    // the negative carry in its high limb.
    static constexpr int short_digits = 5;
    static_assert(85LL * 85 * 85 * 85 * 85 / 2 > 32768LL * 65537);
    void folded(const Data &x, Section z, Wire &wire, Transcript &tr) {
        require(z.d == 2 && z.n % D == 0, "short fold extent");
        vector<i32> data(gpu ? z.n * short_digits : 0);
        if (gpu)
            par_for(z.n / D, [&](int r) {
                for (int j = r * D; j < (r + 1) * D; ++j) {
                    int i = z.ix(j);
                    i8 d[short_digits];
                    decomp_base85(x.p[i] + 65536LL * x.p[i + D], short_digits, d);
                    std::copy_n(d, short_digits, data.data() + j * short_digits);
                }
            });
        seal(data.data(), z.n * short_digits, 1, wire, tr);
    }
    int rings() const {
        auto &last = proof.list.back();
        return (last.start + last.len) / D + compact36::Aux + compact36::Pad;
    }
    // The last 51 free rings do not enter the data or mask evaluation.
    // Check the rank of that submatrix in all eight field factors.
    void check_blinding() const {
        namespace c = compact36;
        constexpr int rows = c::LeafRank, cols = c::LeafBlind;
        int n = rings();
        for (int i = 0; i < int(std::size(c::cols)); ++i) {
            c::Layout l(i, n, c::cols[i], c::ranks[i], c::planes[i]);
            n = l.next;
            if (!l.leaf)
                continue;
            vector<array<c::Slots, cols>> a(rows);
            require(l.n >= cols && l.rank == rows, "leaf dimensions");
            for (int k = 0; k < rows; ++k)
                for (int j = 0; j < cols; ++j)
                    a[k][j] = c::Key::generate(l.id, k, l.n - cols + j);
            for (int slot = 0; slot < 8; ++slot) {
                int r = 0;
                for (int j = 0; j < cols && r < rows; ++j) {
                    int pivot = r;
                    while (pivot < rows && a[pivot][j][slot] == c::K{})
                        ++pivot;
                    if (pivot == rows)
                        continue;
                    if (pivot != r)
                        std::swap(a[pivot], a[r]);
                    for (int k = r + 1; k < rows; ++k)
                        for (int t = j + 1; t < cols; ++t)
                            a[k][t][slot] = a[k][t][slot] * a[r][j][slot] -
                                            a[r][t][slot] * a[k][j][slot];
                    ++r;
                }
                require(r == rows, "leaf blinding span");
            }
            return;
        }
        throw std::runtime_error("missing leaf");
    }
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
        index = int(ph.proof.list.size());
        require(index < early && ph.bound == index * Phases::image_length, "phase order");
        array<i32, Phases::image_length> digits;
#ifdef SPLIFF_ENABLE_METAL
        for (const auto &layer : layers)
            layer.send(x);
        randomDigits(x.p + offset, blind61);
#ifdef SLOT_CUDA
        SlotBuffers::publish(x, offset, blind61);
#endif
        image = commit(*matrix, x, start);
        for (int i = 0; i < rank * D; ++i) {
            i64 v = i64(image[i]) - (image[i] > P / 2 ? i64(P) : 0);
            Phases::split(v, digits.data() + i * Phases::digits61);
        }
#else
        (void)x;
#endif
        ph.seal(gpu ? digits.data() : nullptr, digits.size(), 2, wire, tr);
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
#ifdef SLOT_CUDA
        Weights partial(eq.images.transposed() ? matrix->n * D : 0);
#endif
        par_for(matrix->n, [&](int i) {
            FR acc{};
            for (int k = 0; k < rank; ++k)
                mac(acc, matrix->at(k, i), adj[k], true);
            F row[D];
            decode(acc, row);
#ifdef SLOT_CUDA
            if (!partial.empty()) {
                std::copy_n(row, D, partial.data() + D * i);
                return;
            }
#endif
            for (int j = 0; j < D; ++j) {
                auto &q = eq.q[start + D * i + j];
                q = q + row[j];
            }
        });
#ifdef SLOT_CUDA
        if (!partial.empty())
            eq.images.add(start, partial);
#endif
#endif
    }
};

// A phase's contribution to the initial claim is disclosed only as
// a difference. Bind these differences by independent Fp3 weights after
// the last fold root, including every limb of each original image.
inline void finish(Phases &ph, System &eq, Section z, RowWire &wire, Transcript &tr) {
    constexpr int start = early * Phases::image_length;
    require(ph.proof.list.size() == early + 3 && ph.claims.size() == depth &&
                z.off % (D * limbs) == 0 && z.off + z.len() == int(eq.q.size()), "terminal layout");
    Weights q(ph.bound);
    auto weights = [&](int dst, F a) {
        for (int k = 0; k < Phases::digits61; ++k) {
            q[dst + k] = a;
            a = a.times(Phases::base);
        }
    };
    // The last T, mask and E are linear in the recomposed value. Check
    // this for every original limb, then change radix on both sides.
    Section fields{0, z.off / limbs};
    int end = start + fields.n * Phases::digits61;
    require(end + z.n * Phases::short_digits == ph.bound, "terminal coefficient count");
    for (int j = 0; j < fields.n; ++j) {
        int i = fields.ix(j);
        F a = eq.q[i];
        weights(start + j * Phases::digits61, a);
        for (int k = 1; k < limbs; ++k) {
            a = a.times(65536);
            require(a == eq.q[i + k * D], "terminal limb weight");
        }
    }
    for (int j = 0; j < z.n; ++j) {
        int i = z.ix(j);
        F a = eq.q[i];
        require(a.times(65536) == eq.q[i + D], "reset limb weight");
        for (int k = 0; k < Phases::short_digits; ++k) {
            q[end + j * Phases::short_digits + k] = a;
            a = a.times(85);
        }
    }
    array<bool, early> used{};
    F rhs = eq.rhs;
    for (auto &claim : ph.claims) {
        F rho = eq.rng.field();
        rhs = rhs + rho * claim.target;
        require(claim.y.size() == claim.roots.size() * rank * D, "phase weights");
        for (size_t i = 0; i < claim.roots.size(); ++i) {
            int idx = claim.roots[i];
            require(idx >= 0 && idx < early && !used[idx], "phase index");
            used[idx] = true;
            for (int j = 0; j < rank * D; ++j)
                weights(idx * Phases::image_length + j * Phases::digits61,
                        claim.y[i * rank * D + j] * rho);
        }
    }
    require(std::all_of(used.begin(), used.end(), [](bool x) { return x; }), "unopened phase");
    if (ph.self_check)
        ph.check_blinding();
    size_t native = wire.pos;
    int attempts = ph.proof.finish(gpu, tr.h.digest(), q, rhs, wire.buf, wire.pos);
#ifdef SLOT_CUDA
    slot_attempts = attempts;
#else
    (void)attempts;
#endif
    if (getenv("SLOT_PROFILE"))
        fprintf(stderr, "native %zu B, R36 %zu B, %d input rings\n", native, wire.pos - native,
                ph.rings());
}
} // namespace slot::tucked
