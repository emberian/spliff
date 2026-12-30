#pragma once
#include "slot_layout.hpp"
#include "slot_cascade.hpp"
#include "bridge_row.hpp"
#include "packed_commit.hpp"
#include "block36.hpp"
#include "lookup.hpp"
#include "shred_row.hpp"
#include "poh_row.hpp"
#include "muldiv_row.hpp"
#include "execution_adjoint.hpp"
#include "memory_adjoint.hpp"
#include "edwards_adjoint.hpp"
#ifndef SPLIFF_ENABLE_METAL
#include <future>
#endif

// The R36 block images cover the B4 witness, its folded equations
// and the additional ledger and arithmetic rows. The full local transcript remains private.
namespace slot {

using namespace paired;

// Pull a random multilinear row through the fee and Edwards descriptors. The two
// tied inputs removed to fit CONE1 are private here, so restore both checks
// in separate virtual rows. Unused copies are valid all-zero inputs.
inline void cone_weights(const ConeDesc &d, F *w, F *extra, F &constant) {
    Weights adj(d.total_wires());
    for (u32 i = 0; i < d.n; i++)
        adj[d.v_rows[i]] = adj[d.v_rows[i]] + w[i];
    for (int i = int(d.ops.size()) - 1; i >= 0; --i) {
        const auto &op = d.ops[i];
        for (int j = 0; j < op.count; j++) {
            auto &v = adj[op.src[j]];
            v = v + adj[d.base + i].times(op.scale[j]);
        }
    }
    constant = constant + adj[1];
    for (u32 j = 0; j < d.inputs; j++)
        adj[d.wbase + j] = adj[d.wbase + j] + adj[2 + j];
    for (int j = 0; j < 2; j++)
        adj[d.wbase + j] = adj[d.wbase + j] + extra[j];
    std::copy_n(adj.data() + d.wbase, d.n, w);
    extra[0] = extra[1] = {};
}

struct Linear {
    Weights row, lo, hi, memory_hi;
    BridgeRow bridge;
    int suffix, countAccounts, ledger;
    Weights private_path;
    std::optional<execution::Adjoint> exec;
    int exec_start;
    std::optional<memory::Adjoint> memory_rows;
    std::array<F, 128> delta{};
    std::array<F, 64> carry{};
    Pair pub{};
    Linear(const Claim &c, const Layout &l, const ConeDesc &fee, const ConeDesc &ed, const shred::Cones &cones, const execution::Shape &shape, const execution::Blake &blake, int rows,
           span<const F> point, span<const Pair> col, const Digest &leaf, SampleFp3 coins)
        : bridge(leaf, l.height, coins) {
        lo = build_eq_fp3(point.first(6));
        exec_start = shape.steps.tiles.front().start;
        // The execution planes between these two slices have their own
        // gate and lane factors. They need no dense ring weights.
        hi = execution::Adjoint::slice(point.subspan(6), 0, exec_start / D);
        memory_hi = execution::Adjoint::slice(point.subspan(6), shape.end / D, (rows - shape.end) / D);
        suffix = l.delta;
        countAccounts = l.accounts;
#ifdef SLOT_CUDA
        constexpr bool dense = false;
#else
        constexpr bool dense = gpu;
#endif
        row.resize(dense ? rows : suffix);
        par_for((dense ? exec_start : suffix) / D, [&](int i) {
            for (int k = 0; k < D; k++)
                row[D * i + k] = lo[k] * hi[i];
        });
        F constant{};
        Weights rhs(256);
        auto word = [&](int base, int n, F wt) {
            for (int k = 0; k < n; ++k)
                row[base + k] = row[base + k] + wt.times(1LL << k);
        };
        for (int i = 0; i < l.counter; i += 640) {
            cone_weights(fee, row.data() + i, row.data()+i+fee.n, constant);
            // Exactly the first tx instances are writable payer debits.
            auto payer = coins.field(), wr = coins.field();
            word(i + 193, 1, payer);
            word(i + 194, 1, wr);
            for (int j = 0; j < 256; j++)
                if (i / 640 * 256 + j < l.tx)
                    rhs[j] = rhs[j] + payer + wr;
        }
        // Every transaction contributes one bounded CU and one positive
        // signature count. The other columns have zero totals.
        F cu = coins.field(), sig = coins.field();
        for (int i = 0; i < l.tx; i++) {
            word(l.counter + 32 * i, 21, cu);
            word(l.counter + 32 * i + 21, 8, sig);
        }
        rhs[0] = rhs[0] + cu.times(c.cu) + sig.times(c.sigs - c.count);
        for (int i=0; l.ed+512*i < l.restored; ++i)
            cone_weights(ed,row.data()+l.ed+512*i,row.data()+l.restored+2*i,constant);
        // Each parent-minus-child bit must also be Boolean. Escalation
        // produces -1. Both permission pairs are checked independently.
        for (int i=l.cpi; i<l.bytes; i+=8)
            for (int k=0; k<2; ++k) {
                int parent = i+2+2*k;
                row[parent] = row[parent] + row[i+k];
                row[parent+1] = row[parent+1] - row[i+k];
                row[i+k] = {};
            }
        // The dense 2^16 table has a unique key at every position. Check
        // the two multiplicities against the requested count at every key.
        for (int i = 0; i < 256; i++) {
            F weight = coins.field();
            int offset = l.bytes + i * 96;
            word(offset, 32, weight);
            word(offset + 32, 32, weight);
            word(offset + 64, 32, F{} - weight);
        }
        // The bus is in (account, version) order on each side. Pair
        // send and receive in a single column and compare all ten words.
        for (int i = l.ports; i < l.delta; i += 640) {
            for (int k = 0; k < 10; k++) {
                F weight = coins.field();
                word(i + 32 * k, 32, weight);
                word(i + 320 + 32 * k, 32, F{} - weight);
            }
        }
        // Four independent u16 lanes per column. Signed quotient q is
        // encoded as q+32768. All products fit well below p61.
        for (int k = 0; k < 4; k++) {
            F a = coins.field();
            for (int bit = 0; bit < 16; bit++) {
                int j = 16 * k + bit;
                delta[64 + j] = a.times(1LL << bit);
                delta[j] = F{} - delta[64 + j];
                carry[j] = a.times(-(65536LL << bit));
            }
            for (int j = 0; j < 256; j++) {
                int ix = 4 * j + k;
                rhs[j] = rhs[j] +
                         a.times(i64(Layout::lane(c.post, ix)) - Layout::lane(c.pre, ix) - (1LL << 31));
            }
        }
        ledger = l.height + bridge::extra;
        int np = exec_start - ledger;
        if (!dense) {
            private_path.resize(np);
            par_for(np / D, [&](int i) {
                for (int k = 0; k < D; k++)
                    private_path[D * i + k] = lo[k] * hi[ledger / D + i];
            });
        }
        shred::bind(c, cones, coins, dense ? row.data() + ledger : private_path.data(), rhs, constant);
        auto hash_row = (dense ? row.data() + ledger : private_path.data()) + shred::rows(l.tx);
        poh::bind(poh::Shape(l.tx), cones.sha, coins, hash_row, constant);
        muldiv::constrain(l.tx, coins, hash_row + poh::Shape(l.tx).rows);
        curve::constrain(c, l, coins, hash_row + poh::Shape(l.tx).rows + muldiv::rows(l.tx),
                         row.data(), rhs);
        exec.emplace(shape, blake, point, coins, constant);
        memory_rows.emplace(memory::Shape(l.tx, shape.end), lo, memory_hi, coins, rhs);
#ifndef SLOT_CUDA
        if (gpu) {
            exec->expand(row);
            memory_rows->expand(row);
        }
#endif
        for (int j = 0; j < 256; j++)
            pub = pub + col[j] * (constant - rhs[j]);
        if (dense) {
            bridge.expand(row);
            for (int i = 0; i < l.accounts; i++)
                for (int j = 0; j < 128; j++)
                    row[l.delta + 128 * i + j] = row[l.delta + 128 * i + j] + delta[j];
            for (int j = 0; j < 64; j++)
                row[l.carry + j] = row[l.carry + j] + carry[j];
        }
    }

#ifdef SLOT_CUDA
    size_t size() const { return memory_rows->shape.offset + memory_hi.size() * D; }

    // Materialize only the tile being transformed. The same expansion
    // feeds the forward evaluation and the transpose after the reset.
    Ptr chunk(int start, int count) const {
        Ptr out = alloc<F>(count);
        int prefix = std::clamp(exec_start - start, 0, count);
        int used = std::clamp(ledger - start, 0, count);
        if (used) {
            Frame temp;
            if (start < suffix)
                dev::write(out, row.data() + start, std::min(used, suffix - start));
            launch("affine_prefix", {ceildiv(used, 256)}, 256, out, upload(lo.data(), D),
                   upload(hi.data(), hi.size()), upload(bridge.block.data(), H),
                   upload(bridge.weight.data(), bridge.weight.size()),
                   upload(bridge.tail.data(), bridge.tail.size()), upload(delta.data(), delta.size()),
                   upload(carry.data(), D), start, used, int(bridge.weight.size()) * H,
                   suffix, suffix + 128 * countAccounts);
        }
        if (prefix > used)
            dev::write(out + used * sizeof(F), private_path.data() + (start + used - ledger), prefix - used);
        if (prefix < count)
            check(cuMemsetD8(out + prefix * sizeof(F), 0, (count - prefix) * sizeof(F)));
        for (auto &part : exec->parts) {
            int width = int(part.lane.size());
            int begin = std::max(start, part.start);
            int end = std::min(start + count, part.start + width * int(part.gates.size()));
            if (begin >= end)
                continue;
            Frame temp;
            launch("expand_plane", {ceildiv(end - begin, 256)}, 256,
                   out + (begin - start) * sizeof(F), upload(part.gates.data(), part.gates.size()),
                   upload(part.lane.data(), width), width, begin - part.start, end - begin);
        }
        for (auto &t : memory_rows->terms) {
            int base = memory_rows->shape.offset + t.dst * D;
            int lo = std::max(0, (start - base + memory::width - 1) / memory::width);
            int hi = std::min(t.count, (start + count - base + memory::width - 1) / memory::width);
            if (lo >= hi)
                continue;
            Frame temp;
            auto scale = t.scales->data() + t.first + lo * t.stride;
            launch("expand_memory", {ceildiv((hi - lo) * D, 256)}, 256, out, upload(t.bits.data(), D),
                   upload(scale, 1 + (hi - lo - 1) * t.stride), t.stride,
                   base + lo * memory::width - start, hi - lo, count);
        }
        return out;
    }
    // The prefix also includes the message contributions from the
    // compression transpose. The memory rows have a different stride.
    struct Slice {
        const Linear &linear;
        int start, length;
        size_t size() const { return length; }
        Ptr chunk(int i, int n) const { return linear.chunk(start + i, n); }
    };
    Values evaluate(const SharedBuf<u32> &w) const {
        auto result = bit_matrix(Slice{*this, 0, exec_start}, w, 0);
        auto merge = [&](const Values &v) {
            require(v.size() == result.size(), "evaluation width");
            for (size_t j = 0; j < v.size(); ++j)
                result[j] = fp61_canonical(result[j] + v[j]);
        };
        const int end = memory_rows->shape.offset;
        WeightedBits product(w);
        // Keep each scalar array on device once, including the common
        // high weights shared by multiple input and output planes.
        std::map<const Weights *, Ptr> scales;
        for (const auto &t : memory_rows->terms) {
            auto &ptr = scales[t.scales];
            if (!ptr)
                ptr = upload(t.scales->data(), t.scales->size());
            require(t.count > 0 && size_t(t.first + (t.count - 1) * t.stride) < t.scales->size(),
                    "memory evaluation extent");
            product.add(ptr + t.first * sizeof(F), t.bits, end + t.dst * D, t.count,
                        memory::width / D, t.stride);
        }
        auto high = alloc<F>((end - exec_start) / D);
        check(cuMemsetD8(high, 0, size_t(end - exec_start) / D * sizeof(F)));
        for (auto &p : exec->parts) {
            if (p.start < exec_start) {
                require(p.start + p.lane.size() * p.gates.size() <= size_t(exec_start),
                        "execution message slice");
                continue;
            }
            Frame temp;
            int count = int(p.high.size() * p.gates.size());
            require(!p.high.empty() && p.high.size() * D == p.lane.size() &&
                    p.start % D == 0 && p.start + count * D <= end, "execution tile bounds");
            launch("factors", {ceildiv(count, 256)}, 256, upload(p.gates.data(), p.gates.size()),
                   upload(p.high.data(), p.high.size()), high + (p.start - exec_start) / D * sizeof(F),
                   int(p.high.size()), count);
        }
        product.add(high, lo, exec_start, (end - exec_start) / D);
        merge(product.result());
        if (getenv("SLOT_SELF_CHECK"))
            require(result == bit_matrix(*this, w, 0), "factored execution evaluation");
        return result;
    }
    void check_chunks() const {
        Weights reference = row;
        reference.resize(size());
        for (int i = suffix; i < ledger; ++i)
            reference[i] = lo[i % D] * hi[i / D];
        std::copy(private_path.begin(), private_path.end(), reference.begin() + ledger);
        bridge.expand(reference);
        int boundary = suffix + 128 * countAccounts;
        for (int i = suffix; i < boundary; ++i)
            reference[i] = reference[i] + delta[(i - suffix) % 128];
        for (int i = 0; i < D; ++i)
            reference[boundary + i] = reference[boundary + i] + carry[i];
        exec->expand(reference);
        memory_rows->expand(reference);
        constexpr int tile = 1 << 22;
        Weights actual(tile);
        for (int start = 0; start < int(size()); start += tile) {
            Frame temp;
            int count = std::min(tile, int(size()) - start);
            dev::read(actual.data(), chunk(start, count), count);
            require(std::equal(actual.begin(), actual.begin() + count, reference.begin() + start),
                    "affine tile parity");
        }
    }
#endif
    // Between the prefix and the ledger the identity row weights
    // separate. Here eq(r,i) separates into a low 64-coefficient ring and a high
    // scalar. Push the three basis vectors through the transpose once.
    void contract(paired::Point &p, Section z, const array<FR, 3> &eta) const {
        auto v = p.dualRow(eta);
        exec->contract(static_cast<tucked::NativePoint &>(p), z, v);
        memory_rows->contract(p, z, v);
        auto b4 = bridge.contract(v);
        F factor[3]{};
        for (int u = 0; u < 3; u++) {
            F block[D];
            for (int i = 0; i < D; i++)
                block[i] = basis(lo[i], u);
            factor[u] = paired::Point::rowDot(block, v);
        }
        F neg = paired::Point::rowDot(delta.data(), v),
          pos = paired::Point::rowDot(delta.data() + 64, v);
        F quotient = paired::Point::rowDot(carry.data(), v);
        int start = suffix / D;
        int last = start + 2 * (countAccounts);
        Weights part(96);
        par_for(96, [&](int t) {
            F sum{};
            for (int i = (exec_start / D) * t / 96; i < (exec_start / D) * (t + 1) / 96; i++) {
                F x;
                if (i >= ledger / D) {
                    sum = sum + p.scale(z, i) *
                                    paired::Point::rowDot(private_path.data() + i * D - ledger, v);
                    continue;
                }
                if (i < start)
                    x = paired::Point::rowDot(row.data() + D * i, v);
                else {
                    F a = hi[i];
                    x = factor[0].times(a.a) + factor[1].times(a.b) + factor[2].times(a.c);
                    if (i < last)
                        x = x + ((i - start) % 2 ? pos : neg);
                    if (i == last)
                        x = x + quotient;
                }
                int b = i / (H / D);
                if (b < int(bridge.weight.size())) {
                    F term = b4[i % (H / D)];
                    x = bridge.weight[b] > 0 ? x + term : x - term;
                } else
                    x = x + b4[i - (bridge.weight.size() - 1) * (H / D)];
                sum = sum + p.scale(z, i) * x;
            }
            part[t] = sum;
        });
        for (auto x : part)
            p.value = p.value + x;
    }
};

inline void prove_or_verify(const Claim &claim, RowWire &wire, int rows, Digest leaf, SharedBuf<u32> *w,
                            SharedBuf<u32> *v, SharedBuf<u32> *gram, bool self_check = false) {
    double t = now_ms();
    auto lap = [&](const char *stage) {
        if (getenv("SLOT_PROFILE")) {
#ifdef SLOT_CUDA
            check(cuStreamSynchronize(nullptr));
#endif
            double end = now_ms();
            fprintf(stderr, "%s %.2f ms\n", stage, end - t);
            t = end;
        }
    };
    const Layout l(claim.count);
    require(claim.sigs >= claim.count && claim.sigs <= 256 * claim.count &&
                claim.cu < (claim.count << 21),
            "counter range");
    wire.data(&rows, 4);
    wire.data(leaf.data(), leaf.size());
    int boundary = l.height + bridge::extra + shred::rows(l.tx);
    int arithmetic = boundary + poh::Shape(l.tx).rows;
    int points = arithmetic + muldiv::rows(l.tx);
    execution::Shape exec(l.tx, points + curve::rows);
    execution::Blake blake(claim.blake);
    memory::Shape mem(l.tx, exec.end);
    require(rows == exec.end + mem.rows() && rows >= l.end, "row dimensions");
    auto fee = ConeDesc::from_bytes({claim.fee_cone, claim.fee_len});
    require(fee.n == 591 && fee.inputs == 196 && fee.ties == 196, "fee descriptor");
    auto ed = ConeDesc::from_bytes({claim.ed.data,claim.ed.len});
    require(ed.n == 512 && ed.inputs == 256 && ed.ties == 256, "Edwards descriptor");
    shred::Cones cones(claim);
    ConeDesc shape;
    shape.n = rows;
    const Shape s(shape, 256, 256);
    int dim = s.bits + 1;
    Transcript tr;
    tr.h = Hash("solcap/packed-columns/v10");
    tr.h.put(claim.binding);
    tr.h.put(leaf);
    tr.h.put(claim.poh_start);
    tr.h.put(claim.poh_end);
    tr.h.put(rows);
    tr.h.put(fee.cone_sha256);
    tr.h.put(ed.cone_sha256);
    tr.h.put(blake.g.cone_sha256);
    tr.h.put(exec.steps.count);
    tr.h.put(exec.blake.count);
    tr.h.put(exec.message_start);
    tr.h.put(mem.events);
    tr.h.put(mem.offset);
    tr.h.put(l.points);
    tr.h.put(l.privileges);
    tr.h.put(cones.sha.cone_sha256);
    tr.h.put(cones.swap.cone_sha256);
    tucked::parameters(tr.h);
    tr.h.put(l.fees);
    tr.h.put(l.accounts);
    tr.h.put(l.ports_n);
    tr.h.put(s.rank);
    tr.h.put(s.T);
    tr.h.put(H);
#ifdef SPLIFF_ENABLE_METAL
    // The CLI has a single resident capture per process. Only public CRS
    // matrices are reused. Reset their deterministic order each iteration.
    static thread_local Keys keys;
    static thread_local int prior_rows;
    if (prior_rows != rows)
        keys.cache.clear();
    prior_rows = rows;
    keys.cursor = 0;
#else
    Keys keys;
#endif
    static const blocks::Key key;
    paired::Layout layout;
    blocks::Commitments c(rows, layout);
    // Only the verifier contracts the image prefix directly. Rebase
    // the remaining sections while keeping the full transcript lengths.
    const int omitted = gpu ? 0 : c.images.len();
    require(omitted % tucked::Layer::page == 0, "block image alignment");
    layout.size -= omitted;
    tr.h.put(c.blocks);
    tr.h.put(muldiv::count(l.tx));
    tr.h.put(key.crs.seed);
    lap("R36 setup");
    lookup::Argument arg(tr, wire, layout, mem.depth());
    auto mul_masks = layout.take(3 * (3 + 2 * (lg(muldiv::count(l.tx)) + 1)));
    auto curve_masks = layout.take(3 * (3 + 2 * (curve::Argument::bits + 1)));
    tucked::Phases phases;
    phases.self_check = self_check;
#ifdef SLOT_CUDA
    phases.self_check |= getenv("SLOT_SELF_CHECK") != nullptr;
#endif
    phases.profile(wire, tr);
    phases.omitted = omitted;
    auto padding = layout.take((-layout.size) & (tucked::fold_rows - 1), 1);
    tucked::Prefix first(keys, layout.size + omitted);
    auto y = layout.take(s.K * R, 2);
    auto gr = layout.take(s.K * s.K, 2);
    auto maskData = layout.take(3 * (3 + 2 * dim));
    tucked::Phase second(keys, layout, y.off);
    auto e = layout.take(s.K * 3 * D);
    lookup::Read accounts(layout), bytes(layout), intervals(layout);
    poh::Links links(layout);
    muldiv::Argument products_arg(l.tx, arithmetic, tr, mul_masks, layout);
    curve::Argument ed_arg(points, tr, curve_masks, layout);
    tucked::Phase third(keys, layout, e.off);
    // The quinary reset of 256 binary columns has magnitude <= 2*64*256.
    c.reserve(layout);
    layout.take((-layout.size) & (H - 1), 1);
    auto z = layout.take(rows, 1);
    Data x = tucked::allocate_native(layout.size, 0);
    LibraMaskFp3 mask;
    Messages sc(tr, mask, gpu);
#ifdef SPLIFF_ENABLE_METAL
#ifdef SLOT_CUDA
    SlotBuffers buffers(x, c.images.len(), *w, first.data, first.t.len());
    buffers.prefetch(*v, rows, (size_t(1) << mem.depth()) * 3 * sizeof(Pair) + (128 << 20), true);
    lap("column setup");
#endif
    Projection projection(rows / D);
    c.send(key, *w, x);
    lap("R36 block commitments");
    if (self_check) {
        blocks::check_separation(key);
#ifdef SLOT_CUDA
        dev::read(x.p, buffers.images, buffers.length);
#endif
        c.check(key, *w, x);
    }
    Hash h("solcap/disjoint/v2");
    h.put(os_urandom_32());
    SampleFp3 coins(h);
    sc.extra = true;
    sc.pads = {coins.field(), coins.field()};
    storeMask(x, maskData, mask, dim, false, sc.pads);
#else
    (void)w;
    (void)v;
    (void)gram;
#endif

#ifdef SPLIFF_ENABLE_METAL
    std::fill_n(x.p + padding.off, padding.n, 0);
#else
    (void)padding;
#endif
    arg.init(x);
    products_arg.prepare(x);
    ed_arg.prepare(x);
    first.send(phases, x, wire, tr);
    lap("phase root");
    auto seed = tr.draw("solcap/slot/bin1/v4");
    arg.tree(l, w, rows / 32, accounts, bytes, intervals, mem);
    arg.finish();
    products_arg.run(wire, w, rows / 32);
    ed_arg.run(wire, w, rows / 32);
    lap("lookup arguments");
#ifdef SPLIFF_ENABLE_METAL
#ifdef SLOT_CUDA
    buffers.prefetch(*v, rows, 256 << 20);
#endif
    projection.expand(seed);
#ifdef SLOT_CUDA
    auto raw = project(*w, projection);

#else
    // Keep partial sums separate until the dispatch has completed. This
    // also bounds the signed SIMD reductions for the expanded bit planes.
    constexpr int chunk = 32768, batch = 2;
    require(s.K == 256, "projection columns");
    Values raw(s.K * R);
    SharedBuf<u64> partial(batch * raw.size(), true);
    for (int start = 0; start * chunk < projection.n; start += batch) {
        int count = std::min(batch, ceildiv(projection.n, chunk) - start);
        for (int attempt = 0;; ++attempt) {
            auto task = submit("slot_projection", 64, 32 * count, {w->mtl, projection.raw.mtl, partial.mtl},
                               {u32(projection.n), chunk, u32(start)});
            if (!start && !attempt)
                projection.transform();
            [task waitUntilCompleted];
            if (task.status == MTLCommandBufferStatusCompleted)
                break;
            require(attempt < 3, "slot projection dispatch");
            usleep(50000 << attempt);
        }
        for (size_t i = 0; i < count * raw.size(); ++i) {
            auto &v = raw[i % raw.size()];
            v = fp61_canonical(v + partial[i]);
        }
    }
#endif
    lap("projection");
    digits(x, y.off, raw, 2);
    compute_gram(*v, rows, s.K, *gram, false);
    Values g(gram->p, gram->p + gram->n);
    digits(x, gr.off, g, 2);
#endif
    lap("projection+gram");
    second.send(phases, x, wire, tr);
    Int8Folder fold(s.K, s.T, rows, false);
    fold.sample(tr.draw("spliff/paired/alpha/v2"));
    Mix mix(s, tr, Method::Gram);
    auto col = mix.columns(s, fold.alpha.p);
    Pair end{};
#ifdef SPLIFF_ENABLE_METAL
    sc.start(mix.target(s, col, gram->p));
    wire.field(sc.initial);
    {
        paired::Leaf engine(s, false);
        engine.initLut(col);
        auto last = engine.sumcheck(s, *v, sc, mix.gamma, false);
#ifdef SLOT_CUDA
        buffers.release_pairs();
#endif
        F r = sc.submit(products(last, sc.shadow));
        end = last + (sc.shadow - last) * r;
        require(sc.claim == end.prod() + mask.eval_at_point(sc.r), "masked leaf evaluation");
    }
    wire.rounds(sc, dim);
#else
    wire.field(sc.initial);
    sc.start({});
    wire.rounds(sc, dim);
#endif
    wire.field(end.x);
    wire.field(end.y);
    tr.h.put(end);
    lap("sumcheck");
    links.init(claim, boundary, tr);
    auto affine = tr.draw("solcap/affine/v3");
#ifndef SPLIFF_ENABLE_METAL
    // All inputs to the affine row are fixed at this point. Overlap its
    // construction with the native check without sharing the transcript.
    auto linear = std::async(std::launch::async, [&, affine] {
        return std::make_unique<Linear>(claim, l, fee, ed, cones, exec, blake, rows,
                                        span(sc.r).first(s.bits), col, leaf, SampleFp3(affine));
    });
#else
    Linear tie(claim, l, fee, ed, cones, exec, blake, rows, span(sc.r).first(s.bits), col, leaf,
               SampleFp3(affine));
    lap("linear");
#ifdef SLOT_CUDA
    if (getenv("SLOT_SELF_CHECK"))
        tie.check_chunks();
    buffers.reserve_tail(x, z.off, c.blocks * blocks::width * D);
    digits(x, e.off, tie.evaluate(*w));
#else
    if (self_check)
        tie.memory_rows->check(*w, *v, rows, tie.row, tie.memory_hi, tie.lo);
    evaluate_bits(*w, x, e, tie.row);
#endif
    lap("affine eval");
    accounts.publish(*w, x);
    bytes.publish(*w, x);
    intervals.publish(*w, x);
    lap("lookup eval");
    links.publish(*w, x);
    products_arg.publish(*w, x);
    ed_arg.publish(*w, x);
#endif
    lap("p61 eval");
    third.send(phases, x, wire, tr);
    Fold beta(s.K, tr.draw("spliff/paired/witness-fold/v2"));
#ifdef SPLIFF_ENABLE_METAL
#ifdef SLOT_CUDA
    reset_bits(*w, beta, z, x);
    buffers.release_bits();
#else
    SharedBuf<array<u64, 4>> planes(s.K, true);
    for (int i = 0; i < s.K; i++) {
        planes[i] = {};
        for (int j = 0; j < D; j++) {
            int v = beta.c[i * D + j];
            if (v)
                planes[i][2 * (std::abs(v) - 1) + (v < 0)] |= 1ULL << j;
        }
    }
    run("slot_reset", rows / 128, 1, {w->mtl, planes.mtl, x.mtl}, {u32(rows), u32(s.K), u32(z.off)});
#endif
    c.lift(key, beta, z, x);
#ifdef SLOT_CUDA
    buffers.finish_tail(c.quotient.off);
#endif
#endif
    // Commit T and Libra coefficients before sampling the
    // equations, including the bridge to Z. No coordinates are sampled away.
    lap("reset");
    tucked::reduce(keys, wire, tr, phases, 0, x, layout.size + omitted, [&](System &eq) {
        second.bind(phases, eq);
        third.bind(phases, eq);
        arg.bind(eq);
        F denominator = eq.rng.field();
        accounts.bind_scaled(eq, arg.hidden, beta, z, denominator);
        bytes.bind(eq, arg.hidden, beta, z);
        intervals.bind_scaled(eq, arg.hidden, beta, z, denominator);
        links.bind(eq, arg.hidden, beta, z);
        products_arg.bind(eq, beta, z);
        ed_arg.bind(eq, beta, z);
        lap("native bindings");
        c.bind(key, beta, z, eq);
        lap("block equations");
        Hom proj(eq, projections);
        proj.columns(eq, y, beta.f);
        F initial = eq.rng.field(), final = eq.rng.field();
        F u = eq.rng.field(), v = eq.rng.field();
        F top = sc.r.back(), low = F::one() - top, pad = top;
        for (int i = 1; i < dim - 1; i++)
            pad = pad * (F::one() - sc.r[i]);
        eq.ext(maskData, 0, pad * (F::one() - sc.r[0]) * u);
        eq.ext(maskData, 1, pad * sc.r[0] * v);
        F half = initial.times(1LL << (dim - 1));
        eq.ext(maskData, 2, half + half + final);
        for (int i = 0; i < dim; i++) {
            F r = sc.r[i];
            eq.ext(maskData, 3 + 2 * i, half + final * r);
            eq.ext(maskData, 4 + 2 * i, half + final * r * r);
        }
        auto sym = eq.random(s.K), other = eq.random(s.K);
        if (eq.point)
            eq.point->gram(gr, col, sym, other, initial, mix.gamma);
        else
            par_for(s.K, [&](int j) {
                F a = initial * col[j].x;
                for (int k = 0; k < s.K; k++)
                    eq.add(gr, j * s.K + k,
                           a * (j == k ? col[k].y - mix.gamma : col[k].y) + sym[j] * other[k] -
                               sym[k] * other[j]);
            });
        Weights weights(s.K);
        for (int j = 0; j < s.K; j++)
            weights[j] = low * (u * col[j].x + v * col[j].y);
        EvalTie eval(eq, e, beta, weights);
#ifdef SLOT_CUDA
        eq.images.adjoint(z.off, tie, eval.eta);
        eq.images.project(projection, proj.f);
#elif defined(SPLIFF_ENABLE_METAL)
        eval.folded(eq, z, tie.row, projection, proj);
#else
        lap("prior");
        auto &point = static_cast<tucked::NativePoint &>(*eq.point);
        point.project_stream(seed, z, proj.f);
        lap("ternary transpose");
        auto pending = linear.get();
        const Linear &tie = *pending;
        tie.contract(point, z, eval.eta);
        lap("row transpose");
#endif
        eq.rhs = eq.rhs + initial * sc.initial + final * (sc.claim - end.prod()) +
                 u * (end.x - low * tie.pub.x) + v * (end.y - low * (tie.pub.y - mix.gamma));
    }, &first);
    lap("cascade");
    require(wire.pos == wire.buf.size(), "trailing proof bytes");
}
} // namespace slot
