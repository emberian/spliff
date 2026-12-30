// Private, in-process checks. Only --cuda-export writes private columns.
#define SPLIFF_ENABLE_METAL
#include <spliff/stage1.hpp>
#include <future>
#include <cerrno>
#include <unistd.h>
#include "arithmetic.hpp"
#include "edwards.hpp"
#include "mul384.hpp"
#include "noise.hpp"
#include "bridge.hpp"
#include "shred_witness.hpp"
#include "poh_witness.hpp"
#include "muldiv_witness.hpp"
#include "execution_witness.hpp"
#include "memory_witness.hpp"
#include "edwards_witness.hpp"

// Rust owns the retained handle until its last synchronous check finishes.
extern "C" void *slot_buffer(size_t bytes, u64 **data) {
    @autoreleasepool {
        static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        auto buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        *data = static_cast<u64 *>(buf.contents);
        return (__bridge_retained void *)buf;
    }
}
extern "C" void slot_release(void *handle) {
    CFRelease(handle);
}

namespace {
constexpr int K = 256, T = 18, H = 65536;
using Digest = std::array<u8, 32>;
using Port = std::array<u32, 10>; // key index, version, BLAKE3(account)
using Pair = std::array<Fp3, 2>;
struct Job {
    const Inputs *wide;
    size_t products;
    const IO<5, 3> *quorum;
    size_t quorum_n;
    const Row *fees;
    size_t fee_rows;
    const Trace *traces;
    size_t traces_n;
    const u8 *rom;
    size_t rom_n;
    const edwards::Point *points;
    size_t points_n;
    const Port *ports;
    size_t ports_n;
    const std::array<u32, 32> *sha;
    size_t sha_n;
    const Row *lt;
    size_t lt_n;
    const std::array<u32, 48> *b3;
    size_t b3_n;
    const u8 *privs;
    size_t priv_n;
    const std::array<u8, 81> *paths;
    size_t paths_n;
    const u8 *packets;
    const slot::poh::Entry *poh;
    size_t poh_n;
    const slot::Claim *claim;
    const u32 *counters;
    u8 *proof;
    size_t capacity;
    const char *fault;
    bool self_check;
    bool pack_only;
    int32_t export_fd;
};
struct Metrics {
    ArithmeticCounts counts;
    u64 bits, rounds;
    double stage_ms, cone_ms;
    u64 lookups, distinct;
    size_t proof_bytes;
    double opening_ms;
};

struct Engine {
    SharedBlockB4Key key{7, true};
    SharedBlockBin1 projection{true};
    ConeDesc canon = load_cone("bls384_canon");
    ConeDesc fee = load_cone("fee_rollback");
    ConeDesc threshold = load_cone("votor_threshold");
    ConeDesc quorum = load_cone("votor_quorum");
    ConeDesc ed = load_cone("ed25519_canon255");
    SharedBuf<Shoup31> blind_key{key.blind_freq.size(), true};
    Engine() {
        for (size_t i = 0; i < blind_key.n; i++)
            blind_key[i] = make_shoup31(key.blind_freq[i], P_B4[i / (14 * 1792)]);
    }
};

// Defer submission until a Fiat-Shamir challenge needs the result. Serial
// dispatches retain the previous buffers even when their host views swap.
struct Commands {
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    template <typename Fn>
    void add(const char *name, int groups, int threads, u32 size, Fn prepare) {
        auto &ctx = metal_ctx();
        if (!cb) {
            cb = [ctx.queue commandBuffer];
            enc = [cb computeCommandEncoder];
        }
        [enc setComputePipelineState:ctx.pipeline(name)];
        u32 cfg[4] = {size, T, 127 * K + 64, 0};
        [enc setBytes:cfg length:16 atIndex:10];
        prepare(enc);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void flush() {
        if (!cb)
            return;
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, "GPU command failed");
        cb = nil;
        enc = nil;
    }
};
template <typename Fn>
void kernel(const char *name, int groups, int threads, u32 size, Fn prepare) {
    Commands cmd;
    cmd.add(name, groups, threads, size, prepare);
    cmd.flush();
}

#include "device_cone.hpp"
#include "packed.hpp"
#include "device.hpp"

#include "account_gkr.hpp"
#include "accelerate.hpp"

void check_products(const Job &j, Hash h, const SharedBuf<u32> &w, u32 pitch) {
    h.put(j.products);
    SampleFp3 coins(h);
    Fp3 x = coins.field();
    std::array<Fp3, 47> powers{Fp3::one()};
    for (int i = 1; i < 47; ++i)
        powers[i] = powers[i - 1] * x;
    auto eval = [&](const u64 *p) {
        Fp3 value{};
        for (int i = 0; i < 24; i++)
            value = value + powers[i].times(radix384::limb(p, i));
        return value;
    };
    Fp3 bias{};
    for (int i = 0; i < 46; i++)
        bias = bias + powers[i].times(radix384::bias);
    Fp3 params[]{eval(radix384::prime), Fp3::from(65536) - x, bias};
    SharedBuf<u32> bad(1, true);
    bad[0] = 0;
    require(j.products > 0, "empty Mul384 table");
    kernel("slot_mul384", (j.products + 127) / 128, 128, j.products, [&](auto enc) {
        [enc setBuffer:w.mtl offset:slot::Layout(j.claim->count).end / 8 atIndex:0];
        [enc setBytes:powers.data() length:sizeof(powers) atIndex:1];
        [enc setBytes:params length:sizeof(params) atIndex:2];
        [enc setBytes:&pitch length:sizeof(pitch) atIndex:3];
        [enc setBuffer:bad.mtl offset:0 atIndex:4];
    });
    require(!bad[0], "Mul384 carry opening");
}

struct Leaf {
    int rows, cols;
    SharedBuf<u32> W, V, C, gram, scratch;
    SharedBuf<i32> J, folded;
    SharedBuf<i8> noise_buf;
    SharedBuf<Fp3> E, Y, accountE, accountY;
    SharedBuf<Fp3> byteE, byteY;
    SharedBuf<Pair> p, q;
    SharedBuf<RoundFp3> blocks;
    logup::Workspace gkr;
    size_t port_start = 0, byte_start = 0;
    Int8Folder folder;
    DeviceCone cones;
    Engine &engine;
    explicit Leaf(int height, Engine &eng)
        : rows(height), cols(K * (height / H)), W(K * (rows / 32), true), V(W.n, true),
          C(cols * eng.key.cw, true), gram(K * K, true), scratch(W.n, true), J(cols * 256, true),
          folded(rows * T, true), noise_buf(cols * 5376, true), E(rows / 32, true), Y(K, true),
          accountE(rows / 32, true), accountY(K, true), byteE(rows / 32, true), byteY(K, true),
          p(std::bit_ceil(unsigned(rows)), true), q(p.n, true), blocks(p.n / 1024, true),
          folder(K, T, rows, true), engine(eng) {}

    void pack(const Job &j, DeviceChecks &device, const ExtraTables &extra) {
        cones.self_check = j.self_check;
        auto w = (u64 *)W.p, v = (u64 *)V.p;
        std::fill_n(w, W.n / 2, 0ULL);
        std::fill_n(v, V.n / 2, 0ULL);
        size_t pitch = rows / 64;
        auto &claim = *j.claim;
        slot::Layout layout(claim.count);
        require(j.traces_n == claim.count && j.fee_rows == size_t(layout.fees) &&
                    j.lt_n == size_t(layout.accounts) * K && engine.fee.n == 591,
                "slot geometry");
        require(cones.evaluate<4, 1>(
                    engine.fee, layout.counter / 640 * K,
                    [&](size_t i) {
                        Row row = i < j.fee_rows ? j.fees[i] : Row{};
                        return IO<4, 1>{row, {15}};
                    },
                    W, V, pitch, 0),
                "fee cone");
        memcpy(W.p + layout.counter / 32, j.counters, j.traces_n * 4);
        memcpy(V.p + layout.counter / 32, j.counters, j.traces_n * 4);
        byte_start = layout.bytes / 32;
        par_for(K, [&](int c) {
            i64 sum[4]{};
            for (int k = 0; k < 4; k++) {
                int ix = 4 * c + k;
                sum[k] = slot::Layout::lane(claim.pre, ix) - slot::Layout::lane(claim.post, ix);
            }
            size_t off = c * pitch + layout.delta / 64;
            for (int i = 0; i < layout.accounts; i++) {
                auto &a = j.lt[K * i + c];
                w[off + 2 * i] = v[off + 2 * i] = a[1];
                w[off + 2 * i + 1] = v[off + 2 * i + 1] = a[2];
                for (int k = 0; k < 4; k++)
                    sum[k] += i64(u16(a[2] >> (16 * k))) - u16(a[1] >> (16 * k));
            }
            u64 q = 0;
            for (int k = 0; k < 4; k++)
                q |= u64(u16(32768 + sum[k] / 65536)) << (16 * k);
            w[c * pitch + layout.carry / 64] = v[c * pitch + layout.carry / 64] = q;
        });
        size_t off = layout.end / 64 + ((j.products + K - 1) / K) * 40;
        par_for(j.products, [&](int i) {
            size_t index = (i % K) * pitch + layout.end / 64 + (i / K) * 40;
            std::copy_n(j.wide[i].data(), 40, w + index);
            std::copy_n(j.wide[i].data(), 40, v + index);
        });
        auto &canon = engine.canon;
        require(cones.evaluate<6, 1>(
                    canon, j.products,
                    [&](size_t i) {
                        IO<6, 1> a;
                        std::copy_n(j.wide[i].data() + 18, 6, a.in.begin());
                        a.out[0] = 1;
                        return a;
                    },
                    W, V, pitch, off),
                "noncanonical BLS remainder");
        off += ((j.products + K - 1) / K) * ((canon.n + 63) / 64);
        require(j.points_n == size_t(layout.points) && engine.ed.n == 512 &&
                j.priv_n == size_t(layout.privileges), "execution table geometry");
        require(cones.evaluate<4, 1>(
                    engine.ed, ((layout.points+255)/256)*K,
                    [&](size_t i) {
                        IO<4, 1> a;
                        if (i < j.points_n)
                            memcpy(a.in.data(), j.points[i].data(), 32);
                        a.in[3] &= INT64_MAX;
                        a.out[0] = 1;
                        return a;
                    },
                    W, V, pitch, layout.ed/64),
                "Edwards y cone");
        // The low half of this ring holds the two restored inputs per
        // stripe. The high half binds the device's point classification.
        for (int g = 0; 256 * g < layout.points; ++g)
            for (int col = 0; col < K; ++col) {
                size_t i = 256 * g + col;
                bool flag = i >= j.points_n || j.points[i][32] != 0;
                size_t index = col * pitch + layout.restored / 64;
                w[index] |= u64(flag) << (32 + g);
                v[index] = w[index];
            }
        for (size_t i=0; i<j.priv_n; ++i) {
            auto idx = (i%K)*(rows/8) + layout.cpi/8 + i/K;
            ((u8 *)w)[idx] = ((u8 *)v)[idx] = j.privs[i];
        }
        // Both controls change committed rows after the device checks and
        // before the B4 commitment, so only the standalone opening can
        // notice: an escalated first permission pair, and a top bit that
        // the Edwards virtual rows were not computed from.
        if (string_view(j.fault) == "cpi_opening") {
            auto &p = ((u8 *)w)[layout.cpi/8], &q = ((u8 *)v)[layout.cpi/8];
            p = q = (p | 8) & ~4;
        }
        if (string_view(j.fault) == "ed_opening")
            W.p[layout.ed/32+7] |= (1u << 31);
        require(
            cones.evaluate<5, 3>(
                engine.quorum, j.quorum_n, [&](size_t i) { return j.quorum[i]; }, W, V, pitch, off),
            "votor cone");
        off += ((j.quorum_n + K - 1) / K) * ((engine.quorum.n + 63) / 64);
        constexpr size_t cert_rows = 13 * 644;
        const size_t certs = j.quorum_n / cert_rows;
        require(certs && j.quorum_n == certs * cert_rows, "quorum rows");
        require(cones.evaluate<2, 1>(
                    engine.threshold, certs,
                    [&](size_t i) {
                        u64 stake = j.quorum[(i + 1) * cert_rows - 1].out[0];
                        constexpr u64 minimum = (4 * 415802597850760614ULL + 4) / 5;
                        return IO<2, 1>{{stake, stake - minimum}, {1}};
                    },
                    W, V, pitch, off),
                "votor threshold");
        off += (engine.threshold.n + 63) / 64;
        require(j.ports_n == size_t(layout.ports_n), "account port count");
        port_start = layout.ports / 32;
        require(port_start + 10 * std::bit_ceil(j.ports_n) / K <= size_t(rows) / 32,
                "account table capacity");
        require(byte_start + 3 * H / K <= size_t(rows) / 32, "byte table capacity");
        extra.pack(w, v, pitch, (off + 3) & ~size_t(3), j.self_check);
        slot::execution::Columns{w, v, int(pitch)}.messages(layout, j);
        par_for(H, [&](int i) {
            size_t dst = (i % K) * (rows / 32) + byte_start + 3 * (i / K);
            std::copy_n(device.counts.p + 3 * i, 3, W.p + dst);
            std::copy_n(device.counts.p + 3 * i, 3, V.p + dst);
        });
        for (size_t i = 0; i < j.ports_n; i++) {
            size_t pos = (i / 2 % K) * (rows / 32) + port_start + 20 * (i / (2 * K)) + 10 * (i % 2);
            std::copy_n(j.ports[i].data(), 10, W.p + pos);
            std::copy_n(j.ports[i].data(), 10, V.p + pos);
        }
    }

    // A fresh secret vector and independent coefficient errors for every block.
    void blind(bool self_check) {
        auto &key = engine.key;
        auto seed = os_urandom_32();
        u32 cuts = std::size(noise::cuts);
        kernel("slot_noise", (noise_buf.n + 383) / 384, 128, noise_buf.n, [&](auto enc) {
            [enc setBytes:seed.data() length:seed.size() atIndex:0];
            [enc setBytes:noise::cuts length:sizeof(noise::cuts) atIndex:1];
            [enc setBuffer:noise_buf.mtl offset:0 atIndex:2];
            [enc setBytes:&cuts length:sizeof(cuts) atIndex:3];
        });
        vector<u32> first;
        if (self_check) {
            // Independent XOF and 128-bit cutoff parity on the first block.
            u8 sample[64 * ((5376 + 2) / 3)];
            blake3_hasher h;
            blake3_hasher_init(&h);
            blake3_hasher_update(&h, seed.data(), seed.size());
            blake3_hasher_finalize(&h, sample, sizeof(sample));
            int mismatch = 0;
            for (int i = 0; i < 5376; i++) {
                u128 x;
                memcpy(&x, sample + (i / 3) * 64 + (i % 3) * 16, 16);
                int mag = 0;
                for (auto cut : noise::cuts)
                    mag += x >= cut;
                int sign = (sample[(i / 3) * 64 + 48] >> (i % 3)) & 1;
                mismatch |= noise_buf[i] != (sign ? -mag : mag);
            }
            require(!mismatch, "Metal CDT parity");
            first.assign(C.p, C.p + key.cw);
        }
        kernel("slot_blind", 2 * cols, 256, cols, [&](auto enc) {
            [enc setBuffer:noise_buf.mtl offset:0 atIndex:0];
            [enc setBuffer:engine.blind_key.mtl offset:0 atIndex:1];
            [enc setBuffer:key.tw.mtl offset:0 atIndex:2];
            [enc setBuffer:C.mtl offset:0 atIndex:3];
        });
        if (!self_check)
            return;
        for (int i = 0; i < 2; i++) {
            u32 p = P_B4[i], poly[5376];
            for (int j = 0; j < 5376; j++)
                poly[j] = u32(i64(p) + noise_buf[j]) % p;
            for (int j = 0; j < 21; j++)
                key.ntt[i].forward(poly + 256 * j);
            for (int j = 0; j < 1792; j++) {
                u128 z = first[1792 * i + j] + u64(poly[3584 + j]);
                for (int k = 0; k < 14; k++)
                    z += u64(key.blind_freq[(14 * i + k) * 1792 + j]) * poly[k * 256 + j % 256];
                require(C[1792 * i + j] == z % p, "Metal MLWE parity");
            }
        }
    }

    void evaluate_rows(SharedBuf<Fp3> &E, SharedBuf<Fp3> &Y) {
        kernel("slot_eval_rows", K, 128, E.n, [&](auto enc) {
            [enc setBuffer:W.mtl offset:0 atIndex:0];
            [enc setBuffer:E.mtl offset:0 atIndex:1];
            [enc setBuffer:Y.mtl offset:0 atIndex:2];
        });
    }
    // Split the multilinear weights at the eight low bits of the port
    // index. The high part defines E, the low part combines the 256 columns.
    void open_row(Hash &tr, std::span<const Fp3> point, SharedBuf<Fp3> &e, SharedBuf<Fp3> &y,
                  size_t start, std::span<const Fp3> coeff, Fp3 expected, bool corrupt,
                  const char *why) {
        require(point.size() >= 8, "GKR depth");
        auto cols = build_eq_fp3(point.first(8)), blocks = build_eq_fp3(point.subspan(8));
        require(start + blocks.size() * coeff.size() <= e.n, "GKR row range");
        std::fill_n(e.p, e.n, Fp3{});
        for (size_t i = 0; i < blocks.size(); i++)
            for (size_t k = 0; k < coeff.size(); k++)
                e[start + coeff.size() * i + k] = blocks[i] * coeff[k];
        evaluate_rows(e, y);
        if (corrupt)
            y[0] = y[0] + Fp3::one();
        Fp3 value{};
        for (int k = 0; k < K; k++)
            value = value + cols[k] * y[k];
        require(value == expected, why);
        bind_blob(tr, y.p, y.byte_size());
    }
    void account_opening(const Job &j, Hash &tr) {
        require(j.ports_n && j.ports_n % 2 == 0, "account ports");
        size_t n = std::bit_ceil(j.ports_n);
        Pair *a = gkr.leaves(n);
        tr.put(j.ports_n);
        SampleFp3 coins(tr);
        Fp3 beta = coins.field();
        std::array<Fp3, 10> w;
        for (auto &x : w)
            x = coins.field();
        par_for(n, [&](int i) {
            if (size_t(i) >= j.ports_n) {
                a[i] = {Fp3{}, Fp3::one()};
                return;
            }
            Fp3 p = beta;
            for (int k = 0; k < 10; k++)
                p = p + w[k].times(j.ports[i][k]);
            a[i] = {Fp3::from((i & 1) ? -1 : 1), p};
        });
        auto q = gkr.reduce(tr, n, j.fault, false);
        auto eq = build_eq_fp3(q.point);
        Fp3 num{}, bias{};
        for (size_t i = 0; i < n; i++) {
            if (i < j.ports_n) {
                num = num + eq[i].times((i & 1) ? -1 : 1);
                bias = bias + eq[i] * beta;
            } else
                bias = bias + eq[i];
        }
        require(num == q.claim[0], "account GKR numerator");
        // Bring the column bits in front of the send/receive selector.
        std::rotate(q.point.begin(), q.point.begin() + 1, q.point.begin() + 9);
        open_row(tr, q.point, accountE, accountY, port_start, w, q.claim[1] - bias,
                 string_view(j.fault) == "port_eval", "account GKR evaluation");
    }

    void byte_opening(const Job &j, DeviceChecks &device, Hash &tr) {
        // Low coordinate selects observed (ALU + shift) or negated table
        // multiplicity. Denominators include the full pair and all seven outputs.
        tr.put(u32(H));
        SampleFp3 coins(tr);
        Fp3 beta = coins.field(), key = coins.field(), value = coins.field();
        Pair *a = gkr.leaves(2 * H);
        par_for(H, [&](int i) {
            auto d = beta + key.times(i);
            auto m = device.counts.p + 3 * i;
            a[2 * i] = {Fp3::from(i64(m[0]) + m[1]), d + value.times(device.lut[i])};
            a[2 * i + 1] = {Fp3{} - Fp3::from(m[2]), d + value.times(byte_pair(i))};
        });
        auto q = gkr.reduce(tr, 2 * H, j.fault, true);
        auto point = std::span<const Fp3>(q.point).subspan(1);
        auto eq = build_eq_fp3(point);
        DotFp3 ix, table;
        for (int i = 0; i < H; i++) {
            ix.add(eq[i], i);
            table.add(eq[i], byte_pair(i));
        }
        require(q.claim[1] == beta + key * ix.sum() + value * table.sum(), "byte GKR denominator");
        auto r = q.point.front(), left = Fp3::one() - r;
        std::array<Fp3, 3> coeff{left, left, Fp3{} - r};
        open_row(tr, point, byteE, byteY, byte_start, coeff, q.claim[0],
                 string_view(j.fault) == "byte_eval", "byte GKR evaluation");
    }

    SharedBuf<Fp3> partial{3 * 64 * T, true};
    Digest local_digest{};
    void check_b4(const Job &j, Hash &tr) {
        const u32 n = rows / H;
        require(p.byte_size() >= size_t(n) * (T / 2) * 277 * 256 * 4, "NTT scratch");
        if (string_view(j.fault) == "b4_last")
            C[C.n - 1] ^= 1;
        SharedBuf<u32> bad(1, true);
        bad[0] = 0;
        Commands commands;
        require(scratch.n >= size_t(n) * T * 35 * 256, "B4 fold scratch");
        commands.add("slot_fold_aux", n * 35, 256, n, [&](auto e) {
            [e setBuffer:noise_buf.mtl offset:0 atIndex:0];
            [e setBuffer:C.mtl offset:0 atIndex:1];
            [e setBuffer:folder.alpha.mtl offset:0 atIndex:2];
            [e setBuffer:scratch.mtl offset:0 atIndex:3];
        });
        for (u32 prime = 0; prime < 2; prime++)
            for (u32 half = 0; half < 2; half++) {
                u32 cfg[]{n, T, prime, half * n * (T / 2)};
                commands.add("slot_fold_ntt", n * (T / 2) * 277, 256, n, [&](auto e) {
                    [e setBytes:cfg length:sizeof(cfg) atIndex:10];
                    [e setBuffer:folded.mtl offset:0 atIndex:0];
                    [e setBuffer:scratch.mtl offset:0 atIndex:1];
                    [e setBuffer:engine.key.tw.mtl offset:0 atIndex:3];
                    [e setBuffer:p.mtl offset:0 atIndex:4];
                });
                commands.add("slot_fold_check", n * (T / 2) * 7, 256, n, [&](auto e) {
                    [e setBytes:cfg length:sizeof(cfg) atIndex:10];
                    [e setBuffer:p.mtl offset:0 atIndex:0];
                    [e setBuffer:engine.key.compressed.mtl offset:0 atIndex:1];
                    [e setBuffer:engine.blind_key.mtl offset:0 atIndex:2];
                    [e setBuffer:scratch.mtl offset:0 atIndex:3];
                    [e setBuffer:bad.mtl offset:0 atIndex:5];
                });
            }
        commands.flush();
        require(!bad[0], "B4 folded commitment");
        bind_blob(tr, folded.p, folded.byte_size());
    }

    void fold(SharedBuf<u32> &source, bool self_check) {
        Commands cmd;
        auto configure = [&](auto e) {
            u32 cfg[] = {u32(rows / 32), K, T, 0};
            [e setBytes:cfg length:sizeof(cfg) atIndex:10];
            [e setBuffer:folder.lut.mtl offset:0 atIndex:1];
        };
        cmd.add("fold_lut_gen", K / 8, 256, rows, [&](auto e) {
            configure(e);
            [e setBuffer:folder.alpha.mtl offset:0 atIndex:0];
        });
        cmd.add("slot_fold18", rows / 256, 256, rows, [&](auto e) {
            configure(e);
            [e setBuffer:source.mtl offset:0 atIndex:0];
            [e setBuffer:folded.mtl offset:0 atIndex:2];
        });
        cmd.flush();
        if (self_check) {
            vector<i32> ref(folded.n);
            folder.fold_cpu_raw(source.p, ref.data(), rows);
            require(std::equal(ref.begin(), ref.end(), folded.p), "Metal fold parity");
        }
    }

    void check_evaluation_rows() {
        // Compare E(W alpha) with (EW) alpha for every signed fold.
        kernel("slot_folded_rows", 64 * T, 128, E.n, [&](auto enc) {
            [enc setBuffer:folded.mtl offset:0 atIndex:0];
            [enc setBuffer:E.mtl offset:0 atIndex:1];
            [enc setBuffer:accountE.mtl offset:0 atIndex:2];
            [enc setBuffer:byteE.mtl offset:0 atIndex:3];
            [enc setBuffer:partial.mtl offset:0 atIndex:4];
        });
        const Fp3 *outputs[] = {Y.p, accountY.p, byteY.p};
        for (int t = 0; t < T; t++)
            for (int j = 0; j < 3; j++) {
                Fp3 lhs{}, rhs{};
                for (int i = 0; i < 64; i++)
                    lhs = lhs + partial[3 * (T * i + t) + j];
                for (int k = 0; k < K; k++)
                    rhs = rhs + outputs[j][k].times(folder.alpha[k * T + t]);
                require(lhs == rhs, "evaluation row");
            }
    }

    // The first factor contracts V' with a. The second contracts V' with b
    // and subtracts gamma, retaining the independent linear V6 obligation.
    int sumcheck(Hash tr, LibraMaskFp3 &mask, string_view fault, bool self_check) {
        fold(V, self_check);
        bind_blob(tr, folded.p, folded.byte_size());
        SampleFp3 coins(tr);
        Fp3 ab[2 * T];
        Pair bias{};
        for (int i = 0; i < 2 * T; ++i) {
            ab[i] = coins.field();
            bias[i / T] = bias[i / T] + ab[i].times(127 * K + 64);
        }
        Fp3 gamma = coins.field(), v6{}, v7{};
        Fp3 a[K]{}, b[K]{};
        for (int k = 0; k < K; k++)
            for (int t = 0; t < T; t++) {
                i64 alpha = folder.alpha[k * T + t];
                a[k] = a[k] + ab[t].times(alpha);
                b[k] = b[k] + ab[t + T].times(alpha);
            }
        for (int i = 0; i < K; i++) {
            v6 = v6 + a[i].times(gram[i * K + i]);
            Fp3 x{};
            for (int k = 0; k < K; k++)
                x = x + b[k].times(gram[i * K + k]);
            v7 = v7 + a[i] * x;
        }
        if (fault == "v6")
            v6 = v6 + Fp3::one();
        if (fault == "v7")
            v7 = v7 - Fp3::one();
        Fp3 target = v7 - gamma * v6 + mask.hypercube_sum();
        tr.put(target);
        int n = std::bit_ceil(unsigned(rows));
        Commands cmd;
        cmd.add("leaf_contract_v6v7", n / 128, 128, rows, [&](auto enc) {
            [enc setBuffer:folded.mtl offset:0 atIndex:0];
            [enc setBytes:ab length:sizeof(ab) atIndex:1];
            [enc setBytes:&bias length:sizeof(bias) atIndex:2];
            [enc setBytes:&gamma length:sizeof(gamma) atIndex:3];
            [enc setBuffer:p.mtl offset:0 atIndex:4];
        });
        std::vector<Fp3> prefix;
        while (n > 1) {
            n /= 2;
            int count = (n + 511) / 512;
            cmd.add("leaf_reduce", count, 128, n, [&](auto enc) {
                [enc setBuffer:p.mtl offset:0 atIndex:0];
                [enc setBuffer:blocks.mtl offset:0 atIndex:1];
            });
            cmd.flush();
            auto message = mask.round_poly(prefix.size(), prefix);
            for (int i = 0; i < count; i++) {
                message.at0 = message.at0 + blocks[i].at0;
                message.at1 = message.at1 + blocks[i].at1;
                message.leading = message.leading + blocks[i].leading;
            }
            require(message.at0 + message.at1 == target, "V6/V7 sumcheck");
            tr.put(message);
            Fp3 r = SampleFp3(tr).field();
            prefix.push_back(r);
            target = message.eval(r);
            cmd.add("leaf_fold", (n + 127) / 128, 128, n, [&](auto enc) {
                [enc setBuffer:p.mtl offset:0 atIndex:0];
                [enc setBuffer:q.mtl offset:0 atIndex:1];
                [enc setBytes:&r length:sizeof(r) atIndex:2];
            });
            std::swap(p, q);
        }
        cmd.flush();
        require(p[0][0] * p[0][1] + mask.eval_at_point(prefix) == target, "Libra terminal");
        tr.put(p[0]);
        local_digest = tr.digest();
        return prefix.size();
    }

    int run(const Job &j, DeviceChecks &device, const ExtraTables &extra) {
        Hash tr("solcap/private-leaf/v3");
        tr.put(j.claim->binding);
        tr.put(engine.threshold.cone_sha256);
        tr.put(rows);
        tr.put(j.products);
        tr.put(j.fee_rows);
        tr.put(j.points_n);
        tr.put(engine.canon.cone_sha256);
        tr.put(engine.fee.cone_sha256);
        tr.put(engine.ed.cone_sha256);
        tr.put(j.quorum_n);
        tr.put(engine.quorum.cone_sha256);
        double t0 = now_ms();
        auto lap = [&](const char *phase) {
            if (getenv("SLOT_PROFILE")) {
                double t = now_ms();
                fprintf(stderr, "%s %.2f ms\n", phase, t - t0);
                t0 = t;
            }
        };
        pack(j, device, extra);
        lap("pack");
        // Both grids are exact multiples of a column tile.
        require(cols % 128 == 0 && engine.key.rank == 7 && engine.key.blind_rings == 14,
                "slot tile dimensions");
        auto &ctx = metal_ctx();
        auto cb = [ctx.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        u32 cfg[] = {256, u32(cols), 7, 0};
        [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
        [enc setComputePipelineState:ctx.pipeline("slot_swizzle")];
        [enc setBuffer:W.mtl offset:0 atIndex:0];
        [enc setBuffer:scratch.mtl offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(8, cols / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:ctx.pipeline("slot_commit7")];
        [enc setBuffer:scratch.mtl offset:0 atIndex:0];
        [enc setBuffer:engine.key.compressed.mtl offset:0 atIndex:1];
        [enc setBuffer:engine.key.lut.mtl offset:0 atIndex:2];
        [enc setBuffer:engine.key.tw.mtl offset:0 atIndex:3];
        [enc setBuffer:C.mtl offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32 * (cols / 128), 2, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            // Both grids write complete outputs. On a GPU timeout the
            // independent CPU implementation can regenerate every block.
            if (getenv("SLOT_PROFILE"))
                fprintf(stderr, "rank-seven commitment restarted on CPU\n");
            engine.key.commit_blocks(W, cols, C, true, scratch);
        }
        if (j.self_check) {
            // Check the first tile against the independent NEON kernels.
            SharedBuf<u32> ref(4 * engine.key.cw, false), work(4 * H / 32, false);
            engine.key.commit_blocks(W, 4, ref, true, work);
            require(std::equal(ref.p, ref.p + ref.n, C.p), "Metal commitment parity");
        }
        lap("commit");
        blind(j.self_check);
        lap("blind");
        bind_blob(tr, C.p, C.byte_size());
        lap("hash C");
        auto u1 = tr.digest();
        tr.put(u1);
        string_view fault(j.fault);
        check_products(j, tr, W, rows / 64);
        account_opening(j, tr);
        byte_opening(j, device, tr);
        lap("GKR");
        engine.projection.expand(tr);
        // Metal owns blocks [0, cols - tail). The CPU share writes its own
        // disjoint slice of J and finishes before J is hashed.
        const int tail = accelerate::enabled() && cols > 4 * accelerate::tail ? accelerate::tail : 0;
        auto share = std::async(tail ? std::launch::async : std::launch::deferred, [&] {
            if (tail)
                accelerate::project(engine.projection, W.p + size_t(cols - tail) * (H / 32), tail,
                                    J.p + size_t(cols - tail) * 256);
        });
        auto bin1 = [&](size_t first, int count, id<MTLBuffer> out, size_t offset) {
            auto projection = [ctx.queue commandBuffer];
            auto bin = [projection computeCommandEncoder];
            [bin setComputePipelineState:ctx.pipeline("slot_bin1")];
            [bin setBuffer:W.mtl offset:first * (H / 8) atIndex:0];
            [bin setBuffer:engine.projection.raw.mtl offset:0 atIndex:1];
            [bin setBuffer:out offset:offset atIndex:2];
            [bin dispatchThreadgroups:MTLSizeMake(64, count / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [bin endEncoding];
            [projection commit];
            [projection waitUntilCompleted];
            require(projection.status == MTLCommandBufferStatusCompleted, "Bin1 projection");
        };
        bin1(0, cols - tail, J.mtl, 0);
        share.get();
        if (j.self_check) {
            SharedBuf<i32> reference(4 * 256, false);
            engine.projection.project_blocks(W, 4, reference, true);
            require(std::equal(reference.p, reference.p + reference.n, J.p), "Metal Bin1 parity");
            if (tail) {
                SharedBuf<i32> metal(tail * 256, true);
                bin1(cols - tail, tail, metal.mtl, 0);
                require(std::equal(metal.p, metal.p + metal.n, J.p + size_t(cols - tail) * 256),
                        "Accelerate Bin1 parity");
            }
        }
        lap("projection");
        compute_gram(V, rows, K, gram, false);
        if (j.self_check) {
            SharedBuf<u32> ref(gram.n, false);
            compute_gram(V, rows, K, ref, true);
            require(std::equal(ref.p, ref.p + ref.n, gram.p), "Metal Gram parity");
        }
        lap("gram");
        tr.put(u8(1));
        SampleFp3 s(tr);
        for (size_t i = 0; i < E.n; i++)
            E[i] = s.field();
        evaluate_rows(E, Y);
        LibraMaskFp3 mask(std::bit_width(unsigned(rows - 1)), os_urandom_32());
        bind_blob(tr, J.p, J.byte_size());
        bind_blob(tr, gram.p, gram.byte_size());
        bind_blob(tr, Y.p, Y.byte_size());
        bind_blob(tr, mask.coeffs.data(), mask.coeffs.size() * sizeof(mask.coeffs[0]));
        auto u2 = tr.digest();
        tr.put(u2);
        folder.sample(tr);
        if (fault == "eval")
            Y[0] = Y[0] + Fp3::one();
        lap("evaluation");
        fold(W, j.self_check);
        lap("fold");
        check_evaluation_rows();
        lap("check rows");
        check_b4(j, tr);
        lap("check B4");
        return sumcheck(tr, mask, fault, j.self_check);
    }
};
} // namespace

extern "C" bool slot_check(const Job *job, Metrics *m) {
    @autoreleasepool {
        try {
            const auto &j = *job;
            double start = now_ms();
            metal_ctx().init("build/slot.metal");
            static Engine engine;
            static DeviceChecks device;
            {
                device.run(j, *m);
                m->cone_ms = now_ms() - start;
            }
            start = now_ms();
            static ExtraTables extra;
            extra.prepare(j, *m);
            size_t height = extra.depth() + 3 +
                            ((j.products + K - 1) / K) * (40 + (engine.canon.n + 63) / 64) +
                            slot::Layout(j.claim->count).end / 64 + (engine.threshold.n + 63) / 64 +
                            ((j.quorum_n + K - 1) / K) * ((engine.quorum.n + 63) / 64);

            require(height <= UINT32_MAX / (64 * K), "slot layout exceeds index range");
            int rows = slot::Layout(j.claim->count).height;
            require(height * 64 <= size_t(slot::execution::Blake::message_start(slot::Layout(j.claim->count))),
                    "packed data overlaps message stripe");
            static std::unique_ptr<Leaf> leaf;
            if (!leaf || leaf->rows != rows)
                leaf = std::make_unique<Leaf>(rows, engine);
            m->bits = u64(K) * rows;
            if (j.pack_only)
                leaf->pack(j, device, extra);
            else
                m->rounds = leaf->run(j, device, extra);
            m->stage_ms = now_ms() - start;
            if (j.capacity || j.pack_only) {
                start = now_ms();
                const slot::Layout layout(j.claim->count);
                int fee_bits = layout.counter;
                int ledger = rows + slot::bridge::extra;
                int boundary = ledger + slot::shred::rows(j.claim->count);
                int arithmetic = boundary + slot::poh::Shape(layout.tx).rows;
                int curve = arithmetic + slot::muldiv::rows(layout.tx);
                slot::execution::Shape shape(layout.tx, curve + slot::curve::rows);
                slot::memory::Shape mem(layout.tx, shape.end);
                int total = shape.end + mem.rows();
                SharedBuf<u32> W(K * (total / 32), true), V(W.n, true);
                const slot::bridge::Lift *lift = nullptr;
                vector<int> signs;
                if (!j.pack_only) {
                    static const slot::bridge::Lift cached(engine.key);
                    lift = &cached;
                    signs = slot::bridge::signs(leaf->local_digest, rows / H);
                }
                std::atomic<bool> valid = true;
                par_for(K, [&](int k) {
                    u32 *v = V.p + k * (total / 32);
                    auto *w = W.p + k * (total / 32);
                    std::copy_n(leaf->V.p + k * (rows / 32), fee_bits / 32, v);
                    std::copy_n(leaf->W.p + k * (rows / 32), rows / 32, w);
                    int start = k * (rows / H);
                    if (j.pack_only)
                        std::fill(w + rows / 32, w + ledger / 32, 0);
                    else if (!lift->column(engine.key, signs, w,
                                           leaf->noise_buf.p + start * slot::bridge::noise,
                                           leaf->C.p + start * engine.key.cw, w + rows / 32))
                        valid = false;
                    // Alter both W and its Boolean copy before any outer
                    // commitments. Only the integer bridge should fail.
                    if (k == K - 1 && string_view(j.fault) == "bridge_residue")
                        w[(rows + slot::bridge::residue) / 32] ^= 1;
                    if (k == K - 1 && string_view(j.fault) == "bridge_quotient")
                        w[(rows + slot::bridge::quotient) / 32 + 2 * slot::bridge::width - 1] ^=
                            1u << 29;
                    for (int i = 0; i < fee_bits; i += 640) {
                        int pos = i + engine.fee.n;
                        v[pos / 32] |= (w[i / 32] & 3u) << (pos % 32);
                    }
                    std::copy(w + fee_bits / 32, w + ledger / 32, v + fee_bits / 32);
                    std::copy_n(leaf->V.p + k*(rows/32) + layout.ed/32,
                                (layout.restored-layout.ed)/32,v+layout.ed/32);
                    for (int i=0; layout.ed+512*i<layout.restored; ++i)
                        v[layout.restored/32] |= (w[layout.ed/32+i*16]&3u) << (2*i);
                    // The unused first two bits hold the virtual differences.
                    for (int i=0; i<16; ++i) {
                        auto index = layout.cpi/8 + i;
                        u8 flags = ((u8 *)w)[index];
                        ((u8 *)v)[index] = flags | (((flags>>2)^(flags>>3))&1)
                                                | ((((flags>>4)^(flags>>5))&1)<<1);
                    }
                    std::fill(w + ledger / 32, w + total / 32, 0);
                    std::fill(v + ledger / 32, v + total / 32, 0);
                });
                require(valid, "B4 quotient range");
                slot::execution::Columns columns{(u64 *)W.p, (u64 *)V.p, total / 64};
                slot::curve::pack(j, device.cells.p, W.p + curve / 32, V.p + curve / 32, total / 32, j.fault);
                slot::memory::pack(mem, j, columns.w, columns.v, total / 64, j.fault);
                columns.transitions(shape, j, j.fault);
                columns.compressions(shape, slot::execution::Blake(j.claim->blake), j, j.fault);
                slot::muldiv::pack(extra, layout.tx, W.p + arithmetic / 32, V.p + arithmetic / 32,
                                   total / 32, j.fault);
                slot::poh::pack(*j.claim, j.poh, j.poh_n, W.p + boundary / 32, V.p + boundary / 32,
                                total / 32, j.fault);
                slot::shred::pack(*j.claim, j.packets, W.p+ledger/32, V.p+ledger/32, total/32,j.fault);
                if (getenv("SLOT_PROFILE"))
                    fprintf(stderr, "bridge %.2f ms\n", now_ms() - start);
                if (j.pack_only) {
                    m->opening_ms = now_ms() - start;
                    if (j.export_fd >= 0) {
                        // No pointers or native structs on disk. The bridge is
                        // filled only after the CUDA job draws fresh masks.
                        // Rust owns the private file. Keep each write below
                        // the Darwin limit even for multi-GiB columns.
                        auto put = [&](const void *p, size_t n) {
                            auto src = static_cast<const u8 *>(p);
                            while (n) {
                                auto done = ::write(j.export_fd, src, std::min(n, size_t(1) << 28));
                                if (done < 0 && errno == EINTR)
                                    continue;
                                require(done > 0, "write CUDA witness");
                                src += done;
                                n -= done;
                            }
                        };
                        const auto &c = *j.claim;
                        u64 meta[] = {c.count, c.cu, c.sigs, c.slot, c.parent,
                                      j.products, j.quorum_n, u64(total)};
                        put("SLCUDA09", 8);
                        put(meta, sizeof(meta));
                        for (auto &hash : {c.binding, c.first_chain, c.poh_start, c.poh_end})
                            put(hash.data(), hash.size());
                        put(W.p, W.byte_size());
                        put(V.p, V.byte_size());
                        put(leaf->V.p, leaf->V.byte_size());
                    }
                    return true;
                }
                m->proof_bytes = slot::open(*j.claim, leaf->local_digest, total, W, V, leaf->gram,
                                            j.proof, j.capacity, j.self_check);
                m->opening_ms = now_ms() - start;
            }
            return true;
        } catch (const std::exception &e) {
            fprintf(stderr, "slot checks: %s\n", e.what());
            return false;
        }
    }
}
