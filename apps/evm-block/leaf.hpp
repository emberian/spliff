#pragma once
#include "field.hpp"
#include "passes.hpp"
struct Round {
    F at0, at1, leading;
    F eval(F r) const { return at0 + r * (at1 - at0 + (r - ONE) * leading); }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};
static_assert(sizeof(Round) == 72);

// Per-shard commitment header:
// C uses 31-bit residues mod P[0], P[1] < 2^31 -> bit-packed 31-bit stream (32 residues -> 31 u32s,
// saving 65,536 B/shard = 1.90 MB across 29 shards!), plus Y and upper-triangular G!
struct ShardCommit {
    Shared<u32> c{2048 * K}, g{K * K};
    Shared<i32> y{K * K};
    template <class Fn> void write(Fn f) const {
        // Pack 524,288 31-bit residues into 507,904 u32 words!
        constexpr size_t N = 2048 * K; // 524,288 = 16,384 * 32
        vector<u32> cPack((N / 32) * 31, 0);
        for (size_t blk = 0; blk < N / 32; blk++) {
            const u32 *src = c.p + blk * 32;
            u64 *dst64 = nullptr;
            u32 *dst = cPack.data() + blk * 31;
            (void)dst64;
            u32 bitPos = 0;
            for (int i = 0; i < 32; i++) {
                u64 v = src[i] & 0x7fffffffULL;
                u32 wIdx = bitPos >> 5, bOff = bitPos & 31;
                dst[wIdx] |= u32(v << bOff);
                if (bOff + 31 > 32)
                    dst[wIdx + 1] |= u32(v >> (32 - bOff));
                bitPos += 31;
            }
        }
        f(cPack.data(), cPack.size() * sizeof(u32));
        f(y.p, y.size());
        vector<u32> gTri(K * (K + 1) / 2);
        size_t idx = 0;
        for (int a = 0; a < K; a++)
            for (int b = a; b < K; b++)
                gTri[idx++] = g[a * K + b];
        f(gTri.data(), gTri.size() * sizeof(u32));
    }
    template <class Fn> void read(Fn f) {
        constexpr size_t N = 2048 * K;
        vector<u32> cPack((N / 32) * 31);
        f(cPack.data(), cPack.size() * sizeof(u32));
        for (size_t blk = 0; blk < N / 32; blk++) {
            const u32 *src = cPack.data() + blk * 31;
            u32 *dst = c.p + blk * 32;
            u32 bitPos = 0;
            for (int i = 0; i < 32; i++) {
                u32 wIdx = bitPos >> 5, bOff = bitPos & 31;
                u64 v = src[wIdx] >> bOff;
                if (bOff + 31 > 32)
                    v |= u64(src[wIdx + 1]) << (32 - bOff);
                dst[i] = u32(v & 0x7fffffffULL);
                bitPos += 31;
            }
        }
        f(y.p, y.size());
        vector<u32> gTri(K * (K + 1) / 2);
        f(gTri.data(), gTri.size() * sizeof(u32));
        size_t idx = 0;
        for (int a = 0; a < K; a++)
            for (int b = a; b < K; b++) {
                u32 v = gTri[idx++];
                g[a * K + b] = v;
                g[b * K + a] = v;
            }
    }
};

// Base-2^16 Polynomial Carry-Cone Sumcheck Proof (for MUL256 & SECP_MODULUS)
struct PolyCarryProof {
    int bits = 0;
    vector<Round> rounds;
    F termPA{}, termPB{}, termRem{};
    explicit PolyCarryProof(int b = 0) : bits(b), rounds(b) {}
    size_t size() const {
        return bits ? rounds.size() * sizeof(Round) + 3 * sizeof(F) : 0;
    }
    template <class Fn> void io(Fn f) {
        if (!bits)
            return;
        f(rounds.data(), rounds.size() * sizeof(Round));
        f(&termPA, sizeof(F));
        f(&termPB, sizeof(F));
        f(&termRem, sizeof(F));
    }
};

// Fixed-header 16-int sub-chunk bitpacking for signed i32 folded witness W''!
// Divides W'' (N = m * 18, a multiple of 64 since m in {2^17, 2^21}) into chunks of 16 i32s:
// 1 byte header per 16-int chunk = bitwidth `bw in [0..32]` -> `bw * 16` bits = `bw * 2` bytes!
// Packing into a flat u16 payload array keeps byte length 100% invariant under payload bit-flips!
struct PackedWitness {
    static void encode(const vector<i32> &w2, vector<u8> &hdr, vector<u16> &payload) {
        size_t N = w2.size();
        CHECK(N % 16 == 0);
        size_t nChunks = N / 16;
        hdr.resize(nChunks);
        vector<u32> wordOff(nChunks + 1, 0);
        par(int((nChunks + 16383) / 16384), [&](int task) {
            size_t beg = size_t(task) * 16384, end = std::min(nChunks, beg + 16384);
            for (size_t c = beg; c < end; c++) {
                const i32 *src = w2.data() + c * 16;
                u32 maxMag = 0;
                bool any = false;
                for (int i = 0; i < 16; i++) {
                    i32 v = src[i];
                    if (v != 0)
                        any = true;
                    maxMag |= u32(v ^ (v >> 31));
                }
                u8 bw = !any ? 0 : (maxMag == 0 ? 1 : u8(32 - __builtin_clz(maxMag) + 1));
                hdr[c] = bw;
            }
        });
        u32 totalU16 = 0;
        for (size_t c = 0; c < nChunks; c++) {
            wordOff[c] = totalU16;
            totalU16 += hdr[c]; // 16 ints * bw bits / 16 bits_per_u16 = bw u16 words!
        }
        wordOff[nChunks] = totalU16;
        payload.assign(totalU16, 0);
        par(int((nChunks + 16383) / 16384), [&](int task) {
            size_t beg = size_t(task) * 16384, end = std::min(nChunks, beg + 16384);
            for (size_t c = beg; c < end; c++) {
                u8 bw = hdr[c];
                if (!bw)
                    continue;
                const i32 *src = w2.data() + c * 16;
                u16 *dst16 = payload.data() + wordOff[c];
                if (bw == 32) {
                    memcpy(dst16, src, 16 * sizeof(i32));
                    continue;
                }
                u64 mask = (1ULL << bw) - 1;
                // Pack 16 values of bw bits into `bw * 2` bytes cleanly via u64 bit buffer!
                u8 *dst8 = (u8 *)dst16;
                u32 bitPos = 0;
                for (int i = 0; i < 16; i++) {
                    u64 v = u64(u32(src[i])) & mask;
                    u32 byteIdx = bitPos >> 3, bOff = bitPos & 7;
                    u64 shifted = v << bOff;
                    int nBytes = (bOff + bw + 7) >> 3;
                    for (int b = 0; b < nBytes; b++)
                        dst8[byteIdx + b] |= u8(shifted >> (8 * b));
                    bitPos += bw;
                }
            }
        });
    }

    static bool decode(size_t N, const vector<u8> &hdr, const vector<u16> &payload,
                       vector<i32> &w2) {
        if (N % 16 != 0 || hdr.size() != N / 16)
            return false;
        size_t nChunks = hdr.size();
        vector<u32> wordOff(nChunks + 1, 0);
        u32 totalU16 = 0;
        for (size_t c = 0; c < nChunks; c++) {
            if (hdr[c] > 32)
                return false;
            wordOff[c] = totalU16;
            totalU16 += hdr[c];
        }
        if (totalU16 != payload.size())
            return false;
        w2.assign(N, 0);
        par(int((nChunks + 16383) / 16384), [&](int task) {
            size_t beg = size_t(task) * 16384, end = std::min(nChunks, beg + 16384);
            for (size_t c = beg; c < end; c++) {
                u8 bw = hdr[c];
                if (!bw)
                    continue;
                const u16 *src16 = payload.data() + wordOff[c];
                i32 *dst = w2.data() + c * 16;
                if (bw == 32) {
                    memcpy(dst, src16, 16 * sizeof(i32));
                    continue;
                }
                u64 mask = (1ULL << bw) - 1;
                int shift = 32 - bw;
                const u8 *src8 = (const u8 *)src16;
                u32 bitPos = 0;
                for (int i = 0; i < 16; i++) {
                    u32 byteIdx = bitPos >> 3, bOff = bitPos & 7;
                    int nBytes = (bOff + bw + 7) >> 3;
                    u64 acc = 0;
                    for (int b = 0; b < nBytes; b++)
                        acc |= u64(src8[byteIdx + b]) << (8 * b);
                    u32 raw = u32((acc >> bOff) & mask);
                    dst[i] = (i32(raw << shift)) >> shift;
                    bitPos += bw;
                }
            }
        });
        return true;
    }
};

// Cross-Shard Batched Table Proof!
struct TableProof {
    Kind kind;
    int m;
    vector<ShardCommit> shards;
    vector<Round> rounds;
    vector<Factors> endV; // S x 18 terminal field evaluations V'^(s)(r*)[0..17]!
    vector<i32> w2;       // Cross-shard INT8-folded 18-column witness W'' = sum_s W'^(s) B^(s)
    PolyCarryProof poly;
    size_t lastWireBytes = 0;

    TableProof(const Shape &s, size_t nShards)
        : kind(s.kind), m(s.m), shards(nShards), rounds(s.bits), endV(nShards),
          w2(size_t(T) * s.m) {
        if (isPolyMulKind(s.kind)) {
            int sBits = nShards <= 1 ? 0 : (32 - __builtin_clz(unsigned(nShards - 1)));
            int instBits = s.kind == SECP_MODULUS ? 21 : 20;
            poly = PolyCarryProof(instBits + sBits);
        }
    }

    template <class Wire> void write(Wire &wire) {
        u64 before = wire.bytes;
        for (auto &sc : shards)
            sc.write([&](const void *p, size_t n) { wire.io(const_cast<void *>(p), n); });
        wire.io(rounds.data(), rounds.size() * sizeof(Round));
        wire.io(endV.data(), endV.size() * sizeof(Factors));
        if (kind != RECORDS) {
            vector<u8> hdr;
            vector<u16> payload;
            PackedWitness::encode(w2, hdr, payload);
            u64 nWords = payload.size();
            wire.field(nWords);
            wire.io(hdr.data(), hdr.size());
            wire.io(payload.data(), payload.size() * sizeof(u16));
        }
        poly.io([&](void *p, size_t n) { wire.io(p, n); });
        lastWireBytes = wire.bytes - before;
    }

    template <class Wire> bool read(Wire &wire) {
        u64 before = wire.bytes;
        for (auto &sc : shards)
            sc.read([&](void *p, size_t n) { wire.io(p, n); });
        wire.io(rounds.data(), rounds.size() * sizeof(Round));
        wire.io(endV.data(), endV.size() * sizeof(Factors));
        if (kind != RECORDS) {
            u64 nWords = 0;
            wire.field(nWords);
            size_t N = size_t(T) * m;
            if (nWords > N * 2)
                return false;
            vector<u8> hdr(N / 16);
            vector<u16> payload(nWords);
            wire.io(hdr.data(), hdr.size());
            wire.io(payload.data(), payload.size() * sizeof(u16));
            if (!PackedWitness::decode(N, hdr, payload, w2))
                return false;
        }
        poly.io([&](void *p, size_t n) { wire.io(p, n); });
        lastWireBytes = wire.bytes - before;
        return true;
    }
};

// Chunked hashing with explicit framing. All fields little-endian on this platform.
static void bindBlob(Hash &h, const void *ptr, size_t n) {
    constexpr int chunk = 65536;
    vector<array<u8, 32>> parts((n + chunk - 1) / chunk);
    par(int(parts.size()), [&](int i) {
        Hash b(PC_WIRE_PREFIX "/blob/v1");
        b.put(i);
        size_t off = size_t(i) * chunk;
        b.bytes((const u8 *)ptr + off, std::min(n - off, size_t(chunk)));
        parts[i] = b.digest();
    });
    h.put(u64(n));
    h.bytes(parts.data(), parts.size() * 32);
}

// Unified Table Transcript for S shards of the same table kind:
// 1. Binds all S shard statements & C^(s) -> expands ONE shared Bin1^2 projection J!
// 2. Binds all S shard (Y^(s), G^(s)) -> draws alpha^(0)..alpha^(S-1), Mixer (a, d), and gamma!
// 3. Runs ONE shared 21-round (or 17-round) sumcheck -> binds endV[0..S-1][0..17] -> draws CrossFold B^(s)!
// 4. Binds W'' -> runs PolyCarryProof sumcheck (for MUL256 & SECP_MODULUS)!
struct TableTranscript {
    Hash h{PC_WIRE_PREFIX "/B4/coeff/v2/positive-cone/turbo-table"};
    TableTranscript(const Digest &root, Kind kind, size_t totalCount, size_t nShards) {
        h.put(root);
        h.put(u32(kind));
        h.put(u64(totalCount));
        h.put(u64(nShards));
    }
    Hash bindAllC(const Shape &s, const vector<Statement> &stmts, const TableProof &tp) {
        h.put(s.n);
        h.put(s.kind);
        h.put(s.lanes);
        h.put(s.bits);
        h.put(P);
        h.put(K);
        h.put(T);
        for (size_t i = 0; i < stmts.size(); i++) {
            bindBlob(h, stmts[i].pub.data(), stmts[i].pub.size() * 8);
            bindBlob(h, tp.shards[i].c.p, tp.shards[i].c.size());
        }
        h.put(1u);
        Hash j(PC_WIRE_PREFIX "/Bin1sq/v1");
        j.put(h.digest());
        return j;
    }
    void bindAllYG(const TableProof &tp, vector<Fold> &folds, Mixer &mixOut, vector<F> &gammasOut) {
        for (size_t i = 0; i < tp.shards.size(); i++) {
            bindBlob(h, tp.shards[i].y.p, tp.shards[i].y.size());
            bindBlob(h, tp.shards[i].g.p, tp.shards[i].g.size());
        }
        h.put(2u);
        for (size_t i = 0; i < folds.size(); i++) {
            Hash fi = h;
            fi.put(u32(i));
            folds[i].sample(fi);
        }
        h.put(3u);
        Sample s(h);
        mixOut = s.mixer();
        F gamma = s.field();
        gammasOut.resize(tp.shards.size());
        F cur = ONE;
        for (size_t i = 0; i < tp.shards.size(); i++) {
            gammasOut[i] = cur;
            cur = cur * gamma;
        }
    }
    void bindEndV(const TableProof &tp, vector<array<array<i8, T>, T>> &BOut) {
        h.bytes(tp.endV.data(), tp.endV.size() * sizeof(Factors));
        h.put(4u);
        int S = int(tp.shards.size());
        BOut.resize(S);
        if (S == 1) {
            for (int t = 0; t < T; t++)
                for (int u = 0; u < T; u++)
                    BOut[0][t][u] = (t == u) ? 1 : 0;
            return;
        }
        size_t need = size_t(S) * T * T;
        vector<u8> raw(need * 2 + 256);
        h.get(raw.data(), raw.size());
        size_t pos = 0;
        for (int s = 0; s < S; s++)
            for (int t = 0; t < T; t++)
                for (int u = 0; u < T; u++) {
                    for (;;) {
                        CHECK(pos < raw.size());
                        u8 v = raw[pos++];
                        // 15 uniform values in [-7..7] -> 15^18 > 2^70.3 cross-shard binding soundness!
                        // Reject >= 240 (240 = 16 * 15) for exact uniformity!
                        if (v < 240) {
                            BOut[s][t][u] = i8(int(v % 15) - 7);
                            break;
                        }
                    }
                }
    }
    void bindW2(const TableProof &tp) {
        bindBlob(h, tp.w2.data(), tp.w2.size() * sizeof(i32));
        h.put(5u);
    }
};

struct Target {
    i64 gram[T][T] = {}, linear[T] = {}, sigma[T] = {};
    Target() = default;
    Target(const ShardCommit &p, const Fold &f) {
        i64 t[K][T] = {};
        for (int i = 0; i < K; i++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < T; j++)
                    t[i][j] += i64(p.g[i * K + k]) * f.alpha[k * T + j];
        for (int i = 0; i < K; i++)
            for (int j = 0; j < T; j++) {
                i64 v = f.alpha[i * T + j];
                sigma[j] += v;
                linear[j] += v * p.g[i * K + i];
                for (int k = 0; k < T; k++)
                    gram[j][k] += t[i][k] * v;
            }
    }
    F contract(const Mixer &mix) const {
        F x = {};
        for (int i = 0; i < T; i++)
            x = x + mix.a[i] * mix.dot(gram[i]).y;
        return x;
    }
};

struct PublicFold {
    vector<i16> v;
    PublicFold() = default;
    PublicFold(const Statement &s, const Fold &f) : v(size_t(s.inputs + s.outputs) * s.lanes * T) {
        if (!v.empty())
            f.cpu((const u32 *)s.pub.data(), v.data(), s.lanes * (s.inputs + s.outputs));
    }
};

// Exploits L = I_{16} (x) L_lane!
// Computes the reverse-DAG adjoint ONCE per table kind (in ~0.2 ms!), then contracts all 18
// columns against the cross-shard folded witness W'' and public inputs Pub''!
struct Adjoint {
    vector<F> lane, adj;
    Adjoint(const Dag &dag, const F *r) : adj(dag.size()) {
        int low = std::countr_zero(unsigned(dag.lanes));
        lane = eq(r, low);
        auto row = eq(r + low, dag.bits - low);
        for (int i = 0; i < dag.n; i++)
            adj[dag.v[i]] = adj[dag.v[i]] + row[i];
        for (int j = int(dag.ops.size()) - 1; j >= 0; j--) {
            auto &op = dag.ops[j];
            auto x = adj[dag.base + j];
            for (int l = 0; l < op.count; l++) {
                auto &a = adj[op.src[l]];
                a = a + x.times(op.scale[l]);
            }
        }
    }

    Factors evalCols(const Dag &dag, const i64 *sigma2, const i32 *pub2, const i32 *w2) const {
        Factors total{};
        for (int u = 0; u < T; u++)
            total[u] = adj[1] * F::from(sigma2[u]);
        constexpr int bs = 256;
        int nBlocks = (dag.n + bs - 1) / bs;
        vector<Factors> partial(nBlocks);
        par(nBlocks, [&](int block) {
            Factors acc{};
            int beg = block * bs, end = std::min(dag.n, beg + bs);
            for (int j = beg; j < end; j++) {
                F wAdj = adj[dag.wbase + j];
                if (wAdj == F{})
                    continue;
                const i32 *baseZ = w2 + size_t(j * dag.lanes) * T;
                for (int u = 0; u < T; u++) {
                    Dot d;
                    for (int k = 0; k < dag.lanes; k++)
                        d.add(lane[k], baseZ[k * T + u]);
                    acc[u] = acc[u] + d.sum() * wAdj;
                }
            }
            partial[block] = acc;
        });
        for (auto &x : partial)
            for (int u = 0; u < T; u++)
                total[u] = total[u] + x[u];

        if (dag.sim && dag.inputs > 0) {
            // Check if any adj[2 + j] is nonzero before touching pub2!
            // (For MUL256 & SECP_MODULUS, adj[2 + j] == 0 for ALL j, saving 100% of PublicFold!!)
            bool anyIn = false;
            for (int j = 0; j < dag.inputs; j++)
                if (!(adj[2 + j] == F{})) {
                    anyIn = true;
                    break;
                }
            if (anyIn) {
                int nInBlocks = (dag.inputs + bs - 1) / bs;
                vector<Factors> inPart(nInBlocks);
                par(nInBlocks, [&](int block) {
                    Factors acc{};
                    int beg = block * bs, end = std::min(dag.inputs, beg + bs);
                    for (int j = beg; j < end; j++) {
                        F inAdj = adj[2 + j];
                        if (inAdj == F{})
                            continue;
                        const i32 *baseP = pub2 + size_t(j * dag.lanes) * T;
                        for (int u = 0; u < T; u++) {
                            Dot d;
                            for (int k = 0; k < dag.lanes; k++)
                                d.add(lane[k], baseP[k * T + u]);
                            acc[u] = acc[u] + d.sum() * inAdj;
                        }
                    }
                    inPart[block] = acc;
                });
                for (auto &x : inPart)
                    for (int u = 0; u < T; u++)
                        total[u] = total[u] + x[u];
            }
        }
        return total;
    }
};

// Cross-Shard Shared-r* Sumcheck over S shards simultaneously!
struct BatchedSumcheck {
    int bits, len;
    explicit BatchedSumcheck(const Shape &s) : bits(s.bits), len(1 << s.bits) {}

    static void contractShard(int m, int paddedLen, const i16 *vf, const Mixer &mix,
                              vector<Pair> &out) {
    // Bias each signed coefficient by 32,512. Each accumulator holds 18
    // unsigned products. Remove the constant contribution after reduction.
        out.resize(paddedLen);
        constexpr int STEP = 8192;
        const F *ma = mix.a.data(), *md = mix.d.data();
        F biasA{}, biasD{};
        for (int t = 0; t < T; t++) {
            biasA = biasA + ma[t] * F{32512, 0, 0};
            biasD = biasD + md[t] * F{32512, 0, 0};
        }
        par((m + STEP - 1) / STEP, [&](int task) {
            int beg = task * STEP, end = std::min(m, beg + STEP);
            for (int j = beg; j < end; j++) {
                const i16 *v = vf + size_t(j) * T;
                u128 xa = 0, xb = 0, xc = 0, ya = 0, yb = 0, yc = 0;
#pragma clang loop unroll(full)
                for (int t = 0; t < T; t++) {
                    u64 u = u64(int(v[t]) + 32512);
                    xa += u128(ma[t].a) * u;
                    xb += u128(ma[t].b) * u;
                    xc += u128(ma[t].c) * u;
                    ya += u128(md[t].a) * u;
                    yb += u128(md[t].b) * u;
                    yc += u128(md[t].c) * u;
                }
                F fx{reduce(xa), reduce(xb), reduce(xc)};
                F fy{reduce(ya), reduce(yb), reduce(yc)};
                out[j] = {fx - biasA, fy - biasD};
            }
        });
        if (m < paddedLen)
            std::fill(out.begin() + m, out.end(), Pair{});
    }

    // Evaluate all 18 columns of V'^(s) at terminal point r* = (r_lane, r_row) using factored eq!
    static Factors evalTerminalV(const Shape &s, const i16 *vf, const F *r) {
        int low = std::countr_zero(unsigned(s.lanes));
        auto lane = eq(r, low), row = eq(r + low, s.bits - low);
        constexpr int bs = 256;
        int nBlocks = (s.n + bs - 1) / bs;
        vector<Factors> part(nBlocks);
        par(nBlocks, [&](int blk) {
            Factors acc{};
            int beg = blk * bs, end = std::min(s.n, beg + bs);
            for (int j = beg; j < end; j++) {
                F rw = row[j];
                const i16 *baseV = vf + size_t(j * s.lanes) * T;
                for (int t = 0; t < T; t++) {
                    Dot d;
                    for (int l = 0; l < s.lanes; l++)
                        d.add(lane[l], baseV[l * T + t]);
                    acc[t] = acc[t] + d.sum() * rw;
                }
            }
            part[blk] = acc;
        });
        Factors res{};
        for (auto &p : part)
            for (int t = 0; t < T; t++)
                res[t] = res[t] + p[t];
        return res;
    }

    static inline Pair dotRow(const i16 *v, const F *ma, const F *md, F biasA, F biasD) {
        u128 xa = 0, xb = 0, xc = 0, ya = 0, yb = 0, yc = 0;
#pragma clang loop unroll(full)
        for (int t = 0; t < T; t++) {
            u64 u = u64(int(v[t]) + 32512);
            xa += u128(ma[t].a) * u;
            xb += u128(ma[t].b) * u;
            xc += u128(ma[t].c) * u;
            ya += u128(md[t].a) * u;
            yb += u128(md[t].b) * u;
            yc += u128(md[t].c) * u;
        }
        return {F{reduce(xa), reduce(xb), reduce(xc)} - biasA,
                F{reduce(ya), reduce(yb), reduce(yc)} - biasD};
    }

    // Group four adjacent rows. Their two pair interpolants and their
    // difference give three quadratic products in the first challenge.
    // Evaluate those products to obtain round two before materializing
    // the quarter-size table. Each challenge still follows its message.
    void proveFused(const Shape &s, const vector<vector<i16>> &allVf, const Mixer &mix,
                    const vector<F> &gammas, F claim, Hash &trHash, vector<Round> &roundsOut,
                    vector<Factors> &endVOut, F *rOut, double &contractMs, double &roundsMs) {
        double t0 = ms();
        int S = int(allVf.size());
        const F *ma = mix.a.data(), *md = mix.d.data();
        F biasA{}, biasD{};
        for (int t = 0; t < T; t++) {
            biasA = biasA + ma[t] * F{32512, 0, 0};
            biasD = biasD + md[t] * F{32512, 0, 0};
        }

        // SINGLE PASS for BOTH Round 0 AND Round 1 messages!
        int quart = len / 4;
        constexpr int TILE = 2048;
        int nTasks = (quart + TILE - 1) / TILE;
        struct TriRound {
            Round qX{}, qY{}, qZ{};
        };
        vector<TriRound> parts(nTasks);
        par(nTasks, [&](int task) {
            TriRound acc{};
            int beg = task * TILE, end = std::min(quart, beg + TILE);
            for (int sh = 0; sh < S; sh++) {
                F g = gammas[sh];
                const i16 *vf = allVf[sh].data();
                Round sX{}, sY{}, sZ{};
                for (int j = beg; j < end; j++) {
                    int b = 4 * j;
                    Pair p0 = (b < s.m) ? dotRow(vf + size_t(b) * T, ma, md, biasA, biasD) : Pair{};
                    Pair p1 = (b + 1 < s.m) ? dotRow(vf + size_t(b + 1) * T, ma, md, biasA, biasD) : Pair{};
                    Pair p2 = (b + 2 < s.m) ? dotRow(vf + size_t(b + 2) * T, ma, md, biasA, biasD) : Pair{};
                    Pair p3 = (b + 3 < s.m) ? dotRow(vf + size_t(b + 3) * T, ma, md, biasA, biasD) : Pair{};
                    sX.at0 = sX.at0 + p0.prod();
                    sX.at1 = sX.at1 + p1.prod();
                    sX.leading = sX.leading + (p1 - p0).prod();
                    sY.at0 = sY.at0 + p2.prod();
                    sY.at1 = sY.at1 + p3.prod();
                    sY.leading = sY.leading + (p3 - p2).prod();
                    Pair z0 = p2 - p0, z1 = p3 - p1;
                    sZ.at0 = sZ.at0 + z0.prod();
                    sZ.at1 = sZ.at1 + z1.prod();
                    sZ.leading = sZ.leading + (z1 - z0).prod();
                }
                acc.qX.at0 = acc.qX.at0 + g * sX.at0;
                acc.qX.at1 = acc.qX.at1 + g * sX.at1;
                acc.qX.leading = acc.qX.leading + g * sX.leading;
                acc.qY.at0 = acc.qY.at0 + g * sY.at0;
                acc.qY.at1 = acc.qY.at1 + g * sY.at1;
                acc.qY.leading = acc.qY.leading + g * sY.leading;
                acc.qZ.at0 = acc.qZ.at0 + g * sZ.at0;
                acc.qZ.at1 = acc.qZ.at1 + g * sZ.at1;
                acc.qZ.leading = acc.qZ.leading + g * sZ.leading;
            }
            parts[task] = acc;
        });
        Round qX{}, qY{}, qZ{};
        for (auto &p : parts) {
            qX.at0 = qX.at0 + p.qX.at0;
            qX.at1 = qX.at1 + p.qX.at1;
            qX.leading = qX.leading + p.qX.leading;
            qY.at0 = qY.at0 + p.qY.at0;
            qY.at1 = qY.at1 + p.qY.at1;
            qY.leading = qY.leading + p.qY.leading;
            qZ.at0 = qZ.at0 + p.qZ.at0;
            qZ.at1 = qZ.at1 + p.qZ.at1;
            qZ.leading = qZ.leading + p.qZ.leading;
        }
        // Round 0 message!
        Round msg0{qX.at0 + qY.at0, qX.at1 + qY.at1, qX.leading + qY.leading};
        CHECK(msg0.at0 + msg0.at1 == claim);
        roundsOut[0] = msg0;
        trHash.put(0);
        trHash.put(msg0);
        F r0 = Sample(trHash).field();
        rOut[0] = r0;
        claim = msg0.eval(r0);

        // Round 1 message in O(1) time (0.000 ms!) from qX.eval(r0), qY.eval(r0), qZ.eval(r0)!!
        Round msg1{qX.eval(r0), qY.eval(r0), qZ.eval(r0)};
        CHECK(msg1.at0 + msg1.at1 == claim);
        roundsOut[1] = msg1;
        trHash.put(1);
        trHash.put(msg1);
        F r1 = Sample(trHash).field();
        rOut[1] = r1;
        claim = msg1.eval(r1);
        double tMid = ms();
        contractMs = tMid - t0;

        // Precompute M_a[c * 18 + t] = eq2[c] * ma[t] and M_d[c * 18 + t] = eq2[c] * md[t] (72 F elements!)
        // so folding 4 rows (72 i16s) into 1 Pair takes ONE 72-term unsigned u64*u16 dot product + ONE reduce()!
        auto eq2 = eq(rOut, 2);
        F Ma[4 * T], Md[4 * T];
        F biasA2{}, biasD2{};
        for (int c = 0; c < 4; c++)
            for (int t = 0; t < T; t++) {
                Ma[c * T + t] = eq2[c] * ma[t];
                Md[c * T + t] = eq2[c] * md[t];
                biasA2 = biasA2 + Ma[c * T + t] * F{32512, 0, 0};
                biasD2 = biasD2 + Md[c * T + t] * F{32512, 0, 0};
            }

        vector<vector<Pair>> tables(S, vector<Pair>(quart));
        int eigth = quart / 2;
        constexpr int TILE2 = 1024;
        int nTasks2 = (eigth + TILE2 - 1) / TILE2;
        vector<Round> part2(nTasks2);
        par(nTasks2, [&](int task) {
            Round sum2 = {};
            int beg = task * TILE2, end = std::min(eigth, beg + TILE2);
            for (int sh = 0; sh < S; sh++) {
                F g = gammas[sh];
                const i16 *vf = allVf[sh].data();
                Pair *dst = tables[sh].data();
                Round sSum = {};
                for (int j = beg; j < end; j++) {
                    Pair xy[2];
                    for (int h = 0; h < 2; h++) {
                        int b = 4 * (2 * j + h);
                        if (b + 3 < s.m) {
                            const i16 *v = vf + size_t(b) * T;
                            u128 xa = 0, xb = 0, xc = 0, ya = 0, yb = 0, yc = 0;
#pragma clang loop unroll(full)
                            for (int k = 0; k < 4 * T; k++) {
                                u64 u = u64(int(v[k]) + 32512);
                                xa += u128(Ma[k].a) * u;
                                xb += u128(Ma[k].b) * u;
                                xc += u128(Ma[k].c) * u;
                                ya += u128(Md[k].a) * u;
                                yb += u128(Md[k].b) * u;
                                yc += u128(Md[k].c) * u;
                            }
                            xy[h] = {F{reduce(xa), reduce(xb), reduce(xc)} - biasA2,
                                     F{reduce(ya), reduce(yb), reduce(yc)} - biasD2};
                        } else {
                            Pair accP{};
                            for (int c = 0; c < 4; c++)
                                if (b + c < s.m)
                                    accP = accP + dotRow(vf + size_t(b + c) * T, ma, md, biasA, biasD) * eq2[c];
                            xy[h] = accP;
                        }
                    }
                    dst[2 * j] = xy[0];
                    dst[2 * j + 1] = xy[1];
                    sSum.at0 = sSum.at0 + xy[0].prod();
                    sSum.at1 = sSum.at1 + xy[1].prod();
                    sSum.leading = sSum.leading + (xy[1] - xy[0]).prod();
                }
                sum2.at0 = sum2.at0 + g * sSum.at0;
                sum2.at1 = sum2.at1 + g * sSum.at1;
                sum2.leading = sum2.leading + g * sSum.leading;
            }
            part2[task] = sum2;
        });
        Round msg2 = {};
        for (auto &q : part2) {
            msg2.at0 = msg2.at0 + q.at0;
            msg2.at1 = msg2.at1 + q.at1;
            msg2.leading = msg2.leading + q.leading;
        }
        CHECK(msg2.at0 + msg2.at1 == claim);
        roundsOut[2] = msg2;
        trHash.put(2);
        trHash.put(msg2);
        F r2 = Sample(trHash).field();
        rOut[2] = r2;
        claim = msg2.eval(r2);

        vector<vector<Pair>> scratch(S, vector<Pair>(eigth));
        par(nTasks2, [&](int task) {
            int beg = task * TILE2, end = std::min(eigth, beg + TILE2);
            for (int sh = 0; sh < S; sh++) {
                const Pair *in = tables[sh].data();
                Pair *out = scratch[sh].data();
                for (int j = beg; j < end; j++) {
                    Pair x = in[2 * j], y = in[2 * j + 1];
                    out[j] = x + (y - x) * r2;
                }
            }
        });

        vector<Pair *> inPtr(S), outPtr(S);
        for (int sh = 0; sh < S; sh++) {
            tables[sh].resize(eigth / 2);
            inPtr[sh] = scratch[sh].data();
            outPtr[sh] = tables[sh].data();
        }

        // Remaining rounds i = 3 .. bits-1 (starting from curLen = len / 8 — ONLY 131 MiB across 21 shards!!)
        int curLen = eigth;
        for (int i = 3; i < bits; i++) {
            curLen /= 2;
            int tasks = curLen * S >= 8192 ? std::min(24, std::max(1, curLen / 512)) : 1;
            int step = (curLen + tasks - 1) / tasks;
            vector<Round> part(tasks);
            par(tasks, [&](int task) {
                Round sum = {};
                int beg = task * step, end = std::min(curLen, beg + step);
                if (beg >= end)
                    return;
                for (int sh = 0; sh < S; sh++) {
                    F g = gammas[sh];
                    const Pair *in = inPtr[sh];
                    Round sSum = {};
                    for (int j = beg; j < end; j++) {
                        Pair x = in[2 * j], y = in[2 * j + 1];
                        sSum.at0 = sSum.at0 + x.prod();
                        sSum.at1 = sSum.at1 + y.prod();
                        sSum.leading = sSum.leading + (y - x).prod();
                    }
                    sum.at0 = sum.at0 + g * sSum.at0;
                    sum.at1 = sum.at1 + g * sSum.at1;
                    sum.leading = sum.leading + g * sSum.leading;
                }
                part[task] = sum;
            });
            Round msg = {};
            for (auto &q : part) {
                msg.at0 = msg.at0 + q.at0;
                msg.at1 = msg.at1 + q.at1;
                msg.leading = msg.leading + q.leading;
            }
            CHECK(msg.at0 + msg.at1 == claim);
            roundsOut[i] = msg;
            trHash.put(i);
            trHash.put(msg);
            F ri = Sample(trHash).field();
            rOut[i] = ri;
            claim = msg.eval(ri);
            par(tasks, [&](int task) {
                int beg = task * step, end = std::min(curLen, beg + step);
                if (beg >= end)
                    return;
                for (int sh = 0; sh < S; sh++) {
                    const Pair *in = inPtr[sh];
                    Pair *out = outPtr[sh];
                    for (int j = beg; j < end; j++) {
                        Pair x = in[2 * j], y = in[2 * j + 1];
                        out[j] = x + (y - x) * ri;
                    }
                }
            });
            for (int sh = 0; sh < S; sh++)
                std::swap(inPtr[sh], outPtr[sh]);
        }

        // Terminal V'^(s)(r*) evaluations across all S shards * blocks
        int low = std::countr_zero(unsigned(s.lanes));
        auto lane = eq(rOut, low), row = eq(rOut + low, s.bits - low);
        constexpr int bs = 1024;
        int nBlocks = (s.n + bs - 1) / bs;
        vector<Factors> allPart(S * nBlocks);
        par(S * nBlocks, [&](int tid) {
            int sh = tid / nBlocks, blk = tid % nBlocks;
            const i16 *vf = allVf[sh].data();
            Factors acc{};
            int beg = blk * bs, end = std::min(s.n, beg + bs);
            for (int j = beg; j < end; j++) {
                F rw = row[j];
                if (rw == F{})
                    continue;
                const i16 *baseV = vf + size_t(j * s.lanes) * T;
                i128 sa[T] = {}, sb[T] = {}, sc[T] = {};
                for (int l = 0; l < 16; l++) {
                    F lw = lane[l];
                    const i16 *vl = baseV + l * T;
#pragma clang loop unroll(full)
                    for (int t = 0; t < T; t++) {
                        i64 w = vl[t];
                        sa[t] += i128(lw.a) * w;
                        sb[t] += i128(lw.b) * w;
                        sc[t] += i128(lw.c) * w;
                    }
                }
                for (int t = 0; t < T; t++) {
                    F dSum{fromSigned(sa[t]), fromSigned(sb[t]), fromSigned(sc[t])};
                    acc[t] = acc[t] + dSum * rw;
                }
            }
            allPart[tid] = acc;
        });
        F termSum = {};
        for (int sh = 0; sh < S; sh++) {
            Factors res{};
            for (int blk = 0; blk < nBlocks; blk++)
                for (int t = 0; t < T; t++)
                    res[t] = res[t] + allPart[sh * nBlocks + blk][t];
            endVOut[sh] = res;
            Pair endPair{};
            for (int t = 0; t < T; t++) {
                endPair.x = endPair.x + mix.a[t] * endVOut[sh][t];
                endPair.y = endPair.y + mix.d[t] * endVOut[sh][t];
            }
            CHECK(endPair == inPtr[sh][0]);
            termSum = termSum + gammas[sh] * endPair.prod();
        }
        CHECK(claim == termSum);
        roundsMs = ms() - tMid;
    }
};

static bool verifyBatchedRounds(const TableProof &tp, const Mixer &mix, const vector<F> &gammas,
                                F claim, Hash &trHash, F *rOut) {
    for (int i = 0; i < int(tp.rounds.size()); i++) {
        auto q = tp.rounds[i];
        if (!q.valid() || q.at0 + q.at1 != claim)
            return false;
        trHash.put(i);
        trHash.put(q);
        rOut[i] = Sample(trHash).field();
        claim = q.eval(rOut[i]);
    }
    F termSum = {};
    for (size_t s = 0; s < tp.endV.size(); s++) {
        Pair endPair{};
        for (int t = 0; t < T; t++) {
            if (!tp.endV[s][t].valid())
                return false;
            endPair.x = endPair.x + mix.a[t] * tp.endV[s][t];
            endPair.y = endPair.y + mix.d[t] * tp.endV[s][t];
        }
        termSum = termSum + gammas[s] * endPair.prod();
    }
    return claim == termSum;
}

// Upgrade 1: Base-2^16 Polynomial Carry-Cone Sumcheck & Witness-Tie Verification
// Supports both MUL256 (per=208 <= 256, 30x21=630 carry bits, 20-bit hypercube/shard)
// and SECP_MODULUS (per=422 <= 512, 31x10=310 carry bits, 21-bit hypercube/shard)!
struct Mul256Poly {
    static int rlBits(Kind k) { return k == SECP_MODULUS ? 13 : 12; }
    static int rSlots(Kind k) { return k == SECP_MODULUS ? 512 : 256; }
    static int shardInstBits(Kind k) { return rlBits(k) + 8; } // 20 for MUL256, 21 for SECP_MODULUS

    static void evalPublicShard(const Statement &s, const F *zPow, vector<F> &pA, vector<F> &pB,
                                vector<F> &pC, vector<u16> &c31) {
        const int rCap = rSlots(s.kind);
        const int rlCap = rCap * 16;
        const int shardN = K * rlCap;
        pA.assign(shardN, F{});
        pB.assign(shardN, F{});
        pC.assign(shardN, F{});
        c31.assign(shardN, 0);

        if (s.kind == SECP_MODULUS) {
            // d + q * (X^2 + 977) - X^16 * q - (2^16 - X) * K(X) = 0
            // => P_A = Q(zeta), P_B = zeta^2 + 977, P_C = zeta^16 * Q(zeta) - D(zeta), c31 = 0!
            const F bConst = zPow[2] + F::from(977);
            const F z16 = zPow[16];
            par(K, [&](int col) {
                const u16 *pub = s.column(col);
                int per = s.per;
                for (int r = 0; r < per; r++) {
                    u16 q[16][16], d[16][32];
                    bool anyNonZero = false;
                    for (int f = 0; f < 3; f++) {
                        for (int j = 0; j < 4; j++) {
                            const u16 *in = pub + 64 * ((f * per + r) * 4 + j);
                            for (int limb4 = 0; limb4 < 4; limb4++) {
                                u16 val[16] = {};
                                for (int bit = 0; bit < 16; bit++) {
                                    u16 mask = in[limb4 * 16 + bit];
                                    if (!mask)
                                        continue;
                                    anyNonZero = true;
                                    for (int l = 0; l < 16; l++)
                                        val[l] |= u16(((mask >> l) & 1u) << bit);
                                }
                                int limbIdx = j * 4 + limb4;
                                if (f == 0) {
                                    for (int l = 0; l < 16; l++)
                                        q[l][limbIdx] = val[l];
                                } else if (f == 1) {
                                    for (int l = 0; l < 16; l++)
                                        d[l][limbIdx] = val[l];
                                } else {
                                    for (int l = 0; l < 16; l++)
                                        d[l][16 + limbIdx] = val[l];
                                }
                            }
                        }
                    }
                    if (!anyNonZero)
                        continue;
                    int baseIdx = col * rlCap + r * 16;
                    for (int l = 0; l < 16; l++) {
                        Dot dQ, dD;
                        for (int i = 0; i < 16; i++)
                            if (q[l][i])
                                dQ.add(zPow[i], q[l][i]);
                        for (int k = 0; k < 32; k++)
                            if (d[l][k])
                                dD.add(zPow[k], d[l][k]);
                        F qVal = dQ.sum();
                        pA[baseIdx + l] = qVal;
                        pB[baseIdx + l] = bConst;
                        pC[baseIdx + l] = z16 * qVal - dD.sum();
                    }
                }
            });
            return;
        }

        par(K, [&](int col) {
            const u16 *pub = s.column(col);
            int per = s.per;
            for (int r = 0; r < per; r++) {
                u16 a[16][16], b[16][16], c[16][32];
                bool anyNonZero = false;
                for (int f = 0; f < 4; f++) {
                    for (int j = 0; j < 4; j++) {
                        const u16 *in = pub + 64 * ((f * per + r) * 4 + j);
                        for (int limb4 = 0; limb4 < 4; limb4++) {
                            u16 val[16] = {};
                            for (int bit = 0; bit < 16; bit++) {
                                u16 mask = in[limb4 * 16 + bit];
                                if (!mask)
                                    continue;
                                anyNonZero = true;
                                for (int l = 0; l < 16; l++)
                                    val[l] |= u16(((mask >> l) & 1u) << bit);
                            }
                            int limbIdx = j * 4 + limb4;
                            if (f == 0) {
                                for (int l = 0; l < 16; l++)
                                    a[l][limbIdx] = val[l];
                            } else if (f == 1) {
                                for (int l = 0; l < 16; l++)
                                    b[l][limbIdx] = val[l];
                            } else if (f == 2) {
                                for (int l = 0; l < 16; l++)
                                    c[l][limbIdx] = val[l];
                            } else {
                                for (int l = 0; l < 16; l++)
                                    c[l][16 + limbIdx] = val[l];
                            }
                        }
                    }
                }
                if (!anyNonZero)
                    continue;
                int baseIdx = col * rlCap + r * 16;
                for (int l = 0; l < 16; l++) {
                    Dot dA, dB, dC;
                    for (int i = 0; i < 16; i++) {
                        if (a[l][i])
                            dA.add(zPow[i], a[l][i]);
                        if (b[l][i])
                            dB.add(zPow[i], b[l][i]);
                    }
                    for (int k = 0; k < 32; k++) {
                        if (c[l][k])
                            dC.add(zPow[k], c[l][k]);
                    }
                    pA[baseIdx + l] = dA.sum();
                    pB[baseIdx + l] = dB.sum();
                    pC[baseIdx + l] = dC.sum();
                    c31[baseIdx + l] = c[l][31];
                }
            }
        });
    }

    static F foldedCarryClaim(Kind kind, int per, const i32 *w2, const F *zPow, F zeta,
                              const F *eta, const vector<F> &eqTau) {
        int nLimbs = carryLimbs(kind);
        int nBits = carryBitsPerLimb(kind);
        int cb = nLimbs * nBits;
        vector<F> bw(cb);
        for (int k = 0; k < nLimbs; k++) {
            F cur = zPow[k];
            for (int bit = 0; bit < nBits; bit++) {
                bw[k * nBits + bit] = cur;
                cur = cur + cur;
            }
        }
        vector<F> part(per);
        par(per, [&](int r) {
            F rAcc = {};
            for (int l = 0; l < 16; l++) {
                F kVal = {};
                for (int w = 0; w < cb; w++) {
                    const i32 *row = w2 + size_t((r * cb + w) * 16 + l) * T;
                    Dot d;
                    for (int u = 0; u < T; u++)
                        if (row[u])
                            d.add(eta[u], row[u]);
                    kVal = kVal + d.sum() * bw[w];
                }
                rAcc = rAcc + eqTau[r * 16 + l] * kVal;
            }
            part[r] = rAcc;
        });
        F total = {};
        for (int r = 0; r < per; r++)
            total = total + part[r];
        return (F::from(1 << 16) - zeta) * total;
    }

    static void computeOmega(const vector<Fold> &folds,
                             const vector<array<array<i8, T>, T>> &B, const F *eta,
                             vector<array<F, K>> &omega) {
        int S = int(folds.size());
        omega.resize(S);
        for (int s = 0; s < S; s++) {
            for (int col = 0; col < K; col++) {
                Dot d;
                for (int u = 0; u < T; u++) {
                    i64 coeff = 0;
                    for (int t = 0; t < T; t++)
                        coeff += i64(folds[s].alpha[col * T + t]) * B[s][t][u];
                    d.add(eta[u], coeff);
                }
                omega[s][col] = d.sum();
            }
        }
    }

    static void prove(const vector<Statement> &stmts, const vector<Fold> &folds,
                      const vector<array<array<i8, T>, T>> &B, const i32 *w2, Hash &trHash,
                      PolyCarryProof &out) {
        Kind kind = stmts[0].kind;
        int S = int(stmts.size());
        int rlB = rlBits(kind);
        int instB = shardInstBits(kind);
        int rlCap = rSlots(kind) * 16;
        int totalBits = out.bits;
        int N = 1 << totalBits;
        Sample samp(trHash);
        F zeta = samp.field();
        vector<F> tau(rlB);
        for (int i = 0; i < rlB; i++)
            tau[i] = samp.field();
        F eta[T];
        for (int u = 0; u < T; u++)
            eta[u] = samp.field();

        F zPow[33];
        zPow[0] = ONE;
        for (int i = 1; i <= 32; i++)
            zPow[i] = zPow[i - 1] * zeta;
        auto eqTau = eq(tau.data(), rlB);

        vector<array<F, K>> omega;
        computeOmega(folds, B, eta, omega);

        vector<F> f1(N, F{}), f2(N, F{}), rem(N, F{});
        F topFactor = (F::from(1 << 16) - zeta) * zPow[30];
        vector<F> shardRemSum(S, F{});
        for (int s = 0; s < S; s++) {
            vector<F> pA, pB, pC;
            vector<u16> c31;
            evalPublicShard(stmts[s], zPow, pA, pB, pC, c31);
            vector<F> colRem(K, F{});
            par(K, [&](int col) {
                F w = omega[s][col];
                F localSum = {};
                for (int r = 0; r < stmts[s].per; r++) {
                    for (int l = 0; l < 16; l++) {
                        int rl = r * 16 + l;
                        int localIdx = col * rlCap + rl;
                        int globalIdx = (s << instB) + localIdx;
                        F weight = eqTau[rl] * w;
                        f1[globalIdx] = weight * pA[localIdx];
                        f2[globalIdx] = pB[localIdx];
                        F rTerm = weight * (pC[localIdx] + topFactor * F{u64(c31[localIdx]), 0, 0});
                        rem[globalIdx] = rTerm;
                        localSum = localSum + rTerm;
                    }
                }
                colRem[col] = localSum;
            });
            for (int col = 0; col < K; col++)
                shardRemSum[s] = shardRemSum[s] + colRem[col];
        }
        F pubRemTotal = {};
        for (int s = 0; s < S; s++)
            pubRemTotal = pubRemTotal + shardRemSum[s];

        F carryClaim = foldedCarryClaim(kind, stmts[0].per, w2, zPow, zeta, eta, eqTau);
        F claim = carryClaim + pubRemTotal;

        vector<F> f1b(N / 2), f2b(N / 2), remb(N / 2);
        F *p1 = f1.data(), *q1 = f1b.data();
        F *p2 = f2.data(), *q2 = f2b.data();
        F *pR = rem.data(), *qR = remb.data();
        int curLen = N;
        for (int i = 0; i < totalBits; i++) {
            curLen /= 2;
            int tasks = curLen >= 8192 ? std::min(24, curLen / 1024) : 1;
            int step = (curLen + tasks - 1) / tasks;
            vector<Round> part(tasks);
            par(tasks, [&](int task) {
                Round sum = {};
                int beg = task * step, end = std::min(curLen, beg + step);
                for (int j = beg; j < end; j++) {
                    F a0 = p1[2 * j], a1 = p1[2 * j + 1];
                    F b0 = p2[2 * j], b1 = p2[2 * j + 1];
                    sum.at0 = sum.at0 + a0 * b0;
                    sum.at1 = sum.at1 + a1 * b1;
                    sum.leading = sum.leading + (a1 - a0) * (b1 - b0);
                }
                part[task] = sum;
            });
            Round msg = {};
            for (auto &q : part) {
                msg.at0 = msg.at0 + q.at0;
                msg.at1 = msg.at1 + q.at1;
                msg.leading = msg.leading + q.leading;
            }
            CHECK(msg.at0 + msg.at1 == claim);
            out.rounds[i] = msg;
            trHash.put(1000 + i);
            trHash.put(msg);
            F ri = Sample(trHash).field();
            claim = msg.eval(ri);
            par(tasks, [&](int task) {
                int beg = task * step, end = std::min(curLen, beg + step);
                for (int j = beg; j < end; j++) {
                    q1[j] = p1[2 * j] + (p1[2 * j + 1] - p1[2 * j]) * ri;
                    q2[j] = p2[2 * j] + (p2[2 * j + 1] - p2[2 * j]) * ri;
                    qR[j] = pR[2 * j] + (pR[2 * j + 1] - pR[2 * j]) * ri;
                }
            });
            std::swap(p1, q1);
            std::swap(p2, q2);
            std::swap(pR, qR);
        }
        out.termPA = p1[0];
        out.termPB = p2[0];
        out.termRem = pR[0];
        CHECK(claim == out.termPA * out.termPB);
    }

    static bool verify(const vector<Statement> &stmts, const vector<Fold> &folds,
                       const vector<array<array<i8, T>, T>> &B, const i32 *w2, Hash &trHash,
                       const PolyCarryProof &proof) {
        Kind kind = stmts[0].kind;
        int S = int(stmts.size());
        int rlB = rlBits(kind);
        int instB = shardInstBits(kind);
        int rlCap = rSlots(kind) * 16;
        int totalBits = proof.bits;
        int sBits = S <= 1 ? 0 : (32 - __builtin_clz(unsigned(S - 1)));
        if (totalBits != instB + sBits || int(proof.rounds.size()) != totalBits)
            return false;
        if (!proof.termPA.valid() || !proof.termPB.valid() || !proof.termRem.valid())
            return false;

        Sample samp(trHash);
        F zeta = samp.field();
        vector<F> tau(rlB);
        for (int i = 0; i < rlB; i++)
            tau[i] = samp.field();
        F eta[T];
        for (int u = 0; u < T; u++)
            eta[u] = samp.field();

        F zPow[33];
        zPow[0] = ONE;
        for (int i = 1; i <= 32; i++)
            zPow[i] = zPow[i - 1] * zeta;
        auto eqTau = eq(tau.data(), rlB);

        vector<array<F, K>> omega;
        computeOmega(folds, B, eta, omega);

        F topFactor = (F::from(1 << 16) - zeta) * zPow[30];
        vector<vector<F>> allPA(S), allPB(S), allPC(S);
        vector<vector<u16>> allC31(S);
        F pubRemTotal = {};
        for (int s = 0; s < S; s++) {
            evalPublicShard(stmts[s], zPow, allPA[s], allPB[s], allPC[s], allC31[s]);
            vector<F> colRem(K, F{});
            par(K, [&](int col) {
                F w = omega[s][col];
                F localSum = {};
                for (int r = 0; r < stmts[s].per; r++) {
                    for (int l = 0; l < 16; l++) {
                        int rl = r * 16 + l;
                        int localIdx = col * rlCap + rl;
                        F weight = eqTau[rl] * w;
                        localSum =
                            localSum +
                            weight * (allPC[s][localIdx] + topFactor * F{u64(allC31[s][localIdx]), 0, 0});
                    }
                }
                colRem[col] = localSum;
            });
            for (int col = 0; col < K; col++)
                pubRemTotal = pubRemTotal + colRem[col];
        }

        F carryClaim = foldedCarryClaim(kind, stmts[0].per, w2, zPow, zeta, eta, eqTau);
        F claim = carryClaim + pubRemTotal;

        vector<F> uStar(totalBits);
        for (int i = 0; i < totalBits; i++) {
            const auto &q = proof.rounds[i];
            if (!q.valid() || q.at0 + q.at1 != claim)
                return false;
            trHash.put(1000 + i);
            trHash.put(q);
            uStar[i] = Sample(trHash).field();
            claim = q.eval(uStar[i]);
        }
        if (claim != proof.termPA * proof.termPB)
            return false;

        auto eqRL = eq(uStar.data(), rlB);
        auto eqCol = eq(uStar.data() + rlB, 8);
        auto eqS = eq(uStar.data() + instB, sBits);

        F expF1 = {}, expF2 = {}, expRem = {};
        for (int s = 0; s < S; s++) {
            F ws = eqS[s];
            vector<F> cF1(K, F{}), cF2(K, F{}), cRem(K, F{});
            par(K, [&](int col) {
                F eCol = ws * eqCol[col];
                F wOmega = omega[s][col];
                F s1 = {}, s2 = {}, sR = {};
                for (int r = 0; r < stmts[s].per; r++) {
                    for (int l = 0; l < 16; l++) {
                        int rl = r * 16 + l;
                        int localIdx = col * rlCap + rl;
                        F e = eCol * eqRL[rl];
                        F weight = eqTau[rl] * wOmega;
                        s1 = s1 + e * (weight * allPA[s][localIdx]);
                        s2 = s2 + e * allPB[s][localIdx];
                        sR = sR + e * (weight * (allPC[s][localIdx] +
                                                 topFactor * F{u64(allC31[s][localIdx]), 0, 0}));
                    }
                }
                cF1[col] = s1;
                cF2[col] = s2;
                cRem[col] = sR;
            });
            for (int col = 0; col < K; col++) {
                expF1 = expF1 + cF1[col];
                expF2 = expF2 + cF2[col];
                expRem = expRem + cRem[col];
            }
        }
        return expF1 == proof.termPA && expF2 == proof.termPB && expRem == proof.termRem;
    }
};
