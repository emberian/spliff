#include <spliff/zk_prover_verifier.hpp>
#include <spliff/public_wire.hpp>
#include <sys/resource.h>

namespace forest {
using namespace spliff;
using State = array<u32, 8>;
using Input = array<u32, 24>;
using Digest = array<u8, 32>;
constexpr State iv = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

static constexpr u32 SHA256_K64[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static State compress_ref(const Input &in) {
    u32 w[64];
    for (int i = 0; i < 16; ++i) w[i] = in[8 + i];
    for (int i = 16; i < 64; ++i) {
        u32 s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        u32 s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u32 a = in[0], b = in[1], c = in[2], d = in[3];
    u32 e = in[4], f = in[5], g = in[6], h = in[7];
    for (int i = 0; i < 64; ++i) {
        u32 S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        u32 ch = (e & f) ^ (~e & g);
        u32 t1 = h + S1 + ch + SHA256_K64[i] + w[i];
        u32 S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    return {in[0] + a, in[1] + b, in[2] + c, in[3] + d,
            in[4] + e, in[5] + f, in[6] + g, in[7] + h};
}

static inline State compress(const Input &in) {
#if defined(__ARM_FEATURE_SHA2)
    uint32x4_t s0 = vld1q_u32(in.data());
    uint32x4_t s1 = vld1q_u32(in.data() + 4);
    uint32x4_t s0_orig = s0, s1_orig = s1;
    uint32x4_t m0 = vld1q_u32(in.data() + 8);
    uint32x4_t m1 = vld1q_u32(in.data() + 12);
    uint32x4_t m2 = vld1q_u32(in.data() + 16);
    uint32x4_t m3 = vld1q_u32(in.data() + 20);
    auto rnd4 = [&](uint32x4_t &ma, uint32x4_t mb, uint32x4_t mc, uint32x4_t md, int r4, bool sc) {
        uint32x4_t wk = vaddq_u32(ma, vld1q_u32(SHA256_K64 + r4));
        uint32x4_t tmp = s0;
        s0 = vsha256hq_u32(s0, s1, wk);
        s1 = vsha256h2q_u32(s1, tmp, wk);
        if (sc) {
            ma = vsha256su0q_u32(ma, mb);
            ma = vsha256su1q_u32(ma, mc, md);
        }
    };
    for (int r = 0; r < 16; r += 4) {
        bool sc = (r < 12);
        rnd4(m0, m1, m2, m3, r * 4 + 0, sc);
        rnd4(m1, m2, m3, m0, r * 4 + 4, sc);
        rnd4(m2, m3, m0, m1, r * 4 + 8, sc);
        rnd4(m3, m0, m1, m2, r * 4 + 12, sc);
    }
    State res;
    vst1q_u32(res.data(), vaddq_u32(s0, s0_orig));
    vst1q_u32(res.data() + 4, vaddq_u32(s1, s1_orig));
    return res;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__SHA__)
    static const bool verified = [] {
        Input tst{};
        for (int i = 0; i < 8; ++i) tst[i] = iv[i];
        for (int i = 8; i < 24; ++i) tst[i] = u32(i * 0x9e3779b9u);
        auto r_ref = compress_ref(tst);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tst.data() + 0));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tst.data() + 4));
        __m128i tmp = _mm_shuffle_epi32(s0, 0xB1);
        s1 = _mm_shuffle_epi32(s1, 0x1B);
        __m128i abef = _mm_alignr_epi8(tmp, s1, 8);
        __m128i cdgh = _mm_blend_epi16(s1, tmp, 0xF0);
        const __m128i abef_s = abef, cdgh_s = cdgh;
        __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tst.data() + 8));
        __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tst.data() + 12));
        __m128i m2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tst.data() + 16));
        __m128i m3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tst.data() + 20));
        auto rnd = [&](__m128i &ma, __m128i mb, __m128i mc, __m128i md, int r4, bool sc) {
            __m128i wk = _mm_add_epi32(ma, _mm_loadu_si128(reinterpret_cast<const __m128i *>(SHA256_K64 + r4)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            wk = _mm_shuffle_epi32(wk, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, wk);
            if (sc) {
                ma = _mm_sha256msg1_epu32(ma, mb);
                ma = _mm_add_epi32(ma, _mm_alignr_epi8(md, mc, 4));
                ma = _mm_sha256msg2_epu32(ma, md);
            }
        };
        for (int r = 0; r < 16; r += 4) {
            bool sc = (r < 12);
            rnd(m0, m1, m2, m3, r * 4 + 0, sc);
            rnd(m1, m2, m3, m0, r * 4 + 4, sc);
            rnd(m2, m3, m0, m1, r * 4 + 8, sc);
            rnd(m3, m0, m1, m2, r * 4 + 12, sc);
        }
        abef = _mm_add_epi32(abef, abef_s);
        cdgh = _mm_add_epi32(cdgh, cdgh_s);
        tmp = _mm_shuffle_epi32(abef, 0x1B);
        cdgh = _mm_shuffle_epi32(cdgh, 0xB1);
        State r_ni;
        _mm_storeu_si128(reinterpret_cast<__m128i *>(r_ni.data() + 0), _mm_blend_epi16(tmp, cdgh, 0xF0));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(r_ni.data() + 4), _mm_alignr_epi8(cdgh, tmp, 8));
        SPLIFF_CHECK(r_ref == r_ni);
        return true;
    }();
    (void)verified;
    __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in.data() + 0));
    __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in.data() + 4));
    __m128i tmp = _mm_shuffle_epi32(s0, 0xB1);
    s1 = _mm_shuffle_epi32(s1, 0x1B);
    __m128i abef = _mm_alignr_epi8(tmp, s1, 8);
    __m128i cdgh = _mm_blend_epi16(s1, tmp, 0xF0);
    const __m128i abef_s = abef, cdgh_s = cdgh;
    __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in.data() + 8));
    __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in.data() + 12));
    __m128i m2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in.data() + 16));
    __m128i m3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in.data() + 20));
    auto rnd = [&](__m128i &ma, __m128i mb, __m128i mc, __m128i md, int r4, bool sc) {
        __m128i wk = _mm_add_epi32(ma, _mm_loadu_si128(reinterpret_cast<const __m128i *>(SHA256_K64 + r4)));
        cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
        wk = _mm_shuffle_epi32(wk, 0x0E);
        abef = _mm_sha256rnds2_epu32(abef, cdgh, wk);
        if (sc) {
            ma = _mm_sha256msg1_epu32(ma, mb);
            ma = _mm_add_epi32(ma, _mm_alignr_epi8(md, mc, 4));
            ma = _mm_sha256msg2_epu32(ma, md);
        }
    };
    for (int r = 0; r < 16; r += 4) {
        bool sc = (r < 12);
        rnd(m0, m1, m2, m3, r * 4 + 0, sc);
        rnd(m1, m2, m3, m0, r * 4 + 4, sc);
        rnd(m2, m3, m0, m1, r * 4 + 8, sc);
        rnd(m3, m0, m1, m2, r * 4 + 12, sc);
    }
    abef = _mm_add_epi32(abef, abef_s);
    cdgh = _mm_add_epi32(cdgh, cdgh_s);
    tmp = _mm_shuffle_epi32(abef, 0x1B);
    cdgh = _mm_shuffle_epi32(cdgh, 0xB1);
    State res;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(res.data() + 0), _mm_blend_epi16(tmp, cdgh, 0xF0));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(res.data() + 4), _mm_alignr_epi8(cdgh, tmp, 8));
    return res;
#else
    return compress_ref(in);
#endif
}
static void insert(Input &in, int pos, const State &value) {
    std::copy(value.begin(), value.end(), in.begin() + 8 * pos);
}
static vector<u8> bits(const State &value) {
    vector<u8> v(256);
    for (int j = 0; j < 256; ++j)
        v[j] = (value[j / 32] >> (j % 32)) & 1;
    return v;
}

struct Forest {
    const ConeDesc &cone;
    int count, k, lanes;
    explicit Forest(const ConeDesc &c, int n)
        : cone(c), count(n), k(n >= 1024  ? 1024
                               : n >= 256 ? 256
                                          : 64),
          lanes(2 * n / k) {}
    // Heap nodes occupy [0, lanes-1). The final lane merges column
    // roots down to 256, then hashes the ordered roots with SHA padding.
    template <class Join, class Chain> void tail(Join join, Chain chain) const {
        int col = 0, base = -1, width = k;
        while (width > 256) {
            int next = col;
            for (int i = 0; i < width; i += 2)
                join(col++, base, i);
            width /= 2;
            base = next;
        }
        for (int i = 0; i <= width; i += 2)
            chain(col++, base, i, width);
        SPLIFF_CHECK(col <= k);
    }
    vector<Input> heap(int col, const Digest &secret, State &root) const {
        vector<Input> nodes(lanes);
        vector<State> hashes(lanes);
        Hash h("spliff/forest/leaves/v1");
        h.put(secret);
        h.put(col);
        for (int i = lanes - 2; i >= 0; --i) {
            insert(nodes[i], 0, iv);
            if (2 * i + 2 < lanes) {
                insert(nodes[i], 1, hashes[2 * i + 1]);
                insert(nodes[i], 2, hashes[2 * i + 2]);
            } else
                h.get(nodes[i].data() + 8, 64, size_t(i) * 64);
            hashes[i] = compress(nodes[i]);
        }
        root = hashes[0];
        return nodes;
    }
    Digest prepare(const Digest &secret, vector<Input> &last, bool broken) const {
        Digest digest{};
        vector<State> roots(k), merged(k);
        last.resize(k);
        par_for(k, [&](int c) { heap(c, secret, roots[c]); });
        auto join = [&](int c, int base, int i) {
            insert(last[c], 0, iv);
            for (int j = 0; j < 2; ++j)
                insert(last[c], 1 + j, base < 0 ? roots[i + j] : merged[base + i + j]);
            merged[c] = compress(last[c]);
        };
        State state = iv;
        tail(join, [&](int c, int base, int i, int width) {
            if (i < width)
                join(c, base, i);
            else {
                last[c][8] = 0x80000000;
                last[c][23] = width * 256;
            }
            insert(last[c], 0, state);
            state = compress(last[c]);
        });
        for (int j = 0; j < 32; ++j)
            digest[j] = state[j / 4] >> (24 - 8 * (j % 4));
        if (broken)
            last[0][8] ^= 1;
        return digest;
    }
    StreamedRelation relation(const Digest &digest) const {
        Hash h("spliff/forest/tree/v1");
        h.put(cone.cone_sha256);
        h.put(count);
        h.put(digest);
        StreamedRelation rel(k, lanes, cone.n + 256, std::max<i64>(4, cone.max_reduced_l1), h.digest(),
                             [this](auto r, auto, const auto &cols, const Hash &, auto &adj) {
                                 auto row = build_eq_fp3(r);
                                 vector<Fp3> output(256), pub, gates;
                                 // A Boolean value of 2*(out-copy) forces equality.
                                 for (int j = 0; j < 256; ++j)
                                     output[j] = row[cone.n + j].times(2);
                                 Fp3 constant;
                                 cone.adjoint_fp3_split({row.data(), cone.n}, output, {}, constant, pub,
                                                        gates);
                                 for (u32 j = 0; j < cone.n; ++j)
                                     adj[j] = gates[j];
                                 for (int j = 0; j < 256; ++j)
                                     adj[cone.n + j] = Fp3{} - output[j];
                                 PairFp3 term{};
                                 for (auto x : cols)
                                     term = term + x * constant;
                                 return term;
                             }, StreamedRelation::V8::SharedRows);
        // Output wires can themselves be affine. The factor of two
        // applies to both the circuit output and the witness copy.
        i128 outNorm = 2 * (cone.max_reduced_l1 + 1);
        rel.descriptor.row_l1_squared_sum = cone.row_l1_squared_sum + 256 * outNorm * outNorm;
        auto &bus = rel.bus;
        auto port = [&](int bit, int lane) {
            vector<int> rows;
            for (int j = 0; j < 256; ++j)
                rows.push_back((bit + j) * lanes + lane);
            return bus.port(std::move(rows));
        };
        int root = port(cone.n, 0), out = port(cone.n, lanes - 1);
        int init = port(0, lanes - 1), left = port(256, lanes - 1), right = port(512, lanes - 1);
        vector<int> inputs, children, parents;
        vector<u8> fixed;
        auto ivbits = bits(iv);
        for (int l = 0; l < lanes - 1; ++l)
            for (int j = 0; j < 256; ++j) {
                inputs.push_back(j * lanes + l);
                fixed.push_back(ivbits[j]);
                if (l) {
                    children.push_back((cone.n + j) * lanes + l);
                    parents.push_back(((l & 1 ? 256 : 512) + j) * lanes + (l - 1) / 2);
                }
            }
        int states = bus.port(std::move(inputs));
        bus.pin_all(states, k, std::move(fixed));
        if (!children.empty()) {
            int a = bus.port(std::move(children)), b = bus.port(std::move(parents));
            for (int c = 0; c < k; ++c)
                bus.link(a, c, b, c);
        }
        auto pair = [&](int c, int base, int i) {
            for (int j = 0; j < 2; ++j)
                bus.link(j ? right : left, c, base < 0 ? root : out, std::max(0, base) + i + j);
        };
        tail(
            [&](int c, int base, int i) {
                pair(c, base, i);
                bus.pin(init, c, ivbits);
            },
            [&](int c, int base, int i, int width) {
                if (!i)
                    bus.pin(init, c, ivbits);
                else
                    bus.link(init, c, out, c - 1);
                if (i < width)
                    pair(c, base, i);
                else {
                    bus.pin(left, c, bits(State{0x80000000}));
                    bus.pin(right, c, bits(State{0, 0, 0, 0, 0, 0, 0, u32(width * 256)}));
                    State result{};
                    for (int j = 0; j < 32; ++j)
                        result[j / 4] |= u32(digest[j]) << (24 - (j % 4) * 8);
                    bus.pin(out, c, bits(result));
                }
            });
        return rel;
    }
};
} // namespace forest
#ifndef CHECK_ONLY
#include "trace.hpp"
#endif

int main(int argc, char **argv) try {
    using namespace forest;
    bool check_epochs = argc == 4 && string(argv[1]) == "--check-epochs";
    bool check_trace = check_epochs || (argc == 4 && string(argv[1]) == "--check-trace");
    if (!check_trace && argc != 6 && argc != 7)
        throw std::runtime_error("stream prove-zk|verify-zk sha COUNT PUBLIC PROOF");
    string mode = argv[1];
    int count = std::stoi(argv[3]);
    bool verify = mode == "verify-root" || mode == "verify-zk" || mode == "verify";
    bool broken = argc == 7;
    if ((!verify && !check_trace && mode != "prove-root" && mode != "prove-zk" && mode != "stream") ||
        (broken && (verify || string(argv[6]) != "break-edge")) || string(argv[2]) != "sha" || count < 64 ||
        count > 262144 || !std::has_single_bit(unsigned(count)))
        throw std::runtime_error("invalid workload");
    auto path = std::filesystem::canonical(argv[0]).parent_path() / "../cones/sha256.cone";
    auto cone = ConeDesc::load(path).with_pub_inputs(0);
    constexpr Digest pinned = {0x71, 0x3d, 0xbe, 0x09, 0xb4, 0x9e, 0xe5, 0x91, 0xb9, 0xc1, 0xb5,
                               0xe9, 0xe4, 0xbe, 0x8c, 0xf9, 0x72, 0xbf, 0x99, 0x80, 0x9b, 0xb5,
                               0x36, 0xd5, 0x41, 0xf9, 0x70, 0x20, 0xc8, 0xae, 0x89, 0xe4};
    if (cone.cone_sha256 != pinned)
        throw std::runtime_error("unexpected SHA cone");
    Forest forest(cone, count);
    Digest root{};
    if (verify) {
        if (std::filesystem::file_size(argv[4]) != 32 || std::filesystem::file_size(argv[5]) > (1 << 24))
            throw std::runtime_error("length");
        auto bytes = read_binary_file(argv[4]);
        std::copy_n(bytes.begin(), 32, root.begin());
        auto rel = forest.relation(root);
        VerifierWorkspace ws(rel);
        VerifyTimings tm{};
        if (auto err = verify_streamed_zk(ws, read_binary_file(argv[5]), &tm))
            throw std::runtime_error(err);
        printf("ACCEPT verify_ms=%.3f public_replay=0\n", tm.total_verify_ms);
    } else {
#ifdef CHECK_ONLY
        throw std::runtime_error("verify only");
#else
        // Limit concurrent reference heaps during the standalone checks.
        if (check_trace) g_max_threads = 2;
        double start = now_ms();
        Trace trace(forest, broken);
        root = trace.digest;
        auto rel = forest.relation(root);
        if (check_trace) {
            int epochs = trace.check(rel, check_epochs);
            printf("PASS trace leaves=%d K=%d lanes=%d rank=%d blocks=%d witness_digit_bytes=%zu "
                   "epochs=%d trace_scratch_bytes=0 ms=%.3f\n",
                   count, forest.k, forest.lanes, rel.shape.Rank, rel.shape.B_blks, rel.witness_digit_bytes(),
                   epochs, now_ms() - start);
        } else {
#ifdef __OBJC__
            @autoreleasepool
#endif
            {
                bool metal = false;
#ifdef SPLIFF_ENABLE_METAL
                metal = count >= 1024 && !getenv("SPLIFF_CPU");
                if (metal) metal_ctx().init(path.parent_path() / "../libspliff/kernels.metal");
#endif
                ProverWorkspace ws(rel, metal);
                ws.opening_tile_rings = 512;
                ws.on_trace_done = [&]() { trace.release(); };
                StageTimings tm{};
                auto proof = prove_streamed_zk(ws, std::ref(trace), &tm).serialize();
                write_binary_file(argv[4], root);
                write_binary_file(argv[5], proof);
                printf("commit_ms=%.3f proj_ms=%.3f gram_ms=%.3f fold_ms=%.3f "
                       "sumcheck_ms=%.3f tie_ms=%.3f outer_cap_ms=%.3f trace_ms=%.3f metal=%d\n",
                       tm.commit_ms, tm.proj_ms, tm.gram_ms, tm.fold_ms, tm.sumcheck_ms,
                       tm.tie_ms, tm.outer_cap_ms, trace.read_ms, metal);
                printf("OK prove_ms=%.3f rank=%d l1=%lld trace_scratch_bytes=0\n", now_ms() - start,
                       rel.shape.Rank, (long long)cone.max_reduced_l1);
            }
        }
#endif
    }
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    long maxrss_bytes = usage.ru_maxrss;
#else
    long maxrss_bytes = usage.ru_maxrss * 1024L;
#endif
    printf("maxrss=%ld\n", maxrss_bytes);
    if (check_trace && maxrss_bytes >= 45L * 1024 * 1024)
        throw std::runtime_error("trace exceeds RSS budget");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "REJECT %s\n", e.what());
    return 1;
}
