#include <spliff/zk_prover_verifier.hpp>
#include <spliff/public_wire.hpp>
#include <CommonCrypto/CommonDigest.h>
#include <sys/resource.h>

namespace forest {
using namespace spliff;
using State = array<u32, 8>;
using Input = array<u32, 24>;
using Digest = array<u8, 32>;
constexpr State iv = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

static State compress(const Input &in) {
    CC_SHA256_CTX ctx{};
    CC_SHA256_Init(&ctx);
    std::copy_n(in.begin(), 8, ctx.hash);
    array<u32, 16> msg;
    for (int i = 0; i < 16; ++i)
        msg[i] = __builtin_bswap32(in[8 + i]);
    CC_SHA256_Update(&ctx, msg.data(), sizeof(msg));
    State result;
    std::copy_n(ctx.hash, 8, result.begin());
    return result;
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
    Digest generate(PackedTrace &trace, bool broken) const {
        Digest secret = os_urandom_32(), digest{};
        vector<State> roots(k), merged(k);
        vector<Input> last(k);
        for (int c = 0; c < k; ++c)
            heap(c, secret, roots[c]);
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
        vector<u64> scratch;
        for (int c = 0; c < k; ++c) {
            auto nodes = heap(c, secret, roots[c]);
            nodes.back() = last[c];
            int words = (lanes + 63) / 64;
            vector<u64> in(768 * words), w((cone.n + 256) * words), v(w.size());
            for (int i = 0; i < lanes; ++i)
                for (int j = 0; j < 768; ++j)
                    in[j * words + i / 64] |= u64((nodes[i][j / 32] >> (j % 32)) & 1) << (i % 64);
            for (int i = 0; i < words; ++i)
                cone.eval_64lanes(in.data() + i, words, w.data() + i, v.data() + i, words,
                                  w.data() + cone.n * words + i, scratch);
            auto store = [&](bool side, const vector<u64> &data) {
                if (lanes >= 64) {
                    trace.write(side, c, 0, {reinterpret_cast<const u8 *>(data.data()), data.size() * 8});
                } else {
                    vector<u8> packed(data.size() * lanes / 8);
                    for (size_t j = 0; j < data.size(); ++j)
                        for (int i = 0; i < lanes; ++i)
                            packed[(j * lanes + i) / 8] |= ((data[j] >> i) & 1) << ((j * lanes + i) % 8);
                    trace.write(side, c, 0, packed);
                }
            };
            store(false, w);
            store(true, v);
        }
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
                             });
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

int main(int argc, char **argv) try {
    using namespace forest;
    bool check_trace = argc == 4 && string(argv[1]) == "--check-trace";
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
    auto cone = ConeDesc::load(SHA_CONE).with_pub_inputs(0);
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
        g_max_threads = 2; // Limit concurrent scratch windows in the low-memory prover.
        double start = now_ms();
        PackedTrace trace(forest.relation(root).shape);
        root = forest.generate(trace, broken);
        auto rel = forest.relation(root);
        if (check_trace) {
            Hash seed("spliff/forest/check-trace/v1");
            seed.put(os_urandom_32());
            auto coeff = ColumnBus::weights(seed, rel.bus.width() * ColumnBus::reps);
            vector<i64> g(forest.k * forest.k + rel.bus.entries(forest.k));
            vector<u32> block(forest.k * 2048);
            for (int b = 0; b < rel.shape.B_blks; ++b) {
                trace(false, b, block);
                rel.bus.project(rel.shape, b, block.data(), coeff, g);
            }
            rel.bus.check(forest.k, coeff, g);
            printf("PASS trace leaves=%d K=%d lanes=%d rank=%d blocks=%d min_proof_scratch=%zu ms=%.3f\n",
                   count, forest.k, forest.lanes, rel.shape.Rank, rel.shape.B_blks, rel.min_scratch_bytes(),
                   now_ms() - start);
        } else {
            ProverWorkspace ws(rel);
            StageTimings tm{};
            auto proof = prove_streamed_zk(ws, std::cref(trace), &tm).serialize();
            write_binary_file(argv[4], root);
            write_binary_file(argv[5], proof);
            printf("OK prove_ms=%.3f bytes=%zu rank=%d l1=%lld public_replay=0\n", now_ms() - start,
                   proof.size(), rel.shape.Rank, (long long)cone.max_reduced_l1);
        }
#endif
    }
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    printf("maxrss=%ld\n", usage.ru_maxrss);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "REJECT %s\n", e.what());
    return 1;
}
