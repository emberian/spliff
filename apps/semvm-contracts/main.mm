#include "state.hpp"
[[maybe_unused]] static void save(const string &path, const void *p, size_t len) {
    std::ofstream o(path, std::ios::binary);
    o.write((const char *)p, len);
    o.close();
    require(bool(o), "file write");
}
static void load(const string &path, void *p, size_t len) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read((char *)p, len)) && in.peek() == EOF, "wire length");
}
#ifndef CHECK_ONLY
// Fault injection takes place before witness validation and commitment.
static void inject(Statement &s, string fault) {
    auto r = s.row(0);
    if (fault == "none" || fault == "alias")
        return;
    if (s.mode == Mode::Sem) {
        if (fault == "conservation")
            r[5] ^= 1;
        else if (fault == "product")
            r[10]++, r[2]--;
        else if (fault == "fuel")
            r[1] = r[10], r[2] = 0;
        else if (fault == "arena")
            r[25] ^= 1;
        else if (fault == "digest")
            r[21] ^= 1, r[29] ^= 1;
        else
            CHECK(false);
    } else if (s.mode == Mode::Spl) {
        if (fault == "underflow") {
            r[9] = r[104] = r[83] - 1;
            r[102] = r[106] = ~0ull;
        } else if (fault == "overflow") {
            r[61] = r[105] = ~0ull;
            r[103] = r[107] = r[83] - 1;
        } else if (fault == "decimals")
            r[84] ^= 1;
        else if (fault == "owner")
            r[23] ^= 1;
        else if (fault == "signer")
            r[94] ^= 256;
        else if (fault == "meter")
            r[100] = 104, r[101] = ~0ull;
        else
            CHECK(false);
    } else {
        if (fault == "victim" || fault == "recipient") {
            // Substitute a different account along with both boundary and
            // execution keys. All memory versions and arithmetic still match.
            u64 other[4] = {0x12345678};
            int side = fault == "victim" ? 0 : 4;
            put4(r + 20 + side, accountKey(s.mode, other));
            put4(r + 44 + side, accountKey(s.mode, other));
            r[28 + side] = r[52 + side] = ~0ull;
            if (!side)
                r[68] = r[52];
            transfer(r);
        } else if (fault == "slot")
            r[44] ^= 1;
        else if (fault == "key")
            r[44] ^= 1, r[20] ^= 1;
        else if (fault == "selector")
            r[16] ^= 1;
        else if (fault == "value")
            r[12] = 1;
        else if (fault == "gas")
            r[17]--, r[18] = ~0ull;
        else if (fault == "underflow") {
            r[28] = r[52] = r[68] = r[8] - 1;
            transfer(r);
        } else if (fault == "overflow" || fault == "wrapzero") {
            if (fault == "wrapzero")
                r[8] = 1;
            for (int j = 0; j < 4; j++)
                r[32 + j] = r[56 + j] = ~0ull;
            transfer(r);
        } else if (fault == "second")
            r[68] ^= 1;
        else
            CHECK(false);
    }
}
#endif
static Mode parse(string w) {
    for (int i = 0; i < 4; i++)
        if (w == names[i])
            return Mode(i);
    throw std::runtime_error("mode");
}
static int command(int argc, char **argv) {

    require(argc == 7 || argc == 8,
            "usage: wordcone cpu|metal|verify sem|spl|evm|core lanes reps statement proof [fault]");
    string action = argv[1], fault = argc == 8 ? argv[7] : "none";
    Mode mode = parse(argv[2]);
    int l = std::stoi(argv[3]), trials = std::stoi(argv[4]);
    require(trials >= 0 && trials <= 100 && l >= 8 &&
                l <= (mode == Mode::Full  ? 256
                      : mode == Mode::Sem ? 128
                                          : 512) &&
                std::has_single_bit(unsigned(l)),
            "size");
#ifdef __linux__
    require(action != "metal", "Metal requires macOS");
#endif
    if (action == "verify") spliff::g_max_threads = 1;
    double start = now_ms();
    if (mode == Mode::Spl)
        tokenProgram();
    Statement s(mode, l, action == "verify");
#ifdef CHECK_ONLY
    require(action == "verify", "CPU checker accepts verify only");
#elif defined(SPLIFF_ENABLE_METAL)
    if (action == "metal")
        spliff::metal_ctx().init("../../prover/libspliff/kernels.metal");
#endif
    contract::Public pub(s);
    if (action == "verify") {
        double built = now_ms();
        pub.load(argv[5]);
        pub.memory();
        vector<u8> wire;
        struct stat st{};
        require(!stat(argv[6], &st) && st.st_size > 0 && size_t(st.st_size) < (1 << 24), "wire length");
        wire.resize(st.st_size);
        load(argv[6], wire.data(), wire.size());
        auto rel = contract::relation(pub, pub.digest());
        spliff::VerifierWorkspace ws(rel);
        double setup = now_ms();
        printf("CHECK_SETUP,%.6f,%.6f\n", built - start, setup - built);
        for (int trial = 0; trial <= trials; ++trial) {
            double t = now_ms();
            if (auto err = spliff::verify_streamed_zk(ws, wire, nullptr, &pub.prefix))
                throw std::runtime_error(err);
            double end = now_ms();
            printf("ACCEPT,%s,%d,%.6f,%.6f,%.6f,%.6f\n", s.name(), trial, 0., end - t, end - t, end - start);
        }
        return 0;
    }
#ifdef CHECK_ONLY
    throw std::runtime_error("CPU checker accepts verify only");
#else
    require(action == "metal" || action == "cpu", "engine");
    bool cpu = action == "cpu";
    s.generate();
    if (fault == "alias") {
        require(mode == Mode::Spl, "alias mode");
        std::copy_n(s.row(0) + 27, 4, s.row(0) + 79);
    }
    printf("FIELDS,mode,engine,trial,execute,public_pack,Gram,remaining,total\n");
    Trace data(s);
    std::optional<spliff::StreamedRelation> rel;
    std::optional<spliff::ProverWorkspace> ws;
    double setup = now_ms();
    contract::Digest prior{}, statement{};
    for (int trial = 0; trial <= trials; ++trial) {
        double t = now_ms();
        s.run();
        inject(s, fault);
        double exec = now_ms();
        pub.pack();
        pub.memory();
        double packed = now_ms();
        if (!trial) {
            statement = pub.digest();
            rel.emplace(contract::relation(pub, statement));
            CHECK(data.blocks == rel->shape.B_blks);
            ws.emplace(*rel, !cpu);
            // Five 64-word weight vectors per ring, per worker. Use
            // 1.25 MiB tiles and fold in triples until the two remaining
            // K0 tables together hold at most 2^20 pairs (128 MiB).
            ws->opening_tile_rings = 512;
#ifdef SPLIFF_ENABLE_METAL
            // Metal materializes every expanded key page for a hop.
            // Keep large keys on the paged CPU path. Stage 1 and small
            // commitments still use the selected device.
            for (size_t i = 0; i < ws->spec_spliff.steps.size(); ++i) {
                const auto &step = ws->spec_spliff.steps[i];
                size_t expanded = size_t(step.r_col) * step.kb * 3 * 8 * 64 * sizeof(float);
                if (expanded > (256u << 20)) ws->pk_spliff.hop_keys[i].use_metal = false;
            }
#endif
            const auto &hop = ws->spec_spliff.steps.front();
            int vars = 3 + std::bit_width(unsigned(hop.r_col - 1))
                         + std::bit_width(unsigned(hop.m_cols - 1));
            ws->opening_rounds = 3 * std::max(1, (vars - 20 + 2) / 3);
        } else {
            require(statement == pub.digest(), "changed statement between trials");
        }
        spliff::StageTimings tm{};
        auto wire = spliff::prove_streamed_zk(*ws, std::ref(data), &tm, &pub.prefix).serialize();
        pub.roots = contract::stateRoots(pub.prefix, s.lanes);
        double end = now_ms();
        printf("RUN,%s,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", s.name(), action.c_str(), trial,
               exec - t, packed - exec, tm.gram_ms, end - packed - tm.gram_ms, end - t);
        if (!trial) {
            printf("SHAPE,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu\n", s.name(), l, s.count(), s.n, s.rows,
                   s.d.hashBits, s.d.sops, s.m, s.vm, rel->shape.bits, s.publicWords(),
                   pub.header() + pub.words.size() * 8);
            pub.save(argv[5]);
            save(argv[6], wire.data(), wire.size());
            printf("COLD,%.6f,%.6f\n", setup - start, now_ms() - start);
        }
        Hash h("apps/check-freshness");
        h.bytes(wire.data(), wire.size());
        require(!trial || h.digest() != prior, "reused blinding");
        prior = h.digest();
    }
    printf("REPEAT_FRESH,%d\n", trials);
    return 0;
#endif
}
int main(int argc, char **argv) {
#ifdef __OBJC__
    @autoreleasepool
#endif
    {
        try {
            return command(argc, argv);
        } catch (std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 2;
        }
    }
}
