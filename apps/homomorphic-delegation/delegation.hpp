#pragma once
#include "cone_writer.hpp"

namespace delegation {
using namespace receipt;
extern "C" const u8 sha256[], sha256_end[], simon128[], simon128_end[];
enum Mode : u8 { Seed, Tape, Delta, Stream };
constexpr int K = 64, epochs = 16;
constexpr u32 magic = 0x314c4544; // DEL1

// SIMON here has a public key schedule. Keep its reversible output private.
// Tie both input and ciphertext into the first witness block and expose
// only the XOR residuals, which the verifier fixes to zero.
inline ConeDesc private_simon(const ConeDesc &src) {
    require(src.inputs == 128 && src.outputs == 128 && !src.ties, "SIMON descriptor");
    ConeWriter w(src.inputs + src.outputs);
    auto move = [&](u32 id) -> u32 {
        if (id < 2) return id;
        if (id < src.wbase) return w.input(id - 2);
        if (id < src.base) return w.input(w.inputs + id - src.wbase);
        return ConeWriter::temp + (id - src.base);
    };
    for (auto id : src.v_rows) w.rows.push_back(move(id));
    for (auto op : src.ops) {
        for (int i = 0; i < op.count; ++i) op.src[i] = move(op.src[i]);
        w.ops.push_back(op);
    }
    for (u32 i = 0; i < src.outputs; ++i)
        w.outputs.push_back(w.add(move(src.out_wires[i]), w.input(src.inputs + i)).first);
    return ConeDesc::from_bytes(w.emit("simon-private-io")).with_pub_inputs(0);
}

struct Profile {
    Mode mode;
    bool sim;
    u8 t = 0, n = 0;
    bool blind() const { return mode == Seed || mode == Tape; }
    void validate() const {
        require(mode <= Stream && (blind() ? ((t == 2 && n == 3) || (t == 3 && n == 5))
                                           : (!t && !n)), "delegation profile");
    }
    void write(BitWriter &w) const {
        w.put_pod(magic);
        for (u8 b : {u8(mode), u8(sim), t, n}) w.put_byte(b);
    }
    static Profile read(BitReader &r) {
        u32 tag;
        u8 m{}, s{}, t{}, n{};
        require(r.get_pod(tag) && tag == magic && r.get_byte(m) && m <= Stream &&
                r.get_byte(s) && s <= 1 && r.get_byte(t) && r.get_byte(n), "DEL1 header");
        Profile p{Mode(m), bool(s), t, n};
        p.validate();
        return p;
    }
};

struct Job {
    Profile profile;
    ConeDesc native, cone;
    PublicStatement pub;
    B4Prefix pins;
    vector<u32> extra;
    int cw() const { return 512 * pub.shape.Rank; }
    size_t words() const { return size_t(cw()) * K; }
    explicit Job(Profile p) : profile(p),
        native(ConeDesc::from_bytes(p.sim ? View(simon128, simon128_end) : View(sha256, sha256_end))),
        cone(p.sim ? private_simon(native) : native.with_pub_inputs(0)), pub(statement(cone, K)) {
        require(cone.ties == cone.inputs && cone.inputs <= 1024, "leading input block");
        reset(p);
    }
    void reset(Profile p) {
        require(p.sim == profile.sim, "different delegation circuit");
        p.validate();
        profile = p;
        extra.clear();
        pins = {};
        if (p.blind()) extra.resize(p.n * words());
        if (p.mode == Delta) extra.resize(1 + cw() + 8); // index, old image, prior digest
    }
    WitnessInputs inputs() {
        WitnessInputs w;
        w.priv_in.resize(pub.shape.priv_in_u64_count());
        const int workers = std::min(K, g_max_threads);
        par_for(workers, [&](int worker) {
            vector<u64> scratch;
            for (int col = worker; col < K; col += workers) {
                auto src = w.priv_in.data() + col * cone.inputs;
                arc4random_buf(src, native.inputs * sizeof(u64));
                auto dst = profile.sim ? src + native.inputs : pub.pub.data() + col * cone.outputs;
                native.eval_64lanes(src, 1, nullptr, nullptr, 0, dst, scratch);
            }
        });
        return w;
    }
    // Bind all mode parameters and application records before the library
    // samples J. The verifier derives lengths from its embedded circuit.
    Bytes encode() {
        BitWriter w;
        w.buf.reserve(8 + (profile.sim ? 0 : pub.pub.size() * sizeof(u64))
                        + (words() + extra.size()) * sizeof(u32) + sizeof(Digest));
        profile.write(w);
        if (!profile.sim) write_planes(w, pub);
        w.put_bytes(pins.images.data(), words() * sizeof(u32));
        w.put_bytes(extra.data(), extra.size() * sizeof(u32));
        pins.context = blake3_raw_digest(w.buf.data(), w.buf.size());
        return std::move(w.buf);
    }
    void read(BitReader &r, View raw) {
        if (!profile.sim) read_planes(r, pub);
        pins.images.resize(words());
        if (profile.mode == Stream) extra.resize(epochs * 8);
        require(r.get_bytes(pins.images.data(), words() * sizeof(u32)) &&
                r.get_bytes(extra.data(), extra.size() * sizeof(u32)) && r.at_exact_end(),
                "delegation statement length");
        pins.context = blake3_raw_digest(raw.data(), raw.size());
    }
};
} // namespace delegation
