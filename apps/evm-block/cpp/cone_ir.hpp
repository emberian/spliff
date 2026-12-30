#pragma once
#include "common.hpp"

namespace zkevm {

// Single-Source Lean-Emitted CONE1 + ZMETA1 Loader, VK Hasher (`cfgDigest`), Reverse-DAG Adjoint,
// and Generic Bit-Sliced Witness Interpreter (Zero Handwritten C++ Circuits!).

enum class GateKind : u8 { InputHint = 0, AndGate = 1, FullAdder = 2, Skip7 = 3 };

struct GateInst {
    GateKind kind;
    array<u32, 7> args{};
};

struct BusPortSpec {
    u32 busTag = 0;
    bool isSend = false;
    vector<u32> multWires;
    vector<u32> bitWires;
};

enum class PolyKind : u8 { Mul256 = 0, SecpModulus = 1, Mul384 = 2 };

struct PolyPortSpec {
    PolyKind kind;
    u32 enableWire = 0;
    vector<u32> aWires, bWires, qWires, rWires, carryWires;
};

struct AffineTerm {
    u32 src;
    i8 scale;
};

struct ConeTable {
    string name;
    u32 n = 0;      // witness bits = cone rows
    u32 inputs = 0; // public bits (768 for block_anchor, 50 for opcode_lut, 0 for all 17 trace tables!)
    u32 outputs = 0;
    u32 ties = 0;
    u32 wbase = 0;
    u32 base = 0;
    u32 hintCount = 0;
    vector<u32> rows;
    vector<u32> outWires;
    // Flat offsets keep the reverse sweep contiguous and avoid a heap
    // allocation for every affine gate. Offsets survive table copies.
    struct Operations {
        vector<u32> offsets;
        vector<AffineTerm> terms;
        size_t size() const { return offsets.empty() ? 0 : offsets.size()-1; }
        bool empty() const { return !size(); }
        std::span<const AffineTerm> operator[](size_t i) const {
            return {terms.data()+offsets[i],offsets[i+1]-offsets[i]};
        }
    } ops;
    vector<GateInst> gates;
    vector<BusPortSpec> busPorts;
    vector<PolyPortSpec> polyPorts;

    u32 totalWires() const { return base + u32(ops.size()); }

    static vector<u8> slurp(const std::filesystem::path &p, Hash &vkHash) {
        std::ifstream in(p, std::ios::binary | std::ios::ate);
        require(bool(in), "missing emitted descriptor: " + p.string());
        auto sz = in.tellg();
        require(sz > 0 && sz < (1 << 24), "invalid descriptor size");
        vector<u8> buf(static_cast<size_t>(sz));
        in.seekg(0);
        require(bool(in.read((char *)buf.data(), sz)), "descriptor read failed");
        string fn = p.filename().string();
        vkHash.put(u32(fn.size()));
        vkHash.bytes(fn.data(), fn.size());
        vkHash.put(u64(buf.size()));
        vkHash.bytes(buf.data(), buf.size());
        return buf;
    }

    void decode(const string &tblName, std::span<const u8> cone, std::span<const u8> meta) {
        name = tblName;
        // 1. Parse CONE1
        {
            auto buf = cone;
            size_t pos = 0;
            auto getByte = [&]() -> u8 {
                require(pos < buf.size(), "CONE1 EOF");
                return buf[pos++];
            };
            auto getU32 = [&]() -> u32 {
                require(pos+4 <= buf.size(),"short descriptor integer");
                u32 v;
                memcpy(&v,buf.data()+pos,4);
                if constexpr (std::endian::native==std::endian::big) v = __builtin_bswap32(v);
                pos += 4;
                return v;
            };
            require(buf.size() >= 7 && memcmp(buf.data(), "CONE1 ", 6) == 0, "CONE1 magic");
            pos = 6;
            size_t nl = pos;
            while (nl < buf.size() && buf[nl] != '\n')
                nl++;
            require(nl < buf.size(), "CONE1 header newline");
            string key((const char *)buf.data() + 6, nl - 6);
            require(key == tblName, "CONE1 key mismatch");
            pos = nl + 1;

            n = getU32();
            inputs = getU32();
            outputs = getU32();
            ties = getU32();
            u32 opCount = getU32();
            require(n < 65536 && inputs < 65536 && 2 + inputs + n < 65536 && outputs < 65536 &&
                        inputs + outputs <= 65536 && ties <= std::min(inputs, n) && opCount <= 1000000,
                    "CONE1 dimension bounds");
            if (tblName == "block_anchor")
                require(inputs == 768 && ties == 768, "block_anchor public boundary must be 768 bits");
            else if (tblName == "opcode_lut")
                require(inputs == 50 && ties == 50, "opcode_lut static VK bits must be 50");
            else
                require(inputs == 0 && ties == 0, "trace table leaked nonzero public inputs!");

            wbase = 2 + inputs;
            base = wbase + n;
            rows.resize(n);
            outWires.resize(outputs);
            ops.offsets.resize(opCount+1);
            ops.terms.clear();
            ops.terms.reserve((buf.size()-pos)/5);
            for (u32 &r : rows) {
                r = getU32();
                require(r < base + opCount, "CONE1 row wire out of range");
            }
            for (u32 &o : outWires) {
                o = getU32();
                require(o < base + opCount, "CONE1 out wire out of range");
            }
            for (u32 i = 0; i < opCount; i++) {
                u8 len = getByte();
                require(len >= 1 && len <= 9, "CONE1 op arity");
                ops.offsets[i] = u32(ops.terms.size());
                for (u8 j = 0; j < len; j++) {
                    u32 src = getU32();
                    i8 sc = i8(getByte());
                    require(src > 0 && src < base + i && sc != 0, "CONE1 op term bounds");
                    ops.terms.push_back({src,sc});
                }
            }
            ops.offsets[opCount] = u32(ops.terms.size());
            require(pos == buf.size(), "CONE1 trailing bytes");
        }

        // 2. Parse ZMETA1
        {
            auto buf = meta;
            size_t pos = 0;
            auto getByte = [&]() -> u8 {
                require(pos < buf.size(), "ZMETA1 EOF");
                return buf[pos++];
            };
            auto getU32 = [&]() -> u32 {
                require(pos+4 <= buf.size(),"short descriptor integer");
                u32 v;
                memcpy(&v,buf.data()+pos,4);
                if constexpr (std::endian::native==std::endian::big) v = __builtin_bswap32(v);
                pos += 4;
                return v;
            };
            require(buf.size() >= 8 && memcmp(buf.data(), "ZMETA1 ", 7) == 0, "ZMETA1 magic");
            pos = 7;
            while (pos < buf.size() && buf[pos] != '\n')
                pos++;
            require(pos < buf.size(), "ZMETA1 newline");
            pos++;

            hintCount = getU32();
            u32 gateCount = getU32();
            u32 busCount = getU32();
            u32 polyCount = getU32();

            gates.resize(gateCount);
            u32 witProduced = 0;
            for (u32 i = 0; i < gateCount; i++) {
                u8 tag = getByte();
                require(tag <= 3, "ZMETA1 gate kind");
                gates[i].kind = GateKind(tag);
                int nArgs = tag == 0 ? 1 : tag == 1 ? 2 : tag == 2 ? 3 : 7;
                for (int j = 0; j < nArgs; j++)
                    gates[i].args[j] = getU32();
                witProduced += (tag == 3) ? 2 : 1;
            }
            require(witProduced == n, "ZMETA1 gate witness slot count mismatch");

            busPorts.resize(busCount);
            for (u32 i = 0; i < busCount; i++) {
                busPorts[i].busTag = getU32();
                busPorts[i].isSend = getByte() != 0;
                u32 mSz = getU32();
                require(mSz >= 1 && mSz <= 32, "ZMETA1 multWires size");
                busPorts[i].multWires.resize(mSz);
                for (u32 &mw : busPorts[i].multWires) {
                    mw = getU32();
                    require(mw < totalWires(), "ZMETA1 multWire range");
                }
                u32 bSz = getU32();
                require(bSz <= 8192, "ZMETA1 bitWires size");
                busPorts[i].bitWires.resize(bSz);
                for (u32 &bw : busPorts[i].bitWires) {
                    bw = getU32();
                    require(bw < totalWires(), "ZMETA1 bitWire range");
                }
            }

            polyPorts.resize(polyCount);
            for (u32 i = 0; i < polyCount; i++) {
                u8 pk = getByte();
                require(pk <= 2, "ZMETA1 poly kind");
                polyPorts[i].kind = PolyKind(pk);
                polyPorts[i].enableWire = getU32();
                require(polyPorts[i].enableWire < totalWires(), "ZMETA1 poly enable range");
                for (auto *vecPtr : {&polyPorts[i].aWires, &polyPorts[i].bWires, &polyPorts[i].qWires,
                                     &polyPorts[i].rWires, &polyPorts[i].carryWires}) {
                    u32 sz = getU32();
                    require(sz <= 2048, "ZMETA1 poly wire array size");
                    vecPtr->resize(sz);
                    for (u32 &w : *vecPtr) {
                        w = getU32();
                        require(w < totalWires(), "ZMETA1 poly wire range");
                    }
                }
            }
            require(pos == buf.size(), "ZMETA1 trailing bytes");
        }
    }

    // Reverse-DAG Adjoint: given seed weights on arbitrary wires `grad[0..totalWires()-1]` in Fp3,
    // propagates backwards through `ops` in O(|ops|) so `grad[0..base-1]` holds the exact linear
    // functional on `(0, 1, pub[0..inputs-1], w[0..n-1])`!
    void propagateAdjoint(vector<Fp3> &grad) const {
        for (int i = int(ops.size()) - 1; i >= 0; i--) {
            Fp3 g = grad[base + i];
            if (g.isZero())
                continue;
            for (const auto &term : ops[i]) {
                grad[term.src] = grad[term.src] + g.scaleInt(term.scale);
            }
        }
    }

#ifdef PROVER
    // Ultra-Fast 64-Lane Bitwise Signed 4-Bit-Plane (`[-8, +7]`) Witness & Cone-Row Evaluator!
    // Evaluates 64 independent instances simultaneously, verifies `rows[r] in {0, 1}` across all 64 lanes in 1 bitwise OR,
    // and leaves `memBit0[0..totalWires()-1]` populated for direct 64-lane busPort/polyPort extraction!
    void evalBitSliced64(const u64 *pubMasks64, const u64 *hintMasks64, u64 *outW64, u64 *outV64,
                         vector<u64> &memPlanes4, bool checkCone = true) const {
        const u32 tot = totalWires();
        if (memPlanes4.size() < size_t(tot) * 4)
            memPlanes4.resize(size_t(tot) * 4);
        u64 *b0 = memPlanes4.data();
        u64 *b1 = b0 + tot;
        u64 *b2 = b1 + tot;
        u64 *b3 = b2 + tot;

        b0[0] = b1[0] = b2[0] = b3[0] = 0ULL;
        b0[1] = ~0ULL;
        b1[1] = b2[1] = b3[1] = 0ULL;
        for (u32 j = 0; j < inputs; j++) {
            b0[2 + j] = pubMasks64[j];
            b1[2 + j] = b2[2 + j] = b3[2 + j] = 0ULL;
        }

        // 4-bit two's-complement ripple add/sub of `(x0, x1, x2, x3)` into `(s0, s1, s2, s3)`:
        auto addSigned4 = [](u64 &s0, u64 &s1, u64 &s2, u64 &s3, u64 x0, u64 x1, u64 x2, u64 x3) {
            u64 c0 = s0 & x0;
            s0 ^= x0;
            u64 t1 = s1 ^ x1;
            u64 c1 = (s1 & x1) | (t1 & c0);
            s1 = t1 ^ c0;
            u64 t2 = s2 ^ x2;
            u64 c2 = (s2 & x2) | (t2 & c1);
            s2 = t2 ^ c1;
            s3 = s3 ^ x3 ^ c2;
        };

        u32 nextOp = 0;
        auto ensureWire = [&](u32 id) {
            while (base + nextOp <= id && nextOp < ops.size()) {
                // The timed path consumes only parity. Signed affine
                // combinations reduce to XOR on the low bit.
                if (!checkCone) {
                    u64 mask = 0;
                    for (const auto &term : ops[nextOp])
                        if (term.scale & 1) mask ^= b0[term.src];
                    b0[base + nextOp] = mask;
                    ++nextOp;
                    continue;
                }
                u64 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (const auto &t : ops[nextOp]) {
                    u32 src = t.src;
                    int sc = t.scale;
                    u64 x0 = b0[src], x1 = b1[src], x2 = b2[src], x3 = b3[src];
                    if (sc < 0) {
                        // Two's-complement negate `~x + 1`:
                        u64 n0 = ~x0, n1 = ~x1, n2 = ~x2, n3 = ~x3;
                        u64 c0 = n0;
                        x0 = n0 ^ ~0ULL;
                        u64 c1 = n1 & c0;
                        x1 = n1 ^ c0;
                        u64 c2 = n2 & c1;
                        x2 = n2 ^ c1;
                        x3 = n3 ^ c2;
                        sc = -sc;
                    }
                    if (sc == 1) {
                        addSigned4(s0, s1, s2, s3, x0, x1, x2, x3);
                    } else if (sc == 2) {
                        addSigned4(s0, s1, s2, s3, 0ULL, x0, x1, x2);
                    } else if (sc == 4) {
                        addSigned4(s0, s1, s2, s3, 0ULL, 0ULL, x0, x1);
                    } else {
                        for (int rep = 0; rep < sc; rep++)
                            addSigned4(s0, s1, s2, s3, x0, x1, x2, x3);
                    }
                }
                u32 dstId = base + nextOp;
                b0[dstId] = s0;
                b1[dstId] = s1;
                b2[dstId] = s2;
                b3[dstId] = s3;
                nextOp++;
            }
        };

        u32 wIdx = 0;
        for (const auto &g : gates) {
            if (g.kind == GateKind::InputHint) {
                u64 hm = (wIdx < ties) ? pubMasks64[wIdx] : hintMasks64[g.args[0]];
                outW64[wIdx] = hm;
                u32 wid = wbase + wIdx;
                b0[wid] = hm;
                b1[wid] = b2[wid] = b3[wid] = 0ULL;
                wIdx++;
            } else if (g.kind == GateKind::AndGate) {
                ensureWire(g.args[0]);
                ensureWire(g.args[1]);
                u64 wm = b0[g.args[0]] & b0[g.args[1]];
                outW64[wIdx] = wm;
                u32 wid = wbase + wIdx;
                b0[wid] = wm;
                b1[wid] = b2[wid] = b3[wid] = 0ULL;
                wIdx++;
            } else if (g.kind == GateKind::FullAdder) {
                ensureWire(g.args[0]);
                ensureWire(g.args[1]);
                ensureWire(g.args[2]);
                u64 a = b0[g.args[0]], bb = b0[g.args[1]], c = b0[g.args[2]];
                u64 wm = (a & bb) | ((a ^ bb) & c);
                outW64[wIdx] = wm;
                u32 wid = wbase + wIdx;
                b0[wid] = wm;
                b1[wid] = b2[wid] = b3[wid] = 0ULL;
                wIdx++;
            } else {
                for (int k = 0; k < 7; k++)
                    ensureWire(g.args[k]);
                u64 a = b0[g.args[0]], bb = b0[g.args[1]], c = b0[g.args[2]];
                u64 d = b0[g.args[3]], e = b0[g.args[4]], f = b0[g.args[5]], gg = b0[g.args[6]];
                u64 u = a ^ bb ^ c, v0 = d ^ e ^ f;
                u64 a1 = (a & bb) | ((a ^ bb) & c);
                u64 b1c = (d & e) | ((d ^ e) & f);
                u64 c1 = (u & v0) | ((u ^ v0) & gg);
                u64 mLo = a1 ^ b1c ^ c1;
                u64 mHi = (a1 & b1c) | ((a1 ^ b1c) & c1);
                outW64[wIdx] = mLo;
                outW64[wIdx + 1] = mHi;
                u32 wid = wbase + wIdx;
                b0[wid] = mLo;
                b1[wid] = b2[wid] = b3[wid] = 0ULL;
                b0[wid + 1] = mHi;
                b1[wid + 1] = b2[wid + 1] = b3[wid + 1] = 0ULL;
                wIdx += 2;
            }
        }
        if (!ops.empty())
            ensureWire(tot - 1);

        for (u32 r = 0; r < n; r++) {
            u32 rw = rows[r];
            if (checkCone) {
                u64 bad = b1[rw] | b2[rw] | b3[rw];
                if (bad != 0ULL) {
                    int lane = std::countr_zero(bad);
                    int val = int((b0[rw] >> lane) & 1) | (int((b1[rw] >> lane) & 1) << 1) |
                              (int((b2[rw] >> lane) & 1) << 2) | (-(int((b3[rw] >> lane) & 1) << 3));
                    throw std::runtime_error("cone row " + std::to_string(r) +
                                             " violated {0, 1} in table " + name + " at lane " +
                                             std::to_string(lane) + " (val=" + std::to_string(val) + ")");
                }
            }
            outV64[r] = b0[rw];
        }
    }

    // Generic Bit-Sliced 16-Lane Witness & Cone-Row Evaluator!
    // Evaluates 16 independent instances simultaneously using u16 bit-masks directly from the
    // Lean-emitted `gates` and `ops` (ZERO handwritten C++ circuit code!).
    // Optionally evaluates `busPorts` and `polyPorts` if `fullMemOut != nullptr`!
    void evalBitSliced16(const u16 *pubMasks, const u16 *hintMasks, u16 *outW, u16 *outV,
                         vector<i32> &scratchMem16, bool checkCone = true) const {
        const u32 tot = totalWires();
        if (scratchMem16.size() < size_t(tot) * 16)
            scratchMem16.resize(size_t(tot) * 16);
        i32 *mem = scratchMem16.data();
        memset(mem, 0, 16 * sizeof(i32));
        for (int l = 0; l < 16; l++)
            mem[16 + l] = 1;
        for (u32 j = 0; j < inputs; j++) {
            u16 m = pubMasks[j];
            for (int l = 0; l < 16; l++)
                mem[(2 + j) * 16 + l] = (m >> l) & 1;
        }

        u32 nextOp = 0;
        auto ensureWire = [&](u32 id) {
            while (base + nextOp <= id && nextOp < ops.size()) {
                i32 *dst = mem + (base + nextOp) * 16;
                memset(dst, 0, 16 * sizeof(i32));
                for (const auto &t : ops[nextOp]) {
                    const i32 *src = mem + t.src * 16;
                    int sc = t.scale;
                    for (int l = 0; l < 16; l++)
                        dst[l] += sc * src[l];
                }
                nextOp++;
            }
        };

        u32 wIdx = 0;
        for (const auto &g : gates) {
            if (g.kind == GateKind::InputHint) {
                u16 hm = (wIdx < ties) ? pubMasks[wIdx] : hintMasks[g.args[0]];
                outW[wIdx] = hm;
                i32 *dst = mem + (wbase + wIdx) * 16;
                for (int l = 0; l < 16; l++)
                    dst[l] = (hm >> l) & 1;
                wIdx++;
            } else if (g.kind == GateKind::AndGate) {
                ensureWire(g.args[0]);
                ensureWire(g.args[1]);
                const i32 *a = mem + g.args[0] * 16;
                const i32 *b = mem + g.args[1] * 16;
                i32 *dst = mem + (wbase + wIdx) * 16;
                u16 wm = 0;
                for (int l = 0; l < 16; l++) {
                    i32 bit = (a[l] & 1) & (b[l] & 1);
                    dst[l] = bit;
                    wm |= u16(bit << l);
                }
                outW[wIdx++] = wm;
            } else if (g.kind == GateKind::FullAdder) {
                ensureWire(g.args[0]);
                ensureWire(g.args[1]);
                ensureWire(g.args[2]);
                const i32 *a = mem + g.args[0] * 16;
                const i32 *b = mem + g.args[1] * 16;
                const i32 *c = mem + g.args[2] * 16;
                i32 *dst = mem + (wbase + wIdx) * 16;
                u16 wm = 0;
                for (int l = 0; l < 16; l++) {
                    i32 s = a[l] + b[l] + c[l];
                    i32 cout = (s >> 1) & 1;
                    dst[l] = cout;
                    wm |= u16(cout << l);
                }
                outW[wIdx++] = wm;
            } else {
                for (int k = 0; k < 7; k++)
                    ensureWire(g.args[k]);
                i32 *dstLo = mem + (wbase + wIdx) * 16;
                i32 *dstHi = mem + (wbase + wIdx + 1) * 16;
                u16 mLo = 0, mHi = 0;
                for (int l = 0; l < 16; l++) {
                    i32 s = 0;
                    for (int k = 0; k < 7; k++)
                        s += mem[g.args[k] * 16 + l];
                    i32 lo = (s >> 1) & 1;
                    i32 hi = (s >> 2) & 1;
                    dstLo[l] = lo;
                    dstHi[l] = hi;
                    mLo |= u16(lo << l);
                    mHi |= u16(hi << l);
                }
                outW[wIdx] = mLo;
                outW[wIdx + 1] = mHi;
                wIdx += 2;
            }
        }
        if (!ops.empty())
            ensureWire(tot - 1);

        for (u32 r = 0; r < n; r++) {
            const i32 *src = mem + rows[r] * 16;
            u16 vm = 0;
            for (int l = 0; l < 16; l++) {
                i32 v = src[l];
                if (checkCone)
                    require(v == 0 || v == 1,
                            "cone row " + std::to_string(r) + " violated {0, 1} in table " + name +
                                " (got " + std::to_string(v) + ")");
                vm |= u16((v & 1) << l);
            }
            outV[r] = vm;
        }
    }
#endif
};

struct OsakaVk {
    static constexpr int NUM_TABLES = 19;
    static constexpr const char *TABLE_NAMES[NUM_TABLES] = {
        "block_anchor",      "opcode_lut",    "keccak_round8",     "keccak_sponge",
        "bytecode_rom",      "call_frame",    "stack_rw",          "rw_table",
        "mem_window_stream", "opcode_step",   "alu256",            "mul256_poly",
        "secp_mod_poly",     "mpt_node",      "account_leaf",      "tx_receipt_bloom",
        "sha256_block",      "secp256k1_recover", "bls_mul384_kzg"};

    array<ConeTable, NUM_TABLES> tables;
    array<array<u32, 10>, 256> opcodeLut{};
    array<u8, 480> kzgG2Bytes{}; // 10 x 48-byte big-endian coordinates emitted from Lean!
    Digest cfgDigest{};
    std::filesystem::path vkDir;

    void loadAll(const std::filesystem::path &emittedDir) {
        vkDir = emittedDir;
        Hash h("osaka/single-source-lean-cfg/v1");
        // Bind ChainID = 1 and Fork = Osaka into `cfgDigest`!
        h.put(u64(1)); // Ethereum Mainnet chainId = 1
        const char *forkName = "Osaka";
        h.bytes(forkName, 5);
        array<vector<u8>,NUM_TABLES> cones,meta;
        for (int i = 0; i < NUM_TABLES; ++i) {
            string name = TABLE_NAMES[i];
            cones[i] = ConeTable::slurp(emittedDir/(name+".cone"),h);
            meta[i] = ConeTable::slurp(emittedDir/(name+".zmeta"),h);
        }
        parChecked(NUM_TABLES,[&](int i) {
            tables[i].decode(TABLE_NAMES[i],cones[i],meta[i]);
        });
        auto lutBytes = ConeTable::slurp(emittedDir / "osaka_opcode_lut.bin", h);
        require(lutBytes.size() == 256 * 10 * 4, "osaka_opcode_lut.bin size");
        memcpy(opcodeLut.data(), lutBytes.data(), lutBytes.size());

        auto kzgBytes = ConeTable::slurp(emittedDir / "osaka_kzg_g2.bin", h);
        require(kzgBytes.size() == 480, "osaka_kzg_g2.bin size");
        memcpy(kzgG2Bytes.data(), kzgBytes.data(), 480);

        cfgDigest = h.digest();
    }

    // Build the 50-bit static verification-key word for opcode `op in [0..255]` (`1 :: op :: meta`):
    u64 packedOpcodeLutBits(int op, bool activeRow = true) const {
        if (!activeRow)
            return 0ULL;
        const auto &r = opcodeLut[op];
        u64 bits = 0;
        int pos = 0;
        auto put = [&](u64 val, int width) {
            bits |= (val & ((1ULL << width) - 1)) << pos;
            pos += width;
        };
        put(1ULL, 1); // rowActive = 1 on rows 0..255!
        put(u64(op), 8);
        put(r[0], 1);
        put(r[1], 4);
        put(r[2], 5);
        put(r[3], 5);
        put(r[4], 16);
        put(r[5], 6);
        put(r[6], 1);
        put(r[7], 1);
        put(r[8], 1);
        put(r[9], 1);
        require(pos == 50, "opcode_lut bit width");
        return bits;
    }
};

struct PublicStatement96 {
    Digest cfgDigest{};
    Digest parentHash{};
    Digest blockHash{};
};
static_assert(sizeof(PublicStatement96) == 96);

inline constexpr u16 BLS381_P_LIMBS16[24] = {
    0xaaab, 0xffff, 0xffff, 0xb9fe, 0xffff, 0xb153, 0xfffe, 0x1eab,
    0xf624, 0xf6b0, 0xd2a0, 0x6730, 0x12bf, 0xf385, 0x4b84, 0x6477,
    0xacd7, 0x434b, 0xa7b6, 0x4b1b, 0xe69a, 0x397f, 0x11ea, 0x1a01};

inline int getPublicStatementBit(const PublicStatement96 &pub, int bitIdx) {
    const u8 *raw = reinterpret_cast<const u8 *>(&pub);
    return (raw[bitIdx >> 3] >> (bitIdx & 7)) & 1;
}

#ifdef PROVER
struct TableRowBuffer {
    u32 hintCount = 0;
    u32 hintWords64 = 0;
    vector<u64> rows;
    size_t numRows = 0;
    // Sparse tables keep a 64-row write buffer. Each completed pack stores
    // one mask per 64 words and the nonzero words in their original order.
    vector<vector<u64>> packedRows;
    bool sparse = false;

    void init(u32 hCnt) {
        hintCount = hCnt;
        hintWords64 = (hCnt + 63) / 64;
        rows.clear();
        packedRows.clear();
        sparse = false;
        numRows = 0;
    }
    // Allocate once and give each chunk disjoint complete rows. Report
    // validation errors on the caller thread, never through libdispatch.
    template<class Fn> void fillRows(size_t count, Fn fn) {
        numRows = count;
        rows.assign(count * hintWords64, 0);
        constexpr size_t chunk = 512;
        const int tasks = int((count + chunk - 1) / chunk);
        parChecked(tasks, [&](int tid) {
            const size_t start = size_t(tid) * chunk;
            for (size_t i = start; i < std::min(count, start + chunk); ++i)
                fn(i, rows.data() + i * hintWords64);
        });
    }
    void useSparsePacks(size_t expectedRows) {
        require(numRows == 0, "sparse table must start empty");
        sparse = true;
        packedRows.reserve((expectedRows + 63)/64);
        rows.reserve(64 * hintWords64);
    }

    static vector<u64> compressPack(const vector<u64> &src) {
        size_t words = src.size(), live = 0;
        for (u64 x : src) live += x != 0;
        vector<u64> dst(words/64 + live);
        size_t next = words/64;
        for (size_t i = 0; i < words; ++i)
            if (src[i]) {
                dst[i/64] |= u64(1) << (i%64);
                dst[next++] = src[i];
            }
        return dst;
    }

    template<class Fn> void fillSparseRows(size_t count, Fn fn) {
        useSparsePacks(count);
        numRows = count;
        packedRows.resize(count/64);
        parChecked(int((count+511)/512), [&](int tid) {
            vector<u64> pack;
            size_t first = size_t(tid)*512;
            for (size_t base = first; base < std::min(count,first+512); base += 64) {
                size_t n = std::min(size_t(64), count-base);
                pack.assign(n*hintWords64, 0);
                for (size_t i = 0; i < n; ++i)
                    fn(base+i, pack.data()+i*hintWords64);
                if (n == 64) packedRows[base/64] = compressPack(pack);
                else rows = std::move(pack);
            }
        });
    }

    // Return up to 64 complete rows, including a possibly partial last pack.
    const u64 *readPack(size_t pack, vector<u64> &scratch) const {
        if (!sparse) return rows.data() + pack * 64 * hintWords64;
        if (pack == packedRows.size()) return rows.data();
        const auto &src = packedRows.at(pack);
        scratch.assign(size_t(hintWords64)*64, 0);
        size_t next = hintWords64;
        for (u32 group = 0; group < hintWords64; ++group)
            for (u64 m = src[group]; m; m &= m-1)
                scratch[64*group + std::countr_zero(m)] = src[next++];
        return scratch.data();
    }

    u64 *appendRow() {
        if (sparse && rows.size() == 64 * hintWords64) {
            packedRows.push_back(compressPack(rows));
            rows.clear();
        }
        size_t old = rows.size();
        rows.resize(old + hintWords64, 0ULL);
        numRows++;
        return rows.data() + old;
    }
};

struct HintCursor {
    u64 *rowPtr = nullptr;
    u32 bitPos = 0;
    void putBit(bool b) {
        if (b)
            rowPtr[bitPos >> 6] |= (1ULL << (bitPos & 63));
        bitPos++;
    }
    void putU64(u64 val, int width) {
        require(width >= 0 && width <= 64, "invalid hint width");
        if (!width) return;
        if (width < 64) val &= (1ULL << width) - 1;
        u32 word = bitPos >> 6, offset = bitPos & 63;
        rowPtr[word] |= val << offset;
        if (offset + width > 64)
            rowPtr[word + 1] |= val >> (64 - offset);
        bitPos += width;
    }
    void putU256BE(const Digest &d) {
        for (int i = 24; i >= 0; i -= 8) {
            u64 word;
            memcpy(&word, d.data() + i, 8);
            putU64(__builtin_bswap64(word), 64);
        }
    }
    void putBytesRaw(const u8 *p, int nBytes) {
        while (nBytes >= 8) {
            u64 word;
            memcpy(&word, p, 8);
            putU64(word, 64);
            nBytes -= 8;
            p += 8;
        }
        for (int i = 0; i < nBytes; ++i)
            putU64(p[i], 8);
    }
};
#endif

} // namespace zkevm
