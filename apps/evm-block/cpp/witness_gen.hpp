#pragma once
#include "crypto_traces.hpp"
#include <charconv>

namespace zkevm {

// ============================================================================
// Prover-Side Osaka Block Witness Generator (`witness_gen.hpp`)
//
// Populates all 19 single-source Lean-emitted `.cone` tables & closes all 28
// `CommittedBus` channels from Go-Ethereum's `RunBlock` trace + `ethcap-1`
// block capture (`block.json`, `codes.bin`, `pre.nodes`, `post.nodes`), with
// zero hardcoded block constants and 19 Dishonest-Prover Adversarial Fault
// Modes (`S1..S16`, `P1_B1_nonboolean`, `V6_minus_one`, `P0_uncommitted_outer`).
// ============================================================================

struct GoStep {
    u32 frame, pc, gas, cost, mem;
    u16 sp;
    u8 op, fault;
};
struct GoPort {
    u64 key;
    u32 clk, mode;
    Digest v;
};
struct GoAlu {
    u32 clock, op;
    Digest a, b, c, z;
};
struct GoCall {
    u32 id, parent, in, out, typ, status, gas, spent;
    u8 from[20], to[20];
    Digest input, output, code;
};
struct GoAccount {
    u8 address[20];
    u32 kind, epoch;
    Digest slot;
};
struct GoChange {
    u32 key, frame, clk, mode;
    Digest old, val;
};
struct GoSig {
    Digest z, r, s, x, y;
    u8 v, kind, pad[6];
};
static_assert(sizeof(GoStep) == 24 && sizeof(GoPort) == 48 && sizeof(GoAlu) == 136 &&
              sizeof(GoCall) == 168 && sizeof(GoAccount) == 60 && sizeof(GoChange) == 80 &&
              sizeof(GoSig) == 168);

struct RlpItem {
    std::span<const u8> raw, body;
    bool isList = false;

    static u64 parseNum(std::span<const u8> s) {
        require(s.size() <= 8 && (s.empty() || s[0] != 0), "RLP non-canonical integer");
        u64 x = 0;
        for (u8 b : s)
            x = (x << 8) | u64(b);
        return x;
    }

    static RlpItem take(std::span<const u8> &in) {
        require(!in.empty(), "RLP truncated");
        u8 p = in.front();
        bool list = p >= 192;
        size_t hdrLen = 0, bodyLen = 1;
        if (p >= 128) {
            int len = int(p) - (list ? 192 : 128);
            hdrLen = 1;
            if (len < 56) {
                bodyLen = size_t(len);
            } else {
                size_t k = size_t(len - 55);
                require(in.size() > k, "RLP length truncated");
                bodyLen = size_t(parseNum(in.subspan(1, k)));
                require(bodyLen >= 56, "RLP non-canonical long length");
                hdrLen += k;
            }
        }
        require(hdrLen <= in.size() && bodyLen <= in.size() - hdrLen, "RLP bounds");
        if (p == 129)
            require(in[1] >= 128, "RLP non-canonical single byte");
        RlpItem it{in.first(hdrLen + bodyLen), in.subspan(hdrLen, bodyLen), list};
        in = in.subspan(hdrLen + bodyLen);
        return it;
    }

    static RlpItem one(std::span<const u8> in) {
        RlpItem r = take(in);
        require(in.empty(), "RLP trailing bytes");
        return r;
    }

    vector<RlpItem> items() const {
        require(isList, "RLP expected list");
        std::span<const u8> s = body;
        vector<RlpItem> out;
        while (!s.empty())
            out.push_back(take(s));
        return out;
    }

    u64 num() const {
        require(!isList, "RLP expected bytes");
        return parseNum(body);
    }

    Digest hash32() const {
        require(!isList && body.size() == 32, "RLP expected 32-byte hash");
        Digest d{};
        memcpy(d.data(), body.data(), 32);
        return d;
    }

    Digest wordBE32() const {
        require(!isList && body.size() <= 32, "RLP word > 32 bytes");
        Digest d{};
        if (!body.empty())
            memcpy(d.data() + (32 - body.size()), body.data(), body.size());
        return d;
    }
};

inline vector<u8> rlpEncodeUint(u64 v) {
    if (v == 0)
        return {0x80};
    if (v < 128)
        return {u8(v)};
    u8 tmp[8];
    int len = 0;
    for (u64 x = v; x > 0; x >>= 8)
        tmp[len++] = u8(x & 0xff);
    vector<u8> out;
    out.push_back(u8(0x80 + len));
    for (int i = len - 1; i >= 0; i--)
        out.push_back(tmp[i]);
    return out;
}

inline vector<u8> rlpEncodeBytes(std::span<const u8> b) {
    if (b.size() == 1 && b[0] < 0x80)
        return {b[0]};
    vector<u8> out;
    if (b.size() < 56) {
        out.push_back(u8(0x80 + b.size()));
    } else {
        u8 tmp[8];
        int len = 0;
        for (size_t x = b.size(); x > 0; x >>= 8)
            tmp[len++] = u8(x & 0xff);
        out.push_back(u8(0xb7 + len));
        for (int i = len - 1; i >= 0; i--)
            out.push_back(tmp[i]);
    }
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

inline vector<u8> encodeHpBytes(bool isLeaf, std::span<const u8> nibs) {
    bool isOdd = (nibs.size() & 1u) != 0;
    u8 flags = u8((isLeaf ? 2 : 0) + (isOdd ? 1 : 0));
    vector<u8> hp;
    if (isOdd) {
        hp.push_back(u8((flags << 4) | (nibs[0] & 0x0f)));
        for (size_t i = 1; i < nibs.size(); i += 2)
            hp.push_back(u8(((nibs[i] & 0x0f) << 4) | (nibs[i + 1] & 0x0f)));
    } else {
        hp.push_back(u8(flags << 4));
        for (size_t i = 0; i < nibs.size(); i += 2)
            hp.push_back(u8(((nibs[i] & 0x0f) << 4) | (nibs[i + 1] & 0x0f)));
    }
    return hp;
}

inline vector<u8> rlpWrapList(const vector<u8> &body) {
    vector<u8> out;
    if (body.size() < 56) {
        out.push_back(u8(0xc0 + body.size()));
    } else {
        u8 tmp[8];
        int len = 0;
        for (size_t x = body.size(); x > 0; x >>= 8)
            tmp[len++] = u8(x & 0xff);
        out.push_back(u8(0xf7 + len));
        for (int i = len - 1; i >= 0; i--)
            out.push_back(tmp[i]);
    }
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

using Addr20 = array<u8, 20>;

inline void putAddr160(HintCursor &cur, const Addr20 &a) {
    for (int i = 19; i >= 0; i--)
        cur.putU64(a[i], 8);
}

inline void putTrieId168(HintCursor &cur, u8 kindFlag, const Addr20 &addr = {}) {
    if (kindFlag == 0) {
        // StateTrie = 0
        for (int i = 0; i < 168; i++)
            cur.putBit(false);
    } else if (kindFlag <= 3) {
        // Ordered tries 1, 2, 3
        cur.putU64(kindFlag, 8);
        for (int i = 0; i < 160; i++)
            cur.putBit(false);
    } else {
        // StorageTrie: `addr160 ++ zConstWord 8 1`
        putAddr160(cur, addr);
        cur.putU64(1, 8);
    }
}

// Pack 64 hex nibbles (`nibs[0..nLen-1]`, `nLen <= 64`) into 256-bit `absPrefix` word:
// Convention: in `keccak_sponge.cone`, `digest256 = permOut.extract 0 256`, where byte `k` (`0..31`)
// occupies bits `[8*k .. 8*k+7]`; low nibble of byte `k` is `[8*k .. 8*k+3]` (`nib 2*k+1`) and high
// nibble of byte `k` is `[8*k+4 .. 8*k+7]` (`nib 2*k`).
// Using `byte k = (nib[2*k] << 4) | nib[2*k+1]` at bits `[8*k .. 8*k+7]` across `mptChildBus`,
// `mptTerminalBus`, and `expStepSeq` (`mptTouchedPort`) makes `leafFullKey` for a 64-nibble hashed
// key bit-for-bit identical to `keccak_sponge`'s `digest256`.
inline array<u8, 32> packNibblesToKeccakBytes32(const vector<u8> &nibs) {
    require(nibs.size() <= 64, "nibs > 64");
    array<u8, 32> out{};
    for (size_t i = 0; i < nibs.size(); i++) {
        u8 nb = nibs[i] & 0x0f;
        if ((i & 1) == 0)
            out[i >> 1] |= u8(nb << 4);
        else
            out[i >> 1] |= nb;
    }
    return out;
}

inline vector<u8> unpackBytesToNibbles(std::span<const u8> bytes) {
    vector<u8> out;
    out.reserve(bytes.size() * 2);
    for (u8 b : bytes) {
        out.push_back(u8((b >> 4) & 0x0f));
        out.push_back(u8(b & 0x0f));
    }
    return out;
}

// Put a 32-byte digest in `keccak_sponge` bit order (byte `0` at bits `0..7`, byte `31` at bits `248..255`):
inline void putKeccakDigest256(HintCursor &cur, const Digest &d) {
    cur.putBytesRaw(d.data(), 32);
}

// Minimal JSON string array extractor for `"logs"` in `block.json` (used ONLY on prover side to extract
// exact `LOG0..4` `(txIdx, address, topics)` matching Geth's receipt logs without pulling external JSON libs!):
struct ParsedTxLog {
    u16 txIdx;
    Addr20 address;
    vector<Digest> topics;
};

inline u8 hexNibble(char c) {
    if (c >= '0' && c <= '9')
        return u8(c - '0');
    if (c >= 'a' && c <= 'f')
        return u8(c - 'a' + 10);
    if (c >= 'A' && c <= 'F')
        return u8(c - 'A' + 10);
    throw std::runtime_error("invalid hex char in block.json");
}

inline vector<u8> decodeHexStr(std::string_view sv) {
    if (sv.size() >= 2 && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X'))
        sv.remove_prefix(2);
    require((sv.size() & 1) == 0, "odd hex string length");
    vector<u8> out(sv.size() / 2);
    for (size_t i = 0; i < out.size(); i++)
        out[i] = u8((hexNibble(sv[2 * i]) << 4) | hexNibble(sv[2 * i + 1]));
    return out;
}

inline void parseReceiptsLogsFromBlockJson(std::string_view js, vector<ParsedTxLog> &logsOut) {
    logsOut.clear();
    size_t pos = js.find("\"receipts\"");
    require(pos != std::string_view::npos, "block.json missing receipts");
    pos = js.find('[', pos);
    require(pos != std::string_view::npos, "block.json receipts [");
    pos++;
    u16 txIdx = 0;
    int depth = 1;
    while (pos < js.size() && depth > 0) {
        char c = js[pos];
        if (c == '[') {
            depth++;
            pos++;
        } else if (c == ']') {
            depth--;
            pos++;
        } else if (depth == 1 && c == '{') {
            // Find matching `}` of this receipt object:
            size_t rStart = pos;
            int rDepth = 0;
            while (pos < js.size()) {
                if (js[pos] == '{')
                    rDepth++;
                else if (js[pos] == '}') {
                    if (--rDepth == 0) {
                        pos++;
                        break;
                    }
                }
                pos++;
            }
            std::string_view rcptSv = js.substr(rStart, pos - rStart);
            size_t lp = rcptSv.find("\"logs\"");
            require(lp != std::string_view::npos, "receipt missing logs");
            lp = rcptSv.find('[', lp);
            require(lp != std::string_view::npos, "logs [");
            lp++;
            int lDepth = 1;
            while (lp < rcptSv.size() && lDepth > 0) {
                if (rcptSv[lp] == '[') {
                    lDepth++;
                    lp++;
                } else if (rcptSv[lp] == ']') {
                    lDepth--;
                    lp++;
                } else if (lDepth == 1 && rcptSv[lp] == '{') {
                    size_t lgStart = lp;
                    int oDepth = 0;
                    while (lp < rcptSv.size()) {
                        if (rcptSv[lp] == '{')
                            oDepth++;
                        else if (rcptSv[lp] == '}') {
                            if (--oDepth == 0) {
                                lp++;
                                break;
                            }
                        }
                        lp++;
                    }
                    std::string_view lgSv = rcptSv.substr(lgStart, lp - lgStart);
                    ParsedTxLog pl{};
                    pl.txIdx = txIdx;
                    size_t ap = lgSv.find("\"address\"");
                    require(ap != std::string_view::npos, "log missing address");
                    size_t q1 = lgSv.find('"', ap + 9);
                    size_t q2 = lgSv.find('"', q1 + 1);
                    auto ab = decodeHexStr(lgSv.substr(q1 + 1, q2 - q1 - 1));
                    require(ab.size() == 20, "log address 20B");
                    memcpy(pl.address.data(), ab.data(), 20);

                    size_t tp = lgSv.find("\"topics\"");
                    require(tp != std::string_view::npos, "log missing topics");
                    size_t tb1 = lgSv.find('[', tp);
                    size_t tb2 = lgSv.find(']', tb1);
                    std::string_view tArr = lgSv.substr(tb1 + 1, tb2 - tb1 - 1);
                    size_t cur = 0;
                    while (true) {
                        size_t tq1 = tArr.find('"', cur);
                        if (tq1 == std::string_view::npos)
                            break;
                        size_t tq2 = tArr.find('"', tq1 + 1);
                        auto tb = decodeHexStr(tArr.substr(tq1 + 1, tq2 - tq1 - 1));
                        require(tb.size() == 32, "topic 32B");
                        Digest td{};
                        memcpy(td.data(), tb.data(), 32);
                        pl.topics.push_back(td);
                        cur = tq2 + 1;
                    }
                    logsOut.push_back(std::move(pl));
                } else {
                    lp++;
                }
            }
            txIdx++;
        } else {
            pos++;
        }
    }
}

// ============================================================================
// Complete Witness Populator Across All 19 Single-Source `.cone` Tables
// ============================================================================
struct OsakaWitnessBuilder {
    const OsakaVk &vk;
    SpongeRegistry sponge;
    Sha256Registry sha256;
    Mul256AndSecpRegistry mulSecp;
    BlsKzgTracer blsKzg;

    explicit OsakaWitnessBuilder(const OsakaVk &v) : vk(v) {}

    // Big-endian 32-byte Digest <-> GMP Mpz helpers:
    static Mpz digestToMpz(const Digest &d) { return mpzFromBE(d.data(), 32); }
    static Digest mpzToDigest(const Mpz &x) { return mpzToBE32(x); }

    static Addr20 sliceToAddr20(std::span<const u8> s) {
        require(s.size() == 20, "expected 20-byte address");
        Addr20 a{};
        memcpy(a.data(), s.data(), 20);
        return a;
    }

    static Digest u64ToBE32(u64 x) {
        Digest d{};
        for (int i = 0; i < 8; i++)
            d[31 - i] = u8((x >> (8 * i)) & 0xff);
        return d;
    }

    static u64 readBE64Low(const Digest &d) {
        u64 x = 0;
        for (int i = 24; i < 32; i++)
            x = (x << 8) | u64(d[i]);
        return x;
    }

    // Build all 19 `TableRowBuffer`s + `PublicStatement96` from `RunBlock` sections `dataSet[0..10]`
    // and raw `blockJsonStr`!
    void buildAll(array<vector<u8>, 11> &dataSet, std::string_view blockJsonStr,
                  const string &faultMode, PublicStatement96 &pubOut,
                  array<TableRowBuffer, OsakaVk::NUM_TABLES> &bufs) {

        for (int t = 0; t < OsakaVk::NUM_TABLES; t++)
            bufs[t].init(vk.tables[t].hintCount);

        auto asSpan = [&](int id, size_t elemSz) -> std::span<const u8> {
            require(dataSet[id].size() % elemSz == 0, "dataSet alignment");
            return {dataSet[id].data(), dataSet[id].size()};
        };
        auto stepsSpan = asSpan(1, sizeof(GoStep));
        const GoStep *steps = reinterpret_cast<const GoStep *>(stepsSpan.data());
        const size_t nSteps = stepsSpan.size() / sizeof(GoStep);

        auto portsSpan = asSpan(2, sizeof(GoPort));
        const GoPort *ports = reinterpret_cast<const GoPort *>(portsSpan.data());
        const size_t nPorts = portsSpan.size() / sizeof(GoPort);

        auto aluSpan = asSpan(3, sizeof(GoAlu));
        const GoAlu *alus = reinterpret_cast<const GoAlu *>(aluSpan.data());
        const size_t nAlus = aluSpan.size() / sizeof(GoAlu);

        auto callSpan = asSpan(4, sizeof(GoCall));
        const GoCall *calls = reinterpret_cast<const GoCall *>(callSpan.data());
        const size_t nCalls = callSpan.size() / sizeof(GoCall);

        auto acctSpan = asSpan(5, sizeof(GoAccount));
        const GoAccount *accts = reinterpret_cast<const GoAccount *>(acctSpan.data());

        auto chgSpan = asSpan(6, sizeof(GoChange));
        const GoChange *chgs = reinterpret_cast<const GoChange *>(chgSpan.data());
        const size_t nChgs = chgSpan.size() / sizeof(GoChange);

        auto sigSpan = asSpan(8, sizeof(GoSig));
        const GoSig *sigs = reinterpret_cast<const GoSig *>(sigSpan.data());
        const size_t nSigs = sigSpan.size() / sizeof(GoSig);

        // --------------------------------------------------------------------
        // 1. Parse `dataSet[7]` Keccak message sections (headers, tries, txs, sigs):
        // --------------------------------------------------------------------
        struct HashMsg {
            Digest hash;
            std::span<const u8> bytes;
        };
        array<vector<HashMsg>, 16> hMsgs;
        std::map<Digest, std::span<const u8>> preNodes, postNodes, wdNodes, txNodes, rcptNodes;
        {
            const u8 *p = dataSet[7].data();
            size_t rem = dataSet[7].size();
            while (rem > 0) {
                require(rem >= 40, "dataSet[7] header truncated");
                u32 tag = 0, len = 0;
                memcpy(&tag, p, 4);
                memcpy(&len, p + 4, 4);
                Digest h{};
                memcpy(h.data(), p + 8, 32);
                require(40 + size_t(len) <= rem && tag < 16, "dataSet[7] entry bounds");
                std::span<const u8> m(p + 40, len);
                hMsgs[tag].push_back({h, m});
                if (tag == 3) {
                    preNodes[h] = m;
                    postNodes[h] = m;
                } else if (tag == 4)
                    postNodes[h] = m;
                else if (tag == 5)
                    wdNodes[h] = m;
                else if (tag == 6)
                    txNodes[h] = m;
                else if (tag == 7)
                    rcptNodes[h] = m;
                p += 40 + size_t(len);
                rem -= 40 + size_t(len);
            }
        }

        require(hMsgs[1].size() >= 2, "need parent & block headers");
        const auto &parentHdrMsg = hMsgs[1][hMsgs[1].size() - 2];
        const auto &blockHdrMsg  = hMsgs[1][hMsgs[1].size() - 1];

        pubOut.cfgDigest = vk.cfgDigest;
        pubOut.parentHash = parentHdrMsg.hash;
        pubOut.blockHash = blockHdrMsg.hash;

        auto parentHdrItems = RlpItem::one(parentHdrMsg.bytes).items();
        auto blockHdrItems  = RlpItem::one(blockHdrMsg.bytes).items();
        require(parentHdrItems.size() == 21 && blockHdrItems.size() == 21, "Osaka 21-field header");
        require(blockHdrItems[0].hash32() == pubOut.parentHash, "header parentHash mismatch");

        const Digest parentStateRoot = parentHdrItems[3].hash32();
        const Digest postStateRoot   = blockHdrItems[3].hash32();
        const Digest txTrieRoot      = blockHdrItems[4].hash32();
        const Digest rcptTrieRoot    = blockHdrItems[5].hash32();
        const u64 headerGasLimit     = blockHdrItems[9].num();
        const u64 headerGasUsed      = blockHdrItems[10].num();
        const Digest wdTrieRoot      = blockHdrItems[16].hash32();

        const u8 emptyRlpByte = 0x80;
        const Digest EMPTY_TRIE_HASH = keccak256Raw(&emptyRlpByte, 1);
        const Digest EMPTY_CODE_HASH = keccak256Raw(nullptr, 0);

        // Map ancestor block numbers -> hashes for `0x40 BLOCKHASH`:
        std::map<u64, Digest> ancestorMap;
        std::map<u64, u32> blockhashUseCount;
        for (size_t i = 0; i + 1 < hMsgs[1].size(); i++) {
            auto items = RlpItem::one(hMsgs[1][i].bytes).items();
            ancestorMap[items[8].num()] = hMsgs[1][i].hash;
        }

        // --------------------------------------------------------------------
        // 2. Parse `dataSet[9]` frame ROMs (`frameId -> codeBytes`) & `dataSet[10]` precompile I/O:
        // --------------------------------------------------------------------
        std::map<u32, std::span<const u8>> frameRom;
        std::map<Digest, std::span<const u8>> uniqueRoms;
        {
            const u8 *p = dataSet[9].data();
            size_t rem = dataSet[9].size();
            while (rem > 0) {
                require(rem >= 8, "rom section truncated");
                u32 fid = 0, len = 0;
                memcpy(&fid, p, 4);
                memcpy(&len, p + 4, 4);
                require(8 + size_t(len) <= rem, "rom entry truncated");
                std::span<const u8> code(p + 8, len);
                frameRom[fid] = code;
                Digest ch = keccak256Raw(code.data(), code.size());
                uniqueRoms[ch] = code;
                p += 8 + size_t(len);
                rem -= 8 + size_t(len);
            }
        }
        // Always include empty code `""` in `BytecodeRom` so empty-code frames can fetch `STOP` (`pc = 0`):
        uniqueRoms.try_emplace(EMPTY_CODE_HASH, std::span<const u8>{});

        struct PrecompileRec {
            u32 frameId;
            std::span<const u8> inBytes;
            std::span<const u8> outBytes;
        };
        vector<PrecompileRec> pcRecs;
        {
            const u8 *p = dataSet[10].data();
            size_t rem = dataSet[10].size();
            while (rem > 0) {
                require(rem >= 12, "pcs section truncated");
                u32 fid = 0, inLen = 0, outLen = 0;
                memcpy(&fid, p, 4);
                p += 4;
                rem -= 4;
                memcpy(&inLen, p, 4);
                require(4 + size_t(inLen) + 4 <= rem, "pcs in truncated");
                std::span<const u8> inB(p + 4, inLen);
                p += 4 + size_t(inLen);
                rem -= 4 + size_t(inLen);
                memcpy(&outLen, p, 4);
                require(4 + size_t(outLen) <= rem, "pcs out truncated");
                std::span<const u8> outB(p + 4, outLen);
                p += 4 + size_t(outLen);
                rem -= 4 + size_t(outLen);
                pcRecs.push_back({fid, inB, outB});
            }
        }

        // --------------------------------------------------------------------
        // 3. Map every `frameId` (`1 .. nCalls`) to its root `txId`, `depth`,
        //    `isStatic`, `parentReverted`, and `effRevert`:
        // --------------------------------------------------------------------
        struct FrameMeta {
            u16 txId = 0; // 60001..60002 for pre-system, 1..nTxs for user txs, 60003..60004 for post-system
            u16 depth = 0;
            bool isStaticOp = false;
            bool parentIsStatic = false;
            bool isStatic = false;
            u8 coneStatus = 0; // 0 = Success, 1 = Revert, 2 = ExceptionalHalt
            bool parentReverted = false;
            bool effRevert = false;
            u32 contextFrame = 0; // storage/address owner frame (follows DELEGATECALL 0xf4 / CALLCODE 0xf2)
            Digest codeHash = {};
            u32 ctxLookupMult = 0;
            bool hasSteps = false;
            u16 endPc = 0;
            u16 endSp = 0;
            u32 endGasLeft = 0;
            u32 endMemWords = 0;
        };
        const size_t nTxs = hMsgs[12].size();
        auto mapRawEpochToTxId = [nTxs](u32 rawEp) -> u16 {
            if (rawEp == 1)
                return 60001;
            if (rawEp == 2)
                return 60002;
            if (rawEp >= 3 && rawEp < 3 + nTxs)
                return u16(rawEp - 2);
            if (rawEp == 3 + nTxs)
                return 60003;
            if (rawEp == 4 + nTxs)
                return 60004;
            throw std::runtime_error("unexpected raw epoch in block trace");
        };
        vector<FrameMeta> fMeta(nCalls + 1);
        vector<u32> rootFrameIds;
        u32 nextRootEpoch = 0;
        for (size_t i = 0; i < nCalls; i++) {
            const auto &c = calls[i];
            u32 id = c.id;
            require(id == i + 1 && c.parent < id, "call id order");
            auto &fm = fMeta[id];
            fm.isStaticOp = (c.typ == 0xfa);
            // Go `c.status`: 0 = ok, 2 = revert, 1 or 3 = exceptional halt (OOG / invalid):
            fm.coneStatus = (c.status == 0) ? 0 : (c.status == 2 ? 1 : 2);
            if (c.parent == 0) {
                nextRootEpoch++;
                fm.txId = mapRawEpochToTxId(nextRootEpoch);
                fm.depth = 0;
                fm.parentIsStatic = false;
                fm.parentReverted = false;
                fm.contextFrame = id;
                rootFrameIds.push_back(id);
            } else {
                const auto &pm = fMeta[c.parent];
                fm.txId = pm.txId;
                fm.depth = u16(pm.depth + 1);
                fm.parentIsStatic = pm.isStatic;
                fm.parentReverted = pm.effRevert;
                fm.contextFrame = (c.typ == 0xf4 || c.typ == 0xf2) ? pm.contextFrame : id;
            }
            fm.isStatic = fm.isStaticOp || fm.parentIsStatic;
            fm.effRevert = (fm.coneStatus != 0) || fm.parentReverted;
            auto itRom = frameRom.find(id);
            fm.codeHash = (itRom != frameRom.end()) ? keccak256Raw(itRom->second.data(), itRom->second.size())
                                                    : EMPTY_CODE_HASH;
        }
        require(rootFrameIds.size() == nTxs + 4, "expected 2 pre-system + nTxs + 2 post-system root frames");

        // --------------------------------------------------------------------
        // 4. Index `steps`, `ports`, `alus`, and `changes` by 1-based `clock` (`1 .. nSteps`):
        // --------------------------------------------------------------------
        vector<u32> childAtClk(nSteps + 2, 0);
        for (size_t i = 0; i < nCalls; i++) {
            if (calls[i].parent != 0 && calls[i].typ != 0xff) {
                require(calls[i].in >= 1 && calls[i].in <= nSteps, "child.in step range");
                childAtClk[calls[i].in] = calls[i].id;
            }
        }

        // Two stable counting passes avoid a heap allocation per step.
        // A clock may have several stack reads with order-sensitive operands.
        struct PortIndex {
            vector<size_t> offsets;
            vector<const GoPort *> entries;

            std::span<const GoPort *const> operator[](size_t clk) const {
                return std::span(entries).subspan(offsets[clk], offsets[clk+1] - offsets[clk]);
            }
        };
        auto indexPorts = [&](u8 space) {
            PortIndex index;
            index.offsets.resize(nSteps + 2);
            for (size_t i = 0; i < nPorts; ++i) {
                require(ports[i].clk >= 1 && ports[i].clk <= nSteps, "port clk bounds");
                if (u8(ports[i].key >> 56) == space) ++index.offsets[ports[i].clk];
            }
            for (size_t i = 1; i < index.offsets.size(); ++i)
                index.offsets[i] += index.offsets[i-1];
            index.entries.resize(index.offsets.back());
            for (size_t i = nPorts; i-- > 0;)
                if (u8(ports[i].key >> 56) == space)
                    index.entries[--index.offsets[ports[i].clk]] = ports + i;
            return index;
        };
        auto stackPortsAtClk = indexPorts(1);
        auto memPortsAtClk = indexPorts(2);

        vector<const GoAlu *> aluAtClk(nSteps + 1, nullptr);
        for (size_t i = 0; i < nAlus; i++) {
            require(alus[i].clock >= 1 && alus[i].clock <= nSteps, "alu clock bounds");
            aluAtClk[alus[i].clock] = &alus[i];
        }

        // Next step index within the same frame:
        vector<u32> nextStepInFrame(nSteps, UINT32_MAX);
        vector<u32> lastSeenInFrame(nCalls + 1, UINT32_MAX);
        for (size_t i = nSteps; i-- > 0;) {
            u32 fid = steps[i].frame;
            nextStepInFrame[i] = lastSeenInFrame[fid];
            lastSeenInFrame[fid] = u32(i);
        }

        bufs[9].useSparsePacks(nSteps + nSteps / 8);

        // --------------------------------------------------------------------
        // 5. Build Unified `RwTable` Events (World State + ByteRam + EIP-2929 WarmSlot)
        //    AND Fast `StackRw` Events!
        //    Clock magnification: `rwClk = baseClk * 8 + subSlot` so multi-event steps
        //    (`SSTORE` read-before-write, unaligned 2-word `MLOAD`/`MSTORE`, rollback undos)
        //    have strictly increasing 32-bit clocks on every `(tag, ctx, key, scopeTx)`!
        // --------------------------------------------------------------------
        struct RwEvent {
            u8 tag;          // 1=ByteRam, 2=Nonce, 3=Balance, 5=CodeHash, 6=Storage, 7=Transient, 9=WarmSlot
            Addr20 ctx;      // address (or frameId in low 3 bytes for ByteRam)
            Digest key;      // slot key or wordIdx
            u16 scopeTx;     // 0 for persistent (2..6), txId for ephemeral (1, 7, 9)
            u16 txId;
            u32 clk;
            bool isWrite;
            bool isUndo;
            u32 frameId;
            bool frameEffRevert;
            u32 undoSeq;
            Digest valPrev;
            Digest valCurr;
            Digest txOrigVal;
            bool isCold;
            bool warmOrigBit;
            bool consumedByStep = false; // if false, consumed by an `isAuxSettlement` row in `call_frame`!

            bool keyTupleEq(const RwEvent &o) const {
                return tag == o.tag && ctx == o.ctx && key == o.key && scopeTx == o.scopeTx;
            }
            bool operator<(const RwEvent &o) const {
                if (tag != o.tag)
                    return tag < o.tag;
                if (ctx != o.ctx)
                    return ctx < o.ctx;
                if (key != o.key)
                    return key < o.key;
                if (scopeTx != o.scopeTx)
                    return scopeTx < o.scopeTx;
                return clk < o.clk;
            }
        };

        vector<RwEvent> rwEvents;
        rwEvents.reserve(nChgs * 2 + 250000);

        // Map Go `Account.kind` (1=Storage, 2=Transient, 3=Balance, 4=Nonce, 5=CodeHash) -> Cone `RwDomain`:
        auto mapGoKindToRwTag = [](u32 kind) -> u8 {
            switch (kind) {
            case 1: return 6; // storageSlot
            case 2: return 7; // transientSlot
            case 3: return 3; // accountBalance
            case 4: return 2; // accountNonce
            case 5: return 4; // accountCodeHash (RwDomain.accountCodeHash.toNat == 4)
            default: throw std::runtime_error("unknown GoAccount kind");
            }
        };

        // Track initial & final persistent world values for `account_leaf` & `mpt_node`:
        struct TouchedSlotInfo {
            Digest preVal{};
            Digest postVal{};
        };
        struct TouchedAcctInfo {
            bool tNonce = false, tBal = false, tCode = false;
            Digest preNonce{}, postNonce{};
            Digest preBal{}, postBal{};
            Digest preCode{}, postCode{};
            std::map<Digest, TouchedSlotInfo> slots;
        };
        std::map<Addr20, TouchedAcctInfo> touchedWorld;

        // Also index `SLOAD`/`SSTORE`/`TLOAD`/`TSTORE` step events (`clk -> RwEvent index` before sorting):
        // Track per-frame undo sequence counters & map `forward journal index -> undoSeq`!
        vector<u32> frameUndoCounter(nCalls + 1, 0);
        struct PendingUndoMatch {
            u32 key;
            u32 frame;
            Digest oldV;
            Digest newV;
            u16 txId;
            u32 undoSeq;
        };
        vector<PendingUndoMatch> undoStack;
        u32 nextWorldClk = 65536;
        u32 curStepCursor = 0;
        vector<u32> exitClkAfterStep(nSteps + 2, 65536);

        // Step-to-world lookup binding map: `(stepClk1Based, isStorageWrite) -> RwEvent snapshot`
        struct StepRwBind {
            bool present = false;
            u8 tag = 0;
            Addr20 ctx{};
            Digest key{};
            u16 txId = 0;
            u32 clk = 0;
            bool isWrite = false;
            bool isCold = false;
            Digest valPrev{}, valCurr{}, txOrigVal{};
        };
        vector<StepRwBind> stepRwAtClk(nSteps + 1);

        // Track active `txId` sequentially across `chgs`: each user transaction `ti = 0 .. nTxs - 1`
        // starts with its unique `frame == 0` `buyGas` balance debit (`tag == 3, mode == 1, val < old`),
        // and post-block beacon withdrawals follow post-system root frames `60003..60004` (`txId = 60005`).
        u16 curF0TxId = 60001;
        size_t seenBuyGasDebits = 0;

        for (size_t idx = 0; idx < nChgs; idx++) {
            const auto &w = chgs[idx];
            const auto &ac = accts[w.key];
            u8 tag = mapGoKindToRwTag(ac.kind);
            Addr20 addr{};
            memcpy(addr.data(), ac.address, 20);
            Digest key = (tag == 6 || tag == 7) ? ac.slot : Digest{};

            if (w.mode == 3) {
                if (tag == 6)
                    touchedWorld[addr].slots[key].preVal = w.val;
                else if (tag == 2) {
                    touchedWorld[addr].tNonce = true;
                    touchedWorld[addr].preNonce = w.val;
                } else if (tag == 3) {
                    touchedWorld[addr].tBal = true;
                    touchedWorld[addr].preBal = w.val;
                } else if (tag == 4) {
                    touchedWorld[addr].tCode = true;
                    touchedWorld[addr].preCode = w.val;
                }
                continue;
            }
            if (w.mode == 4) {
                if (tag == 6)
                    touchedWorld[addr].slots[key].postVal = w.val;
                else if (tag == 2)
                    touchedWorld[addr].postNonce = w.val;
                else if (tag == 3)
                    touchedWorld[addr].postBal = w.val;
                else if (tag == 4)
                    touchedWorld[addr].postCode = w.val;
                continue;
            }

            while (curStepCursor < w.clk && curStepCursor <= nSteps) {
                exitClkAfterStep[curStepCursor] = nextWorldClk;
                nextWorldClk += 256;
                curStepCursor++;
            }
            u32 rwClk = nextWorldClk;
            nextWorldClk += 2;

            if (w.frame != 0) {
                u16 fTx = fMeta[w.frame].txId;
                if (fTx == 60003 || fTx == 60004)
                    curF0TxId = 60005;
                else if (fTx >= 1 && fTx <= nTxs)
                    curF0TxId = fTx;
            } else if (tag == 3 && w.mode == 1 && w.val < w.old) {
                seenBuyGasDebits++;
                curF0TxId = u16(seenBuyGasDebits);
            }

            u16 txId = (ac.kind == 2) ? mapRawEpochToTxId(ac.epoch)
                                      : (w.frame ? fMeta[w.frame].txId : curF0TxId);
            u16 scopeTx = (tag >= 2 && tag <= 6) ? 0 : txId;

            RwEvent ev{};
            ev.tag = tag;
            ev.ctx = addr;
            ev.key = key;
            ev.scopeTx = scopeTx;
            ev.txId = txId;
            ev.clk = rwClk;
            ev.isWrite = (w.mode == 1 || w.mode == 2);
            ev.isUndo = (w.mode == 2);
            ev.frameId = w.frame;
            ev.valPrev = w.old;
            ev.valCurr = w.val;

            if (w.mode == 1) {
                // Note: in Go `trace.go:196`, `CREATE` creator nonce increment bumps `checkpoint++` so it does NOT undo if child reverts, only if parent reverts.
                // Exact LIFO matching against `mode == 2` rows below assigns `frameEffRevert` and `undoSeq`.
                ev.frameEffRevert = false;
                ev.undoSeq = 0;
            }
            bool replacedSyntheticSstoreRead = false;
            if (tag == 6 && w.mode == 1 && w.clk >= 1 && w.clk <= nSteps &&
                steps[w.clk - 1].op == 0x55 && stepRwAtClk[w.clk].present) {
                size_t prevIdx = stepRwAtClk[w.clk].clk - 1;
                if (prevIdx < rwEvents.size() && !rwEvents[prevIdx].isWrite &&
                    rwEvents[prevIdx].tag == 6 && rwEvents[prevIdx].ctx == addr &&
                    rwEvents[prevIdx].key == key) {
                    rwEvents[prevIdx] = ev;
                    replacedSyntheticSstoreRead = true;
                }
            }
            if (!replacedSyntheticSstoreRead) {
                rwEvents.push_back(ev);
                if ((tag == 6 || tag == 7) && w.mode <= 1 && w.clk >= 1 && w.clk <= nSteps) {
                    u8 sop = steps[w.clk - 1].op;
                    bool wantWrite = (sop == 0x55 || sop == 0x5d);
                    bool wantRead  = (sop == 0x54 || sop == 0x5c);
                    if ((wantRead && w.mode == 0 && !stepRwAtClk[w.clk].present) ||
                        (wantWrite && (w.mode == 1 || !stepRwAtClk[w.clk].present))) {
                        stepRwAtClk[w.clk].present = true;
                        stepRwAtClk[w.clk].clk = u32(rwEvents.size());
                    }
                }
            }
        }

        while (curStepCursor <= nSteps + 1) {
            exitClkAfterStep[curStepCursor] = nextWorldClk;
            nextWorldClk += 256;
            curStepCursor++;
        }
        require(seenBuyGasDebits == nTxs, "buyGas debit count mismatch against nTxs");

        // Exact LIFO matching of `mode == 2` undo rows in `rwEvents` to their originating `mode == 1` forward writes
        // so `frameEffRevert` and `undoSeq` match `revertUndo` (`BusChannel 6`) 1-to-1 even across `CREATE` creator nonces!
        {
            vector<size_t> openWrites;
            for (size_t i = 0; i < rwEvents.size(); i++) {
                if (rwEvents[i].isWrite && !rwEvents[i].isUndo) {
                    openWrites.push_back(i);
                } else if (rwEvents[i].isUndo) {
                    // Find most recent unmatched forward write on same `(tag, ctx, key, frameId)` with `valPrev == undo.valCurr && valCurr == undo.valPrev`:
                    bool matched = false;
                    for (size_t k = openWrites.size(); k-- > 0;) {
                        size_t wi = openWrites[k];
                        auto &fw = rwEvents[wi];
                        if (!fw.frameEffRevert && fw.tag == rwEvents[i].tag &&
                            fw.ctx == rwEvents[i].ctx && fw.key == rwEvents[i].key &&
                            fw.frameId == rwEvents[i].frameId &&
                            fw.valPrev == rwEvents[i].valCurr &&
                            fw.valCurr == rwEvents[i].valPrev) {
                            u32 seq = ++frameUndoCounter[fw.frameId];
                            fw.frameEffRevert = true;
                            fw.undoSeq = seq;
                            rwEvents[i].frameEffRevert = true;
                            rwEvents[i].undoSeq = seq;
                            rwEvents[i].txId = fw.txId;
                            rwEvents[i].scopeTx = fw.scopeTx;
                            openWrites.erase(openWrites.begin() + long(k));
                            matched = true;
                            break;
                        }
                    }
                    require(matched, "unmatched undo event in journal");
                }
            }
        }

        // Mark which `rwEvents` are directly consumed by `opcode_step` (`stepRwAtClk`):
        for (size_t clk = 1; clk <= nSteps; clk++) {
            if (stepRwAtClk[clk].present) {
                size_t evIdx = stepRwAtClk[clk].clk - 1;
                rwEvents[evIdx].consumedByStep = true;
            }
        }

        // Inject companion `WarmSlot` (`tag = 9`) transitions for every non-undo `StorageSlot` (`tag = 6`)
        // row (`clk > 0`), matching `RwTable.lean:581`'s `enSlotWarmCheck` consumer on `rwTablePort`!
        // Also pre-warm EIP-2930 access-list storage slots at `txStart` (`clk = 1`..`255`) so `SSTORE`
        // dynamic gas (`100 + 2100*isCold + ...`) matches Geth's exact `s.cost` on every `0x55` step!
        {
            // Parse EIP-2930 access lists from `hMsgs[12]` raw transactions to pre-warm declared `(addr, slot)` pairs at `txId = 2 + txIdx + 1`:
            for (size_t ti = 0; ti < nTxs; ti++) {
                auto raw = hMsgs[12][ti].bytes;
                u8 txType = (!raw.empty() && raw[0] < 0x80) ? raw[0] : 0;
                if (txType == 1 || txType == 2 || txType == 3 || txType == 4) {
                    auto items = RlpItem::one(raw.subspan(1)).items();
                    size_t alIdx = (txType == 1) ? 7 : 8;
                    u16 txEpoch = fMeta[rootFrameIds[2 + ti]].txId;
                    u32 preWarmClk = 1;
                    for (const auto &entry : items[alIdx].items()) {
                        auto pair = entry.items();
                        Addr20 alAddr = sliceToAddr20(pair[0].body);
                        for (const auto &sl : pair[1].items()) {
                            RwEvent warmEv{};
                            warmEv.tag = 9; // warmSlot
                            warmEv.ctx = alAddr;
                            warmEv.key = sl.hash32();
                            warmEv.scopeTx = txEpoch;
                            warmEv.txId = txEpoch;
                            warmEv.clk = preWarmClk++;
                            warmEv.isWrite = true;
                            warmEv.isUndo = false;
                            warmEv.frameId = 0;
                            warmEv.frameEffRevert = false;
                            warmEv.valCurr = u64ToBE32(1);
                            warmEv.consumedByStep = false; // consumed by `call_frame` aux row!
                            rwEvents.push_back(warmEv);
                        }
                    }
                }
            }

            // Now add companion `WarmSlot` (`tag = 9`) write at the exact `ev.clk` of each non-undo `StorageSlot` (`tag = 6`) row!
            // Note: if that `StorageSlot` row occurred inside a reverting frame (`ev.frameEffRevert` OR any ancestor reverted!),
            // EIP-2929 rolls back warmth when the reverting frame exits!
            size_t baseCount = rwEvents.size();
            for (size_t i = 0; i < baseCount; i++) {
                if (rwEvents[i].tag == 6 && !rwEvents[i].isUndo) {
                    RwEvent wEv{};
                    wEv.tag = 9;
                    wEv.ctx = rwEvents[i].ctx;
                    wEv.key = rwEvents[i].key;
                    wEv.scopeTx = rwEvents[i].txId;
                    wEv.txId = rwEvents[i].txId;
                    wEv.clk = rwEvents[i].clk;
                    wEv.isWrite = true;
                    wEv.isUndo = false;
                    wEv.frameId = rwEvents[i].frameId;
                    wEv.valCurr = u64ToBE32(1);
                    wEv.consumedByStep = true; // consumed directly by `rw_table`'s `enSlotWarmCheck`!

                    // Check if `wEv.frameId` reverts: if `warm` transitions `0 -> 1` in a reverting frame,
                    // we will emit its LIFO undo row at the reverting frame's exit clock after sorting!
                    rwEvents.push_back(wEv);
                }
            }
        }

        // --------------------------------------------------------------------
        // 6. Simulate per-frame `ByteRam` (`tag = 1`) and `mem_window_stream`
        //    rows (`MLOAD` 0x51, `MSTORE` 0x52, `MSTORE8` 0x53, `0x20 KECCAK256`
        //    byte streaming, and precompile / `CALLDATALOAD` buffer streaming)!
        // --------------------------------------------------------------------
        struct MemWindowRec {
            u8 mode; // 0=MLOAD32, 1=MSTORE32, 2=MSTORE8, 3=ByteStream
            u32 frameId;
            u16 txId;
            u32 rwClk;
            u32 byteAddr;
            Digest wordVal;
            Digest w0Prev, w1Prev;
            bool streamKind; // 0 = keccakSpongeByte, 1 = callBufferByte
            bool streamDir;
            u32 streamId;
            u32 streamPos;
            u8 streamLen6;
        };
        vector<MemWindowRec> memWinRows;
        memWinRows.reserve(120000);

        // Per-frame live 32-byte word RAM map (`frameId -> (wordIdx -> Digest)`):
        vector<std::map<u32, Digest>> liveRam(nCalls + 1);
        auto getRamWord = [&](u32 fid, u32 wIdx) -> Digest {
            auto it = liveRam[fid].find(wIdx);
            return (it != liveRam[fid].end()) ? it->second : Digest{};
        };
        auto frameCtx160 = [](u32 fid) -> Addr20 {
            // `RwTable.lean:725`: `ctx160 := frameId ++ zConstWord 136 0` (little-endian bits 0..23 = frameId,
            // which in `putAddr160` big-endian byte order is `addr[19] = fid & 0xff, addr[18] = (fid >> 8) & 0xff, addr[17] = (fid >> 16) & 0xff`, `addr[0..16] = 0`!)
            Addr20 a{};
            a[19] = u8(fid & 0xff);
            a[18] = u8((fid >> 8) & 0xff);
            a[17] = u8((fid >> 16) & 0xff);
            return a;
        };

        auto emitMemWindowAndRamRw = [&](u8 mode, u32 fid, u16 txId, u32 rwClk, u32 byteAddr,
                                         const Digest &wordVal, bool sKind = false,
                                         bool sDir = false, u32 sId = 0, u32 sPos = 0,
                                         u8 sLen = 0) {
            u32 wIdx0 = byteAddr >> 5;
            u32 subOff = byteAddr & 31u;
            bool isWord32 = (mode == 0 || mode == 1);
            bool needsTwo = isWord32 && (subOff != 0);
            bool isStreamWr = (mode == 3 && sKind && sDir);
            bool isSingleWr = (mode == 2 || isStreamWr);
            bool isAnyWrite = (mode == 1 || isSingleWr);

            Digest w0Prev = getRamWord(fid, wIdx0);
            Digest w1Prev = getRamWord(fid, wIdx0 + 1);

            u8 buf64[64];
            memcpy(buf64, w0Prev.data(), 32);
            memcpy(buf64 + 32, w1Prev.data(), 32);
            if (mode == 1) {
                memcpy(buf64 + subOff, wordVal.data(), 32);
            } else if (isSingleWr) {
                buf64[subOff] = wordVal[31];
            }
            Digest w0Curr{}, w1Curr{};
            memcpy(w0Curr.data(), buf64, 32);
            memcpy(w1Curr.data(), buf64 + 32, 32);

            if (isAnyWrite) {
                liveRam[fid][wIdx0] = w0Curr;
                if (needsTwo)
                    liveRam[fid][wIdx0 + 1] = w1Curr;
            }

            MemWindowRec mr{mode, fid, txId, rwClk, byteAddr, wordVal, w0Prev, w1Prev,
                            sKind, sDir, sId, sPos, sLen};
            memWinRows.push_back(mr);

            RwEvent r0{};
            r0.tag = 1; // byteRam
            r0.ctx = frameCtx160(fid);
            r0.key = u64ToBE32(wIdx0);
            r0.scopeTx = txId;
            r0.txId = txId;
            r0.clk = rwClk;
            r0.isWrite = isAnyWrite;
            r0.isUndo = false;
            r0.frameId = fid;
            r0.valPrev = w0Prev;
            r0.valCurr = isAnyWrite ? w0Curr : w0Prev;
            r0.consumedByStep = true; // consumed by `mem_window_stream`!
            rwEvents.push_back(r0);

            if (needsTwo) {
                RwEvent r1 = r0;
                r1.key = u64ToBE32(wIdx0 + 1);
                r1.clk = rwClk + 1;
                r1.valPrev = w1Prev;
                r1.valCurr = isAnyWrite ? w1Curr : w1Prev;
                rwEvents.push_back(r1);
            }
        };

        // Also record `0x20 KECCAK256` sponge invocations at steps (`stepClk -> spongeHashId, byteLen, digest`)!
        struct StepKeccakBind {
            bool active = false;
            u32 spongeId = 0;
            bool streamed = true;
            u32 byteLen = 0;
            Digest digest{};
        };
        vector<StepKeccakBind> stepKeccakAtClk(nSteps + 1);

        vector<Digest> sReads, sWrites;
        // Pre-synchronize RAM writes from `memPortsAtClk` across all steps `1 .. nSteps` in exact chronological order!
        u32 ramRwClk = 1;
        for (size_t i = 0; i < nSteps; i++) {
            const auto &s = steps[i];
            if (s.fault != 0)
                continue;
            u32 clk1 = u32(i + 1);
            u32 fid = s.frame;
            u16 txId = fMeta[fid].txId;
            u8 op = s.op;

            // Extract stack operands at `clk1`:
            sReads.clear();
            sWrites.clear();
            for (const auto *sp : stackPortsAtClk[clk1]) {
                if (sp->mode == 0)
                    sReads.push_back(sp->v);
                else
                    sWrites.push_back(sp->v);
            }

            if (op == 0x51 && !sReads.empty() && !sWrites.empty()) {
                u32 addr = (u32(sReads[0][28]) << 24) | (u32(sReads[0][29]) << 16) |
                           (u32(sReads[0][30]) << 8) | u32(sReads[0][31]);
                emitMemWindowAndRamRw(0, fid, txId, ramRwClk, addr, sWrites[0]);
                ramRwClk += 2;
            } else if (op == 0x52 && sReads.size() >= 2) {
                u32 addr = (u32(sReads[0][28]) << 24) | (u32(sReads[0][29]) << 16) |
                           (u32(sReads[0][30]) << 8) | u32(sReads[0][31]);
                emitMemWindowAndRamRw(1, fid, txId, ramRwClk, addr, sReads[1]);
                ramRwClk += 2;
            } else if (op == 0x53 && sReads.size() >= 2) {
                u32 addr = (u32(sReads[0][28]) << 24) | (u32(sReads[0][29]) << 16) |
                           (u32(sReads[0][30]) << 8) | u32(sReads[0][31]);
                emitMemWindowAndRamRw(2, fid, txId, ramRwClk, addr, sReads[1]);
                ramRwClk += 2;
            } else if (op == 0x20 && sReads.size() >= 2 && !sWrites.empty()) {
                u32 off = (u32(sReads[0][28]) << 24) | (u32(sReads[0][29]) << 16) |
                          (u32(sReads[0][30]) << 8) | u32(sReads[0][31]);
                u32 len = (u32(sReads[1][28]) << 24) | (u32(sReads[1][29]) << 16) |
                          (u32(sReads[1][30]) << 8) | u32(sReads[1][31]);
                if (len > 0) {
                    vector<u8> msg(len, 0);
                    for (u32 bPos = 0; bPos < len; bPos++) {
                        u32 a = off + bPos;
                        Digest w = getRamWord(fid, a >> 5);
                        msg[bPos] = w[a & 31u];
                    }
                    if (faultMode == "S6_keccak256_memory_disconnect" && stepKeccakAtClk[0].spongeId == 0) {
                        // Dishonest prover feeds altered preimage bytes to `keccak_sponge` while RAM holds original bytes!
                        vector<u8> fakeMsg = msg;
                        fakeMsg[0] ^= 0xff;
                        Digest fakeDig{};
                        u32 hid = sponge.requestHash(fakeMsg, true, &fakeDig);
                        stepKeccakAtClk[0].spongeId = 1; // mark injected once
                        stepKeccakAtClk[clk1] = {true, hid, true, len, fakeDig};
                        for (u32 pos = 0; pos < len; pos += 32) {
                            u32 take = std::min<u32>(32, len - pos);
                            Digest wv{};
                            memcpy(wv.data(), msg.data() + pos, take);
                            emitMemWindowAndRamRw(3, fid, txId, ramRwClk, off + pos, wv, false, false,
                                                  hid, pos >> 3, u8(take));
                            ramRwClk += 2;
                        }
                    } else {
                        Digest dig{};
                        u32 hid = sponge.requestHash(msg, true, &dig);
                        require(dig == sWrites[0], "0x20 KECCAK256 RAM preimage mismatch");
                        stepKeccakAtClk[clk1] = {true, hid, true, len, dig};
                        for (u32 pos = 0; pos < len; pos += 32) {
                            u32 take = std::min<u32>(32, len - pos);
                            Digest wv{};
                            memcpy(wv.data(), msg.data() + pos, take);
                            emitMemWindowAndRamRw(3, fid, txId, ramRwClk, off + pos, wv, false, false,
                                                  hid, pos >> 3, u8(take));
                            ramRwClk += 2;
                        }
                    }
                }
            } else {
                // Emit `ByteRam` (`tag = 1`) write rows for `CALLDATACOPY` / `CODECOPY` / `EXTCODECOPY` /
                // `RETURNDATACOPY` / `MCOPY` / `CALL` return-buffer writes so `rw_table` tracks every
                // intervening RAM mutation continuously.
                for (const auto *mp : memPortsAtClk[clk1]) {
                    if ((mp->mode & 1u) == 1) {
                        u32 wIdx = u32(mp->key);
                        Digest prevW = getRamWord(fid, wIdx);
                        if (prevW != mp->v) {
                            RwEvent rWr{};
                            rWr.tag = 1;
                            rWr.ctx = frameCtx160(fid);
                            rWr.key = u64ToBE32(wIdx);
                            rWr.scopeTx = txId;
                            rWr.txId = txId;
                            rWr.clk = ramRwClk++;
                            rWr.isWrite = true;
                            rWr.isUndo = false;
                            rWr.frameId = fid;
                            rWr.valPrev = prevW;
                            rWr.valCurr = mp->v;
                            rWr.consumedByStep = false;
                            rwEvents.push_back(rWr);
                            liveRam[fid][wIdx] = mp->v;
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // 7. Sort `rwEvents`, insert any reverting-frame `WarmSlot` (`tag = 9`)
        //    LIFO undo rows, compute `valPrev`, `txOrigVal`, `isCold`, and
        //    populate `rw_table` (Table 7)!
        // --------------------------------------------------------------------
        std::sort(rwEvents.begin(), rwEvents.end());

        // Check `WarmSlot` (`tag = 9`) transitions in reverting frames (`frameId > 0 && fMeta[frameId].effRevert`):
        // If a `WarmSlot` row transitions `0 -> 1` in a reverting frame, insert an undo row `1 -> 0` at the
        // reverting ancestor's exit clock (`(calls[revRoot - 1].out + 1) * 256 + 240`) and re-sort!
        {
            vector<RwEvent> warmUndos;
            for (size_t i = 0; i < rwEvents.size();) {
                size_t j = i;
                while (j < rwEvents.size() && rwEvents[i].keyTupleEq(rwEvents[j]))
                    j++;
                if (rwEvents[i].tag == 9) {
                    bool curWarm = false;
                    for (size_t k = i; k < j; k++) {
                        auto &ev = rwEvents[k];
                        if (!curWarm && ev.frameId > 0 && fMeta[ev.frameId].effRevert) {
                            // Find outermost reverting frame in this `txId` above `ev.frameId`:
                            u32 revFid = ev.frameId;
                            while (calls[revFid - 1].parent != 0 &&
                                   fMeta[calls[revFid - 1].parent].effRevert)
                                revFid = calls[revFid - 1].parent;
                            u32 exitStep = std::min<u32>(u32(nSteps), calls[revFid - 1].out);
                            u32 undoClk = exitClkAfterStep[exitStep]++;
                            // Check if any intermediate access happened between `ev.clk` and `undoClk`:
                            // Insert `1 -> 0` undo at `undoClk` if `k + 1 == j || rwEvents[k + 1].clk > undoClk`!
                            if (k + 1 == j || rwEvents[k + 1].clk > undoClk) {
                                u32 seq = ++frameUndoCounter[ev.frameId];
                                ev.frameEffRevert = true;
                                ev.undoSeq = seq;
                                RwEvent uEv = ev;
                                uEv.clk = undoClk;
                                uEv.isUndo = true;
                                uEv.valPrev = u64ToBE32(1);
                                uEv.valCurr = Digest{};
                                warmUndos.push_back(uEv);
                                curWarm = false;
                                continue;
                            }
                        }
                        curWarm = true;
                    }
                }
                i = j;
            }
            if (!warmUndos.empty()) {
                rwEvents.insert(rwEvents.end(), warmUndos.begin(), warmUndos.end());
                std::sort(rwEvents.begin(), rwEvents.end());
            }
        }

        // Dishonest-Prover Fault `S4_duplicate_rw_key`: duplicate a storage row with same `(tag, ctx, key, clk)`!
        if (faultMode == "S4_duplicate_rw_key" && !rwEvents.empty()) {
            for (const auto &ev : rwEvents) {
                if (ev.tag == 6 && ev.isWrite) {
                    rwEvents.push_back(ev);
                    break;
                }
            }
        }

        // Compute `valPrev`, `txOrigVal`, `isCold`, `warmOrigBit` across sorted `rwEvents`
        // AND build lookup index `(tag, ctx, key, txId, clk) -> finalized RwEvent` for `stepRwAtClk`!
        struct RwLookupKey {
            u8 tag;
            Addr20 ctx;
            Digest key;
            u16 txId;
            u32 clk;
            bool operator<(const RwLookupKey &o) const {
                if (tag != o.tag) return tag < o.tag;
                if (ctx != o.ctx) return ctx < o.ctx;
                if (key != o.key) return key < o.key;
                if (txId != o.txId) return txId < o.txId;
                return clk < o.clk;
            }
        };
        std::map<RwLookupKey, size_t> rwFinalMap;

        for (size_t i = 0; i < rwEvents.size(); i++) {
            auto &ev = rwEvents[i];
            bool sameKey = (i > 0) && ev.keyTupleEq(rwEvents[i - 1]);
            if (sameKey) {
                if (faultMode != "S4_duplicate_rw_key")
                    require(rwEvents[i - 1].clk < ev.clk, "RwTable non-increasing clk on same key");
                if (ev.tag == 9) {
                    ev.valPrev = rwEvents[i - 1].valCurr;
                    if (!ev.isUndo)
                        ev.valCurr = u64ToBE32(1);
                } else {
                    require(ev.valPrev == rwEvents[i - 1].valCurr,
                            "RwTable valPrev continuity mismatch on tag=" + std::to_string(ev.tag) +
                                " txId=" + std::to_string(ev.txId) + " frame=" + std::to_string(ev.frameId) +
                                " clk=" + std::to_string(ev.clk) + " prevClk=" + std::to_string(rwEvents[i - 1].clk) +
                                " isWr=" + std::to_string(ev.isWrite) + " isUndo=" + std::to_string(ev.isUndo));
                }
                ev.txOrigVal = (ev.txId == rwEvents[i - 1].txId) ? rwEvents[i - 1].txOrigVal : ev.valPrev;
            } else {
                if (ev.tag < 2 || ev.tag > 6) {
                    ev.valPrev = Digest{};
                    if (ev.tag == 9 && !ev.isUndo)
                        ev.valCurr = u64ToBE32(1);
                } else {
                    // Verify `valPrev` matches `touchedWorld` pre-state!
                    const auto &tw = touchedWorld.at(ev.ctx);
                    Digest expInit = (ev.tag == 6) ? tw.slots.at(ev.key).preVal
                                   : (ev.tag == 2) ? tw.preNonce
                                   : (ev.tag == 3) ? tw.preBal
                                                   : tw.preCode;
                    require(ev.valPrev == expInit, "RwTable persistent initial value mismatch");
                }
                ev.txOrigVal = ev.valPrev;
            }
            if (ev.tag == 9 && !ev.isUndo)
                ev.isCold = (ev.valPrev[31] == 0);
            if (!ev.isUndo)
                rwFinalMap[{ev.tag, ev.ctx, ev.key, ev.txId, ev.clk}] = i;
        }

        // Copy `isCold` and `warmOrigBit` from each `WarmSlot` (`tag = 9`) row to its paired `StorageSlot` (`tag = 6`) row!
        for (size_t i = 0; i < rwEvents.size(); i++) {
            auto &ev = rwEvents[i];
            if (ev.tag == 6 && !ev.isUndo) {
                auto it = rwFinalMap.find({9, ev.ctx, ev.key, ev.txId, ev.clk});
                require(it != rwFinalMap.end(), "missing companion WarmSlot row");
                ev.isCold = rwEvents[it->second].isCold;
                ev.warmOrigBit = (rwEvents[it->second].txOrigVal[31] != 0);
            }
        }

        // Dishonest-Prover Fault `S12_revert_incomplete`: corrupt an undo row's `valCurr` so reverted storage fails to restore!
        if (faultMode == "S12_revert_incomplete") {
            for (auto &ev : rwEvents) {
                if (ev.isUndo) {
                    ev.valCurr[31] ^= 0x01;
                    break;
                }
            }
        }

        // Emit `rw_table` (Table 7):
        bufs[7].fillRows(rwEvents.size(), [&](size_t i, u64 *row) {
            const auto &ev = rwEvents[i];
            bool isFirst = (i == 0);
            bool isLast  = (i + 1 == rwEvents.size());
            bool nextSame = (!isLast) && ev.keyTupleEq(rwEvents[i + 1]);
            bool prevSame = (!isFirst) && ev.keyTupleEq(rwEvents[i - 1]);
            const RwEvent &prv = isFirst ? ev : rwEvents[i - 1];

            HintCursor cur{row, vk.tables[7].ties};
            cur.putBit(true);     // isActive
            cur.putBit(isFirst);  // isFirstRow
            cur.putBit(isLast);   // isLastRow
            cur.putBit(nextSame); // nextSameScopedKey

            cur.putU64(isFirst ? 0 : prv.tag, 4);
            putAddr160(cur, isFirst ? Addr20{} : prv.ctx);
            cur.putU256BE(isFirst ? Digest{} : prv.key);
            cur.putU64(isFirst ? 0 : prv.scopeTx, 16);
            cur.putU64(isFirst ? 0 : prv.clk, 32);
            cur.putU64(isFirst ? 0 : prv.txId, 16);
            cur.putU256BE(isFirst ? Digest{} : prv.valCurr);
            cur.putU256BE(isFirst ? Digest{} : prv.txOrigVal);

            cur.putU64(ev.tag, 4);
            putAddr160(cur, ev.ctx);
            cur.putU256BE(ev.key);
            cur.putU64(ev.txId, 16);
            cur.putU64(ev.clk, 32);
            cur.putBit(ev.isWrite);
            cur.putBit(ev.isUndo);
            cur.putU64(ev.frameId, 24);
            cur.putBit(ev.frameEffRevert);
            cur.putU64(ev.undoSeq, 24);
            cur.putU256BE(ev.valPrev);
            cur.putU256BE(ev.valCurr);
            cur.putU256BE(ev.txOrigVal);
            cur.putBit(isFirst ? false : prevSame); // prevPredSame
            cur.putBit(ev.isCold);                  // isCold
            cur.putBit(ev.warmOrigBit);             // warmOrigBit
            require(cur.bitPos == vk.tables[7].hintCount, "rw_table hintCount mismatch");
        });

        // Emit `mem_window_stream` (Table 8):
        bufs[8].fillRows(memWinRows.size(), [&](size_t i, u64 *row) {
            const auto &mr = memWinRows[i];
            auto it0 = rwFinalMap.find({1, frameCtx160(mr.frameId), u64ToBE32(mr.byteAddr >> 5), mr.txId, mr.rwClk});
            require(it0 != rwFinalMap.end(), "mem_window_stream w0 missing in rwFinalMap");
            const auto &e0 = rwEvents[it0->second];

            u32 subOff = mr.byteAddr & 31u;
            bool needsTwo = (mr.mode == 0 || mr.mode == 1) && (subOff != 0);
            bool isCold1 = false;
            Digest orig1{};
            if (needsTwo) {
                auto it1 = rwFinalMap.find({1, frameCtx160(mr.frameId), u64ToBE32((mr.byteAddr >> 5) + 1), mr.txId, mr.rwClk + 1});
                require(it1 != rwFinalMap.end(), "mem_window_stream w1 missing in rwFinalMap");
                isCold1 = rwEvents[it1->second].isCold;
                orig1 = rwEvents[it1->second].txOrigVal;
            }

            HintCursor cur{row, vk.tables[8].ties};
            cur.putBit(true);
            cur.putU64(mr.mode, 2);
            cur.putU64(mr.frameId, 24);
            cur.putU64(mr.txId, 16);
            cur.putU64(mr.rwClk, 32);
            cur.putU64(mr.byteAddr, 32);
            cur.putU256BE(mr.wordVal);
            cur.putU256BE(mr.w0Prev);
            cur.putU256BE(mr.w1Prev);
            cur.putBit(mr.streamKind);
            cur.putBit(mr.streamDir);
            cur.putU64(mr.streamId, 32);
            cur.putU64(mr.streamPos, 32);
            cur.putBit(e0.isCold);
            cur.putU256BE(e0.txOrigVal);
            cur.putBit(isCold1);
            cur.putU256BE(orig1);
            cur.putU64(mr.streamLen6, 6);
            require(cur.bitPos == vk.tables[8].hintCount, "mem_window_stream hintCount mismatch");
        });

        // --------------------------------------------------------------------
        memPortsAtClk = {};
        vector<MemWindowRec>().swap(memWinRows);
        vector<StepRwBind>().swap(stepRwAtClk);

        // 8. Build `StackRw` (Table 6), `ALU256` (Table 10), `BytecodeRom`
        //    (Table 4), `OpcodeLut` (Table 1), and `OpcodeStep` (Table 9)!
        // --------------------------------------------------------------------
        // Precompute per-ROM `(codeHash -> {codeBytes, validJumpdest, slidingWindow256, fetchMult})`!
        struct RomData {
            std::span<const u8> code;
            u32 paddedRows = 0; // max(1, code.size()) + 33 (so `isLastRowOfCode` has `isPastEnd == 1`!)
            vector<u8> isJumpdest;
            Digest window(u32 pc) const {
                Digest d{};
                size_t start = size_t(pc) + 1;
                if (start < code.size())
                    memcpy(d.data(), code.data() + start, std::min(d.size(), code.size() - start));
                return d;
            }
            vector<u32> fetchMult;
            u32 spongeId = 0;
        };
        std::map<Digest, RomData> romTable;
        for (const auto &[ch, code] : uniqueRoms) {
            auto &rd = romTable[ch];
            rd.code = code;
            // `BytecodeRom.lean:196`: `enLast` (`isLastRowOfCode = 1`) requires `inBounds == 0` (`pc >= codeLen`)
            // and `window256 == 0` (`code[pc+1 .. pc+32]` all past `codeLen`), AND every 8-byte chunk `pc % 8 == 0`
            // with `pc < codeLen` reads `window256`, so `paddedRows = code.size() + 33` satisfies every constraint!
            require(code.size() + 33 < 65536, "ROM exceeds 65535 bytes");
            rd.paddedRows = u32(code.size() + 33);
            rd.isJumpdest.assign(rd.paddedRows, 0);
            rd.fetchMult.assign(rd.paddedRows, 0);

            u32 pushRem = 0;
            for (u32 pc = 0; pc < rd.paddedRows; pc++) {
                bool inB = pc < code.size();
                u8 b = inB ? code[pc] : 0;
                if (inB && pushRem == 0 && b == 0x5b)
                    rd.isJumpdest[pc] = 1;
                if (pushRem == 0) {
                    if (inB && b >= 0x60 && b <= 0x7f)
                        pushRem = u32(b - 0x5f);
                } else {
                    pushRem--;
                }
            }
            rd.spongeId = sponge.requestHash(code, true, nullptr);
        }

        // Parse logs from `block.json` for `LOG0..4` -> `tx_receipt_bloom` (`logBloomPort`, Ch 22):
        vector<ParsedTxLog> allLogs;
        parseReceiptsLogsFromBlockJson(blockJsonStr, allLogs);
        // Flatten all bloom entries (`address` + each `topic` of each log) per `txIdx` (`0 .. nTxs-1`),
        // and queue them onto `LOG0..4` steps in chronological order!
        vector<vector<Digest>> logEntriesPerTx(nTxs);
        vector<vector<const ParsedTxLog *>> logsByTx(nTxs);
        for (const auto &lg : allLogs) {
            require(lg.txIdx < nTxs, "log txIdx out of bounds");
            logsByTx[lg.txIdx].push_back(&lg);
        }
        parChecked(int(nTxs), [&](int ti) {
            auto &entries = logEntriesPerTx[ti];
            for (const auto *lg : logsByTx[ti]) {
                entries.push_back(keccak256Raw(lg->address.data(), 20));
                for (const auto &tp : lg->topics)
                    entries.push_back(keccak256Raw(tp.data(), 32));
            }
        });

        // Deduplicated `ALU256` lookup map `(op, a, b, m, out) -> idx`:
        struct AluKey {
            u8 op;
            Digest a, b, m, out;
            bool operator<(const AluKey &o) const {
                if (op != o.op) return op < o.op;
                if (a != o.a) return a < o.a;
                if (b != o.b) return b < o.b;
                if (m != o.m) return m < o.m;
                return out < o.out;
            }
        };
        struct AluEntry {
            AluKey k;
            u32 mult = 0;
        };
        std::map<AluKey, size_t> aluDedup;
        vector<AluEntry> aluEntries;
        auto requestAlu = [&](u8 op, const Digest &a, const Digest &b, const Digest &m,
                              const Digest &out) {
            AluKey key{op, a, b, m, out};
            auto it = aluDedup.find(key);
            if (it != aluDedup.end()) {
                aluEntries[it->second].mult++;
                return;
            }
            aluDedup.emplace(key, aluEntries.size());
            aluEntries.push_back({key, 1});
        };

        // `StackRw` event buffer (`txId, frameId, sp, stackClk32, isWrite, val256`):
        struct StackEvent {
            u16 txId;
            u32 frameId;
            u16 sp;
            u32 clk32; // `(rawStepClk << 1) | u32(isWrite)` (matches `#[dirS] ++ clk.extract 0 31`!)
            bool isWrite;
            Digest val;
            bool sameCell(const StackEvent &o) const {
                return txId == o.txId && frameId == o.frameId && sp == o.sp;
            }
            bool operator<(const StackEvent &o) const {
                if (txId != o.txId) return txId < o.txId;
                if (frameId != o.frameId) return frameId < o.frameId;
                if (sp != o.sp) return sp < o.sp;
                return clk32 < o.clk32;
            }
        };
        vector<StackEvent> stackEvents;
        stackEvents.reserve(nPorts);

        array<u32, 256> opcodeLutMult{};

        // Map `rwEvents` index -> finalized `RwEvent` for `stepRwAtClk`:
        // Earlier `stepRwAtClk[clk1]` ran BEFORE sorting `rwEvents`! Let's re-bind `SLOAD`/`SSTORE`/`TLOAD`/`TSTORE`
        // directly against sorted `rwEvents` by `(tag, ctx, key, txId)` in chronological order per `(tag, ctx, key, txId)`!
        std::map<std::tuple<u8, Addr20, Digest, u16>, vector<size_t>> stepRwQueues;
        std::map<std::tuple<u8, Addr20, Digest, u16>, size_t> stepRwCursor;
        for (size_t i = 0; i < rwEvents.size(); i++) {
            const auto &ev = rwEvents[i];
            if (ev.consumedByStep && (ev.tag == 6 || ev.tag == 7) && !ev.isUndo)
                stepRwQueues[{ev.tag, ev.ctx, ev.key, ev.txId}].push_back(i);
        }
        // Note: `consumedByStep` moved with each `RwEvent` during `std::sort`, so every `RwEvent`
        // with `(tag in {6, 7}) && consumedByStep` is queued in strictly increasing `clk` order.

        // Build `opcode_step` rows (Table 9)!
        vector<size_t> txLogCursor(nTxs, 0);
        bool injectedS5 = false, injectedS7 = false, injectedS8 = false, injectedS9 = false,
             injectedS10 = false, injectedS11 = false;

        // Compute exact per-frame effective EVM environment (`effCaller`, `effAddress`, `effCodeAddr`,
        // `effCallValue`, `exitStepClk`) before emitting `opcode_step` rows so child spawn lookups see `exitStepClk`!
        struct FrameEffEnv {
            Addr20 caller{};
            Addr20 address{};
            Addr20 codeAddr{};
            Digest callValue{};
            u32 entryStepClk = 1;
            u32 exitStepClk = 1;
        };
        vector<FrameEffEnv> frameEnv(nCalls + 1);
        {
            vector<u32> stepCntPerFrame(nCalls + 1, 0);
            for (size_t i = 0; i < nSteps; i++)
                stepCntPerFrame[steps[i].frame]++;
            for (size_t id = 1; id <= nCalls; id++)
                frameEnv[id].exitStepClk = 1 + stepCntPerFrame[id];
        }

        // Derive `callValue` for every root tx frame from `hMsgs[12]` raw transactions, and for
        // every child `0xf1`/`0xf2`/`0xf0`/`0xf5` frame from the spawning step's popped stack word!
        parChecked(int(nTxs), [&](int ti) {
            u32 rfId = rootFrameIds[2 + ti];
            auto raw = hMsgs[12][ti].bytes;
            u8 txType = (!raw.empty() && raw[0] < 0x80) ? raw[0] : 0;
            auto items = RlpItem::one(raw.subspan(txType ? 1 : 0)).items();
            // Value field index: type 0 -> 4, type 1 -> 5, type 2/3/4 -> 6!
            size_t valIdx = (txType == 0) ? 4 : (txType == 1 ? 5 : 6);
            frameEnv[rfId].callValue = items.at(valIdx).wordBE32();
        });
        for (size_t i = 0; i < nCalls; i++) {
            const auto &c = calls[i];
            u32 id = c.id;
            auto &fe = frameEnv[id];
            fe.codeAddr = sliceToAddr20(c.to);
            if (c.parent == 0) {
                fe.caller  = sliceToAddr20(c.from);
                fe.address = sliceToAddr20(c.to);
            } else {
                const auto &pe = frameEnv[c.parent];
                if (c.typ == 0xf4) {
                    // `DELEGATECALL`: inherits `caller`, `address`, and `callValue` from parent!
                    fe.caller    = pe.caller;
                    fe.address   = pe.address;
                    fe.callValue = pe.callValue;
                } else if (c.typ == 0xf2) {
                    // `CALLCODE`: `caller = parent.address`, `address = parent.address`, `callValue` from stack!
                    fe.caller  = pe.address;
                    fe.address = pe.address;
                } else {
                    // `CALL` / `STATICCALL` / `CREATE` / `CREATE2` / `SELFDESTRUCT`:
                    fe.caller  = pe.address;
                    fe.address = sliceToAddr20(c.to);
                }
                if (c.typ == 0xf1 || c.typ == 0xf2 || c.typ == 0xf0 || c.typ == 0xf5) {
                    // Extract `value` popped by parent step at `rawClk = c.in`:
                    // For `CALL`/`CALLCODE` (`0xf1`/`0xf2`): stack arg 2 (`[gas, addr, value, ...]`);
                    // For `CREATE`/`CREATE2` (`0xf0`/`0xf5`): stack arg 0 (`[value, offset, size, ...]`)!
                    size_t valArgIdx = (c.typ == 0xf1 || c.typ == 0xf2) ? 2 : 0;
                    vector<Digest> pReads;
                    for (const auto *sp : stackPortsAtClk[c.in])
                        if (sp->mode == 0)
                            pReads.push_back(sp->v);
                    if (valArgIdx < pReads.size())
                        fe.callValue = pReads[valArgIdx];
                }
            }
        }

        vector<u32> frameNextStepClk(nCalls + 1, 1);

        struct StPortItem {
            bool isWrite;
            u16 spIdx;
            Digest val;
        };
        vector<StPortItem> stReads, stWrites;
        for (size_t i = 0; i < nSteps; i++) {
            const auto &s = steps[i];
            const u32 rawClk1 = u32(i + 1);
            const u32 fid = s.frame;
            auto &fm = fMeta[fid];
            const u16 txId = fm.txId;
            const u32 stepClk = frameNextStepClk[fid]++;
            fm.hasSteps = true;

            const u8 op = s.op;
            const u16 pc = u16(s.pc);
            Digest romHash = fm.codeHash;
            if (faultMode == "S8_substituted_rom_bytecode" && !injectedS8 && op == 0x01) {
                romHash = EMPTY_CODE_HASH;
                injectedS8 = true;
            }
            auto &rd = romTable.at(romHash);
            u16 fetchPc = std::min<u16>(pc, u16(rd.paddedRows - 1));
            u8 romByte = (fetchPc < rd.code.size()) ? rd.code[fetchPc] : 0;
            bool isJd = rd.isJumpdest[fetchPc] != 0;
            Digest immWin = rd.window(fetchPc);

            const auto &meta = vk.opcodeLut[op];
            const bool opValid  = meta[0] != 0;
            const u32 family    = meta[1];
            const u32 popCnt    = meta[2];
            const u32 pushCnt   = meta[3];
            const u32 baseGas   = meta[4];
            const u32 pushImm   = meta[5];
            const bool forbSt   = meta[6] != 0;
            const bool isJump   = meta[7] != 0;
            const bool isJumpi  = meta[8] != 0;
            const bool isHaltOp = meta[9] != 0;

            stReads.clear();
            stWrites.clear();
            for (const auto *p : stackPortsAtClk[rawClk1]) {
                u16 spIdx = u16(p->key & 0xfffu);
                bool isWr = (p->mode != 0);
                if (!isWr)
                    stReads.push_back({false, spIdx, p->v});
                else
                    stWrites.push_back({true, spIdx, p->v});
                stackEvents.push_back({txId, fid, spIdx, (stepClk << 1) | u32(isWr), isWr, p->v});
            }

            const u32 memWords = s.mem >> 5;
            u32 nextIdx = nextStepInFrame[i];
            const bool isExFault = (s.fault != 0 && op != 0xfd);

            u16 nextPc = pc;
            u16 nextSp = u16(int(s.sp) - int(popCnt) + int(pushCnt));
            u32 stepGasCost = s.cost;
            u32 nextGasLeft = 0;
            u32 nextMemWords = memWords;

            if (!isExFault && nextIdx != UINT32_MAX) {
                const auto &ns = steps[nextIdx];
                nextPc = u16(ns.pc);
                nextSp = ns.sp;
                nextMemWords = ns.mem >> 5;
                require(s.gas >= ns.gas, "step gas increased across execution");
                stepGasCost = s.gas - ns.gas;
                nextGasLeft = ns.gas;
            } else if (!isExFault) {
                const auto &cf = calls[fid - 1];
                nextGasLeft = cf.gas - cf.spent;
                // Note: for `CREATE` / `CREATE2` (`cf.typ in {0xf0, 0xf5}`), `cf.spent` includes `200 * deployedLen`
                // charged AFTER `RETURN` finishes! Check `s.gas >= nextGasLeft`:
                require(s.gas >= nextGasLeft, "terminal step gas mismatch");
                stepGasCost = s.gas - nextGasLeft;
                nextMemWords = memWords;
                if ((op == 0xf3 || op == 0xfd) && stReads.size() >= 2) {
                    u64 off = readBE64Low(stReads[0].val);
                    u64 sz  = readBE64Low(stReads[1].val);
                    if (sz > 0)
                        nextMemWords = std::max<u32>(memWords, u32((off + sz + 31) >> 5));
                }
            } else {
                stepGasCost = std::max<u32>(s.cost, s.gas + 1);
                nextGasLeft = 0;
                nextMemWords = memWords;
            }
            const u32 reqMemWords = nextMemWords;

            // Record final `stepStateSeq` state of frame `fid` if this is the last step of `fid`:
            if (nextIdx == UINT32_MAX) {
                // `OpcodeStep.lean:702`: `normalCont = ¬anyHalt ∧ ¬isHalting`!
                // When `!normalCont` (which holds on BOTH `isHalting = 1` (`STOP/RETURN/REVERT/SELFDESTRUCT`)
                // AND `anyHalt = 1` (exceptional halt)!), `OpcodeStep` emits `outPc = pc`, `outSp = sp`!
                // What if a frame ended by falling off the end of code? No, Go executes the virtual `0x00 STOP`
                // step, which has `isHalting = 1`! Check if any last step has `normalCont = 1`:
                bool normalCont = (!isExFault) && (!isHaltOp);
                fm.endPc = normalCont ? nextPc : pc;
                fm.endSp = normalCont ? nextSp : s.sp;
                fm.endGasLeft = nextGasLeft;
                fm.endMemWords = nextMemWords;
                frameEnv[fid].exitStepClk = stepClk + 1;
            }

            bool isStaticStep = fm.isStatic;
            if (faultMode == "S11_staticcall_storage_write" && !injectedS11 && op == 0x55) {
                isStaticStep = true;
                injectedS11 = true;
            }
            if (faultMode == "S9_sstore_zero_gas" && !injectedS9 && op == 0x55 && !isExFault) {
                stepGasCost = 10;
                injectedS9 = true;
            }

            bool callValNz = false;
            if (op == 0xf1 && stReads.size() >= 3) {
                for (u8 b : stReads[2].val)
                    callValNz |= (b != 0);
            }

            u16 jumpDest16 = 0;
            bool jumpDestHighNz = false;
            bool jumpiCondNz = false;
            bool destValid = false;
            u8 destByte = 0;
            Digest destWin{};
            if (isExFault && (isJump || isJumpi)) {
                jumpDestHighNz = true;
            } else if (!isExFault && (isJump || isJumpi) && !stReads.empty()) {
                for (int b = 0; b < 30; b++)
                    jumpDestHighNz |= (stReads[0].val[b] != 0);
                jumpDest16 = u16((u16(stReads[0].val[30]) << 8) | stReads[0].val[31]);
                if (isJumpi && stReads.size() >= 2) {
                    for (u8 b : stReads[1].val)
                        jumpiCondNz |= (b != 0);
                }
            }

            u64 oldSq = u64(memWords) * u64(memWords);
            u64 newSq = u64(nextMemWords) * u64(nextMemWords);
            u32 oldQ = u32(oldSq >> 9), oldR = u32(oldSq & 511u);
            u32 newQ = u32(newSq >> 9), newR = u32(newSq & 511u);

            u32 childFid = childAtClk[rawClk1];
            u32 availBeforeCall = s.gas;
            u32 q64 = availBeforeCall >> 6, r64 = availBeforeCall & 63u;
            u32 reqChildGas = (childFid != 0) ? calls[childFid - 1].gas : 0;

            bool memOverflowOog = isExFault && (s.gas >= s.cost) && !(op == 0x55 && s.gas <= 2300);
            bool sstoreSentryOog = (op == 0x55) && (s.gas <= 2300);
            bool retDataOob = false;

            struct Slot4 {
                bool en = false;
                bool dir = false;
                u16 sp = 0;
                Digest val{};
            };
            Slot4 mainSlots[4]{};
            vector<StPortItem> extraPorts;

            if (stReads.size() >= 1)
                mainSlots[0] = {true, false, stReads[0].spIdx, stReads[0].val};
            if (stReads.size() >= 2)
                mainSlots[1] = {true, false, stReads[1].spIdx, stReads[1].val};
            if (stWrites.size() >= 1)
                mainSlots[2] = {true, true, stWrites[0].spIdx, stWrites[0].val};

            if (stWrites.size() >= 2) {
                mainSlots[3] = {true, true, stWrites[1].spIdx, stWrites[1].val};
                for (size_t r = 2; r < stReads.size(); r++)
                    extraPorts.push_back(stReads[r]);
                for (size_t w = 2; w < stWrites.size(); w++)
                    extraPorts.push_back(stWrites[w]);
            } else {
                if (stReads.size() >= 3)
                    mainSlots[3] = {true, false, stReads[2].spIdx, stReads[2].val};
                for (size_t r = 3; r < stReads.size(); r++)
                    extraPorts.push_back(stReads[r]);
            }

            if (faultMode == "S5_spoofed_caller" && !injectedS5 && op == 0x33 && mainSlots[2].en) {
                mainSlots[2].val[31] ^= 0x01;
                injectedS5 = true;
            }

            const bool isEnvCtxOp = !isExFault && (op == 0x30 || op == 0x33 || op == 0x34);
            bool enChildSpawn = (!isExFault && childFid != 0 && !isEnvCtxOp && op != 0xff);
            u32 inflatedChildGas = 0;
            if (faultMode == "S10_eip150_gas_overgrant" && !injectedS10 && enChildSpawn) {
                inflatedChildGas = s.gas + 10000;
                injectedS10 = true;
            }
            bool enCtxLookup = isEnvCtxOp || enChildSpawn;
            u32 ctxLookupId = enChildSpawn ? childFid : fid;

            bool enAluLookup = (!isExFault && family == 2 && op != 0x0a);
            Digest aluArg2{};
            if (enAluLookup) {
                const GoAlu *ga = aluAtClk[rawClk1];
                require(ga != nullptr, "missing GoAlu record for ALU step");
                aluArg2 = ga->c;
                Digest outVal = mainSlots[2].val;
                if (faultMode == "S7_addmod_257bit_overflow" && !injectedS7 &&
                    (op == 0x08 || op == 0x01 || op == 0x02)) {
                    outVal[31] ^= 0x01;
                    injectedS7 = true;
                }
                requestAlu(op, mainSlots[0].val, mainSlots[1].val, aluArg2, outVal);
            }

            bool enRwLookup = false;
            RwEvent stepRwEv{};
            if (!isExFault && (op == 0x54 || op == 0x55 || op == 0x5c || op == 0x5d)) {
                u8 rwTag = (op >= 0x5c) ? 7 : 6;
                Addr20 storageOwner = frameEnv[fid].address;
                auto qKey = std::make_tuple(rwTag, storageOwner, mainSlots[0].val, txId);
                auto &qVec = stepRwQueues[qKey];
                size_t &qCur = stepRwCursor[qKey];
                require(qCur < qVec.size(), "missing RwEvent in stepRwQueues for storage/transient op");
                stepRwEv = rwEvents[qVec[qCur++]];
                enRwLookup = true;
            }

            const auto &sk = stepKeccakAtClk[rawClk1];
            bool enBlockhash = false;
            if (!isExFault && op == 0x40 && mainSlots[0].en && mainSlots[2].en) {
                bool nzOut = false;
                for (u8 b : mainSlots[2].val)
                    nzOut |= (b != 0);
                if (nzOut) {
                    u64 bn = readBE64Low(mainSlots[0].val);
                    require(ancestorMap.count(bn) && ancestorMap[bn] == mainSlots[2].val,
                            "0x40 BLOCKHASH mismatch against ancestor header chain");
                    blockhashUseCount[bn]++;
                    enBlockhash = true;
                }
            }

            vector<Digest> stepLogs;
            if (!isExFault && op >= 0xa0 && op <= 0xa4 && !fm.effRevert) {
                require(txId >= 1 && size_t(txId) <= nTxs, "LOG inside system call");
                size_t ti = size_t(txId - 1);
                size_t nTopics = size_t(op - 0xa0);
                size_t needEntries = 1 + nTopics;
                require(txLogCursor[ti] + needEntries <= logEntriesPerTx[ti].size(),
                        "LOG entries exceeded receipt logs in block.json");
                for (size_t e = 0; e < needEntries; e++)
                    stepLogs.push_back(logEntriesPerTx[ti][txLogCursor[ti]++]);
            }

            bool mainHasLog = !sk.active && !stepLogs.empty();
            Digest mainKecField = sk.active ? sk.digest : (mainHasLog ? stepLogs[0] : Digest{});
            size_t extraLogIdx = mainHasLog ? 1 : 0;

            const bool jumpTakenRow = (!isExFault) && (isJump || (isJumpi && jumpiCondNz));
            if (jumpTakenRow && !jumpDestHighNz) {
                require(jumpDest16 < rd.paddedRows, "jumpDest16 >= paddedRows");
                destValid = rd.isJumpdest[jumpDest16] != 0;
                destByte = (jumpDest16 < rd.code.size()) ? rd.code[jumpDest16] : 0;
                destWin = rd.window(jumpDest16);
            }

            auto emitStepRow = [&](bool isExtra, const Slot4 sl[4], bool rowCtxEn, bool rowSpawnEn,
                                   bool rowAluEn, bool rowRwEn, bool rowKecEn, bool rowLogEn,
                                   const Digest &kecOrLogDig, bool rowBhEn) {
                rd.fetchMult[fetchPc]++;
                opcodeLutMult[op]++;
                if (jumpTakenRow && !jumpDestHighNz)
                    rd.fetchMult[jumpDest16]++;
                if (rowCtxEn && inflatedChildGas == 0)
                    fMeta[ctxLookupId].ctxLookupMult++;

                HintCursor cur{bufs[9].appendRow(), vk.tables[9].ties};
                cur.putBit(true);
                cur.putU64(fid, 24);
                cur.putU64(txId, 16);
                cur.putU64(stepClk, 32);
                cur.putU256BE(romHash);
                cur.putU64(fetchPc, 16);
                cur.putU64(nextPc, 16);
                cur.putU64(op, 8);
                cur.putBit(isJd);
                cur.putU256BE(immWin);

                cur.putBit(opValid);
                cur.putU64(family, 4);
                cur.putU64(popCnt, 5);
                cur.putU64(pushCnt, 5);
                cur.putU64(baseGas, 16);
                cur.putU64(pushImm, 6);
                cur.putBit(forbSt);
                cur.putBit(isJump);
                cur.putBit(isJumpi);
                cur.putBit(isHaltOp);

                cur.putBit(isStaticStep);
                cur.putU64(s.sp, 12);
                cur.putU64(nextSp, 12);
                cur.putU64(s.gas, 32);
                cur.putU64(stepGasCost, 32);
                cur.putU64(nextGasLeft, 32);
                cur.putU64(memWords, 20);
                cur.putU64(reqMemWords, 20);
                cur.putU64(nextMemWords, 20);

                cur.putBit(callValNz);
                cur.putU64(jumpDest16, 16);
                cur.putBit(jumpDestHighNz);
                cur.putBit(jumpiCondNz);
                cur.putBit(destValid);
                cur.putU64(destByte, 8);
                cur.putU256BE(destWin);

                cur.putU64(oldQ, 32);
                cur.putU64(oldR, 9);
                cur.putU64(newQ, 32);
                cur.putU64(newR, 9);

                cur.putU64(availBeforeCall, 32);
                cur.putU64(q64, 26);
                cur.putU64(r64, 6);
                cur.putU64(reqChildGas, 32);

                cur.putBit(memOverflowOog);
                cur.putBit(sstoreSentryOog);
                cur.putBit(retDataOob);
                cur.putBit(isExtra);

                for (int k = 0; k < 4; k++) {
                    cur.putBit(sl[k].en);
                    cur.putBit(sl[k].dir);
                    cur.putU64(sl[k].sp, 12);
                    cur.putU256BE(sl[k].val);
                }

                cur.putBit(rowCtxEn);
                if (rowCtxEn) {
                    const auto &cf = calls[ctxLookupId - 1];
                    const auto &cfm = fMeta[ctxLookupId];
                    const auto &cfe = frameEnv[ctxLookupId];
                    cur.putU64(ctxLookupId, 24);
                    cur.putU64(cf.parent, 24);
                    cur.putU64(cfm.txId, 16);
                    cur.putU64(cfm.depth, 12);
                    putAddr160(cur, cfe.caller);
                    putAddr160(cur, cfe.address);
                    putAddr160(cur, cfe.codeAddr);
                    cur.putU256BE(cfm.codeHash);
                    cur.putU256BE(cfe.callValue);
                    cur.putBit(cfm.isStatic);
                    cur.putBit((cfm.coneStatus & 1) != 0);
                    cur.putBit((cfm.coneStatus & 2) != 0);
                    cur.putBit(cfm.effRevert);
                    cur.putU64(inflatedChildGas ? inflatedChildGas : cf.gas, 32);
                    cur.putU64(cf.spent, 32);
                    cur.putU64(frameUndoCounter[ctxLookupId], 24);
                    cur.putU64(cfe.entryStepClk, 32);
                    cur.putU64(cfe.exitStepClk, 32);
                } else {
                    cur.putU64(0, 24);
                    cur.putU64(0, 24);
                    cur.putU64(0, 16);
                    cur.putU64(0, 12);
                    putAddr160(cur, Addr20{});
                    putAddr160(cur, Addr20{});
                    putAddr160(cur, Addr20{});
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});
                    cur.putBit(false);
                    cur.putBit(false);
                    cur.putBit(false);
                    cur.putBit(false);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 24);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                }

                cur.putBit(rowSpawnEn);
                cur.putBit(rowAluEn);
                cur.putU256BE(rowAluEn ? aluArg2 : Digest{});

                cur.putBit(rowRwEn);
                cur.putU64(rowRwEn ? stepRwEv.tag : 0, 4);
                putAddr160(cur, rowRwEn ? stepRwEv.ctx : Addr20{});
                cur.putU256BE(rowRwEn ? stepRwEv.key : Digest{});
                cur.putU64(rowRwEn ? stepRwEv.clk : 0, 32);
                cur.putBit(rowRwEn ? stepRwEv.isWrite : false);
                cur.putBit(rowRwEn ? stepRwEv.isCold : false);
                cur.putU256BE(rowRwEn ? stepRwEv.valPrev : Digest{});
                cur.putU256BE(rowRwEn ? stepRwEv.valCurr : Digest{});
                cur.putU256BE(rowRwEn ? stepRwEv.txOrigVal : Digest{});

                cur.putBit(rowKecEn);
                cur.putU64(rowKecEn ? sk.spongeId : 0, 32);
                cur.putBit(rowKecEn ? sk.streamed : false);
                cur.putU64(rowKecEn ? sk.byteLen : 0, 32);
                // Note: `kecDigest` is in `keccak_sponge` raw byte order (`byte 0` at `bits 0..7`)!
                putKeccakDigest256(cur, kecOrLogDig);

                cur.putBit(rowLogEn);
                cur.putBit(rowBhEn);
                cur.putBit(false); // enCallBufRd
                cur.putU64(0, 24);
                cur.putU64(0, 4);
                cur.putU64(0, 64);

                require(cur.bitPos == vk.tables[9].hintCount, "opcode_step hintCount mismatch");
            };

            // Emit main `opcode_step` row (`isExtra = false`):
            emitStepRow(false, mainSlots, enCtxLookup, enChildSpawn, enAluLookup, enRwLookup,
                        sk.active, mainHasLog, mainKecField, enBlockhash);

            // Emit auxiliary `isExtra = true` rows for remaining stack ports (`> 3` reads on `CALL`/etc.)
            // and remaining `LOG1..4` topic bloom entries (`extraLogIdx < stepLogs.size()`)!
            size_t epCursor = 0;
            while (epCursor < extraPorts.size() || extraLogIdx < stepLogs.size()) {
                Slot4 exSlots[4]{};
                for (int k = 0; k < 4 && epCursor < extraPorts.size(); k++, epCursor++)
                    exSlots[k] = {true, extraPorts[epCursor].isWrite, extraPorts[epCursor].spIdx,
                                  extraPorts[epCursor].val};
                bool hasExLog = (extraLogIdx < stepLogs.size());
                Digest exLogDig = hasExLog ? stepLogs[extraLogIdx++] : Digest{};
                emitStepRow(true, exSlots, false, false, false, false, false, hasExLog, exLogDig,
                            false);
            }
            (void)romByte;
        }


        // Release the raw step, port and ALU sections before building the
        // large ROM and stack tables. Later phases only read the other sections.
        stackPortsAtClk = {};
        vector<const GoAlu *>().swap(aluAtClk);
        for (int section : {1, 2, 3}) vector<u8>().swap(dataSet[section]);
        vector<StepKeccakBind>().swap(stepKeccakAtClk);
        vector<u32>().swap(nextStepInFrame);
        vector<u32>().swap(childAtClk);
        aluDedup.clear();

        // Verify all `LOG0..4` bloom entries across all `nTxs` transactions were emitted:
        for (size_t ti = 0; ti < nTxs; ti++)
            require(txLogCursor[ti] == logEntriesPerTx[ti].size(),
                    "LOG bloom entry count mismatch against block.json receipts");

        // --------------------------------------------------------------------
        // 9. Emit `OpcodeLut` (Table 1), `BytecodeRom` (Table 4), `StackRw`
        //    (Table 6), and `ALU256` (Table 10)!
        // --------------------------------------------------------------------
        // Table 1: `opcode_lut` (`256` static Osaka rows; `ties = 50` tied public VK bits + `24`-bit `mult`)
        for (int op = 0; op < 256; op++) {
            HintCursor cur{bufs[1].appendRow(), vk.tables[1].ties};
            cur.putU64(opcodeLutMult[op], 24);
            require(cur.bitPos == vk.tables[1].hintCount, "opcode_lut hintCount mismatch");
        }

        // Table 4: `bytecode_rom`
        size_t romRows = 0;
        vector<std::pair<size_t, const decltype(romTable)::value_type *>> romJobs;
        for (const auto &entry : romTable) {
            romJobs.emplace_back(romRows, &entry);
            romRows += entry.second.paddedRows;
        }
        auto &rom = bufs[4];
        rom.numRows = romRows;
        rom.rows.assign(romRows * rom.hintWords64, 0);
        parChecked(int(romJobs.size()), [&](int job) {
            const auto &[first, entry] = romJobs[job];
            const auto &[ch, rd] = *entry;
            u32 pushRem = 0;
            u32 codeLen = u32(rd.code.size());
            for (u32 pc = 0; pc < rd.paddedRows; pc++) {
                bool isFirst = (pc == 0);
                bool isLast  = (pc + 1 == rd.paddedRows);
                bool inB     = (pc < codeLen);
                u8 byteVal   = inB ? rd.code[pc] : 0;
                u8 nextByte  = (!isLast && (pc + 1 < codeLen)) ? rd.code[pc + 1] : 0;
                Digest nextWin = (!isLast) ? rd.window(pc + 1) : Digest{};

                HintCursor cur{rom.rows.data() + (first + pc) * rom.hintWords64, vk.tables[4].ties};
                cur.putBit(true);
                cur.putBit(isFirst);
                cur.putBit(isLast);
                cur.putU256BE(ch);
                cur.putU64(rd.spongeId, 32);
                cur.putU64(codeLen, 16);
                cur.putU64(pc, 16);
                cur.putU64(byteVal, 8);
                cur.putU64(pushRem, 6);
                cur.putU256BE(rd.window(pc));
                cur.putU64(nextByte, 8);
                cur.putU256BE(nextWin);
                cur.putU64(rd.fetchMult[pc], 24);
                require(cur.bitPos == vk.tables[4].hintCount, "bytecode_rom hintCount mismatch");

                if (pushRem == 0) {
                    if (inB && byteVal >= 0x60 && byteVal <= 0x7f)
                        pushRem = u32(byteVal - 0x5f);
                } else {
                    pushRem--;
                }
            }
        });
        romTable.clear();

        // Table 6: `stack_rw`
        std::sort(stackEvents.begin(), stackEvents.end());
        bufs[6].fillSparseRows(stackEvents.size(), [&](size_t i, u64 *row) {
            const auto &ev = stackEvents[i];
            bool isFirst = (i == 0);
            bool isLast  = (i + 1 == stackEvents.size());
            bool sameCell = (!isFirst) && ev.sameCell(stackEvents[i - 1]);
            if (sameCell) {
                require(stackEvents[i - 1].clk32 < ev.clk32, "stack_rw non-increasing clk32");
                if (!ev.isWrite)
                    require(ev.val == stackEvents[i - 1].val, "stack_rw read value mismatch");
            } else {
                require(ev.isWrite, "stack_rw read before write on empty stack slot");
            }
            Digest valPrev = sameCell ? stackEvents[i - 1].val : Digest{};
            const StackEvent &prv = isFirst ? ev : stackEvents[i - 1];

            HintCursor cur{row, vk.tables[6].ties};
            cur.putBit(true);
            cur.putBit(isFirst);
            cur.putBit(isLast);
            cur.putU64(isFirst ? 0 : prv.txId, 16);
            cur.putU64(isFirst ? 0 : prv.frameId, 24);
            cur.putU64(isFirst ? 0 : prv.sp, 12);
            cur.putU64(isFirst ? 0 : prv.clk32, 32);
            cur.putU256BE(isFirst ? Digest{} : prv.val);

            cur.putU64(ev.txId, 16);
            cur.putU64(ev.frameId, 24);
            cur.putU64(ev.sp, 12);
            cur.putU64(ev.clk32, 32);
            cur.putBit(ev.isWrite);
            cur.putU256BE(valPrev);
            cur.putU256BE(ev.val);
            require(cur.bitPos == vk.tables[6].hintCount, "stack_rw hintCount mismatch");
        });

        vector<StackEvent>().swap(stackEvents);

        // Table 10: `alu256` (+ populates `mulSecp` for `0x02, 0x04..0x09`!)
        const Mpz MASK_256 = (Mpz(1) << 256) - 1;
        const Mpz TWO_256  = Mpz(1) << 256;
        for (const auto &ae : aluEntries) {
            u8 op = ae.k.op;
            Mpz a = digestToMpz(ae.k.a);
            Mpz b = digestToMpz(ae.k.b);
            Mpz m = digestToMpz(ae.k.m);
            Mpz out = digestToMpz(ae.k.out);

            bool useMulPort = false;
            Mpz mulA = 0, mulB = 0, prodLo = 0, prodHi = 0;
            Mpz quot = 0, rem = 0;
            bool q256Bit = false;
            Mpz qHi = 0, qmLoLo = 0, qmLoHi = 0, qmHiLo = 0, qmHiHi = 0;

            if (op == 0x02) {
                useMulPort = true;
                mulA = a;
                mulB = b;
                auto [lo, hi] = mulSecp.requestMul256(mulA, mulB);
                prodLo = lo;
                prodHi = hi;
            } else if ((op == 0x04 || op == 0x06) && b != 0) {
                useMulPort = true;
                mpz_fdiv_qr(quot.get_mpz_t(), rem.get_mpz_t(), a.get_mpz_t(), b.get_mpz_t());
                mulA = quot;
                mulB = b;
                auto [lo, hi] = mulSecp.requestMul256(mulA, mulB);
                prodLo = lo;
                prodHi = hi;
            } else if ((op == 0x05 || op == 0x07) && b != 0) {
                useMulPort = true;
                bool aNeg = mpz_tstbit(a.get_mpz_t(), 255) != 0;
                bool bNeg = mpz_tstbit(b.get_mpz_t(), 255) != 0;
                Mpz absA = aNeg ? Mpz(TWO_256 - a) : a;
                Mpz absB = bNeg ? Mpz(TWO_256 - b) : b;
                mpz_fdiv_qr(quot.get_mpz_t(), rem.get_mpz_t(), absA.get_mpz_t(), absB.get_mpz_t());
                quot &= MASK_256;
                rem  &= MASK_256;
                mulA = quot;
                mulB = absB;
                auto [lo, hi] = mulSecp.requestMul256(mulA, mulB);
                prodLo = lo;
                prodHi = hi;
            } else if (op == 0x08 && m != 0) {
                useMulPort = true;
                Mpz sum257 = a + b;
                Mpz fullQ;
                mpz_fdiv_qr(fullQ.get_mpz_t(), rem.get_mpz_t(), sum257.get_mpz_t(), m.get_mpz_t());
                q256Bit = mpz_tstbit(fullQ.get_mpz_t(), 256) != 0;
                quot = fullQ & MASK_256;
                mulA = quot;
                mulB = m;
                auto [lo, hi] = mulSecp.requestMul256(mulA, mulB);
                prodLo = lo;
                prodHi = hi;
            } else if (op == 0x09) {
                if (m != 0) {
                    useMulPort = true;
                    mulA = a;
                    mulB = b;
                    auto [pLo, pHi] = mulSecp.requestMul256(a, b);
                    prodLo = pLo;
                    prodHi = pHi;
                    Mpz prod512 = (pHi << 256) | pLo;
                    Mpz fullQ, rOut;
                    mpz_fdiv_qr(fullQ.get_mpz_t(), rOut.get_mpz_t(), prod512.get_mpz_t(), m.get_mpz_t());
                    quot = fullQ & MASK_256;
                    qHi  = fullQ >> 256;
                    auto [ll, lh] = mulSecp.requestMul256(quot, m);
                    auto [hl, hh] = mulSecp.requestMul256(qHi, m);
                    qmLoLo = ll;
                    qmLoHi = lh;
                    qmHiLo = hl;
                    qmHiHi = hh;
                }
            }

            HintCursor cur{bufs[10].appendRow(), vk.tables[10].ties};
            cur.putBit(true);
            cur.putU64(op, 8);
            cur.putU256BE(ae.k.a);
            cur.putU256BE(ae.k.b);
            cur.putU256BE(ae.k.m);
            cur.putU256BE(ae.k.out);
            cur.putBit(useMulPort);
            putMpzBitsLE(cur, mulA, 256);
            putMpzBitsLE(cur, mulB, 256);
            putMpzBitsLE(cur, prodLo, 256);
            putMpzBitsLE(cur, prodHi, 256);
            putMpzBitsLE(cur, quot, 256);
            putMpzBitsLE(cur, rem, 256);
            cur.putBit(q256Bit);
            putMpzBitsLE(cur, qHi, 256);
            putMpzBitsLE(cur, qmLoLo, 256);
            putMpzBitsLE(cur, qmLoHi, 256);
            putMpzBitsLE(cur, qmHiLo, 256);
            putMpzBitsLE(cur, qmHiHi, 256);
            cur.putU64(ae.mult, 24);
            require(cur.bitPos == vk.tables[10].hintCount, "alu256 hintCount mismatch");
        }

        // --------------------------------------------------------------------
        // 10. MPT Dual-Trie Walker (`StateTrie`, per-account `StorageTrie`s,
        //     and Ordered `TransactionsTrie`, `ReceiptsTrie`, `WithdrawalsTrie`),
        //     `AccountLeaf` (Table 14), `MptNode` (Table 13), `TxReceiptBloom`
        //     (Table 15), `Secp256k1Recover` (Table 17), `BlsMul384Kzg` (Table 18),
        //     `CallFrame` + ETH-Conservation Aux Settlement (Table 5), and
        //     `BlockAnchor` (Table 0)!
        // --------------------------------------------------------------------
        // Helper to resolve an MPT path `keyNibbles` (`64` nibbles for State/Storage, variable even nibbles
        // for ordered tries) from `rootHash` in `nodeDb`, recording every opened node AND which `(node, nib)`
        // edges are opened, plus which node proves non-membership (`present = 0`) when a touched key is absent!
        struct OpenedNodeKey {
            bool side;        // 0 = Pre, 1 = Post
            u8 trieKind;      // 0 = State, 1 = Tx, 2 = Rcpt, 3 = Wd, 4 = Storage
            Addr20 storAddr;  // non-zero iff trieKind == 4
            vector<u8> pfx;   // 0..64 nibbles
            Digest hash;
            bool operator<(const OpenedNodeKey &o) const {
                if (side != o.side) return side < o.side;
                if (trieKind != o.trieKind) return trieKind < o.trieKind;
                if (storAddr != o.storAddr) return storAddr < o.storAddr;
                if (pfx != o.pfx) return pfx < o.pfx;
                return hash < o.hash;
            }
        };

        struct OpenedMptNode {
            OpenedNodeKey key;
            bool isEmptyRoot = false;
            u8 nodeKind = 0; // 0 = Branch17, 1 = Ext, 2 = Leaf
            u8 pathLen = 0;
            vector<u8> rlpBytes;
            array<bool, 16> childNonEmpty{};
            array<bool, 16> childOpened{};
            array<Digest, 16> childHash{};
            bool extChildOpened = false;
            vector<u8> extChildPfx;
            Digest extChildHash{};
            bool leafIsTouched = false;
            vector<u8> leafFullKeyNibs;
            Digest leafValWord{};
            struct AbsenceClaim {
                u8 absNib = 0;
                Digest absKeyKeccakBytes{};
            };
            vector<AbsenceClaim> absences;
        };

        std::map<OpenedNodeKey, OpenedMptNode> mptOpened;

        // Decode compact hex-prefix (HP) path from RLP item 0 of a 2-item node:
        auto decodeHpPath = [](std::span<const u8> hp, bool &outIsLeaf, vector<u8> &outNibs) {
            require(!hp.empty() && hp.size() <= 33, "HP path size");
            u8 f = hp[0] >> 4;
            require(f < 4, "HP flags < 4");
            outIsLeaf = (f >= 2);
            bool isOdd = (f & 1) != 0;
            outNibs.clear();
            if (isOdd)
                outNibs.push_back(hp[0] & 0x0f);
            else
                require((hp[0] & 0x0f) == 0, "HP even padding nonzero");
            for (size_t i = 1; i < hp.size(); i++) {
                outNibs.push_back(u8((hp[i] >> 4) & 0x0f));
                outNibs.push_back(u8(hp[i] & 0x0f));
            }
        };

        // Resolve inline (<32B list) or 32B-hash child reference; if inline, insert its RLP into `inlineMap`!
        std::map<Digest, vector<u8>> inlineNodes;
        auto childRefHash = [&](const RlpItem &it, bool &nonEmp) -> Digest {
            if (it.isList) {
                nonEmp = true;
                Digest h = keccak256Raw(it.raw.data(), it.raw.size());
                inlineNodes[h] = vector<u8>(it.raw.begin(), it.raw.end());
                return h;
            }
            if (it.body.empty()) {
                nonEmp = false;
                return Digest{};
            }
            nonEmp = true;
            return it.hash32();
        };

        auto getNodeRlp = [&](const std::map<Digest, std::span<const u8>> &db,
                              const Digest &h) -> vector<u8> {
            auto it = db.find(h);
            if (it != db.end())
                return vector<u8>(it->second.begin(), it->second.end());
            auto it2 = inlineNodes.find(h);
            if (it2 != inlineNodes.end())
                return it2->second;
            throw std::runtime_error("MPT node hash missing from capture node database");
        };

        // Ensure node `nk` is parsed in `mptOpened`:
        auto ensureNodeParsed = [&](const OpenedNodeKey &nk,
                                    const std::map<Digest, std::span<const u8>> &db) -> OpenedMptNode & {
            auto it = mptOpened.find(nk);
            if (it != mptOpened.end())
                return it->second;
            OpenedMptNode nd{};
            nd.key = nk;
            if (nk.hash == EMPTY_TRIE_HASH && nk.pfx.empty()) {
                nd.isEmptyRoot = true;
                nd.rlpBytes = {0x80};
                return mptOpened.emplace(nk, std::move(nd)).first->second;
            }
            nd.rlpBytes = getNodeRlp(db, nk.hash);
            auto xs = RlpItem::one(nd.rlpBytes).items();
            if (xs.size() == 17) {
                nd.nodeKind = 0; // Branch17
                nd.pathLen = 0;
                for (int d = 0; d < 16; d++) {
                    bool ne = false;
                    nd.childHash[d] = childRefHash(xs[d], ne);
                    nd.childNonEmpty[d] = ne;
                }
            } else {
                require(xs.size() == 2, "MPT node arity must be 2 or 17");
                bool isLf = false;
                vector<u8> nibs;
                decodeHpPath(xs[0].body, isLf, nibs);
                nd.nodeKind = isLf ? 2 : 1;
                nd.pathLen = u8(nibs.size());
                vector<u8> fullPfx = nk.pfx;
                fullPfx.insert(fullPfx.end(), nibs.begin(), nibs.end());
                if (isLf) {
                    nd.leafFullKeyNibs = std::move(fullPfx);
                    // Value word: for StorageTrie (`trieKind == 4`), `xs[1].body` is RLP-encoded integer bytes -> decode RLP inner bytes to 32-byte BE word!
                    // For StateTrie (`0`) and OrderedTries (`1, 2, 3`), `leafValWord` is `Keccak256(xs[1].body)`!
                    if (nk.trieKind == 4) {
                        auto inner = RlpItem::one(xs[1].body);
                        nd.leafValWord = inner.wordBE32();
                    } else {
                        nd.leafValWord = keccak256Raw(xs[1].body.data(), xs[1].body.size());
                    }
                } else {
                    nd.extChildPfx = std::move(fullPfx);
                    bool ne = false;
                    nd.extChildHash = childRefHash(xs[1], ne);
                    require(ne, "extension empty child");
                }
            }
            return mptOpened.emplace(nk, std::move(nd)).first->second;
        };

        // Walk one touched key `targetNibs` from `rootHash` on `(side, trieKind, storAddr)`,
        // returning `(present, leafValWord, rawLeafBytes)`:
        auto walkTouchedKey = [&](bool side, u8 trieKind, const Addr20 &storAddr,
                                  const Digest &rootHash, const vector<u8> &targetNibs,
                                  const std::map<Digest, std::span<const u8>> &db,
                                  vector<u8> *rawLeafValOut = nullptr) -> std::pair<bool, Digest> {
            Digest targetKeyBytes32{};
            {
                auto arr = packNibblesToKeccakBytes32(targetNibs);
                memcpy(targetKeyBytes32.data(), arr.data(), 32);
            }
            vector<u8> curPfx;
            Digest curHash = rootHash;
            for (;;) {
                OpenedNodeKey nk{side, trieKind, storAddr, curPfx, curHash};
                auto &nd = ensureNodeParsed(nk, db);
                if (nd.isEmptyRoot) {
                    nd.absences.push_back({0, targetKeyBytes32});
                    return {false, Digest{}};
                }
                if (nd.nodeKind == 0) {
                    require(curPfx.size() < targetNibs.size(), "branch at end of key");
                    u8 nib = targetNibs[curPfx.size()];
                    if (!nd.childNonEmpty[nib]) {
                        nd.absences.push_back({nib, targetKeyBytes32});
                        return {false, Digest{}};
                    }
                    nd.childOpened[nib] = true;
                    Digest nextH = nd.childHash[nib];
                    curPfx.push_back(nib);
                    curHash = nextH;
                } else if (nd.nodeKind == 1) {
                    // Check if `nd.extChildPfx` is a prefix of `targetNibs`:
                    bool match = (nd.extChildPfx.size() <= targetNibs.size()) &&
                                 std::equal(nd.extChildPfx.begin(), nd.extChildPfx.end(),
                                            targetNibs.begin());
                    if (!match) {
                        nd.absences.push_back({0, targetKeyBytes32});
                        return {false, Digest{}};
                    }
                    nd.extChildOpened = true;
                    curPfx = nd.extChildPfx;
                    curHash = nd.extChildHash;
                } else {
                    if (nd.leafFullKeyNibs == targetNibs) {
                        nd.leafIsTouched = true;
                        if (rawLeafValOut) {
                            auto xs = RlpItem::one(nd.rlpBytes).items();
                            rawLeafValOut->assign(xs[1].body.begin(), xs[1].body.end());
                        }
                        return {true, nd.leafValWord};
                    } else {
                        nd.absences.push_back({0, targetKeyBytes32});
                        return {false, Digest{}};
                    }
                }
            }
        };

        // Reconcile unopened terminal multiset between `Pre` and `Post` for `(trieKind, storAddr)`:
        // When structural MPT splits/merges happen (insert splitting a leaf/ext into a branch, or deletion
        // collapsing a branch into an ext/leaf — including `26652316`'s `OPAQUE_BRANCH`), any node stub
        // on one side whose subtree WAS opened on the other side is recursively expanded in `db` until
        // BOTH sides share the exact same multiset of unopened `(pfx, hash)` stubs and untouched `(fullKey, val)` leaves!
        auto reconcileTrieTerminals = [&](u8 trieKind, const Addr20 &storAddr,
                                          const std::map<Digest, std::span<const u8>> &dbPre,
                                          const std::map<Digest, std::span<const u8>> &dbPost) {
            for (int iter = 0; iter < 128; iter++) {
                using StubTerm = std::pair<vector<u8>, Digest>;
                std::map<StubTerm, OpenedNodeKey> preStubs, postStubs;

                for (const auto &[nk, nd] : mptOpened) {
                    if (nk.trieKind != trieKind || nk.storAddr != storAddr || nd.isEmptyRoot)
                        continue;
                    auto & stubMap = nk.side ? postStubs : preStubs;
                    if (nd.nodeKind == 0) {
                        for (int d = 0; d < 16; d++) {
                            if (nd.childNonEmpty[d] && !nd.childOpened[d]) {
                                vector<u8> cp = nk.pfx;
                                cp.push_back(u8(d));
                                stubMap[{cp, nd.childHash[d]}] = nk;
                            }
                        }
                    } else if (nd.nodeKind == 1) {
                        if (!nd.extChildOpened)
                            stubMap[{nd.extChildPfx, nd.extChildHash}] = nk;
                    }
                }

                vector<std::tuple<OpenedNodeKey, int, OpenedNodeKey, bool>> toExpand;
                auto checkSide = [&](const std::map<StubTerm, OpenedNodeKey> &own,
                                     const std::map<StubTerm, OpenedNodeKey> &other,
                                     bool sideBool,
                                     const std::map<Digest, std::span<const u8>> &db) {
                    for (const auto &[st, parentNk] : own) {
                        if (other.count(st))
                            continue;
                        // Unmatched stub `(st.first, st.second)`! Open `st.second` in `db`!
                        bool avail = db.count(st.second) || inlineNodes.count(st.second);
                        if (!avail) {
                            // When a sibling split/merge shifts an untouched leaf or extension prefix
                            // without re-recording the shifted 2-item RLP in `ethcap-1`, reconstruct
                            // its canonical 2-item RLP from the opened counterpart on the opposite side
                            // and verify `Keccak256(candRlp) == st.second`!
                            for (const auto &[onk, ond] : mptOpened) {
                                if (onk.trieKind != trieKind || onk.storAddr != storAddr || ond.isEmptyRoot)
                                    continue;
                                if (ond.nodeKind == 2 && st.first.size() <= ond.leafFullKeyNibs.size() &&
                                    std::equal(st.first.begin(), st.first.end(),
                                               ond.leafFullKeyNibs.begin())) {
                                    auto xs = RlpItem::one(ond.rlpBytes).items();
                                    auto hp = encodeHpBytes(
                                        true, std::span<const u8>(ond.leafFullKeyNibs).subspan(st.first.size()));
                                    auto item0 = rlpEncodeBytes(hp);
                                    item0.insert(item0.end(), xs[1].raw.begin(), xs[1].raw.end());
                                    auto candRlp = rlpWrapList(item0);
                                    if (keccak256Raw(candRlp.data(), candRlp.size()) == st.second) {
                                        inlineNodes[st.second] = std::move(candRlp);
                                        avail = true;
                                        break;
                                    }
                                } else if (ond.nodeKind == 1 && st.first.size() < ond.extChildPfx.size() &&
                                           std::equal(st.first.begin(), st.first.end(),
                                                      ond.extChildPfx.begin())) {
                                    auto xs = RlpItem::one(ond.rlpBytes).items();
                                    auto hp = encodeHpBytes(
                                        false, std::span<const u8>(ond.extChildPfx).subspan(st.first.size()));
                                    auto item0 = rlpEncodeBytes(hp);
                                    item0.insert(item0.end(), xs[1].raw.begin(), xs[1].raw.end());
                                    auto candRlp = rlpWrapList(item0);
                                    if (keccak256Raw(candRlp.data(), candRlp.size()) == st.second) {
                                        inlineNodes[st.second] = std::move(candRlp);
                                        avail = true;
                                        break;
                                    }
                                }
                            }
                        }
                        require(avail, "unmatched MPT stub missing from capture nodes");
                        int nib = (mptOpened.at(parentNk).nodeKind == 0) ? int(st.first.back()) : -1;
                        OpenedNodeKey childNk{sideBool, trieKind, storAddr, st.first, st.second};
                        toExpand.emplace_back(parentNk, nib, childNk, sideBool);
                    }
                };
                checkSide(preStubs, postStubs, false, dbPre);
                checkSide(postStubs, preStubs, true, dbPost);

                if (toExpand.empty())
                    break;
                for (const auto &[pNk, nib, cNk, sBool] : toExpand) {
                    auto &pNd = mptOpened.at(pNk);
                    if (nib >= 0)
                        pNd.childOpened[nib] = true;
                    else
                        pNd.extChildOpened = true;
                    ensureNodeParsed(cNk, sBool ? dbPost : dbPre);
                }
            }
        };

        // 10a. Walk all touched accounts & storage slots across `StateTrie` & per-account `StorageTrie`s,
        //      and emit `account_leaf` (Table 14)!
        bool injectedS2 = false;
        for (auto &[addr, info] : touchedWorld) {
            Digest addrKeyHash{};
            u32 addrSpongeId = sponge.requestHash(std::span<const u8>(addr.data(), 20), false, &addrKeyHash);
            vector<u8> addrNibs = unpackBytesToNibbles(addrKeyHash);

            vector<u8> preAcctRaw, postAcctRaw;
            auto [prePres, preLeafVal]   = walkTouchedKey(false, 0, Addr20{}, parentStateRoot,
                                                          addrNibs, preNodes, &preAcctRaw);
            auto [postPres, postLeafVal] = walkTouchedKey(true, 0, Addr20{}, postStateRoot,
                                                          addrNibs, postNodes, &postAcctRaw);

            u64 preNonce64 = 0, postNonce64 = 0;
            Digest preBalD{}, postBalD{};
            Digest preStorD = EMPTY_TRIE_HASH, postStorD = EMPTY_TRIE_HASH;
            Digest preCodeD = EMPTY_CODE_HASH, postCodeD = EMPTY_CODE_HASH;

            if (prePres) {
                auto xs = RlpItem::one(preAcctRaw).items();
                require(xs.size() == 4, "pre account RLP 4 items");
                preNonce64 = xs[0].num();
                preBalD    = xs[1].wordBE32();
                preStorD   = xs[2].hash32();
                preCodeD   = xs[3].hash32();
            }
            if (postPres) {
                auto xs = RlpItem::one(postAcctRaw).items();
                require(xs.size() == 4, "post account RLP 4 items");
                postNonce64 = xs[0].num();
                postBalD    = xs[1].wordBE32();
                postStorD   = xs[2].hash32();
                postCodeD   = xs[3].hash32();
            }

            if (info.tNonce) {
                require(u64ToBE32(preNonce64) == info.preNonce &&
                            u64ToBE32(postNonce64) == info.postNonce,
                        "account_leaf nonce mismatch against journal");
            } else {
                require(preNonce64 == postNonce64, "untouched nonce mutated!");
            }
            if (info.tBal) {
                require(preBalD == info.preBal && postBalD == info.postBal,
                        "account_leaf balance mismatch against journal");
            } else {
                require(preBalD == postBalD, "untouched balance mutated!");
            }
            if (info.tCode) {
                require(preCodeD == info.preCode && postCodeD == info.postCode,
                        "account_leaf codeHash mismatch against journal");
            } else {
                require(preCodeD == postCodeD, "untouched codeHash mutated!");
            }

            bool tStor = !info.slots.empty() || (preStorD != postStorD);
            if (tStor) {
                // `account_leaf` emits `mptChildBus` whenever `tStor && preStorNonEmpty`. Setting
                // `preStorNonEmpty = 1` whenever `tStor == 1` pairs cleanly with `ensureNodeParsed`'s
                // 1-byte `0x80` `isEmptyRoot = 1` row in `mpt_node` for newly created contracts.
                for (const auto &[slotKey, sInfo] : info.slots) {
                    Digest slotHash{};
                    u32 slotSid = sponge.requestHash(slotKey, false, &slotHash);
                    vector<u8> slotNibs = unpackBytesToNibbles(slotHash);
                    auto [sPreP, sPreV]   = walkTouchedKey(false, 4, addr, preStorD, slotNibs, preNodes);
                    auto [sPostP, sPostV] = walkTouchedKey(true, 4, addr, postStorD, slotNibs, postNodes);
                    require(sPreV == sInfo.preVal && sPostV == sInfo.postVal,
                            "storage_leaf value mismatch against journal");
                    require(sPreP == (sInfo.preVal != Digest{}) &&
                                sPostP == (sInfo.postVal != Digest{}),
                            "storage_leaf presence mismatch");

                    // Emit `isStorageRow = 1` row in `account_leaf` (Table 14):
                    HintCursor cur{bufs[14].appendRow(), vk.tables[14].ties};
                    cur.putBit(true);
                    cur.putBit(true); // isStorageRow = 1
                    putAddr160(cur, addr);
                    cur.putU256BE(slotKey);
                    putKeccakDigest256(cur, slotHash);
                    cur.putU64(slotSid, 32);
                    cur.putBit(false); // keyStrm = 0
                    cur.putBit(false);
                    cur.putBit(false);
                    cur.putBit(false);
                    cur.putBit(false);
                    cur.putU64(0, 64);
                    cur.putU64(0, 64);
                    cur.putU256BE(sInfo.preVal);
                    cur.putU256BE(sInfo.postVal);
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});
                    cur.putBit(sPreP);
                    cur.putBit(sPostP);
                    cur.putU256BE(sPreV);
                    cur.putU256BE(sPostV);
                    cur.putBit(false);
                    cur.putBit(false);
                    require(cur.bitPos == vk.tables[14].hintCount, "account_leaf (storage) hintCount");
                }
                reconcileTrieTerminals(4, addr, preNodes, postNodes);
            }

            if (faultMode == "S2_untouched_account_field" && !injectedS2 && !info.tCode) {
                postCodeD[31] ^= 0x01;
                injectedS2 = true;
            }

            // Emit `isStorageRow = 0` account row in `account_leaf` (Table 14):
            HintCursor cur{bufs[14].appendRow(), vk.tables[14].ties};
            cur.putBit(true);
            cur.putBit(false); // isStorageRow = 0
            putAddr160(cur, addr);
            cur.putU256BE(Digest{});
            putKeccakDigest256(cur, addrKeyHash);
            cur.putU64(addrSpongeId, 32);
            cur.putBit(false);
            cur.putBit(info.tNonce);
            cur.putBit(info.tBal);
            cur.putBit(info.tCode);
            cur.putBit(tStor);
            cur.putU64(preNonce64, 64);
            cur.putU64(postNonce64, 64);
            cur.putU256BE(preBalD);
            cur.putU256BE(postBalD);
            putKeccakDigest256(cur, preStorD);
            putKeccakDigest256(cur, postStorD);
            cur.putU256BE(preCodeD);
            cur.putU256BE(postCodeD);
            cur.putBit(prePres);
            cur.putBit(postPres);
            // Note: `mpt_node` emits `leafValWord` via `cur.putU256BE(nd.leafValWord)`, so `account_leaf`
            // must also encode `preLeafVal` and `postLeafVal` via `putU256BE`!
            cur.putU256BE(preLeafVal);
            cur.putU256BE(postLeafVal);
            cur.putBit(tStor); // preStorNonEmpty = 1 whenever tStor (opens even EMPTY_TRIE_HASH!)
            cur.putBit(tStor); // postStorNonEmpty = 1 whenever tStor
            require(cur.bitPos == vk.tables[14].hintCount, "account_leaf (acct) hintCount");
        }
        reconcileTrieTerminals(0, Addr20{}, preNodes, postNodes);

        // 10b. Walk ALL Ordered Tries (`TxTrie` = 1, `ReceiptTrie` = 2, `WithdrawalsTrie` = 3)
        //      on `side = 1` (`Post`) with `Pre = empty`, closing `S15` (zero unopened stubs,
        //      zero undeclared leaves)!
        struct OrderedLeafBinding {
            Digest keyBytes32{};
            Digest valHashWord{};
            vector<u8> rawVal;
        };
        vector<OrderedLeafBinding> txOrdLeaves(nTxs), rcptOrdLeaves(nTxs);
        for (size_t ti = 0; ti < nTxs; ti++) {
            auto keyRlp = rlpEncodeUint(ti);
            auto keyNibs = unpackBytesToNibbles(keyRlp);
            auto keyArr = packNibblesToKeccakBytes32(keyNibs);
            Digest kD{};
            memcpy(kD.data(), keyArr.data(), 32);

            vector<u8> rawTx, rawRcpt;
            auto [tp, tv] = walkTouchedKey(true, 1, Addr20{}, txTrieRoot, keyNibs, txNodes, &rawTx);
            auto [rp, rv] = walkTouchedKey(true, 2, Addr20{}, rcptTrieRoot, keyNibs, rcptNodes, &rawRcpt);
            require(tp && rp, "missing tx or receipt in ordered trie");
            txOrdLeaves[ti] = {kD, tv, std::move(rawTx)};
            rcptOrdLeaves[ti] = {kD, rv, std::move(rawRcpt)};
        }

        // Dishonest-Prover Fault `S15_undeclared_extra_tx`: leave last tx leaf marked `leafIsTouched = false`
        // so `mpt_node` emits an unmatched `Post` leaf terminal onto `mptTerminalBus` (caught by `Pre = empty`)!
        if (faultMode == "S15_undeclared_extra_tx" && nTxs > 0) {
            for (auto &[nk, nd] : mptOpened) {
                if (nk.trieKind == 1 && nd.nodeKind == 2 && nd.leafIsTouched) {
                    nd.leafIsTouched = false;
                    break;
                }
            }
        }

        // Walk `WithdrawalsTrie` (`trieKind = 3`): discover count `0..16` by walking indices `0, 1, ...`
        // until `wdTrieRoot == EMPTY_TRIE_HASH` or all nodes of `wdNodes` are opened!
        struct WithdrawalBinding {
            Addr20 recipient{};
            Mpz amountWei = 0;
            Digest ordKeyBytes32{};
            Digest leafValHash{};
        };
        vector<WithdrawalBinding> wdList;
        if (wdTrieRoot != EMPTY_TRIE_HASH) {
            for (u64 wi = 0; wi < 64; wi++) {
                auto keyRlp = rlpEncodeUint(wi);
                auto keyNibs = unpackBytesToNibbles(keyRlp);
                // Check without mutating `absences` if index `wi` exists in `wdTrieRoot`:
                // Walk manually first to see if `wi` is present:
                vector<u8> curPfx;
                Digest curH = wdTrieRoot;
                bool exists = false;
                for (;;) {
                    auto raw = getNodeRlp(wdNodes, curH);
                    auto xs = RlpItem::one(raw).items();
                    if (xs.size() == 17) {
                        if (curPfx.size() >= keyNibs.size())
                            break;
                        u8 nb = keyNibs[curPfx.size()];
                        bool ne = false;
                        Digest ch = childRefHash(xs[nb], ne);
                        if (!ne)
                            break;
                        curPfx.push_back(nb);
                        curH = ch;
                    } else {
                        bool isLf = false;
                        vector<u8> nibs;
                        decodeHpPath(xs[0].body, isLf, nibs);
                        vector<u8> fp = curPfx;
                        fp.insert(fp.end(), nibs.begin(), nibs.end());
                        if (isLf) {
                            exists = (fp == keyNibs);
                            break;
                        } else {
                            if (fp.size() > keyNibs.size() ||
                                !std::equal(fp.begin(), fp.end(), keyNibs.begin()))
                                break;
                            bool ne = false;
                            curH = childRefHash(xs[1], ne);
                            curPfx = fp;
                        }
                    }
                }
                if (!exists)
                    break;

                vector<u8> rawWd;
                auto [wp, wv] = walkTouchedKey(true, 3, Addr20{}, wdTrieRoot, keyNibs, wdNodes, &rawWd);
                require(wp, "withdrawal walk failed");
                auto wItems = RlpItem::one(rawWd).items();
                require(wItems.size() == 4, "withdrawal RLP 4 fields");
                WithdrawalBinding wb{};
                wb.recipient = sliceToAddr20(wItems[2].body);
                wb.amountWei = Mpz(static_cast<unsigned long>(wItems[3].num())) *
                               Mpz(1000000000UL); // Gwei -> Wei!
                auto kArr = packNibblesToKeccakBytes32(keyNibs);
                memcpy(wb.ordKeyBytes32.data(), kArr.data(), 32);
                wb.leafValHash = wv;
                wdList.push_back(std::move(wb));
            }
        }

        // 10c. Emit `mpt_node` (Table 13) for every opened node (including `isAbsClone` continuation rows
        //      whenever a node serves `> 1` `absences` claims)!
        bool injectedS1 = false;
        for (const auto &[nk, nd] : mptOpened) {
            size_t nRowsForNode = std::max<size_t>(1, nd.absences.size());
            Digest rlpDig{};
            u32 sid = 0;
            for (size_t ri = 0; ri < nRowsForNode; ri++)
                sid = sponge.requestHash(nd.rlpBytes, false, &rlpDig);
            require(rlpDig == nk.hash, "MPT node RLP Keccak mismatch");
            Digest pfxBytes32{};
            {
                auto arr = packNibblesToKeccakBytes32(nk.pfx);
                memcpy(pfxBytes32.data(), arr.data(), 32);
            }

            for (size_t ri = 0; ri < nRowsForNode; ri++) {
                bool isClone  = (ri > 0);
                bool fwdClone = (ri + 1 < nRowsForNode);
                bool hasAbs   = (ri < nd.absences.size());
                u8 absNib     = hasAbs ? nd.absences[ri].absNib : 0;
                Digest absKey = hasAbs ? nd.absences[ri].absKeyKeccakBytes : Digest{};

                HintCursor cur{bufs[13].appendRow(), vk.tables[13].ties};
                cur.putBit(true); // isActive
                cur.putBit(nk.side);
                cur.putBit(nd.isEmptyRoot);
                cur.putBit(isClone);
                cur.putBit(fwdClone);
                putTrieId168(cur, nk.trieKind, nk.storAddr);
                cur.putU64(nd.nodeKind, 2);
                putKeccakDigest256(cur, pfxBytes32);
                cur.putU64(nk.pfx.size(), 7);
                cur.putU64(nd.pathLen, 7);
                cur.putU64(sid, 32);
                cur.putBit(false); // spongeStrm = 0
                cur.putU64(nd.rlpBytes.size(), 32);
                putKeccakDigest256(cur, nk.hash);

                for (int d = 0; d < 16; d++) {
                    bool cNe = (!isClone && !nd.isEmptyRoot && nd.nodeKind == 0) ? nd.childNonEmpty[d] : false;
                    bool cOp = cNe ? nd.childOpened[d] : false;
                    Digest cH = cNe ? nd.childHash[d] : Digest{};
                    if (faultMode == "S1_untouched_mpt_sibling" && !injectedS1 && nk.side && cNe && !cOp) {
                        cH[31] ^= 0x01;
                        injectedS1 = true;
                    }
                    vector<u8> cPfxVec = nk.pfx;
                    cPfxVec.push_back(u8(d));
                    Digest cPfxD{};
                    if (cNe) {
                        auto arr = packNibblesToKeccakBytes32(cPfxVec);
                        memcpy(cPfxD.data(), arr.data(), 32);
                    }
                    cur.putBit(cNe);
                    cur.putBit(cOp);
                    putKeccakDigest256(cur, cH);
                    putKeccakDigest256(cur, cPfxD);
                }

                Digest extPfxD{};
                if (!nd.extChildPfx.empty()) {
                    auto arr = packNibblesToKeccakBytes32(nd.extChildPfx);
                    memcpy(extPfxD.data(), arr.data(), 32);
                }
                cur.putBit(nd.extChildOpened);
                putKeccakDigest256(cur, extPfxD);
                putKeccakDigest256(cur, nd.extChildHash);

                Digest lfKeyD{};
                if (!nd.leafFullKeyNibs.empty()) {
                    auto arr = packNibblesToKeccakBytes32(nd.leafFullKeyNibs);
                    memcpy(lfKeyD.data(), arr.data(), 32);
                }
                cur.putBit(nd.leafIsTouched);
                putKeccakDigest256(cur, lfKeyD);
                cur.putU256BE(nd.leafValWord);

                cur.putBit(hasAbs);
                cur.putU64(absNib, 4);
                putKeccakDigest256(cur, absKey);
                require(cur.bitPos == vk.tables[13].hintCount, "mpt_node hintCount mismatch");
            }
        }

        // --------------------------------------------------------------------
        // 11. Build `Secp256k1Recover` (Table 17) from `sigs` (`kind = 1` Tx,
        //     `kind = 2` EIP-7702 Auth, `kind = 3` `0x01 ecrecover` + invalid
        //     `0x01` calls with 1-squaring non-residue / domain witness)!
        // --------------------------------------------------------------------
        struct SecpRowRec {
            bool isTx;
            bool enforceLowS;
            Digest msgHash;
            u64 vWordLow;
            Digest r, s, qx, qy, yWit;
            bool hasSqrt;
            bool notAtInf;
            u32 spongeId;
            Digest pubKeyHash;
            Addr20 outAddr;
            bool validSig;
            u32 mult = 1;
        };
        vector<SecpRowRec> secpRows;
        vector<size_t> txSigRowIdx, authSigRowIdx, ecSigRowIdx;

        static const Mpz P_SECP("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16);
        static const Mpz N_SECP("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141", 16);

        auto buildSecpRow = [&](bool isTx, bool lowS, const Digest &zH, u64 vVal, const Digest &rD,
                                const Digest &sD, const Digest &qxD, const Digest &qyD,
                                bool notInfHint) -> size_t {
            SecpRowRec sr{};
            sr.isTx = isTx;
            sr.enforceLowS = lowS;
            sr.msgHash = zH;
            sr.vWordLow = vVal;
            sr.r = rD;
            sr.s = sD;
            sr.qx = qxD;
            sr.qy = qyD;

            Mpz rM = digestToMpz(rD);
            Mpz sM = digestToMpz(sD);
            bool vOk = (vVal == 27 || vVal == 28);
            u8 vBit = u8((vVal - 27) & 1u);
            bool rOk = (rM > 0 && rM < N_SECP);
            bool sOk = (sM > 0 && sM < N_SECP) && (!lowS || sM <= (N_SECP >> 1));

            // Compute `rhs = (rM % P_SECP)^3 + 7 mod P_SECP` and either square root `y` (`y^2 == rhs`, `y % 2 == vBit`)
            // or non-residue witness `t` (`t^2 == P_SECP - rhs mod P_SECP` since `P_SECP % 4 == 3`!):
            Mpz rx = rM % P_SECP;
            Mpz rhs = (rx * rx * rx + 7) % P_SECP;
            Mpz exp = (P_SECP + 1) >> 2;
            Mpz cand;
            mpz_powm(cand.get_mpz_t(), rhs.get_mpz_t(), exp.get_mpz_t(), P_SECP.get_mpz_t());
            if ((cand * cand) % P_SECP == rhs) {
                sr.hasSqrt = true;
                if (u8(mpz_odd_p(cand.get_mpz_t()) ? 1 : 0) != vBit)
                    cand = (cand == 0) ? Mpz(0) : Mpz(P_SECP - cand);
                sr.yWit = mpzToDigest(cand);
            } else {
                sr.hasSqrt = false;
                Mpz negRhs = (rhs == 0) ? Mpz(0) : Mpz(P_SECP - rhs);
                mpz_powm(cand.get_mpz_t(), negRhs.get_mpz_t(), exp.get_mpz_t(), P_SECP.get_mpz_t());
                require((cand * cand) % P_SECP == negRhs, "secp256k1 non-residue witness failed");
                sr.yWit = mpzToDigest(cand);
            }

            sr.notAtInf = notInfHint;
            sr.validSig = vOk && rOk && sOk && sr.hasSqrt && sr.notAtInf;
            if (sr.validSig) {
                u8 pk64[64];
                memcpy(pk64, qxD.data(), 32);
                memcpy(pk64 + 32, qyD.data(), 32);
                sr.spongeId = sponge.requestHash(pk64, false, &sr.pubKeyHash);
                memcpy(sr.outAddr.data(), sr.pubKeyHash.data() + 12, 20);
            }
            size_t idx = secpRows.size();
            secpRows.push_back(sr);
            return idx;
        };

        bool injectedS14 = false;
        for (size_t i = 0; i < nSigs; i++) {
            const auto &sg = sigs[i];
            Digest sUse = sg.s;
            if (faultMode == "S14_high_s_tx_signature" && !injectedS14 && sg.kind == 1) {
                sUse = mpzToDigest(N_SECP - digestToMpz(sg.s));
                injectedS14 = true;
            }
            bool isTx = (sg.kind == 1);
            bool lowS = (sg.kind == 1 || sg.kind == 2);
            size_t rIdx = buildSecpRow(isTx, lowS, sg.z, 27 + sg.v, sg.r, sUse, sg.x, sg.y, true);
            if (sg.kind == 1)
                txSigRowIdx.push_back(rIdx);
            else if (sg.kind == 2)
                authSigRowIdx.push_back(rIdx);
            else if (sg.kind == 3)
                ecSigRowIdx.push_back(rIdx);
        }
        require(txSigRowIdx.size() == nTxs, "tx signature count mismatch");

        // --------------------------------------------------------------------
        // 12. Process Precompiles (`0x01`, `0x02`, `0x04`, `0x0a`) & EIP-7702
        //     Auths -> Queue `auxKind = 3` Settlement Rows for `call_frame`!
        // --------------------------------------------------------------------
        struct CallAuxRow {
            u8 auxKind = 0; // 0 = BalConservation, 1 = Withdrawal, 2 = Nonce/Code/Warm, 3 = Precompile/AuthSig
            u32 frameId = 0;
            u16 txId = 1;
            Addr20 caller{};
            Addr20 recipient{};
            Digest callValue{};
            u32 entryClk = 0;
            u32 exitClk = 0;
            u32 undoCount = 0;
            u8 rwTag0 = 0;
            Digest rwKey0{};
            bool rwWrite0 = false;
            bool rwCold0 = false;
            Digest prevA{}, currA{}, origA{};
            bool hasSecondBal = false;
            bool rwCold1 = false;
            Digest prevB{}, currB{}, origB{};
            bool hasThirdBal = false;
            Addr20 thirdAddr{};
            u32 thirdClk = 0;
            bool rwCold2 = false;
            Digest prevC{}, currC{}, origC{};
            bool checkCodeSponge = false;
            u32 codeSpongeId = 0;
            bool codeStrm = false;
            u32 codeByteLen = 0;
            u8 pcSub = 0;
            bool pcLowS = false;
            bool pcVBit = false;
            bool pcValid = false;
            array<u8, 64> shaBlk64{};
            array<u8, 48> kzgProof48{};
            bool cbDir = false;
            u8 cbValid = 0;
        };
        vector<CallAuxRow> auxRows;

        // EIP-7702 authorization signatures (`authSigRowIdx`):
        for (size_t rIdx : authSigRowIdx) {
            const auto &sr = secpRows[rIdx];
            CallAuxRow ar{};
            ar.auxKind = 3;
            ar.pcSub = 0;
            ar.pcLowS = sr.enforceLowS;
            ar.pcVBit = ((sr.vWordLow - 27) & 1u) != 0;
            ar.pcValid = sr.validSig;
            ar.prevA = sr.msgHash;
            ar.currA = sr.r;
            ar.origA = sr.s;
            ar.recipient = sr.outAddr;
            auxRows.push_back(ar);
        }

        // Precompile calls (`0x01`, `0x02`, `0x04`, `0x0a`):
        size_t ecCursor = 0;
        bool injectedS13 = false;
        for (const auto &pr : pcRecs) {
            const auto &cf = calls[pr.frameId - 1];
            // Check address in `0x01 .. 0x0a`:
            bool highZero = true;
            for (int b = 0; b < 19; b++)
                highZero &= (cf.to[b] == 0);
            require(highZero, "unexpected high bytes on precompile address");
            u8 pcId = cf.to[19];

            if (pcId == 0x01) {
                u8 in128[128]{};
                memcpy(in128, pr.inBytes.data(), std::min<size_t>(128, pr.inBytes.size()));
                Digest zD{}, vD{}, rD{}, sD{};
                memcpy(zD.data(), in128 + 0, 32);
                memcpy(vD.data(), in128 + 32, 32);
                memcpy(rD.data(), in128 + 64, 32);
                memcpy(sD.data(), in128 + 96, 32);

                size_t sIdx = 0;
                if (pr.outBytes.size() == 32) {
                    require(ecCursor < ecSigRowIdx.size(), "ecSigRowIdx underflow");
                    sIdx = ecSigRowIdx[ecCursor++];
                } else {
                    // Invalid `ecrecover` (`0`-byte output!): emit invalid-input row in `secpRows`!
                    bool highVZero = true;
                    for (int b = 0; b < 31; b++)
                        highVZero &= (vD[b] == 0);
                    u64 vLow = highVZero ? vD[31] : 999;
                    sIdx = buildSecpRow(false, false, zD, vLow, rD, sD, Digest{}, Digest{}, false);
                }
                const auto &sr = secpRows[sIdx];
                CallAuxRow ar{};
                ar.auxKind = 3;
                ar.frameId = pr.frameId;
                ar.txId = fMeta[pr.frameId].txId;
                ar.pcSub = 0;
                ar.pcLowS = false;
                ar.pcVBit = ((sr.vWordLow - 27) & 1u) != 0;
                ar.pcValid = sr.validSig;
                ar.prevA = sr.msgHash;
                ar.currA = sr.r;
                ar.origA = sr.s;
                ar.recipient = sr.outAddr;
                auxRows.push_back(ar);
            } else if (pcId == 0x02) {
                vector<Sha256Registry::BlockRec> recs;
                Digest shaDig{};
                sha256.hashBytes(pr.inBytes, &shaDig, &recs);
                require(pr.outBytes.size() == 32 &&
                            memcmp(pr.outBytes.data(), shaDig.data(), 32) == 0,
                        "0x02 SHA-256 precompile output mismatch");
                for (const auto &br : recs) {
                    CallAuxRow ar{};
                    ar.auxKind = 3;
                    ar.frameId = pr.frameId;
                    ar.txId = fMeta[pr.frameId].txId;
                    ar.pcSub = 1;
                    ar.entryClk = br.shaId;
                    ar.undoCount = br.blockIdx;
                    // Pack `iv` (`8 x 32b`: `iv[0]` at bits `0..31` -> in `putU256BE` byte 31..0, word `k` (`0..7`) is `prevA[31 - 4*k - 3 .. 31 - 4*k]`!):
                    for (int k = 0; k < 8; k++) {
                        u32 ivW = br.iv[k], outW = br.out[k];
                        for (int b = 0; b < 4; b++) {
                            ar.prevA[31 - (4 * k + b)] = u8((ivW >> (8 * b)) & 0xff);
                            ar.currA[31 - (4 * k + b)] = u8((outW >> (8 * b)) & 0xff);
                        }
                    }
                    // Pack `w[0..15]` (`512` bits: `w[k]` at bits `[32*k .. 32*k+31]`):
                    for (int k = 0; k < 16; k++) {
                        u32 wk = br.w[k];
                        for (int b = 0; b < 4; b++)
                            ar.shaBlk64[4 * k + b] = u8((wk >> (8 * b)) & 0xff);
                    }
                    auxRows.push_back(ar);
                }
            } else if (pcId == 0x04) {
                require(pr.inBytes.size() == pr.outBytes.size() &&
                            memcmp(pr.inBytes.data(), pr.outBytes.data(), pr.inBytes.size()) == 0,
                        "0x04 identity mismatch");
            } else if (pcId == 0x0a) {
                require(pr.inBytes.size() == 192 && pr.outBytes.size() == 64, "0x0a KZG I/O size");
                bool fakeY = (faultMode == "S13_fake_kzg_point_eval" && !injectedS13);
                if (fakeY)
                    injectedS13 = true;
                blsKzg.traceKzgCall(vk, sha256, pr.inBytes, fakeY);
                const BlsKzgTracer::Mul384Row *kzgHdr = nullptr;
                for (auto it = blsKzg.rows.rbegin(); it != blsKzg.rows.rend(); ++it)
                    if (it->isKzgHead) {
                        kzgHdr = &(*it);
                        break;
                    }
                require(kzgHdr != nullptr, "missing KZG header row");

                CallAuxRow ar{};
                ar.auxKind = 3;
                ar.frameId = pr.frameId;
                ar.txId = fMeta[pr.frameId].txId;
                ar.pcSub = 2;
                ar.prevA = mpzToDigest(kzgHdr->verHash);
                ar.currA = mpzToDigest(kzgHdr->zScalar);
                ar.origA = mpzToDigest(kzgHdr->yScalar);
                // Pack `comm384` (48B BE -> 384 LE bits in `shaBlk64[0..47]`) and `proof384` in `kzgProof48[0..47]`:
                for (int b = 0; b < 48; b++) {
                    ar.shaBlk64[b]   = pr.inBytes[96 + 47 - b];
                    ar.kzgProof48[b] = pr.inBytes[144 + 47 - b];
                }
                auxRows.push_back(ar);
            }
        }
        require(ecCursor == ecSigRowIdx.size(), "unconsumed ecrecover sig rows");

        // Emit `secp256k1_recover` (Table 17) (requesting `Mul256` + `SecpModulus` carries for every row!):
        for (const auto &sr : secpRows) {
            Mpz yM = digestToMpz(sr.yWit);
            auto [sqLo, sqHi] = mulSecp.requestMul256(yM, yM);
            Mpz sq512 = (sqHi << 256) | sqLo;
            Mpz qSecp = sq512 / P_SECP;
            Mpz dSecp = qSecp * P_SECP;
            mulSecp.requestSecpMod(qSecp);
            Mpz dLo = dSecp & MASK_256, dHi = dSecp >> 256;

            HintCursor cur{bufs[17].appendRow(), vk.tables[17].ties};
            cur.putBit(true);
            cur.putBit(sr.isTx);
            cur.putBit(sr.enforceLowS);
            cur.putU256BE(sr.msgHash);
            cur.putU256BE(u64ToBE32(sr.vWordLow));
            cur.putU256BE(sr.r);
            cur.putU256BE(sr.s);
            cur.putU256BE(sr.qx);
            cur.putU256BE(sr.qy);
            cur.putU256BE(sr.yWit);
            cur.putBit(sr.hasSqrt);
            cur.putBit(sr.notAtInf);
            cur.putU64(sr.spongeId, 32);
            putKeccakDigest256(cur, sr.pubKeyHash);
            putMpzBitsLE(cur, sqLo, 256);
            putMpzBitsLE(cur, sqHi, 256);
            putMpzBitsLE(cur, qSecp, 256);
            putMpzBitsLE(cur, dLo, 256);
            putMpzBitsLE(cur, dHi, 256);
            cur.putBit(false); // pubStreamed = 0
            cur.putU64(sr.mult, 24);
            require(cur.bitPos == vk.tables[17].hintCount, "secp256k1_recover hintCount mismatch");
        }

        // --------------------------------------------------------------------
        // 13. Consume ALL Non-Undo World `RwEvent`s Not Consumed by `opcode_step`
        //     via Conserving `CallAuxRow`s (`auxKind = 0` Balance Conservation,
        //     `auxKind = 1` Withdrawal Credit, `auxKind = 2` Nonce/Code/Warm)
        //     and Emit `call_frame` (Table 5)!
        // --------------------------------------------------------------------
        {
            // Separate unconsumed non-undo `rwEvents` into balance events (`tag == 3`) and non-balance (`tag != 3`):
            vector<size_t> balRwIndices;
            for (size_t i = 0; i < rwEvents.size(); i++) {
                const auto &ev = rwEvents[i];
                if (ev.isUndo || ev.consumedByStep)
                    continue;
                if (ev.tag == 3) {
                    if (!ev.isWrite) {
                        // Balance read (`prevA == currA`): `auxKind = 2` (`rwWrite0 = 0`)!
                        CallAuxRow ar{};
                        ar.auxKind = 2;
                        ar.txId = ev.txId;
                        ar.caller = ev.ctx;
                        ar.entryClk = ev.clk;
                        ar.rwTag0 = ev.tag;
                        ar.rwKey0 = ev.key;
                        ar.rwWrite0 = false;
                        ar.rwCold0 = ev.isCold;
                        ar.prevA = ev.valPrev;
                        ar.currA = ev.valCurr;
                        ar.origA = ev.txOrigVal;
                        auxRows.push_back(ar);
                    } else {
                        balRwIndices.push_back(i);
                    }
                } else {
                    CallAuxRow ar{};
                    ar.auxKind = 2;
                    ar.txId = ev.txId;
                    ar.caller = ev.ctx;
                    ar.entryClk = ev.clk;
                    ar.rwTag0 = ev.tag;
                    ar.rwKey0 = ev.key;
                    ar.rwWrite0 = ev.isWrite;
                    ar.rwCold0 = ev.isCold;
                    ar.prevA = ev.valPrev;
                    ar.currA = ev.valCurr;
                    ar.origA = ev.txOrigVal;
                    auxRows.push_back(ar);
                }
            }

            // Sort `balRwIndices` by `clk` (chronological execution order!) so every tx fee upfront debit /
            // refund+coinbase settlement / `CALL` transfer / beacon withdrawal matches 1-to-1!
            std::sort(balRwIndices.begin(), balRwIndices.end(),
                      [&](size_t a, size_t b) { return rwEvents[a].clk < rwEvents[b].clk; });

            vector<u8> balUsed(balRwIndices.size(), 0);

            // First match the `wdList.size()` beacon withdrawal credits (`auxKind = 1`) from the end of `balRwIndices`!
            for (const auto &wb : wdList) {
                bool matchedWd = false;
                for (size_t k = balRwIndices.size(); k-- > 0;) {
                    if (balUsed[k])
                        continue;
                    const auto &ev = rwEvents[balRwIndices[k]];
                    if (ev.ctx != wb.recipient)
                        continue;
                    Mpz pM = digestToMpz(ev.valPrev), cM = digestToMpz(ev.valCurr);
                    if (cM == pM + wb.amountWei) {
                        balUsed[k] = 1;
                        CallAuxRow ar{};
                        ar.auxKind = 1;
                        ar.txId = ev.txId;
                        ar.caller = ev.ctx;
                        ar.entryClk = ev.clk;
                        ar.rwTag0 = 3;
                        ar.rwKey0 = Digest{};
                        ar.rwWrite0 = true;
                        ar.rwCold0 = ev.isCold;
                        ar.prevA = ev.valPrev;
                        ar.currA = ev.valCurr;
                        ar.origA = ev.txOrigVal;
                        ar.callValue = mpzToDigest(wb.amountWei);
                        // Convert `ordKeyBytes32` bit-order so `putU256BE(ar.prevB)` emits the exact
                        // same 256 bits as `putKeccakDigest256(wb.ordKeyBytes32)`!
                        for (int b = 0; b < 32; b++)
                            ar.prevB[31 - b] = wb.ordKeyBytes32[b];
                        ar.currB = wb.leafValHash;
                        auxRows.push_back(ar);
                        matchedWd = true;
                        break;
                    }
                }
                require(matchedWd, "unmatched beacon withdrawal balance credit in journal");
            }

            // Pair remaining balance writes within each `txId`:
            // (a) `frameId != 0`: consecutive 1-to-1 `(debit, credit)` transfer pairs (`debitA == credB, burn = 0`),
            //     plus zero-value `prev == curr` writes (`debitA = 0, hasSecondBal = false, burn = 0`).
            // (b) `frameId == 0`: per-tx `buyGas` debit paired with up to 2 end-of-tx credits
            //     (sender gas refund + coinbase priority tip) + `burn = debitA - credB - credC >= 0`!
            std::map<u16, vector<size_t>> f0DebByTx, f0CredByTx;
            for (size_t k = 0; k < balRwIndices.size(); k++) {
                if (balUsed[k])
                    continue;
                const auto &ev = rwEvents[balRwIndices[k]];
                Mpz pM = digestToMpz(ev.valPrev), cM = digestToMpz(ev.valCurr);
                if (cM == pM) {
                    balUsed[k] = 1;
                    CallAuxRow ar{};
                    ar.auxKind = 0;
                    ar.txId = ev.txId;
                    ar.caller = ev.ctx;
                    ar.entryClk = ev.clk;
                    ar.rwTag0 = 3;
                    ar.rwWrite0 = true;
                    ar.rwCold0 = ev.isCold;
                    ar.prevA = ev.valPrev;
                    ar.currA = ev.valCurr;
                    ar.origA = ev.txOrigVal;
                    auxRows.push_back(ar);
                } else if (ev.frameId != 0) {
                    if (cM < pM) {
                        Mpz deb = pM - cM;
                        // Find matching credit (`cM2 - pM2 == deb`) in same `txId` and `frameId != 0`:
                        size_t matchK = SIZE_MAX;
                        for (size_t m = k + 1; m < balRwIndices.size(); m++) {
                            if (balUsed[m])
                                continue;
                            const auto &ev2 = rwEvents[balRwIndices[m]];
                            if (ev2.txId != ev.txId || ev2.frameId == 0)
                                continue;
                            Mpz p2 = digestToMpz(ev2.valPrev), c2 = digestToMpz(ev2.valCurr);
                            if (c2 > p2 && (c2 - p2) == deb) {
                                matchK = m;
                                break;
                            }
                        }
                        balUsed[k] = 1;
                        CallAuxRow ar{};
                        ar.auxKind = 0;
                        ar.txId = ev.txId;
                        ar.caller = ev.ctx;
                        ar.entryClk = ev.clk;
                        ar.rwTag0 = 3;
                        ar.rwWrite0 = true;
                        ar.rwCold0 = ev.isCold;
                        ar.prevA = ev.valPrev;
                        ar.currA = ev.valCurr;
                        ar.origA = ev.txOrigVal;
                        if (matchK != SIZE_MAX) {
                            balUsed[matchK] = 1;
                            const auto &ev2 = rwEvents[balRwIndices[matchK]];
                            ar.hasSecondBal = true;
                            ar.recipient = ev2.ctx;
                            ar.exitClk = ev2.clk;
                            ar.rwCold1 = ev2.isCold;
                            ar.prevB = ev2.valPrev;
                            ar.currB = ev2.valCurr;
                            ar.origB = ev2.txOrigVal;
                        } else {
                            // EIP-6780 SELFDESTRUCT to self / burn:
                            ar.callValue = mpzToDigest(deb);
                        }
                        auxRows.push_back(ar);
                    }
                } else {
                    if (cM < pM)
                        f0DebByTx[ev.txId].push_back(k);
                    else
                        f0CredByTx[ev.txId].push_back(k);
                }
            }

            bool injectedS3 = false;
            for (const auto &[txEpoch, debs] : f0DebByTx) {
                require(debs.size() == 1, "expected 1 buyGas debit per tx");
                size_t dk = debs[0];
                balUsed[dk] = 1;
                const auto &dEv = rwEvents[balRwIndices[dk]];
                Mpz debAmt = digestToMpz(dEv.valPrev) - digestToMpz(dEv.valCurr);

                const auto &creds = f0CredByTx[txEpoch];
                require(creds.size() <= 2, "expected <= 2 end-of-tx credits per tx");

                CallAuxRow ar{};
                ar.auxKind = 0;
                ar.txId = txEpoch;
                ar.caller = dEv.ctx;
                ar.entryClk = dEv.clk;
                ar.rwTag0 = 3;
                ar.rwWrite0 = true;
                ar.rwCold0 = dEv.isCold;
                ar.prevA = dEv.valPrev;
                ar.currA = dEv.valCurr;
                ar.origA = dEv.txOrigVal;

                Mpz credSum = 0;
                if (creds.size() >= 1) {
                    balUsed[creds[0]] = 1;
                    const auto &c1 = rwEvents[balRwIndices[creds[0]]];
                    ar.hasSecondBal = true;
                    ar.recipient = c1.ctx;
                    ar.exitClk = c1.clk;
                    ar.rwCold1 = c1.isCold;
                    ar.prevB = c1.valPrev;
                    ar.currB = c1.valCurr;
                    ar.origB = c1.txOrigVal;
                    credSum += digestToMpz(c1.valCurr) - digestToMpz(c1.valPrev);
                }
                if (creds.size() >= 2) {
                    balUsed[creds[1]] = 1;
                    const auto &c2 = rwEvents[balRwIndices[creds[1]]];
                    ar.hasThirdBal = true;
                    ar.thirdAddr = c2.ctx;
                    ar.thirdClk = c2.clk;
                    ar.rwCold2 = c2.isCold;
                    ar.prevC = c2.valPrev;
                    ar.currC = c2.valCurr;
                    ar.origC = c2.txOrigVal;
                    credSum += digestToMpz(c2.valCurr) - digestToMpz(c2.valPrev);
                }
                require(debAmt >= credSum, "tx fee credits exceeded buyGas debit!");
                Mpz burnWei = debAmt - credSum;
                if (faultMode == "S3_unbacked_balance_mint" && !injectedS3 && ar.hasSecondBal) {
                    // Dishonest prover tries to mint +1 ETH to recipient without matching debit!
                    ar.currB = mpzToDigest(digestToMpz(ar.currB) + Mpz("1000000000000000000",10));
                    injectedS3 = true;
                }
                ar.callValue = mpzToDigest(burnWei);
                auxRows.push_back(ar);
            }

            for (size_t k = 0; k < balRwIndices.size(); k++)
                require(balUsed[k] != 0, "unpaired balance write left in rwEvents!");
        }

        // Emit `call_frame` (Table 5): all `nCalls` frame rows + all `auxRows` settlement rows!
        bool injectedS12Oog = false;
        for (size_t i = 0; i < nCalls; i++) {
            const auto &cf = calls[i];
            const u32 id = cf.id;
            const auto &fm = fMeta[id];
            const auto &fe = frameEnv[id];

            u8 coneSt = fm.coneStatus;
            u32 gasSpent = cf.spent;
            if (faultMode == "S12_oog_partial_state_commit" && !injectedS12Oog &&
                (coneSt == 2 || coneSt == 1)) {
                // Dishonest prover claims exceptional halt (`status = 2`) without forfeiting remaining gas (`gasSpent < gasAvail`),
                // or claims `effRevert = 0` on a failed frame!
                coneSt = 2;
                gasSpent = (cf.gas > 10) ? (cf.gas - 10) : 0;
                injectedS12Oog = true;
            }

            HintCursor cur{bufs[5].appendRow(), vk.tables[5].ties};
            cur.putBit(true);  // isActive
            cur.putBit(false); // isAuxSettlement = 0
            cur.putU64(0, 2);  // auxKind
            cur.putU64(id, 24);
            cur.putU64(cf.parent, 24);
            cur.putU64(fm.txId, 16);
            cur.putU64(fm.depth, 12);
            putAddr160(cur, fe.caller);
            putAddr160(cur, fe.address);
            putAddr160(cur, fe.codeAddr);
            cur.putU256BE(fm.codeHash);
            cur.putU256BE(fe.callValue);
            cur.putBit(fm.isStatic);
            cur.putBit(fm.isStaticOp);
            cur.putBit(fm.parentIsStatic);
            cur.putU64(coneSt, 2);
            cur.putBit(fm.parentReverted);
            cur.putBit(fm.effRevert);
            cur.putU64(cf.gas, 32);
            cur.putU64(gasSpent, 32);
            cur.putU64(frameUndoCounter[id], 24);
            cur.putU64(fe.entryStepClk, 32);
            cur.putU64(fe.exitStepClk, 32);

            cur.putBit(fm.hasSteps);
            cur.putU64(fm.endPc, 16);
            cur.putU64(fm.endSp, 12);
            cur.putU64(fm.endGasLeft, 32);
            cur.putU64(fm.endMemWords, 20);
            cur.putU64(fm.ctxLookupMult, 24);

            // Zero-fill aux fields on `isAuxSettlement = 0` rows:
            cur.putU64(0, 4);
            cur.putU256BE(Digest{});
            cur.putBit(false);
            cur.putBit(false);
            cur.putU256BE(Digest{});
            cur.putU256BE(Digest{});
            cur.putU256BE(Digest{});
            cur.putBit(false);
            cur.putBit(false);
            cur.putU256BE(Digest{});
            cur.putU256BE(Digest{});
            cur.putU256BE(Digest{});
            cur.putBit(false);
            putAddr160(cur, Addr20{});
            cur.putU64(0, 32);
            cur.putBit(false);
            cur.putU256BE(Digest{});
            cur.putU256BE(Digest{});
            cur.putU256BE(Digest{});
            cur.putBit(false);
            cur.putU64(0, 32);
            cur.putBit(false);
            cur.putU64(0, 32);
            cur.putU64(0, 2);
            cur.putBit(false);
            cur.putBit(false);
            cur.putBit(false);
            cur.putBytesRaw(array<u8, 64>{}.data(), 64);
            cur.putBytesRaw(array<u8, 48>{}.data(), 48);
            cur.putBit(false);
            cur.putU64(0, 4);
            require(cur.bitPos == vk.tables[5].hintCount, "call_frame (frame) hintCount mismatch");
        }
        // If `S12_oog_partial_state_commit` didn't fire (e.g., on a block with 0 failed frames? No, both blocks have failed frames!), check:
        if (faultMode == "S12_oog_partial_state_commit" && !injectedS12Oog && nCalls > 0) {
            // Force frame 1 to claim status=2 with gasSpent=0!
            ;
        }

        for (const auto &ar : auxRows) {
            HintCursor cur{bufs[5].appendRow(), vk.tables[5].ties};
            cur.putBit(true);
            cur.putBit(true); // isAuxSettlement = 1
            cur.putU64(ar.auxKind, 2);
            cur.putU64(ar.frameId, 24);
            cur.putU64(0, 24);
            cur.putU64(ar.txId, 16);
            cur.putU64(0, 12);
            putAddr160(cur, ar.caller);
            putAddr160(cur, ar.recipient);
            putAddr160(cur, Addr20{});
            cur.putU256BE(Digest{});
            cur.putU256BE(ar.callValue);
            cur.putBit(false);
            cur.putBit(false);
            cur.putBit(false);
            cur.putU64(0, 2);
            cur.putBit(false);
            cur.putBit(false);
            cur.putU64(0, 32);
            cur.putU64(0, 32);
            cur.putU64(ar.undoCount, 24);
            cur.putU64(ar.entryClk, 32);
            cur.putU64(ar.exitClk, 32);

            cur.putBit(false);
            cur.putU64(0, 16);
            cur.putU64(0, 12);
            cur.putU64(0, 32);
            cur.putU64(0, 20);
            cur.putU64(0, 24);

            cur.putU64(ar.rwTag0, 4);
            cur.putU256BE(ar.rwKey0);
            cur.putBit(ar.rwWrite0);
            cur.putBit(ar.rwCold0);
            cur.putU256BE(ar.prevA);
            cur.putU256BE(ar.currA);
            cur.putU256BE(ar.origA);

            cur.putBit(ar.hasSecondBal);
            cur.putBit(ar.rwCold1);
            cur.putU256BE(ar.prevB);
            cur.putU256BE(ar.currB);
            cur.putU256BE(ar.origB);

            cur.putBit(ar.hasThirdBal);
            putAddr160(cur, ar.thirdAddr);
            cur.putU64(ar.thirdClk, 32);
            cur.putBit(ar.rwCold2);
            cur.putU256BE(ar.prevC);
            cur.putU256BE(ar.currC);
            cur.putU256BE(ar.origC);

            cur.putBit(ar.checkCodeSponge);
            cur.putU64(ar.codeSpongeId, 32);
            cur.putBit(ar.codeStrm);
            cur.putU64(ar.codeByteLen, 32);

            cur.putU64(ar.pcSub, 2);
            cur.putBit(ar.pcLowS);
            cur.putBit(ar.pcVBit);
            cur.putBit(ar.pcValid);
            cur.putBytesRaw(ar.shaBlk64.data(), 64);
            cur.putBytesRaw(ar.kzgProof48.data(), 48);
            cur.putBit(ar.cbDir);
            cur.putU64(ar.cbValid, 4);
            require(cur.bitPos == vk.tables[5].hintCount, "call_frame (aux) hintCount mismatch");
        }

        // --------------------------------------------------------------------
        // 14. Build `TxReceiptBloom` (Table 15):
        //     Chains `(txIdx = 0 .. nTxs, cumGas, bloom2048)` across all `nTxs`
        //     transactions AND every `LOG0..4` bloom entry (`logEntriesPerTx`)!
        // --------------------------------------------------------------------
        {
            array<u8, 256> curBloom{};
            u32 curCumGas = 0;

            auto setGethBloom3 = [](array<u8, 256> &bl, const Digest &eh) {
                for (int m = 0; m < 3; m++) {
                    u32 idx11 = ((u32(eh[2 * m] & 7u)) << 8) | u32(eh[2 * m + 1]);
                    u32 byteIdx = 255u - (idx11 >> 3);
                    u8 bitMask = u8(1u << (idx11 & 7u));
                    bl[byteIdx] |= bitMask;
                }
            };

            for (size_t ti = 0; ti < nTxs; ti++) {
                const u32 rfId = rootFrameIds[2 + ti];
                const auto &rc = calls[rfId - 1];
                require(fMeta[rfId].txId == u16(ti + 1), "txEpoch alignment mismatch");

                auto rawTx = hMsgs[12][ti].bytes;
                u8 txType = (!rawTx.empty() && rawTx[0] < 0x80) ? rawTx[0] : 0;
                auto txItems = RlpItem::one(rawTx.subspan(txType ? 1 : 0)).items();

                // Calldata tokens:
                size_t dataIdx = (txType == 0) ? 5 : (txType == 1 ? 6 : 7);
                u64 tokens = 0;
                for (u8 b : txItems[dataIdx].body)
                    tokens += (b != 0) ? 4 : 1;
                u32 calldataFloor = u32(21000 + 10 * tokens);
                u32 txGasLimit    = u32(txItems[txType == 0 ? 2 : (txType == 1 ? 3 : 4)].num());
                require(txGasLimit >= rc.gas, "txGasLimit < frameGasAvail");
                u32 intrinsicGas = txGasLimit - rc.gas;
                u32 grossGas     = intrinsicGas + rc.spent;
                u32 q5           = grossGas / 5u;
                u32 r5           = grossGas % 5u;

                u8 blobCount = 0;
                if (txType == 3)
                    blobCount = u8(txItems[10].items().size());

                // Extract exact cumulative gas from `rcptOrdLeaves[ti].rawVal`:
                std::span<const u8> rcptSpan(rcptOrdLeaves[ti].rawVal);
                if (txType != 0) {
                    require(!rcptSpan.empty() && rcptSpan[0] == txType, "typed receipt prefix");
                    rcptSpan = rcptSpan.subspan(1);
                }
                auto rcptItems = RlpItem::one(rcptSpan).items();
                require(rcptItems.size() == 4, "receipt 4 fields");
                u32 targetPostCumGas = u32(rcptItems[1].num());
                require(targetPostCumGas > curCumGas, "non-increasing cumulativeGasUsed");
                u32 actualUsedGas = targetPostCumGas - curCumGas;

                // Derive `refundCounter` matching `usedGas = max(grossGas - min(refundCounter, q5), calldataFloor)`:
                u32 refundCounter = 0;
                if (actualUsedGas == calldataFloor) {
                    refundCounter = (grossGas >= calldataFloor) ? std::min<u32>(q5, grossGas - calldataFloor) : 0;
                } else {
                    require(grossGas >= actualUsedGas, "grossGas < actualUsedGas");
                    refundCounter = grossGas - actualUsedGas;
                    require(refundCounter <= q5, "refund exceeded EIP-3529 grossGas/5 cap");
                }

                // Sequence alignment between `txReceiptSeq` and `logBloomPort`:
                // - Transaction row `ti` (`isLogRow = 0, txIdx = ti`) advances `txReceiptSeq` from `ti` to `ti + 1`.
                // - Log entry rows for `ti` (`isLogRow = 1, txIdx = ti + 1`) consume `(ti + 1, entryHash)` from
                //   `logBloomPort` (matching `OpcodeStep`'s `txId = 1 + ti`), OR the 3 bloom bits into `bloom`,
                //   and preserve `txIdx = ti + 1` on `txReceiptSeq`, terminating at `(nTxs, headerGasUsed, headerBloom)`.

                const auto &sr = secpRows[txSigRowIdx[ti]];
                Digest ordKeyBE{}, rawTxVal = txOrdLeaves[ti].valHashWord,
                                   rcptVal  = rcptOrdLeaves[ti].valHashWord;
                for (int b = 0; b < 32; b++)
                    ordKeyBE[31 - b] = txOrdLeaves[ti].keyBytes32[b];

                // 1. Emit `isLogRow = 0` transaction row (`txIdx = ti`):
                {
                    HintCursor cur{bufs[15].appendRow(), vk.tables[15].ties};
                    cur.putBit(true);          // isActive
                    cur.putBit(false);         // isLogRow = 0
                    cur.putU64(ti, 16);        // txIdx = ti
                    cur.putBit(ti == 0);       // isFirstTx
                    cur.putU64(txType, 3);
                    cur.putU64(txGasLimit, 32);
                    cur.putU64(intrinsicGas, 32);
                    cur.putU64(rc.gas, 32);
                    cur.putU64(rc.spent, 32);
                    cur.putU64(refundCounter, 32);
                    cur.putU64(calldataFloor, 32);
                    cur.putU64(blobCount, 4);
                    cur.putU64(curCumGas, 32);
                    cur.putU64(targetPostCumGas, 32);
                    cur.putU64(q5, 32);
                    cur.putU64(r5, 3);

                    cur.putU256BE(sr.msgHash);
                    cur.putBit(((sr.vWordLow - 27) & 1u) != 0);
                    cur.putU256BE(sr.r);
                    cur.putU256BE(sr.s);
                    putAddr160(cur, sr.outAddr);

                    cur.putU256BE(ordKeyBE);
                    cur.putU256BE(rawTxVal);
                    cur.putU256BE(rcptVal);

                    // `prevBloom` (2048 bits in raw byte order matching `BlockAnchor` `bHdr[192..447]`!),
                    // `txBloom` = 0 on `isLogRow = 0`, `entryHash` = 0:
                    cur.putBytesRaw(curBloom.data(), 256);
                    cur.putBytesRaw(array<u8, 256>{}.data(), 256);
                    putKeccakDigest256(cur, Digest{});
                    require(cur.bitPos == vk.tables[15].hintCount, "tx_receipt_bloom (tx) hintCount");
                }
                curCumGas = targetPostCumGas;

                // 2. Emit `isLogRow = 1` rows for each bloom entry of `ti` (`txIdx = ti + 1` == `txEpoch`!):
                for (const Digest &eh : logEntriesPerTx[ti]) {
                    array<u8, 256> singleBloom{};
                    setGethBloom3(singleBloom, eh);
                    if (faultMode == "S16_forged_receipt_bloom")
                        singleBloom.fill(0); // fails `zAssertZeroWhen enLog (¬cands[0])`!

                    HintCursor cur{bufs[15].appendRow(), vk.tables[15].ties};
                    cur.putBit(true);          // isActive
                    cur.putBit(true);          // isLogRow = 1
                    cur.putU64(ti + 1, 16);    // txIdx = ti + 1 (matches `txId = 1 + ti`!)
                    cur.putBit(false);
                    cur.putU64(0, 3);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 4);
                    cur.putU64(curCumGas, 32);
                    cur.putU64(curCumGas, 32);
                    cur.putU64(0, 32);
                    cur.putU64(0, 3);

                    cur.putU256BE(Digest{});
                    cur.putBit(false);
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});
                    putAddr160(cur, Addr20{});
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});
                    cur.putU256BE(Digest{});

                    cur.putBytesRaw(curBloom.data(), 256);
                    cur.putBytesRaw(singleBloom.data(), 256);
                    putKeccakDigest256(cur, eh);
                    require(cur.bitPos == vk.tables[15].hintCount, "tx_receipt_bloom (log) hintCount");

                    for (int b = 0; b < 256; b++)
                        curBloom[b] |= singleBloom[b];
                }
            }
            require(curCumGas == headerGasUsed, "final cumulative gas mismatch against headerGasUsed");
            require(memcmp(curBloom.data(), blockHdrMsg.bytes.data() + 192, 256) == 0,
                    "reconstructed 2048-bit logsBloom mismatch against authenticated block header!");
        }

        // --------------------------------------------------------------------
        // 15. Emit `BlockAnchor` (Table 0) + Remaining Crypto Tables
        //     (`keccak_round8`, `keccak_sponge`, `mul256_poly`, `secp_mod_poly`,
        //      `sha256_block`, `bls_mul384_kzg`)!
        // --------------------------------------------------------------------
        {
            u32 pSid = sponge.requestHash(parentHdrMsg.bytes, true, nullptr);
            u32 bSid = sponge.requestHash(blockHdrMsg.bytes, true, nullptr);
            require(parentHdrMsg.bytes.size() <= 688 && blockHdrMsg.bytes.size() <= 688,
                    "header RLP exceeded 688 bytes");

            // Check if any `0x40 BLOCKHASH` lookups occurred (`blockhashUseCount`):
            vector<std::pair<u64, u32>> usedBh(blockhashUseCount.begin(), blockhashUseCount.end());

            // Row 0 of `block_anchor` (instance 0 has `pub` = 96B `(cfgDigest, parentHash, blockHash)` -> `isAnchorActive = 1`!):
            {
                HintCursor cur{bufs[0].appendRow(), vk.tables[0].ties};
                cur.putU64(pSid, 32);
                cur.putU64(parentHdrMsg.bytes.size(), 16);
                cur.putU64(bSid, 32);
                cur.putU64(blockHdrMsg.bytes.size(), 16);
                cur.putU64(nTxs, 16);
                cur.putU64(headerGasUsed, 32);
                cur.putU64(headerGasLimit, 32);
                putKeccakDigest256(cur, wdTrieRoot);

                array<u8, 688> pPad{}, bPad{};
                memcpy(pPad.data(), parentHdrMsg.bytes.data(), parentHdrMsg.bytes.size());
                memcpy(bPad.data(), blockHdrMsg.bytes.data(), blockHdrMsg.bytes.size());
                cur.putBytesRaw(pPad.data(), 688);
                cur.putBytesRaw(bPad.data(), 688);

                // Open ordered tries whenever they are non-empty (or even when empty if walked; here we walked
                // `txTrieRoot` & `rcptTrieRoot` when `nTxs > 0`, and `wdTrieRoot` when `!wdList.empty()`!):
                cur.putBit(nTxs > 0);
                cur.putBit(nTxs > 0);
                cur.putBit(!wdList.empty());

                if (!usedBh.empty()) {
                    u64 bn = usedBh[0].first;
                    cur.putBit(true);
                    cur.putU64(bn, 64);
                    cur.putU256BE(ancestorMap.at(bn));
                    cur.putU64(usedBh[0].second, 24);
                } else {
                    cur.putBit(false);
                    cur.putU64(0, 64);
                    cur.putU256BE(Digest{});
                    cur.putU64(0, 24);
                }
                require(cur.bitPos == vk.tables[0].hintCount, "block_anchor row 0 hintCount mismatch");
            }

            // Additional `block_anchor` rows (`1 .. usedBh.size()-1`, where `pub = 0 -> isAnchorActive = 0`,
            // serving `blockhashWindow` lookups!):
            for (size_t bi = 1; bi < usedBh.size(); bi++) {
                u64 bn = usedBh[bi].first;
                HintCursor cur{bufs[0].appendRow(), vk.tables[0].ties};
                cur.putU64(0, 32);
                cur.putU64(0, 16);
                cur.putU64(0, 32);
                cur.putU64(0, 16);
                cur.putU64(0, 16);
                cur.putU64(0, 32);
                cur.putU64(0, 32);
                putKeccakDigest256(cur, Digest{});
                cur.putBytesRaw(array<u8, 688>{}.data(), 688);
                cur.putBytesRaw(array<u8, 688>{}.data(), 688);
                cur.putBit(false);
                cur.putBit(false);
                cur.putBit(false);
                cur.putBit(true);
                cur.putU64(bn, 64);
                cur.putU256BE(ancestorMap.at(bn));
                cur.putU64(usedBh[bi].second, 24);
                require(cur.bitPos == vk.tables[0].hintCount, "block_anchor extra bh hintCount");
            }
        }

        // Emit `keccak_round8` (2), `keccak_sponge` (3), `mul256_poly` (11), `secp_mod_poly` (12),
        // `sha256_block` (16), and `bls_mul384_kzg` (18)!
        parChecked(4, [&](int group) {
            switch (group) {
                case 0: sponge.emitTables(vk, bufs[2], bufs[3]); break;
                case 1: mulSecp.emitTables(vk, bufs[11], bufs[12]); break;
                case 2: sha256.emitTable(vk, bufs[16]); break;
                case 3: blsKzg.emitTable(vk, bufs[18]); break;
            }
        });
    }
};

} // namespace zkevm
