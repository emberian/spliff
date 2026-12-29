#pragma once
#include "cone_ir.hpp"
#include <gmpxx.h>
#include <unordered_map>

namespace zkevm {

// ============================================================================
// Prover-Side Untrusted Cryptographic Witness Generators:
//   1. Keccak-f[1600] 8-round triples & Rate-136 Sponge (`SpongeRegistry`)
//   2. SHA-256 64-round compression (`Sha256Registry`)
//   3. GMP `Mul256` (30 x 21-bit carries), `SecpModulus` (31 x 10-bit carries),
//      and `secp256k1` ECDSA recovery + non-residue witness
//   4. Self-contained GMP `BLS12-381` Optimal Ate 2-Pairing for `0x0a` KZG
//      (emitting every `Mul384` 46 x 22-bit biased carry row, zero `blst` download!)
// ============================================================================

inline constexpr u64 KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

inline constexpr int KECCAK_ROT[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                                       25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};

inline void keccakPermuteRange(array<u64, 25> &a, int rBeg, int rEnd) {
    for (int r = rBeg; r < rEnd; r++) {
        u64 c[5];
        for (int x = 0; x < 5; x++)
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        u64 b[25];
        for (int x = 0; x < 5; x++) {
            u64 d = c[(x + 4) % 5] ^ std::rotl(c[(x + 1) % 5], 1);
            for (int y = 0; y < 5; y++) {
                int i = x + 5 * y;
                int dst = y + 5 * ((2 * x + 3 * y) % 5);
                b[dst] = std::rotl(a[i] ^ d, KECCAK_ROT[i]);
            }
        }
        for (int y = 0; y < 5; y++) {
            int base = 5 * y;
            for (int x = 0; x < 5; x++)
                a[base + x] = b[base + x] ^ ((~b[base + (x + 1) % 5]) & b[base + (x + 2) % 5]);
        }
        a[0] ^= KECCAK_RC[r];
    }
}

inline Digest keccak256Raw(const void *data, size_t len) {
    array<u64, 25> st{};
    u8 *p = reinterpret_cast<u8 *>(st.data());
    const u8 *src = static_cast<const u8 *>(data);
    size_t pos = 0;
    for (;;) {
        size_t take = std::min<size_t>(136, len - pos);
        for (size_t j = 0; j < take; j++)
            p[j] ^= src[pos + j];
        if (take < 136) {
            p[take] ^= 0x01;
            p[135] ^= 0x80;
            keccakPermuteRange(st, 0, 24);
            break;
        }
        keccakPermuteRange(st, 0, 24);
        pos += 136;
    }
    Digest out{};
    memcpy(out.data(), p, 32);
    return out;
}

struct SpongeRegistry {
    struct PermRecord {
        u32 permId;
        array<u64, 25> st0, st8, st16, st24;
    };
    struct BlockRecord {
        bool streamedOnBus;
        u32 hashId;
        u32 permId;
        u32 blockIdx;
        u32 byteOffset;
        bool isFirst;
        bool isLast;
        u8 validBytes;
        array<u64, 25> prevState;
        array<u64, 25> permOut;
        array<u8, 136> msgBytes{};
    };
    struct CallRecord {
        u32 hashId;
        bool streamedOnBus;
        Digest digest;
        u32 byteLen;
        u32 lookupMult = 0;
        size_t lastBlockIdx = 0;
    };

    vector<PermRecord> perms;
    vector<BlockRecord> blocks;
    vector<CallRecord> calls;
    std::map<vector<u8>, u32> unstreamedDedup; // msg -> callIdx (for streamedOnBus == false)

    u32 requestHash(std::span<const u8> msg, bool streamedOnBus, Digest *outDigest = nullptr) {
        if (!streamedOnBus) {
            vector<u8> key(msg.begin(), msg.end());
            auto it = unstreamedDedup.find(key);
            if (it != unstreamedDedup.end()) {
                auto &cr = calls[it->second];
                cr.lookupMult++;
                if (outDigest)
                    *outDigest = cr.digest;
                return cr.hashId;
            }
        }

        u32 hashId = u32(calls.size() + 1);
        array<u64, 25> st{};
        size_t pos = 0;
        u32 blkIdx = 0;
        size_t lastBlkRecIdx = 0;

        for (;;) {
            size_t take = std::min<size_t>(136, msg.size() - pos);
            bool isFirst = (blkIdx == 0);
            bool isLast = (take < 136);

            BlockRecord br{};
            br.streamedOnBus = streamedOnBus;
            br.hashId = hashId;
            br.permId = u32(perms.size() + 1);
            br.blockIdx = blkIdx;
            br.byteOffset = blkIdx * 136;
            br.isFirst = isFirst;
            br.isLast = isLast;
            br.validBytes = u8(take);
            br.prevState = st;
            if (take > 0)
                memcpy(br.msgBytes.data(), msg.data() + pos, take);

            u8 *p = reinterpret_cast<u8 *>(st.data());
            for (size_t j = 0; j < take; j++)
                p[j] ^= msg[pos + j];
            if (isLast) {
                p[take] ^= 0x01;
                p[135] ^= 0x80;
            }

            PermRecord pr{};
            pr.permId = br.permId;
            pr.st0 = st;
            keccakPermuteRange(st, 0, 8);
            pr.st8 = st;
            keccakPermuteRange(st, 8, 16);
            pr.st16 = st;
            keccakPermuteRange(st, 16, 24);
            pr.st24 = st;
            perms.push_back(pr);

            br.permOut = st;
            lastBlkRecIdx = blocks.size();
            blocks.push_back(br);

            if (isLast)
                break;
            pos += 136;
            blkIdx++;
        }

        Digest d{};
        memcpy(d.data(), st.data(), 32);
        CallRecord cr{hashId, streamedOnBus, d, u32(msg.size()), 1, lastBlkRecIdx};
        u32 callIdx = u32(calls.size());
        calls.push_back(cr);
        if (!streamedOnBus)
            unstreamedDedup.emplace(vector<u8>(msg.begin(), msg.end()), callIdx);
        if (outDigest)
            *outDigest = d;
        return hashId;
    }

    void emitTables(const OsakaVk &vk, TableRowBuffer &round8Buf, TableRowBuffer &spongeBuf) const {
        round8Buf.init(vk.tables[2].hintCount);
        round8Buf.fillRows(3 * perms.size(), [&](size_t idx, u64 *row) {
            const auto &pr = perms[idx / 3];
            const array<u64, 25> *stages[3] = {&pr.st0, &pr.st8, &pr.st16};
            const int stg = int(idx % 3);
            HintCursor cur{row, vk.tables[2].ties};
            cur.putBit(true);
            cur.putU64(u64(stg), 2);
            cur.putU64(pr.permId, 32);
            for (int i = 0; i < 25; i++)
                cur.putU64((*stages[stg])[i], 64);
            require(cur.bitPos == vk.tables[2].hintCount, "keccak_round8 hintCount mismatch");
        });

        vector<u32> blockMult(blocks.size(), 0);
        for (const auto &cr : calls)
            blockMult[cr.lastBlockIdx] = cr.lookupMult;

        spongeBuf.init(vk.tables[3].hintCount);
        spongeBuf.fillRows(blocks.size(), [&](size_t idx, u64 *row) {
            const auto &br = blocks[idx];
            HintCursor cur{row, vk.tables[3].ties};
            cur.putBit(true);
            cur.putBit(br.streamedOnBus);
            cur.putU64(br.hashId, 32);
            cur.putU64(br.permId, 32);
            cur.putU64(br.blockIdx, 24);
            cur.putU64(br.byteOffset, 32);
            cur.putBit(br.isFirst);
            cur.putBit(br.isLast);
            cur.putU64(br.validBytes, 8);
            for (int i = 0; i < 25; i++)
                cur.putU64(br.prevState[i], 64);
            for (int i = 0; i < 25; i++)
                cur.putU64(br.permOut[i], 64);
            for (int j = 0; j < 136; j++)
                cur.putU64(br.msgBytes[j], 8);
            cur.putU64(blockMult[idx], 24);
            require(cur.bitPos == vk.tables[3].hintCount, "keccak_sponge hintCount mismatch");
        });
    }
};

// ============================================================================
// 2. SHA-256 Compression Registry (`sha256_block`, Table 16)
// ============================================================================
inline constexpr u32 SHA256_IV[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
inline constexpr u32 SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffaU, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline array<u32, 8> sha256Compress(const array<u32, 8> &iv, const array<u32, 16> &blk) {
    u32 w[64];
    for (int i = 0; i < 16; i++)
        w[i] = blk[i];
    for (int i = 16; i < 64; i++) {
        u32 s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        u32 s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u32 a = iv[0], b = iv[1], c = iv[2], d = iv[3], e = iv[4], f = iv[5], g = iv[6], h = iv[7];
    for (int i = 0; i < 64; i++) {
        u32 S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        u32 ch = (e & f) ^ ((~e) & g);
        u32 t1 = h + S1 + ch + SHA256_K[i] + w[i];
        u32 S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    return {a + iv[0], b + iv[1], c + iv[2], d + iv[3], e + iv[4], f + iv[5], g + iv[6], h + iv[7]};
}

struct Sha256Registry {
    struct BlockRec {
        u32 shaId;
        u32 blockIdx;
        array<u32, 8> iv;
        array<u32, 16> w;
        array<u32, 8> out;
        u32 mult = 1;
    };
    vector<BlockRec> blocks;
    u32 nextShaId = 1;

    u32 hashBytes(std::span<const u8> msg, Digest *outDigest = nullptr,
                  vector<BlockRec> *outRecs = nullptr) {
        u32 sid = nextShaId++;
        u64 bitLen = u64(msg.size()) * 8ULL;
        vector<u8> padded(msg.begin(), msg.end());
        padded.push_back(0x80);
        while ((padded.size() % 64) != 56)
            padded.push_back(0x00);
        for (int i = 7; i >= 0; i--)
            padded.push_back(u8((bitLen >> (8 * i)) & 0xff));

        array<u32, 8> curIv;
        std::copy_n(SHA256_IV, 8, curIv.begin());
        u32 bIdx = 0;
        for (size_t off = 0; off < padded.size(); off += 64) {
            array<u32, 16> w{};
            for (int i = 0; i < 16; i++) {
                const u8 *p = padded.data() + off + i * 4;
                w[i] = (u32(p[0]) << 24) | (u32(p[1]) << 16) | (u32(p[2]) << 8) | u32(p[3]);
            }
            auto out = sha256Compress(curIv, w);
            BlockRec rec{sid, bIdx++, curIv, w, out, 1};
            blocks.push_back(rec);
            if (outRecs)
                outRecs->push_back(rec);
            curIv = out;
        }
        if (outDigest) {
            for (int i = 0; i < 8; i++) {
                (*outDigest)[i * 4 + 0] = u8(curIv[i] >> 24);
                (*outDigest)[i * 4 + 1] = u8(curIv[i] >> 16);
                (*outDigest)[i * 4 + 2] = u8(curIv[i] >> 8);
                (*outDigest)[i * 4 + 3] = u8(curIv[i]);
            }
        }
        return sid;
    }

    void emitTable(const OsakaVk &vk, TableRowBuffer &shaBuf) const {
        shaBuf.init(vk.tables[16].hintCount);
        shaBuf.fillRows(blocks.size(), [&](size_t idx, u64 *row) {
            const auto &br = blocks[idx];
            HintCursor cur{row, vk.tables[16].ties};
            cur.putBit(true);
            cur.putU64(br.shaId, 32);
            cur.putU64(br.blockIdx, 24);
            for (int i = 0; i < 8; i++)
                cur.putU64(br.iv[i], 32);
            for (int i = 0; i < 16; i++)
                cur.putU64(br.w[i], 32);
            cur.putU64(br.mult, 24);
            require(cur.bitPos == vk.tables[16].hintCount, "sha256_block hintCount mismatch");
        });
    }
};

// ============================================================================
// 3. GMP `Mul256` + `SecpModulus` Carry Registries & `BLS12-381` Optimal Ate KZG
// ============================================================================
using Mpz = mpz_class;

inline Mpz mpzFromBE(const u8 *p, size_t n) {
    Mpz r;
    mpz_import(r.get_mpz_t(), n, 1, 1, 0, 0, p);
    return r;
}

inline Digest mpzToBE32(const Mpz &x) {
    Digest d{};
    require(x >= 0 && mpz_sizeinbase(x.get_mpz_t(), 2) <= 256, "mpzToBE32 range");
    size_t cnt = (mpz_sizeinbase(x.get_mpz_t(), 2) + 7) / 8;
    if (cnt > 0 && x > 0) {
        u8 tmp[32]{};
        size_t written = 0;
        mpz_export(tmp, &written, 1, 1, 0, 0, x.get_mpz_t());
        memcpy(d.data() + (32 - written), tmp, written);
    }
    return d;
}

inline void putMpzBitsLE(HintCursor &cur, const Mpz &x, int nBits) {
    static_assert(GMP_NUMB_BITS == 64);
    if (mpz_sgn(x.get_mpz_t()) < 0) {
        for (int i = 0; i < nBits; i++)
            cur.putBit(mpz_tstbit(x.get_mpz_t(), i) != 0);
        return;
    }
    for (int i = 0; i < nBits; i += 64)
        cur.putU64(mpz_getlimbn(x.get_mpz_t(), i / 64), std::min(64, nBits - i));
}

struct Mul256AndSecpRegistry {
    struct MulKey {
        Digest a, b;
        bool operator<(const MulKey &o) const { return a != o.a ? a < o.a : b < o.b; }
    };
    struct MulEntry {
        Mpz a, b, lo, hi;
        array<u32, 31> carries{};
        u32 mult = 0;
    };
    struct SecpKey {
        Digest q, dLo, dHi;
        bool operator<(const SecpKey &o) const {
            if (q != o.q)
                return q < o.q;
            return dLo != o.dLo ? dLo < o.dLo : dHi < o.dHi;
        }
    };
    struct SecpEntry {
        Mpz q, dLo, dHi;
        array<u32, 31> carries{};
        u32 mult = 0;
    };

    std::map<MulKey, size_t> mulDedup;
    vector<MulEntry> mulEntries;
    std::map<SecpKey, size_t> secpDedup;
    vector<SecpEntry> secpEntries;

    std::pair<Mpz, Mpz> requestMul256(const Mpz &a, const Mpz &b) {
        MulKey key{mpzToBE32(a), mpzToBE32(b)};
        auto it = mulDedup.find(key);
        if (it != mulDedup.end()) {
            auto &e = mulEntries[it->second];
            e.mult++;
            return {e.lo, e.hi};
        }
        Mpz prod = a * b;
        Mpz mask256 = (Mpz(1) << 256) - 1;
        Mpz lo = prod & mask256;
        Mpz hi = prod >> 256;

        u16 al[16]{}, bl[16]{}, cl[32]{};
        for (int i = 0; i < 16; i++) {
            al[i] = u16(Mpz((a >> (16 * i)) & 0xffff).get_ui());
            bl[i] = u16(Mpz((b >> (16 * i)) & 0xffff).get_ui());
        }
        for (int i = 0; i < 32; i++)
            cl[i] = u16(Mpz((prod >> (16 * i)) & 0xffff).get_ui());

        MulEntry ent{a, b, lo, hi, {}, 1};
        u32 kappa = 0;
        for (int k = 0; k < 32; k++) {
            u64 dk = kappa;
            int iMin = std::max(0, k - 15), iMax = std::min(15, k);
            for (int i = iMin; i <= iMax; i++)
                dk += u64(al[i]) * u64(bl[k - i]);
            require((dk & 0xffffu) == cl[k], "Mul256 limb carry mismatch");
            u32 nextK = u32(dk >> 16);
            if (k < 31) {
                require(nextK < (1u << 21), "Mul256 21-bit carry overflow");
                ent.carries[k] = nextK;
                kappa = nextK;
            } else {
                require(nextK == 0, "Mul256 top carry nonzero");
            }
        }
        mulDedup.emplace(key, mulEntries.size());
        mulEntries.push_back(ent);
        return {lo, hi};
    }

    // Request `SecpModulus`: `D + Q * (2^32 + 977) = Q << 256` (`D = Q * P_secp`, where `P_secp = 2^256 - 2^32 - 977`)!
    void requestSecpMod(const Mpz &q) {
        static const Mpz P_SECP("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16);
        Mpz d = q * P_SECP;
        Mpz mask256 = (Mpz(1) << 256) - 1;
        Mpz dLo = d & mask256, dHi = d >> 256;
        SecpKey key{mpzToBE32(q), mpzToBE32(dLo), mpzToBE32(dHi)};
        auto it = secpDedup.find(key);
        if (it != secpDedup.end()) {
            secpEntries[it->second].mult++;
            return;
        }
        u16 ql[16]{}, dl[32]{};
        for (int i = 0; i < 16; i++)
            ql[i] = u16(Mpz((q >> (16 * i)) & 0xffff).get_ui());
        for (int i = 0; i < 32; i++)
            dl[i] = u16(Mpz((d >> (16 * i)) & 0xffff).get_ui());

        SecpEntry ent{q, dLo, dHi, {}, 1};
        u32 kappa = 0;
        for (int k = 0; k < 32; k++) {
            u32 qk = k < 16 ? ql[k] : 0;
            u32 qk2 = (k >= 2 && k - 2 < 16) ? ql[k - 2] : 0;
            u32 cLimb = k >= 16 ? ql[k - 16] : 0;
            u32 sum = u32(dl[k]) + 977u * qk + qk2 + kappa;
            require((sum & 0xffffu) == cLimb, "SecpModulus limb mismatch");
            u32 nextK = sum >> 16;
            if (k < 31) {
                require(nextK < (1u << 10), "SecpModulus 10-bit carry overflow");
                ent.carries[k] = nextK;
                kappa = nextK;
            } else {
                require(nextK == 0, "SecpModulus top carry nonzero");
            }
        }
        secpDedup.emplace(key, secpEntries.size());
        secpEntries.push_back(ent);
    }

    void emitTables(const OsakaVk &vk, TableRowBuffer &mulBuf, TableRowBuffer &secpBuf) const {
        mulBuf.init(vk.tables[11].hintCount);
        mulBuf.fillRows(mulEntries.size(), [&](size_t idx, u64 *row) {
            const auto &e = mulEntries[idx];
            HintCursor cur{row, vk.tables[11].ties};
            cur.putBit(true);
            putMpzBitsLE(cur, e.a, 256);
            putMpzBitsLE(cur, e.b, 256);
            putMpzBitsLE(cur, e.lo, 256);
            putMpzBitsLE(cur, e.hi, 256);
            for (int k = 0; k < 31; k++)
                cur.putU64(e.carries[k], 21);
            cur.putU64(e.mult, 24);
            require(cur.bitPos == vk.tables[11].hintCount, "mul256_poly hintCount mismatch");
        });

        secpBuf.init(vk.tables[12].hintCount);
        secpBuf.fillRows(secpEntries.size(), [&](size_t idx, u64 *row) {
            const auto &e = secpEntries[idx];
            HintCursor cur{row, vk.tables[12].ties};
            cur.putBit(true);
            putMpzBitsLE(cur, e.q, 256);
            putMpzBitsLE(cur, e.dLo, 256);
            putMpzBitsLE(cur, e.dHi, 256);
            for (int k = 0; k < 31; k++)
                cur.putU64(e.carries[k], 10);
            cur.putU64(e.mult, 24);
            require(cur.bitPos == vk.tables[12].hintCount, "secp_mod_poly hintCount mismatch");
        });
    }
};

// ============================================================================
// 4. Pure Self-Contained GMP BLS12-381 Optimal Ate 2-Pairing for `0x0a` KZG
// ============================================================================
struct BlsKzgTracer {
    struct Mul384Row {
        Mpz a, b, q, r;
        array<u32, 46> biasedCarries{};
        bool isKzgHead = false;
        Mpz verHash, zScalar, yScalar, comm384, proof384, shaOut256;
        Mpz finalC0 = 1, finalRest = 0;
        u32 shaId = 0;
        bool pairingOne = true;
        u32 kzgMult = 0;
    };
    vector<Mul384Row> rows;

    static const Mpz &pBls() {
        static const Mpz p("1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab", 16);
        return p;
    }
    static const Mpz &rBls() {
        static const Mpz r("73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001", 16);
        return r;
    }

    Mpz recordMul384(const Mpz &a, const Mpz &b) {
        Mpz prod = a * b, q, r;
        mpz_fdiv_qr(q.get_mpz_t(), r.get_mpz_t(), prod.get_mpz_t(), pBls().get_mpz_t());

        i64 al[24]{}, bl[24]{}, ql[24]{}, rl[24]{};
        for (int i = 0; i < 24; i++) {
            al[i] = i64(Mpz((a >> (16 * i)) & 0xffff).get_ui());
            bl[i] = i64(Mpz((b >> (16 * i)) & 0xffff).get_ui());
            ql[i] = i64(Mpz((q >> (16 * i)) & 0xffff).get_ui());
            rl[i] = i64(Mpz((r >> (16 * i)) & 0xffff).get_ui());
        }
        i64 d[47]{};
        for (int i = 0; i < 24; i++) {
            d[i] -= rl[i];
            for (int j = 0; j < 24; j++)
                d[i + j] += al[i] * bl[j] - ql[i] * i64(BLS381_P_LIMBS16[j]);
        }
        Mul384Row row{};
        row.a = a;
        row.b = b;
        row.q = q;
        row.r = r;
        constexpr i64 BIAS = 1 << 21;
        i64 prev = 0;
        for (int k = 0; k < 46; k++) {
            i64 n = d[k] + prev;
            require(n % 65536 == 0, "Mul384 non-integral carry");
            prev = n / 65536;
            require(prev >= -BIAS && prev < BIAS, "Mul384 carry bound");
            row.biasedCarries[k] = u32(prev + BIAS);
        }
        require(d[46] + prev == 0, "Mul384 terminal carry");
        rows.push_back(std::move(row));
        return r;
    }

    struct FpBls {
        Mpz v = 0;
        BlsKzgTracer *tr = nullptr;
        FpBls operator+(const FpBls &y) const {
            Mpz s = v + y.v;
            if (s >= pBls())
                s -= pBls();
            return {s, tr ? tr : y.tr};
        }
        FpBls operator-(const FpBls &y) const {
            Mpz s = v - y.v;
            if (s < 0)
                s += pBls();
            return {s, tr ? tr : y.tr};
        }
        FpBls operator-() const { return {v == 0 ? Mpz(0) : Mpz(pBls() - v), tr}; }
        FpBls operator*(const FpBls &y) const {
            BlsKzgTracer *t = tr ? tr : y.tr;
            if (t)
                return {t->recordMul384(v, y.v), t};
            return {Mpz((v * y.v) % pBls()), nullptr};
        }
        FpBls inv() const {
            Mpz r;
            require(mpz_invert(r.get_mpz_t(), v.get_mpz_t(), pBls().get_mpz_t()) != 0, "BLS Fp inv");
            FpBls res{r, tr};
            require(((*this) * res).v == 1, "BLS Fp inv verify");
            return res;
        }
        bool operator==(const FpBls &o) const { return v == o.v; }
    };

    struct Fp2Bls {
        FpBls a, b;
        Fp2Bls operator+(const Fp2Bls &y) const { return {a + y.a, b + y.b}; }
        Fp2Bls operator-(const Fp2Bls &y) const { return {a - y.a, b - y.b}; }
        Fp2Bls operator-() const { return {-a, -b}; }
        Fp2Bls conj() const { return {a, -b}; }
        Fp2Bls xi() const { return {a - b, a + b}; }
        Fp2Bls operator*(const FpBls &s) const { return {a * s, b * s}; }
        Fp2Bls operator*(const Fp2Bls &y) const {
            FpBls ac = a * y.a, bd = b * y.b;
            return {ac - bd, (a + b) * (y.a + y.b) - ac - bd};
        }
        Fp2Bls sq() const { return {(a + b) * (a - b), (a + a) * b}; }
        Fp2Bls inv() const {
            FpBls normInv = (a * a + b * b).inv();
            return {a * normInv, (-b) * normInv};
        }
        bool operator==(const Fp2Bls &o) const { return a == o.a && b == o.b; }
    };

    struct Fp6Bls {
        Fp2Bls a, b, c;
        Fp6Bls operator+(const Fp6Bls &y) const { return {a + y.a, b + y.b, c + y.c}; }
        Fp6Bls operator-(const Fp6Bls &y) const { return {a - y.a, b - y.b, c - y.c}; }
        Fp6Bls operator-() const { return {-a, -b, -c}; }
        Fp6Bls timesV() const { return {c.xi(), a, b}; }
        Fp6Bls operator*(const Fp6Bls &y) const {
            Fp2Bls d = a * y.a, e = b * y.b, f = c * y.c;
            return {d + ((b + c) * (y.b + y.c) - e - f).xi(),
                    (a + b) * (y.a + y.b) - d - e + f.xi(),
                    (a + c) * (y.a + y.c) - d - f + e};
        }
        Fp6Bls inv() const {
            Fp2Bls A = a.sq() - (b * c).xi();
            Fp2Bls B = c.sq().xi() - a * b;
            Fp2Bls C = b.sq() - a * c;
            Fp2Bls normInv = (a * A + (c * B + b * C).xi()).inv();
            return {A * normInv, B * normInv, C * normInv};
        }
        bool operator==(const Fp6Bls &o) const { return a == o.a && b == o.b && c == o.c; }
    };

    struct Fp12Bls {
        Fp6Bls a, b;
        static Fp12Bls unit(BlsKzgTracer *t) {
            FpBls z{0, t}, o{1, t};
            return {{{o, z}, {z, z}, {z, z}}, {{z, z}, {z, z}, {z, z}}};
        }
        Fp12Bls operator*(const Fp12Bls &y) const {
            Fp6Bls ac = a * y.a, bd = b * y.b;
            return {ac + bd.timesV(), (a + b) * (y.a + y.b) - ac - bd};
        }
        Fp12Bls sq() const {
            Fp6Bls u = a * b;
            return {(a + b) * (a + b.timesV()) - u - u.timesV(), u + u};
        }
        Fp12Bls conj() const { return {a, -b}; }
        Fp12Bls inv() const {
            // Compute witness un-traced, then verify `(*this) * inv == 1` in-trace (`1` Fp12 mul)!
            BlsKzgTracer *t = a.a.a.tr;
            auto strip6 = [](Fp6Bls x) {
                x.a.a.tr = x.a.b.tr = x.b.a.tr = x.b.b.tr = x.c.a.tr = x.c.b.tr = nullptr;
                return x;
            };
            Fp6Bls ua = strip6(a), ub = strip6(b);
            Fp6Bls normInv = (ua * ua - (ub * ub).timesV()).inv();
            Fp6Bls ra = ua * normInv, rb = (-ub) * normInv;
            auto attach6 = [t](Fp6Bls x) {
                x.a.a.tr = x.a.b.tr = x.b.a.tr = x.b.b.tr = x.c.a.tr = x.c.b.tr = t;
                return x;
            };
            Fp12Bls res{attach6(ra), attach6(rb)};
            require((*this) * res == unit(t), "BLS Fp12 inverse witness check");
            return res;
        }
        Fp12Bls frobenius(int times) const {
            BlsKzgTracer *t = a.a.a.tr;
            static const array<std::pair<Mpz, Mpz>, 6> F_CONST = [] {
                Fp2Bls z{{1, nullptr}, {0, nullptr}}, base{{1, nullptr}, {1, nullptr}};
                for (Mpz k = (pBls() - 1) / 6; k > 0; k >>= 1) {
                    if (mpz_odd_p(k.get_mpz_t()))
                        z = z * base;
                    base = base.sq();
                }
                array<std::pair<Mpz, Mpz>, 6> out;
                Fp2Bls cur{{1, nullptr}, {0, nullptr}};
                for (int i = 0; i < 6; i++) {
                    out[i] = {cur.a.v, cur.b.v};
                    cur = cur * z;
                }
                return out;
            }();
            auto fc = [&](int idx) -> Fp2Bls {
                return {{F_CONST[idx].first, t}, {F_CONST[idx].second, t}};
            };
            Fp12Bls v = *this;
            while (times--) {
                v = {{v.a.a.conj(), v.a.b.conj() * fc(2), v.a.c.conj() * fc(4)},
                     {v.b.a.conj() * fc(1), v.b.b.conj() * fc(3), v.b.c.conj() * fc(5)}};
            }
            return v;
        }
        Fp12Bls raiseZ(bool half = false) const {
            u64 k = 0xd201000000010000ULL >> half;
            Fp12Bls z = *this;
            for (int i = 62 - half; i >= 0; i--) {
                z = z.sq();
                if ((k >> i) & 1)
                    z = z * (*this);
            }
            return z.conj();
        }
        Fp12Bls finalExp() const {
            Fp12Bls t = conj() * inv();
            t = t * t.frobenius(2);
            auto y0 = t.sq(), y1 = y0.raiseZ(), y2 = y1.raiseZ(true);
            y1 = (y1 * t.conj()).conj() * y2;
            y2 = y1.raiseZ();
            auto y3 = y2.raiseZ() * y1.conj();
            y1 = y1.frobenius(3) * y2.frobenius(2);
            y2 = y3.raiseZ() * y0 * t;
            return (y1 * y2) * y3.frobenius(1);
        }
        bool operator==(const Fp12Bls &o) const { return a == o.a && b == o.b; }
    };

    struct G1Pt {
        FpBls x, y;
        bool inf = true;
        G1Pt add(const G1Pt &b) const {
            if (inf)
                return b;
            if (b.inf)
                return *this;
            if (x == b.x) {
                if ((y + b.y).v == 0)
                    return {x, y, true};
                FpBls xx = x * x;
                FpBls s = (xx + xx + xx) * (y + y).inv();
                FpBls rx = s * s - x - b.x;
                return {rx, s * (x - rx) - y, false};
            }
            FpBls s = (b.y - y) * (b.x - x).inv();
            FpBls rx = s * s - x - b.x;
            return {rx, s * (x - rx) - y, false};
        }
        G1Pt mulScalar(Mpz k) const {
            G1Pt acc{x, y, true}, base = *this;
            while (k > 0) {
                if (mpz_odd_p(k.get_mpz_t()))
                    acc = acc.add(base);
                k >>= 1;
                if (k > 0)
                    base = base.add(base);
            }
            return acc;
        }
    };

    struct G2Pt {
        Fp2Bls x, y;
        bool inf = true;
        G2Pt add(const G2Pt &b) const {
            if (inf)
                return b;
            if (b.inf)
                return *this;
            if (x == b.x) {
                if ((y + b.y).a.v == 0 && (y + b.y).b.v == 0)
                    return {x, y, true};
                Fp2Bls xx = x.sq();
                Fp2Bls s = (xx + xx + xx) * (y + y).inv();
                Fp2Bls rx = s.sq() - x - b.x;
                return {rx, s * (x - rx) - y, false};
            }
            Fp2Bls s = (b.y - y) * (b.x - x).inv();
            Fp2Bls rx = s.sq() - x - b.x;
            return {rx, s * (x - rx) - y, false};
        }
        G2Pt mulScalar(Mpz k) const {
            G2Pt acc{x, y, true}, base = *this;
            while (k > 0) {
                if (mpz_odd_p(k.get_mpz_t()))
                    acc = acc.add(base);
                k >>= 1;
                if (k > 0)
                    base = base.add(base);
            }
            return acc;
        }
    };

    struct MillerLine {
        Fp2Bls x, y, z, ox, oy;
        FpBls px, py;
        BlsKzgTracer *tr;
        MillerLine(const G2Pt &q, const G1Pt &g, BlsKzgTracer *t)
            : x(q.x), y(q.y), z{{1, t}, {0, t}}, ox(q.x), oy(q.y), px(g.x), py(g.y), tr(t) {
            px = -(px + px);
            py = py + py;
        }
        Fp12Bls evalLine(const Fp2Bls &a, const Fp2Bls &b, const Fp2Bls &c) const {
            Fp2Bls zr{{0, tr}, {0, tr}};
            return {{a, b * px, zr}, {zr, c * py, zr}};
        }
        Fp12Bls dbl() {
            auto a = x.sq(), b = y.sq(), zz = z.sq(), c = b.sq();
            auto d = (x + b).sq() - a - c;
            d = d + d;
            auto e = a + a + a, f = e.sq();
            auto l = (e + x).sq() - a - f - (b + b + b + b);
            x = f - d - d;
            z = (y + z).sq() - b - zz;
            auto c4 = c + c + c + c;
            y = (d - x) * e - c4 - c4;
            return evalLine(l, e * zz, z * zz);
        }
        Fp12Bls add() {
            auto zz = z.sq(), h = ox * zz - x, hh = h.sq(), i = hh + hh + hh + hh, j = h * i;
            auto r = oy * z * zz - y;
            r = r + r;
            auto v = x * i;
            x = r.sq() - j - v - v;
            auto jy = j * y;
            y = r * (v - x) - jy - jy;
            z = (z + h).sq() - zz - hh;
            auto l = r * ox - oy * z;
            return evalLine(l + l, r, z);
        }
    };

    G1Pt decompressG1(const u8 *b48) {
        u8 flags = b48[0] >> 5;
        require((flags & 4) != 0, "KZG G1 c_flag must be 1");
        u8 raw[48];
        memcpy(raw, b48, 48);
        raw[0] &= 0x1f;
        Mpz x = mpzFromBE(raw, 48);
        if (flags & 2) {
            require((flags & 1) == 0 && x == 0, "KZG G1 canonical infinity");
            return {{0, this}, {0, this}, true};
        }
        require(x < pBls(), "KZG G1 x < p");
        FpBls fx{x, this};
        FpBls rhs = fx * fx * fx + FpBls{4, this};
        Mpz exp = (pBls() + 1) / 4;
        Mpz yVal;
        mpz_powm(yVal.get_mpz_t(), rhs.v.get_mpz_t(), exp.get_mpz_t(), pBls().get_mpz_t());
        FpBls fy{yVal, this};
        require(fy * fy == rhs, "KZG G1 point not on curve");
        bool yLex = (fy.v * 2) > pBls();
        if (yLex != bool(flags & 1))
            fy = -fy;
        return {fx, fy, false};
    }

    // Trace complete `0x0a` KZG point evaluation (`192`-byte input) using Lean-emitted `vk.kzgG2Bytes`!
    void traceKzgCall(const OsakaVk &vk, Sha256Registry &shaReg, std::span<const u8> in192,
                      bool forceFakeY = false) {
        require(in192.size() == 192, "KZG input must be 192 bytes");
        Mpz verHash = mpzFromBE(in192.data(), 32);
        Mpz z = mpzFromBE(in192.data() + 32, 32);
        Mpz y = mpzFromBE(in192.data() + 64, 32);
        if (forceFakeY)
            y = (y + 1) % rBls();
        Mpz comm384 = mpzFromBE(in192.data() + 96, 48);
        Mpz proof384 = mpzFromBE(in192.data() + 144, 48);

        vector<Sha256Registry::BlockRec> shaRecs;
        Digest shaDig{};
        u32 sid = shaReg.hashBytes(in192.subspan(96, 48), &shaDig, &shaRecs);
        require(shaRecs.size() == 1, "SHA256(48B) must be 1 block");
        Mpz shaOutBits = 0;
        for (int i = 7; i >= 0; i--)
            shaOutBits = (shaOutBits << 32) | Mpz(shaRecs[0].out[i]);

        // Load G1, G2, [tau]_2 directly from Lean-emitted `vk.kzgG2Bytes` (10 x 48-byte big-endian coords):
        auto rd48 = [&](int idx) -> FpBls { return {mpzFromBE(vk.kzgG2Bytes.data() + idx * 48, 48), this}; };
        G1Pt g1Gen{rd48(0), rd48(1), false};
        G2Pt g2Gen{{rd48(2), rd48(3)}, {rd48(4), rd48(5)}, false};
        G2Pt tauG2{{rd48(6), rd48(7)}, {rd48(8), rd48(9)}, false};

        size_t headIdx = rows.size();
        G1Pt commPt = decompressG1(in192.data() + 96);
        G1Pt proofPt = decompressG1(in192.data() + 144);

        Mpz negY = (rBls() - (y % rBls())) % rBls();
        Mpz negZ = (rBls() - (z % rBls())) % rBls();
        G1Pt pMinusY = commPt.add(g1Gen.mulScalar(negY));
        G2Pt tauMinusZ = tauG2.add(g2Gen.mulScalar(negZ));

        // Pairing `e(proof, [tau]_2 - [z]_2) * e(-pMinusY, G2) == 1`!
        G1Pt negPMinusY = pMinusY;
        negPMinusY.y = -negPMinusY.y;

        Fp12Bls prod = Fp12Bls::unit(this);
        if (!proofPt.inf && !tauMinusZ.inf && !negPMinusY.inf) {
            MillerLine lA(tauMinusZ, proofPt, this), lB(g2Gen, negPMinusY, this);
            for (int i = 62; i >= 0; i--) {
                prod = prod.sq() * lA.dbl() * lB.dbl();
                if ((0xd201000000010000ULL >> i) & 1)
                    prod = prod * lA.add() * lB.add();
            }
            prod = prod.conj().finalExp();
        } else if (!proofPt.inf && !tauMinusZ.inf) {
            MillerLine lA(tauMinusZ, proofPt, this);
            for (int i = 62; i >= 0; i--) {
                prod = prod.sq() * lA.dbl();
                if ((0xd201000000010000ULL >> i) & 1)
                    prod = prod * lA.add();
            }
            prod = prod.conj().finalExp();
        } else if (!negPMinusY.inf) {
            MillerLine lB(g2Gen, negPMinusY, this);
            for (int i = 62; i >= 0; i--) {
                prod = prod.sq() * lB.dbl();
                if ((0xd201000000010000ULL >> i) & 1)
                    prod = prod * lB.add();
            }
            prod = prod.conj().finalExp();
        }

        bool isOne = (prod == Fp12Bls::unit(this));
        if (!forceFakeY)
            require(isOne, "Honest KZG 0x0a Optimal Ate pairing failed!");

        Mpz restOr = prod.a.a.b.v | prod.a.b.a.v | prod.a.b.b.v | prod.a.c.a.v | prod.a.c.b.v |
                     prod.b.a.a.v | prod.b.a.b.v | prod.b.b.a.v | prod.b.b.b.v | prod.b.c.a.v |
                     prod.b.c.b.v;

        require(headIdx < rows.size(), "KZG emitted 0 Mul384 rows");
        auto &hdr = rows[headIdx];
        hdr.isKzgHead = true;
        hdr.verHash = verHash;
        hdr.zScalar = z;
        hdr.yScalar = y;
        hdr.comm384 = comm384;
        hdr.proof384 = proof384;
        hdr.shaId = sid;
        hdr.shaOut256 = shaOutBits;
        hdr.pairingOne = isOne;
        hdr.finalC0 = prod.a.a.a.v;
        hdr.finalRest = restOr;
        hdr.kzgMult = 1;
    }

    void emitTable(const OsakaVk &vk, TableRowBuffer &blsBuf) const {
        blsBuf.init(vk.tables[18].hintCount);
        blsBuf.fillRows(rows.size(), [&](size_t idx, u64 *row) {
            const auto &r = rows[idx];
            HintCursor cur{row, vk.tables[18].ties};
            cur.putBit(true);
            cur.putBit(r.isKzgHead);
            putMpzBitsLE(cur, r.a, 384);
            putMpzBitsLE(cur, r.b, 384);
            putMpzBitsLE(cur, r.q, 384);
            putMpzBitsLE(cur, r.r, 384);
            for (int k = 0; k < 46; k++)
                cur.putU64(r.biasedCarries[k], 22);
            putMpzBitsLE(cur, r.verHash, 256);
            putMpzBitsLE(cur, r.zScalar, 256);
            putMpzBitsLE(cur, r.yScalar, 256);
            putMpzBitsLE(cur, r.comm384, 384);
            putMpzBitsLE(cur, r.proof384, 384);
            cur.putU64(r.shaId, 32);
            putMpzBitsLE(cur, r.shaOut256, 256);
            cur.putBit(r.pairingOne);
            putMpzBitsLE(cur, r.finalC0, 384);
            putMpzBitsLE(cur, r.finalRest, 384);
            cur.putU64(r.kzgMult, 24);
            require(cur.bitPos == vk.tables[18].hintCount, "bls_mul384_kzg hintCount mismatch");
        });
    }
};

} // namespace zkevm
