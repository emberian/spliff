#include "cone.hpp"
// Deterministic scalar evaluation of the actual affine DAG over Z. Independent of packed parity.
static bool evaluateRow(Tbl tag, const Circuit &c, Row r, bool fault = false) {
    Inputs u = openRow(tag, r, true, fault);
    if (tag == MulDiv64 && !validLimbs(u))
        return false;
    vector<i64> v(c.nodes.size());
    v[1] = 1;
    for (size_t j = 2; j < v.size(); j++) {
        auto n = c.nodes[j];
        if (n.op == Circuit::Raw)
            v[j] = u[n.x] >> n.y & 1;
        if (n.op == Circuit::Carry)
            v[j] = (v[n.x] + v[n.y] + v[n.z]) >= 2;
        if (n.op == Circuit::Plus)
            v[j] = v[n.x] + v[n.y];
        if (n.op == Circuit::Minus)
            v[j] = v[n.x] - v[n.y];
    }
    for (auto id : c.cone)
        if (v[id] != 0 && v[id] != 1)
            return false;
    return true;
}
// Directly exercise table predicates, without relying on a transcript change
// or a subsequent instruction to detect a false result.
static void controls() {
    auto test = [](Tbl tag, Row row, int field) {
        auto c = makeCircuit(tag);
        require(evaluateRow(tag, c, row), "honest table row");
        row[field] ^= 1;
        require(!evaluateRow(tag, c, row), "bad table row accepted");
    };
    test(Rights, {1000, 1000, 1, 1, 1, 0}, 2); // revoked writer
    test(Rights, {1000, 1000, 1, 1, 1, 0}, 3); // foreign data
    test(Rights, {1000, 1000, 0, 1, 0, 0}, 4); // spurious write
    test(Rights, {1000, 999, 1, 1, 0, 1}, 3);  // foreign debit
    test(Frame, {999, 999, 2, 4, 0, 1}, 1);    // missing lamport
    test(Fee, {12000, 5000, 7000, 1}, 2);
    test(Core, {43, 0xffffff, 42, 100, 1, 101}, 2);
    test(Core, {43, 1, 44, 100, 1, 101}, 3);
    test(Add, {UINT64_MAX, 1, 0, 0, 0}, 2);
    test(Add, {0, ~u64(2), 0xfffffffe, 1, 1}, 2);
    test(Logic, {12, 5, 4, 1}, 2);
    test(Logic, {12, 5, 9, 2}, 2);
    test(Logic, {12, 5, 13, 4}, 2);
    for (int width : {1, 2, 4, 8}) {
        u64 v = 0x1234567890abcdef;
        test(Memory, {0x400000080, 0xff80, 0x400000000, v, v & (UINT64_MAX >> (64 - 8 * width)), u64(width)},
             4);
    }
    auto sh = makeCircuit(Shift);
    int shifts = 0;
    for (bool narrow : {false, true})
        for (int mode : {0, 1, 2})
            for (int j = 0; j < (narrow ? 32 : 64); j++) {
                u64 x = narrow ? 0xdeadbeef : 0xdeadc0deadbeef00;
                u64 z = mode == 0 ? x >> j : mode == 1 ? x << j : u64((narrow ? i32(x) : i64(x)) >> j);
                Row r{x, u64(j), narrow ? u32(z) : z, u64(mode + 4 * narrow)};
                require(evaluateRow(Shift, sh, r), "honest shift");
                r[2] ^= 1;
                require(!evaluateRow(Shift, sh, r), "bad shift accepted");
                shifts++;
            }
    std::cout << "Frame, Rights, Fee, Core, AddSub, Logic, Memory and " << shifts
              << " shift cases passed, including mutations\n";
    Tables t;
    Cell x{};
    t.touch(x, 111, 8, 9);
    t.touch(x, 111, 9, 10);
    t.close(x, 111);
    t.add(Core, {1, 1, 2, 10, 1, 11});
    t.add(Add, {1, 4, 5, 0, 0});
    t.add(Core, {2, 1, 3, 9, 1, 10});
    auto check = [&] {
        try {
            bus(t, Hash("test/port-check"));
            return true;
        } catch (const std::runtime_error &e) {
            require(string(e.what()) == "unbalanced cubic bus", "unexpected bus rejection");
            return false;
        }
    };
    require(check(), "bad honest bus");
    t.ports[1].pre ^= 1;
    require(!check(), "edited RAM accepted");
    t.ports[1].pre ^= 1;
    t.rows[Add][0][2] ^= 1;
    require(!check(), "edited table accepted");
    std::cout << "Cubic bus rejected both a false memory read and an altered table message\n";
}
int main() {
    try {
        controls();
        Tables t;
        Digest hash{};
        auto empty = "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470";
        auto abc = "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45";
        require(!sodium_hex2bin(hash.data(), 32, empty, 64, nullptr, nullptr, nullptr), "decode");
        checkKeccak(t, {}, hash);
        require(!sodium_hex2bin(hash.data(), 32, abc, 64, nullptr, nullptr, nullptr), "decode");
        checkKeccak(t, {'a', 'b', 'c'}, hash);
        for (int n : {0, 55, 56, 64, 255, 1024, 1025, 2048, 5123}) {
            Bytes v(n);
            for (int i = 0; i < n; i++)
                v[i] = i * 17 + 9;
            t.sha256(v, sha(v.data(), v.size()));
            blake3_hasher h;
            blake3_hasher_init(&h);
            if (n)
                blake3_hasher_update(&h, v.data(), n);
            u8 out[128];
            blake3_hasher_finalize(&h, out, 128);
            BlakeTrace{t}.check(v, out, sizeof(out));
        }
        for (Tbl tag : {BlakeG, KeccakParity, KeccakChi, ShaRound}) {
            auto c = makeCircuit(tag);
            auto &rows = t.rows[tag];
            for (auto r : rows)
                require(evaluateRow(tag, c, r), "hash vector");
            Row bad = rows.front();
            bad[tag == BlakeG || tag == KeccakChi ? 4 : 5] ^= 1;
            require(!evaluateRow(tag, c, bad), "altered hash");
            std::cout << names[tag] << " arithmetic checks " << rows.size()
                      << " and altered output rejected\n";
        }
        auto limb = makeCircuit(EdLimb);
        for (int i = 0; i < 12; i++) {
            auto h = shas(i);
            int valid = 0;
            for (int off = 0; off < 2; off++) {
                Tables a;
                try {
                    edCheck(a, h, off);
                } catch (const std::runtime_error &) {
                    continue;
                }
                valid++;
                for (auto r : a.rows[EdLimb])
                    require(evaluateRow(EdLimb, limb, r), "EdLimb valid");
                auto bad = a.rows[EdLimb].at(17);
                bad[4] ^= 1;
                require(!evaluateRow(EdLimb, limb, bad), "EdLimb accumulator");
            }
            require(valid == 1, "PDA unique branch");
        }
        std::cout << "EdLimb 12 digests, opposite curve flags and bad accumulators rejected\n";
        auto c = makeM();
        u64 count = 0;
        for (auto op : {MUL, MULH, MULHU, DIV, DIVU, REM, REMU, MULW, DIVW, DIVUW, REMW, REMUW}) {
            for (auto x : {0ull, 1ull, 17ull, ~0ull, 1ull << 63, 0x80000000ull, 0x123456789abcdefull}) {
                for (auto y : {1ull, 7ull, ~0ull, 0x80000001ull, 1ull << 63}) {
                    bool narrow = op >= MULW;
                    u64 a = narrow ? u32(x) : x, b = narrow ? u32(y) : y;
                    if (!b)
                        continue;
                    i128 s = narrow ? i32(a) : i64(a), d = narrow ? i32(b) : i64(b);
                    if ((op == DIV || op == REM || op == DIVW || op == REMW) && d == -1 &&
                        s == -(i128(1) << (narrow ? 31 : 63)))
                        continue;
                    u64 z = op == MULH                  ? u64(s * d >> 64)
                            : op == MULHU               ? u64(u128(a) * b >> 64)
                            : op == MUL || op == MULW   ? a * b
                            : op == DIVU || op == DIVUW ? a / b
                            : op == REMU || op == REMUW ? a % b
                            : op == REM || op == REMW   ? u64(s % d)
                                                        : u64(s / d);
                    Row r{a, b, narrow ? u32(z) : z, 1ull << op};
                    require(evaluateRow(MulDiv64, c, r), "mul or div");
                    require(!evaluateRow(MulDiv64, c, r, true), "bad column carry");
                    r[2] ^= 1;
                    require(!evaluateRow(MulDiv64, c, r), "altered PQR");
                    count++;
                }
            }
        }
        std::cout << "MulDiv64 " << count
                  << " triples accepted and all changed results and carries rejected\n";
        for (auto tag :
             {Add, Shift, Move, Memory, Logic, Compare, Core, Branch, Frame, Fee, Rights, LtDelta}) {
            Row r{};
            int at = 0;
            switch (tag) {
            case Add:
                r = {2, 7, 9};
                at = 2;
                break;
            case Shift:
                r = {~0ull, 5, ~0ull, 2};
                at = 2;
                break;
            case Move:
                r = {7, 7};
                break;
            case Memory:
                r = {0x400000100, 65535, 0x4000000ff, 257, 1, 1};
                at = 4;
                break;
            case Logic:
                r = {2, 3, 1, 2};
                at = 2;
                break;
            case Compare:
                r = {1, 2, 0};
                at = 2;
                break;
            case Core:
                r = {10, 2, 12, 99, 1, 100};
                break;
            case Branch:
                r = {1, 7, 1, 8};
                at = 2;
                break;
            case Frame:
                r = {10, 10, 1, 1, 1, 1};
                break;
            case Fee:
                r = {11000, 5000, 6000, 1};
                break;
            case Rights:
                r = {8, 1, 1, 1, 1, 1};
                at = 3;
                break;
            case LtDelta:
                r = {3, 4, 5, 4};
                break;
            default:
                abort();
            }
            auto dag = makeCircuit(tag);
            require(evaluateRow(tag, dag, r), "good table row");
            r[at] ^= 1;
            require(!evaluateRow(tag, dag, r), "invalid row");
        }
        puts("PASS scalar cone vectors");
    } catch (std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
