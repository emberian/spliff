#pragma once
#include "evm.hpp"
static void put4(u64 *r, Addr a) {
    std::copy(a.begin(), a.end(), r);
}
static bool eq4(const u64 *a, const u64 *b) {
    return std::equal(a, a + 4, b);
}
static Addr accountKey(Mode mode, const u64 *address) {
    if (mode == Mode::Full)
        return slotKey(address);
    CHECK(mode == Mode::Core);
    return {address[0], address[1], address[2], address[3]};
}
static void transfer(u64 *r) {
    u64 borrow = 0, carry = 0;
    for (int j = 0; j < 4; j++) {
        u128 y = u128(r[8 + j]) + borrow, x = r[52 + j];
        r[60 + j] = x - y;
        borrow = x < y;
        u128 z = u128(r[56 + j]) + r[8 + j] + carry;
        r[64 + j] = z;
        carry = z >> 64;
    }
    std::copy_n(r + 60, 8, r + 36);
    r[19] = 1;
    r[18] = r[17] - 12862;
}
// The public SVM record is the lossless image/argument portion of a
// canonical serializer (zero realloc padding and empty authority data).
struct Buffer {
    array<u8, 41826> b{};
    u64 get(int off, int n = 8) const {
        u64 v = 0;
        CHECK(off >= 0 && off + n <= int(b.size()));
        memcpy(&v, b.data() + off, n);
        return v;
    }
    void set(int off, u64 v, int n = 8) {
        CHECK(off >= 0 && off + n <= int(b.size()));
        memcpy(b.data() + off, &v, n);
    }
    void image(int h, const u64 *w, int len, u64 flags) {
        int k = (len + 7) / 8;
        set(h, flags, 3);
        set(h + 3, w[1 + k], 1);
        memcpy(&b[h + 8], w + k + 6, 32);
        memcpy(&b[h + 40], w + k + 2, 32);
        set(h + 72, w[0]);
        set(h + 80, len);
        memcpy(&b[h + 88], w + 1, len);
    }
    void parseImage(int h, u64 *w, int len) const {
        int k = (len + 7) / 8;
        w[0] = get(h + 72);
        w[k] = 0;
        memcpy(w + 1, &b[h + 88], len);
        w[k + 1] = get(h + 3, 1);
        memcpy(w + k + 2, &b[h + 40], 32);
        memcpy(w + k + 6, &b[h + 8], 32);
    }
    void encode(const u64 *r, bool alias) {
        set(0, 4);
        image(8, r, 165, 0x100ff);
        image(10512, r + 31, 82, 255);
        if (alias)
            set(20936, 0);
        else
            image(20936, r + 52, 165, 0x100ff);
        int h = alias ? 20944 : 31440, ix = h + 10344;
        set(h, 0x1ff);
        memcpy(&b[h + 8], r + 85, 32);
        set(h + 72, 1000000);
        set(h + 80, 0);
        set(ix - 8, 10);
        set(ix, 12, 1);
        set(ix + 1, r[83]);
        set(ix + 9, r[84], 1);
        memcpy(&b[ix + 10], token.data(), 32);
    }
    void parse(u64 *r) const {
        bool alias = b[20936] == 0;
        int h = alias ? 20944 : 31440, ix = h + 10344;
        parseImage(8, r, 165);
        parseImage(10512, r + 31, 82);
        parseImage(alias ? 8 : 20936, r + 52, 165);
        r[83] = get(ix + 1);
        r[84] = get(ix + 9, 1);
        memcpy(r + 85, &b[h + 8], 32);
        r[89] = get(h + 80);
        r[90] = get(0);
        r[91] = get(8, 3);
        r[92] = get(10512, 3);
        r[93] = get(20936, 3);
        r[94] = get(h, 3);
        r[95] = get(ix - 8);
        r[96] = get(ix, 1);
        r[97] = get(88);
        r[98] = get(10592);
        r[99] = get(alias ? 88 : 21016);
    }
    // Only the measured no-delegate, non-native success superblock. No calls
    // or relocations are encountered. Virtual input base = 0, stack follows.
    int sbpf() {
        const auto &spl = tokenProgram();
        u64 r[11] = {};
        r[10] = 0x20000;
        u64 spill = 0;
        int pc = readLE<u64>(spl.data() + 24) / 8;
        for (int count = 1; count <= 105; count++) {
            CHECK(pc >= 0 && pc * 8 + 8 <= int(spl.size()));
            auto p = &spl[8 * pc++];
            u8 op = p[0], d = p[1] & 15, s = p[1] >> 4;
            CHECK(d <= 10 && s <= 10);
            int off = readLE<i16>(p + 2);
            u64 imm = readLE<i32>(p + 4);
            u64 x = r[s], &y = r[d];
            switch (op) {
            case 0x71:
                y = get(x + off, 1);
                break;
            case 0x79:
                if (s == 10) {
                    CHECK(off == -0x820);
                    y = spill;
                } else
                    y = get(x + off);
                break;
            case 0x7b:
                if (d == 10) {
                    CHECK(off == -0x820);
                    spill = x;
                } else {
                    CHECK(y + off == 160 || y + off == 21088);
                    set(y + off, x);
                }
                break;
            case 0x15:
                if (y == imm)
                    pc += off;
                break;
            case 0x55:
                if (y != imm)
                    pc += off;
                break;
            case 0xa5:
                if (y < imm)
                    pc += off;
                break;
            case 0x25:
                if (y > imm)
                    pc += off;
                break;
            case 0xad:
                if (y < x)
                    pc += off;
                break;
            case 0x5d:
                if (y != x)
                    pc += off;
                break;
            case 0x05:
                pc += off;
                break;
            case 0xbf:
                y = x;
                break;
            case 0xb7:
                y = imm;
                break;
            case 0x07:
                y += imm;
                break;
            case 0x0f:
                y += x;
                break;
            case 0x1f:
                y -= x;
                break;
            case 0x57:
                y &= imm;
                break;
            case 0x95:
                CHECK(!r[0] && spill == get(160) + get(41785));
                return count;
            default:
                CHECK(false);
            }
        }
        CHECK(false);
    }
};
// Input generation is deliberately separate from paid execution. Row 0
// matches the Anvil transfer, subsequent rows exercise all four limbs.
static void prepare(Mode m, int i, u64 *r) {
    u64 state = 0x176af092d80d30b1ull + u64(i) * 0x112e0baf3d17ull;
    auto rand = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        return state ^= state << 17;
    };
    std::fill_n(r, slots(m), 0);
    if (m == Mode::Sem) {
        r[0] = 1;
        r[1] = 100000;
        r[3] = rand() | 0x8000000000000000ull;
        r[4] = rand() | 0x8000000000000000ull;
        r[7] = rand() % 97;
        r[5] = r[3] - r[7] - 200;
        r[6] = r[4] + 200;
        if (r[6] < 200)
            r[6] = r[4], r[5] += 200;
        if (i % 2)
            r[4] >>= 2, r[6] = r[4] + 200, r[5] = r[3] - r[7] - 200;
        r[8] = 1 + rand() % 50;
        r[9] = 1 + rand() % 500;
        r[12] = i + 1;
        for (int j = 0; j < 4; j++) {
            r[13 + j] = rand();
            r[25 + j] = rand();
        }
    } else if (m == Mode::Spl) {
        r[0] = r[52] = 2039280;
        r[31] = 1461600;
        for (int j = 0; j < 4; j++) {
            r[1 + j] = r[53 + j] = r[48 + j] = rand();
            r[5 + j] = r[85 + j] = rand();
            r[57 + j] = rand();
            r[27 + j] = rand();
            r[79 + j] = rand();
        }
        put4(r + 23, token);
        put4(r + 44, token);
        put4(r + 75, token);
        r[9] = rand() | 0x4000000000000000ull;
        r[61] = rand() >> 1;
        r[83] = 1 + rand() % 100000;
        r[14] = r[66] = 1ull << 32;
        r[84] = i % 10;
        r[37] = (r[84] | 256) << 32;
        r[100] = 200000;
    } else {
        for (int j = 0; j < 12; j++)
            r[j] = rand();
        r[2] &= 0xffffffff;
        r[6] &= 0xffffffff;
        r[3] = r[7] = 0;
        r[11] >>= 3;
        for (int j = 28; j < 36; j++)
            r[j] = rand();
        r[31] |= 1ull << 63;
        r[35] >>= 1;
        r[16] = 0xa9059cbb;
        r[17] = 100000;
        if (!i) {
            put4(r, big(unhex("f39fd6e51aad88f6f4ce6ab8827279cfffb92266")));
            put4(r + 4, big(unhex("70997970c51812dc3a010c7d01b50e0d17dc79c8")));
            put4(r + 8, {0x14d1120d7b160000});
            put4(r + 28, {0x4563918244f40000});
            put4(r + 32, {0xde0b6b3a7640000});
            r[17] = 12862;
        }
        put4(r + 20, accountKey(m, r));
        put4(r + 24, accountKey(m, r + 4));
    }
}
// Each layout writes the same byte ranges on every execution. Preserve
// the zero realloc padding and overwrite every account, including both
// locations touched by sbpf(). Alias records have different offsets.
static Buffer &serializeAccounts(const u64 *r, bool alias) {
    static thread_local Buffer images[2];
    auto &image = images[alias];
    image.encode(r, alias);
    return image;
}
static void execute(Mode m, u64 *r) {
    if (m == Mode::Sem) {
        CHECK(paymentBook.run(r));
    } else if (m == Mode::Spl) {
        bool alias = eq4(r + 27, r + 79);
        auto &b = serializeAccounts(r, alias);
        b.parse(r);
        if (alias) {
            r[102] = r[103] = r[9];
            r[101] = r[100] - 105;
        } else {
            int cost = b.sbpf();
            CHECK(cost == 105);
            r[101] = r[100] - cost;
            r[102] = b.get(160);
            r[103] = b.get(21088);
            CHECK(r[102] == r[9] - r[83] && r[103] == r[61] + r[83]);
        }
        r[104] = r[9];
        r[105] = r[61];
        r[106] = r[102];
        r[107] = r[103];
    } else {
        put4(r + 44, accountKey(m, r));
        put4(r + 48, accountKey(m, r + 4));
        std::copy_n(r + 28, 8, r + 52);
        std::copy_n(r + 28, 4, r + 68);
        transfer(r);
    }
}
