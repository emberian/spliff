#pragma once

// Given one-hot selectors, check the fixed bits of every legal encoding.
// Each selected instruction forces every mismatching bit to be zero.
// The masks for RV64 shifts deliberately leave shamt[5] free.
struct Registers {
    Word rs1{}, rs2{}, rd{};
};
static Registers makeI(Circuit &c, const Word &insn, const Word &op, const Word &mop,
                       const Word &imm, const Word &x, const Word &y) {
    Bit selected = 0;
    for (int j = ADD; j <= MUL; ++j)
        selected = c.add(selected, op[j]);
    c.eq(selected, 1);
    Bit m = 0;
    for (int j = MUL; j < INVALID; ++j)
        m = c.add(m, mop[j - MUL]);
    c.eq(m, 1);
    // The neutral M row is MUL(0,0).
    c.v(c.add(c.inv(op[MUL]), c.inv(mop[0])));

    Word want[2]{};
    Bit has1 = 0, has2 = 0, hasD = 0;
    enum Format { R, I, U, J, B, S, None };
    Bit fmt[7]{};
    auto encoding = [&](int id, Format format, u32 value, u32 mask) {
        Bit flag = id < MUL ? op[id] : c.land(op[MUL], mop[id - MUL]);
        fmt[format] = c.add(fmt[format], flag);
        for (int j = 0; j < 32; ++j)
            if (mask >> j & 1) {
                Bit &v = want[value >> j & 1][j];
                v = c.add(v, flag);
            }
    };
    auto reg = [&](int id, u32 opcode, int f, int g) {
        encoding(id, R, opcode | (f << 12) | (g << 25), 0xfe00707f);
    };
    auto f3 = [&](int id, Format format, u32 opcode, int f) {
        encoding(id, format, opcode | (f << 12), 0x707f);
    };
    for (int f = 0; f < 8; ++f) {
        reg(ADD + f, 0x33, f, 0);
        reg(MUL + f, 0x33, f, 1);
        if (f != 1 && f != 5)
            f3(ADDI + f, I, 0x13, f);
        if (f < 7)
            f3(LB + f, I, 3, f);
        if (f < 4)
            f3(SB + f, S, 0x23, f);
        if (f < 2 || f >= 4)
            f3(f < 2 ? BEQ + f : BLT + f - 4, B, 0x63, f);
        if (f >= 4)
            reg(DIVW + f - 4, 0x3b, f, 1);
    }
    reg(SUB, 0x33, 0, 32);
    reg(SRA, 0x33, 5, 32);
    reg(ADDW, 0x3b, 0, 0);
    reg(SLLW, 0x3b, 1, 0);
    reg(SRLW, 0x3b, 5, 0);
    reg(SUBW, 0x3b, 0, 32);
    reg(SRAW, 0x3b, 5, 32);
    reg(MULW, 0x3b, 0, 1);
    encoding(SLLI, I, 0x1013, 0xfc00707f);
    encoding(SRLI, I, 0x5013, 0xfc00707f);
    encoding(SRAI, I, 0x40005013, 0xfc00707f);
    f3(ADDIW, I, 0x1b, 0);
    encoding(SLLIW, I, 0x101b, 0xfe00707f);
    encoding(SRLIW, I, 0x501b, 0xfe00707f);
    encoding(SRAIW, I, 0x4000501b, 0xfe00707f);
    encoding(LUI, U, 0x37, 0x7f);
    encoding(AUIPC, U, 0x17, 0x7f);
    encoding(JAL, J, 0x6f, 0x7f);
    f3(JALR, I, 0x67, 0);
    f3(FENCE, None, 0x0f, 0);
    encoding(ECALL, None, 0x73, ~0u);
    encoding(EBREAK, None, 0x100073, ~0u);
    for (int j = 0; j < 32; ++j) {
        c.v(c.add(want[0][j], insn[j]));
        c.v(c.add(want[1][j], c.inv(insn[j])));
    }
    Word decoded{};
    // All five immediates are sign-extended above bit 31.
    for (int j = 0; j < 32; ++j) {
        auto use = [&](Format f, int src) {
            decoded[j] = c.add(decoded[j], c.land(fmt[f], insn[std::min(31, src)]));
        };
        use(I, 20 + j);
        use(S, j < 5 ? 7 + j : 20 + j);
        if (j)
            use(B, j < 5 ? 7 + j : j < 11 ? 20 + j : j == 11 ? 7 : 31);
        if (j >= 12)
            use(U, j);
        if (j)
            use(J, j < 11 ? 20 + j : j == 11 ? 20 : j < 20 ? j : 31);
    }
    std::fill(decoded.begin() + 32, decoded.end(), decoded[31]);
    c.same(decoded, imm);
    has2 = c.add(fmt[R], c.add(fmt[B], fmt[S]));
    has1 = c.add(has2, fmt[I]);
    hasD = c.add(c.add(fmt[R], fmt[I]), c.add(fmt[U], fmt[J]));
    Registers r;
    for (int j = 0; j < 5; ++j) {
        r.rs1[j] = c.land(has1, insn[15 + j]);
        r.rs2[j] = c.land(has2, insn[20 + j]);
        r.rd[j] = c.land(hasD, insn[7 + j]);
    }
    auto checkZero = [&](Bit used, Word index, Word data) {
        Bit zeroRead = c.land(used, c.zero(index));
        for (Bit b : data)
            c.v(c.add(zeroRead, b));
    };
    checkZero(has1, r.rs1, x);
    checkZero(has2, r.rs2, y);
    return r;
}
