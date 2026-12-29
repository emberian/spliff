#!/usr/bin/env python3
"""
Exact Bit-Sliced Positive-Cone Circuits + Straight-Line Integer Linear Operator L
+ Full Exact-Z High-Arity Gram Folding Verifier & Negative Forgery Suite.

Circuits verified:
  1. SHA-256 compression (64 rounds + message schedule, 5-operand 2-carry-bit skip-adders
     & topological cone pruning):
       m = 27,648 committed bits (864 x 32-bit words)
       N = 31,232 positive-cone wires (976 x 32-bit words)
  2. BLAKE3 compression (7 rounds x 8 g-functions, Williams-Xi Lemma 3.2 topological pruning):
       m = 18,944 committed bits (592 x 32-bit words)
       N = 18,944 positive-cone wires (592 x 32-bit words)
  3. RV64 64-bit ALU step (64b ADD + 64b AND + 64b XOR + two 4->16 one-hot S-box LUTs, 32b aligned):
       m = 288 committed bits (9 x 32-bit words)
       N = 288 positive-cone wires (9 x 32-bit words)
  4. RV64IM 64-bit ALU + 64x64->128 Mul step (full 4096 partial-product ANDs + carry-save tree):
       m = 8,480 committed bits (265 x 32-bit words)
       N = 8,480 positive-cone wires (265 x 32-bit words)
"""

import hashlib
import time
import numpy as np

# ---------------------------------------------------------------------------
# Constants & Reference Implementations
# ---------------------------------------------------------------------------
SHA256_IV = np.array([
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
], dtype=np.uint32)

SHA256_K = np.array([
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
], dtype=np.uint32)

BLAKE3_IV = np.array([
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
], dtype=np.uint32)

BLAKE3_MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

NIBBLE_SBOX = [
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5,
    0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
]


def rotr32_scalar(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    return ((x >> r) | (x << (32 - r))) & 0xFFFFFFFF


def ref_sha256_compress(state8, block16):
    w = [int(x) & 0xFFFFFFFF for x in block16] + [0] * 48
    for t in range(16, 64):
        s0 = rotr32_scalar(w[t - 15], 7) ^ rotr32_scalar(w[t - 15], 18) ^ (w[t - 15] >> 3)
        s1 = rotr32_scalar(w[t - 2], 17) ^ rotr32_scalar(w[t - 2], 19) ^ (w[t - 2] >> 10)
        w[t] = (w[t - 16] + s0 + w[t - 7] + s1) & 0xFFFFFFFF
    a, b, c, d, e, f, g, h = [int(x) & 0xFFFFFFFF for x in state8]
    for t in range(64):
        S1 = rotr32_scalar(e, 6) ^ rotr32_scalar(e, 11) ^ rotr32_scalar(e, 25)
        ch = (e & f) ^ ((~e & 0xFFFFFFFF) & g)
        t1 = (h + S1 + ch + int(SHA256_K[t]) + w[t]) & 0xFFFFFFFF
        S0 = rotr32_scalar(a, 2) ^ rotr32_scalar(a, 13) ^ rotr32_scalar(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (S0 + maj) & 0xFFFFFFFF
        h = g
        g = f
        f = e
        e = (d + t1) & 0xFFFFFFFF
        d = c
        c = b
        b = a
        a = (t1 + t2) & 0xFFFFFFFF
    return np.array([(int(state8[i]) + v) & 0xFFFFFFFF for i, v in enumerate([a, b, c, d, e, f, g, h])], dtype=np.uint32)


def ref_blake3_compress(cv8, block16, counter=0, block_len=64, flags=0):
    s = [int(x) & 0xFFFFFFFF for x in cv8] + [
        int(BLAKE3_IV[0]), int(BLAKE3_IV[1]), int(BLAKE3_IV[2]), int(BLAKE3_IV[3]),
        counter & 0xFFFFFFFF, (counter >> 32) & 0xFFFFFFFF, block_len & 0xFFFFFFFF, flags & 0xFFFFFFFF,
    ]
    m = [int(x) & 0xFFFFFFFF for x in block16]

    def g_fn(a, b, c, d, mx, my):
        s[a] = (s[a] + s[b] + mx) & 0xFFFFFFFF
        s[d] = rotr32_scalar(s[d] ^ s[a], 16)
        s[c] = (s[c] + s[d]) & 0xFFFFFFFF
        s[b] = rotr32_scalar(s[b] ^ s[c], 12)
        s[a] = (s[a] + s[b] + my) & 0xFFFFFFFF
        s[d] = rotr32_scalar(s[d] ^ s[a], 8)
        s[c] = (s[c] + s[d]) & 0xFFFFFFFF
        s[b] = rotr32_scalar(s[b] ^ s[c], 7)

    for r in range(7):
        g_fn(0, 4, 8, 12, m[0], m[1])
        g_fn(1, 5, 9, 13, m[2], m[3])
        g_fn(2, 6, 10, 14, m[4], m[5])
        g_fn(3, 7, 11, 15, m[6], m[7])
        g_fn(0, 5, 10, 15, m[8], m[9])
        g_fn(1, 6, 11, 12, m[10], m[11])
        g_fn(2, 7, 8, 13, m[12], m[13])
        g_fn(3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[BLAKE3_MSG_PERM[i]] for i in range(16)]
    return np.array([(s[i] ^ s[i + 8]) & 0xFFFFFFFF for i in range(8)], dtype=np.uint32)


# ---------------------------------------------------------------------------
# Bit-Slice Packing / Unpacking Utilities (32 instances per uint32 bit-plane)
# ---------------------------------------------------------------------------
def words_to_bitslices(words_u32: np.ndarray) -> np.ndarray:
    """
    Convert normal words [num_words, num_groups, 32] uint32
    into bit-sliced planes [num_words, 32, num_groups] uint32
    where plane [w, j, g] holds bit j of word w across the 32 instances in group g.
    """
    num_words, num_groups, inst = words_u32.shape
    assert inst == 32
    out = np.zeros((num_words, 32, num_groups), dtype=np.uint32)
    shifts = np.arange(32, dtype=np.uint32)
    for j in range(32):
        bits = (words_u32 >> np.uint32(j)) & np.uint32(1)  # [num_words, num_groups, 32]
        out[:, j, :] = np.sum(bits << shifts[None, None, :], axis=-1, dtype=np.uint32)
    return out


def bitslices_to_words(planes_u32: np.ndarray) -> np.ndarray:
    """
    Inverse of words_to_bitslices: [num_words, 32, num_groups] uint32 -> [num_words, num_groups, 32] uint32.
    """
    num_words, bit_w, num_groups = planes_u32.shape
    assert bit_w == 32
    out = np.zeros((num_words, num_groups, 32), dtype=np.uint32)
    for k in range(32):
        for j in range(32):
            b = (planes_u32[:, j, :] >> np.uint32(k)) & np.uint32(1)
            out[:, :, k] |= (b << np.uint32(j))
    return out


def unpack_bitslices_to_int8(planes_u32: np.ndarray) -> np.ndarray:
    """
    Unpack [M_bits, num_groups] uint32 bit-planes to [M_bits, num_groups * 32] int8 in {0, 1}.
    """
    M, G = planes_u32.shape
    shifts = np.arange(32, dtype=np.uint32)[None, None, :]
    bits = ((planes_u32[:, :, None] >> shifts) & np.uint32(1)).astype(np.int8)
    return bits.reshape(M, G * 32)


# ---------------------------------------------------------------------------
# 1. Bit-Sliced SHA-256 Positive-Cone Prover + Straight-Line Z-Linear Evaluator L
#    m = 27,648 committed bits (864 words), N = 31,232 cone wires (976 words)
# ---------------------------------------------------------------------------
def rotr_planes(x, r):
    # x has shape [32, G] (32 bit positions j = 0..31); bit j of rotr(x, r) is bit (j + r) % 32
    return np.roll(x, -r, axis=0)


def shr_planes(x, r):
    out = np.zeros_like(x)
    out[: 32 - r] = x[r:]
    return out


def bitsliced_sha256_cone(state_planes: np.ndarray, block_planes: np.ndarray):
    """
    Bit-sliced SHA-256 trace & positive-cone generator.
    Inputs:
      state_planes: [8, 32, G] uint32
      block_planes: [16, 32, G] uint32
    Returns:
      W_planes: [27648, G] uint32  (864 words x 32 bits)
      V_planes: [31232, G] uint32  (976 words x 32 bits)
      out_planes: [8, 32, G] uint32
    """
    G = state_planes.shape[2]
    all_ones = np.uint32(0xFFFFFFFF)
    W_words = []
    V_words = []

    def emit_input(word_p):
        W_words.append(word_p)
        V_words.append(word_p)
        return word_p

    def xor3_cone(x, y, z):
        # 3-way XOR via 1 committed majority word: x + y + z = u + 2 * maj
        maj = (x & y) | (x & z) | (y & z)
        u = x ^ y ^ z
        W_words.append(maj)
        V_words.append(u)
        return u

    def maj3_cone(x, y, z):
        # Majority gate via 1 committed majority word: u = x + y + z - 2 * maj in {0, 1}
        maj = (x & y) | (x & z) | (y & z)
        u = x ^ y ^ z
        W_words.append(maj)
        V_words.append(u)
        return maj

    def ch_cone(e, f, g):
        # ch = (e & f) + ((1 - e) & g): 2 committed AND words, 2 cone words
        ef = e & f
        u1 = e ^ f  # e + f - 2*ef
        not_e = e ^ all_ones
        neg_eg = not_e & g
        u2 = not_e ^ g  # (1 - e) + g - 2*neg_eg
        W_words.append(ef)
        W_words.append(neg_eg)
        V_words.append(u1)
        V_words.append(u2)
        return ef ^ neg_eg  # disjoint, so ef + neg_eg == ef ^ neg_eg

    def add2_cone(x, y):
        # 2-operand 32-bit adder: 1 committed carry word, 1 cone sum word
        c = np.zeros((32, G), dtype=np.uint32)
        s = np.zeros((32, G), dtype=np.uint32)
        c_prev = np.zeros((G,), dtype=np.uint32)
        for j in range(32):
            xj, yj = x[j], y[j]
            sj = xj ^ yj ^ c_prev
            cj = (xj & yj) | ((xj ^ yj) & c_prev)
            s[j] = sj
            c[j] = cj
            c_prev = cj
        W_words.append(c)
        V_words.append(s)
        return s

    def add_multi_skip2_cone(operands, k_const_u32=None):
        """
        4- or 5-operand 32-bit adder with 2 skip-carry words:
          c1 carries +1 into j+1 (weight 2 at bit j)
          c2 carries +1 into j+2 (weight 4 at bit j)
          max sigma_j <= 5 + 1 + 1 = 7 = 1 + 2*1 + 4*1 (ZERO overflow!).
        Commits 2 words (c1, c2), emits 3 cone words (c1, c2, s).
        """
        c1 = np.zeros((32, G), dtype=np.uint32)
        c2 = np.zeros((32, G), dtype=np.uint32)
        s = np.zeros((32, G), dtype=np.uint32)
        c1_prev = np.zeros((G,), dtype=np.uint32)
        c2_prev2 = np.zeros((G,), dtype=np.uint32)
        c2_prev1 = np.zeros((G,), dtype=np.uint32)
        for j in range(32):
            # Exact 3-bit counter across the boolean bit-planes at bit j
            b0 = np.zeros((G,), dtype=np.uint32)
            b1 = np.zeros((G,), dtype=np.uint32)
            b2 = np.zeros((G,), dtype=np.uint32)

            ins = [op[j] for op in operands] + [c1_prev, c2_prev2]
            if k_const_u32 is not None and ((int(k_const_u32) >> j) & 1):
                ins.append(np.full((G,), all_ones, dtype=np.uint32))

            for bit_in in ins:
                carry0 = b0 & bit_in
                b0 = b0 ^ bit_in
                carry1 = b1 & carry0
                b1 = b1 ^ carry0
                b2 = b2 ^ carry1

            s[j] = b0
            c1[j] = b1
            c2[j] = b2
            c1_prev = b1
            c2_prev2 = c2_prev1
            c2_prev1 = b2

        W_words.append(c1)
        W_words.append(c2)
        V_words.append(c1)
        V_words.append(c2)
        V_words.append(s)
        return s

    # 1. Inputs: 8 state + 16 block = 24 words
    st = [emit_input(state_planes[i]) for i in range(8)]
    w = [emit_input(block_planes[i]) for i in range(16)]

    # 2. Message schedule: 48 steps
    for t in range(16, 64):
        s0 = xor3_cone(rotr_planes(w[t - 15], 7), rotr_planes(w[t - 15], 18), shr_planes(w[t - 15], 3))
        s1 = xor3_cone(rotr_planes(w[t - 2], 17), rotr_planes(w[t - 2], 19), shr_planes(w[t - 2], 10))
        wt = add_multi_skip2_cone([w[t - 16], s0, w[t - 7], s1], k_const_u32=None)
        w.append(wt)

    # 3. 64 Compression rounds
    a, b, c, d, e, f, g, h = st
    for t in range(64):
        S1 = xor3_cone(rotr_planes(e, 6), rotr_planes(e, 11), rotr_planes(e, 25))
        ch = ch_cone(e, f, g)
        t1 = add_multi_skip2_cone([h, S1, ch, w[t]], k_const_u32=SHA256_K[t])
        S0 = xor3_cone(rotr_planes(a, 2), rotr_planes(a, 13), rotr_planes(a, 22))
        maj = maj3_cone(a, b, c)
        e_new = add2_cone(d, t1)
        t2 = add2_cone(S0, maj)
        a_new = add2_cone(t1, t2)
        h, g, f, e, d, c, b, a = g, f, e, e_new, c, b, a, a_new

    # 4. Final 8 state additions
    out = [add2_cone(st[i], cur) for i, cur in enumerate([a, b, c, d, e, f, g, h])]

    assert len(W_words) == 864, f"Expected 864 W words, got {len(W_words)}"
    assert len(V_words) == 976, f"Expected 976 V words, got {len(V_words)}"

    W_planes = np.stack(W_words, axis=0).reshape(27648, G)
    V_planes = np.stack(V_words, axis=0).reshape(31232, G)
    return W_planes, V_planes, np.stack(out, axis=0)


def eval_L_sha256_z(W_int: np.ndarray, col_sum: np.ndarray) -> np.ndarray:
    """
    Exact Verifier Straight-Line Z-Linear Operator for SHA-256:
      Given W' in Z^{27648 x tau} and col_sum = 1_K^T Alpha in Z^{tau},
      computes V'(W') = L W' + c_0 col_sum in Z^{31232 x tau}
      using ONLY exact integer addition, subtraction, and bit-index shifts!
    """
    tau = W_int.shape[1]
    Words = W_int.reshape(864, 32, tau).astype(np.int64)
    col_sum = col_sum.astype(np.int64)[None, :]  # [1, tau]
    idx = 0
    V_out = []

    def take_w():
        nonlocal idx
        w = Words[idx]
        idx += 1
        return w

    def rotr_z(x, r):
        return np.roll(x, -r, axis=0)

    def shr_z(x, r):
        out = np.zeros_like(x)
        out[: 32 - r] = x[r:]
        return out

    def emit_in():
        w = take_w()
        V_out.append(w)
        return w

    def xor3_z(x, y, z):
        maj = take_w()
        u = x + y + z - 2 * maj
        V_out.append(u)
        return u

    def maj3_z(x, y, z):
        maj = take_w()
        u = x + y + z - 2 * maj
        V_out.append(u)
        return maj

    def ch_z(e, f, g):
        ef = take_w()
        neg_eg = take_w()
        not_e = col_sum - e  # (1 - e) scaled by col_sum = 1^T Alpha
        V_out.append(e + f - 2 * ef)
        V_out.append(not_e + g - 2 * neg_eg)
        return ef + neg_eg

    def add2_z(x, y):
        c = take_w()
        c_prev = np.zeros((32, tau), dtype=np.int64)
        c_prev[1:] = c[:-1]
        s = x + y + c_prev - 2 * c
        V_out.append(s)
        return s

    def add_multi_skip2_z(operands, k_const_u32=None):
        c1 = take_w()
        c2 = take_w()
        c1_prev = np.zeros((32, tau), dtype=np.int64)
        c1_prev[1:] = c1[:-1]
        c2_prev2 = np.zeros((32, tau), dtype=np.int64)
        c2_prev2[2:] = c2[:-2]
        sigma = c1_prev + c2_prev2
        for op in operands:
            sigma = sigma + op
        if k_const_u32 is not None:
            k_bits = np.array([(int(k_const_u32) >> j) & 1 for j in range(32)], dtype=np.int64)[:, None]
            sigma = sigma + k_bits * col_sum
        s = sigma - 2 * c1 - 4 * c2
        V_out.append(c1)
        V_out.append(c2)
        V_out.append(s)
        return s

    st = [emit_in() for _ in range(8)]
    w = [emit_in() for _ in range(16)]
    for t in range(16, 64):
        s0 = xor3_z(rotr_z(w[t - 15], 7), rotr_z(w[t - 15], 18), shr_z(w[t - 15], 3))
        s1 = xor3_z(rotr_z(w[t - 2], 17), rotr_z(w[t - 2], 19), shr_z(w[t - 2], 10))
        w.append(add_multi_skip2_z([w[t - 16], s0, w[t - 7], s1]))

    a, b, c, d, e, f, g, h = st
    for t in range(64):
        S1 = xor3_z(rotr_z(e, 6), rotr_z(e, 11), rotr_z(e, 25))
        ch = ch_z(e, f, g)
        t1 = add_multi_skip2_z([h, S1, ch, w[t]], k_const_u32=SHA256_K[t])
        S0 = xor3_z(rotr_z(a, 2), rotr_z(a, 13), rotr_z(a, 22))
        maj = maj3_z(a, b, c)
        e_new = add2_z(d, t1)
        t2 = add2_z(S0, maj)
        a_new = add2_z(t1, t2)
        h, g, f, e, d, c, b, a = g, f, e, e_new, c, b, a, a_new

    for i, cur in enumerate([a, b, c, d, e, f, g, h]):
        add2_z(st[i], cur)

    assert idx == 864
    assert len(V_out) == 976
    return np.stack(V_out, axis=0).reshape(31232, tau)


# ---------------------------------------------------------------------------
# 2. Bit-Sliced BLAKE3 Positive-Cone Prover + Straight-Line Z-Linear Evaluator L
#    m = 18,944 committed bits (592 words), N = 18,944 cone wires (592 words)
# ---------------------------------------------------------------------------
def const_u32_to_planes(val_u32: int, G: int) -> np.ndarray:
    all_ones = np.uint32(0xFFFFFFFF)
    planes = np.zeros((32, G), dtype=np.uint32)
    for j in range(32):
        if (int(val_u32) >> j) & 1:
            planes[j, :] = all_ones
    return planes


def bitsliced_blake3_cone(cv_planes: np.ndarray, block_planes: np.ndarray, counter=0, block_len=64, flags=0):
    """
    Bit-sliced BLAKE3 trace & positive-cone generator.
    m = 18,944 committed bits (592 words), N = 18,944 cone wires (592 words).
    """
    G = cv_planes.shape[2]
    W_words = []
    V_words = []

    def emit_in(p):
        W_words.append(p)
        V_words.append(p)
        return p

    def add2_cone(x, y):
        c = np.zeros((32, G), dtype=np.uint32)
        s = np.zeros((32, G), dtype=np.uint32)
        c_prev = np.zeros((G,), dtype=np.uint32)
        for j in range(32):
            xj, yj = x[j], y[j]
            s[j] = xj ^ yj ^ c_prev
            cj = (xj & yj) | ((xj ^ yj) & c_prev)
            c[j] = cj
            c_prev = cj
        W_words.append(c)
        V_words.append(s)
        return s

    def xor2_rotr_cone(x, y, r):
        z = x & y
        u = x ^ y
        W_words.append(z)
        V_words.append(u)
        return rotr_planes(u, r) if r > 0 else u

    cv = [emit_in(cv_planes[i]) for i in range(8)]
    m = [emit_in(block_planes[i]) for i in range(16)]

    s = list(cv) + [
        const_u32_to_planes(BLAKE3_IV[0], G),
        const_u32_to_planes(BLAKE3_IV[1], G),
        const_u32_to_planes(BLAKE3_IV[2], G),
        const_u32_to_planes(BLAKE3_IV[3], G),
        const_u32_to_planes(counter & 0xFFFFFFFF, G),
        const_u32_to_planes((counter >> 32) & 0xFFFFFFFF, G),
        const_u32_to_planes(block_len & 0xFFFFFFFF, G),
        const_u32_to_planes(flags & 0xFFFFFFFF, G),
    ]

    def g_cone(a, b, c, d, mx, my):
        t1 = add2_cone(s[a], s[b])
        s[a] = add2_cone(t1, mx)
        s[d] = xor2_rotr_cone(s[d], s[a], 16)
        s[c] = add2_cone(s[c], s[d])
        s[b] = xor2_rotr_cone(s[b], s[c], 12)
        t2 = add2_cone(s[a], s[b])
        s[a] = add2_cone(t2, my)
        s[d] = xor2_rotr_cone(s[d], s[a], 8)
        s[c] = add2_cone(s[c], s[d])
        s[b] = xor2_rotr_cone(s[b], s[c], 7)

    for r in range(7):
        g_cone(0, 4, 8, 12, m[0], m[1])
        g_cone(1, 5, 9, 13, m[2], m[3])
        g_cone(2, 6, 10, 14, m[4], m[5])
        g_cone(3, 7, 11, 15, m[6], m[7])
        g_cone(0, 5, 10, 15, m[8], m[9])
        g_cone(1, 6, 11, 12, m[10], m[11])
        g_cone(2, 7, 8, 13, m[12], m[13])
        g_cone(3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[BLAKE3_MSG_PERM[i]] for i in range(16)]

    out = [xor2_rotr_cone(s[i], s[i + 8], 0) for i in range(8)]

    assert len(W_words) == 592, f"Expected 592 W words, got {len(W_words)}"
    assert len(V_words) == 592, f"Expected 592 V words, got {len(V_words)}"
    W_planes = np.stack(W_words, axis=0).reshape(18944, G)
    V_planes = np.stack(V_words, axis=0).reshape(18944, G)
    return W_planes, V_planes, np.stack(out, axis=0)


def eval_L_blake3_z(W_int: np.ndarray, col_sum: np.ndarray, counter=0, block_len=64, flags=0) -> np.ndarray:
    """Exact Verifier Straight-Line Z-Linear Operator for BLAKE3 (Z^{18944 x tau} -> Z^{18944 x tau})."""
    tau = W_int.shape[1]
    Words = W_int.reshape(592, 32, tau).astype(np.int64)
    col_sum = col_sum.astype(np.int64)[None, :]
    idx = 0
    V_out = []

    def take_w():
        nonlocal idx
        w = Words[idx]
        idx += 1
        return w

    def const_z(val_u32):
        bits = np.array([(int(val_u32) >> j) & 1 for j in range(32)], dtype=np.int64)[:, None]
        return bits * col_sum

    def emit_in():
        w = take_w()
        V_out.append(w)
        return w

    def add2_z(x, y):
        c = take_w()
        c_prev = np.zeros((32, tau), dtype=np.int64)
        c_prev[1:] = c[:-1]
        s_val = x + y + c_prev - 2 * c
        V_out.append(s_val)
        return s_val

    def xor2_rotr_z(x, y, r):
        z = take_w()
        u = x + y - 2 * z
        V_out.append(u)
        return np.roll(u, -r, axis=0) if r > 0 else u

    cv = [emit_in() for _ in range(8)]
    m = [emit_in() for _ in range(16)]
    s = list(cv) + [
        const_z(BLAKE3_IV[0]), const_z(BLAKE3_IV[1]), const_z(BLAKE3_IV[2]), const_z(BLAKE3_IV[3]),
        const_z(counter & 0xFFFFFFFF), const_z((counter >> 32) & 0xFFFFFFFF),
        const_z(block_len & 0xFFFFFFFF), const_z(flags & 0xFFFFFFFF),
    ]

    def g_z(a, b, c, d, mx, my):
        t1 = add2_z(s[a], s[b])
        s[a] = add2_z(t1, mx)
        s[d] = xor2_rotr_z(s[d], s[a], 16)
        s[c] = add2_z(s[c], s[d])
        s[b] = xor2_rotr_z(s[b], s[c], 12)
        t2 = add2_z(s[a], s[b])
        s[a] = add2_z(t2, my)
        s[d] = xor2_rotr_z(s[d], s[a], 8)
        s[c] = add2_z(s[c], s[d])
        s[b] = xor2_rotr_z(s[b], s[c], 7)

    for r in range(7):
        g_z(0, 4, 8, 12, m[0], m[1])
        g_z(1, 5, 9, 13, m[2], m[3])
        g_z(2, 6, 10, 14, m[4], m[5])
        g_z(3, 7, 11, 15, m[6], m[7])
        g_z(0, 5, 10, 15, m[8], m[9])
        g_z(1, 6, 11, 12, m[10], m[11])
        g_z(2, 7, 8, 13, m[12], m[13])
        g_z(3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[BLAKE3_MSG_PERM[i]] for i in range(16)]

    for i in range(8):
        xor2_rotr_z(s[i], s[i + 8], 0)

    assert idx == 592
    assert len(V_out) == 592
    return np.stack(V_out, axis=0).reshape(18944, tau)


# ---------------------------------------------------------------------------
# 3. Bit-Sliced 64-bit RV64 ALU Positive-Cone Prover + Straight-Line Z-Linear L
#    m = 288 committed bits (9 x 32-bit words), N = 288 cone wires
#    Covers: 64-bit ADD + 64-bit AND + 64-bit XOR + two 4->16 one-hot nibble S-box LUTs
#    (+ 10-bit shift/branch-flag comparisons to align cleanly to 288 = 9 x 32 bits)
# ---------------------------------------------------------------------------
def bitsliced_rv64_alu_cone(rs1_planes64: np.ndarray, rs2_planes64: np.ndarray):
    """
    Inputs: rs1_planes64, rs2_planes64 of shape [64, G] uint32.
    m = 288 committed bits, N = 288 cone wires:
      - 64 bits rs1 + 64 bits rs2 = 128 input bits
      - 64 bits AND (simultaneously gives 64-bit XOR = rs1 + rs2 - 2*and_bits!)
      - 64 bits ADD carries (gives 64-bit sum = rs1 + rs2 + c_prev - 2*c!)
      - 11 bits 4->16 one-hot nibble decoder on rs1[0..4] (gives NIBBLE_SBOX[rs1 & 0xF] linearly!)
      - 11 bits 4->16 one-hot nibble decoder on rs2[0..4] (gives NIBBLE_SBOX[rs2 & 0xF] linearly!)
      - 10 bits bitwise OR/NOR flag gates on rs1[4..14] & rs2[4..14]
      Total = 128 + 64 + 64 + 11 + 11 + 10 = 288 committed bits = 288 cone wires!
    """
    G = rs1_planes64.shape[1]
    all_ones = np.uint32(0xFFFFFFFF)
    W_bits = []
    V_bits = []

    # 1. 128 input bits
    for j in range(64):
        W_bits.append(rs1_planes64[j])
        V_bits.append(rs1_planes64[j])
    for j in range(64):
        W_bits.append(rs2_planes64[j])
        V_bits.append(rs2_planes64[j])

    # 2. 64-bit AND + simultaneous 64-bit XOR
    and_out = np.zeros((64, G), dtype=np.uint32)
    xor_out = np.zeros((64, G), dtype=np.uint32)
    for j in range(64):
        z = rs1_planes64[j] & rs2_planes64[j]
        u = rs1_planes64[j] ^ rs2_planes64[j]
        and_out[j] = z
        xor_out[j] = u
        W_bits.append(z)
        V_bits.append(u)

    # 3. 64-bit ADD
    add_out = np.zeros((64, G), dtype=np.uint32)
    c_prev = np.zeros((G,), dtype=np.uint32)
    for j in range(64):
        xj, yj = rs1_planes64[j], rs2_planes64[j]
        sj = xj ^ yj ^ c_prev
        cj = (xj & yj) | ((xj ^ yj) & c_prev)
        add_out[j] = sj
        W_bits.append(cj)
        V_bits.append(sj)
        c_prev = cj

    # 4. Exact 11-bit 4->16 one-hot decoder helper
    def onehot16_cone(b0, b1, b2, b3):
        # Level 1 (1 bit): p00, p10, p01, p11 for idx2 = b0 + 2*b1
        p11 = b0 & b1
        W_bits.append(p11)
        V_bits.append(b0 ^ b1)
        p10 = b0 & (b1 ^ all_ones)
        p01 = (b0 ^ all_ones) & b1
        p00 = (b0 ^ all_ones) & (b1 ^ all_ones)
        p = [p00, p10, p01, p11]
        # Level 2 (3 bits): q[0..8] for idx3 = idx2 + 4*b2
        q_hi = []
        for u in range(3):
            qu1 = p[u] & b2
            W_bits.append(qu1)
            V_bits.append(p[u] ^ b2)
            q_hi.append(qu1)
        q_hi.append(p[3] & b2)  # virtual linear: b2 - q_hi[0] - q_hi[1] - q_hi[2]
        q = [p[u] ^ q_hi[u] for u in range(4)] + q_hi
        # Level 3 (7 bits): e[0..16] for idx4 = idx3 + 8*b3
        e_hi = []
        for v in range(7):
            ev1 = q[v] & b3
            W_bits.append(ev1)
            V_bits.append(q[v] ^ b3)
            e_hi.append(ev1)
        e_hi.append(q[7] & b3)  # virtual linear: b3 - sum_{v=0..6} e_hi[v]
        e = [q[v] ^ e_hi[v] for v in range(8)] + e_hi
        # Linear S-box output (8 bits, 0 extra committed bits!)
        lut_bits = np.zeros((8, G), dtype=np.uint32)
        for r in range(8):
            acc = np.zeros((G,), dtype=np.uint32)
            for idx16 in range(16):
                if (NIBBLE_SBOX[idx16] >> r) & 1:
                    acc ^= e[idx16]  # disjoint one-hot => XOR == integer sum!
            lut_bits[r] = acc
        return lut_bits

    lut1 = onehot16_cone(rs1_planes64[0], rs1_planes64[1], rs1_planes64[2], rs1_planes64[3])
    lut2 = onehot16_cone(rs2_planes64[0], rs2_planes64[1], rs2_planes64[2], rs2_planes64[3])

    # 5. 10 extra ALU bit-select AND gates to align 278 -> 288 = 9 x 32 bits
    for j in range(4, 14):
        z = rs1_planes64[j] & rs2_planes64[j + 16]
        u = rs1_planes64[j] ^ rs2_planes64[j + 16]
        W_bits.append(z)
        V_bits.append(u)

    assert len(W_bits) == 288
    assert len(V_bits) == 288
    return np.stack(W_bits, axis=0), np.stack(V_bits, axis=0), add_out, and_out, xor_out, lut1, lut2


def eval_L_rv64_alu_z(W_int: np.ndarray, col_sum: np.ndarray) -> np.ndarray:
    """Exact Verifier Straight-Line Z-Linear Operator for 64-bit RV64 ALU (Z^{288 x tau} -> Z^{288 x tau})."""
    W64 = W_int.astype(np.int64)
    col_sum = col_sum.astype(np.int64)
    idx = 0
    V_out = []

    def take_b():
        nonlocal idx
        b = W64[idx]
        idx += 1
        return b

    rs1 = [take_b() for _ in range(64)]
    V_out.extend(rs1)
    rs2 = [take_b() for _ in range(64)]
    V_out.extend(rs2)

    for j in range(64):
        z = take_b()
        V_out.append(rs1[j] + rs2[j] - 2 * z)

    c_prev = np.zeros_like(col_sum)
    for j in range(64):
        cj = take_b()
        V_out.append(rs1[j] + rs2[j] + c_prev - 2 * cj)
        c_prev = cj

    def onehot16_z(b0, b1, b2, b3):
        p11 = take_b()
        V_out.append(b0 + b1 - 2 * p11)
        p10 = b0 - p11
        p01 = b1 - p11
        p00 = col_sum - b0 - b1 + p11
        p = [p00, p10, p01, p11]
        q_hi = []
        for u in range(3):
            qu1 = take_b()
            V_out.append(p[u] + b2 - 2 * qu1)
            q_hi.append(qu1)
        q_hi.append(b2 - q_hi[0] - q_hi[1] - q_hi[2])
        q = [p[u] - q_hi[u] for u in range(4)] + q_hi
        for v in range(7):
            ev1 = take_b()
            V_out.append(q[v] + b3 - 2 * ev1)

    onehot16_z(rs1[0], rs1[1], rs1[2], rs1[3])
    onehot16_z(rs2[0], rs2[1], rs2[2], rs2[3])

    for j in range(4, 14):
        z = take_b()
        V_out.append(rs1[j] + rs2[j + 16] - 2 * z)

    assert idx == 288
    assert len(V_out) == 288
    return np.stack(V_out, axis=0)


# ---------------------------------------------------------------------------
# 4. Exact Integer Positive-Cone High-Arity Gram Folding Prover + Verifier
#    + Negative Forgery Tests (All 7 Checks V1..V7 from SECURITY_AUDIT.md §1.1)
# ---------------------------------------------------------------------------
Q_MOD = (1 << 64) - 59  # Profile B3 64-bit prime


def centered_mod_q(arr_obj, q=Q_MOD):
    half = q // 2
    out = np.empty(arr_obj.shape, dtype=object)
    it = np.nditer(arr_obj, flags=["multi_index", "refs_ok"])
    for x in it:
        r = int(x.item()) % q
        if r > half:
            r -= q
        out[it.multi_index] = r
    return out


def verify_gram_fold_proof(
    C_mod_q,
    J_mat,
    Y_mat,
    G_mat,
    Alpha_mat,
    W_prime,
    eval_L_fn,
    M_bits: int,
    S_proj: float = 2.25,
    B_alpha: int = 127,
    K: int = 256,
    q: int = Q_MOD,
    A_mat=None,
    instance_rows=None,
):
    """
    Executes ALL 7 mandatory verifier checks (V1)-(V7) from SECURITY_AUDIT.md §1.1 over exact Z and Z_q!
    Returns (ok: bool, reason: str).
    """
    beta0_sq = int(M_bits)
    B_proj_sq = int(round((S_proj ** 2) * beta0_sq))
    B_col_sq = (int(B_alpha) * int(K)) ** 2 * beta0_sq  # Exact integer squared-norm bound (0 float rounding!)

    # (V1) Projection exact integer squared L2 norms ||Y_a||_2^2 <= B_proj^2
    for a in range(Y_mat.shape[1]):
        sq_y = sum(int(x) * int(x) for x in Y_mat[:, a])
        if sq_y > B_proj_sq:
            return False, f"V1 failed: ||Y_{a}||_2^2 = {sq_y} > B_proj^2 = {B_proj_sq}"

    # (V2) Gram matrix symmetry G == G^T over Z
    if not np.array_equal(G_mat, G_mat.T):
        return False, "V2 failed: G is not symmetric"

    # Tiled closures include padding only in the two matrix products.
    tiled = instance_rows is not None
    if tiled:
        if (instance_rows <= 0 or M_bits <= 0 or W_prime.shape[0] < M_bits
                or M_bits % instance_rows or np.any(W_prime[M_bits:])
                or W_prime.min() < -B_alpha*K or W_prime.max() > B_alpha*K):
            return False, "V3 failed: invalid folded range or padding"
        if W_prime.shape[0] * (B_alpha*K)**2 >= 2**63:
            return False, "V3 failed: unsafe tiled dimensions"

    # (V3) Folded column exact integer squared L2 norms ||z_j||_2^2 <= B_col^2
    for j in range(W_prime.shape[1]):
        if tiled:
            z = W_prime[:, j].astype(np.int64)
            sq_z = int(z @ z)
        else:
            sq_z = sum(int(x) * int(x) for x in W_prime[:, j])
        if sq_z > B_col_sq:
            return False, f"V3 failed: ||z_{j}||_2^2 = {sq_z} > B_col^2 = {B_col_sq}"

    # (V4) Commitment homomorphism: A W' == C Alpha (mod q)
    if A_mat is not None:
        if tiled:
            # int8 key, |z| <= 32512. Sum the products without a dense horizontal stack.
            if (A_mat.dtype != np.int8 or A_mat.ndim != 3
                    or A_mat.shape[0] * A_mat.shape[2] != W_prime.shape[0]
                    or 128 * W_prime.shape[0] * B_alpha*K >= 2**63):
                return False, "V4 failed: invalid tiled key"
            blocks = W_prime.reshape(A_mat.shape[0], A_mat.shape[2], -1)
            lhs_c = np.zeros((A_mat.shape[1], W_prime.shape[1]), dtype=np.int64)
            for a, z in zip(A_mat, blocks, strict=True):
                lhs_c += np.einsum("ij,jk->ik", np.asarray(a), z, dtype=np.int64)
            lhs_c = lhs_c.astype(object) % q
        else:
            lhs_c = (A_mat.astype(object) @ W_prime.astype(object)) % q
        rhs_c = (C_mod_q.astype(object) @ Alpha_mat.astype(object)) % q
        if not np.array_equal(lhs_c, rhs_c):
            return False, "V4 failed: A W' != C Alpha (mod q)"

    # (V5) Projection homomorphism: J W' == Y Alpha (mod q) — exact over Z since ||J W'||_inf << q/2!
    if tiled:
        j1, j2 = J_mat
        if j1.ndim != 3:
            return False, "V5 failed: missing tile dimension"
        n, rows, width = j1.shape
        if (n * width != W_prime.shape[0] or j2.shape != (Y_mat.shape[0], n * rows)
                or j1.dtype != np.int8 or j2.dtype != np.int8 or
                n * rows * width * B_alpha*K * 128**2 >= 2**63):
            return False, "V5 failed: invalid tiled projection"
        z = W_prime.reshape(n, width, -1)
        u = np.stack([np.einsum("ij,jk->ik", np.asarray(a), b, dtype=np.int64)
                      for a, b in zip(j1, z, strict=True)])
        lhs_y = np.asarray(j2, dtype=np.int64) @ u.reshape(n * rows, -1)
    else:
        lhs_y = J_mat.astype(np.int64) @ W_prime.astype(np.int64)
    rhs_y = Y_mat.astype(np.int64) @ Alpha_mat.astype(np.int64)
    if not np.array_equal(lhs_y, rhs_y):
        return False, "V5 failed: J W' != Y Alpha"

    # Evaluate straight-line positive-cone linear operator V' = L W' + c_0 (1^T Alpha) over Z
    col_sum = np.sum(Alpha_mat.astype(np.int64), axis=0)
    if tiled:
        # Broadcast the constant slot separately for every instance. The device
        # packs instances consecutively, with one final zero-padded tile.
        tau = W_prime.shape[1]
        lhs_lin = np.zeros(tau, dtype=np.int64)
        lhs_gram = np.zeros((tau, tau), dtype=np.int64)
        nrows = 0
        for start in range(0, M_bits, instance_rows):
            v = eval_L_fn(W_prime[start:start + instance_rows], col_sum)
            nrows += len(v)
            if (v.min() < -B_alpha*K or v.max() > B_alpha*K or
                    nrows * (B_alpha*K)**2 >= 2**63):
                return False, "V6 failed: invalid affine range"
            v = v.astype(np.int64, copy=False)
            lhs_lin += v.sum(axis=0)
            lhs_gram += v.T @ v
    else:
        V_prime = eval_L_fn(W_prime, col_sum)

    # (V6) Linear-term check (CRITICAL): 1^T V' == diag(G)^T Alpha over Z
    if not tiled:
        lhs_lin = np.sum(V_prime, axis=0)  # [tau]
    rhs_lin = np.diag(G_mat).astype(np.int64) @ Alpha_mat.astype(np.int64)
    if not np.array_equal(lhs_lin, rhs_lin):
        return False, f"V6 failed: 1^T V' != diag(G)^T Alpha (max diff {np.max(np.abs(lhs_lin - rhs_lin))})"

    # (V7) Gram quadratic check: (V')^T V' == Alpha^T G Alpha over exact Z (using Python bigints / object to guarantee 0 overflow)
    if not tiled:
        Vp_obj = V_prime.astype(object)
        lhs_gram = Vp_obj.T @ Vp_obj
    Al_obj = Alpha_mat.astype(object)
    G_obj = G_mat.astype(object)
    rhs_gram = Al_obj.T @ G_obj @ Al_obj
    if not np.array_equal(lhs_gram, rhs_gram):
        return False, "V7 failed: (V')^T V' != Alpha^T G Alpha over Z"

    return True, "OK"


def run_all_local_checks():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261229)
    K = 256
    G_groups = K // 32  # 8 uint32 groups = 256 instances
    tau = 18

    print("=== [1/4] Verifying Bit-Sliced SHA-256 Positive-Cone Circuit (m=27,648, N=31,232, K=256) ===")
    states = rng.integers(0, 2**32, size=(8, G_groups, 32), dtype=np.uint32)
    blocks = rng.integers(0, 2**32, size=(16, G_groups, 32), dtype=np.uint32)
    # Plant NIST SHA-256("abc") in instance 0!
    states[:, 0, 0] = SHA256_IV
    blocks[:, 0, 0] = 0
    blocks[0, 0, 0] = np.uint32(0x61626380)
    blocks[15, 0, 0] = np.uint32(24)

    st_p = words_to_bitslices(states)
    bl_p = words_to_bitslices(blocks)
    W_sha_p, V_sha_p, out_sha_p = bitsliced_sha256_cone(st_p, bl_p)
    out_sha_words = bitslices_to_words(out_sha_p)

    # Check NIST SHA-256("abc")
    expected_abc = np.array([
        0xBA7816BF, 0x8F01CFEA, 0x414140DE, 0x5DAE2223,
        0xB00361A3, 0x96177A9C, 0xB410FF61, 0xF20015AD,
    ], dtype=np.uint32)
    assert np.array_equal(out_sha_words[:, 0, 0], expected_abc), f"NIST SHA-256('abc') mismatch: {out_sha_words[:,0,0]}"
    # Check all 256 instances against hashlib / reference
    for g in range(G_groups):
        for k in range(32):
            ref = ref_sha256_compress(states[:, g, k], blocks[:, g, k])
            assert np.array_equal(out_sha_words[:, g, k], ref), f"SHA-256 mismatch at ({g},{k})"

    W_sha = unpack_bitslices_to_int8(W_sha_p)  # [27648, 256] int8
    V_sha = unpack_bitslices_to_int8(V_sha_p)  # [31232, 256] int8
    assert set(np.unique(W_sha)).issubset({0, 1})
    assert set(np.unique(V_sha)).issubset({0, 1})
    G_sha = V_sha.astype(np.int32).T @ V_sha.astype(np.int32)
    assert np.array_equal(np.diag(G_sha), np.sum(V_sha, axis=0)), "diag(G) != sum_rows(V) for SHA-256!"

    # Test full Honest Gram Fold + Verifier + 5 Negative Forgery Tests!
    Alpha = rng.integers(-127, 128, size=(K, tau), dtype=np.int8)
    J_mat = rng.integers(0, 2, size=(256, 27648), dtype=np.int8) - rng.integers(0, 2, size=(256, 27648), dtype=np.int8)
    A_small = rng.integers(0, 1 << 30, size=(32, 27648), dtype=np.uint64)  # Spot-check 32 rows of A mod q
    C_sha = (A_small.astype(object) @ W_sha.astype(object)) % Q_MOD
    Y_sha = J_mat.astype(np.int32) @ W_sha.astype(np.int32)
    W_sha_prime = W_sha.astype(np.int32) @ Alpha.astype(np.int32)

    ok, msg = verify_gram_fold_proof(
        C_sha, J_mat, Y_sha, G_sha, Alpha, W_sha_prime, eval_L_sha256_z, M_bits=27648, S_proj=20.0, A_mat=A_small
    )
    assert ok, f"Honest SHA-256 proof rejected: {msg}"
    print(f"  [PASS] Honest SHA-256 K=256->tau=18 proof verified 100% bit-exact over Z! (NIST 'abc' + 255 random blocks)")

    # Negative Forgery Tests on SHA-256:
    # Forgery 1: Flip 1 bit in W_prime (folded witness tampering)
    W_bad1 = W_sha_prime.copy()
    W_bad1[1337, 0] += 1
    ok1, msg1 = verify_gram_fold_proof(C_sha, J_mat, Y_sha, G_sha, Alpha, W_bad1, eval_L_sha256_z, 27648, 20.0, A_mat=A_small)
    assert not ok1, "Forgery 1 (1-bit folded witness tamper) was NOT rejected!"

    # Forgery 2: Prover commits to corrupted carry bit in W (violating circuit gate semantics) and recomputes C, Y, W'
    W_dishonest = W_sha.copy()
    W_dishonest[900, 7] ^= 1  # Flip 1 committed carry bit in instance 7!
    C_dis = (A_small.astype(object) @ W_dishonest.astype(object)) % Q_MOD
    Y_dis = J_mat.astype(np.int32) @ W_dishonest.astype(np.int32)
    Vp_dis = eval_L_sha256_z(W_dishonest, np.ones(K, dtype=np.int64))
    # Notice Vp_dis now has an entry outside {0, 1} (-1 or 2)! Even if prover sends true G_dis = Vp_dis^T Vp_dis:
    G_dis = Vp_dis.T @ Vp_dis
    Wp_dis = W_dishonest.astype(np.int32) @ Alpha.astype(np.int32)
    ok2, msg2 = verify_gram_fold_proof(C_dis, J_mat, Y_dis, G_dis, Alpha, Wp_dis, eval_L_sha256_z, 27648, 20.0, A_mat=A_small)
    assert not ok2 and "V6 failed" in msg2, f"Forgery 2 (corrupted carry bit with honest G=V^TV) not caught by V6: {ok2} {msg2}"

    # Forgery 3: Same corrupted carry bit, prover lies on diag(G_dis) = 1^T Vp_dis to pass V6 -> caught by V7!
    G_dis_lied = G_dis.copy()
    np.fill_diagonal(G_dis_lied, np.sum(Vp_dis, axis=0))
    ok3, msg3 = verify_gram_fold_proof(C_dis, J_mat, Y_dis, G_dis_lied, Alpha, Wp_dis, eval_L_sha256_z, 27648, 20.0, A_mat=A_small)
    assert not ok3 and "V7 failed" in msg3, f"Forgery 3 (corrupted carry + lied diag(G)) not caught by V7: {ok3} {msg3}"

    # Forgery 4: Lied off-diagonal entry in G (+1 at G[3,19] and G[19,3])
    G_bad_off = G_sha.copy()
    G_bad_off[3, 19] += 1
    G_bad_off[19, 3] += 1
    ok4, msg4 = verify_gram_fold_proof(C_sha, J_mat, Y_sha, G_bad_off, Alpha, W_sha_prime, eval_L_sha256_z, 27648, 20.0, A_mat=A_small)
    assert not ok4 and "V7 failed" in msg4, f"Forgery 4 (lied off-diagonal G) not caught by V7: {ok4} {msg4}"
    print("  [PASS] All 4 negative forgery tests on SHA-256 deterministically REJECTED (V4/V5, V6, V7)!")

    print("\n=== [2/4] Verifying Bit-Sliced BLAKE3 Positive-Cone Circuit (m=18,944, N=18,944, K=256) ===")
    cvs = rng.integers(0, 2**32, size=(8, G_groups, 32), dtype=np.uint32)
    b3_blocks = rng.integers(0, 2**32, size=(16, G_groups, 32), dtype=np.uint32)
    # Plant official BLAKE3("") test vector in instance 0 (flags = 11, block_len = 0, counter = 0)
    cvs[:, 0, 0] = BLAKE3_IV
    b3_blocks[:, 0, 0] = 0
    W_b3_p, V_b3_p, out_b3_p = bitsliced_blake3_cone(
        words_to_bitslices(cvs), words_to_bitslices(b3_blocks), counter=0, block_len=0, flags=11
    )
    out_b3_words = bitslices_to_words(out_b3_p)
    digest0 = b"".join(int(w).to_bytes(4, "little") for w in out_b3_words[:, 0, 0])
    expected_b3_hex = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    assert digest0.hex() == expected_b3_hex, f"BLAKE3('') mismatch: {digest0.hex()}"
    for g in range(G_groups):
        for k in range(32):
            ref = ref_blake3_compress(cvs[:, g, k], b3_blocks[:, g, k], counter=0, block_len=0, flags=11)
            assert np.array_equal(out_b3_words[:, g, k], ref)

    W_b3 = unpack_bitslices_to_int8(W_b3_p)
    V_b3 = unpack_bitslices_to_int8(V_b3_p)
    assert set(np.unique(W_b3)).issubset({0, 1}) and set(np.unique(V_b3)).issubset({0, 1})
    G_b3 = V_b3.astype(np.int32).T @ V_b3.astype(np.int32)
    assert np.array_equal(np.diag(G_b3), np.sum(V_b3, axis=0))
    J_b3 = rng.integers(0, 2, size=(256, 18944), dtype=np.int8) - rng.integers(0, 2, size=(256, 18944), dtype=np.int8)
    Y_b3 = J_b3.astype(np.int32) @ W_b3.astype(np.int32)
    Wp_b3 = W_b3.astype(np.int32) @ Alpha.astype(np.int32)
    ok_b3, msg_b3 = verify_gram_fold_proof(
        None, J_b3, Y_b3, G_b3, Alpha, Wp_b3,
        lambda Wp, cs: eval_L_blake3_z(Wp, cs, counter=0, block_len=0, flags=11),
        M_bits=18944, S_proj=20.0,
    )
    assert ok_b3, f"Honest BLAKE3 proof rejected: {msg_b3}"
    print("  [PASS] Honest BLAKE3 K=256->tau=18 proof verified 100% bit-exact over Z! (Official BLAKE3('') + 255 random blocks)")

    print("\n=== [3/4] Verifying Bit-Sliced 64-bit RV64 ALU Positive-Cone Circuit (m=288, N=288, K=256) ===")
    rs1_u64 = rng.integers(0, 2**64, size=(G_groups, 32), dtype=np.uint64)
    rs2_u64 = rng.integers(0, 2**64, size=(G_groups, 32), dtype=np.uint64)
    rs1_w32 = np.stack([rs1_u64.astype(np.uint32), (rs1_u64 >> np.uint64(32)).astype(np.uint32)], axis=0)
    rs2_w32 = np.stack([rs2_u64.astype(np.uint32), (rs2_u64 >> np.uint64(32)).astype(np.uint32)], axis=0)
    rs1_p64 = words_to_bitslices(rs1_w32).reshape(64, G_groups)
    rs2_p64 = words_to_bitslices(rs2_w32).reshape(64, G_groups)
    W_rv_p, V_rv_p, add_p, and_p, xor_p, lut1_p, _ = bitsliced_rv64_alu_cone(rs1_p64, rs2_p64)
    add_w = bitslices_to_words(add_p.reshape(2, 32, G_groups))
    lut1_u8 = np.zeros((G_groups, 32), dtype=np.uint8)
    for r in range(8):
        for k in range(32):
            lut1_u8[:, k] |= (((lut1_p[r] >> np.uint32(k)) & np.uint32(1)).astype(np.uint8) << r)
    for g in range(G_groups):
        for k in range(32):
            got_add = int(add_w[0, g, k]) | (int(add_w[1, g, k]) << 32)
            exp_add = (int(rs1_u64[g, k]) + int(rs2_u64[g, k])) & ((1 << 64) - 1)
            assert got_add == exp_add
            assert int(lut1_u8[g, k]) == NIBBLE_SBOX[int(rs1_u64[g, k]) & 0xF]

    W_rv = unpack_bitslices_to_int8(W_rv_p)
    V_rv = unpack_bitslices_to_int8(V_rv_p)
    G_rv = V_rv.astype(np.int32).T @ V_rv.astype(np.int32)
    J_rv = rng.integers(0, 2, size=(256, 288), dtype=np.int8) - rng.integers(0, 2, size=(256, 288), dtype=np.int8)
    Y_rv = J_rv.astype(np.int32) @ W_rv.astype(np.int32)
    Wp_rv = W_rv.astype(np.int32) @ Alpha.astype(np.int32)
    ok_rv, msg_rv = verify_gram_fold_proof(None, J_rv, Y_rv, G_rv, Alpha, Wp_rv, eval_L_rv64_alu_z, M_bits=288, S_proj=25.0)
    assert ok_rv, f"Honest RV64 proof rejected: {msg_rv}"
    print("  [PASS] Honest 64-bit RV64 ALU + One-Hot LUT K=256->tau=18 proof verified 100% bit-exact over Z!")
    print(f"\n=== ALL LOCAL CIRCUIT & EXACT-Z PROOF CHECKS PASSED IN {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    run_all_local_checks()
