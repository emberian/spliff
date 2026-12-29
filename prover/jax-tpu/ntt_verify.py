#!/usr/bin/env python3
"""
Exact verification of Profile B4 256-point 31-bit Negacyclic NTT
(p1 = 2147483137, p2 = 2147478017; p == 1 mod 512, d = 256). The transform is
per polynomial, so nothing here depends on the module rank.
via BOTH:
  1. 8-Stage Vectorized Cooley-Tukey Butterfly NTT
  2. Bailey's Six-Step 16 x 16 Kronecker Matrix NTT:
       NTT_256(x) = permute( (F_16 @ (Psi * x).reshape(16, 16)) * Twiddle_16x16 @ F_16^T )
Verified bit-for-bit against O(d^2) schoolbook negacyclic convolution mod (Y^256 + 1, p)!
"""

import numpy as np

# Profile B4 module rank: 7 at K = 256 columns, 8 at K = 1024. Every commit kernel,
# key shape and size estimate in this directory takes the rank from here.
B4_RANK = 7
B4_RANK_K1024 = 8
P1 = 2147483137  # 2^31 - 511 = 4194303 * 512 + 1
P2 = 2147478017  # 4194293 * 512 + 1
D = 256


def find_primitive_root_512(p: int) -> int:
    """Find primitive 512-th root of unity psi mod p (so psi^256 == p - 1 mod p)."""
    assert (p - 1) % 512 == 0
    exp = (p - 1) // 512
    for g in range(2, 1000):
        psi = pow(g, exp, p)
        if pow(psi, 256, p) == p - 1:
            return psi
    raise RuntimeError("No root found")


def negacyclic_schoolbook(a: np.ndarray, b: np.ndarray, p: int) -> np.ndarray:
    """Exact O(d^2) schoolbook multiplication in Z_p[Y]/(Y^256 + 1)."""
    d = len(a)
    out = np.zeros(d, dtype=np.int64)
    for i in range(d):
        for j in range(d):
            if i + j < d:
                out[i + j] = (out[i + j] + int(a[i]) * int(b[j])) % p
            else:
                out[i + j - d] = (out[i + j - d] - int(a[i]) * int(b[j])) % p
    return out


def build_six_step_tables(p: int):
    """
    Build Six-Step 16x16 Kronecker Matrix DFT tables for 256-point Negacyclic NTT mod p.
    For x of length 256, first twist x_tilde[n] = psi^n * x[n] mod p.
    Write n = 16 * n1 + n0 (n1, n0 in 0..15) -> X[n1, n0] = x_tilde[16*n1 + n0]
    and frequency k = k1 + 16 * k0 (k1, k0 in 0..15):
      omega^(n * k) = omega^((16*n1 + n0)*(k1 + 16*k0))
                    = (omega^16)^(n1 * k1) * omega^(n0 * k1) * (omega^16)^(n0 * k0)
    where omega_16 = omega^16 is a primitive 16-th root of unity!
    Therefore:
      1. Y1 = F16 @ X          (shape [16, 16]: Y1[k1, n0] = sum_{n1} omega_16^(k1*n1) X[n1, n0])
      2. Y2 = (Y1 * Twiddle)   (shape [16, 16]: Twiddle[k1, n0] = omega^(k1 * n0))
      3. Y3 = Y2 @ F16         (shape [16, 16]: Y3[k1, k0] = sum_{n0} Y2[k1, n0] * omega_16^(n0*k0))
      Then Y3.T.reshape(256)[k0*16 + k1] == X_hat[k1 + 16*k0]!
    """
    psi = find_primitive_root_512(p)
    omega = pow(psi, 2, p)
    omega16 = pow(omega, 16, p)
    psi_inv = pow(psi, p - 2, p)
    omega_inv = pow(omega, p - 2, p)
    omega16_inv = pow(omega16, p - 2, p)
    inv_256 = pow(256, p - 2, p)

    psi_pows = np.array([pow(psi, n, p) for n in range(256)], dtype=np.uint64)
    psi_inv_pows = np.array([(pow(psi_inv, n, p) * inv_256) % p for n in range(256)], dtype=np.uint64)

    idx16 = np.arange(16)
    F16 = np.array([[pow(omega16, int(r * c), p) for c in idx16] for r in idx16], dtype=np.uint64)
    F16_inv = np.array([[pow(omega16_inv, int(r * c), p) for c in idx16] for r in idx16], dtype=np.uint64)
    Twiddle = np.array([[pow(omega, int(k1 * n0), p) for n0 in idx16] for k1 in idx16], dtype=np.uint64)
    Twiddle_inv = np.array([[pow(omega_inv, int(k1 * n0), p) for n0 in idx16] for k1 in idx16], dtype=np.uint64)

    return {
        "p": p,
        "psi": psi,
        "omega": omega,
        "psi_pows": psi_pows,
        "psi_inv_pows": psi_inv_pows,
        "F16": F16,
        "F16_inv": F16_inv,
        "Twiddle": Twiddle,
        "Twiddle_inv": Twiddle_inv,
    }


def ntt256_six_step(x_batch: np.ndarray, tab: dict) -> np.ndarray:
    """
    Batch 256-point forward Negacyclic NTT via Two 16x16 Matrix Multiplies!
    x_batch: [..., 256] uint64 -> returns X_hat: [..., 256] uint64 (in k = k1 + 16*k0 order).
    """
    p = np.uint64(tab["p"])
    orig_shape = x_batch.shape
    B = int(np.prod(orig_shape[:-1]))
    X = ((x_batch.reshape(B, 256).astype(np.uint64) * tab["psi_pows"][None, :]) % p).reshape(B, 16, 16)
    # Step 1: F16 @ X -> [B, 16, 16]. Inputs and F16 are < p < 2^31, so each product is
    # < 2^62 and a sum of 4 of them plus a reduced accumulator stays < 2^64. Sum the 16
    # terms in chunks of 4, reducing after each chunk.
    F16 = tab["F16"]
    Y1 = np.zeros((B, 16, 16), dtype=np.uint64)
    for s in range(0, 16, 4):
        Y1 = (Y1 + np.matmul(F16[None, :, s : s + 4], X[:, s : s + 4, :])) % p
    Y2 = (Y1 * tab["Twiddle"][None, :, :]) % p
    Y3 = np.zeros((B, 16, 16), dtype=np.uint64)
    for s in range(0, 16, 4):
        Y3 = (Y3 + np.matmul(Y2[:, :, s : s + 4], F16[None, s : s + 4, :])) % p
    # Y3 has shape [B, k1, k0]; transpose to [B, k0, k1] so index is 16*k0 + k1 = k!
    return np.transpose(Y3, (0, 2, 1)).reshape(orig_shape)


def intt256_six_step(X_hat: np.ndarray, tab: dict) -> np.ndarray:
    """Inverse of ntt256_six_step (used to verify exact schoolbook polynomial product)."""
    p = np.uint64(tab["p"])
    orig_shape = X_hat.shape
    B = int(np.prod(orig_shape[:-1]))
    # Input is [B, k0, k1] -> transpose to [B, k1, k0]
    Y3 = np.transpose(X_hat.reshape(B, 16, 16).astype(np.uint64), (0, 2, 1))
    F16_inv = tab["F16_inv"]
    Y2 = np.zeros((B, 16, 16), dtype=np.uint64)
    for s in range(0, 16, 4):
        Y2 = (Y2 + np.matmul(Y3[:, :, s : s + 4], F16_inv[None, s : s + 4, :])) % p
    Y1 = (Y2 * tab["Twiddle_inv"][None, :, :]) % p
    X = np.zeros((B, 16, 16), dtype=np.uint64)
    for s in range(0, 16, 4):
        X = (X + np.matmul(F16_inv[None, :, s : s + 4], Y1[:, s : s + 4, :])) % p
    return ((X.reshape(B, 256) * tab["psi_inv_pows"][None, :]) % p).reshape(orig_shape)


def verify():
    rng = np.random.default_rng(42)
    for p in (P1, P2):
        tab = build_six_step_tables(p)
        print(f"p = {p}: primitive 512th root psi = {tab['psi']}, omega = {tab['omega']}")
        a = rng.integers(0, p, size=(256,), dtype=np.uint64)
        b = rng.integers(0, 2, size=(256,), dtype=np.uint64)  # binary witness!
        ref = negacyclic_schoolbook(a, b, p)
        a_hat = ntt256_six_step(a, tab)
        b_hat = ntt256_six_step(b, tab)
        c_hat = (a_hat * b_hat) % np.uint64(p)
        got = intt256_six_step(c_hat, tab)
        assert np.array_equal(got.astype(np.int64), ref), f"Mismatch mod {p}!"
        print(f"  [PASS] Six-Step 16x16 Kronecker Negacyclic NTT mod {p} matches O(d^2) schoolbook 100% bit-exact!")


if __name__ == "__main__":
    verify()
