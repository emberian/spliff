"""Stage-1 prover kernels as INT8 matrix products.

The prover commits to packed bit planes (INT4 weight planes, activation
planes). Three of its kernels are integer linear maps of those bits, so each is
an exact `int8 x int8 -> int32` product:

* ring commitment: every live 256-bit ring times its key ring in
  Z[X]/(X^256+1), with the 61-bit key split into eight signed byte limbs;
* Gram matrix of 64 super-columns;
* Bin1: a ternary projection of every column.

Sums stay far below 2^31 inside one dispatch; the caller adds dispatches in
int64. Reduction modulo the commitment prime happens on the host after the
limbs are recombined. All-zero rings are never sent to the commitment kernel.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

D = 256
RANK = 7
LIMBS = 8
CHANNELS = RANK * LIMBS
# metal.rs commits at most 128 columns per call.
MAX_COLUMNS = 128


def int8_matmul(a, b):
    """Batched [p, m, k] @ [p, k, n] with int8 operands and an int32 result."""
    return lax.dot_general(
        a.astype(jnp.int8),
        b.astype(jnp.int8),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.int32,
    )


def unpack_bits(words):
    """[..., w] uint32 -> [..., 32 w] int8, bit i of word j at index 32 j + i."""
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits = (words[..., None] >> shifts) & jnp.uint32(1)
    return bits.astype(jnp.int8).reshape(*words.shape[:-1], words.shape[-1] * 32)


def _negacyclic_tables():
    m = np.arange(D)[:, None]
    k = np.arange(D)[None, :]
    return ((k - m) % D).astype(np.int32), np.where(k >= m, 1, -1).astype(np.int8)


@functools.lru_cache(maxsize=None)
def commit_kernel():
    """(packed [p, 8] u32, ring [p], column [p], key [r, 56, 256] i8) -> [128, 56, 256] i32.

    Row `c` of the result for one ring is sum_j bit[j] X^j times key channel c.
    The bit vector becomes its 256 x 256 negacyclic matrix, so the product is
    one [56, 256] @ [256, 256] INT8 GEMM per live ring.
    """
    index, sign = _negacyclic_tables()

    @jax.jit
    def run(packed, ring, column, key):
        bits = unpack_bits(packed)
        shifted = bits[:, index] * sign
        rows = int8_matmul(key[ring], shifted)
        return jax.ops.segment_sum(rows, column, num_segments=MAX_COLUMNS)

    return run


@functools.lru_cache(maxsize=None)
def gram_kernel():
    """packed [64, t] u32 -> [64, 64] i32 inner products of the unpacked rows."""

    @jax.jit
    def run(packed):
        bits = unpack_bits(packed)
        return int8_matmul(bits[None], bits.T[None])[0]

    return run


@functools.lru_cache(maxsize=None)
def bin1_kernel():
    """(packed [k, t] u32, key [256, t, 2] u32) -> [k, 256] i32.

    Key word pairs hold the +1 and -1 positions of each projection row.
    """

    @jax.jit
    def run(packed, key):
        bits = unpack_bits(packed)
        ternary = unpack_bits(key[:, :, 0]) - unpack_bits(key[:, :, 1])
        return int8_matmul(bits[None], ternary.T[None])[0]

    return run


def commit(key, pairs, packed, columns, batch):
    """Limb sums [columns, RANK, LIMBS, D] int64 over the given live rings.

    `key` is a device array [rings, 56, 256]; `pairs` is [p, 2] (column, ring);
    `packed` is [p, 8] uint32.
    """
    assert columns <= MAX_COLUMNS and batch * D * 128 < 2**31
    total = np.zeros((MAX_COLUMNS, CHANNELS, D), np.int64)
    run = commit_kernel()
    for start in range(0, len(pairs), batch):
        part = pairs[start : start + batch]
        words = packed[start : start + batch]
        if len(part) < batch:
            pad = batch - len(part)
            part = np.concatenate([part, np.zeros((pad, 2), part.dtype)])
            words = np.concatenate([words, np.zeros((pad, 8), words.dtype)])
        out = run(
            jnp.asarray(words),
            jnp.asarray(part[:, 1].astype(np.int32)),
            jnp.asarray(part[:, 0].astype(np.int32)),
            key,
        )
        total += np.asarray(out, dtype=np.int64)
    return total[:columns].reshape(columns, RANK, LIMBS, D)


def gram(packed, tile):
    """packed [64, n] uint32 -> [64, 64] int64. All-zero tiles cost nothing."""
    assert tile * 32 < 2**31
    total = np.zeros((64, 64), np.int64)
    run = gram_kernel()
    n = packed.shape[1]
    for start in range(0, n, tile):
        part = packed[:, start : start + tile]
        if not part.any():
            continue
        if part.shape[1] < tile:
            part = np.pad(part, ((0, 0), (0, tile - part.shape[1])))
        total += np.asarray(run(jnp.asarray(part)), dtype=np.int64)
    return total


def bin1(packed, key, tile):
    """packed [k, n] uint32, key [256, n, 2] uint32 -> [k, 256] int64."""
    assert tile * 32 < 2**31
    k, n = packed.shape
    total = np.zeros((k, 256), np.int64)
    run = bin1_kernel()
    for start in range(0, n, tile):
        part = packed[:, start : start + tile]
        if not part.any():
            continue
        rows = key[:, start : start + tile]
        if part.shape[1] < tile:
            pad = tile - part.shape[1]
            part = np.pad(part, ((0, 0), (0, pad)))
            rows = np.pad(rows, ((0, 0), (0, pad), (0, 0)))
        total += np.asarray(run(jnp.asarray(part), jnp.asarray(rows)), dtype=np.int64)
    return total


# NumPy references for the tests.


def reference_commit(key, pairs, packed, columns):
    """Schoolbook negacyclic products in int64. `key` is [rings, 56, 256] int8."""
    out = np.zeros((columns, CHANNELS, D), np.int64)
    key = np.asarray(key, np.int64)
    for (column, ring), words in zip(pairs, packed):
        bits = (words[:, None] >> np.arange(32, dtype=np.uint32)) & 1
        for j in np.flatnonzero(bits.reshape(D)):
            out[column, :, j:] += key[ring, :, : D - j]
            out[column, :, :j] -= key[ring, :, D - j :]
    return out.reshape(columns, RANK, LIMBS, D)


def reference_bits(packed):
    bits = (packed[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return bits.reshape(*packed.shape[:-1], -1).astype(np.int64)


def reference_gram(packed):
    bits = reference_bits(packed)
    return bits @ bits.T


def reference_bin1(packed, key):
    ternary = reference_bits(key[:, :, 0]) - reference_bits(key[:, :, 1])
    return reference_bits(packed) @ ternary.T
